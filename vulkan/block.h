// The plain compute path of one MOSS DiT block, bf16 throughout (src/models/moss_dit/dit_block_fused.h):
//   y    = rms_norm_modulate(x, norm1, scale_a, shift_a)
//   qkv  = y * Wqkv^T
//   q,k  = rope(rms_norm(q|k))  per head, in place
//   attn = attention(q, k, v)
//   x   += bf16(bf16(attn * Wo^T) * gate_a)
//   y    = rms_norm_modulate(x, norm2, scale_f, shift_f)
//   ffn  = situ(bf16(y * Wup^T), bf16(y * Wgate^T))
//   x   += bf16(bf16(ffn * Wdown^T) * gate_f)
// Three paths. kPlain runs on any device the runtime accepts, needs no cooperative matrices, and does not depend on the
// subgroup size; its operands need row strides that are multiples of 4 elements. kCoop runs the GEMMs and the attention on
// bf16 cooperative matrices (Capabilities::coop_bf16) and needs strides, N and K that are multiples of 8. kCoopF16 runs the
// same kernels on f16 fragments (Capabilities::coop_f16) for devices without bf16 ones: a bf16 value is an f16 value
// while it is inside f16's normal range, so the operands convert exactly as they are staged, with every row of a GEMM's
// A and B scaled by a power of two that brings its largest value to [2^15, 2^16) and the output scaled back (all exact);
// q, k and v convert unscaled, and P enters P V as bf16(p) * 2^15. Each record_* adds its own barrier.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "runtime.h"

namespace mi::vk {

inline constexpr int kDiTDim = 3072;
inline constexpr int kDiTHeads = 24;
inline constexpr int kDiTHeadDim = 128;
inline constexpr int kDiTFfnDim = 8192;

struct AttentionArgs {
  VkDeviceAddress q, k, v, o;
  std::uint32_t ldq, ldk, ldv, ldo;
  std::uint32_t hsq, hsk, hsv, hso;
  std::vector<std::int32_t> cu_q, cu_k;  // batch + 1 row offsets, on the host: sequences are dispatched one by one
  std::uint32_t heads;
  float scale;  // SDPA's 1 / sqrt(head_dim) for the DiT
};

enum class BlockPath { kCoop, kCoopF16, kPlain };
const char* block_path_name(BlockPath path);  // "coop", "coop-f16", "plain"
// The path named so; throws std::invalid_argument for any other name.
BlockPath block_path_from_name(const std::string& name);
// The fastest path the device has: kCoop, then kCoopF16, then kPlain.
BlockPath default_block_path(const Capabilities& caps);
// Why the device has no cooperative-matrix path (empty when it has one).
std::string no_coop_reason(const Capabilities& caps);

// Host equivalent of row_scale.comp: per-row power-of-two exponent for coop-f16 GEMM weight caching.
std::vector<std::int32_t> compute_bf16_row_exponents(const std::uint16_t* data, std::uint32_t rows, std::uint32_t cols);

class BlockKernels {
 public:
  // kCoop where the device has it, unless `path` names one. Throws if the device cannot run the path asked for.
  explicit BlockKernels(Device& device);
  BlockKernels(Device& device, BlockPath path);
  ~BlockKernels();

  BlockPath path() const { return path_; }
  bool has_int8_coop() const;

  void record_norm_modulate(VkCommandBuffer cb, VkDeviceAddress x, std::uint32_t ldx, VkDeviceAddress weight,
                            VkDeviceAddress scale, VkDeviceAddress shift, VkDeviceAddress out, std::uint32_t ldo,
                            std::uint32_t rows, std::uint32_t d) const;
  // b_exponents (coop-f16 only, optional): precomputed per-row exponents of W; when non-zero, skips row_scale on W.
  void record_gemm(VkCommandBuffer cb, VkDeviceAddress out, std::uint32_t ldo, VkDeviceAddress x, std::uint32_t ldx,
                   VkDeviceAddress w, std::uint32_t ldw, std::uint32_t m, std::uint32_t n, std::uint32_t k,
                   VkDeviceAddress b_exponents = 0) const;
  void record_gemm_gated_residual(VkCommandBuffer cb, VkDeviceAddress residual, std::uint32_t ldr, VkDeviceAddress x,
                                  std::uint32_t ldx, VkDeviceAddress w, std::uint32_t ldw, VkDeviceAddress gate,
                                  std::uint32_t m, std::uint32_t n, std::uint32_t k,
                                  VkDeviceAddress b_exponents = 0) const;
  void record_gemm_situ_glu(VkCommandBuffer cb, VkDeviceAddress out, std::uint32_t ldo, VkDeviceAddress x,
                            std::uint32_t ldx, VkDeviceAddress w_up_gate, std::uint32_t ldw, std::uint32_t m,
                            std::uint32_t f, std::uint32_t k, VkDeviceAddress b_exponents = 0) const;
  // out = bf16(x W^T + bias), and residual += bf16(x W^T + bias): nn.Linear with a bias, alone or before a residual add.
  void record_gemm_bias(VkCommandBuffer cb, VkDeviceAddress out, std::uint32_t ldo, VkDeviceAddress x, std::uint32_t ldx,
                        VkDeviceAddress w, std::uint32_t ldw, VkDeviceAddress bias, std::uint32_t m, std::uint32_t n,
                        std::uint32_t k, VkDeviceAddress b_exponents = 0) const;
  void record_gemm_bias_residual(VkCommandBuffer cb, VkDeviceAddress residual, std::uint32_t ldr, VkDeviceAddress x,
                                 std::uint32_t ldx, VkDeviceAddress w, std::uint32_t ldw, VkDeviceAddress bias,
                                 std::uint32_t m, std::uint32_t n, std::uint32_t k,
                                 VkDeviceAddress b_exponents = 0) const;
  // INT8 ConvRot activation rotation/quantization and INT8 GEMMs (coop sint8 x sint8 -> sint32, else plain fallback).
  void record_rotate_quantize(VkCommandBuffer cb, VkDeviceAddress x, std::uint32_t ldx, VkDeviceAddress q,
                              std::uint32_t ldq, VkDeviceAddress scale, std::uint32_t m, std::uint32_t k,
                              bool rotate = true) const;
  void record_norm_modulate_rotate_quantize(VkCommandBuffer cb, VkDeviceAddress x, std::uint32_t ldx,
                                            VkDeviceAddress weight, VkDeviceAddress mod_scale, VkDeviceAddress mod_shift,
                                            VkDeviceAddress q, std::uint32_t ldq, VkDeviceAddress scale, std::uint32_t m,
                                            std::uint32_t k, bool rotate = true) const;
  void record_int8_gemm(VkCommandBuffer cb, VkDeviceAddress out, std::uint32_t ldo, VkDeviceAddress x_q,
                        std::uint32_t ldx, VkDeviceAddress x_scale, VkDeviceAddress w_q, std::uint32_t ldw,
                        VkDeviceAddress w_scale, std::uint32_t m, std::uint32_t n, std::uint32_t k) const;
  void record_int8_gemm_gated_residual(VkCommandBuffer cb, VkDeviceAddress residual, std::uint32_t ldr,
                                       VkDeviceAddress x_q, std::uint32_t ldx, VkDeviceAddress x_scale,
                                       VkDeviceAddress w_q, std::uint32_t ldw, VkDeviceAddress w_scale,
                                       VkDeviceAddress gate, std::uint32_t m, std::uint32_t n, std::uint32_t k) const;
  void record_int8_gemm_situ_glu(VkCommandBuffer cb, VkDeviceAddress out, std::uint32_t ldo, VkDeviceAddress x_q,
                                 std::uint32_t ldx, VkDeviceAddress x_scale, VkDeviceAddress w_q, std::uint32_t ldw,
                                 VkDeviceAddress w_scale, std::uint32_t m, std::uint32_t f, std::uint32_t k) const;
  // out = bf16(bf16(rms_norm(x)) * weight), without modulation.
  void record_norm(VkCommandBuffer cb, VkDeviceAddress x, std::uint32_t ldx, VkDeviceAddress weight, VkDeviceAddress out,
                   std::uint32_t ldo, std::uint32_t rows, std::uint32_t d) const;
  // Contiguous bf16 vectors of n elements, n a multiple of 4: out = silu(a); out = situ(hidden, gate).
  void record_silu(VkCommandBuffer cb, VkDeviceAddress a, VkDeviceAddress out, std::uint32_t n) const;
  void record_situ(VkCommandBuffer cb, VkDeviceAddress hidden, VkDeviceAddress gate, VkDeviceAddress out,
                   std::uint32_t n) const;
  void record_qk_norm_rope(VkCommandBuffer cb, VkDeviceAddress qkv, std::uint32_t ld, std::uint32_t tokens,
                           std::uint32_t heads, VkDeviceAddress q_norm, VkDeviceAddress k_norm, VkDeviceAddress table,
                           std::uint32_t table_ld) const;
  void record_attention(VkCommandBuffer cb, const AttentionArgs& args) const;

 private:
  void dispatch_gemm(const Pipeline& pipeline, std::uint32_t mode, VkCommandBuffer cb, VkDeviceAddress a,
                     VkDeviceAddress b, VkDeviceAddress out, VkDeviceAddress gate, std::uint32_t m, std::uint32_t n,
                     std::uint32_t k, std::uint32_t lda, std::uint32_t ldb, std::uint32_t ldo,
                     VkDeviceAddress b_exponents = 0) const;
  void ensure_int8() const;
  void dispatch_int8_gemm(const Pipeline& pipeline, std::uint32_t mode, VkCommandBuffer cb, VkDeviceAddress a_q,
                          VkDeviceAddress b_q, VkDeviceAddress out, VkDeviceAddress gate, VkDeviceAddress x_scale,
                          VkDeviceAddress w_scale, std::uint32_t m, std::uint32_t n, std::uint32_t k,
                          std::uint32_t lda, std::uint32_t ldb, std::uint32_t ldo) const;
  const Pipeline& rotate_pipeline(bool norm_mod, bool rotate, std::uint32_t k) const;

  Device& device_;
  BlockPath path_;
  std::unique_ptr<Pipeline> gemm_bf16_, gemm_gated_, gemm_situ_, gemm_bias_, gemm_bias_residual_, norm_modulate_,
      qk_norm_rope_, attention_, silu_, situ_;
  // kCoopF16: the per-row power-of-two exponents of the GEMM's A and B, written by row_scale_ before each GEMM (the GEMMs
  // run one after another, each behind a barrier, so one buffer serves them all).
  std::unique_ptr<Pipeline> row_scale_;
  std::unique_ptr<Buffer> row_exponents_;
  // Lazy-initialized INT8 ConvRot pipelines (only built when an INT8 DiT runs).
  mutable bool int8_ready_ = false;
  mutable bool int8_coop_ = false;
  mutable std::unique_ptr<Pipeline> int8_bf16_, int8_gated_, int8_situ_;
  mutable std::unique_ptr<Pipeline> rot_plain_[2][3], rot_norm_[2][3];  // [rotate][passes_idx: 1,2,4]
};

struct BlockWeights {
  VkDeviceAddress norm1 = 0, norm2 = 0, q_norm = 0, k_norm = 0, qkv = 0, o = 0, up_gate = 0, down = 0;
  // Optional precomputed per-row exponents for coop-f16 weights (0 = compute on the fly).
  VkDeviceAddress qkv_exp = 0, o_exp = 0, up_gate_exp = 0, down_exp = 0;
  // Optional INT8 ConvRot per-row weight scales (non-zero => that linear is stored as int8 [N, K]).
  VkDeviceAddress qkv_scale = 0, o_scale = 0, up_gate_scale = 0, down_scale = 0;
  bool qkv_rot = false, o_rot = false, up_gate_rot = false, down_rot = false;
};

// One run of `tokens` tokens: x, y [tokens, kDiTDim]; qkv [tokens, 3 kDiTDim]; attn [tokens, kDiTDim];
// ffn [tokens, kDiTFfnDim]; rope [tokens, 128]; mod [6 kDiTDim]: shift_a, scale_a, gate_a, shift_f, scale_f, gate_f.
// q_act / q_scale (INT8 blocks only): int8 [tokens, kDiTFfnDim] and f32 [tokens] scratch.
struct BlockBuffers {
  VkDeviceAddress x = 0, y = 0, qkv = 0, attn = 0, ffn = 0, rope = 0, mod = 0;
  std::vector<std::int32_t> cu_seqlens;
  std::uint32_t tokens = 0;
  VkDeviceAddress q_act = 0, q_scale = 0;
};

inline constexpr int kBlockOps = 8;
const char* block_op_name(int op);
void record_block_op(const BlockKernels& kernels, VkCommandBuffer cb, int op, const BlockWeights& w, const BlockBuffers& b);

}  // namespace mi::vk
