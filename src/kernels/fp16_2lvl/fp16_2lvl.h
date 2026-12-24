// Near-lossless 2-level FP16 Tensor Core GEMMs for accelerating BF16 DiT block linears on GeForce GPUs (sm_80+).
//
// Why: consumer GeForce GPUs (RTX 30/40/50) run fp16 x fp16 -> fp16 MMA (mma.sync m16n8k16.f16.f16.f16.f16) at 2x
// the rate of bf16 x bf16 -> fp32 MMA. Naive FP16 overflows/underflows BF16's dynamic range and loses accuracy over
// K = 3072..8192. 2-level FP16 solves both without quantizing weights:
//   1. Exact power-of-2 per-row scaling of weights W[N, K] into FP16 (max |W_f16| in [8, 16)) and activations X[M, K]
//      into FP16 (max |X_f16| in [4, 8)). Every normal BF16 value within 2^20 (~10^6) of its row max has all 7 mantissa
//      bits preserved bit-exact in FP16's 10-bit mantissa; W_f16 replaces W in place (2 B/elem, 0 extra weight VRAM,
//      only 4 B/row for scales).
//   2. Continuous cp.async multistage FP16 MMA mainloop promoting the FP16 warp accumulators into FP32 every K = 256
//      elements and zeroing them: worst-case chunk sum < 256 * 8 * 16 = 32768 < 65504 (FP16 max), mathematically
//      overflow-free, with 10-bit inner accumulation (3 guard bits above BF16 output) promoted to FP32 every 256 K.
//   3. Exact power-of-2 rescaling (accum * (x_scale[m] * w_scale[n])) + optional sparse CSR outlier fixup in registers,
//      followed by the fused Sm80EVT epilogues (plain, gated residual, SiTU-GLU).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace mi::kernels::fp16_2lvl {

inline constexpr std::uint32_t kFp16TwoLevelVersion = 1;
inline constexpr int kChunkK = 256;

// Power-of-2 row-scaled FP16 weight matrix W [N, K] (row-major, contiguous, 16-byte aligned).
struct WeightView {
  const void* w_f16 = nullptr;     // CUDA fp16 [N, K]
  const float* w_scale = nullptr;  // CUDA fp32 [N], exact powers of 2
  std::int64_t n = 0;
  std::int64_t k = 0;
  // Optional sparse CSR outlier delta (w_bf16 - w_f16 * w_scale) for extreme dynamic range rows (nnz == 0 normally).
  const std::int32_t* outlier_row_ptr = nullptr;  // CUDA i32 [N + 1]
  const std::int32_t* outlier_col = nullptr;      // CUDA i32 [nnz]
  const float* outlier_val = nullptr;             // CUDA f32 [nnz]
  std::int32_t outlier_nnz = 0;
};

// Power-of-2 row-scaled FP16 activations X [M, K] (row-major, 16-byte aligned, ldx multiple of 8).
struct ActView {
  const void* x_f16 = nullptr;     // CUDA fp16 [M, K]
  std::int64_t ldx = 0;
  const float* x_scale = nullptr;  // CUDA fp32 [M], exact powers of 2
  std::int64_t m = 0;
  std::int64_t k = 0;
  // Optional original bf16 activation pointer (read only when WeightView::outlier_nnz > 0).
  const __nv_bfloat16* x_bf16 = nullptr;
  std::int64_t ldx_bf16 = 0;
};

enum class Tile { kAuto, k128x128x64, k128x128x32, k64x256x32 };

// Packs bf16 W [N, K] into row-scaled fp16 [N, K] + pow2 w_scale [N] (max |W_f16| < 16).
// Safe in place when dst_f16 == src_bf16! K must be a positive multiple of 8.
void pack_weight_bf16_to_fp16(const __nv_bfloat16* src_bf16, void* dst_f16, float* w_scale,
                              std::int64_t n, std::int64_t k, cudaStream_t stream);

// Scales bf16 activations X [M, K] (stride ldx_in) into fp16 [M, K] (stride ldx_out) + pow2 x_scale [M] (max |X_f16| < 8).
// Safe in place when dst_f16 == src_bf16 and ldx_out == ldx_in! K, ldx_in, ldx_out must be positive multiples of 8.
void scale_act_bf16_to_fp16(const __nv_bfloat16* src_bf16, std::int64_t ldx_in, void* dst_f16, std::int64_t ldx_out,
                            float* x_scale, std::int64_t m, int k, cudaStream_t stream);

// Fused MOSS RMSNorm + modulate + pow2 FP16 activation row-scaling (reads x once, writes y_f16 + x_scale directly).
// Uses torch's exact reduction order (norm_prologue.cuh); optionally also stores bf16 modulated output to y_bf16.
void rms_norm_modulate_fp16_2lvl(const __nv_bfloat16* x, std::int64_t ldx, const __nv_bfloat16* weight,
                                 const __nv_bfloat16* mod_scale, const __nv_bfloat16* mod_shift,
                                 void* y_f16, std::int64_t ldy, float* x_scale, std::int64_t m, int k,
                                 cudaStream_t stream, __nv_bfloat16* y_bf16 = nullptr, std::int64_t ldy_bf16 = 0);

// 2-level FP16 GEMM (plain): out[M, N] = bf16(A * W^T). K must be a multiple of 64 (or 32), N a multiple of 8.
void gemm(const ActView& a, const WeightView& w, __nv_bfloat16* out, std::int64_t ldo, cudaStream_t stream,
          Tile tile = Tile::kAuto);

// 2-level FP16 GEMM + gated residual: residual[M, N] += bf16(bf16(A * W^T) * gate).
void gemm_gated_residual(const ActView& a, const WeightView& w, const __nv_bfloat16* gate,
                         __nv_bfloat16* residual, std::int64_t ldr, cudaStream_t stream, Tile tile = Tile::kAuto);

// 2-level FP16 GEMM + SiTU-GLU: out[M, N/2] = situ_glu(bf16(A * W_up_gate^T)) for stored [hidden | gate] W [2F, K].
void gemm_situ_glu(const ActView& a, const WeightView& w, __nv_bfloat16* out, std::int64_t ldo, cudaStream_t stream,
                   Tile tile = Tile::kAuto);

// Host-side reference packer/oracle for CPU unit testing (exact pow2 scaling + optional outlier extraction).
struct HostPackedRow {
  float scale = 1.0f;
  std::vector<std::uint16_t> fp16_bits;
  std::vector<std::pair<std::int32_t, float>> outliers;
};
HostPackedRow pack_row_host_oracle(std::span<const std::uint16_t> bf16_row, int target_exp = 3,
                                   float max_ratio = 16384.0f);

}  // namespace mi::kernels::fp16_2lvl
