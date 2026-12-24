// The FLUX.2 VAE decoder and encoder on Vulkan (src/models/flux2_vae, src/models/flux2_vae_encoder):
//   - VaeDecoder: DiT latents fp32 NCHW [128, h, w] -> RGB8 [16h, 16w, 3], untiled or exact row-band tiled.
//   - VaeEncoder: RGB8 [H, W, 3] -> normalized DiT latents fp32 NCHW [128, H/16, W/16] (for img2img / inpainting).
// Three compute paths:
//   - kCoop    bf16 cooperative matrices (Capabilities::coop_bf16), splitting fp32 into bf16 pieces.
//   - kCoopF16 f16 cooperative matrices (Capabilities::coop_f16 + subgroup_arithmetic), using per-K-step power-of-2
//              tile scaling (1 term for exact TF32, 2 terms for 22-bit FP32) — accelerates RDNA3 / Turing GPUs.
//   - kPlain   Vulkan 1.2 plain compute fallback.
#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "block.h"
#include "runtime.h"

namespace mi::vk {

enum class VaePath { kCoop, kCoopF16, kPlain };
const char* vae_path_name(VaePath path);
VaePath default_vae_path(const Capabilities& caps);
VaePath vae_path_for(const Capabilities& caps, BlockPath block_path);

enum class VaePrecision {
  kTf32,
  kFp32,
  kSplit16,
};

// out[m, n] = (sum_k A[m, k] B[n, k] + bias[n]) + residual[m, n], fp32, for rows m in [m0, m), with B row-major [n, k].
// taps 0: A is row-major with stride lda. taps 1 / 9: a 1x1 / 3x3 convolution over an NHWC input of c channels for an
// h x w output; upsample: nearest 2x upsample of h/2 x w/2; downsample: stride-2 Downsample2D (bottom/right zero pad;
// input height in in_h, or 2*h when 0).
struct ConvArgs {
  VkDeviceAddress a = 0, b = 0, out = 0, bias = 0, residual = 0;
  std::uint32_t m = 0, n = 0, k = 0, lda = 0, ldb = 0, ldo = 0;
  std::uint32_t taps = 0;
  bool upsample = false;
  bool downsample = false;
  std::uint32_t in_h = 0;  // downsample only: input height (0 -> 2 * h)
  std::uint32_t h = 0, w = 0, c = 0;
  std::uint32_t m0 = 0;
  bool b_bf16 = false;
};

class VaeKernels {
 public:
  explicit VaeKernels(Device& device);
  VaeKernels(Device& device, VaePath path);
  ~VaeKernels();
  VaeKernels(const VaeKernels&) = delete;
  VaeKernels& operator=(const VaeKernels&) = delete;

  VaePath path() const { return path_; }

  void record_conv(VkCommandBuffer cb, const ConvArgs& args, VaePrecision precision) const;
  static constexpr std::uint32_t kRowAlign = 128;

  static std::uint32_t gn_ppc(std::uint32_t c);
  static std::uint32_t gn_chunks(std::uint32_t pixels, std::uint32_t c);
  static std::uint64_t gn_part_bytes(std::uint32_t pixels, std::uint32_t c);
  void record_gn_stats_partial(VkCommandBuffer cb, VkDeviceAddress x, std::uint32_t pixels, std::uint32_t c,
                               VkDeviceAddress part, std::uint32_t ppc, std::uint32_t chunks) const;
  void record_gn_finalize(VkCommandBuffer cb, VkDeviceAddress part, VkDeviceAddress stats, std::uint32_t chunks,
                          float eps) const;
  void record_gn_stats(VkCommandBuffer cb, VkDeviceAddress x, std::uint32_t pixels, std::uint32_t c, VkDeviceAddress part,
                       VkDeviceAddress stats, float eps) const;
  void record_gn_apply(VkCommandBuffer cb, VkDeviceAddress x, VkDeviceAddress y, std::uint32_t pixels, std::uint32_t c,
                       VkDeviceAddress stats, VkDeviceAddress gamma, VkDeviceAddress beta, bool silu) const;
  void record_softmax(VkCommandBuffer cb, VkDeviceAddress s, std::uint32_t rows, std::uint32_t l, std::uint32_t ld,
                      float scale) const;
  void record_transpose(VkCommandBuffer cb, VkDeviceAddress in, VkDeviceAddress out, std::uint32_t r_count,
                        std::uint32_t c_count, std::uint32_t ld_in, std::uint32_t ld_out) const;
  void record_latent_unpack(VkCommandBuffer cb, VkDeviceAddress z, VkDeviceAddress scale, VkDeviceAddress mean,
                            VkDeviceAddress y, std::uint32_t h, std::uint32_t w) const;
  void record_rgb8(VkCommandBuffer cb, VkDeviceAddress x, VkDeviceAddress rgb, std::uint32_t n) const;
  // Encoder helpers: RGB8 [pixels * 3] -> fp32 [pixels, 8] (padded); moments [2h, 2w, 64] -> z [128, h, w].
  void record_enc_preprocess(VkCommandBuffer cb, VkDeviceAddress rgb, VkDeviceAddress out, std::uint32_t pixels) const;
  void record_enc_latent_out(VkCommandBuffer cb, VkDeviceAddress moments, VkDeviceAddress scale, VkDeviceAddress mean,
                             VkDeviceAddress z, std::uint32_t h, std::uint32_t w) const;

 private:
  const Pipeline& conv_pipeline(const ConvArgs& args, VaePrecision precision, std::uint32_t& tile_rows,
                                std::uint32_t& tile_cols) const;

  Device& device_;
  VaePath path_;
  mutable std::map<std::vector<std::uint32_t>, std::unique_ptr<Pipeline>> conv_;
  std::unique_ptr<Pipeline> gn_stats_, gn_finalize_, gn_apply_, softmax_, transpose_, unpack_, rgb8_;
  mutable std::unique_ptr<Pipeline> enc_preprocess_, enc_latent_out_;
};

struct VaeDecodeStats {
  double seconds = 0;
  std::uint64_t device_bytes = 0;
  int submits = 0;
  bool tiled = false;
  std::uint32_t tile_rows = 0;
  std::vector<std::pair<std::string, double>> profile;
};

class VaeDecoder {
 public:
  VaeDecoder(Device& device, const std::filesystem::path& safetensors_path);
  VaeDecoder(Device& device, const std::filesystem::path& safetensors_path, VaePath path);
  ~VaeDecoder();
  VaeDecoder(const VaeDecoder&) = delete;
  VaeDecoder& operator=(const VaeDecoder&) = delete;

  const VaeKernels& kernels() const { return *kernels_; }
  int base_channels() const { return base_; }
  std::uint64_t weight_bytes() const;
  std::uint64_t workspace_bytes(std::uint32_t h, std::uint32_t w) const;
  std::uint64_t largest_buffer_bytes(std::uint32_t h, std::uint32_t w) const;
  // Minimum workspace bytes with exact row-band tiling (for budget checks before generation starts).
  std::uint64_t min_tiled_workspace_bytes(std::uint32_t h, std::uint32_t w) const;
  void set_max_macs_per_submit(std::uint64_t macs) { max_macs_ = macs; }
  void set_profile(bool on) { profile_ = on; }
  // Automatic or forced exact row-band tiling: when memory_budget > 0 and untiled exceeds it (or maxBufferSize),
  // or when force_tile > 0 (multiple of 8 image rows), decode() runs exact row-band tiling with global GroupNorm stats.
  void set_tiling(std::uint64_t memory_budget, std::uint32_t force_tile = 0) {
    tile_budget_ = memory_budget;
    force_tile_ = force_tile;
  }

  VaeDecodeStats decode(const float* latents, std::uint32_t h, std::uint32_t w, std::vector<std::uint8_t>& rgb,
                        std::vector<float>* image = nullptr);

  struct Weights;

 private:
  VaeDecodeStats decode_tiled(const float* latents, std::uint32_t h, std::uint32_t w, std::uint32_t band_h,
                              std::vector<std::uint8_t>& rgb, std::vector<float>* image);

  Device& device_;
  std::unique_ptr<VaeKernels> kernels_;
  std::unique_ptr<Weights> weights_;
  int base_ = 0;
  std::uint64_t max_macs_ = 8ull << 30;
  std::uint64_t tile_budget_ = 0;
  std::uint32_t force_tile_ = 0;
  bool profile_ = false;
};

// FLUX.2 VAE encoder on Vulkan: RGB8 [H, W, 3] (H, W multiples of 16) -> normalized DiT latents [128, H/16, W/16].
class VaeEncoder {
 public:
  VaeEncoder(Device& device, const std::filesystem::path& safetensors_path);
  VaeEncoder(Device& device, const std::filesystem::path& safetensors_path, VaePath path);
  ~VaeEncoder();
  VaeEncoder(const VaeEncoder&) = delete;
  VaeEncoder& operator=(const VaeEncoder&) = delete;

  std::uint64_t weight_bytes() const;
  void set_max_macs_per_submit(std::uint64_t macs) { max_macs_ = macs; }
  void set_memory_budget(std::uint64_t bytes) { mem_budget_ = bytes; }

  // rgb: packed RGB8 [height * width * 3]; returns normalized fp32 DiT latents [128, height/16, width/16].
  std::vector<float> encode(const std::uint8_t* rgb, std::uint32_t height, std::uint32_t width);

  struct Weights;

 private:
  Device& device_;
  std::unique_ptr<VaeKernels> kernels_;
  std::unique_ptr<Weights> weights_;
  std::uint64_t max_macs_ = 8ull << 30;
  std::uint64_t mem_budget_ = 0;
};

}  // namespace mi::vk
