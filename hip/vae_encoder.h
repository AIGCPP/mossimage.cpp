// FLUX.2 VAE encoder on HIP: RGB8 [H, W, 3] -> the DiT's normalized latents [128, H/16, W/16] fp32, the inverse of
// the decoder's latent de-normalization and unpack. The op order and rounding follow src/models/flux2_vae_encoder:
// conv_in + 3 down levels (resnets and stride-2 downsamplers), a tail with 4 resnets and one global attention,
// GroupNorm + SiLU, conv_out, quant_conv, then the posterior mode patchified and batch-normalized.
// Convolutions use the VAE kernels' TF32 pieces (2 x 2 bf16 products) with fp32 accumulation; activations stay fp32.
// The result is close to the CUDA engine's, not bit-identical (the engine uses 3 x 3 pieces by default).
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

#include "runtime.h"

namespace mi::hip {

class VaeEncoder {
 public:
  VaeEncoder(Device& device, const std::filesystem::path& safetensors_path);
  ~VaeEncoder();
  VaeEncoder(const VaeEncoder&) = delete;
  VaeEncoder& operator=(const VaeEncoder&) = delete;

  std::uint64_t weight_bytes() const;
  // Device workspace for one encode of an H x W image (multiples of 16), including the largest level's buffers.
  static std::uint64_t workspace_bytes(int height, int width);
  // Like VaeDecoder: with no explicit VRAM budget hipMemGetInfo can report 0 free on shared-RAM APUs even though
  // hipMalloc succeeds, so the caller can skip the guard and let a real allocation failure be the error.
  void set_ignore_free_memory(bool on) { ignore_free_memory_ = on; }

  // rgb: host [H, W, 3] u8. Returns the host latents [128, H/16, W/16] fp32 (the posterior mode, as diffusers'
  // retrieve_latents does for image conditioning). Throws on an unsupported size or a device workspace shortfall.
  std::vector<float> encode(const std::uint8_t* rgb, int height, int width);

  struct Weights;

 private:
  Device& device_;
  std::unique_ptr<Weights> weights_;
  bool ignore_free_memory_ = false;
};

}  // namespace mi::hip
