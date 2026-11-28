// Fast latent preview, ported from src/models/latent_preview/latent_preview.cu. It maps a DiT latent [128, h, w]
// directly to an RGB image with a fitted linear projection (no VAE decode), so a preview can be written every step
// while the denoise is running. The coefficients are the CUDA backend's generated table, unchanged.
#pragma once

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime.h>

namespace mi::hip::latent_preview {

// Scratch for the H/8 projection, as a function of the latent grid (h = height / 16, w = width / 16).
std::size_t workspace_bytes(int h, int w);

// Project `latents` ([128, h, w], fp32, contiguous, device) into `rgb` ([out_h, out_w, 3], u8, contiguous, device):
// out_h is the image height and out_w the image width, in that order. `workspace` must hold at least
// workspace_bytes(h, w) bytes and be 16-byte aligned. Both kernels run on `stream`.
void preview(const float* latents, int h, int w, std::uint8_t* rgb, int out_h, int out_w, void* workspace,
             std::size_t workspace_bytes, hipStream_t stream);

// x0 estimate used for the preview: out = x + c * (x - x_prev), for n contiguous fp32 values on the device.
void extrapolate(const float* x, const float* x_prev, float c, float* out, std::int64_t n, hipStream_t stream);

}  // namespace mi::hip::latent_preview
