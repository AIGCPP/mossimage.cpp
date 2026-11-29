// Elementwise kernels of the FLUX.2 VAE encoder (src/kernels/vae/encoder_elementwise.cu): the
// stride-2 downsample's input padding and output gather, and the posterior mean -> normalized DiT latent packing.
// inpaint_blend is not an encoder kernel: it blends the denoised mask latents during inpainting (generate.cpp).
// Everything is fp32 NHWC except the u8 image and the NCHW latents.
#pragma once

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime_api.h>

namespace mi::hip::encoder_kernels {

// x [h*w*c] -> y [(h+1)*(w+1)*c], zero on the extra right column and bottom row, as F.pad(x, (0,1,0,1)).
void pad_right_bottom(const float* x, float* y, int h, int w, int c, hipStream_t stream);

// y [(2h+1)*(2w+1)*n] -> out [h*w*n], taking rows 1,3,.. and columns 1,3,..: the valid stride-2 conv outputs.
void gather_down(const float* y, float* out, int h, int w, int n, hipStream_t stream);

// moments [h*w*64] (mean c<32, logvar c+32) -> latents [128, h/2, w/2] NCHW. The mode (mean) is used; logvar is
// ignored here. Patchify: channel 4*c + 2p + q at (i,j) is (mean[c, 2i+p, 2j+q] - bn_mean[k]) / sqrt(bn_var[k] + eps).
void latent_out(const float* moments, const float* bn_mean, const float* bn_var, float eps, float* latents, int h, int w,
                hipStream_t stream);

// Inpainting: x = (1 - m) * (sigma * noise + (1 - sigma) * z0) + m * x, with mask [plane] broadcast over the latent
// channels and x, noise, z0 all [channels, plane] fp32. `sigma` is the current latent's sigma (0 after the last step).
void inpaint_blend(float* x, const float* z0, const float* noise, const float* mask, float sigma, std::size_t n,
                   std::size_t plane, hipStream_t stream);

}  // namespace mi::hip::encoder_kernels
