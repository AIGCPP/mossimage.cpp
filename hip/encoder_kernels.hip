#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "encoder_kernels.h"

namespace mi::hip::encoder_kernels {
namespace {

constexpr int kThreads = 256;

unsigned blocks(std::int64_t n) {
  const std::int64_t b = (n + kThreads - 1) / kThreads;
  return static_cast<unsigned>(b < 65535 ? b : 65535);
}

void check(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("encoder kernel: ") + what + ": " + hipGetErrorString(e));
}

// x [h,w,c] -> y [h+1,w+1,c], zero on the extra right column and bottom row (F.pad(x, (0,1,0,1))).
__global__ void pad_kernel(const float* __restrict__ x, float* __restrict__ y, int h, int w, int c, std::int64_t total) {
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
    const int ch = static_cast<int>(i % c);
    const int col = static_cast<int>((i / c) % (w + 1));
    const int row = static_cast<int>(i / (static_cast<std::int64_t>(c) * (w + 1)));
    y[i] = col < w && row < h ? x[(static_cast<std::int64_t>(row) * w + col) * c + ch] : 0.0f;
  }
}

// y [(2h+1),(2w+1),n] -> out [h,w,n]: the valid outputs of a 3x3 stride-2 conv with one row/column of right/bottom pad.
__global__ void gather_kernel(const float* __restrict__ y, float* __restrict__ out, int h, int w, int n) {
  const int x = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int row = static_cast<int>(blockIdx.y);
  if (x >= w || row >= h) return;
  const int sy = 2 * row + 1, sx = 2 * x + 1;
  const float* src = y + (static_cast<std::int64_t>(sy) * (2 * w + 1) + sx) * n;
  float* dst = out + (static_cast<std::int64_t>(row) * w + x) * n;
  for (int c = 0; c < n; ++c) dst[c] = src[c];
}

// moments [h,w,64] (mean c<32, logvar c+32) -> y [128,h/2,w/2] NCHW. The mode (mean) is used here; the VAE encoder's
// sampled variant is not needed by img2img. Patchify: latent k = 4c + 2p + q reads mean channel c at (2i+p, 2j+q).
__global__ void latent_out_kernel(const float* __restrict__ moments, const float* __restrict__ bn_mean,
                                  const float* __restrict__ bn_var, float eps, float* __restrict__ y, int mh, int mw,
                                  std::int64_t total) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int lh = mh / 2, lw = mw / 2, hw = lh * lw;
  const int k = static_cast<int>(i / hw), p = static_cast<int>(i % hw);
  const int j = p % lw, row = p / lw;
  const int sy = 2 * row + (k % 4) / 2, sx = 2 * j + k % 2, sc = k / 4;
  const float z = moments[(static_cast<std::int64_t>(sy) * mw + sx) * 64 + sc];
  const float sd = __fsqrt_rn(__fadd_rn(bn_var[k], eps));
  y[i] = __fdiv_rn(__fsub_rn(z, bn_mean[k]), sd);
}

__global__ void inpaint_kernel(float* __restrict__ x, const float* __restrict__ z0, const float* __restrict__ noise,
                               const float* __restrict__ mask, float sigma, std::int64_t n, std::int64_t plane) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float m = mask[i % plane];
  const float keep = 1.0f - sigma;
  const float proper = sigma * noise[i] + keep * z0[i];
  x[i] = (1.0f - m) * proper + m * x[i];
}

}  // namespace

void pad_right_bottom(const float* x, float* y, int h, int w, int c, hipStream_t stream) {
  const std::int64_t total = static_cast<std::int64_t>(h + 1) * (w + 1) * c;
  (void)hipGetLastError();
  pad_kernel<<<blocks(total), kThreads, 0, stream>>>(x, y, h, w, c, total);
  check("pad");
}

void gather_down(const float* y, float* out, int h, int w, int n, hipStream_t stream) {
  const dim3 grid(static_cast<unsigned>((w + kThreads - 1) / kThreads), static_cast<unsigned>(h));
  (void)hipGetLastError();
  gather_kernel<<<grid, kThreads, 0, stream>>>(y, out, h, w, n);
  check("gather_down");
}

void latent_out(const float* moments, const float* bn_mean, const float* bn_var, float eps, float* latents, int mh, int mw,
                hipStream_t stream) {
  const std::int64_t total = static_cast<std::int64_t>(128) * (mh / 2) * (mw / 2);
  (void)hipGetLastError();
  latent_out_kernel<<<blocks(total), kThreads, 0, stream>>>(moments, bn_mean, bn_var, eps, latents, mh, mw, total);
  check("latent_out");
}

void inpaint_blend(float* x, const float* z0, const float* noise, const float* mask, float sigma, std::size_t n,
                   std::size_t plane, hipStream_t stream) {
  if (n == 0 || plane == 0) return;
  (void)hipGetLastError();
  inpaint_kernel<<<blocks(n), kThreads, 0, stream>>>(x, z0, noise, mask, sigma, static_cast<std::int64_t>(n),
                                                    static_cast<std::int64_t>(plane));
  check("inpaint_blend");
}

}  // namespace mi::hip::encoder_kernels
