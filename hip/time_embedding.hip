#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "device_math.h"
#include "time_embedding_kernels.h"

namespace mi::hip {
namespace {

constexpr int kThreads = 256;

// One output row per block: reduce the fp32 products over k columns, add the fp32 bias once, then round to bf16 once.
// This is the CUDA engine's linear_fp32_row() for the replacement step embedder's modulation matvecs; the summation
// order differs from CUDA's warp butterfly, so the last bit can differ (a coarse distill path, not a bit-checked one).
__global__ void time_modulate_kernel(const std::uint16_t* __restrict__ w, const float* __restrict__ x,
                                     const float* __restrict__ bias, std::uint16_t* __restrict__ out, int k) {
  const int row = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x);
  float acc = 0.0f;
  const std::uint16_t* wr = w + static_cast<std::int64_t>(row) * k;
  for (int c = tid; c < k; c += kThreads) acc = fmaf(hip_block::detail::f(wr[c]), x[c], acc);
  __shared__ float partial[kThreads];
  partial[tid] = acc;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  if (tid == 0) out[row] = hip_block::detail::bf(partial[0] + bias[row]);
}

}  // namespace

void time_modulate_f32(const std::uint16_t* weight, const float* x, const float* bias, std::uint16_t* out, int n, int k,
                       hipStream_t stream) {
  if (n <= 0 || k <= 0) return;
  (void)hipGetLastError();
  time_modulate_kernel<<<n, kThreads, 0, stream>>>(weight, x, bias, out, k);
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("time embedding: ") + hipGetErrorString(e));
}

}  // namespace mi::hip
