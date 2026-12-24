// sm_75 dtype conversion kernels: every tensor-core operand in the engine is bf16, while Turing's tensor cores take
// fp16. bf16 -> fp16 is lossless for values in fp16's normal range (fp16 has more mantissa bits than bf16), and
// fp16 -> bf16 recovers the original value. The weight conversions run in place (the same 2-byte slot); the GEMM's
// activation rows are converted into its scratch with a per-row power-of-two scale that keeps them in range.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "core/cuda_check.h"
#include "kernels/sm75/sm75.h"

namespace mi::kernels::sm75 {
namespace {

bool aligned(const void* p, std::uintptr_t a) { return reinterpret_cast<std::uintptr_t>(p) % a == 0; }

constexpr int kThreads = 256;
constexpr int kMaxBlocks = 65535;
constexpr float kF16Max = 65504.f;

__device__ __forceinline__ std::uint32_t bf162_to_half2_u32(std::uint32_t u) {
  const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&u);
  const float2 f = __bfloat1622float2(b);
  const __half2 h = __floats2half2_rn(f.x, f.y);
  return *reinterpret_cast<const std::uint32_t*>(&h);
}

__device__ __forceinline__ std::uint32_t half2_to_bf162_u32(std::uint32_t u) {
  const __half2 h = *reinterpret_cast<const __half2*>(&u);
  const float2 f = __half22float2(h);
  const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
  return *reinterpret_cast<const std::uint32_t*>(&b);
}

// In place when dst == src (no __restrict__): each thread reads its own 16-byte vector into registers before writing.
__global__ void bf16_to_f16_flat(const __nv_bfloat16* src, __half* dst, std::int64_t n, std::int64_t vec8_n) {
  const std::int64_t tid = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = tid * 8; i < vec8_n; i += stride * 8) {
    const uint4 v = *reinterpret_cast<const uint4*>(src + i);
    const uint4 out = make_uint4(bf162_to_half2_u32(v.x), bf162_to_half2_u32(v.y),
                                 bf162_to_half2_u32(v.z), bf162_to_half2_u32(v.w));
    *reinterpret_cast<uint4*>(dst + i) = out;
  }
  for (std::int64_t i = vec8_n + tid; i < n; i += stride) {
    dst[i] = __float2half_rn(__bfloat162float(src[i]));
  }
}

__global__ void f16_to_bf16_flat(const __half* src, __nv_bfloat16* dst, std::int64_t n, std::int64_t vec8_n) {
  const std::int64_t tid = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t i = tid * 8; i < vec8_n; i += stride * 8) {
    const uint4 v = *reinterpret_cast<const uint4*>(src + i);
    const uint4 out = make_uint4(half2_to_bf162_u32(v.x), half2_to_bf162_u32(v.y),
                                 half2_to_bf162_u32(v.z), half2_to_bf162_u32(v.w));
    *reinterpret_cast<uint4*>(dst + i) = out;
  }
  for (std::int64_t i = vec8_n + tid; i < n; i += stride) {
    dst[i] = __float2bfloat16_rn(__half2float(src[i]));
  }
}

int blocks_for(std::int64_t n) {
  const std::int64_t blocks = (n + kThreads - 1) / kThreads;
  return static_cast<int>(blocks < kMaxBlocks ? (blocks > 0 ? blocks : 1) : kMaxBlocks);
}

}  // namespace

bool available() { return true; }

bool needed(int major) { return major < 8; }

bool fp16_weights() {
  static std::atomic<int> cached[64];
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  if (device < 0 || device >= 64) return false;
  int major = cached[device].load(std::memory_order_relaxed);
  if (major == 0) {
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    cached[device].store(major, std::memory_order_relaxed);
  }
  return major < 8;
}

void convert_weight_inplace(Tensor& w, cudaStream_t stream) {
  if (w.data == nullptr) return;
  if (!fp16_weights()) return;
  if (w.dtype == DType::kF16) return;
  if (w.dtype != DType::kBF16) throw std::logic_error("sm75::convert_weight_inplace: weight is not bf16");
  convert_bf16_to_f16(w.data, w.data, w.numel(), stream);
  w.dtype = DType::kF16;
}

void convert_weight_storage_inplace(Tensor& w, cudaStream_t stream) {
  if (w.data == nullptr) return;
  if (!fp16_weights()) return;
  if (w.dtype != DType::kBF16 && w.dtype != DType::kF16) {
    throw std::logic_error("sm75::convert_weight_storage_inplace: weight is not bf16 storage");
  }
  convert_bf16_to_f16(w.data, w.data, w.numel(), stream);
  w.dtype = DType::kF16;
}

void convert_bf16_to_f16(void* dst, const void* src, std::int64_t n, cudaStream_t stream) {
  if (n <= 0) return;
  const bool vec8 = aligned(src, 16) && aligned(dst, 16);
  const std::int64_t vec8_n = vec8 ? (n & ~std::int64_t{7}) : 0;
  const std::int64_t work = vec8 ? ((n + 7) / 8) : n;
  bf16_to_f16_flat<<<blocks_for(work), kThreads, 0, stream>>>(static_cast<const __nv_bfloat16*>(src),
                                                              static_cast<__half*>(dst), n, vec8_n);
  MI_CUDA_CHECK_LAUNCH();
}

void convert_f16_to_bf16(void* dst, const void* src, std::int64_t n, cudaStream_t stream) {
  if (n <= 0) return;
  const bool vec8 = aligned(src, 16) && aligned(dst, 16);
  const std::int64_t vec8_n = vec8 ? (n & ~std::int64_t{7}) : 0;
  const std::int64_t work = vec8 ? ((n + 7) / 8) : n;
  f16_to_bf16_flat<<<blocks_for(work), kThreads, 0, stream>>>(static_cast<const __half*>(src),
                                                              static_cast<__nv_bfloat16*>(dst), n, vec8_n);
  MI_CUDA_CHECK_LAUNCH();
}

namespace {

// One block per row: the row's largest magnitude, then the row converted with scale 2^-e, the smallest power of two
// that brings it within fp16's range (1 for every row already in range, so those convert exactly as plain bf16 ->
// fp16). Scaling by a power of two is exact, so a scaled row loses nothing but the low values it pushes below fp16's
// normal range; inv_scale[row] = 2^e undoes it in the GEMM's output pass. A row holding inf is left unscaled (a NaN
// is skipped by the max and carried through either way).
__global__ void bf16_to_f16_rows_scaled(const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst,
                                        float* __restrict__ inv_scale, std::int64_t cols, std::int64_t src_stride,
                                        std::int64_t dst_stride, std::int64_t vec8_cols, std::int64_t pair_cols) {
  __shared__ float warp_max[kThreads / 32];
  __shared__ float row_scale;
  const __nv_bfloat16* s = src + static_cast<std::int64_t>(blockIdx.x) * src_stride;
  __half* d = dst + static_cast<std::int64_t>(blockIdx.x) * dst_stride;
  float amax = 0.f;
  // 8-element uint4 vectors over [0, vec8_cols), pairs over [vec8_cols, pair_cols), then scalar tail.
  const std::int64_t tid = threadIdx.x, threads = blockDim.x;
  for (std::int64_t i = 8 * tid; i < vec8_cols; i += 8 * threads) {
    const uint4 v = *reinterpret_cast<const uint4*>(s + i);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    const float m0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    const float m1 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
    amax = fmaxf(amax, fmaxf(m0, m1));
  }
  for (std::int64_t i = vec8_cols + 2 * tid; i < pair_cols; i += 2 * threads) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s + i));
    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
  }
  for (std::int64_t i = pair_cols + tid; i < cols; i += threads) amax = fmaxf(amax, fabsf(__bfloat162float(s[i])));
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  if (threadIdx.x % 32 == 0) warp_max[threadIdx.x / 32] = amax;
  __syncthreads();
  if (threadIdx.x == 0) {
    float m = 0.f;
    for (int w = 0; w < kThreads / 32; ++w) m = fmaxf(m, warp_max[w]);
    int e = 0;
    if (m > kF16Max && isfinite(m)) e = static_cast<int>(ceilf(log2f(m / kF16Max)));
    while (e > 0 && ldexpf(m, -e) > kF16Max) ++e;  // log2f's rounding at an exact power of two
    row_scale = ldexpf(1.f, -e);
    inv_scale[blockIdx.x] = ldexpf(1.f, e);
  }
  __syncthreads();
  const float scale = row_scale;
  for (std::int64_t j = 8 * tid; j < vec8_cols; j += 8 * threads) {
    const uint4 v = *reinterpret_cast<const uint4*>(s + j);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    const __half2 h0 = __floats2half2_rn(f0.x * scale, f0.y * scale);
    const __half2 h1 = __floats2half2_rn(f1.x * scale, f1.y * scale);
    const __half2 h2 = __floats2half2_rn(f2.x * scale, f2.y * scale);
    const __half2 h3 = __floats2half2_rn(f3.x * scale, f3.y * scale);
    uint4 out;
    out.x = *reinterpret_cast<const std::uint32_t*>(&h0);
    out.y = *reinterpret_cast<const std::uint32_t*>(&h1);
    out.z = *reinterpret_cast<const std::uint32_t*>(&h2);
    out.w = *reinterpret_cast<const std::uint32_t*>(&h3);
    *reinterpret_cast<uint4*>(d + j) = out;
  }
  for (std::int64_t j = vec8_cols + 2 * tid; j < pair_cols; j += 2 * threads) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s + j));
    *reinterpret_cast<__half2*>(d + j) = __floats2half2_rn(f.x * scale, f.y * scale);
  }
  for (std::int64_t j = pair_cols + tid; j < cols; j += threads) d[j] = __float2half_rn(__bfloat162float(s[j]) * scale);
}
// out[r][c] = out_type(acc[r][c] * inv_scale[r] + bias[c]): the fp32 add before the single final rounding.
template <typename Out, typename Bias>
__global__ void gemm_out_f32(const float* __restrict__ acc, const float* __restrict__ inv_scale, Out* __restrict__ out,
                             const Bias* __restrict__ bias, std::int64_t cols, std::int64_t out_stride,
                             std::int64_t acc_stride, std::int64_t vec_cols) {
  const float* a = acc + static_cast<std::int64_t>(blockIdx.x) * acc_stride;
  Out* o = out + static_cast<std::int64_t>(blockIdx.x) * out_stride;
  const float sc = inv_scale[blockIdx.x];
  if constexpr (std::is_same_v<Out, float>) {
    for (std::int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
      float v = a[c] * sc;
      if (bias != nullptr) v += static_cast<float>(bias[c]);
      o[c] = v;
    }
  } else {
    // Four columns per iteration over [0, vec_cols) (0 when the rows are not aligned for it): one float4 accumulator
    // load and two packed bf16 stores. Then one column per thread for the rest.
    const std::int64_t tid = threadIdx.x, threads = blockDim.x;
    for (std::int64_t c = 4 * tid; c < vec_cols; c += 4 * threads) {
      const float4 a4 = *reinterpret_cast<const float4*>(a + c);
      float v0 = a4.x * sc, v1 = a4.y * sc, v2 = a4.z * sc, v3 = a4.w * sc;
      if (bias != nullptr) {
        const float2 b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + c));
        const float2 b23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + c + 2));
        v0 += b01.x;
        v1 += b01.y;
        v2 += b23.x;
        v3 += b23.y;
      }
      *reinterpret_cast<__nv_bfloat162*>(o + c) = __floats2bfloat162_rn(v0, v1);
      *reinterpret_cast<__nv_bfloat162*>(o + c + 2) = __floats2bfloat162_rn(v2, v3);
    }
    for (std::int64_t c = vec_cols + tid; c < cols; c += threads) {
      float v = a[c] * sc;
      if (bias != nullptr) v += static_cast<float>(bias[c]);
      o[c] = __float2bfloat16_rn(v);
    }
  }
}
}  // namespace

void convert_rows_bf16_to_f16_scaled(void* dst, float* inv_scale, const void* src, std::int64_t rows,
                                     std::int64_t cols, std::int64_t src_stride, std::int64_t dst_stride,
                                     cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  const bool vec8 = aligned(src, 16) && aligned(dst, 16) && src_stride % 8 == 0 && dst_stride % 8 == 0;
  const bool pairs = aligned(src, 4) && aligned(dst, 4) && src_stride % 2 == 0 && dst_stride % 2 == 0;
  bf16_to_f16_rows_scaled<<<static_cast<int>(rows), kThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(src), static_cast<__half*>(dst), inv_scale, cols, src_stride, dst_stride,
      vec8 ? (cols & ~std::int64_t{7}) : 0, pairs ? (cols & ~std::int64_t{1}) : 0);
  MI_CUDA_CHECK_LAUNCH();
}

void convert_gemm_out_f32(void* out, bool out_f32, const float* acc, const float* inv_scale, const void* bias,
                          std::int64_t rows, std::int64_t cols, std::int64_t out_stride, std::int64_t acc_stride,
                          cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  const auto grid = static_cast<int>(rows);
  if (out_f32) {
    gemm_out_f32<float, float><<<grid, kThreads, 0, stream>>>(acc, inv_scale, static_cast<float*>(out),
                                                              static_cast<const float*>(bias), cols, out_stride,
                                                              acc_stride, 0);
  } else {
    const bool vec = aligned(acc, 16) && acc_stride % 4 == 0 && aligned(out, 4) && out_stride % 2 == 0 &&
                     (bias == nullptr || aligned(bias, 4));
    gemm_out_f32<__nv_bfloat16, __nv_bfloat16><<<grid, kThreads, 0, stream>>>(
        acc, inv_scale, static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(bias), cols, out_stride,
        acc_stride, vec ? cols & ~std::int64_t{3} : 0);
  }
  MI_CUDA_CHECK_LAUNCH();
}

}  // namespace mi::kernels::sm75
