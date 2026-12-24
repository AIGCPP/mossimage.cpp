// Power-of-2 row packing / activation scaling kernels and host oracle for 2-level FP16 GEMMs (see fp16_2lvl.h).
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "core/cuda_check.h"
#include "kernels/basic/detail.h"
#include "kernels/fp16_2lvl/fp16_2lvl.h"
#include "kernels/quant/norm_prologue.cuh"

namespace mi::kernels::fp16_2lvl {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kWeightTargetExp = 3;  // max |w_f16| in [8, 16)
constexpr int kActTargetExp = 2;     // max |x_f16| in [4, 8)  -> K=256 sum < 32768 < 65504

__host__ __device__ __forceinline__ float pow2_f32(int exp) {
  const std::uint32_t bits = static_cast<std::uint32_t>(exp + 127) << 23;
#ifdef __CUDA_ARCH__
  return __uint_as_float(bits);
#else
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
#endif
}

__host__ __device__ __forceinline__ void compute_pow2_scales(float max_abs, int target_exp, float& scale, float& inv_scale) {
  if (!(max_abs > 0.0f) || !isfinite(max_abs)) {
    scale = 1.0f;
    inv_scale = 1.0f;
    return;
  }
  std::uint32_t bits = 0;
#ifdef __CUDA_ARCH__
  bits = __float_as_uint(max_abs);
#else
  std::memcpy(&bits, &max_abs, sizeof(bits));
#endif
  int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
  int shift = exp - target_exp;
  if (shift < -110) shift = -110;
  if (shift > 110) shift = 110;
  scale = pow2_f32(shift);
  inv_scale = pow2_f32(-shift);
}

__device__ __forceinline__ float block_reduce_max(float v, float (&smem)[kWarps]) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  if (warp == 0) {
    v = lane < kWarps ? smem[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    if (lane == 0) smem[0] = v;
  }
  __syncthreads();
  return smem[0];
}

__device__ __forceinline__ void load8_bf16(const __nv_bfloat16* p, float (&v)[8]) {
  const uint4 raw = *reinterpret_cast<const uint4*>(p);
  const auto* b = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(b[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ void store8_fp16(__half* p, const float (&v)[8], float inv_scale) {
  uint4 raw;
  auto* h = reinterpret_cast<__half2*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    h[i] = __floats2half2_rn(v[2 * i] * inv_scale, v[2 * i + 1] * inv_scale);
  }
  *reinterpret_cast<uint4*>(p) = raw;
}

__device__ __forceinline__ void store8_bf16(__nv_bfloat16* p, const float (&v)[8]) {
  uint4 raw;
  auto* b = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    b[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
  }
  *reinterpret_cast<uint4*>(p) = raw;
}

// Single-pass register-buffered row scaler for K <= 8192 (at most 4 uint4 = 32 floats per thread; safe in place!).
template <int kMaxVecsPerThread, int kTargetExp>
__global__ void scale_rows_reg_kernel(const __nv_bfloat16* __restrict__ src, std::int64_t lds,
                                      __half* __restrict__ dst, std::int64_t ldd,
                                      float* __restrict__ scales, std::int64_t rows, int k) {
  __shared__ float smem[kWarps];
  const std::int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int vecs = k >> 3;  // k / 8
  const __nv_bfloat16* sr = src + row * lds;
  __half* dr = dst + row * ldd;

  float vals[kMaxVecsPerThread][8];
  float local_max = 0.0f;
#pragma unroll
  for (int i = 0; i < kMaxVecsPerThread; ++i) {
    const int idx = tid + i * kThreads;
    if (idx < vecs) {
      load8_bf16(sr + (idx << 3), vals[i]);
#pragma unroll
      for (int j = 0; j < 8; ++j) local_max = fmaxf(local_max, fabsf(vals[i][j]));
    }
  }
  const float row_max = block_reduce_max(local_max, smem);
  float scale = 1.0f, inv_scale = 1.0f;
  compute_pow2_scales(row_max, kTargetExp, scale, inv_scale);
  if (tid == 0) scales[row] = scale;
#pragma unroll
  for (int i = 0; i < kMaxVecsPerThread; ++i) {
    const int idx = tid + i * kThreads;
    if (idx < vecs) store8_fp16(dr + (idx << 3), vals[i], inv_scale);
  }
}

// General 2-pass row scaler for K > 8192 (also safe in place: pass 1 reads all before __syncthreads()).
template <int kTargetExp>
__global__ void scale_rows_2pass_kernel(const __nv_bfloat16* __restrict__ src, std::int64_t lds,
                                        __half* __restrict__ dst, std::int64_t ldd,
                                        float* __restrict__ scales, std::int64_t rows, int k) {
  __shared__ float smem[kWarps];
  const std::int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int vecs = k >> 3;
  const __nv_bfloat16* sr = src + row * lds;
  __half* dr = dst + row * ldd;

  float local_max = 0.0f;
  for (int idx = tid; idx < vecs; idx += kThreads) {
    float v[8];
    load8_bf16(sr + (idx << 3), v);
#pragma unroll
    for (int j = 0; j < 8; ++j) local_max = fmaxf(local_max, fabsf(v[j]));
  }
  const float row_max = block_reduce_max(local_max, smem);
  float scale = 1.0f, inv_scale = 1.0f;
  compute_pow2_scales(row_max, kTargetExp, scale, inv_scale);
  if (tid == 0) scales[row] = scale;
  for (int idx = tid; idx < vecs; idx += kThreads) {
    float v[8];
    load8_bf16(sr + (idx << 3), v);
    store8_fp16(dr + (idx << 3), v, inv_scale);
  }
}

// Fused MOSS RMSNorm + modulate + pow2 FP16 row-scaling (for DiT K = 3072 -> kMaxVecsPerThread = 2).
template <int kMaxVecsPerThread, int kVT>
__global__ void rms_norm_modulate_fp16_kernel(const __nv_bfloat16* __restrict__ x, std::int64_t ldx,
                                              const __nv_bfloat16* __restrict__ weight,
                                              const __nv_bfloat16* __restrict__ mod_scale,
                                              const __nv_bfloat16* __restrict__ mod_shift,
                                              __half* __restrict__ y_f16, std::int64_t ldy,
                                              float* __restrict__ scales,
                                              __nv_bfloat16* __restrict__ y_bf16, std::int64_t ldy_bf16,
                                              std::int64_t rows, int k, float factor) {
  __shared__ float smem[kWarps];
  __shared__ float inv_rms;
  const std::int64_t row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const int vecs = k >> 3;
  const __nv_bfloat16* xr = x + row * ldx;

  // Warp 0 computes torch-exact inv_rms while all threads wait at the single __syncthreads().
  if (tid < 32) {
    const float r = kernels::detail::torch_inv_rms<kVT>(xr, k, factor, tid);
    if (tid == 0) inv_rms = r;
  }
  __syncthreads();
  const float r = inv_rms;

  float vals[kMaxVecsPerThread][8];
  float local_max = 0.0f;
#pragma unroll
  for (int i = 0; i < kMaxVecsPerThread; ++i) {
    const int idx = tid + i * kThreads;
    if (idx < vecs) {
      const int col = idx << 3;
      float xv[8], wv[8], sv[8], shv[8];
      load8_bf16(xr + col, xv);
      load8_bf16(weight + col, wv);
      load8_bf16(mod_scale + col, sv);
      load8_bf16(mod_shift + col, shv);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float y = kernels::detail::moss_modulate(xv[j], r, wv[j], sv[j], shv[j]);
        vals[i][j] = y;
        local_max = fmaxf(local_max, fabsf(y));
      }
      if (y_bf16 != nullptr) store8_bf16(y_bf16 + row * ldy_bf16 + col, vals[i]);
    }
  }
  const float row_max = block_reduce_max(local_max, smem);
  float scale = 1.0f, inv_scale = 1.0f;
  compute_pow2_scales(row_max, kActTargetExp, scale, inv_scale);
  if (tid == 0) scales[row] = scale;
  __half* dr = y_f16 + row * ldy;
#pragma unroll
  for (int i = 0; i < kMaxVecsPerThread; ++i) {
    const int idx = tid + i * kThreads;
    if (idx < vecs) store8_fp16(dr + (idx << 3), vals[i], inv_scale);
  }
}

template <int kTargetExp>
void launch_scale_rows(const char* op, const __nv_bfloat16* src, std::int64_t lds, void* dst, std::int64_t ldd,
                       float* scales, std::int64_t rows, int k, cudaStream_t stream) {
  if (rows < 0 || k <= 0 || k % 8 != 0 || lds < k || lds % 8 != 0 || ldd < k || ldd % 8 != 0) {
    throw std::invalid_argument(std::string("mi::kernels::fp16_2lvl::") + op + ": invalid shape/stride");
  }
  if (rows == 0) return;
  auto* d = static_cast<__half*>(dst);
  const auto grid = static_cast<unsigned int>(rows);
  if (k <= 2048) {
    scale_rows_reg_kernel<1, kTargetExp><<<grid, kThreads, 0, stream>>>(src, lds, d, ldd, scales, rows, k);
  } else if (k <= 4096) {
    scale_rows_reg_kernel<2, kTargetExp><<<grid, kThreads, 0, stream>>>(src, lds, d, ldd, scales, rows, k);
  } else if (k <= 8192) {
    scale_rows_reg_kernel<4, kTargetExp><<<grid, kThreads, 0, stream>>>(src, lds, d, ldd, scales, rows, k);
  } else {
    scale_rows_2pass_kernel<kTargetExp><<<grid, kThreads, 0, stream>>>(src, lds, d, ldd, scales, rows, k);
  }
  MI_CUDA_CHECK_LAUNCH();
}

std::uint16_t float_to_fp16_host(float f) {
  // IEEE-754 binary32 -> binary16 round-to-nearest-even (finite inputs).
  std::uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  const std::uint32_t sign = (u >> 16) & 0x8000u;
  const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127;
  const std::uint32_t frac = u & 0x007FFFFFu;
  if (exp == 128) return static_cast<std::uint16_t>(sign | 0x7C00u | (frac ? 0x0200u : 0u));
  if (exp > 15) return static_cast<std::uint16_t>(sign | 0x7BFFu);
  if (exp >= -14) {
    const std::uint32_t h_exp = static_cast<std::uint32_t>(exp + 15);
    const std::uint32_t round_bit = 0x00001000u;
    std::uint32_t mant = frac + (round_bit - 1u) + ((frac >> 13) & 1u);
    if (mant >= 0x00800000u) return static_cast<std::uint16_t>(sign | ((h_exp + 1u) << 10));
    return static_cast<std::uint16_t>(sign | (h_exp << 10) | (mant >> 13));
  }
  if (exp < -25) return static_cast<std::uint16_t>(sign);
  const std::uint32_t full = 0x00800000u | frac;
  const int shift = -14 - exp + 13;  // in [14, 24]
  const std::uint32_t half = std::uint32_t{1} << (shift - 1);
  const std::uint32_t lsb = (full >> shift) & 1u;
  return static_cast<std::uint16_t>(sign | ((full + (half - 1u) + lsb) >> shift));
}

float fp16_to_float_host(std::uint16_t h) {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
  const int exp = (h >> 10) & 0x1F;
  const std::uint32_t mant = h & 0x03FFu;
  if (exp == 0) {
    if (mant == 0) {
      float f = 0.0f;
      std::memcpy(&f, &sign, sizeof(f));
      return f;
    }
    const float v = std::ldexp(static_cast<float>(mant), -24);
    return (h & 0x8000u) ? -v : v;
  }
  const std::uint32_t bits = sign | (static_cast<std::uint32_t>(exp - 15 + 127) << 23) | (mant << 13);
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

float bf16_to_float_host(std::uint16_t b) {
  const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

}  // namespace

void pack_weight_bf16_to_fp16(const __nv_bfloat16* src_bf16, void* dst_f16, float* w_scale,
                              std::int64_t n, std::int64_t k, cudaStream_t stream) {
  launch_scale_rows<kWeightTargetExp>("pack_weight_bf16_to_fp16", src_bf16, k, dst_f16, k, w_scale, n, static_cast<int>(k),
                                      stream);
}

void scale_act_bf16_to_fp16(const __nv_bfloat16* src_bf16, std::int64_t ldx_in, void* dst_f16, std::int64_t ldx_out,
                            float* x_scale, std::int64_t m, int k, cudaStream_t stream) {
  launch_scale_rows<kActTargetExp>("scale_act_bf16_to_fp16", src_bf16, ldx_in, dst_f16, ldx_out, x_scale, m, k, stream);
}

void rms_norm_modulate_fp16_2lvl(const __nv_bfloat16* x, std::int64_t ldx, const __nv_bfloat16* weight,
                                 const __nv_bfloat16* mod_scale, const __nv_bfloat16* mod_shift,
                                 void* y_f16, std::int64_t ldy, float* x_scale, std::int64_t m, int k,
                                 cudaStream_t stream, __nv_bfloat16* y_bf16, std::int64_t ldy_bf16) {
  if (m < 0 || k <= 0 || k > 8192 || k % 8 != 0 || ldx < k || ldx % 8 != 0 || ldy < k || ldy % 8 != 0) {
    throw std::invalid_argument("mi::kernels::fp16_2lvl::rms_norm_modulate_fp16_2lvl: invalid shape/stride");
  }
  if (m == 0) return;
  const int bw = kernels::detail::torch_reduce_threads("fp16_2lvl::rms_norm_modulate_fp16_2lvl", m, k);
  const float factor = static_cast<float>(m) / static_cast<float>(m * k);
  const auto grid = static_cast<unsigned int>(m);
  auto* d = static_cast<__half*>(y_f16);
  const auto dispatch_vecs = [&](auto vt_tag) {
    constexpr int kVT = decltype(vt_tag)::value;
    if (k <= 2048) {
      rms_norm_modulate_fp16_kernel<1, kVT><<<grid, kThreads, 0, stream>>>(x, ldx, weight, mod_scale, mod_shift, d, ldy,
                                                                           x_scale, y_bf16, ldy_bf16, m, k, factor);
    } else if (k <= 4096) {
      rms_norm_modulate_fp16_kernel<2, kVT><<<grid, kThreads, 0, stream>>>(x, ldx, weight, mod_scale, mod_shift, d, ldy,
                                                                           x_scale, y_bf16, ldy_bf16, m, k, factor);
    } else {
      rms_norm_modulate_fp16_kernel<4, kVT><<<grid, kThreads, 0, stream>>>(x, ldx, weight, mod_scale, mod_shift, d, ldy,
                                                                           x_scale, y_bf16, ldy_bf16, m, k, factor);
    }
  };
  switch (bw) {
    case 32: dispatch_vecs(std::integral_constant<int, 1>{}); break;
    case 64: dispatch_vecs(std::integral_constant<int, 2>{}); break;
    case 128: dispatch_vecs(std::integral_constant<int, 4>{}); break;
    case 256: dispatch_vecs(std::integral_constant<int, 8>{}); break;
    case 512: dispatch_vecs(std::integral_constant<int, 16>{}); break;
    default: throw std::invalid_argument("mi::kernels::fp16_2lvl::rms_norm_modulate_fp16_2lvl: unsupported reduce width");
  }
  MI_CUDA_CHECK_LAUNCH();
}

HostPackedRow pack_row_host_oracle(std::span<const std::uint16_t> bf16_row, int target_exp, float max_ratio) {
  HostPackedRow out;
  out.fp16_bits.resize(bf16_row.size(), 0);
  if (bf16_row.empty()) return out;
  std::vector<float> abs_vals;
  abs_vals.reserve(bf16_row.size());
  for (const std::uint16_t b : bf16_row) {
    const float a = std::fabs(bf16_to_float_host(b));
    if (std::isfinite(a)) abs_vals.push_back(a);
  }
  if (abs_vals.empty()) return out;
  std::sort(abs_vals.begin(), abs_vals.end());
  const float max_abs = abs_vals.back();
  const float p95 = abs_vals[(abs_vals.size() * 95) / 100];
  float eff_max = max_abs;
  if (p95 > 0.0f && max_abs > max_ratio * p95) {
    const float thresh = max_ratio * p95;
    eff_max = p95;
    for (auto it = abs_vals.rbegin(); it != abs_vals.rend(); ++it) {
      if (*it <= thresh) {
        eff_max = *it;
        break;
      }
    }
  }
  float inv_scale = 1.0f;
  compute_pow2_scales(eff_max, target_exp, out.scale, inv_scale);
  const float limit = pow2_f32(target_exp + 1);  // e.g. 16.0 for target_exp = 3
  for (std::size_t i = 0; i < bf16_row.size(); ++i) {
    const float v = bf16_to_float_host(bf16_row[i]);
    const float sv = v * inv_scale;
    if (std::fabs(sv) >= limit) {
      out.fp16_bits[i] = 0;
      out.outliers.emplace_back(static_cast<std::int32_t>(i), v);
    } else {
      const std::uint16_t h = float_to_fp16_host(sv);
      out.fp16_bits[i] = h;
      const float recon = fp16_to_float_host(h) * out.scale;
      const float diff = v - recon;
      if (diff != 0.0f && std::fabs(diff) > 1e-6f * std::fabs(v)) {
        out.outliers.emplace_back(static_cast<std::int32_t>(i), diff);
      }
    }
  }
  return out;
}

}  // namespace mi::kernels::fp16_2lvl
