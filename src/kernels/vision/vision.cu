#include "kernels/vision/vision.h"

#include <cuda_bf16.h>

#include <stdexcept>
#include <string>

#include "core/cuda_check.h"

namespace mi::kernels::vision {
namespace {

using bf16 = __nv_bfloat16;

void require(bool ok, const char* op, const std::string& what) {
  if (!ok) throw std::invalid_argument(std::string("kernels::vision::") + op + ": " + what);
}

void check_bf16(const char* op, const char* name, const Tensor& t) {
  require(t.dtype == DType::kBF16 && t.device == Device::kCUDA, op, std::string(name) + " must be a CUDA bf16 tensor");
}

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// One block of 256 threads per row; two passes over the row (mean, then variance), as torch's fp32 accumulation does.
// Vectorized 8-bf16 (16-byte) loads/stores when cols % 8 == 0 (all Qwen3.5 vision dims: 1152).
__global__ void layer_norm_kernel(const bf16* x, const bf16* w, const bf16* b, bf16* out, int cols, float eps) {
  __shared__ float partial[8];
  const std::int64_t row = blockIdx.x;
  const bf16* xr = x + row * cols;
  bf16* yr = out + row * cols;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const bool vec8 = (cols & 7) == 0 && (reinterpret_cast<std::uintptr_t>(xr) & 15) == 0 &&
                    (reinterpret_cast<std::uintptr_t>(yr) & 15) == 0 &&
                    (reinterpret_cast<std::uintptr_t>(w) & 15) == 0 &&
                    (reinterpret_cast<std::uintptr_t>(b) & 15) == 0;

  float s = 0.0f;
  if (vec8) {
    const int n8 = cols >> 3;
    const auto* x4 = reinterpret_cast<const uint4*>(xr);
    for (int i = threadIdx.x; i < n8; i += blockDim.x) {
      const uint4 raw = x4[i];
      const auto* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(h[j]);
        s += f.x + f.y;
      }
    }
  } else {
    for (int c = threadIdx.x; c < cols; c += blockDim.x) s += __bfloat162float(xr[c]);
  }
  s = warp_sum(s);
  if (lane == 0) partial[warp] = s;
  __syncthreads();
  float total = 0.0f;
  for (int i = 0; i < 8; ++i) total += partial[i];
  const float mean = total / static_cast<float>(cols);
  __syncthreads();

  float v = 0.0f;
  if (vec8) {
    const int n8 = cols >> 3;
    const auto* x4 = reinterpret_cast<const uint4*>(xr);
    for (int i = threadIdx.x; i < n8; i += blockDim.x) {
      const uint4 raw = x4[i];
      const auto* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(h[j]);
        const float dx = f.x - mean, dy = f.y - mean;
        v += dx * dx + dy * dy;
      }
    }
  } else {
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
      const float d = __bfloat162float(xr[c]) - mean;
      v += d * d;
    }
  }
  v = warp_sum(v);
  if (lane == 0) partial[warp] = v;
  __syncthreads();
  float var = 0.0f;
  for (int i = 0; i < 8; ++i) var += partial[i];
  const float rstd = rsqrtf(var / static_cast<float>(cols) + eps);

  if (vec8) {
    const int n8 = cols >> 3;
    const auto* x4 = reinterpret_cast<const uint4*>(xr);
    const auto* w4 = reinterpret_cast<const uint4*>(w);
    const auto* b4 = reinterpret_cast<const uint4*>(b);
    auto* y4 = reinterpret_cast<uint4*>(yr);
    for (int i = threadIdx.x; i < n8; i += blockDim.x) {
      const uint4 rx = x4[i], rw = w4[i], rb = b4[i];
      const auto* hx = reinterpret_cast<const __nv_bfloat162*>(&rx);
      const auto* hw = reinterpret_cast<const __nv_bfloat162*>(&rw);
      const auto* hb = reinterpret_cast<const __nv_bfloat162*>(&rb);
      uint4 ry;
      auto* hy = reinterpret_cast<__nv_bfloat162*>(&ry);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fx = __bfloat1622float2(hx[j]);
        const float2 fw = __bfloat1622float2(hw[j]);
        const float2 fb = __bfloat1622float2(hb[j]);
        hy[j] = __floats2bfloat162_rn((fx.x - mean) * rstd * fw.x + fb.x,
                                      (fx.y - mean) * rstd * fw.y + fb.y);
      }
      y4[i] = ry;
    }
  } else {
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
      const float y = (__bfloat162float(xr[c]) - mean) * rstd * __bfloat162float(w[c]) + __bfloat162float(b[c]);
      yr[c] = __float2bfloat16(y);
    }
  }
}

template <bool kTanh>
__device__ __forceinline__ float gelu_scalar(float v) {
  if constexpr (kTanh) {
    constexpr float kBeta = 0.7978845608028654f;  // sqrt(2 / pi)
    return 0.5f * v * (1.0f + tanhf(kBeta * (v + 0.044715f * v * v * v)));
  } else {
    return 0.5f * v * (1.0f + erff(v * 0.7071067811865476f));
  }
}

template <bool kTanh>
__global__ void gelu_kernel(bf16* x, std::int64_t n) {
  const std::int64_t n8 = n >> 3;
  if ((reinterpret_cast<std::uintptr_t>(x) & 15) == 0) {
    auto* x4 = reinterpret_cast<uint4*>(x);
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n8;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
      uint4 raw = x4[i];
      auto* h = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(h[j]);
        h[j] = __floats2bfloat162_rn(gelu_scalar<kTanh>(f.x), gelu_scalar<kTanh>(f.y));
      }
      x4[i] = raw;
    }
    const std::int64_t tail_base = n8 << 3;
    for (std::int64_t i = tail_base + static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
      x[i] = __float2bfloat16(gelu_scalar<kTanh>(__bfloat162float(x[i])));
    }
    return;
  }
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    x[i] = __float2bfloat16(gelu_scalar<kTanh>(__bfloat162float(x[i])));
  }
}

// Fused bilinear pos_embed interpolation + residual add into x[patch, dim] (1 CTA per patch, 256 threads).
__global__ void add_pos_embed_kernel(bf16* x, const bf16* pos_table, const PosSample* samples, int cols) {
  const std::int64_t p = blockIdx.x;
  const PosSample s = samples[p];
  const int n8 = cols >> 3;
  auto* xr = reinterpret_cast<uint4*>(x + p * cols);
  const auto* p0 = reinterpret_cast<const uint4*>(pos_table + static_cast<std::int64_t>(s.idx[0]) * cols);
  const auto* p1 = reinterpret_cast<const uint4*>(pos_table + static_cast<std::int64_t>(s.idx[1]) * cols);
  const auto* p2 = reinterpret_cast<const uint4*>(pos_table + static_cast<std::int64_t>(s.idx[2]) * cols);
  const auto* p3 = reinterpret_cast<const uint4*>(pos_table + static_cast<std::int64_t>(s.idx[3]) * cols);
  for (int i = threadIdx.x; i < n8; i += blockDim.x) {
    uint4 rx = xr[i];
    const uint4 r0 = p0[i], r1 = p1[i], r2 = p2[i], r3 = p3[i];
    auto* hx = reinterpret_cast<__nv_bfloat162*>(&rx);
    const auto* h0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const auto* h1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const auto* h2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
    const auto* h3 = reinterpret_cast<const __nv_bfloat162*>(&r3);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 fx = __bfloat1622float2(hx[j]);
      const float2 f0 = __bfloat1622float2(h0[j]);
      const float2 f1 = __bfloat1622float2(h1[j]);
      const float2 f2 = __bfloat1622float2(h2[j]);
      const float2 f3 = __bfloat1622float2(h3[j]);
      const float px = __bfloat162float(__float2bfloat16_rn(f0.x * s.wt[0] + f1.x * s.wt[1] + f2.x * s.wt[2] + f3.x * s.wt[3]));
      const float py = __bfloat162float(__float2bfloat16_rn(f0.y * s.wt[0] + f1.y * s.wt[1] + f2.y * s.wt[2] + f3.y * s.wt[3]));
      hx[j] = __floats2bfloat162_rn(fx.x + px, fx.y + py);
    }
    xr[i] = rx;
  }
}

// grid: one block per token; block: (128 columns, 16 heads / 2) covering 3 tensors x 16 heads x 128 columns.
__global__ void qkv_rope_pad_kernel(const bf16* qkv, const float* cos, const float* sin, bf16* q, bf16* k, bf16* v) {
  constexpr int kDim = kHeads * kHeadDim;  // 1152
  constexpr int kHalf = kHeadDim / 2;      // 36
  const std::int64_t t = blockIdx.x;
  const int col = threadIdx.x;  // 0..127
  const float* ct = cos + t * kHeadDim;
  const float* st = sin + t * kHeadDim;
  for (int which = 0; which < 3; ++which) {
    bf16* dst = which == 0 ? q : which == 1 ? k : v;
    for (int h = threadIdx.y; h < kHeads; h += blockDim.y) {
      bf16* row = dst + (t * kHeads + h) * kPaddedHeadDim;
      if (col >= kHeadDim) {
        row[col] = __float2bfloat16(0.0f);
        continue;
      }
      const bf16* src = qkv + t * 3 * kDim + which * kDim + h * kHeadDim;
      const float xv = __bfloat162float(src[col]);
      if (which == 2) {
        row[col] = src[col];
        continue;
      }
      // rotate_half: cat(-x[36:], x[:36])
      const float rot = col < kHalf ? -__bfloat162float(src[col + kHalf]) : __bfloat162float(src[col - kHalf]);
      row[col] = __float2bfloat16(xv * ct[col] + rot * st[col]);
    }
  }
}

__global__ void unpad_kernel(const bf16* attn, bf16* out, std::int64_t tokens) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t n = tokens * kHeads * kHeadDim;
  if (i >= n) return;
  const std::int64_t t = i / (kHeads * kHeadDim);
  const int rem = static_cast<int>(i % (kHeads * kHeadDim));
  const int h = rem / kHeadDim, c = rem % kHeadDim;
  out[i] = attn[(t * kHeads + h) * kPaddedHeadDim + c];
}

// Plain INT8 -> BF16 dequantization (no rotation).
__global__ void dequant_plain_kernel(const std::int8_t* q, const float* scale, bf16* out, std::int64_t rows,
                                     std::int64_t k) {
  const std::int64_t n = rows * k;
  for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n;
       idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    out[idx] = __float2bfloat16(static_cast<float>(q[idx]) * scale[idx / k]);
  }
}

// Fast radix-4 Walsh-Hadamard ConvRot dequantizer in shared memory: O(g log g) instead of O(g^2) with 1 global load
// and 1 global store per element! H4[a][b] = (a + b == 3 ? -1 : +1), so (H4 / 2) * v has y[a] = 0.5*(v0+v1+v2+v3) - v[3-a].
__global__ void dequant_fwht_kernel(const std::int8_t* q, const float* scale, bf16* out,
                                    std::int64_t total_groups, std::int64_t groups_per_row, int g, int digits) {
  __shared__ float sh[1024];
  const int tid = threadIdx.x;  // 0..255
  if (g <= 256) {
    const int gpb = 256 / g;
    const int local_g = tid / g;
    const int j = tid - local_g * g;
    const int q_per_g = g >> 2;  // g / 4 butterflies per group
    const std::int64_t total_blocks = (total_groups + gpb - 1) / gpb;
    for (std::int64_t bid = blockIdx.x; bid < total_blocks; bid += gridDim.x) {
      const std::int64_t gid = bid * gpb + local_g;
      if (gid < total_groups) {
        const std::int64_t r = gid / groups_per_row;
        sh[tid] = static_cast<float>(q[gid * g + j]) * scale[r];
      }
      __syncthreads();
      for (int d = 0; d < digits; ++d) {
        if (tid < 64) {
          const int bg = tid / q_per_g;
          const int b = tid - bg * q_per_g;
          const int stride = 1 << (2 * d);
          const int blk = b / stride;
          const int off = b - blk * stride;
          const int i0 = bg * g + blk * (4 * stride) + off;
          const int i1 = i0 + stride, i2 = i1 + stride, i3 = i2 + stride;
          const float v0 = sh[i0], v1 = sh[i1], v2 = sh[i2], v3 = sh[i3];
          const float half_s = 0.5f * (v0 + v1 + v2 + v3);
          sh[i0] = half_s - v3;
          sh[i1] = half_s - v2;
          sh[i2] = half_s - v1;
          sh[i3] = half_s - v0;
        }
        __syncthreads();
      }
      if (gid < total_groups) out[gid * g + j] = __float2bfloat16(sh[tid]);
      __syncthreads();
    }
    return;
  }
  // g == 1024: 256 threads load 4 values each into sh[1024], and every thread runs 1 butterfly per stage.
  for (std::int64_t gid = blockIdx.x; gid < total_groups; gid += gridDim.x) {
    const std::int64_t r = gid / groups_per_row;
    const float s = scale[r];
    const std::int64_t base = gid * g;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int j = tid + 256 * t;
      sh[j] = static_cast<float>(q[base + j]) * s;
    }
    __syncthreads();
    for (int d = 0; d < digits; ++d) {
      const int stride = 1 << (2 * d);
      const int blk = tid / stride;
      const int off = tid - blk * stride;
      const int i0 = blk * (4 * stride) + off;
      const int i1 = i0 + stride, i2 = i1 + stride, i3 = i2 + stride;
      const float v0 = sh[i0], v1 = sh[i1], v2 = sh[i2], v3 = sh[i3];
      const float half_s = 0.5f * (v0 + v1 + v2 + v3);
      sh[i0] = half_s - v3;
      sh[i1] = half_s - v2;
      sh[i2] = half_s - v1;
      sh[i3] = half_s - v0;
      __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int j = tid + 256 * t;
      out[base + j] = __float2bfloat16(sh[j]);
    }
    __syncthreads();
  }
}

unsigned grid_for(std::int64_t n, int block) {
  const std::int64_t g = (n + block - 1) / block;
  return static_cast<unsigned>(g < 65535 * 8 ? g : 65535 * 8);
}

}  // namespace

void layer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps, const Tensor& out,
                cudaStream_t stream) {
  constexpr const char* op = "layer_norm";
  check_bf16(op, "x", x);
  check_bf16(op, "weight", weight);
  check_bf16(op, "bias", bias);
  check_bf16(op, "out", out);
  require(x.rank == 2 && out.rank == 2 && out.dim(0) == x.dim(0) && out.dim(1) == x.dim(1), op, "expected x, out [N, C]");
  require(weight.numel() == x.dim(1) && bias.numel() == x.dim(1), op, "weight and bias must have C elements");
  if (x.dim(0) == 0) return;
  layer_norm_kernel<<<static_cast<unsigned>(x.dim(0)), 256, 0, stream>>>(
      x.ptr<const bf16>(), weight.ptr<const bf16>(), bias.ptr<const bf16>(), out.ptr<bf16>(), static_cast<int>(x.dim(1)), eps);
  MI_CUDA_CHECK_LAUNCH();
}

void gelu_tanh(const Tensor& x, cudaStream_t stream) {
  check_bf16("gelu_tanh", "x", x);
  if (x.numel() == 0) return;
  gelu_kernel<true><<<grid_for(x.numel(), 256), 256, 0, stream>>>(x.ptr<bf16>(), x.numel());
  MI_CUDA_CHECK_LAUNCH();
}

void gelu_erf(const Tensor& x, cudaStream_t stream) {
  check_bf16("gelu_erf", "x", x);
  if (x.numel() == 0) return;
  gelu_kernel<false><<<grid_for(x.numel(), 256), 256, 0, stream>>>(x.ptr<bf16>(), x.numel());
  MI_CUDA_CHECK_LAUNCH();
}

void qkv_rope_pad(const Tensor& qkv, const Tensor& cos, const Tensor& sin, const Tensor& q_out, const Tensor& k_out,
                  const Tensor& v_out, cudaStream_t stream) {
  constexpr const char* op = "qkv_rope_pad";
  check_bf16(op, "qkv", qkv);
  const std::int64_t n = qkv.dim(0);
  require(qkv.rank == 2 && qkv.dim(1) == 3 * kHeads * kHeadDim, op, "expected qkv [N, 3456]");
  require(cos.dtype == DType::kF32 && sin.dtype == DType::kF32 && cos.numel() == n * kHeadDim && sin.numel() == n * kHeadDim,
          op, "expected cos, sin f32 [N, 72]");
  for (const Tensor* t : {&q_out, &k_out, &v_out}) {
    check_bf16(op, "out", *t);
    require(t->numel() == n * kHeads * kPaddedHeadDim, op, "expected outputs [N, 16, 128]");
  }
  if (n == 0) return;
  qkv_rope_pad_kernel<<<static_cast<unsigned>(n), dim3(kPaddedHeadDim, 8), 0, stream>>>(
      qkv.ptr<const bf16>(), cos.ptr<const float>(), sin.ptr<const float>(), q_out.ptr<bf16>(), k_out.ptr<bf16>(),
      v_out.ptr<bf16>());
  MI_CUDA_CHECK_LAUNCH();
}

void unpad_heads(const Tensor& attn, const Tensor& out, cudaStream_t stream) {
  constexpr const char* op = "unpad_heads";
  check_bf16(op, "attn", attn);
  check_bf16(op, "out", out);
  const std::int64_t n = attn.dim(0);
  require(attn.numel() == n * kHeads * kPaddedHeadDim && out.numel() == n * kHeads * kHeadDim, op,
          "expected attn [N, 16, 128] and out [N, 1152]");
  if (n == 0) return;
  const std::int64_t total = n * kHeads * kHeadDim;
  unpad_kernel<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(attn.ptr<const bf16>(), out.ptr<bf16>(), n);
  MI_CUDA_CHECK_LAUNCH();
}

void add_pos_embed(const Tensor& x, const Tensor& pos_table, const PosSample* samples, cudaStream_t stream) {
  constexpr const char* op = "add_pos_embed";
  check_bf16(op, "x", x);
  check_bf16(op, "pos_table", pos_table);
  require(x.rank == 2 && pos_table.rank == 2 && x.dim(1) == pos_table.dim(1) && (x.dim(1) % 8) == 0, op,
          "expected x [N, C] and pos_table [R, C] with C % 8 == 0");
  require(samples != nullptr || x.dim(0) == 0, op, "samples is null");
  if (x.dim(0) == 0) return;
  add_pos_embed_kernel<<<static_cast<unsigned>(x.dim(0)), 256, 0, stream>>>(
      x.ptr<bf16>(), pos_table.ptr<const bf16>(), samples, static_cast<int>(x.dim(1)));
  MI_CUDA_CHECK_LAUNCH();
}

void dequantize_convrot(const Tensor& q, const Tensor& scale, int g, const Tensor& out, cudaStream_t stream) {
  constexpr const char* op = "dequantize_convrot";
  require(q.dtype == DType::kI8 && q.rank == 2, op, "expected q i8 [N, K]");
  require(scale.dtype == DType::kF32 && scale.numel() == q.dim(0), op, "expected scale f32 [N]");
  check_bf16(op, "out", out);
  require(out.numel() == q.numel(), op, "out must have N * K elements");
  int digits = 0;
  if (g != 0) {
    for (int v = g; v > 1; v >>= 2) ++digits;
    require(g <= 1024 && (1 << (2 * digits)) == g && q.dim(1) % g == 0, op, "group must be a power of 4 <= 1024 dividing K");
  }
  if (q.numel() == 0) return;
  if (g == 0) {
    dequant_plain_kernel<<<grid_for(q.numel(), 256), 256, 0, stream>>>(q.ptr<const std::int8_t>(), scale.ptr<const float>(),
                                                                       out.ptr<bf16>(), q.dim(0), q.dim(1));
  } else {
    const std::int64_t groups_per_row = q.dim(1) / g;
    const std::int64_t total_groups = q.dim(0) * groups_per_row;
    const std::int64_t gpb = g <= 256 ? 256 / g : 1;
    const std::int64_t blocks = std::min<std::int64_t>((total_groups + gpb - 1) / gpb, 65535 * 8);
    dequant_fwht_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
        q.ptr<const std::int8_t>(), scale.ptr<const float>(), out.ptr<bf16>(), total_groups, groups_per_row, g, digits);
  }
  MI_CUDA_CHECK_LAUNCH();
}

}  // namespace mi::kernels::vision
