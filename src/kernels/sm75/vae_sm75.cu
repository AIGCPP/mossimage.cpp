// sm_7x (Turing sm_75 & Volta sm_70) VAE kernels: the reference decoder's convolutions and mid-block attention are
// TF32 tensor-core kernels (CUTLASS implicit GEMM with cp.async, and a TF32 m16n8k8 FlashAttention), neither of which
// exists on compute capability 7.x. Here we use CUTLASS 2.x OpClassSimt implicit GEMM (128x128x8 / 128x32x8, 0
// workspace, BiasThenResidual) for both stride-1 and stride-2 fp32 convolutions, and descriptor-cached cuBLASLt fp32
// slab attention for mid_attention, keeping handwritten SIMT fallbacks for unaligned test shapes and standalone
// no-workspace attention_fp32 calls.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "core/cuda_check.h"
#include "kernels/sm75/sm75.h"
#include "kernels/vae/conv2d_epilogue.cuh"

#include "cutlass/conv/conv2d_problem_size.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"
#include "cutlass/conv/kernel/default_conv2d_fprop_with_broadcast.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"

namespace mi::kernels::sm75 {
namespace {

bool aligned16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0; }

// ---- CUTLASS SIMT implicit GEMM fp32 conv2d (compiles for both sm_70 and sm_75, zero workspace) ----
using cutlass::gemm::GemmShape;
using NhwcLayout = cutlass::layout::TensorNHWC;

template <int N, int WarpN, cutlass::conv::StrideSupport kStride, cutlass::conv::IteratorAlgorithm kIter>
struct SimtConvConfig {
  using Kernel = typename cutlass::conv::kernel::DefaultConv2dFpropWithBroadcast<
      float, NhwcLayout, float, NhwcLayout, float, NhwcLayout, float, cutlass::arch::OpClassSimt, cutlass::arch::Sm70,
      GemmShape<128, N, 8>, GemmShape<32, WarpN, 8>, GemmShape<1, 1, 1>, vae::detail::BiasThenResidual<float, 1>,
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4>, 2, cutlass::arch::OpMultiplyAdd, kIter, kStride,
      4, 4>::Kernel;
  using Op = cutlass::conv::device::ImplicitGemmConvolution<Kernel>;
};

using ConvUnityWide =
    SimtConvConfig<128, 64, cutlass::conv::StrideSupport::kUnity, cutlass::conv::IteratorAlgorithm::kOptimized>;
using ConvUnityNarrow =
    SimtConvConfig<32, 32, cutlass::conv::StrideSupport::kUnity, cutlass::conv::IteratorAlgorithm::kOptimized>;
using ConvStridedWide =
    SimtConvConfig<128, 64, cutlass::conv::StrideSupport::kStrided, cutlass::conv::IteratorAlgorithm::kOptimized>;
using ConvStridedNarrow =
    SimtConvConfig<32, 32, cutlass::conv::StrideSupport::kStrided, cutlass::conv::IteratorAlgorithm::kOptimized>;

template <typename Cfg>
bool try_run_cutlass_conv(const Tensor& x, const Tensor& w, const Tensor& bias, const Tensor* residual,
                          const Tensor& y, int stride, cudaStream_t stream) {
  const int n = static_cast<int>(x.dim(0)), h = static_cast<int>(x.dim(1)), width = static_cast<int>(x.dim(2));
  const int c = static_cast<int>(x.dim(3)), k = static_cast<int>(w.dim(0)), r = static_cast<int>(w.dim(1));
  const int p = static_cast<int>(y.dim(1)), q = static_cast<int>(y.dim(2));
  if ((c & 3) != 0 || !aligned16(x.data) || !aligned16(w.data)) return false;
  const int pad = stride == 1 ? (r - 1) / 2 : 0;
  const cutlass::conv::Conv2dProblemSize ps(n, h, width, c, k, r, r, p, q, pad, pad, stride, stride, 1, 1,
                                            cutlass::conv::Mode::kCrossCorrelation, 1, 1);
  const cutlass::TensorRef<float, NhwcLayout> rx(x.ptr<float>(), NhwcLayout::packed({n, h, width, c}));
  const cutlass::TensorRef<float, NhwcLayout> rw(w.ptr<float>(), NhwcLayout::packed({k, r, r, c}));
  const cutlass::TensorRef<float, NhwcLayout> ry(y.ptr<float>(), NhwcLayout::packed({n, p, q, k}));
  const cutlass::TensorRef<float, NhwcLayout> rr(residual ? residual->ptr<float>() : y.ptr<float>(), ry.layout());
  const typename Cfg::Op::EpilogueOutputOp::Params epi(1.f, residual ? 1.f : 0.f);
  const typename Cfg::Op::Arguments args(ps, rx, rw, rr, ry, epi, cutlass::conv::SplitKMode::kSerial, bias.data,
                                         nullptr, 0, 0);
  if (Cfg::Op::can_implement(args) != cutlass::Status::kSuccess) return false;
  if (Cfg::Op::get_workspace_size(args) != 0) return false;
  typename Cfg::Op op;
  const cutlass::Status init_st = op.initialize(args, nullptr, stream);
  if (init_st != cutlass::Status::kSuccess) {
    throw std::runtime_error(std::string("sm75::vae_conv2d: CUTLASS initialize failed: ") +
                             cutlassGetStatusString(init_st));
  }
  const cutlass::Status run_st = op.run(stream);
  if (run_st != cutlass::Status::kSuccess) {
    throw std::runtime_error(std::string("sm75::vae_conv2d: CUTLASS run failed: ") + cutlassGetStatusString(run_st));
  }
  MI_CUDA_CHECK_LAUNCH();
  return true;
}

// ---- Descriptor-cached cuBLASLt FP32 slab attention (shared by sm_70 and sm_75 mid_attention) ----
constexpr std::size_t kSlabScoresBytes = std::size_t{64} << 20;
constexpr std::size_t kSlabLtBytes = std::size_t{8} << 20;
constexpr int kSoftmaxThreads = 256;

int slab_rows(std::int64_t length) {
  if (length <= 0) return 0;
  return static_cast<int>(std::min<std::int64_t>(
      length, std::max<std::int64_t>(
                  1, std::min<std::int64_t>(2048, kSlabScoresBytes / (static_cast<std::size_t>(length) * sizeof(float))))));
}

std::size_t slab_score_bytes(std::int64_t length) {
  const auto bytes = static_cast<std::size_t>(slab_rows(length)) * static_cast<std::size_t>(length) * sizeof(float);
  return (bytes + 255) / 256 * 256;
}

__global__ void softmax_f32_sm7x_kernel(float* __restrict__ scores, int columns) {
  __shared__ float partial[8];
  float* row = scores + static_cast<std::int64_t>(blockIdx.x) * columns;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const bool vec4 = (columns & 3) == 0 && (reinterpret_cast<std::uintptr_t>(row) & 15u) == 0;
  float value = -INFINITY;
  if (vec4) {
    const int c4 = columns >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int c = tid; c < c4; c += kSoftmaxThreads) {
      const float4 v = row4[c];
      value = fmaxf(value, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
  } else {
    for (int c = tid; c < columns; c += kSoftmaxThreads) value = fmaxf(value, row[c]);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, d));
  if (lane == 0) partial[warp] = value;
  __syncthreads();
  value = lane < 8 ? partial[lane] : -INFINITY;
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, d));
  const float maximum = value;
  __syncthreads();
  float sum = 0.f;
  if (vec4) {
    const int c4 = columns >> 2;
    float4* row4 = reinterpret_cast<float4*>(row);
    for (int c = tid; c < c4; c += kSoftmaxThreads) {
      float4 v = row4[c];
      v.x = expf(v.x - maximum);
      v.y = expf(v.y - maximum);
      v.z = expf(v.z - maximum);
      v.w = expf(v.w - maximum);
      row4[c] = v;
      sum += (v.x + v.y) + (v.z + v.w);
    }
  } else {
    for (int c = tid; c < columns; c += kSoftmaxThreads) {
      const float p = expf(row[c] - maximum);
      row[c] = p;
      sum += p;
    }
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
  if (lane == 0) partial[warp] = sum;
  __syncthreads();
  sum = lane < 8 ? partial[lane] : 0.f;
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
  const float inv = 1.f / sum;
  if (vec4) {
    const int c4 = columns >> 2;
    float4* row4 = reinterpret_cast<float4*>(row);
    for (int c = tid; c < c4; c += kSoftmaxThreads) {
      float4 v = row4[c];
      v.x *= inv;
      v.y *= inv;
      v.z *= inv;
      v.w *= inv;
      row4[c] = v;
    }
  } else {
    for (int c = tid; c < columns; c += kSoftmaxThreads) row[c] *= inv;
  }
}

void check_lt(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("sm75::vae_attention_fp32: cuBLASLt ") + what + " failed (status " +
                             std::to_string(static_cast<int>(status)) + ")");
  }
}

struct LtPlanKey {
  int device = 0;
  int m = 0, n = 0, k = 0;
  std::int64_t lda = 0, ldb = 0, ldc = 0;
  bool transpose_a = false;
  bool operator==(const LtPlanKey& o) const = default;
};

struct LtPlanKeyHash {
  std::size_t operator()(const LtPlanKey& k) const noexcept {
    std::size_t h = std::hash<int>{}(k.device);
    auto mix = [&](std::uint64_t v) { h ^= std::hash<std::uint64_t>{}(v) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); };
    mix(static_cast<std::uint64_t>(k.m));
    mix(static_cast<std::uint64_t>(k.n));
    mix(static_cast<std::uint64_t>(k.k));
    mix(static_cast<std::uint64_t>(k.lda));
    mix(static_cast<std::uint64_t>(k.ldb));
    mix(static_cast<std::uint64_t>(k.ldc));
    mix(k.transpose_a ? 1ull : 0ull);
    return h;
  }
};

struct CachedLtMatmul {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  cublasLtMatmulAlgo_t algo{};

  CachedLtMatmul() = default;
  CachedLtMatmul(const CachedLtMatmul&) = delete;
  CachedLtMatmul& operator=(const CachedLtMatmul&) = delete;
  ~CachedLtMatmul() {
    if (c) cublasLtMatrixLayoutDestroy(c);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (desc) cublasLtMatmulDescDestroy(desc);
  }

  void run(cublasLtHandle_t lt, const float* ap, const float* bp, float* cp, float alpha, void* workspace,
           cudaStream_t stream) const {
    const float beta = 0.f;
    check_lt(cublasLtMatmul(lt, desc, &alpha, ap, a, bp, b, &beta, cp, c, cp, c, &algo, workspace, kSlabLtBytes, stream),
             "matmul");
  }
};

std::shared_ptr<const CachedLtMatmul> get_lt_matmul(cublasLtHandle_t lt, int device, int m, int n, int k,
                                                    std::int64_t lda, std::int64_t ldb, std::int64_t ldc,
                                                    bool transpose_a) {
  constexpr std::size_t kMaxEntries = 64;
  static std::mutex mu;
  static std::list<std::pair<LtPlanKey, std::shared_ptr<const CachedLtMatmul>>> lru;
  static std::unordered_map<LtPlanKey, decltype(lru)::iterator, LtPlanKeyHash> index;

  const LtPlanKey key{device, m, n, k, lda, ldb, ldc, transpose_a};
  {
    std::lock_guard<std::mutex> lock(mu);
    auto it = index.find(key);
    if (it != index.end()) {
      lru.splice(lru.begin(), lru, it->second);
      return it->second->second;
    }
  }

  auto plan = std::make_shared<CachedLtMatmul>();
  cublasLtMatmulPreference_t pref = nullptr;
  struct PrefGuard {
    cublasLtMatmulPreference_t* p;
    ~PrefGuard() {
      if (*p) cublasLtMatmulPreferenceDestroy(*p);
    }
  } guard{&pref};
  check_lt(cublasLtMatmulDescCreate(&plan->desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "descriptor");
  const cublasOperation_t op = transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  check_lt(cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_TRANSA, &op, sizeof(op)), "transpose");
  check_lt(cublasLtMatrixLayoutCreate(&plan->a, CUDA_R_32F, transpose_a ? k : n, transpose_a ? n : k, lda), "A layout");
  check_lt(cublasLtMatrixLayoutCreate(&plan->b, CUDA_R_32F, k, m, ldb), "B layout");
  check_lt(cublasLtMatrixLayoutCreate(&plan->c, CUDA_R_32F, n, m, ldc), "C layout");
  check_lt(cublasLtMatmulPreferenceCreate(&pref), "preference");
  check_lt(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &kSlabLtBytes,
                                                sizeof(kSlabLtBytes)),
           "workspace");
  cublasLtMatmulHeuristicResult_t result{};
  int found = 0;
  check_lt(cublasLtMatmulAlgoGetHeuristic(lt, plan->desc, plan->a, plan->b, plan->c, plan->c, pref, 1, &result, &found),
           "heuristic");
  if (found == 0) throw std::runtime_error("sm75::vae_attention_fp32: no fp32 GEMM algorithm");
  plan->algo = result.algo;

  std::lock_guard<std::mutex> lock(mu);
  auto it = index.find(key);
  if (it != index.end()) {
    lru.splice(lru.begin(), lru, it->second);
    return it->second->second;
  }
  lru.emplace_front(key, plan);
  index.emplace(key, lru.begin());
  if (lru.size() > kMaxEntries) {
    index.erase(lru.back().first);
    lru.pop_back();
  }
  return plan;
}

// ---------------------------------------------------------------- conv2d (NHWC, KRSC filters, stride 1, pad R/2)
// One block: an 8x8 output tile of 32 output channels. Input channels are walked in groups of 8 through shared memory
// (the input patch and the weights they multiply), each thread accumulating 2 pixels x 16 channels.
constexpr int kTW = 8, kTH = 16, kTK = 32, kTC = 8;
constexpr int kPX = kTW + 2, kPY = kTH + 2;
constexpr int kConvThreads = 128;  // each thread computes two output pixels with the same weights

__global__ void conv2d_f32_sm75(const float* __restrict__ x, const float* __restrict__ w,
                                const float* __restrict__ bias, const float* __restrict__ residual,
                                float* __restrict__ y, int H, int W, int C, int K, int R, int kb_count) {
  __shared__ __align__(16) float xs[kPY * kPX * kTC];
  __shared__ __align__(16) float ws[kTK * 9 * kTC];
  const int n = blockIdx.z / kb_count;
  const int kb = blockIdx.z % kb_count;
  const int ox0 = blockIdx.x * kTW, oy0 = blockIdx.y * kTH;
  const int pad = (R - 1) / 2;
  const int tid = threadIdx.x;
  const int pixel = tid >> 1;      // 0..63; the second pixel is eight rows below
  const int cg = (tid & 1) * 16;   // first / second 16 output channels
  const int py = pixel / kTW, px = pixel % kTW;
  float4 acc[2][16];
#pragma unroll
  for (int q = 0; q < 2; ++q) {
#pragma unroll
    for (int ch = 0; ch < 16; ++ch) acc[q][ch] = make_float4(0.f, 0.f, 0.f, 0.f);
  }

  for (int c0 = 0; c0 < C; c0 += kTC) {
    for (int i = tid; i < kPY * kPX * kTC; i += kConvThreads) {
      const int cc = i % kTC, p = i / kTC;
      const int yy = p / kPX, xx = p % kPX;
      const int gy = oy0 - pad + yy, gx = ox0 - pad + xx, gc = c0 + cc;
      xs[i] = (gy >= 0 && gy < H && gx >= 0 && gx < W && gc < C)
                  ? x[((static_cast<std::int64_t>(n) * H + gy) * W + gx) * C + gc]
                  : 0.f;
    }
    for (int i = tid; i < kTK * 9 * kTC; i += kConvThreads) {
      const int cc = i % kTC, t = i / kTC, rs = t % 9, kk = t / 9;
      const int kch = kb * kTK + kk, gc = c0 + cc;
      // The tile holds 9 taps; a 1x1 filter (R = 1) has one, and reading the other 8 would run past the end of w.
      ws[i] = (kch < K && gc < C && rs < R * R)
                  ? w[(static_cast<std::int64_t>(kch) * R + rs / R) * R * C + (rs % R) * C + gc]
                  : 0.f;
    }
    __syncthreads();
    // Four input channels at a time: one float4 shared load per (channel, tap) feeds four FMAs into each of the two
    // pixels' float4 accumulators, so the weight tile is loaded for two output pixels at once.
    for (int cc4 = 0; cc4 < kTC; cc4 += 4) {
      if (c0 + cc4 + 3 < C) {
        for (int r = 0; r < R; ++r) {
          for (int s = 0; s < R; ++s) {
            const float4 xv0 = *reinterpret_cast<const float4*>(&xs[((py + r) * kPX + (px + s)) * kTC + cc4]);
            const float4 xv1 = *reinterpret_cast<const float4*>(&xs[((py + 8 + r) * kPX + (px + s)) * kTC + cc4]);
#pragma unroll
            for (int ch = 0; ch < 16; ++ch) {
              const float4 wv = *reinterpret_cast<const float4*>(&ws[((cg + ch) * 9 + r * R + s) * kTC + cc4]);
              acc[0][ch].x += xv0.x * wv.x;
              acc[0][ch].y += xv0.y * wv.y;
              acc[0][ch].z += xv0.z * wv.z;
              acc[0][ch].w += xv0.w * wv.w;
              acc[1][ch].x += xv1.x * wv.x;
              acc[1][ch].y += xv1.y * wv.y;
              acc[1][ch].z += xv1.z * wv.z;
              acc[1][ch].w += xv1.w * wv.w;
            }
          }
        }
      } else {
        for (int t = cc4; t < kTC && c0 + t < C; ++t) {
          for (int r = 0; r < R; ++r) {
            for (int s = 0; s < R; ++s) {
              const float xv0 = xs[((py + r) * kPX + (px + s)) * kTC + t];
              const float xv1 = xs[((py + 8 + r) * kPX + (px + s)) * kTC + t];
#pragma unroll
              for (int ch = 0; ch < 16; ++ch) {
                const float v = ws[((cg + ch) * 9 + r * R + s) * kTC + t];
                acc[0][ch].x += xv0 * v;
                acc[1][ch].x += xv1 * v;
              }
            }
          }
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int q = 0; q < 2; ++q) {
    const int ox = ox0 + px, oy = oy0 + py + q * 8;
    if (ox >= W || oy >= H) continue;
    float h[16];
#pragma unroll
    for (int ch = 0; ch < 16; ++ch) h[ch] = (acc[q][ch].x + acc[q][ch].y) + (acc[q][ch].z + acc[q][ch].w);
    const std::int64_t out_base = ((static_cast<std::int64_t>(n) * H + oy) * W + ox) * K;
    if ((K & 3) == 0 && kb * kTK + cg + 16 <= K) {
      const int kch = kb * kTK + cg;
#pragma unroll
      for (int ch = 0; ch < 16; ch += 4) {
        const float4 b = *reinterpret_cast<const float4*>(&bias[kch + ch]);
        float4 v = make_float4(h[ch] + b.x, h[ch + 1] + b.y, h[ch + 2] + b.z, h[ch + 3] + b.w);
        if (residual != nullptr) {
          const float4 r4 = *reinterpret_cast<const float4*>(&residual[out_base + kch + ch]);
          v.x += r4.x;
          v.y += r4.y;
          v.z += r4.z;
          v.w += r4.w;
        }
        *reinterpret_cast<float4*>(&y[out_base + kch + ch]) = v;
      }
    } else {
#pragma unroll
      for (int ch = 0; ch < 16; ++ch) {
        const int kch = kb * kTK + cg + ch;
        if (kch >= K) break;
        float v = h[ch] + bias[kch];
        if (residual != nullptr) v += residual[out_base + kch];
        y[out_base + kch] = v;
      }
    }
  }
}

// ---------------------------------------------------------------- mid-block attention (single head, fp32)
// One warp per row read K and V from global memory in full for every query row: at a 1024^2 latent (16384 tokens) that
// is 8 TB of reads and 5.4 s on an RTX 2080. This version keeps 32 query rows per block in registers (four per warp)
// and stages the K and V tiles once per block in shared memory, so every tile is read L/32 times instead of L times.
// D is a multiple of 32 (384 or 512); the online softmax keeps the same key order, so the output bits are unchanged.
constexpr int kAttnWarps = 8;
constexpr int kAttnRowsPerWarp = 4;
constexpr int kAttnRows = kAttnWarps * kAttnRowsPerWarp;  // 32 query rows per block
constexpr int kAttnTile = 8;                              // keys per staged tile

// LANES is D/32 at compile time, so the per-row register arrays keep their indices in registers; a runtime lane count
// would place them in local memory and cost an order of magnitude.
template <int LANES>
__global__ void attention_f32_sm75_t(const float* __restrict__ q, const float* __restrict__ k,
                                     const float* __restrict__ v, float* __restrict__ o, int L, int q_rows,
                                     int k_rows, int v_rows, std::int64_t q_batch, std::int64_t k_batch,
                                     std::int64_t v_batch, std::int64_t o_batch, float scale) {
  constexpr int kD = LANES * 32;
  extern __shared__ __align__(16) float smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int tid = threadIdx.x;
  const int b = blockIdx.y;
  const int row0 = blockIdx.x * kAttnRows + warp * kAttnRowsPerWarp;
  float qreg[kAttnRowsPerWarp][LANES];
  float oacc[kAttnRowsPerWarp][LANES];
  float m[kAttnRowsPerWarp], s[kAttnRowsPerWarp];
#pragma unroll
  for (int r = 0; r < kAttnRowsPerWarp; ++r) {
    const bool valid = row0 + r < L;
    const float* qrow = q + static_cast<std::int64_t>(b) * q_batch + static_cast<std::int64_t>(row0 + r) * q_rows;
    m[r] = -1e30f;
    s[r] = 0.f;
#pragma unroll
    for (int i = 0; i < LANES; ++i) {
      qreg[r][i] = valid ? qrow[lane + 32 * i] : 0.f;
      oacc[r][i] = 0.f;
    }
  }
  const float* kbase = k + static_cast<std::int64_t>(b) * k_batch;
  const float* vbase = v + static_cast<std::int64_t>(b) * v_batch;
  float* ktile = smem;
  float* vtile = smem + kAttnTile * kD;
  for (int j0 = 0; j0 < L; j0 += kAttnTile) {
    for (int idx = tid; idx < kAttnTile * kD; idx += kAttnWarps * 32) {
      const int jj = idx / kD, d = idx % kD;
      const int key = j0 + jj;
      const bool valid = key < L;
      ktile[idx] = valid ? kbase[static_cast<std::int64_t>(key) * k_rows + d] : 0.f;
      vtile[idx] = valid ? vbase[static_cast<std::int64_t>(key) * v_rows + d] : 0.f;
    }
    __syncthreads();
    const int jn = min(kAttnTile, L - j0);
    for (int jj = 0; jj < jn; ++jj) {
      const float* krow = ktile + jj * kD;
      const float* vrow = vtile + jj * kD;
#pragma unroll
      for (int r = 0; r < kAttnRowsPerWarp; ++r) {
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < LANES; ++i) dot += qreg[r][i] * krow[lane + 32 * i];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        dot *= scale;
        const float mn = fmaxf(m[r], dot);
        const float alpha = (m[r] > -1e29f) ? expf(m[r] - mn) : 0.f;
        const float p = expf(dot - mn);
        s[r] = s[r] * alpha + p;
#pragma unroll
        for (int i = 0; i < LANES; ++i) oacc[r][i] = oacc[r][i] * alpha + p * vrow[lane + 32 * i];
        m[r] = mn;
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < kAttnRowsPerWarp; ++r) {
    if (row0 + r >= L) continue;
    const float inv = 1.f / s[r];
    float* orow = o + static_cast<std::int64_t>(b) * o_batch + static_cast<std::int64_t>(row0 + r) * kD;
    for (int i = 0; i < LANES; ++i) orow[lane + 32 * i] = oacc[r][i] * inv;
  }
}
}  // namespace

void vae_conv2d(const Tensor& x, const Tensor& w, const Tensor& bias, const Tensor* residual, const Tensor& y,
                cudaStream_t stream) {
  if (x.numel() == 0 || y.numel() == 0) return;
  const int K = static_cast<int>(w.dim(0));
  if (K >= 64 ? try_run_cutlass_conv<ConvUnityWide>(x, w, bias, residual, y, 1, stream)
              : try_run_cutlass_conv<ConvUnityNarrow>(x, w, bias, residual, y, 1, stream)) {
    return;
  }
  const int H = static_cast<int>(x.dim(1)), W = static_cast<int>(x.dim(2)), C = static_cast<int>(x.dim(3));
  const int R = static_cast<int>(w.dim(1));
  const int kb_count = (K + kTK - 1) / kTK;
  const dim3 grid(static_cast<unsigned>((W + kTW - 1) / kTW), static_cast<unsigned>((H + kTH - 1) / kTH),
                  static_cast<unsigned>(x.dim(0) * kb_count));
  conv2d_f32_sm75<<<grid, kConvThreads, 0, stream>>>(
      x.ptr<float>(), w.ptr<float>(), bias.ptr<float>(), residual != nullptr ? residual->ptr<float>() : nullptr,
      y.ptr<float>(), H, W, C, K, R, kb_count);
  MI_CUDA_CHECK_LAUNCH();
}


// ---------------------------------------------------------------- stride-2 downsample conv (VAE encoder)
// Same layout as conv2d_f32_sm75 (one block: an 8x8 output tile of 32 output channels, input channels in groups of 8),
// with the encoder's Downsample2D semantics: out[i,j] accumulates the 3x3 window at (2i, 2j) of the input, treating the
// input as zero outside [0,H) x [0,W) (the reference pads one row/column at the bottom/right, nothing at the top/left).
constexpr int kDownTW = 8, kDownTH = 8, kDownTC = 8;
constexpr int kDownPX = kDownTW * 2 + 2;  // 18
constexpr int kDownPY = kDownTH * 2 + 2;

__global__ void conv2d_down_f32_sm75(const float* __restrict__ x, const float* __restrict__ w,
                                     const float* __restrict__ bias, float* __restrict__ y, int H, int W, int C, int K,
                                     int P, int Q, int kb_count) {
  __shared__ float xs[kDownPY * kDownPX * kDownTC];
  __shared__ float ws[kTK * 9 * kDownTC];
  const int n = blockIdx.z / kb_count;
  const int kb = blockIdx.z % kb_count;
  const int ox0 = blockIdx.x * kDownTW, oy0 = blockIdx.y * kDownTH;
  const int tid = threadIdx.x;
  const int pixel = tid >> 1;
  const int cg = (tid & 1) * 16;
  const int py = pixel / kDownTW, px = pixel % kDownTW;
  float acc[16] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int c0 = 0; c0 < C; c0 += kDownTC) {
    for (int i = tid; i < kDownPY * kDownPX * kDownTC; i += kConvThreads) {
      const int cc = i % kDownTC, p = i / kDownTC;
      const int yy = p / kDownPX, xx = p % kDownPX;
      const int gy = oy0 * 2 + yy, gx = ox0 * 2 + xx, gc = c0 + cc;
      xs[i] = (gy < H && gx < W && gc < C) ? x[((static_cast<std::int64_t>(n) * H + gy) * W + gx) * C + gc] : 0.f;
    }
    for (int i = tid; i < kTK * 9 * kDownTC; i += kConvThreads) {
      const int cc = i % kDownTC, t = i / kDownTC, rs = t % 9, kk = t / 9;
      const int kch = kb * kTK + kk, gc = c0 + cc;
      ws[i] = (kch < K && gc < C) ? w[(static_cast<std::int64_t>(kch) * 3 + rs / 3) * 3 * C + (rs % 3) * C + gc] : 0.f;
    }
    __syncthreads();
    for (int cc = 0; cc < kDownTC; ++cc) {
      if (c0 + cc >= C) break;
      for (int r = 0; r < 3; ++r) {
        for (int s = 0; s < 3; ++s) {
          const float xv = xs[((py * 2 + r) * kDownPX + (px * 2 + s)) * kDownTC + cc];
#pragma unroll
          for (int ch = 0; ch < 16; ++ch) acc[ch] += xv * ws[((cg + ch) * 9 + r * 3 + s) * kDownTC + cc];
        }
      }
    }
    __syncthreads();
  }

  const int ox = ox0 + px, oy = oy0 + py;
  if (ox >= Q || oy >= P) return;
#pragma unroll
  for (int ch = 0; ch < 16; ++ch) {
    const int kch = kb * kTK + cg + ch;
    if (kch >= K) break;
    const std::int64_t idx = ((static_cast<std::int64_t>(n) * P + oy) * Q + ox) * K + kch;
    y[idx] = acc[ch] + bias[kch];
  }
}
void vae_conv2d_down(const Tensor& x, const Tensor& w, const Tensor& bias, const Tensor& y, cudaStream_t stream) {
  if (x.numel() == 0 || y.numel() == 0) return;
  const int K = static_cast<int>(w.dim(0));
  if (K >= 64 ? try_run_cutlass_conv<ConvStridedWide>(x, w, bias, nullptr, y, 2, stream)
              : try_run_cutlass_conv<ConvStridedNarrow>(x, w, bias, nullptr, y, 2, stream)) {
    return;
  }
  const int H = static_cast<int>(x.dim(1)), W = static_cast<int>(x.dim(2)), C = static_cast<int>(x.dim(3));
  const int P = static_cast<int>(y.dim(1)), Q = static_cast<int>(y.dim(2));
  const int kb_count = (K + kTK - 1) / kTK;
  const dim3 grid(static_cast<unsigned>((Q + kDownTW - 1) / kDownTW), static_cast<unsigned>((P + kDownTH - 1) / kDownTH),
                  static_cast<unsigned>(x.dim(0) * kb_count));
  conv2d_down_f32_sm75<<<grid, kConvThreads, 0, stream>>>(x.ptr<float>(), w.ptr<float>(), bias.ptr<float>(),
                                                          y.ptr<float>(), H, W, C, K, P, Q, kb_count);
  MI_CUDA_CHECK_LAUNCH();
}
// Generic fallback (any D that is a multiple of 32): one warp per query row, the lane holds D/32 elements. Slow at long
// sequences, used only for head dimensions the register-tiled kernel does not instantiate (the checks' tiny shapes).
__global__ void attention_f32_sm75_dyn(const float* __restrict__ q, const float* __restrict__ k,
                                       const float* __restrict__ v, float* __restrict__ o, int L, int D, int q_rows,
                                       int k_rows, int v_rows, std::int64_t q_batch, std::int64_t k_batch,
                                       std::int64_t v_batch, std::int64_t o_batch, float scale) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int row = blockIdx.x * 4 + warp;
  if (row >= L) return;
  const int nlanes = D / 32;
  const int b = blockIdx.y;
  const float* qrow = q + static_cast<std::int64_t>(b) * q_batch + static_cast<std::int64_t>(row) * q_rows;
  float qreg[16];
  float oacc[16];
  for (int i = 0; i < nlanes; ++i) {
    qreg[i] = qrow[lane + 32 * i];
    oacc[i] = 0.f;
  }
  float m = -1e30f, s = 0.f;
  for (int j = 0; j < L; ++j) {
    const float* krow = k + static_cast<std::int64_t>(b) * k_batch + static_cast<std::int64_t>(j) * k_rows;
    float dot = 0.f;
    for (int i = 0; i < nlanes; ++i) dot += qreg[i] * krow[lane + 32 * i];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
    dot *= scale;
    const float mn = fmaxf(m, dot);
    const float alpha = (m > -1e29f) ? expf(m - mn) : 0.f;
    const float p = expf(dot - mn);
    s = s * alpha + p;
    const float* vrow = v + static_cast<std::int64_t>(b) * v_batch + static_cast<std::int64_t>(j) * v_rows;
    for (int i = 0; i < nlanes; ++i) oacc[i] = oacc[i] * alpha + p * vrow[lane + 32 * i];
    m = mn;
  }
  const float inv = 1.f / s;
  float* orow = o + static_cast<std::int64_t>(b) * o_batch + static_cast<std::int64_t>(row) * D;
  for (int i = 0; i < nlanes; ++i) orow[lane + 32 * i] = oacc[i] * inv;
}

std::size_t vae_attention_workspace_bytes(std::int64_t length) {
  return length > 0 ? slab_score_bytes(length) + kSlabLtBytes + 256 : 0;
}

void vae_attention_fp32(cublasLtHandle_t lt, const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& out,
                        float scale, void* workspace, std::size_t workspace_bytes, cudaStream_t stream) {
  const int length = static_cast<int>(q.dim(1)), dim = static_cast<int>(q.dim(2));
  if (length == 0 || q.dim(0) == 0) return;
  if (workspace == nullptr || workspace_bytes < vae_attention_workspace_bytes(length) ||
      reinterpret_cast<std::uintptr_t>(workspace) % 16 != 0) {
    throw std::invalid_argument("sm75::vae_attention_fp32: workspace too small or not 16-byte aligned");
  }
  int device = 0;
  MI_CUDA_CHECK(cudaGetDevice(&device));
  const auto padding = (256 - reinterpret_cast<std::uintptr_t>(workspace) % 256) % 256;
  auto* aligned = static_cast<char*>(workspace) + padding;
  auto* scores = reinterpret_cast<float*>(aligned);
  void* scratch = aligned + slab_score_bytes(length);
  const int chunk = slab_rows(length), tail = length % chunk;
  const auto qk = get_lt_matmul(lt, device, chunk, length, dim, k.stride[1], q.stride[1], length, true);
  const auto pv = get_lt_matmul(lt, device, chunk, dim, length, v.stride[1], length, out.stride[1], false);
  std::shared_ptr<const CachedLtMatmul> tail_qk, tail_pv;
  if (tail != 0) {
    tail_qk = get_lt_matmul(lt, device, tail, length, dim, k.stride[1], q.stride[1], length, true);
    tail_pv = get_lt_matmul(lt, device, tail, dim, length, v.stride[1], length, out.stride[1], false);
  }
  for (std::int64_t batch = 0; batch < q.dim(0); ++batch) {
    for (int start = 0; start < length; start += chunk) {
      const int rows = std::min(chunk, length - start);
      const bool full = rows == chunk;
      (full ? qk : tail_qk)
          ->run(lt, k.ptr<float>() + batch * k.stride[0], q.ptr<float>() + batch * q.stride[0] + start * q.stride[1],
                scores, scale, scratch, stream);
      softmax_f32_sm7x_kernel<<<rows, kSoftmaxThreads, 0, stream>>>(scores, length);
      MI_CUDA_CHECK_LAUNCH();
      (full ? pv : tail_pv)
          ->run(lt, v.ptr<float>() + batch * v.stride[0], scores,
                out.ptr<float>() + batch * out.stride[0] + start * out.stride[1], 1.f, scratch, stream);
    }
  }
}

void vae_attention_fp32(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& o, float scale,
                        cudaStream_t stream) {
  const int L = static_cast<int>(q.dim(1)), D = static_cast<int>(q.dim(2));
  const int batch = static_cast<int>(q.dim(0));
  const dim3 grid(static_cast<unsigned>((L + kAttnRows - 1) / kAttnRows), static_cast<unsigned>(batch));
  const std::size_t smem = static_cast<std::size_t>(2) * kAttnTile * D * sizeof(float);
  const auto launch = [&](auto* kernel) {
    if (smem > 48 * 1024) {
      MI_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         static_cast<int>(smem)));
    }
    kernel<<<grid, kAttnWarps * 32, smem, stream>>>(q.ptr<float>(), k.ptr<float>(), v.ptr<float>(),
                                                    o.ptr<float>(), L, static_cast<int>(q.stride[1]),
                                                    static_cast<int>(k.stride[1]), static_cast<int>(v.stride[1]),
                                                    q.stride[0], k.stride[0], v.stride[0], o.stride[0], scale);
  };
  if (D == 384) {
    launch(&attention_f32_sm75_t<12>);
  } else if (D == 512) {
    launch(&attention_f32_sm75_t<16>);
  } else {
    const dim3 g(static_cast<unsigned>((L + 3) / 4), static_cast<unsigned>(batch));
    attention_f32_sm75_dyn<<<g, 4 * 32, 0, stream>>>(q.ptr<float>(), k.ptr<float>(), v.ptr<float>(), o.ptr<float>(),
                                                     L, D, static_cast<int>(q.stride[1]), static_cast<int>(k.stride[1]),
                                                     static_cast<int>(v.stride[1]), q.stride[0], k.stride[0],
                                                     v.stride[0], o.stride[0], scale);
  }
  MI_CUDA_CHECK_LAUNCH();
}

template <typename Out>
__global__ void kcrs_to_krsc_sm75(const float* __restrict__ src, Out* __restrict__ dst, int k, int c, int rs) {
  const std::int64_t total = static_cast<std::int64_t>(k) * c * rs;
  for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < total;
       i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const int ci = static_cast<int>(i % c);
    const std::int64_t t = i / c;
    const int p = static_cast<int>(t % rs);
    const std::int64_t ki = t / rs;
    dst[i] = static_cast<Out>(src[(ki * c + ci) * rs + p]);
  }
}

void vae_weight_to_krsc(const Tensor& w_kcrs, const Tensor& w_krsc, cudaStream_t stream) {
  const int k = static_cast<int>(w_kcrs.dim(0)), c = static_cast<int>(w_kcrs.dim(1));
  const int rs = static_cast<int>(w_kcrs.dim(2) * w_kcrs.dim(3));
  const std::int64_t total = w_kcrs.numel();
  if (total == 0) return;
  const int blocks = static_cast<int>(std::min<std::int64_t>((total + 255) / 256, 4096));
  if (w_krsc.dtype == DType::kF32) {
    kcrs_to_krsc_sm75<float><<<blocks, 256, 0, stream>>>(w_kcrs.ptr<float>(), w_krsc.ptr<float>(), k, c, rs);
  } else if (w_krsc.dtype != DType::kBF16) {
    throw std::invalid_argument("sm75::vae_weight_to_krsc: destination must be f32 or bf16");
  } else {
    kcrs_to_krsc_sm75<__nv_bfloat16><<<blocks, 256, 0, stream>>>(w_kcrs.ptr<float>(), w_krsc.ptr<__nv_bfloat16>(), k,
                                                                 c, rs);
  }
  MI_CUDA_CHECK_LAUNCH();
}

}  // namespace mi::kernels::sm75
