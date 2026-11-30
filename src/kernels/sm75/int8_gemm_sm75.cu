// sm_75 INT8 ConvRot GEMMs (see kernels/sm75/int8_sm75.h), two paths selected at runtime by no_tensor_cores():
//  * tensor-core Turing (TU102/104/106, RTX 20xx and T4): the sm_80 CUTLASS EVT kernel instantiated for Sm75 with
//    GemmShape<8,8,16>, including the sm_75 SiTU factor tables. Restored from main; no performance regression.
//  * no tensor cores (TU116/117, GTX 16xx): hand-written tiled __dp4a GEMMs with bit-exact int32 accumulation and
//    the same dequantisation order as the sm_80 CUTLASS path. Both paths are compiled into the 75-real object library.
#include "kernels/sm75/int8_sm75.h"

#include <atomic>
#include <mutex>
#include <stdexcept>
#include <string>

#include "core/tensor.h"
#include "kernels/basic/elementwise.h"
#include "kernels/quant/int8_gemm_impl.cuh"
#include "kernels/sm75/sm75.h"

namespace mi::kernels::sm75 {
namespace qd = quant::detail;

// ---- Tensor-core sm_75: CUTLASS Sm75 + m8n8k16 (main's implementation) ------------------------
namespace tc {

// The SiTU factor tables of the Turing epilogue: the sm_80 tables (int8_gemm_situ.cu) are filled by a kernel built for
// sm_80+ only, so the sm_75 path keeps its own 256 KiB copy, filled once per device by a kernel built for 75. The
// factors are the same functions, so a lookup is bit-identical to the sm_80 table's value.
constexpr int kBf16Values = 1 << 16;
__device__ std::uint16_t g_situ_gate[kBf16Values];
__device__ std::uint16_t g_situ_hidden[kBf16Values];

__global__ void situ_tables_sm75_kernel() {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const float x = __uint_as_float(static_cast<std::uint32_t>(i) << 16);
  g_situ_gate[i] = __bfloat16_as_ushort(__float2bfloat16_rn(qd::situ_gate_factor(x)));
  g_situ_hidden[i] = __bfloat16_as_ushort(__float2bfloat16_rn(qd::situ_hidden_factor(x)));
}

// Fill once per device (see quant::detail::situ_factor_tables; the same lock and capture handling).
qd::SituFactorTables situ_tables(cudaStream_t stream) {
  constexpr int kMaxDevices = 64;
  struct Device {
    std::atomic<bool> filled{false};
    std::atomic<const std::uint16_t*> gate{nullptr}, hidden{nullptr};
  };
  static Device devices[kMaxDevices];
  static std::mutex fill_mutex;
  int dev = 0;
  MI_CUDA_CHECK(cudaGetDevice(&dev));
  if (dev < 0 || dev >= kMaxDevices) throw std::runtime_error("mi::kernels::sm75: device ordinal out of range");
  Device& d = devices[dev];
  const auto fill = [&] {
    constexpr int kThreads = 256;
    situ_tables_sm75_kernel<<<kBf16Values / kThreads, kThreads, 0, stream>>>();
    MI_CUDA_CHECK_LAUNCH();
  };
  if (!d.filled.load(std::memory_order_acquire)) {
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    MI_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) {
      fill();
    } else {
      const std::lock_guard<std::mutex> lock(fill_mutex);
      if (!d.filled.load(std::memory_order_relaxed)) {
        fill();
        MI_CUDA_CHECK(cudaStreamSynchronize(stream));
        d.filled.store(true, std::memory_order_release);
      }
    }
  }
  if (d.gate.load(std::memory_order_acquire) == nullptr) {
    void *gate = nullptr, *hidden = nullptr;
    MI_CUDA_CHECK(cudaGetSymbolAddress(&gate, g_situ_gate));
    MI_CUDA_CHECK(cudaGetSymbolAddress(&hidden, g_situ_hidden));
    d.hidden.store(static_cast<const std::uint16_t*>(hidden), std::memory_order_release);
    d.gate.store(static_cast<const std::uint16_t*>(gate), std::memory_order_release);
  }
  return {d.gate.load(std::memory_order_acquire), d.hidden.load(std::memory_order_acquire)};
}

using Sm75Tile = qd::TileCfg<64, 128, 64, 32, 64, 2>;  // threadblock 64x128, warp 32x64, K 64, 2 stages: 24 KiB
using Sm75Instr = cutlass::gemm::GemmShape<8, 8, 16>;

template <class Callbacks, class PermuteB = cutlass::layout::NoPermute>
using Sm75Kernel = typename qd::Int8Kernel<Sm75Tile, Callbacks, PermuteB, cutlass::arch::Sm75, Sm75Instr>::Gemm;

void plain(const qd::Problem& p, const quant::Int8Operands& a, const __nv_bfloat16* bias, __nv_bfloat16* out,
           std::int64_t ldo, cudaStream_t stream) {
  using N = qd::Nodes<Sm75Tile>;
  using Gemm = Sm75Kernel<typename N::Plain>;
  using namespace cute;
  const typename N::Plain::Arguments cb{
      {{},
       {const_cast<float*>(a.x_scale), 0.f, {_1{}, _0{}, p.m}},
       {a.w_scale, 0.f, {_0{}, _1{}, p.n}},
       {reinterpret_cast<const qd::bf16*>(bias), qd::bf16(0), {_0{}, _1{}, p.n}},
       {}},
      {reinterpret_cast<qd::bf16*>(out), {ldo, _1{}, ldo * p.m}}};
  qd::launch<Gemm>("sm75::int8_gemm", p, a, cb, stream);
}

// Fused LoRA epilogue: the same m8n8k16 GEMM with AddDeltaFn in its EVT (base rounded to bf16, delta added in fp32,
// one final rounding). Unlike the pure DP4A kernel this needs no scratch pass and has a 75-real kernel image.
void add_delta(const qd::Problem& p, const quant::Int8Operands& a, const __nv_bfloat16* delta, std::int64_t ldd,
               __nv_bfloat16* out, std::int64_t ldo, cudaStream_t stream) {
  using N = qd::Nodes<Sm75Tile>;
  using Gemm = Sm75Kernel<typename N::AddDelta>;
  using namespace cute;
  const typename N::AddDelta::Arguments cb{
      {{},
       {const_cast<float*>(a.x_scale), 0.f, {_1{}, _0{}, p.m}},
       {a.w_scale, 0.f, {_0{}, _1{}, p.n}},
       {const_cast<qd::bf16*>(reinterpret_cast<const qd::bf16*>(delta)), qd::bf16(0), {ldd, _1{}, ldd * p.m}},
       {}},
      {reinterpret_cast<qd::bf16*>(out), {ldo, _1{}, ldo * p.m}}};
  qd::launch<Gemm>("sm75::int8_gemm_add_delta", p, a, cb, stream);
}

void gated_residual(const qd::Problem& p, const quant::Int8Operands& a, const __nv_bfloat16* bias,
                    const __nv_bfloat16* gate, __nv_bfloat16* residual, std::int64_t ldr, cudaStream_t stream) {
  using N = qd::Nodes<Sm75Tile>;
  using Gemm = Sm75Kernel<typename N::GatedResidual>;
  using namespace cute;
  auto* r = reinterpret_cast<qd::bf16*>(residual);
  const typename N::GatedResidual::Arguments cb{
      {{},
       {const_cast<float*>(a.x_scale), 0.f, {_1{}, _0{}, p.m}},
       {a.w_scale, 0.f, {_0{}, _1{}, p.n}},
       {reinterpret_cast<const qd::bf16*>(bias), qd::bf16(0), {_0{}, _1{}, p.n}},
       {reinterpret_cast<const qd::bf16*>(gate), qd::bf16(0), {_0{}, _1{}, p.n}},
       {r, qd::bf16(0), {ldr, _1{}, ldr * p.m}},
       {}},
      {r, {ldr, _1{}, ldr * p.m}}};
  qd::launch<Gemm>("sm75::int8_gemm_gated_residual", p, a, cb, stream);
}

void situ_glu(const qd::Problem& p, const quant::Int8Operands& a, __nv_bfloat16* out, std::int64_t ldo,
              cudaStream_t stream) {
  using N = qd::Nodes<Sm75Tile>;
  using Gemm = Sm75Kernel<typename N::SituGlu, qd::UpGatePermuteB>;
  using namespace cute;
  auto* d = reinterpret_cast<std::uint8_t*>(out);
  const std::int64_t ldd = 2 * ldo;
  const typename N::SituGlu::Arguments cb{
      {{}, {const_cast<float*>(a.x_scale), 0.f, {_1{}, _0{}, p.m}}, {a.w_scale}, situ_tables(stream)},
      {d, {ldd, _1{}, ldd * p.m}}};
  qd::launch<Gemm>("sm75::int8_gemm_situ_glu", p, a, cb, stream);
}

}  // namespace tc

// ---- sm_75 without tensor cores (GTX 16xx): tiled DP4A ---------------------------------------
namespace dp4a {

// Native DP4A tiled GEMM for the plain epilogue. The 8x8x16 INT8 tile is emulated with dp4a (GTX 16xx has no tensor
// cores); four int8 MACs per dp4a instruction with a 64x32x128 tile and shared weight reuse. W stays in the engine's
// [N,K] layout: global loads run along K (coalesced) and store into a transposed [K,N] shared tile. The int32 dot
// product and dequantisation order are unchanged.
template <int BM, int BN, int BK, bool kAddDelta>
__global__ void dp4a_plain_kernel(quant::Int8Operands op, const float* __restrict__ xs,
                                  const float* __restrict__ ws, const __nv_bfloat16* __restrict__ bias,
                                  __nv_bfloat16* __restrict__ out, std::int64_t ldo,
                                  const __nv_bfloat16* __restrict__ delta, std::int64_t ldd) {
  __shared__ std::int8_t As[BM][BK];
  __shared__ std::int8_t Bs[BK][BN];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int r0 = blockIdx.y * BM, c0 = blockIdx.x * BN;
  int acc[BM / 8];
#pragma unroll
  for (int i = 0; i < BM / 8; ++i) acc[i] = 0;
  for (int k0 = 0; k0 < op.k; k0 += BK) {
    // The main loop reads every As/Bs element, including tail rows/columns. Zero-fill instead of skipping so it never
    // reads uninitialised shared memory; no valid output depends on a zeroed element (bit-exact).
    for (int i = ty; i < BM; i += 8) {
      const std::int64_t r = r0 + i;
      for (int j = tx; j < BK; j += 32) {
        const int k = k0 + j;
        As[i][j] = (r < op.m && k < op.k) ? op.x_q[r * op.ldx + k] : 0;
      }
    }
    for (int i = ty; i < BN; i += 8) {
      const int c = c0 + i;
      for (int j = tx; j < BK; j += 32) {
        const int k = k0 + j;
        Bs[j][i] = (c < op.n && k < op.k) ? op.w[static_cast<std::size_t>(c) * op.k + k] : 0;
      }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < BK; k += 4) {
      int a[BM / 8];
#pragma unroll
      for (int i = 0; i < BM / 8; ++i) a[i] = *reinterpret_cast<const int*>(&As[ty + i * 8][k]);
      const int b = static_cast<unsigned char>(Bs[k][tx]) | (static_cast<unsigned char>(Bs[k + 1][tx]) << 8) |
                    (static_cast<unsigned char>(Bs[k + 2][tx]) << 16) |
                    (static_cast<unsigned char>(Bs[k + 3][tx]) << 24);
#pragma unroll
      for (int i = 0; i < BM / 8; ++i) acc[i] = __dp4a(a[i], b, acc[i]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < BM / 8; ++i) {
    const std::int64_t r = r0 + ty + i * 8, c = c0 + tx;
    if (r >= op.m || c >= op.n) continue;
    const float b = bias != nullptr ? static_cast<float>(bias[c]) : 0.f;
    const float v = qd::dequant(__int2float_rn(acc[i]), xs[r], ws[c], b);
    __nv_bfloat16 bv = __float2bfloat16_rn(v);
    if constexpr (kAddDelta) {
      // Round the base to bf16, add the bf16 delta in fp32, round once — the same order as a separate add-back pass.
      const float sum = __bfloat162float(bv) + __bfloat162float(delta[r * ldd + c]);
      bv = __float2bfloat16_rn(sum);
    }
    out[r * ldo + c] = bv;
  }
}

void plain(const qd::Problem& p, const quant::Int8Operands& a, const __nv_bfloat16* bias, __nv_bfloat16* out,
           std::int64_t ldo, cudaStream_t stream) {
  constexpr int BM = 64, BN = 32, BK = 128;
  const dim3 grid((p.n + BN - 1) / BN, (p.m + BM - 1) / BM);
  dp4a_plain_kernel<BM, BN, BK, false><<<grid, dim3(32, 8), 0, stream>>>(a, a.x_scale, a.w_scale, bias, out, ldo,
                                                                         nullptr, 0);
  MI_CUDA_CHECK_LAUNCH();
}

// Fused epilogues: run the GEMM with native DP4A into a temporary bf16 matrix, then apply the bit-exact SIMT
// epilogue. The scratch buffer is allocated once and reused, never per call: cudaMalloc implicitly synchronises the
// device and is not graph-capturable, so paying for it inside the GEMM hot path is wasteful. The buffer is thread_local
// so concurrent threads (each with their own stream) never share it; within one call the GEMM and epilogue are ordered
// on that stream, so no further synchronisation is needed. It is grown only if a later problem on the same thread
// needs more room, to the caller's actual footprint (p.m * p.n * 2), never over-allocated, so the 4 GiB budget is
// respected. sm_75 does not capture these blocks into CUDA graphs.
void* scratch(std::size_t bytes) {
  static thread_local void* buffer = nullptr;
  static thread_local std::size_t capacity = 0;
  if (capacity < bytes) {
    // Free before allocating so peak VRAM is max(old, new), not their sum: a 4 GiB card cannot hold two worst-case
    // buffers. cudaFree synchronises the device, so any in-flight epilogue on this thread using the old buffer has
    // completed.
    if (buffer != nullptr) {
      MI_CUDA_CHECK(cudaFree(buffer));
      buffer = nullptr;
      capacity = 0;
    }
    MI_CUDA_CHECK(cudaMalloc(&buffer, bytes));
    capacity = bytes;
  }
  return buffer;
}

Tensor bf16_view(void* p, std::int64_t rows, std::int64_t cols, std::int64_t ld) {
  Tensor t;
  t.data = p;
  t.dtype = DType::kBF16;
  t.device = Device::kCUDA;
  t.rank = 2;
  t.shape[0] = rows;
  t.shape[1] = cols;
  t.stride[0] = ld;
  t.stride[1] = 1;
  return t;
}

// Fused LoRA epilogue: the base DP4A GEMM adds the already-computed bf16 delta in its own epilogue, replacing a
// separate elementwise pass with identical bf16 rounding order.
void plain_add(const qd::Problem& p, const quant::Int8Operands& a, const __nv_bfloat16* delta, std::int64_t ldd,
               __nv_bfloat16* out, std::int64_t ldo, cudaStream_t stream) {
  constexpr int BM = 64, BN = 32, BK = 128;
  const dim3 grid((p.n + BN - 1) / BN, (p.m + BM - 1) / BM);
  dp4a_plain_kernel<BM, BN, BK, true><<<grid, dim3(32, 8), 0, stream>>>(a, a.x_scale, a.w_scale, nullptr, out, ldo,
                                                                        delta, ldd);
  MI_CUDA_CHECK_LAUNCH();
}

void gated_residual(const qd::Problem& p, const quant::Int8Operands& a, const __nv_bfloat16* bias,
                    const __nv_bfloat16* gate, __nv_bfloat16* residual, std::int64_t ldr, cudaStream_t stream) {
  if (p.m == 0) return;
  auto* tmp = static_cast<__nv_bfloat16*>(scratch(static_cast<std::size_t>(p.m) * p.n * 2));
  plain(p, a, bias, tmp, p.n, stream);
  const Tensor t = bf16_view(tmp, p.m, p.n, p.n);
  const Tensor g = bf16_view(const_cast<__nv_bfloat16*>(gate), 1, p.n, p.n);
  const Tensor r = bf16_view(residual, p.m, p.n, ldr);
  kernels::gated_residual(r, t, g, r, stream);
}

void situ_glu(const qd::Problem& p, const quant::Int8Operands& a, __nv_bfloat16* out, std::int64_t ldo,
              cudaStream_t stream) {
  if (p.m == 0) return;
  auto* tmp = static_cast<__nv_bfloat16*>(scratch(static_cast<std::size_t>(p.m) * p.n * 2));
  plain(p, a, nullptr, tmp, p.n, stream);
  const Tensor t = bf16_view(tmp, p.m, p.n, p.n);
  const Tensor o = bf16_view(out, p.m, p.n / 2, ldo);
  kernels::situ_glu(t, o, stream);
}

}  // namespace dp4a

// ---- Public entry points: one runtime branch, no silent fallback -----------------------------
// no_tensor_cores() is cached per device (kernels/sm75/convert.cu). RTX 20xx/T4 take the restored m8n8k16 CUTLASS
// path; GTX 16xx keep the byte-identical DP4A path audited for this branch.

void int8_gemm(const quant::Int8Operands& op, const __nv_bfloat16* bias, __nv_bfloat16* out, std::int64_t ldo,
               cudaStream_t stream) {
  constexpr const char* name = "sm75::int8_gemm";
  const qd::Problem p = qd::check_operands(name, op);
  qd::check_output(name, "out", out, ldo, p.n);
  qd::check_vector(name, "bias", bias, /*optional=*/true);
  if (p.m == 0) return;
  if (no_tensor_cores()) {
    dp4a::plain(p, op, bias, out, ldo, stream);
  } else {
    tc::plain(p, op, bias, out, ldo, stream);
  }
}

void int8_gemm_add_delta(const quant::Int8Operands& op, const __nv_bfloat16* delta, std::int64_t ldd,
                         __nv_bfloat16* out, std::int64_t ldo, cudaStream_t stream) {
  constexpr const char* name = "sm75::int8_gemm_add_delta";
  const qd::Problem p = qd::check_operands(name, op);
  qd::check_output(name, "out", out, ldo, p.n);
  qd::check_vector(name, "delta", delta, /*optional=*/false);
  if (p.m == 0) return;
  if (ldd < p.n || ldd % qd::kAlignC != 0) {
    kernels::detail::fail(name, "delta must have a row stride >= " + std::to_string(p.n) +
                                     " and a multiple of 8, got " + std::to_string(ldd));
  }
  if (no_tensor_cores()) {
    dp4a::plain_add(p, op, delta, ldd, out, ldo, stream);
  } else {
    tc::add_delta(p, op, delta, ldd, out, ldo, stream);
  }
}

void int8_gemm_gated_residual(const quant::Int8Operands& op, const __nv_bfloat16* bias, const __nv_bfloat16* gate,
                              __nv_bfloat16* residual, std::int64_t ldr, cudaStream_t stream) {
  constexpr const char* name = "sm75::int8_gemm_gated_residual";
  const qd::Problem p = qd::check_operands(name, op);
  qd::check_output(name, "residual", residual, ldr, p.n);
  qd::check_vector(name, "bias", bias, /*optional=*/true);
  qd::check_vector(name, "gate", gate, /*optional=*/false);
  if (p.m == 0) return;
  if (no_tensor_cores()) {
    dp4a::gated_residual(p, op, bias, gate, residual, ldr, stream);
  } else {
    tc::gated_residual(p, op, bias, gate, residual, ldr, stream);
  }
}

void int8_gemm_situ_glu(const quant::Int8Operands& op, __nv_bfloat16* out, std::int64_t ldo, cudaStream_t stream) {
  constexpr const char* name = "sm75::int8_gemm_situ_glu";
  if (op.n % (2 * qd::kUpGateGroup) != 0) {
    kernels::detail::fail(name, "n = 2F needs F % 4 == 0, got n " + std::to_string(op.n));
  }
  const qd::Problem p = qd::check_operands(name, op);
  if (out == nullptr || reinterpret_cast<std::uintptr_t>(out) % 8 != 0 || ldo < p.n / 2 || ldo % 4 != 0) {
    kernels::detail::fail(name, "out must be 8-byte aligned with a row stride >= F and a multiple of 4, got " +
                                    std::to_string(ldo));
  }
  if (p.m == 0) return;
  if (no_tensor_cores()) {
    dp4a::situ_glu(p, op, out, ldo, stream);
  } else {
    tc::situ_glu(p, op, out, ldo, stream);
  }
}

}  // namespace mi::kernels::sm75
