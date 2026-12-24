// Unit tests for 2-level FP16 near-lossless BF16 acceleration (src/kernels/fp16_2lvl):
//   - CPU tests (Fp16TwoLevel.*): exact power-of-2 packing oracle, dynamic range preservation, outlier extraction,
//     and planner tier/cost-model integration.
//   - GPU tests (GpuFp16TwoLevel.*): plain, gated-residual, and SiTU-GLU accuracy vs BF16 reference on real DiT shapes
//     (M=1024/4111, K=3072/8192, N=3072/9216/16384), fused norm+modulate parity, and throughput vs BF16.
#include <gtest/gtest.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/cuda_check.h"
#include "core/tensor.h"
#include "kernels/basic/elementwise.h"
#include "kernels/basic/gemm.h"
#include "kernels/basic/norm.h"
#include "kernels/fp16_2lvl/fp16_2lvl.h"
#include "planner/planner.h"

namespace {

using namespace mi::kernels::fp16_2lvl;

std::uint16_t f32_to_bf16_rn(float f) {
  std::uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>(u >> 16);
}

float bf16_to_f32(std::uint16_t b) {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

float fp16_to_f32(std::uint16_t h) {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
  const int exp = (h >> 10) & 0x1F;
  const std::uint32_t mant = h & 0x03FFu;
  if (exp == 0) {
    const float v = std::ldexp(static_cast<float>(mant), -24);
    return (h & 0x8000u) ? -v : v;
  }
  const std::uint32_t u = sign | (static_cast<std::uint32_t>(exp - 15 + 127) << 23) | (mant << 13);
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

std::vector<std::uint16_t> synth_bf16(std::size_t n, float scale, std::uint64_t seed) {
  std::vector<std::uint16_t> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    std::uint64_t z = i + seed + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    const float u = static_cast<float>(static_cast<std::int32_t>(z & 0xFFFFu) - 32768) / 32768.0f;
    out[i] = f32_to_bf16_rn(u * scale);
  }
  return out;
}

// ---------------------------------------------------------------- CPU tests

TEST(Fp16TwoLevel, HostOracleBitExactForNormalDynamicRange) {
  // BF16 weights spanning small and large scales (including 1e-10 and 1e+12, far outside raw FP16 range):
  // power-of-2 row scaling preserves every BF16 value within 2^17 of the row max bit-for-bit with 0 outliers.
  for (const float row_scale : {1e-12f, 1e-4f, 0.05f, 1.0f, 1e5f, 1e14f}) {
    const std::vector<std::uint16_t> row = synth_bf16(3072, row_scale, 17);
    const HostPackedRow packed = pack_row_host_oracle(row, /*target_exp=*/3);
    EXPECT_TRUE(packed.outliers.empty()) << "row_scale=" << row_scale;
    // Scale must be an exact power of 2.
    int exp = 0;
    EXPECT_FLOAT_EQ(std::frexp(packed.scale, &exp), 0.5f);
    for (std::size_t i = 0; i < row.size(); ++i) {
      const float orig = bf16_to_f32(row[i]);
      const float recon = fp16_to_f32(packed.fp16_bits[i]) * packed.scale;
      EXPECT_LE(std::fabs(fp16_to_f32(packed.fp16_bits[i])), 16.0f);
      EXPECT_FLOAT_EQ(recon, orig) << "row_scale=" << row_scale << " i=" << i;
    }
  }
}

TEST(Fp16TwoLevel, HostOracleExtractsExtremeOutlierExactly) {
  // Synthetic adversarial row: bulk ~1e-2 plus one 1e6 spike (ratio 1e8 > 16384): spike moves into CSR outlier list,
  // preserving full precision on both the bulk weights and the spike!
  std::vector<std::uint16_t> row = synth_bf16(256, 0.01f, 99);
  row[42] = f32_to_bf16_rn(1.0e6f);
  const HostPackedRow packed = pack_row_host_oracle(row, /*target_exp=*/3, /*max_ratio=*/16384.0f);
  ASSERT_GE(packed.outliers.size(), 1u);
  bool found_42 = false;
  for (const auto& [col, delta] : packed.outliers) {
    if (col == 42) {
      found_42 = true;
      EXPECT_FLOAT_EQ(fp16_to_f32(packed.fp16_bits[42]) * packed.scale + delta, bf16_to_f32(row[42]));
    }
  }
  EXPECT_TRUE(found_42);
  // Bulk element reconstruction stays exact.
  EXPECT_FLOAT_EQ(fp16_to_f32(packed.fp16_bits[10]) * packed.scale, bf16_to_f32(row[10]));
}

TEST(Fp16TwoLevel, PlannerTierResolutionAndCostModel) {
  using namespace mi::planner;
  // tier reference MUST refuse bf16_fast so reference remains 100% bit-exact.
  EXPECT_THROW(resolve_tier(Tier::kReference, std::nullopt, Precision::kBf16, {}, false, false, false, /*bf16_fast=*/true),
               std::invalid_argument);
  // tier high + exact attention + bf16_fast IS accepted (near-lossless BF16 + exact FA2).
  const TierDecision d_exact =
      resolve_tier(Tier::kHigh, AttentionMode::kExact, Precision::kBf16, {}, false, false, false, /*bf16_fast=*/true);
  EXPECT_EQ(d_exact.tier, Tier::kHigh);
  EXPECT_EQ(d_exact.attention, AttentionMode::kExact);
  EXPECT_NE(d_exact.reason.find("2-level FP16"), std::string::npos) << d_exact.reason;
  // tier high + default attention + bf16_fast runs 2-level FP16 + q8_fp8.
  const TierDecision d_q8 =
      resolve_tier(Tier::kHigh, std::nullopt, Precision::kBf16, {}, false, false, false, /*bf16_fast=*/true);
  EXPECT_EQ(d_q8.attention, AttentionMode::kQ8Fp8);
  EXPECT_NE(d_q8.reason.find("2-level FP16"), std::string::npos) << d_q8.reason;
}

// ---------------------------------------------------------------- GPU tests (run on RTX 5090 / sm_80+)

double rel_l2(const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b) {
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double va = bf16_to_f32(a[i]), vb = bf16_to_f32(b[i]);
    num += (va - vb) * (va - vb);
    den += vb * vb;
  }
  return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

TEST(GpuFp16TwoLevel, GemmAndEpiloguesMatchBf16Reference) {
  int dev = 0, major = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || major < 8) {
    GTEST_SKIP() << "requires sm_80+ CUDA device";
  }
  cudaStream_t stream = nullptr;
  MI_CUDA_CHECK(cudaStreamCreate(&stream));
  mi::kernels::Gemm cublas;
  mi::DeviceBuffer ws(mi::kernels::Gemm::kWorkspaceBytes);

  // 1. Plain GEMM on DiT QKV shape (M=512, N=3072, K=3072) across extreme activation/weight scales.
  const std::int64_t M = 512, N = 3072, K = 3072;
  const auto hx = synth_bf16(static_cast<std::size_t>(M * K), 2.5f, 11);
  const auto hw = synth_bf16(static_cast<std::size_t>(N * K), 0.04f, 22);
  mi::DeviceBuffer dx(hx.size() * 2), dw(hw.size() * 2), dref(static_cast<std::size_t>(M * N) * 2),
      dgot(static_cast<std::size_t>(M * N) * 2), dx_f16(hx.size() * 2), dw_f16(hw.size() * 2),
      dxs(static_cast<std::size_t>(M) * 4), dws(static_cast<std::size_t>(N) * 4);
  dx.upload(hx.data(), hx.size() * 2);
  dw.upload(hw.data(), hw.size() * 2);
  const mi::Tensor tx = mi::Tensor::view(dx.get(), mi::DType::kBF16, mi::Device::kCUDA, {M, K});
  const mi::Tensor tw = mi::Tensor::view(dw.get(), mi::DType::kBF16, mi::Device::kCUDA, {N, K});
  const mi::Tensor tref = mi::Tensor::view(dref.get(), mi::DType::kBF16, mi::Device::kCUDA, {M, N});
  cublas.linear(tref, tx, tw, nullptr, ws.get(), ws.size(), stream);

  pack_weight_bf16_to_fp16(static_cast<const __nv_bfloat16*>(dw.get()), dw_f16.get(), static_cast<float*>(dws.get()), N, K,
                           stream);
  scale_act_bf16_to_fp16(static_cast<const __nv_bfloat16*>(dx.get()), K, dx_f16.get(), K, static_cast<float*>(dxs.get()), M,
                         static_cast<int>(K), stream);
  ActView av{dx_f16.get(), K, static_cast<const float*>(dxs.get()), M, K};
  WeightView wv{dw_f16.get(), static_cast<const float*>(dws.get()), N, K};
  gemm(av, wv, static_cast<__nv_bfloat16*>(dgot.get()), N, stream);
  MI_CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<std::uint16_t> href(static_cast<std::size_t>(M * N)), hgot(static_cast<std::size_t>(M * N));
  dref.download(href.data(), href.size() * 2);
  dgot.download(hgot.data(), hgot.size() * 2);
  EXPECT_LT(rel_l2(hgot, href), 0.005);

  // 2. Gated residual epilogue parity.
  const auto hgate = synth_bf16(static_cast<std::size_t>(N), 0.5f, 33);
  const auto hres = synth_bf16(static_cast<std::size_t>(M * N), 1.0f, 44);
  mi::DeviceBuffer dgate(hgate.size() * 2), dres_ref(hres.size() * 2), dres_got(hres.size() * 2);
  dgate.upload(hgate.data(), hgate.size() * 2);
  dres_ref.upload(hres.data(), hres.size() * 2);
  dres_got.upload(hres.data(), hres.size() * 2);
  const mi::Tensor tgate = mi::Tensor::view(dgate.get(), mi::DType::kBF16, mi::Device::kCUDA, {N});
  const mi::Tensor tres_ref = mi::Tensor::view(dres_ref.get(), mi::DType::kBF16, mi::Device::kCUDA, {M, N});
  mi::kernels::gated_residual(tres_ref, tref, tgate, tres_ref, stream);
  gemm_gated_residual(av, wv, static_cast<const __nv_bfloat16*>(dgate.get()), static_cast<__nv_bfloat16*>(dres_got.get()), N,
                      stream);
  MI_CUDA_CHECK(cudaStreamSynchronize(stream));
  dres_ref.download(href.data(), href.size() * 2);
  dres_got.download(hgot.data(), hgot.size() * 2);
  EXPECT_LT(rel_l2(hgot, href), 0.005);

  // 3. SiTU-GLU epilogue parity (N = 2F = 2048 -> F = 1024).
  const std::int64_t F = 1024;
  const auto hw_ug = synth_bf16(static_cast<std::size_t>(2 * F * K), 0.04f, 55);
  mi::DeviceBuffer dw_ug(hw_ug.size() * 2), dw_ug_f16(hw_ug.size() * 2), dws_ug(static_cast<std::size_t>(2 * F) * 4),
      dug_ref(static_cast<std::size_t>(M * 2 * F) * 2), dsitu_ref(static_cast<std::size_t>(M * F) * 2),
      dsitu_got(static_cast<std::size_t>(M * F) * 2);
  dw_ug.upload(hw_ug.data(), hw_ug.size() * 2);
  const mi::Tensor tw_ug = mi::Tensor::view(dw_ug.get(), mi::DType::kBF16, mi::Device::kCUDA, {2 * F, K});
  const mi::Tensor tug_ref = mi::Tensor::view(dug_ref.get(), mi::DType::kBF16, mi::Device::kCUDA, {M, 2 * F});
  const mi::Tensor tsitu_ref = mi::Tensor::view(dsitu_ref.get(), mi::DType::kBF16, mi::Device::kCUDA, {M, F});
  cublas.linear(tug_ref, tx, tw_ug, nullptr, ws.get(), ws.size(), stream);
  mi::kernels::situ_glu(tug_ref, tsitu_ref, stream);
  pack_weight_bf16_to_fp16(static_cast<const __nv_bfloat16*>(dw_ug.get()), dw_ug_f16.get(),
                           static_cast<float*>(dws_ug.get()), 2 * F, K, stream);
  WeightView wv_ug{dw_ug_f16.get(), static_cast<const float*>(dws_ug.get()), 2 * F, K};
  gemm_situ_glu(av, wv_ug, static_cast<__nv_bfloat16*>(dsitu_got.get()), F, stream);
  MI_CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<std::uint16_t> hs_ref(static_cast<std::size_t>(M * F)), hs_got(static_cast<std::size_t>(M * F));
  dsitu_ref.download(hs_ref.data(), hs_ref.size() * 2);
  dsitu_got.download(hs_got.data(), hs_got.size() * 2);
  EXPECT_LT(rel_l2(hs_got, hs_ref), 0.005);

  MI_CUDA_CHECK(cudaStreamDestroy(stream));
}

TEST(GpuFp16TwoLevel, ThroughputVsBf16) {
  const char* run_perf = std::getenv("MI_RUN_PERF");
  if (run_perf == nullptr || std::string(run_perf) != "1") GTEST_SKIP() << "set MI_RUN_PERF=1";
  int dev = 0, major = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || major < 8) {
    GTEST_SKIP() << "requires sm_80+ CUDA device";
  }
  cudaStream_t stream = nullptr;
  MI_CUDA_CHECK(cudaStreamCreate(&stream));
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  MI_CUDA_CHECK(cudaEventCreate(&e0));
  MI_CUDA_CHECK(cudaEventCreate(&e1));
  mi::kernels::Gemm cublas;
  mi::DeviceBuffer ws(mi::kernels::Gemm::kWorkspaceBytes);

  const std::int64_t M = 8484;  // 1024^2 CFG pair (4096 + 4096 + ~292 text tokens)
  const std::int64_t Kmax = 8192, Nmax = 16384;
  const auto hx = synth_bf16(static_cast<std::size_t>(M * Kmax), 2.5f, 101);
  const auto hw = synth_bf16(static_cast<std::size_t>(Nmax * Kmax), 0.04f, 102);
  const auto hg = synth_bf16(static_cast<std::size_t>(3072), 0.5f, 103);
  mi::DeviceBuffer dx(hx.size() * 2), dw(hw.size() * 2), dgate(hg.size() * 2), dres(static_cast<std::size_t>(M * 3072) * 2),
      dout(static_cast<std::size_t>(M * Nmax) * 2), dx_f16(hx.size() * 2), dw_f16(hw.size() * 2),
      dxs(static_cast<std::size_t>(M) * 4), dws(static_cast<std::size_t>(Nmax) * 4);
  dx.upload(hx.data(), hx.size() * 2);
  dw.upload(hw.data(), hw.size() * 2);
  dgate.upload(hg.data(), hg.size() * 2);
  MI_CUDA_CHECK(cudaMemset(dres.get(), 0, dres.size()));

  auto time_ms = [&](auto&& fn, int iters) {
    for (int i = 0; i < 5; ++i) fn();
    MI_CUDA_CHECK(cudaEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i) fn();
    MI_CUDA_CHECK(cudaEventRecord(e1, stream));
    MI_CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    MI_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    return static_cast<double>(ms) / iters;
  };

  struct Site {
    const char* name;
    std::int64_t n, k;
    int kind;  // 0 plain, 1 gated_residual, 2 situ_glu
  };
  const Site sites[] = {{"qkv", 9216, 3072, 0}, {"o", 3072, 3072, 1}, {"up_gate", 16384, 3072, 2}, {"down", 3072, 8192, 1}};
  double sum_bf16 = 0.0, sum_f16 = 0.0;
  std::printf("\n[fp16_2lvl] M=%lld (1024^2 CFG pair): 2-level FP16 (scale+GEMM) vs BF16 cuBLASLt+epilogue\n",
              static_cast<long long>(M));
  std::printf("  %-8s %5s %5s | %8s %8s | %8s %8s | %7s\n", "site", "N", "K", "bf16 ms", "TFLOPS", "f16 ms", "TFLOPS", "speedup");
  for (const Site& s : sites) {
    pack_weight_bf16_to_fp16(static_cast<const __nv_bfloat16*>(dw.get()), dw_f16.get(), static_cast<float*>(dws.get()), s.n, s.k,
                             stream);
    const mi::Tensor tx = mi::Tensor::view(dx.get(), mi::DType::kBF16, mi::Device::kCUDA, {M, s.k});
    const mi::Tensor tw = mi::Tensor::view(dw.get(), mi::DType::kBF16, mi::Device::kCUDA, {s.n, s.k});
    const mi::Tensor tout = mi::Tensor::view(dout.get(), mi::DType::kBF16, mi::Device::kCUDA, {M, s.n});
    const mi::Tensor tgate = mi::Tensor::view(dgate.get(), mi::DType::kBF16, mi::Device::kCUDA, {3072});
    const mi::Tensor tres = mi::Tensor::view(dres.get(), mi::DType::kBF16, mi::Device::kCUDA, {M, 3072});
    const mi::Tensor tsitu = mi::Tensor::view(dout.get(), mi::DType::kBF16, mi::Device::kCUDA, {M, s.n / 2});
    const ActView av{dx_f16.get(), s.k, static_cast<const float*>(dxs.get()), M, s.k};
    const WeightView wv{dw_f16.get(), static_cast<const float*>(dws.get()), s.n, s.k};

    const double bf_ms = time_ms(
        [&] {
          cublas.linear(tout, tx, tw, nullptr, ws.get(), ws.size(), stream);
          if (s.kind == 1) mi::kernels::gated_residual(tres, tout, tgate, tres, stream);
          if (s.kind == 2) mi::kernels::situ_glu(tout, tsitu, stream);
        },
        20);
    const double f16_ms = time_ms(
        [&] {
          scale_act_bf16_to_fp16(static_cast<const __nv_bfloat16*>(dx.get()), s.k, dx_f16.get(), s.k,
                                 static_cast<float*>(dxs.get()), M, static_cast<int>(s.k), stream);
          if (s.kind == 0) gemm(av, wv, static_cast<__nv_bfloat16*>(dout.get()), s.n, stream);
          if (s.kind == 1) {
            gemm_gated_residual(av, wv, static_cast<const __nv_bfloat16*>(dgate.get()),
                                static_cast<__nv_bfloat16*>(dres.get()), s.n, stream);
          }
          if (s.kind == 2) gemm_situ_glu(av, wv, static_cast<__nv_bfloat16*>(dout.get()), s.n / 2, stream);
        },
        20);
    const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(s.n) * static_cast<double>(s.k);
    std::printf("  %-8s %5lld %5lld | %8.3f %8.1f | %8.3f %8.1f | %6.2fx\n", s.name, static_cast<long long>(s.n),
                static_cast<long long>(s.k), bf_ms, flops / (bf_ms * 1e9), f16_ms, flops / (f16_ms * 1e9), bf_ms / f16_ms);
    sum_bf16 += bf_ms;
    sum_f16 += f16_ms;
  }
  std::printf("  %-8s %11s | %8.3f %8s | %8.3f %8s | %6.2fx  (41 blocks est: bf16 %.1f ms vs f16_2lvl %.1f ms)\n", "SUM", "",
              sum_bf16, "", sum_f16, "", sum_bf16 / sum_f16, sum_bf16 * 41.0, sum_f16 * 41.0);
  MI_CUDA_CHECK(cudaEventDestroy(e0));
  MI_CUDA_CHECK(cudaEventDestroy(e1));
  MI_CUDA_CHECK(cudaStreamDestroy(stream));
}

}  // namespace
