// Check the tiled bf16 GEMM against a host replay on LoRA-like and tail shapes, including K not a multiple of the
// 8-element bf16 load and the fused residual add (which aliases the output in text_encoder.cpp).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "bf16_gemm.h"
#include "half.h"
#include "runtime.h"

using namespace mi::hip;
using bf16 = hip_block::bf16_bits;

static bf16 rbf(float v) { return mi::hip::float_to_bf16(v); }

namespace {

struct Case {
  int m, n, k;
  bool residual;
};

}  // namespace

int main() {
  Device device(-1);
  std::mt19937 gen(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  // {37,80,67}, {65,96,125} and {37,80,2053} take the masked kTail staging path (K % 8 != 0, both the shallow- and
  // deep-K launchers); the residual cases use the same in-place add as the text encoder's projections.
  const std::vector<Case> cases = {{37, 80, 64, false},   {65, 96, 128, false},  {129, 160, 128, false},
                                   {256, 512, 128, false}, {521, 128, 3072, false}, {37, 80, 67, false},
                                   {65, 96, 125, false},  {37, 80, 2053, false}, {37, 80, 64, true},
                                   {65, 96, 128, true},   {37, 80, 67, true}};
  bool ok = true;
  for (const Case& c : cases) {
    const int m = c.m, n = c.n, k = c.k;
    std::vector<bf16> ah(static_cast<std::size_t>(m) * k), bh(static_cast<std::size_t>(n) * k);
    for (auto& v : ah) v = rbf(nd(gen));
    for (auto& v : bh) v = rbf(nd(gen));
    std::vector<bf16> rh(c.residual ? static_cast<std::size_t>(m) * n : 0);
    for (auto& v : rh) v = rbf(nd(gen));
    DeviceBuffer da(ah.size() * 2), db(bh.size() * 2), dc(static_cast<std::size_t>(m) * n * 2);
    da.upload(ah.data(), ah.size() * 2);
    db.upload(bh.data(), bh.size() * 2);
    if (c.residual) dc.upload(rh.data(), rh.size() * 2);
    bf16_gemm_tiled(dc.as<bf16>(), n, da.as<bf16>(), k, db.as<bf16>(), k, m, n, k, 0,
                    c.residual ? dc.as<bf16>() : nullptr);
    device.synchronize();
    std::vector<bf16> got(static_cast<std::size_t>(m) * n);
    dc.download(got.data(), got.size() * 2);
    // Different K-step and fragment orders are valid as long as the result is within bf16 rounding distance of the
    // fp32 reference (with the residual added in fp32, as in the kernel's epilogue).
    std::size_t bad = 0;
    for (int r = 0; r < m; ++r) {
      for (int col = 0; col < n; ++col) {
        float acc = 0.0f;
        for (int t = 0; t < k; ++t) {
          const float av = mi::hip::bf16_to_float(ah[static_cast<std::size_t>(r) * k + t]);
          const float bv = mi::hip::bf16_to_float(bh[static_cast<std::size_t>(col) * k + t]);
          acc += av * bv;
        }
        const std::size_t at = static_cast<std::size_t>(r) * n + col;
        const float ref = acc + (c.residual ? mi::hip::bf16_to_float(rh[at]) : 0.0f);
        const float got_v = mi::hip::bf16_to_float(got[at]);
        if (std::fabs(got_v - ref) > 0.01f * (1.0f + std::fabs(ref))) ++bad;
      }
    }
    std::printf("%4dx%4dx%4d res=%d: %s (%zu of %d)\n", m, n, k, static_cast<int>(c.residual), bad ? "FAILED" : "ok",
                bad, m * n);
    ok &= bad == 0;
  }
  return ok ? 0 : 1;
}
