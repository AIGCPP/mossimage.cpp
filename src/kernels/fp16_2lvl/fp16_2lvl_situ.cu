// 2-level FP16 GEMM with fused SiTU-GLU epilogue (see fp16_2lvl.h).
#include <stdexcept>

#include "kernels/fp16_2lvl/fp16_2lvl_kernel.cuh"

namespace mi::kernels::fp16_2lvl {
namespace detail {
namespace {

template <class Tile>
void run_situ(const ActView& a, const WeightView& w, __nv_bfloat16* out, std::int64_t ldo, cudaStream_t stream) {
  using K = TwoLevelGemmKernel<Tile, lora::detail::SituGluTree, fused::detail::UpGatePermuteB>;
  using namespace cute;
  typename K::Params prm;
  fill_common<K>(prm, a, w, static_cast<int>(w.n / 2));
  auto* d = reinterpret_cast<std::uint8_t*>(out);
  const std::int64_t ldd = 2 * ldo;
  const typename K::FusionCallbacks::Arguments cb{{{}, quant::detail::situ_factor_tables(stream)},
                                                  {d, {ldd, _1{}, ldd * a.m}}};
  prm.output_op = K::FusionCallbacks::to_underlying_arguments(prm.problem, cb, nullptr);
  launch<K>(prm, stream);
}

}  // namespace
}  // namespace detail

void gemm_situ_glu(const ActView& a, const WeightView& w, __nv_bfloat16* out, std::int64_t ldo, cudaStream_t stream,
                   Tile tile) {
  if (w.n <= 0 || w.n % (2 * fused::detail::kUpGateGroup) != 0) {
    throw std::invalid_argument("mi::kernels::fp16_2lvl::gemm_situ_glu: N must be 2F with F % 4 == 0");
  }
  detail::check_operands("gemm_situ_glu", a, w, out, ldo, w.n / 2);
  if (a.m == 0) return;
  detail::with_tile(detail::pick_tile(a.m, w.n, a.k, tile),
                    [&](auto cfg) { detail::run_situ<decltype(cfg)>(a, w, out, ldo, stream); });
}

}  // namespace mi::kernels::fp16_2lvl
