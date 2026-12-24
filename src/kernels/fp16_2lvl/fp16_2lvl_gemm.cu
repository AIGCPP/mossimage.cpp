// 2-level FP16 plain GEMM (see fp16_2lvl.h).
#include "kernels/fp16_2lvl/fp16_2lvl_kernel.cuh"

namespace mi::kernels::fp16_2lvl {
namespace detail {
namespace {

template <class Tile>
void run_plain(const ActView& a, const WeightView& w, __nv_bfloat16* out, std::int64_t ldo, cudaStream_t stream) {
  using K = TwoLevelGemmKernel<Tile, lora::detail::PlainTree>;
  using namespace cute;
  typename K::Params prm;
  fill_common<K>(prm, a, w, 0);
  const typename K::FusionCallbacks::Arguments cb{{{}, {}}, {reinterpret_cast<bf16*>(out), {ldo, _1{}, ldo * a.m}}};
  prm.output_op = K::FusionCallbacks::to_underlying_arguments(prm.problem, cb, nullptr);
  launch<K>(prm, stream);
}

}  // namespace
}  // namespace detail

void gemm(const ActView& a, const WeightView& w, __nv_bfloat16* out, std::int64_t ldo, cudaStream_t stream, Tile tile) {
  detail::check_operands("gemm", a, w, out, ldo, w.n);
  if (a.m == 0) return;
  detail::with_tile(detail::pick_tile(a.m, w.n, a.k, tile),
                    [&](auto cfg) { detail::run_plain<decltype(cfg)>(a, w, out, ldo, stream); });
}

}  // namespace mi::kernels::fp16_2lvl
