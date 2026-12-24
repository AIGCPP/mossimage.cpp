// 2-level FP16 GEMM with fused gated residual epilogue (see fp16_2lvl.h).
#include <stdexcept>

#include "kernels/fp16_2lvl/fp16_2lvl_kernel.cuh"

namespace mi::kernels::fp16_2lvl {
namespace detail {
namespace {

template <class Tile>
void run_residual(const ActView& a, const WeightView& w, const __nv_bfloat16* gate, __nv_bfloat16* residual,
                  std::int64_t ldr, cudaStream_t stream) {
  using K = TwoLevelGemmKernel<Tile, lora::detail::GatedResidualTree>;
  using namespace cute;
  typename K::Params prm;
  fill_common<K>(prm, a, w, 0);
  auto* r = reinterpret_cast<bf16*>(residual);
  const typename K::FusionCallbacks::Arguments cb{
      {{},
       {reinterpret_cast<const bf16*>(gate), bf16(0), {_0{}, _1{}, static_cast<int>(w.n)}},
       {r, bf16(0), {ldr, _1{}, ldr * a.m}},
       {}},
      {r, {ldr, _1{}, ldr * a.m}}};
  prm.output_op = K::FusionCallbacks::to_underlying_arguments(prm.problem, cb, nullptr);
  launch<K>(prm, stream);
}

}  // namespace
}  // namespace detail

void gemm_gated_residual(const ActView& a, const WeightView& w, const __nv_bfloat16* gate, __nv_bfloat16* residual,
                         std::int64_t ldr, cudaStream_t stream, Tile tile) {
  detail::check_operands("gemm_gated_residual", a, w, residual, ldr, w.n);
  if (a.m == 0) return;
  if (gate == nullptr || reinterpret_cast<std::uintptr_t>(gate) % 16 != 0) {
    throw std::invalid_argument("mi::kernels::fp16_2lvl::gemm_gated_residual: gate must be 16-byte aligned");
  }
  detail::with_tile(detail::pick_tile(a.m, w.n, a.k, tile),
                    [&](auto cfg) { detail::run_residual<decltype(cfg)>(a, w, gate, residual, ldr, stream); });
}

}  // namespace mi::kernels::fp16_2lvl
