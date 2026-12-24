// SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
// Internal to src/kernels/fp16_2lvl: CUTLASS 2.x Sm80 2-level FP16->FP32 GEMM kernel and EVT epilogue wiring.
//
// Runs a continuous cp.async multistage FP16 MMA mainloop (mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 —
// full 2x Tensor Core rate on GeForce RTX 30/40/50) over K, promoting the FP16 warp accumulators into FP32 every
// kChunkK = 256 elements (kPromoteIters = 256 / kK mainloop tiles) without ever draining the cp.async pipeline.
// After K finishes, applies exact power-of-2 row/column rescaling and optional sparse CSR outlier correction in
// registers before handing the FP32 accumulators to the Sm80EVT epilogue (Plain, GatedResidual, or SituGlu).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "core/cuda_check.h"
#include "kernels/fp16_2lvl/fp16_2lvl.h"
#include "kernels/lora/lora_gemm_kernel.cuh"  // Trees<TB, W>, SituGluNode, GatedResidualFn, IdentityFn, quant::detail

namespace mi::kernels::fp16_2lvl::detail {

using half_t = cutlass::half_t;
using bf16 = cutlass::bfloat16_t;
using InstructionF16 = cutlass::gemm::GemmShape<16, 8, 16>;  // full-rate GeForce f16->f16 MMA
using Swizzle = fused::detail::Swizzle;

// All tiles use 8 warps (256 threads) with WarpShape<32, 64, kK> (64 output elements/thread -> 64 f32 + 32 f16
// accumulator regs, comfortably fitting under 128 regs/thread with 0 register spills) and <= 96 KiB SMEM.
using Tile128x128x64 = fused::detail::TileCfg<128, 128, 64, 32, 64, 3>;  // 96 KiB SMEM, 4 iters/promote
using Tile128x128x32 = fused::detail::TileCfg<128, 128, 32, 32, 64, 3>;  // 48 KiB SMEM (2 CTAs/SM), 8 iters/promote
using Tile64x256x32 = fused::detail::TileCfg<64, 256, 32, 32, 64, 3>;    // 60 KiB SMEM, 8 iters/promote

template <class F>
void with_tile(Tile tile, F&& f) {
  switch (tile) {
    case Tile::k128x128x32: f(Tile128x128x32{}); break;
    case Tile::k64x256x32: f(Tile64x256x32{}); break;
    default: f(Tile128x128x64{}); break;
  }
}

template <class Tile, class PermuteB = cutlass::layout::NoPermute>
struct MmaF16Def {
  using GemmBase = typename cutlass::gemm::kernel::DefaultGemmUniversal<
      half_t, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 8,
      half_t, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, 8,
      half_t, cutlass::layout::RowMajor, half_t,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      typename Tile::Threadblock, typename Tile::Warp, InstructionF16,
      cutlass::epilogue::thread::LinearCombination<half_t, 8, half_t, half_t>,
      Swizzle, Tile::stages, cutlass::arch::OpMultiplyAdd, cutlass::gemm::SharedMemoryClearOption::kNone,
      false, false, false, cutlass::layout::NoPermute, cutlass::layout::NoPermute, PermuteB>::GemmKernel;
  using Mma = typename GemmBase::Mma;
};

template <class Tile, class Tree>
struct EpilogueF32Def {
  using GemmBase = typename cutlass::gemm::kernel::DefaultGemmUniversal<
      bf16, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 8,
      bf16, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, 8,
      bf16, cutlass::layout::RowMajor, float,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      typename Tile::Threadblock, typename Tile::Warp, InstructionF16,
      cutlass::epilogue::thread::LinearCombination<bf16, 8, float, float>,
      Swizzle, Tile::stages, cutlass::arch::OpMultiplyAdd>::GemmKernel;
  using Epilogue = cutlass::epilogue::threadblock::EpilogueWithVisitorCallbacks<typename GemmBase::Epilogue, Tree, 1>;
  using FragmentF32 = typename GemmBase::Mma::FragmentC;
};

// Subclass of CUTLASS MmaMultistage adding in-register FP16 -> FP32 promotion every kPromoteIters tiles while
// keeping the asynchronous cp.async multistage pipeline continuously active across the entire K dimension.
template <class MmaF16, class FragmentF32>
struct TwoLevelMma : MmaF16 {
  using MmaF16::MmaF16;
  using FragmentF16 = typename MmaF16::FragmentC;
  using IteratorA = typename MmaF16::IteratorA;
  using IteratorB = typename MmaF16::IteratorB;

  static_assert(int(FragmentF16::kElements) == int(FragmentF32::kElements), "accumulator fragment size mismatch");
  static_assert(FragmentF16::kElements % 2 == 0, "half2 packing requires even fragment size");
  static_assert(kChunkK % MmaF16::Shape::kK == 0, "kChunkK must be a multiple of threadblock K");
  static constexpr int kPromoteIters = kChunkK / MmaF16::Shape::kK;

  CUTLASS_DEVICE static void promote_and_zero(FragmentF32& f32, FragmentF16& f16) {
    auto* h2 = reinterpret_cast<__half2*>(f16.data());
    constexpr int kPairs = FragmentF16::kElements / 2;
    const __half2 zero2 = __float2half2_rn(0.0f);
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kPairs; ++i) {
      const float2 v = __half22float2(h2[i]);
      f32[2 * i] += v.x;
      f32[2 * i + 1] += v.y;
      h2[i] = zero2;
    }
  }

  CUTLASS_DEVICE void run_two_level(int gemm_k_iterations, FragmentF32& accum_f32,
                                    IteratorA iterator_A, IteratorB iterator_B) {
    this->prologue(iterator_A, iterator_B, gemm_k_iterations);
    this->gmem_wait();

    typename MmaF16::PublicPipeState pipe_state;
    iterator_A.clear_mask(gemm_k_iterations == 0);
    iterator_B.clear_mask(gemm_k_iterations == 0);

    this->warp_tile_iterator_A_.set_kgroup_index(0);
    this->warp_tile_iterator_A_.load(pipe_state.warp_loaded_frag_A_[0]);
    ++this->warp_tile_iterator_A_;

    this->warp_tile_iterator_B_.set_kgroup_index(0);
    this->warp_tile_iterator_B_.load(pipe_state.warp_loaded_frag_B_[0]);
    ++this->warp_tile_iterator_B_;

    typename MmaF16::Operator warp_mma;
    warp_mma.transform(pipe_state.warp_transformed_frag_A_[0], pipe_state.warp_transformed_frag_B_[0],
                       pipe_state.warp_loaded_frag_A_[0], pipe_state.warp_loaded_frag_B_[0]);

    accum_f32.clear();
    FragmentF16 accum_f16;
    accum_f16.clear();
    int chunk = 0;

    CUTLASS_GEMM_LOOP
    for (; gemm_k_iterations > (-MmaF16::kStages + 1);) {
      this->mac_loop_iter(pipe_state, accum_f16, iterator_A, iterator_B, gemm_k_iterations);
      if (++chunk == kPromoteIters) {
        promote_and_zero(accum_f32, accum_f16);
        chunk = 0;
      }
    }
    if (chunk > 0) promote_and_zero(accum_f32, accum_f16);

    cutlass::arch::cp_async_fence();
    cutlass::arch::cp_async_wait<0>();
    __syncthreads();
  }
};

template <class Tile, template <class, class> class TreeOf, class PermuteB = cutlass::layout::NoPermute>
struct TwoLevelGemmKernel {
  using Tree = TreeOf<typename Tile::Threadblock, typename Tile::Warp>;
  using MmaF16 = typename MmaF16Def<Tile, PermuteB>::Mma;
  using EpDef = EpilogueF32Def<Tile, Tree>;
  using Epilogue = typename EpDef::Epilogue;
  using FragmentF32 = typename EpDef::FragmentF32;
  using FusionCallbacks = typename Epilogue::FusionCallbacks;
  using TileSwizzle = Swizzle;
  using WarpShape = typename MmaF16::Operator::Shape;

  static constexpr int kThreadCount = MmaF16::WarpCount::kCount * 32;
  static constexpr int kTileM = MmaF16::Shape::kM;
  static constexpr int kTileN = MmaF16::Shape::kN;
  static constexpr int kTileK = MmaF16::Shape::kK;
  static_assert(MmaF16::WarpCount::kK == 1, "no intra-CTA split-K");

  union SharedStorage {
    typename MmaF16::SharedStorage main;
    typename Epilogue::SharedStorage epilogue;
  };

  struct Params {
    cutlass::gemm::GemmCoord problem;
    cutlass::gemm::GemmCoord grid_tiled_shape;
    int swizzle_log_tile = 0;
    typename MmaF16::IteratorA::Params pa;
    typename MmaF16::IteratorB::Params pb;
    const half_t* a = nullptr;
    const half_t* b = nullptr;
    const float* x_scale = nullptr;
    const float* w_scale = nullptr;
    int up_gate_half = 0;  // > 0: SiTU-GLU weight row permutation
    // Optional sparse CSR outlier fixup (0 nnz for normal DiT weights).
    const __nv_bfloat16* x_bf16 = nullptr;
    std::int64_t ldx_bf16 = 0;
    const std::int32_t* outlier_row_ptr = nullptr;
    const std::int32_t* outlier_col = nullptr;
    const float* outlier_val = nullptr;
    std::int32_t outlier_nnz = 0;
    typename FusionCallbacks::Params output_op;
    cute::Shape<int32_t, int32_t, int32_t> problem_shape;
  };

  CUTLASS_DEVICE static void run(const Params& p, SharedStorage& smem) {
    TileSwizzle swizzle;
    const cutlass::gemm::GemmCoord tile = swizzle.get_tile_offset(p.swizzle_log_tile);
    if (p.grid_tiled_shape.m() <= tile.m() || p.grid_tiled_shape.n() <= tile.n()) return;
    const int thread_idx = threadIdx.x;
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int lane = threadIdx.x % 32;
    const int m0 = tile.m() * kTileM;
    const int n0 = tile.n() * kTileN;

    FragmentF32 acc_f32;
    {
      typename MmaF16::IteratorA it_a(p.pa, const_cast<half_t*>(p.a), {p.problem.m(), p.problem.k()}, thread_idx, {m0, 0});
      typename MmaF16::IteratorB it_b(p.pb, const_cast<half_t*>(p.b), {p.problem.k(), p.problem.n()}, thread_idx, {0, n0});
      TwoLevelMma<MmaF16, FragmentF32> mma(smem.main, thread_idx, warp_idx, lane);
      const int iters = (p.problem.k() + kTileK - 1) / kTileK;
      mma.run_two_level(iters, acc_f32, it_a, it_b);
    }

    // Exact power-of-2 row/column rescaling in registers (using PTX m16n8 C layout).
    constexpr int kRowIt = WarpShape::kM / 16;
    constexpr int kColIt = WarpShape::kN / 8;
    const int warp_m = warp_idx % MmaF16::WarpCount::kM;
    const int warp_n = warp_idx / MmaF16::WarpCount::kM;
    const int row_base = m0 + warp_m * WarpShape::kM + lane / 4;
    const int col_base = n0 + warp_n * WarpShape::kN + 2 * (lane % 4);

    float xs[kRowIt][2], ws[kColIt][2];
    CUTLASS_PRAGMA_UNROLL
    for (int m = 0; m < kRowIt; ++m) {
      CUTLASS_PRAGMA_UNROLL
      for (int h = 0; h < 2; ++h) {
        const int r = row_base + m * 16 + h * 8;
        xs[m][h] = r < p.problem.m() ? p.x_scale[r] : 0.0f;
      }
    }
    CUTLASS_PRAGMA_UNROLL
    for (int n = 0; n < kColIt; ++n) {
      CUTLASS_PRAGMA_UNROLL
      for (int h = 0; h < 2; ++h) {
        const int c = col_base + n * 8 + h;
        const int w_row = c < p.problem.n() ? (p.up_gate_half > 0 ? quant::detail::up_gate_row(c, p.up_gate_half) : c) : -1;
        ws[n][h] = w_row >= 0 ? p.w_scale[w_row] : 0.0f;
      }
    }
    CUTLASS_PRAGMA_UNROLL
    for (int n = 0; n < kColIt; ++n) {
      CUTLASS_PRAGMA_UNROLL
      for (int m = 0; m < kRowIt; ++m) {
        const int base = (m + n * kRowIt) * 4;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < 4; ++i) {
          acc_f32[base + i] *= (xs[m][i / 2] * ws[n][i % 2]);
        }
      }
    }

    if (p.outlier_nnz > 0 && p.x_bf16 != nullptr) {
      CUTLASS_PRAGMA_UNROLL
      for (int n = 0; n < kColIt; ++n) {
        CUTLASS_PRAGMA_UNROLL
        for (int h = 0; h < 2; ++h) {
          const int c = col_base + n * 8 + h;
          if (c >= p.problem.n()) continue;
          const int w_row = p.up_gate_half > 0 ? quant::detail::up_gate_row(c, p.up_gate_half) : c;
          const int beg = p.outlier_row_ptr[w_row];
          const int end = p.outlier_row_ptr[w_row + 1];
          for (int idx = beg; idx < end; ++idx) {
            const int col_k = p.outlier_col[idx];
            const float dval = p.outlier_val[idx];
            CUTLASS_PRAGMA_UNROLL
            for (int m = 0; m < kRowIt; ++m) {
              const int base = (m + n * kRowIt) * 4;
              CUTLASS_PRAGMA_UNROLL
              for (int rh = 0; rh < 2; ++rh) {
                const int r = row_base + m * 16 + rh * 8;
                if (r < p.problem.m()) {
                  const float xv = __bfloat162float(p.x_bf16[static_cast<std::int64_t>(r) * p.ldx_bf16 + col_k]);
                  acc_f32[base + rh * 2 + h] += xv * dval;
                }
              }
            }
          }
        }
      }
    }

    __syncthreads();
    Epilogue epilogue(p.output_op, smem.epilogue, thread_idx, warp_idx, lane);
    epilogue(acc_f32, tile, p.problem_shape, thread_idx);
  }
};

template <class K>
__global__ void __launch_bounds__(K::kThreadCount) fp16_2lvl_gemm_kernel(const typename K::Params p) {
  extern __shared__ int smem_raw[];
  K::run(p, *reinterpret_cast<typename K::SharedStorage*>(smem_raw));
}

inline void check_operands(const char* op, const ActView& a, const WeightView& w, const void* out, std::int64_t ldo,
                           std::int64_t n_out) {
  const auto fail = [&](const std::string& msg) { throw std::invalid_argument(std::string("mi::kernels::fp16_2lvl::") + op + ": " + msg); };
  if (a.m < 0 || a.k <= 0 || w.n <= 0 || w.k != a.k) fail("shape mismatch or non-positive K/N");
  if (a.m > INT32_MAX || w.n > INT32_MAX || a.k > INT32_MAX) fail("dimensions exceed int32");
  if (a.k % 8 != 0 || w.n % 8 != 0 || n_out % 8 != 0 || a.ldx < a.k || a.ldx % 8 != 0 || ldo < n_out || ldo % 8 != 0) {
    fail("K, N and row strides must be multiples of 8");
  }
  if (a.m == 0) return;
  if (a.x_f16 == nullptr || a.x_scale == nullptr || w.w_f16 == nullptr || w.w_scale == nullptr || out == nullptr) {
    fail("null operand pointer");
  }
  if (reinterpret_cast<std::uintptr_t>(a.x_f16) % 16 != 0 || reinterpret_cast<std::uintptr_t>(w.w_f16) % 16 != 0 ||
      reinterpret_cast<std::uintptr_t>(out) % 16 != 0) {
    fail("x_f16, w_f16 and output must be 16-byte aligned");
  }
}

inline Tile pick_tile(std::int64_t m, std::int64_t n, std::int64_t k, Tile forced) {
  if (forced != Tile::kAuto) return forced;
  if (k % 64 == 0 && m >= 128 && n >= 128) return Tile::k128x128x64;
  if (m <= 64 && n >= 256) return Tile::k64x256x32;
  return Tile::k128x128x32;
}

template <class K>
void fill_common(typename K::Params& p, const ActView& a, const WeightView& w, int up_gate_half) {
  p.problem = {static_cast<int>(a.m), static_cast<int>(w.n), static_cast<int>(a.k)};
  p.pa = decltype(p.pa)(cutlass::layout::RowMajor(static_cast<int>(a.ldx)));
  p.pb = decltype(p.pb)(cutlass::layout::ColumnMajor(static_cast<int>(w.k)));
  p.a = reinterpret_cast<const half_t*>(a.x_f16);
  p.b = reinterpret_cast<const half_t*>(w.w_f16);
  p.x_scale = a.x_scale;
  p.w_scale = w.w_scale;
  p.up_gate_half = up_gate_half;
  p.x_bf16 = a.x_bf16;
  p.ldx_bf16 = a.ldx_bf16;
  p.outlier_row_ptr = w.outlier_row_ptr;
  p.outlier_col = w.outlier_col;
  p.outlier_val = w.outlier_val;
  p.outlier_nnz = w.outlier_nnz;
}

template <class K>
void launch(typename K::Params& p, cudaStream_t stream) {
  using Sw = typename K::TileSwizzle;
  Sw swizzle;
  p.grid_tiled_shape = swizzle.get_tiled_shape(p.problem, {K::kTileM, K::kTileN, 1}, 1);
  p.swizzle_log_tile = swizzle.get_log_tile(p.grid_tiled_shape);
  p.problem_shape = {p.problem.m(), p.problem.n(), 1};
  const dim3 grid = swizzle.get_grid_shape(p.grid_tiled_shape);
  constexpr int kSmem = static_cast<int>(sizeof(typename K::SharedStorage));
  static_assert(kSmem <= 99 * 1024, "shared memory exceeds the sm_86/89/120 opt-in limit");
  if constexpr (kSmem >= 48 * 1024) {
    MI_CUDA_CHECK(cudaFuncSetAttribute(fp16_2lvl_gemm_kernel<K>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
  }
  fp16_2lvl_gemm_kernel<K><<<grid, K::kThreadCount, kSmem, stream>>>(p);
  MI_CUDA_CHECK_LAUNCH();
}

}  // namespace mi::kernels::fp16_2lvl::detail
