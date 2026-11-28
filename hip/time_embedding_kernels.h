// fp32 matvec of a bf16 weight matrix by the replacement embedder's fp32 time vector, with an fp32 bias; used only by
// --time-embedding. Each output row is one block, reduced in fp32 and rounded to bf16 once at the end, as in CUDA's
// linear_fp32_row().
#pragma once

#include <cstdint>

#include <hip/hip_runtime.h>

namespace mi::hip {

void time_modulate_f32(const std::uint16_t* weight, const float* x, const float* bias, std::uint16_t* out, int n, int k,
                       hipStream_t stream);

}  // namespace mi::hip
