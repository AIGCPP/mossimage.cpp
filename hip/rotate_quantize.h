// Host entry points for the ConvRot activation quantizer (implemented in rotate_quantize.hip).
#pragma once

#include <hip/hip_runtime_api.h>

#include <cstdint>

namespace mi::hip {

// Rotate a [rows, k] bf16 row and quantize to [rows, k] int8 with one per-row scale.
void rotate_quantize(const std::uint16_t* x, std::int64_t ldx, std::int64_t rows, std::int64_t k, std::int8_t* q,
                     std::int64_t ldq, float* scale, hipStream_t stream);

// Rotate-and-quantize bf16(situ_glu([rows, 2*k])) into int8 [rows, k]; `k` is the length of each half.
void rotate_quantize_situ(const std::uint16_t* up_gate, std::int64_t ld, std::int64_t rows, std::int64_t k,
                          std::int8_t* q, std::int64_t ldq, float* scale, hipStream_t stream);

}  // namespace mi::hip
