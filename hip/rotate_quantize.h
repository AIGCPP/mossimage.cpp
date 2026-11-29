// Host entry points for the ConvRot activation quantizer (implemented in rotate_quantize.hip).
#pragma once

#include <hip/hip_runtime_api.h>

#include <cstdint>

namespace mi::hip {

// Rotate a [rows, k] bf16 row and quantize to [rows, k] int8 with one per-row scale. Requires k a positive multiple of
// 256 up to 32768, rows <= INT32_MAX, ldx % 8 == 0 (bf16 loads), ldq % 16 == 0 (int8 stores) and 16-byte aligned x/q.
void rotate_quantize(const std::uint16_t* x, std::int64_t ldx, std::int64_t rows, std::int64_t k, std::int8_t* q,
                     std::int64_t ldq, float* scale, hipStream_t stream);

// Rotate-and-quantize bf16(situ_glu([rows, 2*k])) into int8 [rows, k]; `k` is the length of each half. Same limits as
// rotate_quantize, with ld (bf16 elements) % 8 == 0 and ldq % 16 == 0.
void rotate_quantize_situ(const std::uint16_t* up_gate, std::int64_t ld, std::int64_t rows, std::int64_t k,
                          std::int8_t* q, std::int64_t ldq, float* scale, hipStream_t stream);

}  // namespace mi::hip
