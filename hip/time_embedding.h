// Replacement step embedder from a distill bundle's time_embedding.safetensors, ported from
// src/models/moss_dit/distill.{h,cpp}. The four (optionally six) published tensors are read as F32/BF16/F16 and kept as
// fp32; the sinusoid, the SiLU MLP and both matvecs are then computed in fp32 with double sums, and rounded to bf16
// exactly once at the end, as in the CUDA engine. An optional replacement for the models' modulation biases is
// applied by Dit when it installs the embedder.
#pragma once

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace mi::hip {

struct TimeEmbeddingError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct TimeEmbedding {
  std::vector<float> w0;         // [3072, 256]
  std::vector<float> b0;         // [3072]
  std::vector<float> w2;         // [3072, 3072]
  std::vector<float> b2;         // [3072]
  std::vector<float> mod_bias;   // [6 * 3072], empty: use the model's own bias
  std::vector<float> head_bias;  // [2 * 3072], empty: use the model's own bias
};

// Reads the published tensor names, with or without diffusion_model. / model.diffusion_model. prefixes. Any other or
// misshaped tensor, a non-finite value and an I/O failure are rejected with TimeEmbeddingError.
TimeEmbedding load_time_embedding(const std::filesystem::path& file);

// The fp32 time vector [3072] for `timestep`: the float64 sinusoid rounded to fp32, then W2 (SiLU (W0 emb + b0)) + b2
// with the sums in double. Identical to the CUDA engine's time_vector_fp32().
std::vector<float> time_vector_fp32(const TimeEmbedding& te, float timestep);

}  // namespace mi::hip
