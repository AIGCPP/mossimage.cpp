#include "time_embedding.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>
#include <unordered_map>
#include <vector>

#include "half.h"
#include "safetensors.h"
#include "weights/quant/quant_codec.h"

namespace mi::hip {
namespace {

constexpr int kDim = 3072, kFreq = 256;

[[noreturn]] void fail(const std::string& what) { throw TimeEmbeddingError("time embedding: " + what); }

std::vector<float> read_f32(const st::File& file, const st::TensorInfo& t) {
  if (t.dtype == "F32") {
    std::vector<float> v(static_cast<std::size_t>(t.bytes / 4));
    file.read(t, v.data());
    return v;
  }
  if (t.dtype == "BF16" || t.dtype == "F16") {
    std::vector<std::uint16_t> raw(static_cast<std::size_t>(t.bytes / 2));
    file.read(t, raw.data());
    std::vector<float> v(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i)
      v[i] = t.dtype == "BF16" ? mi::quant::bf16_to_float(raw[i]) : half_to_float(raw[i]);
    return v;
  }
  fail(t.name + " is " + t.dtype + ", expected F32, BF16 or F16");
}

// The file may carry the engine's model prefixes; accept either spelling for each published name.
std::string canonical(const std::string& name) {
  for (const char* prefix : {"model.diffusion_model.", "diffusion_model."}) {
    const std::size_t n = std::string(prefix).size();
    if (name.compare(0, n, prefix) == 0) return name.substr(n);
  }
  return name;
}

std::size_t numel(const std::vector<std::int64_t>& shape) {
  std::size_t n = 1;
  for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
  return n;
}

std::string shape_string(const std::vector<std::int64_t>& shape) {
  std::string s = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) s += (i ? "," : "") + std::to_string(shape[i]);
  return s + "]";
}

}  // namespace

TimeEmbedding load_time_embedding(const std::filesystem::path& file) {
  if (file.empty()) fail("empty file path");
  try {
    st::File st_file(file);
    std::unordered_map<std::string, const st::TensorInfo*> tensors;
    for (const st::TensorInfo& t : st_file.tensors()) {
      const std::string name = canonical(t.name);
      if (name != "time_embedding.0.weight" && name != "time_embedding.0.bias" && name != "time_embedding.2.weight" &&
          name != "time_embedding.2.bias" && name != "shared_block_modulation.bias" &&
          name != "video_head_modulation.bias")
        fail("unexpected tensor " + t.name);
      if (!tensors.emplace(name, &t).second) fail("duplicate tensor " + t.name);
    }
    TimeEmbedding te;
    const auto get = [&](const char* name, std::vector<std::int64_t> shape, std::vector<float>& dst) {
      const auto it = tensors.find(name);
      if (it == tensors.end()) fail(std::string("missing tensor ") + name);
      if (it->second->shape != shape)
        fail(std::string(name) + " has shape " + shape_string(it->second->shape) + ", expected the published shape");
      dst = read_f32(st_file, *it->second);
      if (dst.size() != numel(shape)) fail(std::string(name) + " has an unexpected byte size");
      for (float v : dst)
        if (!std::isfinite(v)) fail(std::string(name) + " has a non-finite value");
    };
    get("time_embedding.0.weight", {kDim, kFreq}, te.w0);
    get("time_embedding.0.bias", {kDim}, te.b0);
    get("time_embedding.2.weight", {kDim, kDim}, te.w2);
    get("time_embedding.2.bias", {kDim}, te.b2);
    if (tensors.count("shared_block_modulation.bias")) get("shared_block_modulation.bias", {6 * kDim}, te.mod_bias);
    if (tensors.count("video_head_modulation.bias")) get("video_head_modulation.bias", {2 * kDim}, te.head_bias);
    return te;
  } catch (const TimeEmbeddingError&) {
    throw;
  } catch (const std::exception& e) {
    throw TimeEmbeddingError(e.what());
  }
}

std::vector<float> time_vector_fp32(const TimeEmbedding& te, float timestep) {
  constexpr int kHalf = kFreq / 2;
  float emb[kFreq];
  for (int i = 0; i < kHalf; ++i) {
    const double freq = std::pow(10000.0, -static_cast<double>(i) / kHalf);
    const double phase = static_cast<double>(timestep) * freq;
    emb[i] = static_cast<float>(std::cos(phase));
    emb[kHalf + i] = static_cast<float>(std::sin(phase));
  }
  std::vector<float> h(kDim), time(kDim);
  for (int r = 0; r < kDim; ++r) {
    double acc = te.b0[static_cast<std::size_t>(r)];
    const float* w = te.w0.data() + static_cast<std::size_t>(r) * kFreq;
    for (int c = 0; c < kFreq; ++c) acc += static_cast<double>(w[c]) * emb[c];
    const float v = static_cast<float>(acc);
    h[static_cast<std::size_t>(r)] = v / (1.0f + std::exp(-v));
  }
  for (int r = 0; r < kDim; ++r) {
    double acc = te.b2[static_cast<std::size_t>(r)];
    const float* w = te.w2.data() + static_cast<std::size_t>(r) * kDim;
    for (int c = 0; c < kDim; ++c) acc += static_cast<double>(w[c]) * h[static_cast<std::size_t>(c)];
    time[static_cast<std::size_t>(r)] = static_cast<float>(acc);
  }
  return time;
}

}  // namespace mi::hip
