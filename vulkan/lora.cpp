#include "lora.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>

#include "half.h"
#include "safetensors.h"

namespace mi::vk {
namespace {

enum class Part {
  kDown, kUp, kAlpha, kHadaW1A, kHadaW1B, kHadaW2A, kHadaW2B, kLokrW1, kLokrW1A, kLokrW1B, kLokrW2, kLokrW2A, kLokrW2B,
  kDiff, kDiffB
};

struct SuffixRule {
  std::string_view suffix;
  Part part;
};

constexpr SuffixRule kSuffixes[] = {
    {".lora_linear_layer.down.weight", Part::kDown},
    {".lora_linear_layer.up.weight", Part::kUp},
    {".lora.down.weight", Part::kDown},
    {".lora.up.weight", Part::kUp},
    {".lora_down.weight", Part::kDown},
    {".lora_up.weight", Part::kUp},
    {".lora_A.weight", Part::kDown},
    {".lora_B.weight", Part::kUp},
    {".lora_A.default.weight", Part::kDown},
    {".lora_B.default.weight", Part::kUp},
    {".hada_w1_a", Part::kHadaW1A},
    {".hada_w1_b", Part::kHadaW1B},
    {".hada_w2_a", Part::kHadaW2A},
    {".hada_w2_b", Part::kHadaW2B},
    {".lokr_w1_a", Part::kLokrW1A},
    {".lokr_w1_b", Part::kLokrW1B},
    {".lokr_w2_a", Part::kLokrW2A},
    {".lokr_w2_b", Part::kLokrW2B},
    {".lokr_w1", Part::kLokrW1},
    {".lokr_w2", Part::kLokrW2},
    {".alpha", Part::kAlpha},
    {".diff_b", Part::kDiffB},
    {".diff", Part::kDiff},
};

struct TargetInfo {
  std::int64_t n = 0, k = 0;
  bool has_bias = false;
};

std::map<std::string, TargetInfo> build_moss_targets() {
  std::map<std::string, TargetInfo> t;
  t["video_embedder"] = {3072, 128, true};
  t["time_embedding.0"] = {3072, 256, true};
  t["time_embedding.2"] = {3072, 3072, true};
  t["shared_block_modulation"] = {18432, 3072, true};
  t["video_head_modulation"] = {6144, 3072, true};
  t["final_linear_video"] = {128, 3072, false};
  t["text_embedder.proj"] = {3072, 4096, true};
  for (int b = 0; b < 2; ++b) {
    const std::string p = "text_embedder.blocks." + std::to_string(b) + ".";
    t[p + "qkv"] = {9216, 3072, true};
    t[p + "proj"] = {3072, 3072, true};
    t[p + "ffn_up"] = {8192, 3072, true};
    t[p + "ffn_gate"] = {8192, 3072, true};
    t[p + "ffn_down"] = {3072, 8192, true};
  }
  for (int l = 0; l < 42; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".proj.";
    t[p + "q"] = {3072, 3072, false};
    t[p + "k"] = {3072, 3072, false};
    t[p + "v"] = {3072, 3072, false};
    t[p + "o"] = {3072, 3072, false};
    t[p + "ffn_up_gate"] = {16384, 3072, false};
    t[p + "ffn_down"] = {3072, 8192, false};
  }
  return t;
}

std::string to_underscore(const std::string& dotted) {
  std::string out = dotted;
  for (char& c : out) {
    if (c == '.') c = '_';
  }
  return out;
}

std::optional<double> parse_metadata_alpha(const std::map<std::string, std::string>& meta) {
  for (const char* key : {"lora_adapter_metadata", "adapter_config"}) {
    const auto it = meta.find(key);
    if (it == meta.end()) continue;
    const std::string& s = it->second;
    const std::size_t pos = s.find("lora_alpha");
    if (pos == std::string::npos) continue;
    const std::size_t colon = s.find(':', pos);
    if (colon == std::string::npos) continue;
    try {
      const double v = std::stod(s.substr(colon + 1));
      if (std::isfinite(v) && v > 0.0) return v;
    } catch (const std::exception&) {
    }
  }
  return std::nullopt;
}

enum class Kind { kLowRank, kLoHa, kLoKr, kFull };

struct Adapter {
  Kind kind = Kind::kLowRank;
  const st::File* file = nullptr;
  float strength = 1.0f;
  double alpha_scale = 1.0;
  std::int64_t row0 = 0, stored_rows = 0;
  std::int64_t n = 0, k = 0;
  std::vector<std::string> parts;
  bool lokr_split[2] = {false, false};
  std::string bias_diff;
};

// Fast radix-4 Walsh-Hadamard transform (orthonormal H_g = kron^n(H4) / sqrt(g)), self-inverse.
void fwht_rows(float* data, std::int64_t rows, std::int64_t cols, int group) {
  if (group <= 0) return;
  const auto g = static_cast<std::size_t>(group);
  for (std::int64_t r = 0; r < rows; ++r) {
    float* row = data + r * cols;
    for (std::int64_t c0 = 0; c0 < cols; c0 += group) {
      float* buf = row + c0;
      for (std::size_t stride = 1; stride < g; stride *= 4) {
        for (std::size_t blk = 0; blk < g; blk += stride * 4) {
          for (std::size_t j = 0; j < stride; ++j) {
            const float a = buf[blk + j];
            const float b = buf[blk + j + stride];
            const float c = buf[blk + j + 2 * stride];
            const float d = buf[blk + j + 3 * stride];
            const float sum = 0.5f * (a + b + c + d);
            buf[blk + j] = sum - d;
            buf[blk + j + stride] = sum - c;
            buf[blk + j + 2 * stride] = sum - b;
            buf[blk + j + 3 * stride] = sum - a;
          }
        }
      }
    }
  }
}

std::vector<float> matmul_f64(const std::vector<float>& a, const std::vector<float>& b, std::int64_t m,
                              std::int64_t inner, std::int64_t n) {
  std::vector<float> out(static_cast<std::size_t>(m * n), 0.0f);
  std::vector<double> acc(static_cast<std::size_t>(n));
  for (std::int64_t i = 0; i < m; ++i) {
    std::fill(acc.begin(), acc.end(), 0.0);
    for (std::int64_t r = 0; r < inner; ++r) {
      const double av = a[static_cast<std::size_t>(i * inner + r)];
      const float* br = b.data() + r * n;
      for (std::int64_t j = 0; j < n; ++j) acc[static_cast<std::size_t>(j)] += av * static_cast<double>(br[j]);
    }
    for (std::int64_t j = 0; j < n; ++j) out[static_cast<std::size_t>(i * n + j)] = static_cast<float>(acc[static_cast<std::size_t>(j)]);
  }
  return out;
}

void add_adapters_f32(const std::vector<Adapter>& adapters, float* w, float* bias, std::int64_t n, std::int64_t k) {
  for (const Adapter& a : adapters) {
    const float coef = static_cast<float>(static_cast<double>(a.strength) * a.alpha_scale);
    if (coef == 0.0f) continue;
    if (a.kind == Kind::kLowRank) {
      const std::vector<float> down = a.file->read_f32(a.parts[0]);
      const std::vector<float> up = a.file->read_f32(a.parts[1]);
      const std::int64_t rank = static_cast<std::int64_t>(down.size()) / k;
      const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
      const std::int64_t chunk = (n + hw - 1) / hw;
      std::vector<std::jthread> workers;
      auto work = [&](std::int64_t r0, std::int64_t r1) {
        std::vector<double> acc(static_cast<std::size_t>(k));
        for (std::int64_t r = r0; r < r1; ++r) {
          std::fill(acc.begin(), acc.end(), 0.0);
          const float* ur = up.data() + (a.row0 + r) * rank;
          for (std::int64_t j = 0; j < rank; ++j) {
            const double u = ur[j];
            const float* dj = down.data() + j * k;
            for (std::int64_t c = 0; c < k; ++c) acc[static_cast<std::size_t>(c)] += u * static_cast<double>(dj[c]);
          }
          float* wr = w + r * k;
          for (std::int64_t c = 0; c < k; ++c) {
            wr[c] = wr[c] + coef * static_cast<float>(acc[static_cast<std::size_t>(c)]);
          }
        }
      };
      for (unsigned t = 1; t < hw; ++t) {
        const std::int64_t r0 = std::min(n, static_cast<std::int64_t>(t) * chunk);
        const std::int64_t r1 = std::min(n, r0 + chunk);
        if (r0 < r1) workers.emplace_back(work, r0, r1);
      }
      work(0, std::min(n, chunk));
    } else if (a.kind == Kind::kLoHa) {
      const std::vector<float> w1a = a.file->read_f32(a.parts[0]), w1b = a.file->read_f32(a.parts[1]);
      const std::vector<float> w2a = a.file->read_f32(a.parts[2]), w2b = a.file->read_f32(a.parts[3]);
      const std::int64_t r1 = static_cast<std::int64_t>(w1b.size()) / k;
      const std::int64_t r2 = static_cast<std::int64_t>(w2b.size()) / k;
      std::vector<float> a1_slice(static_cast<std::size_t>(n * r1));
      std::vector<float> a2_slice(static_cast<std::size_t>(n * r2));
      std::memcpy(a1_slice.data(), w1a.data() + a.row0 * r1, a1_slice.size() * 4);
      std::memcpy(a2_slice.data(), w2a.data() + a.row0 * r2, a2_slice.size() * 4);
      const std::vector<float> m1 = matmul_f64(a1_slice, w1b, n, r1, k);
      const std::vector<float> m2 = matmul_f64(a2_slice, w2b, n, r2, k);
      for (std::size_t i = 0; i < m1.size(); ++i) w[i] = w[i] + coef * (m1[i] * m2[i]);
    } else if (a.kind == Kind::kLoKr) {
      std::size_t idx = 0;
      std::vector<float> w1, w2;
      std::int64_t a1 = 0, b1 = 0, c2 = 0, d2 = 0;
      if (a.lokr_split[0]) {
        const auto& sa = a.file->at(a.parts[idx]).shape;
        const auto& sb = a.file->at(a.parts[idx + 1]).shape;
        a1 = sa[0]; b1 = sb[1];
        w1 = matmul_f64(a.file->read_f32(a.parts[idx]), a.file->read_f32(a.parts[idx + 1]), a1, sa[1], b1);
        idx += 2;
      } else {
        const auto& s1 = a.file->at(a.parts[idx]).shape;
        a1 = s1[0]; b1 = s1[1];
        w1 = a.file->read_f32(a.parts[idx++]);
      }
      if (a.lokr_split[1]) {
        const auto& sa = a.file->at(a.parts[idx]).shape;
        const auto& sb = a.file->at(a.parts[idx + 1]).shape;
        c2 = sa[0]; d2 = sb[1];
        w2 = matmul_f64(a.file->read_f32(a.parts[idx]), a.file->read_f32(a.parts[idx + 1]), c2, sa[1], d2);
      } else {
        const auto& s2 = a.file->at(a.parts[idx]).shape;
        c2 = s2[0]; d2 = s2[1];
        w2 = a.file->read_f32(a.parts[idx]);
      }
      for (std::int64_t r = 0; r < n; ++r) {
        const std::int64_t sr = a.row0 + r;
        const std::int64_t i1 = sr / c2, i2 = sr % c2;
        for (std::int64_t j1 = 0; j1 < b1; ++j1) {
          const float v1 = w1[static_cast<std::size_t>(i1 * b1 + j1)];
          const float* w2r = w2.data() + i2 * d2;
          float* wr = w + r * k + j1 * d2;
          for (std::int64_t j2 = 0; j2 < d2; ++j2) wr[j2] = wr[j2] + coef * (v1 * w2r[j2]);
        }
      }
    } else if (a.kind == Kind::kFull && !a.parts.empty()) {
      const std::vector<float> diff = a.file->read_f32(a.parts[0]);
      const float* src = diff.data() + a.row0 * k;
      for (std::int64_t i = 0; i < n * k; ++i) w[i] = w[i] + coef * src[i];
    }
    if (bias != nullptr && !a.bias_diff.empty()) {
      const std::vector<float> bd = a.file->read_f32(a.bias_diff);
      const float* src = bd.data() + a.row0;
      for (std::int64_t i = 0; i < n; ++i) bias[i] = bias[i] + a.strength * src[i];
    }
  }
}

}  // namespace

struct LoraMerger::Impl {
  std::vector<std::unique_ptr<st::File>> files;
  std::map<std::string, std::vector<Adapter>> by_module;
  std::vector<std::string> warnings;
  int matched = 0;
};

LoraMerger::LoraMerger(const std::vector<LoraSpec>& specs) : impl_(std::make_unique<Impl>()) {
  const auto targets = build_moss_targets();
  std::map<std::string, std::string> underscore_to_canonical;
  for (const auto& [name, _] : targets) underscore_to_canonical[to_underscore(name)] = name;
  for (int l = 0; l < 42; ++l) {
    const std::string qkv = "layers." + std::to_string(l) + ".proj.qkv";
    underscore_to_canonical[to_underscore(qkv)] = qkv;
  }

  auto resolve_module = [&](std::string raw) -> std::string {
    for (const char* pfx : {"base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer.", "lora_unet_"}) {
      const std::size_t plen = std::strlen(pfx);
      if (raw.rfind(pfx, 0) == 0) {
        raw = raw.substr(plen);
        break;
      }
    }
    if (targets.count(raw)) return raw;
    if (raw.ends_with(".proj.qkv") && raw.rfind("layers.", 0) == 0) return raw;
    const auto it = underscore_to_canonical.find(raw);
    if (it != underscore_to_canonical.end()) return it->second;
    return {};
  };

  for (const LoraSpec& spec : specs) {
    if (!std::isfinite(spec.strength)) throw std::invalid_argument("vulkan lora: non-finite strength");
    impl_->files.push_back(std::make_unique<st::File>(spec.path));
    const st::File& file = *impl_->files.back();
    const std::optional<double> meta_alpha = parse_metadata_alpha(file.metadata());

    struct Grouped {
      std::map<Part, const st::TensorInfo*> parts;
    };
    std::map<std::string, Grouped> grouped;
    int file_matched = 0;
    for (const st::TensorInfo& t : file.tensors()) {
      bool found = false;
      for (const SuffixRule& r : kSuffixes) {
        if (t.name.size() > r.suffix.size() &&
            t.name.compare(t.name.size() - r.suffix.size(), r.suffix.size(), r.suffix) == 0) {
          const std::string base = t.name.substr(0, t.name.size() - r.suffix.size());
          const std::string mod = resolve_module(base);
          if (!mod.empty()) {
            grouped[mod].parts[r.part] = &t;
          } else {
            impl_->warnings.push_back("ignoring unmapped LoRA tensor: " + t.name);
          }
          found = true;
          break;
        }
      }
      if (!found) impl_->warnings.push_back("ignoring unrecognized LoRA key: " + t.name);
    }

    for (const auto& [mod, g] : grouped) {
      const bool fused_qkv = (mod.ends_with(".proj.qkv") && mod.rfind("layers.", 0) == 0);
      const std::int64_t stored_n = fused_qkv ? 9216 : targets.at(mod).n;
      const std::int64_t stored_k = fused_qkv ? 3072 : targets.at(mod).k;
      std::optional<double> alpha;
      if (const auto it = g.parts.find(Part::kAlpha); it != g.parts.end()) {
        const std::vector<float> av = file.read_f32(it->second->name);
        if (!av.empty()) alpha = static_cast<double>(av[0]);
      } else if (meta_alpha.has_value()) {
        alpha = meta_alpha;
      }

      Adapter a;
      a.file = &file;
      a.strength = spec.strength;
      a.stored_rows = stored_n;
      a.k = stored_k;
      if (const auto bi = g.parts.find(Part::kDiffB); bi != g.parts.end()) a.bias_diff = bi->second->name;

      if (g.parts.count(Part::kDown) && g.parts.count(Part::kUp)) {
        const st::TensorInfo* dn = g.parts.at(Part::kDown);
        const st::TensorInfo* up = g.parts.at(Part::kUp);
        if (dn->shape.size() != 2 || up->shape.size() != 2 || dn->shape[1] != stored_k || up->shape[0] != stored_n ||
            dn->shape[0] != up->shape[1] || dn->shape[0] <= 0) {
          throw std::runtime_error("vulkan lora: shape mismatch for " + mod);
        }
        a.kind = Kind::kLowRank;
        a.parts = {dn->name, up->name};
        a.alpha_scale = alpha.has_value() ? (*alpha / static_cast<double>(dn->shape[0])) : 1.0;
      } else if (g.parts.count(Part::kHadaW1A) && g.parts.count(Part::kHadaW1B) && g.parts.count(Part::kHadaW2A) &&
                 g.parts.count(Part::kHadaW2B)) {
        const st::TensorInfo* w1b = g.parts.at(Part::kHadaW1B);
        a.kind = Kind::kLoHa;
        a.parts = {g.parts.at(Part::kHadaW1A)->name, w1b->name, g.parts.at(Part::kHadaW2A)->name,
                   g.parts.at(Part::kHadaW2B)->name};
        a.alpha_scale = alpha.has_value() ? (*alpha / static_cast<double>(w1b->shape[0])) : 1.0;
      } else if ((g.parts.count(Part::kLokrW1) || (g.parts.count(Part::kLokrW1A) && g.parts.count(Part::kLokrW1B))) &&
                 (g.parts.count(Part::kLokrW2) || (g.parts.count(Part::kLokrW2A) && g.parts.count(Part::kLokrW2B)))) {
        a.kind = Kind::kLoKr;
        double denom = 1.0;
        if (g.parts.count(Part::kLokrW1A)) {
          a.lokr_split[0] = true;
          a.parts.push_back(g.parts.at(Part::kLokrW1A)->name);
          a.parts.push_back(g.parts.at(Part::kLokrW1B)->name);
          denom = static_cast<double>(g.parts.at(Part::kLokrW1B)->shape[0]);
        } else {
          a.parts.push_back(g.parts.at(Part::kLokrW1)->name);
        }
        if (g.parts.count(Part::kLokrW2A)) {
          a.lokr_split[1] = true;
          a.parts.push_back(g.parts.at(Part::kLokrW2A)->name);
          a.parts.push_back(g.parts.at(Part::kLokrW2B)->name);
          denom = static_cast<double>(g.parts.at(Part::kLokrW2B)->shape[0]);
        } else {
          a.parts.push_back(g.parts.at(Part::kLokrW2)->name);
        }
        a.alpha_scale = alpha.has_value() ? (*alpha / denom) : 1.0;
      } else if (g.parts.count(Part::kDiff) || !a.bias_diff.empty()) {
        a.kind = Kind::kFull;
        if (g.parts.count(Part::kDiff)) a.parts.push_back(g.parts.at(Part::kDiff)->name);
        a.alpha_scale = 1.0;
      } else {
        continue;
      }

      if (fused_qkv) {
        const std::string pfx = mod.substr(0, mod.size() - 3);
        const char* names[3] = {"q", "k", "v"};
        for (int j = 0; j < 3; ++j) {
          Adapter sub = a;
          sub.row0 = static_cast<std::int64_t>(j) * 3072;
          sub.n = 3072;
          impl_->by_module[pfx + names[j]].push_back(std::move(sub));
          ++file_matched;
        }
      } else {
        a.row0 = 0;
        a.n = stored_n;
        impl_->by_module[mod].push_back(std::move(a));
        ++file_matched;
      }
    }
    if (file_matched == 0) {
      throw std::runtime_error("vulkan lora: no tensors in " + file.path() + " matched the MOSS-Image DiT");
    }
    impl_->matched += file_matched;
  }
}

LoraMerger::~LoraMerger() = default;

int LoraMerger::matched_adapters() const { return impl_->matched; }
const std::vector<std::string>& LoraMerger::warnings() const { return impl_->warnings; }

void LoraMerger::merge_bf16(const std::string& module, std::uint16_t* w, std::int64_t n, std::int64_t k,
                            std::uint16_t* bias) const {
  const auto it = impl_->by_module.find(module);
  if (it == impl_->by_module.end()) return;
  std::vector<float> wf(static_cast<std::size_t>(n * k));
  for (std::size_t i = 0; i < wf.size(); ++i) wf[i] = bf16_to_float(w[i]);
  std::vector<float> bf;
  if (bias != nullptr) {
    bf.resize(static_cast<std::size_t>(n));
    for (std::int64_t i = 0; i < n; ++i) bf[static_cast<std::size_t>(i)] = bf16_to_float(bias[i]);
  }
  add_adapters_f32(it->second, wf.data(), bias ? bf.data() : nullptr, n, k);
  for (std::size_t i = 0; i < wf.size(); ++i) w[i] = float_to_bf16(wf[i]);
  if (bias != nullptr) {
    for (std::int64_t i = 0; i < n; ++i) bias[i] = float_to_bf16(bf[static_cast<std::size_t>(i)]);
  }
}

void LoraMerger::merge_int8(const std::string& module, std::int8_t* q, float* scale, std::int64_t n, std::int64_t k,
                            int group) const {
  const auto it = impl_->by_module.find(module);
  if (it == impl_->by_module.end()) return;
  // Dequantize (inverse ConvRot), merge in fp32, then re-rotate & requantize per row.
  std::vector<float> wf(static_cast<std::size_t>(n * k));
  for (std::int64_t r = 0; r < n; ++r) {
    const float s = scale[r];
    for (std::int64_t c = 0; c < k; ++c) wf[static_cast<std::size_t>(r * k + c)] = static_cast<float>(q[r * k + c]) * s;
  }
  if (group > 0) fwht_rows(wf.data(), n, k, group);
  add_adapters_f32(it->second, wf.data(), nullptr, n, k);
  if (group > 0) fwht_rows(wf.data(), n, k, group);
  constexpr float kInv127 = 1.0f / 127.0f;
  for (std::int64_t r = 0; r < n; ++r) {
    const float* row = wf.data() + r * k;
    float amax = 0.0f;
    for (std::int64_t c = 0; c < k; ++c) amax = std::max(amax, std::fabs(row[c]));
    const float s = std::max(amax * kInv127, 1e-30f);
    scale[r] = s;
    for (std::int64_t c = 0; c < k; ++c) {
      const float qv = std::nearbyint(row[c] / s);
      q[r * k + c] = static_cast<std::int8_t>(std::clamp(qv, -128.0f, 127.0f));
    }
  }
}

}  // namespace mi::vk
