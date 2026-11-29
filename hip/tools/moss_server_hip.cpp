// moss-server-hip: the HIP backend as a sidecar process for launchers. JSON lines over stdin/stdout, protocol v2
// (docs/server-protocol.md). Like the CUDA server it keeps one resident engine: weights loaded by preload or by the
// first generation stay for later requests with the same model configuration, and release frees them without dropping
// the engine. The protocol's shapes and error codes are the same, and the report is the document moss-infer-hip
// --json-report writes.
//
// Threads: the main thread reads and answers requests; one job (generate, preload, release) runs on a worker thread, so
// cancel and status are answered while it runs; inspect and check run on short-lived threads of their own. Every
// protocol line goes through Output::emit() under one mutex. stdout carries protocol lines only: at startup fd 1 is
// duplicated into a private, non-inheritable protocol stream and then pointed at stderr.
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <csignal>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <fcntl.h>
#include <io.h>
#include <stdlib.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif
#endif

#include "mossinfer/mossinfer.h"
#include "pipeline/pipeline_image.h"
#include "pipeline/png_writer.h"
#include "pipeline/samplers/initial_noise.h"
#include "pipeline/samplers/schedules.h"
#include "tokenizer/prompt_tokens.h"
#include "tokenizer/qwen_bpe.h"
#include "util/json.h"
#include "util/path.h"
#include "util/regular_file.h"

#include "embedding_cache.h"
#include "generate.h"
#include "runtime.h"
#include "sampler.h"
#include "safetensors.h"

namespace {

namespace fs = std::filesystem;

// ---------------------------------------------------------------- constants and JSON output

constexpr int kProtocolVersion = 2;
constexpr std::size_t kMaxLineBytes = std::size_t{1} << 20;
constexpr std::size_t kMaxJsonValues = 1 << 16;
constexpr int kMaxSide = 4096;
constexpr std::int64_t kMaxPixels = 4'200'000;
constexpr int kMaxSteps = 10000;
constexpr std::int64_t kMaxSeed = std::int64_t{1} << 53;
constexpr std::size_t kMaxLoras = 64;
constexpr std::size_t kMaxInspects = 2;

using mi::json::Value;

// Copies of tools/server/json_out.h (that directory is not on this target's include path).
namespace jout {

inline std::size_t utf8_sequence_length(std::string_view s, std::size_t i) {
  const auto at = [&](std::size_t k) { return static_cast<unsigned char>(s[k]); };
  const unsigned char c = at(i);
  if (c < 0x80) return 1;
  std::size_t n = 0;
  unsigned char lo = 0x80, hi = 0xbf;
  if (c >= 0xc2 && c <= 0xdf) n = 2;
  else if (c >= 0xe0 && c <= 0xef) {
    n = 3;
    lo = c == 0xe0 ? 0xa0 : 0x80;
    hi = c == 0xed ? 0x9f : 0xbf;
  } else if (c >= 0xf0 && c <= 0xf4) {
    n = 4;
    lo = c == 0xf0 ? 0x90 : 0x80;
    hi = c == 0xf4 ? 0x8f : 0xbf;
  }
  else return 0;
  if (i + n > s.size() || at(i + 1) < lo || at(i + 1) > hi) return 0;
  for (std::size_t k = 2; k < n; ++k) {
    if (at(i + k) < 0x80 || at(i + k) > 0xbf) return 0;
  }
  return n;
}

inline std::string str(std::string_view s) {
  std::string out = "\"";
  for (std::size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c >= 0x80) {
      const std::size_t n = utf8_sequence_length(s, i);
      if (n == 0) {
        out += "\\ufffd";
        ++i;
      } else {
        out.append(s, i, n);
        i += n;
      }
      continue;
    }
    ++i;
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out += static_cast<char>(c);
        }
    }
  }
  return out + "\"";
}

inline std::string num(double d) {
  if (!std::isfinite(d)) return "null";
  char buf[32];
  const std::to_chars_result res = std::to_chars(buf, buf + sizeof(buf), d, std::chars_format::general, 6);
  if (res.ec != std::errc()) return "null";
  return std::string(buf, res.ptr);
}

inline std::string one_line(const char* json) {
  if (json == nullptr) return "null";
  std::string out;
  for (const char* p = json; *p != '\0'; ++p) {
    if (*p != '\n' && *p != '\r') out += *p;
  }
  return out;
}

}  // namespace jout

using jout::num;
using jout::one_line;
using jout::str;
using jout::utf8_sequence_length;

std::string tf(bool b) { return b ? "true" : "false"; }
std::string or_null(double v) { return v < 0 ? "null" : num(v); }

std::string id_json(const Value* id) {
  if (id == nullptr || id->is_null()) return "null";
  if (id->is_string()) return str(id->as_string());
  return std::to_string(id->as_int());
}

struct RequestError : std::runtime_error {
  RequestError(std::string c, const std::string& message) : std::runtime_error(message), code(std::move(c)) {}
  std::string code;
};

std::string error_json(const std::string& code, const std::string& message) {
  return "{\"code\":" + str(code) + ",\"message\":" + str(message) + "}";
}

class Output {
 public:
  explicit Output(std::FILE* f) : f_(f) {}
  bool emit(const std::string& line) {
    const std::lock_guard<std::mutex> lock(mu_);
    if (broken_) return false;
    if (std::fwrite(line.data(), 1, line.size(), f_) != line.size() || std::fputc('\n', f_) == EOF || std::fflush(f_) != 0) {
      broken_ = true;
    }
    return !broken_;
  }
  void log(const std::string& level, const std::string& message, const std::string& id = "") {
    emit("{\"event\":\"log\"" + (id.empty() ? std::string() : ",\"id\":" + id) + ",\"level\":" + str(level) +
         ",\"message\":" + str(message) + "}");
  }

 private:
  std::FILE* f_;
  std::mutex mu_;
  bool broken_ = false;
};

// ---------------------------------------------------------------- accepted names

constexpr const char* kModeNames[] = {"min_memory", "balanced", "max_speed"};
constexpr const char* kBlockPathNames[] = {"default", "op_by_op", "fused", "fused_graphs"};
constexpr const char* kTierNames[] = {"reference", "high"};
constexpr const char* kAttentionNames[] = {"default", "exact", "q8_fp16", "q8_fp16_f32acc", "q8_fp8", "q8_fp8_f32acc"};
constexpr const char* kDitDirectIoNames[] = {"auto", "buffered", "direct"};
constexpr const char* kTeHostPinNames[] = {"auto", "on", "off"};
constexpr const char* kSamplerNames[] = {"euler", "ab2", "euler_ancestral", "heun", "dpmpp_2m", "dpmpp_2m_sde",
                                         "er_sde", "res_multistep"};
constexpr const char* kSchedulerNames[] = {"moss", "simple", "normal", "karras", "exponential", "beta", "sgm_uniform"};
constexpr const char* kNoiseLayoutNames[] = {"official", "batch_stream"};
constexpr const char* kNoiseSourceNames[] = {"philox", "philox_device", "brownian_tree"};
constexpr const char* kResizeNames[] = {"crop", "fit", "stretch"};
constexpr const char* kMaskEncodingNames[] = {"u8", "binary01"};
constexpr const char* kStepCacheNames[] = {"off", "fbcache"};
constexpr const char* kLoraPlacementNames[] = {"default", "merge", "side_branch"};
constexpr const char* kGuidanceNames[] = {"host", "moss"};
constexpr const char* kStepOutputNames[] = {"rows", "guided_velocity", "guided_denoised"};
constexpr const char* kDtypeNames[] = {"f32", "bf16"};

struct ValueTable {
  const char* param;
  std::span<const char* const> names;
};
constexpr ValueTable kValueTables[] = {
    {"mode", kModeNames},           {"block_path", kBlockPathNames},       {"tier", kTierNames},
    {"attention", kAttentionNames}, {"dit_direct_io", kDitDirectIoNames},  {"te_host_pin", kTeHostPinNames},
    {"sampler", kSamplerNames},     {"scheduler", kSchedulerNames},        {"noise_layout", kNoiseLayoutNames},
    {"noise_source", kNoiseSourceNames}, {"resize", kResizeNames},         {"mask_encoding", kMaskEncodingNames},
    {"step_cache", kStepCacheNames}, {"lora_placement", kLoraPlacementNames}, {"guidance", kGuidanceNames},
    {"output", kStepOutputNames},   {"dtype", kDtypeNames},
};

template <std::size_t N>
bool has_name(const char* const (&table)[N], const std::string& v) {
  for (const char* n : table) {
    if (v == n) return true;
  }
  return false;
}

template <std::size_t N>
std::string names_text(const char* const (&table)[N]) {
  std::string s;
  for (std::size_t i = 0; i < N; ++i) {
    s += std::string(i == 0 ? "" : i + 1 == N ? " or " : ", ") + "\"" + table[i] + "\"";
  }
  return s;
}

// ---------------------------------------------------------------- params

class Params {
 public:
  explicit Params(const Value* v) {
    if (v != nullptr && !v->is_null()) {
      if (!v->is_object()) throw RequestError("invalid_params", "params must be an object");
      obj_ = &v->as_object();
    }
  }
  void only(std::initializer_list<std::string_view> known) const {
    if (obj_ == nullptr) return;
    for (std::size_t i = 0; i < obj_->size(); ++i) {
      const std::string& k = (*obj_)[i].first;
      bool ok = false;
      for (const std::string_view n : known) ok = ok || k == n;
      if (!ok) throw RequestError("invalid_params", "unknown parameter \"" + k + "\"");
      for (std::size_t j = 0; j < i; ++j) {
        if ((*obj_)[j].first == k) throw RequestError("invalid_params", "parameter \"" + k + "\" given more than once");
      }
    }
  }
  const Value* find(std::string_view key) const {
    if (obj_ == nullptr) return nullptr;
    for (const auto& [k, v] : *obj_) {
      if (k == key) return v.is_null() ? nullptr : &v;
    }
    return nullptr;
  }
  bool is_null(std::string_view key) const {
    if (obj_ == nullptr) return false;
    for (const auto& [k, v] : *obj_) {
      if (k == key) return v.is_null();
    }
    return false;
  }
  std::optional<std::string> string(std::string_view key) const {
    const Value* v = find(key);
    if (v == nullptr) return std::nullopt;
    if (!v->is_string()) throw bad(key, "a string");
    if (v->as_string().find('\0') != std::string::npos) throw bad(key, "a string without NUL characters");
    return v->as_string();
  }
  void only_keys(std::span<const std::string_view> known) const {
    if (obj_ == nullptr) return;
    for (std::size_t i = 0; i < obj_->size(); ++i) {
      const std::string& k = (*obj_)[i].first;
      bool ok = false;
      for (const std::string_view n : known) ok = ok || k == n;
      if (!ok) throw RequestError("invalid_params", "unknown parameter \"" + k + "\"");
      for (std::size_t j = 0; j < i; ++j) {
        if ((*obj_)[j].first == k) throw RequestError("invalid_params", "parameter \"" + k + "\" given more than once");
      }
    }
  }
  std::optional<std::string> path(std::string_view key) const {
    std::optional<std::string> v = string(key);
    if (v && v->empty()) throw bad(key, "a non-empty path");
    return v;
  }
  std::optional<std::int64_t> integer(std::string_view key, std::int64_t lo, std::int64_t hi) const {
    const Value* v = find(key);
    if (v == nullptr) return std::nullopt;
    if (!v->is_int() || v->as_int() < lo || v->as_int() > hi) {
      throw bad(key, "an integer in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
    }
    return v->as_int();
  }
  std::optional<double> number(std::string_view key) const {
    const Value* v = find(key);
    if (v == nullptr) return std::nullopt;
    if (!v->is_number()) throw bad(key, "a number");
    return v->as_double();
  }
  std::optional<bool> boolean(std::string_view key) const {
    const Value* v = find(key);
    if (v == nullptr) return std::nullopt;
    if (!v->is_bool()) throw bad(key, "true or false");
    return v->as_bool();
  }
  std::optional<std::vector<std::int32_t>> layers(std::string_view key) const {
    const Value* v = find(key);
    if (v == nullptr) return std::nullopt;
    std::vector<std::int32_t> out;
    if (v->is_array()) {
      for (const Value& e : v->as_array()) {
        if (!e.is_int() || e.as_int() < 0 || e.as_int() > 1024) throw bad(key, "an array of block indices");
        out.push_back(static_cast<std::int32_t>(e.as_int()));
      }
      return out;
    }
    if (!v->is_string()) throw bad(key, "an integer array or a comma-separated string");
    const std::string& s = v->as_string();
    if (s.find_first_not_of(" \t") == std::string::npos) return out;
    for (std::size_t pos = 0; pos <= s.size();) {
      const std::size_t comma = std::min(s.find(',', pos), s.size());
      const std::string item = s.substr(pos, comma - pos);
      const std::size_t first = item.find_first_not_of(" \t");
      const std::string digits = first == std::string::npos ? "" : item.substr(first, item.find_last_not_of(" \t") - first + 1);
      if (digits.empty() || digits.size() > 4 || digits.find_first_not_of("0123456789") != std::string::npos) {
        throw bad(key, "comma-separated integer block indices, e.g. \"22, 24\"");
      }
      out.push_back(static_cast<std::int32_t>(std::stoi(digits)));
      pos = comma + 1;
    }
    return out;
  }
  template <std::size_t N>
  std::optional<std::string> name(std::string_view key, const char* const (&table)[N]) const {
    const std::optional<std::string> v = string(key);
    if (!v) return std::nullopt;
    if (has_name(table, *v)) return *v;
    throw bad(key, names_text(table));
  }
  struct Hires {
    std::int32_t width = 0, height = 0, steps = 0;
    std::optional<double> strength;
  };
  std::optional<Hires> hires(std::string_view key) const {
    const Value* v = find(key);
    if (v == nullptr) return std::nullopt;
    const std::string k0(key);
    if (!v->is_object()) throw bad(key, "an object {\"width\", \"height\", \"strength\"?, \"steps\"?}");
    Hires h;
    bool have_width = false, have_height = false, have_steps = false;
    constexpr std::int64_t kI32 = std::numeric_limits<std::int32_t>::max();
    for (const auto& [k, m] : v->as_object()) {
      if (k == "strength") {
        if (h.strength) throw RequestError("invalid_params", "\"" + k0 + "\" has \"strength\" more than once");
        if (!m.is_number()) throw bad(k0 + ".strength", "a number");
        h.strength = m.as_double();
        continue;
      }
      bool* seen = k == "width" ? &have_width : k == "height" ? &have_height : k == "steps" ? &have_steps : nullptr;
      if (seen == nullptr) throw RequestError("invalid_params", "\"" + k0 + "\" has an unknown member \"" + k + "\"");
      if (*seen) throw RequestError("invalid_params", "\"" + k0 + "\" has \"" + k + "\" more than once");
      *seen = true;
      const std::int64_t lo = k == "steps" ? 0 : 1;
      if (!m.is_int() || m.as_int() < lo || m.as_int() > kI32) {
        throw bad(k0 + "." + k, "an integer in [" + std::to_string(lo) + ", " + std::to_string(kI32) + "]");
      }
      (k == "width" ? h.width : k == "height" ? h.height : h.steps) = static_cast<std::int32_t>(m.as_int());
    }
    if (!have_width || !have_height) throw RequestError("invalid_params", "\"" + k0 + "\" needs \"width\" and \"height\"");
    return h;
  }
  struct Lora {
    std::string path;
    double strength = 1.0;
  };
  std::optional<std::vector<Lora>> loras(std::string_view key) const {
    const Value* v = find(key);
    if (v == nullptr) return std::nullopt;
    if (!v->is_array()) throw bad(key, "an array of {\"path\", \"strength\"} objects");
    std::vector<Lora> out;
    for (const Value& e : v->as_array()) {
      const std::string item = std::string(key) + "[" + std::to_string(out.size()) + "]";
      if (!e.is_object()) throw bad(item, "an object {\"path\": string, \"strength\": number}");
      Lora l;
      bool have_strength = false;
      for (const auto& [k, m] : e.as_object()) {
        if ((k == "path" && !l.path.empty()) || (k == "strength" && have_strength)) {
          throw RequestError("invalid_params", "\"" + item + "\" has \"" + k + "\" more than once");
        }
        if (k == "path") {
          if (!m.is_string() || m.as_string().empty()) throw bad(item + ".path", "a non-empty string (the LoRA file)");
          if (m.as_string().find('\0') != std::string::npos) throw bad(item + ".path", "a string without NUL characters");
          l.path = m.as_string();
        } else if (k == "strength") {
          if (!m.is_number()) throw bad(item + ".strength", "a number");
          l.strength = m.as_double();
          have_strength = true;
        } else {
          throw RequestError("invalid_params", "\"" + item + "\" has an unknown member \"" + k + "\"");
        }
      }
      if (l.path.empty()) throw RequestError("invalid_params", "\"" + item + ".path\" (the LoRA file) is required");
      out.push_back(std::move(l));
    }
    return out;
  }

 private:
  static RequestError bad(std::string_view key, const std::string& what) {
    return RequestError("invalid_params", "\"" + std::string(key) + "\" must be " + what);
  }
  const mi::json::Object* obj_ = nullptr;
};

// ---------------------------------------------------------------- request configuration

struct EngineConfig {
  fs::path model;
  std::string mode = "max_speed", tier = "high", block_path = "default", attention = "default";
  std::string dit_direct_io = "auto", te_host_pin = "auto";
  fs::path cache_dir, dit_file, te_file, vae_file, time_embedding, distill;
  bool embedding_cache = true, direct_io = false, lora_strict = false;
  std::int64_t device = 0, vram_budget = 0, vram_reserve = 0, host_ram_budget = 0;
};

void require_file(const fs::path& path, const std::string& param) {
  const mi::util::FileInfo info = mi::util::file_info(path);
  if (!info.regular()) {
    throw RequestError("invalid_params", "\"" + param + "\" must name an existing regular file: " + mi::util::path_utf8(path));
  }
}

// load's files/bundle are checked by load itself (the C engine does it on CUDA): a missing component is an engine-level
// invalid_argument naming this protocol's parameter, not a wrong-typed request. Generate's paths keep invalid_params.
void require_load_file(const fs::path& path, const std::string& param) {
  const mi::util::FileInfo info = mi::util::file_info(path);
  if (!info.regular()) {
    throw RequestError("invalid_argument", "\"" + param + "\": file not found or not a regular file: " + mi::util::path_utf8(path));
  }
}

void require_directory(const fs::path& path, const std::string& param, bool bundle = false) {
  const mi::util::FileInfo info = mi::util::file_info(path);
  if (!info.directory()) {
    throw RequestError("invalid_argument", "\"" + param + "\"" + (bundle ? " (bundle directory)" : "") +
                                              ": not found or not a directory: " + mi::util::path_utf8(path));
  }
}

// A distill path is not read by this backend, but it still has to name something real: a bundle directory (the
// protocol's meaning) or a plain file (accepted for callers that pass the bundle's file directly).
void require_distill(const fs::path& path) {
  const mi::util::FileInfo info = mi::util::file_info(path);
  if (!info.exists()) {
    throw RequestError("invalid_argument", "\"distill\": not found or not a directory: " + mi::util::path_utf8(path));
  }
}

EngineConfig engine_request(const Params& p) {
  p.only({"model", "mode", "device", "vram_budget_bytes", "vram_reserve_bytes", "host_ram_budget_bytes", "cache_dir",
          "embedding_cache", "direct_io", "block_path", "dit_file", "text_encoder_file", "vae_file", "tier", "attention",
          "lora_strict", "time_embedding_file", "distill", "certificate_dirs", "dit_direct_io", "te_host_pin"});
  EngineConfig e;
  const std::optional<std::string> model = p.path("model");
  if (!model) throw RequestError("invalid_params", "\"model\" (bundle directory) is required");
  e.model = mi::util::path_from_utf8(*model);
  if (const auto v = p.name("mode", kModeNames)) e.mode = *v;
  // The CLI's vram_option_bytes/vram_bytes bounds: a budget is at least 1 MiB (when given) and at most 1024 GiB.
  constexpr std::int64_t kMaxBytes = std::int64_t{1024} << 30;
  constexpr std::int64_t kMinBytes = std::int64_t{1} << 20;
  const auto budget = [&](const char* key, std::int64_t& dst) {
    const auto v = p.integer(key, 0, kMaxBytes);
    if (!v) return;
    if (*v > 0 && *v < kMinBytes) {
      throw RequestError("invalid_params", std::string("\"") + key + "\" must be at least 1 MiB");
    }
    dst = *v;
  };
  if (const auto v = p.integer("device", 0, 1024)) e.device = *v;
  budget("vram_budget_bytes", e.vram_budget);
  budget("vram_reserve_bytes", e.vram_reserve);
  budget("host_ram_budget_bytes", e.host_ram_budget);
  if (const auto v = p.string("cache_dir")) e.cache_dir = mi::util::path_from_utf8(*v);
  if (const auto v = p.boolean("embedding_cache")) e.embedding_cache = *v;
  if (const auto v = p.boolean("direct_io")) e.direct_io = *v;
  if (const auto v = p.name("block_path", kBlockPathNames)) e.block_path = *v;
  if (const auto v = p.string("dit_file")) e.dit_file = mi::util::path_from_utf8(*v);
  if (const auto v = p.string("text_encoder_file")) e.te_file = mi::util::path_from_utf8(*v);
  if (const auto v = p.string("vae_file")) e.vae_file = mi::util::path_from_utf8(*v);
  if (const auto v = p.name("attention", kAttentionNames)) e.attention = *v;
  if (const auto v = p.boolean("lora_strict")) e.lora_strict = *v;
  if (const auto v = p.path("time_embedding_file")) e.time_embedding = mi::util::path_from_utf8(*v);
  if (const auto v = p.path("distill")) e.distill = mi::util::path_from_utf8(*v);
  // "certificate_dirs" is reserved since 2.0: accepted and ignored.
  if (const auto v = p.name("dit_direct_io", kDitDirectIoNames)) e.dit_direct_io = *v;
  if (const auto v = p.name("te_host_pin", kTeHostPinNames)) e.te_host_pin = *v;
  const std::optional<std::string> tier = p.name("tier", kTierNames);
  if (!tier) throw RequestError("invalid_params", "\"tier\" is required: reference or high");
  if (*tier == "turbo") throw RequestError("invalid_params", "\"tier\" must be reference or high; \"turbo\" is not supported by this backend");
  e.tier = *tier;
  // All of this runs before load() touches its state: a failed load leaves the previous engine in place.
  require_directory(e.model, "model", true);
  if (!e.dit_file.empty()) require_load_file(e.dit_file, "dit_file");
  if (!e.te_file.empty()) require_load_file(e.te_file, "text_encoder_file");
  if (!e.vae_file.empty()) require_load_file(e.vae_file, "vae_file");
  if (!e.time_embedding.empty()) require_load_file(e.time_embedding, "time_embedding_file");
  if (!e.distill.empty()) require_distill(e.distill);
  return e;
}

struct LoraSpec {
  fs::path file;
  double strength = 1.0;
};

struct GenConfig {
  fs::path output, preview, init_image, mask, distill;
  fs::path dit_file, te_file, vae_file;  // copied from the load config when a job starts
  std::string prompt, negative;
  int width = 1024, height = 1024, steps = 50, max_seq = 4096;
  // eta and s_noise keep CUDA's defaults (protocol and CLI alike): eta > 0 also enables the HIP engine's noise.
  double cfg = 3.0, shift = 5.0, flow_multiplier = 1.0, eta = 1.0, s_noise = 1.0;
  double slg_scale = 0.0, slg_start = 0.0, slg_stop = 1.0, cfg_truncation = 1.0, step_cache_threshold = 0.0;
  double strength = 0.75, hires_strength = 0.45;
  std::int64_t seed = 42;
  std::vector<int> skip{22}, slg;
  std::string sampler = "euler", scheduler = "moss", noise_layout = "official", noise_source = "philox";
  std::string resize = "crop", mask_encoding = "u8", step_cache = "off", lora_placement = "default";
  std::string mode = "max_speed", tier = "high";
  std::vector<LoraSpec> loras;
  bool save_metadata = true, include_prompts = true, size_given = false, have_hires = false;
  bool keep_host_copy = true;  // release
  int hires_width = 0, hires_height = 0, hires_steps = 0, preview_every = 1;
};

// What the resident HIP engine must load for a job. LoRAs are per-generate in this protocol, so they belong here and
// a change in the adapter set reloads the DiT; the bundle's paths and budgets come from the load config.
mi::hip::LoadConfig residency_config(const EngineConfig& e, const GenConfig& g) {
  mi::hip::LoadConfig c;
  c.model_dir = e.model;
  c.dit_file = e.dit_file;
  c.te_file = e.te_file;
  c.vae_file = e.vae_file;
  c.time_embedding_file = e.time_embedding;
  c.vram_budget = static_cast<std::uint64_t>(std::max<std::int64_t>(0, e.vram_budget));
  c.memory_mode = e.mode == "min_memory" ? mi::hip::MemoryMode::kMinMemory
                  : e.mode == "balanced" ? mi::hip::MemoryMode::kBalanced
                                         : mi::hip::MemoryMode::kMaxSpeed;
  c.int8_dit = e.tier == "high";
  for (const LoraSpec& l : g.loras) c.loras.push_back({l.file, static_cast<float>(l.strength)});
  return c;
}

// Shape hints used only when weights are actually loaded. Both generate and preload use max_sequence_length rather
// than this prompt's token count, so changing the prompt does not re-plan (and reload) a resident engine.
mi::hip::LoadHint residency_hint(const GenConfig& g, std::size_t cond_tokens = 0, std::size_t uncond_tokens = 0) {
  mi::hip::LoadHint h;
  h.width = static_cast<std::uint32_t>(std::max(16, g.width));
  h.height = static_cast<std::uint32_t>(std::max(16, g.height));
  h.cond_tokens = cond_tokens != 0 ? cond_tokens : static_cast<std::size_t>(std::max(1, g.max_seq));
  h.uncond_tokens = uncond_tokens != 0 ? uncond_tokens : static_cast<std::size_t>(std::max(1, g.max_seq));
  h.cfg = std::fabs(g.cfg - 1.0) > 1e-12;
  // The third DiT row's activation budget, as generate.cpp's hint_from_request(): a non-empty SLG set with a nonzero
  // scale. A stale "no SLG" plan would keep too few blocks resident under a hard VRAM budget.
  h.slg = !g.slg.empty() && g.slg_scale > 0;
  h.step_cache_threshold = g.step_cache == "fbcache"
                               ? static_cast<float>(g.step_cache_threshold > 0 ? g.step_cache_threshold : 0.03)
                               : 0.0f;
  return h;
}

constexpr std::array<std::string_view, 42> kGenKeys = {
    "output", "prompt", "negative_prompt", "width", "height", "steps", "cfg", "shift", "seed",
    "uncond_skip_layers", "slg_layers", "slg_scale", "slg_start", "slg_stop", "max_sequence_length", "sampler",
    "scheduler", "flow_multiplier", "noise_layout", "noise_source", "eta", "s_noise", "dataspace", "loras",
    "save_metadata", "include_prompts", "preview_output", "preview_every", "init_image", "mask", "mask_encoding",
    "denoise_strength", "resize", "hires", "distill", "control", "cfg_truncation", "step_cache", "references",
    "lora_placement", "step_cache_threshold", "vision_references"};

std::span<const std::string_view> gen_keys() { return kGenKeys; }

void reject_unsupported(const Params& p) {
  for (const char* key : {"dataspace", "control", "references", "vision_references"}) {
    if (p.find(key) != nullptr) {
      throw RequestError("invalid_params", std::string("\"") + key + "\" is not supported by this backend");
    }
  }
}

GenConfig gen_request(const Params& p, bool preload, bool for_check = false) {
  p.only_keys(gen_keys());
  reject_unsupported(p);
  if (p.find("distill") != nullptr) {
    throw RequestError("invalid_params",
                       "\"distill\" is not supported by this backend: a distill bundle is not available; "
                       "use load.time_embedding_file for the step embedding instead");
  }
  GenConfig g;
  if (preload) {
    // The preload method's params are generate's without the output and PNG options; these names are refused there.
    for (const char* key : {"output", "preview_output", "preview_every", "save_metadata", "include_prompts"}) {
      if (p.find(key) != nullptr) throw RequestError("invalid_params", std::string("unknown parameter \"") + key + "\"");
    }
  }
  if (!preload && !for_check) {
    const std::optional<std::string> output = p.path("output");
    if (!output) throw RequestError("invalid_params", "\"output\" (PNG path) is required");
    g.output = mi::util::path_from_utf8(*output);
  } else if (const auto output = p.string("output")) {
    g.output = mi::util::path_from_utf8(*output);
  }
  g.prompt = p.string("prompt").value_or("");
  g.negative = p.string("negative_prompt").value_or("");
  if (!preload && !for_check && mi::tok::python_strip(g.prompt).empty()) {
    throw RequestError("invalid_params", "\"prompt\" must not be blank");
  }
  const auto checked_side = [&](const std::string& key, int& dst) {
    if (const auto v = p.integer(key, 16, kMaxSide)) {
      if (*v % 16 != 0) throw RequestError("invalid_params", "Height and width must be positive multiples of 16.");
      dst = static_cast<int>(*v);
      g.size_given = true;
    }
  };
  checked_side("width", g.width);
  checked_side("height", g.height);
  if (std::int64_t{g.width} * g.height > kMaxPixels) {
    throw RequestError("invalid_params", "Image size must be at most 4.2 megapixels (e.g. 2048x2048); the model is meant for 0.25 to 4 megapixels.");
  }
  const auto positive = [&](const std::string& key, int lo) {
    const auto v = p.integer(key, lo, kMaxSteps);
    return v;
  };
  if (const auto v = positive("steps", 1)) g.steps = static_cast<int>(*v);
  if (const auto v = p.number("cfg")) {
    if (!std::isfinite(*v) || *v < 0 || std::fabs(*v) > static_cast<double>(std::numeric_limits<float>::max())) {
      throw RequestError("invalid_params", "\"cfg\" must be a finite number >= 0");
    }
    g.cfg = *v;
  }
  if (const auto v = p.number("shift")) {
    if (!std::isfinite(*v) || *v <= 0 || std::fabs(*v) > static_cast<double>(std::numeric_limits<float>::max())) {
      throw RequestError("invalid_params", "\"shift\" must be a finite number > 0");
    }
    g.shift = *v;
  }
  if (p.is_null("seed")) g.seed = -1;
  else if (const auto v = p.integer("seed", -1, kMaxSeed)) g.seed = *v;
  if (auto v = p.layers("uncond_skip_layers")) {
    for (const int layer : *v) {
      if (layer >= mi::hip::kDiTLayers) throw RequestError("invalid_params", "\"uncond_skip_layers\" must contain block indices below " + std::to_string(mi::hip::kDiTLayers));
    }
    g.skip = std::move(*v);
  } else if (p.is_null("uncond_skip_layers")) {
    g.skip.clear();
  }
  if (auto v = p.layers("slg_layers")) {
    for (const int layer : *v) {
      if (layer >= mi::hip::kDiTLayers) throw RequestError("invalid_params", "\"slg_layers\" must contain block indices below " + std::to_string(mi::hip::kDiTLayers));
    }
    g.slg = std::move(*v);
  }
  const auto finite_nonnegative = [](double v) {
    return std::isfinite(v) && v >= 0 && v <= static_cast<double>(std::numeric_limits<float>::max());
  };
  if (const auto v = p.number("slg_scale")) {
    if (!finite_nonnegative(*v)) throw RequestError("invalid_params", "\"slg_scale\" must be a finite number >= 0");
    g.slg_scale = *v;
  }
  if (const auto v = p.number("slg_start")) {
    if (!finite_nonnegative(*v) || *v > 1) throw RequestError("invalid_params", "\"slg_start\" must be a number in [0, 1]");
    g.slg_start = *v;
  }
  if (const auto v = p.number("slg_stop")) {
    if (!finite_nonnegative(*v) || *v > 1) throw RequestError("invalid_params", "\"slg_stop\" must be a number in [0, 1]");
    g.slg_stop = *v;
  }
  // An empty window (start == stop) is accepted by CUDA and the CLI as "SLG off"; the engine's half-open step test
  // never enables it. Refuse only an inverted window.
  if (g.slg_start > g.slg_stop) {
    throw RequestError("invalid_params", "\"slg_scale\" must be nonnegative and 0 <= slg_start <= slg_stop <= 1");
  }
  if (const auto v = p.integer("max_sequence_length", 1, 4096)) g.max_seq = static_cast<int>(*v);
  if (const auto v = p.name("sampler", kSamplerNames)) g.sampler = *v;
  if (const auto v = p.name("scheduler", kSchedulerNames)) g.scheduler = *v;
  if (const auto v = p.name("noise_layout", kNoiseLayoutNames)) g.noise_layout = *v;
  if (const auto v = p.name("noise_source", kNoiseSourceNames)) g.noise_source = *v;
  if (const auto v = p.number("flow_multiplier")) {
    if (!std::isfinite(*v) || *v <= 0) throw RequestError("invalid_params", "\"flow_multiplier\" must be positive and finite");
    g.flow_multiplier = *v;
  }
  if (const auto v = p.number("eta")) {
    if (!finite_nonnegative(*v)) throw RequestError("invalid_params", "\"eta\" must be a finite number >= 0");
    g.eta = *v;
  }
  if (const auto v = p.number("s_noise")) {
    if (!finite_nonnegative(*v)) throw RequestError("invalid_params", "\"s_noise\" must be a finite number >= 0");
    g.s_noise = *v;
  }
  if (auto v = p.loras("loras")) {
    if (v->size() > kMaxLoras) throw RequestError("invalid_params", "\"loras\" may hold at most 64 entries");
    for (std::size_t i = 0; i < v->size(); ++i) {
      const Params::Lora& l = (*v)[i];
      const std::string item = "loras[" + std::to_string(i) + "]";
      if (!std::isfinite(l.strength)) {
        throw RequestError("invalid_params", "\"" + item + ".strength\" must be finite");
      }
      const fs::path file = mi::util::path_from_utf8(l.path);
      require_file(file, item + ".path");
      g.loras.push_back({file, l.strength});
    }
  }
  if (const auto v = p.boolean("save_metadata")) g.save_metadata = *v;
  if (const auto v = p.boolean("include_prompts")) g.include_prompts = *v;
  if (const auto v = p.string("preview_output")) {
    if (v->empty()) throw RequestError("invalid_params", "\"preview_output\" must be a PNG path");
    g.preview = mi::util::path_from_utf8(*v);
  }
  if (const auto v = p.integer("preview_every", 1, kMaxSteps)) g.preview_every = static_cast<int>(*v);
  if (g.preview.empty() && p.find("preview_every") != nullptr) {
    throw RequestError("invalid_params", "\"preview_every\" needs \"preview_output\"");
  }
  if (const auto v = p.path("init_image")) {
    g.init_image = mi::util::path_from_utf8(*v);
    require_file(g.init_image, "init_image");
  }
  if (const auto v = p.path("mask")) {
    g.mask = mi::util::path_from_utf8(*v);
    require_file(g.mask, "mask");
    if (g.init_image.empty()) throw RequestError("invalid_params", "\"mask\" needs \"init_image\"");
  }
  if (const auto v = p.name("mask_encoding", kMaskEncodingNames)) g.mask_encoding = *v;
  if (const auto v = p.name("resize", kResizeNames)) g.resize = *v;
  const bool strength_given = p.find("denoise_strength") != nullptr;
  if (const auto v = p.number("denoise_strength")) {
    if (!std::isfinite(*v) || *v < 0 || *v > 1) {
      throw RequestError("invalid_params", "Denoise strength (\"denoise_strength\") must be a number in [0, 1]");
    }
    g.strength = *v;
  }
  // The protocol's resolution: 0.75 with an init image, 1.0 without one. A strength below 1 without an image would
  // silently sample from noise at that strength, so refuse it here rather than after the job is accepted.
  if (!strength_given) g.strength = g.init_image.empty() ? 1.0 : 0.75;
  if (g.strength < 1.0 && g.init_image.empty()) {
    throw RequestError("invalid_params", "\"denoise_strength\" below 1 needs an init image");
  }
  if (const auto h = p.hires("hires")) {
    if (h->width % 16 != 0 || h->height % 16 != 0 || h->width > kMaxSide || h->height > kMaxSide ||
        std::int64_t{h->width} * h->height > kMaxPixels) {
      throw RequestError("invalid_params", "hires width and height must be positive multiples of 16 within the image size limit");
    }
    if (h->steps > kMaxSteps) {
      throw RequestError("invalid_params", "hires.steps must be between 0 and " + std::to_string(kMaxSteps));
    }
    g.have_hires = true;
    g.hires_width = h->width;
    g.hires_height = h->height;
    g.hires_steps = h->steps;
    if (h->strength) {
      if (!std::isfinite(*h->strength) || *h->strength < 0 || *h->strength > 1) {
        throw RequestError("invalid_params", "\"hires.strength\" must be a number in [0, 1]");
      }
      g.hires_strength = *h->strength;
    }
  }
  if (const auto v = p.number("cfg_truncation")) {
    if (!std::isfinite(*v) || *v < 0 || *v > 1) {
      throw RequestError("invalid_params", "\"cfg_truncation\" must be a number in [0, 1]");
    }
    g.cfg_truncation = *v;
  }
  if (const auto v = p.name("step_cache", kStepCacheNames)) g.step_cache = *v;
  if (const auto v = p.name("lora_placement", kLoraPlacementNames)) g.lora_placement = *v;
  if (const auto v = p.number("step_cache_threshold")) {
    if (!(*v > 0 && *v <= 1)) throw RequestError("invalid_params", "\"step_cache_threshold\" must be a number in (0, 1]");
    g.step_cache_threshold = *v;
  }
  return g;
}

// Hint flags that change the DiT's activation plan: the uncond row, the third SLG row, and FBCache's extra snapshots.
// Engine::load() is a no-op for an unchanged LoadConfig and ignores a changed hint, so the server forces a reload when
// one of these turns on; turning one off only leaves spare room and needs no reload.
struct PlanFlags {
  bool cfg = false, slg = false, fbcache = false;
};
PlanFlags plan_flags(const GenConfig& g) {
  // The engine substitutes 0.03 when FBCache is requested with a zero threshold (residency_hint does the same), so an
  // omitted threshold still needs the extra snapshots budgeted and a reload when the feature turns on.
  return {std::fabs(g.cfg - 1.0) > 1e-12, !g.slg.empty() && g.slg_scale > 0, g.step_cache == "fbcache"};
}

// ---------------------------------------------------------------- report (the CLI's --json-report layout)

std::string vae_decode_label(const mi::hip::GenerateResult& r) {
  using P = mi::hip::GenerateResult::VaeDecodePath;
  const auto p = r.vae_decode_path;
  if (p == P::kFull) return "full";
  if (p == P::kTiledRequested) return "tiled (--vae-tiled)";
  if (p == P::kTiledBudget) return "tiled (VRAM budget)";
  if (p == P::kTiledMinMemory) return "tiled (min_memory)";
  if (p == P::kTiledFallback) return "tiled (full decode failed: " + r.vae_decode_note + ")";
  if (p == P::kNone) return "none";
  return "unknown";
}

// GenerateResult does not expose the dtype that was loaded; --tier is only a request. Probe the safetensors header
// (the same test the DiT's planner uses) so the report names the weights that ran. "" means it could not be read.
std::string dit_file_precision(const fs::path& file) {
  try {
    const mi::hip::st::Index index(file);
    const char* qkv = index.has("layers.0.proj.qkv.weight") ? "layers.0.proj.qkv.weight" : "layers.0.proj.q.weight";
    return index.at(qkv).dtype == "I8" ? "int8" : "bf16";
  } catch (const std::exception&) {
    return "";
  }
}

std::uint64_t path_bytes(const fs::path& p) {
  std::error_code ec;
  if (p.empty()) return 0;
  const std::uintmax_t n = fs::file_size(p, ec);
  return ec ? 0 : static_cast<std::uint64_t>(n);
}

// Steps scheduled for the pass that produced the final image: the hires pass only when it actually ran, else the
// first pass. A cancel in the first pass skips hires entirely, so the first pass's count stays in the report.
int final_pass_steps(const GenConfig& g, bool hires_ran) {
  if (!hires_ran) return g.steps;
  return g.hires_steps > 0 ? g.hires_steps : g.steps;
}

std::string report_json(const EngineConfig& e, const GenConfig& g, bool hires_ran, const mi::hip::GenerateResult& r,
                        const mi::hip::Device& device, const mi::tok::PromptTokenReport& cond,
                        const mi::tok::PromptTokenReport& uncond, std::uint64_t seed,
                        const std::string& report_init, const std::string& output) {
  const auto path = [](const fs::path& p) { return str(mi::util::path_utf8(p)); };
  const auto list = [](const std::vector<int>& v) {
    std::string s = "[";
    for (std::size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
    return s + "]";
  };
  const std::string dit_path = g.dit_file.empty() ? mi::util::path_utf8(e.model / "transformer") : mi::util::path_utf8(g.dit_file);
  const std::string te_path = g.te_file.empty() ? mi::util::path_utf8(e.model / "text_encoder") : mi::util::path_utf8(g.te_file);
  const std::string attention = g.tier == "high" ? "q8_fp16" : "exact";
  const bool lossy = g.step_cache != "off" || std::fabs(g.cfg_truncation - 1.0) > 1e-12;
  const bool decode_ran = r.vae_decode_path != mi::hip::GenerateResult::VaeDecodePath::kNone;
  const bool decode_tiled = decode_ran && r.vae_decode_path != mi::hip::GenerateResult::VaeDecodePath::kFull;
  // The planner's tiling decision: explicit tiling, min_memory, or a budget that forced tiling (visible in the path
  // the engine chose). A full-decode failure retried in bands is runtime, not planned.
  const bool planned_tiled = g.mode == "min_memory" ||
                             r.vae_decode_path == mi::hip::GenerateResult::VaeDecodePath::kTiledRequested ||
                             r.vae_decode_path == mi::hip::GenerateResult::VaeDecodePath::kTiledBudget;
  // GenerateResult does not carry the loaded dtype; the file's header decides it, as in generate.cpp's planner.
  const std::string file_precision = dit_file_precision(fs::path(dit_path));
  const auto precision_or_null = [&](const char* int8, const char* bf16) {
    return file_precision.empty() ? std::string("null") : str(file_precision == "int8" ? int8 : bf16);
  };
  const std::string dit_source = precision_or_null("file", "host_pinned");
  // fbcache with a 0 threshold runs with the engine's 0.03 default; report the value that actually took effect.
  const double fb_threshold = g.step_cache_threshold > 0 ? g.step_cache_threshold : 0.03;
  std::string doc = "{\n";
  doc += " \"request\": {\"model\": " + path(e.model) + ", \"prompt\": " + str(g.prompt) +
         ", \"negative_prompt\": " + str(g.negative) + ", \"height\": " + std::to_string(r.height) +
         ", \"width\": " + std::to_string(r.width) + ", \"steps\": " + std::to_string(g.steps) +
         ", \"cfg\": " + num(g.cfg) + ", \"shift\": " + num(g.shift) + ", \"seed\": " + std::to_string(seed) +
         ", \"uncond_skip_layers\": " + list(g.skip) + ", \"slg_layers\": " + list(g.slg) +
         ", \"slg_scale\": " + num(g.slg_scale) + ", \"slg_start\": " + num(g.slg_start) +
         ", \"slg_stop\": " + num(g.slg_stop) + ", \"max_sequence_length\": " + std::to_string(g.max_seq) +
         ", \"sampler\": " + str(g.sampler) + ", \"scheduler\": " + str(g.scheduler) +
         ", \"flow_multiplier\": " + num(g.flow_multiplier) + ", \"noise_layout\": " + str(g.noise_layout) +
         ", \"noise_source\": " + str(g.noise_source) + ", \"eta\": " + num(g.eta) +
         ", \"s_noise\": " + num(g.s_noise) + ", \"cfg_truncation\": " + num(g.cfg_truncation) +
         ", \"step_cache\": " + str(g.step_cache) + "},\n";
  doc += " \"seed_used\": " + std::to_string(seed) + ", \"steps_scheduled\": " + std::to_string(final_pass_steps(g, hires_ran)) +
         ", \"steps_run\": " + std::to_string(r.steps_run) + ", \"cancelled\": " +
         std::string(r.cancelled ? "true" : "false") +
         ", \"cond_tokens\": " + std::to_string(cond.total_tokens) +
         ", \"uncond_tokens\": " + std::to_string(uncond.total_tokens) + ",\n";
  const auto token_obj = [](const mi::tok::PromptTokenReport& t, int max_len) {
    return "{\"total\": " + std::to_string(t.total_tokens) + ", \"kept\": " + std::to_string(t.kept_tokens) +
           ", \"template\": " + std::to_string(t.template_tokens) + ", \"prompt\": " +
           std::to_string(t.prompt_tokens()) + ", \"dropped\": " + std::to_string(t.dropped_tokens()) +
           ", \"max_length\": " + std::to_string(max_len) + ", \"truncated\": " +
           (t.truncated ? "true" : "false") + "}";
  };
  doc += " \"tokens\": {\"prompt\": " + token_obj(cond, g.max_seq) + ", \"negative_prompt\": " +
         token_obj(uncond, 0) + "},\n";
  doc += " \"image\": " + (output.empty() || r.cancelled ? std::string("null") : str(output)) + ", \"latents\": null,\n";
  doc += " \"mode\": " + str(g.mode) + ", \"img2img\": " +
         (report_init.empty() ? std::string("null")
                              : "{\"init_image\": " + str(report_init) + ", \"mask\": " +
                                    (g.mask.empty() ? std::string("null") : path(g.mask)) + ", \"denoise_strength\": " +
                                    num(!g.have_hires ? g.strength : g.hires_strength) + ", \"encoded\": true, \"hires\": " +
                                    (g.have_hires ? "{\"width\": " + std::to_string(g.hires_width) + ", \"height\": " +
                                                        std::to_string(g.hires_height) + ", \"strength\": " +
                                                        num(g.hires_strength) + ", \"steps\": " +
                                                        std::to_string(g.hires_steps > 0 ? g.hires_steps : g.steps) +
                                                        ", \"upscaler\": \"lanczos\"}"
                                                   : std::string("null")) +
                                    "}") +
         ", \"control\": null, \"references\": null,\n";
  doc += " \"accelerators\": {\"lossy\": " + std::string(lossy ? "true" : "false") + ", \"active\": " +
         str(lossy ? (g.step_cache == "off" ? "cfg_truncation" : "fbcache") : "off") +
         ", \"step_cache_threshold\": " + (g.step_cache == "off" ? std::string("null") : num(fb_threshold)) +
         ", \"cfg_truncated_steps\": 0, \"step_cache_calls\": 0, \"step_cache_reused\": 0, \"warnings\": []},\n";
  doc += " \"quality\": {\"tier\": " + str(g.tier) + ", \"time_embedding\": " +
         (e.time_embedding.empty() ? std::string("null") : path(e.time_embedding)) +
         ", \"config\": {\"dit_precision\": " + precision_or_null("int8_convrot", "bf16") +
         ", \"attention\": " + str(attention) + ", \"te_precision\": \"int8_convrot\"}, \"gpu_arch\": " +
         str(device.info().arch) + ", \"dit\": {\"path\": " + str(dit_path) + ", \"bytes\": " +
         std::to_string(path_bytes(g.dit_file)) + "}, \"te\": {\"path\": " + str(te_path) + ", \"bytes\": " +
         std::to_string(path_bytes(g.te_file)) + "}},\n";
  doc += " \"models\": {\"dit\": {\"source\": " + str(dit_path) + ", \"linears\": " +
         precision_or_null("int8_convrot256", "bf16") + ", \"tier\": " + str(g.tier) +
         "}, \"text_encoder\": {\"source\": " + str(te_path) + ", \"precision\": \"int8_convrot\"}"
         ", \"vae\": {\"source\": " + str(g.vae_file.empty() ? mi::util::path_utf8(e.model / "vae") : mi::util::path_utf8(g.vae_file)) +
         "}},\n";
  std::string lora_doc;
  for (const LoraSpec& l : g.loras) {
    if (!lora_doc.empty()) lora_doc += ", ";
    lora_doc += "{\"file\": " + path(l.file) + ", \"strength\": " + num(l.strength) + ", \"placement\": \"side_branch\"}";
  }
  doc += " \"loras\": [" + lora_doc + "], \"lora_warnings\": [], \"lora_notes\": [], \"dit_blocks\": {\"path\": \"fused\", \"note\": \"\"},\n";
  doc += " \"plan\": {\"mode\": " + str(g.mode) + ", \"dit\": {\"residency\": " +
         str(r.dit_resident_blocks == mi::hip::kDiTLayers ? "resident" : "streamed") +
         ", \"precision\": " + precision_or_null("int8", "bf16") + ", \"attention\": " +
          str("requested tier " + g.tier + ": " + attention) +
         ", \"resident_blocks\": " + std::to_string(r.dit_resident_blocks) + ", \"source\": " +
         dit_source +
         "}, \"vae\": {\"run\": " + (output.empty() ? "false" : "true") + ", \"tiled\": " +
         std::string(planned_tiled ? "true" : "false") +
         "}, \"explanation\": " + str(std::string("Mode ") + g.mode + ": " + std::to_string(r.dit_resident_blocks) +
         " of " + std::to_string(mi::hip::kDiTLayers) + " DiT blocks resident; VAE " + vae_decode_label(r) +
          ". Attention " + attention + " is the expectation for the requested tier " + g.tier +
          "; the loaded DiT's dtype determines which kernels ran.") + "},\n";
  doc += " \"embedding_cache\": {\"hits\": " + std::to_string(r.te_cache_hits) + ", \"te_skipped\": " +
         std::string(r.te_skipped ? "true" : "false") + "},\n";
  doc += " \"decode\": {\"ran\": " + std::string(decode_ran ? "true" : "false") + ", \"tiled\": " +
         std::string(decode_tiled ? "true" : "false") + ", \"schedule\": " + str(vae_decode_label(r)) +
         ", \"planned_tiled\": " + std::string(planned_tiled ? "true" : "false") + "},\n";
  doc += " \"timings_s\": {\"total\": " + num(r.total_s) + ", \"load\": " +
         num(r.text_encoder_load_s + r.dit_load_s) + ", \"encode\": " + num(r.text_encoder_s) +
         ", \"vae_encode\": " + num(r.encode_s) + ", \"denoise\": " + num(r.denoise_s) + ", \"decode\": " +
         num(r.vae_s) + ", \"text_encoder_load\": " + num(r.text_encoder_load_s) + ", \"text_encoder\": " +
         num(r.text_encoder_s) + ", \"dit_load\": " + num(r.dit_load_s) + ", \"vae\": " + num(r.vae_s) +
         ", \"steps\": []},\n";
  doc += " \"memory_gib\": {\"device_peak\": " + num(static_cast<double>(r.peak_device_bytes) / 1073741824.0) +
         ", \"dit_free_after_load\": " + num(static_cast<double>(r.dit_free_bytes) / 1073741824.0) + "},\n";
  doc += " \"dit_stream\": {\"streamed\": " +
         std::string(r.dit_resident_blocks == mi::hip::kDiTLayers ? "false" : "true") + ", \"resident_blocks\": " +
         std::to_string(r.dit_resident_blocks) + ", \"source\": " + dit_source +
         ", \"bytes\": null, \"copy_s\": null, \"stall_s\": null, \"stalls\": null},\n";
  doc += " \"backend\": " + str("hip " + device.info().arch) + "\n}";
  return one_line(doc.c_str());
}

// ---------------------------------------------------------------- server

class Server {
 public:
  explicit Server(Output& out) : out_(out) {}
  ~Server() { stop(); }

  bool handle_line(const std::string& line) {
    std::string id = "null";
    try {
      for (std::size_t i = 0; i < line.size();) {
        const std::size_t n = utf8_sequence_length(line, i);
        if (n == 0) throw RequestError("parse_error", "request is not valid UTF-8 (byte " + std::to_string(i) + ")");
        i += n;
      }
      Value doc;
      try {
        mi::json::ParseLimits limits;
        limits.max_values = kMaxJsonValues;
        doc = mi::json::parse(line, limits);
      } catch (const mi::json::ParseError& e) {
        throw RequestError("parse_error", std::string("malformed JSON: ") + e.what());
      }
      if (!doc.is_object()) throw RequestError("invalid_request", "a request must be a JSON object");
      const Value* idv = doc.find("id");
      if (idv != nullptr && !idv->is_null() && !idv->is_string() && !idv->is_int()) {
        throw RequestError("invalid_request", "\"id\" must be a string, an integer or null");
      }
      id = id_json(idv);
      const Value* method = doc.find("method");
      if (method == nullptr || !method->is_string()) throw RequestError("invalid_request", "\"method\" must be a string");
      for (const auto& [k, v] : doc.as_object()) {
        if (k != "id" && k != "method" && k != "params") throw RequestError("invalid_request", "unknown member \"" + k + "\"");
      }
      const Params params(doc.find("params"));
      const std::string& m = method->as_string();
      std::optional<std::string> result;
      bool keep_running = true;
      if (m == "hello") result = hello(params);
      else if (m == "load") result = load(params, id);
      else if (m == "generate") result = generate(params, id);
      else if (m == "preload") result = preload(params, id);
      else if (m == "release") result = release(params, id);
      else if (m == "cancel") result = cancel(params);
      else if (m == "status") result = status(params);
      else if (m == "inspect") result = inspect(params, id);
      else if (m == "check") result = check(params, id);
      else if (m == "unload") result = unload(params);
      else if (m == "shutdown") {
        params.only({});
        stop();
        result = "{}";
        keep_running = false;
      } else {
        throw RequestError("method_not_found", "unknown method \"" + m + "\"");
      }
      if (result) out_.emit("{\"id\":" + id + ",\"result\":" + *result + "}");
      return keep_running;
    } catch (const RequestError& e) {
      out_.emit("{\"id\":" + id + ",\"error\":" + error_json(e.code, e.what()) + "}");
    } catch (const std::invalid_argument& e) {
      // Path and range checks in the shared helpers throw std::invalid_argument: at the request boundary that is the
      // protocol's invalid_argument, not an internal failure.
      out_.emit("{\"id\":" + id + ",\"error\":" + error_json("invalid_argument", e.what()) + "}");
    } catch (const std::exception& e) {
      out_.emit("{\"id\":" + id + ",\"error\":" + error_json("internal", e.what()) + "}");
    }
    return true;
  }

  void stop() {
    request_cancel();
    join_worker();
    join_threads();
    if (device_) device_->make_current();
    resident_.reset();
    device_.reset();
    loaded_ = false;
    tokenizer_.reset();
    cache_prefix_.clear();
    planned_ = {};
  }

  void reject_long_line() {
    out_.emit("{\"id\":null,\"error\":" +
              error_json("invalid_request", "request line longer than " + std::to_string(kMaxLineBytes) + " bytes") + "}");
  }

 private:
  enum class Kind { kGenerate, kPreload, kRelease };

  struct Job {
    std::string id;
    Kind kind = Kind::kGenerate;
    std::atomic<bool> cancel{false};
    std::atomic<int> phase{-1}, step{0}, total_steps{0};
    std::atomic<double> elapsed{0}, fraction{0}, eta{-1};
  };
  struct Inspection {
    std::thread thread;
    std::atomic<bool> done{false};
  };

  struct Work {
    EngineConfig engine;
    GenConfig gen;
    std::string id;
    Job* job = nullptr;
    Output* out = nullptr;
    mi::hip::Engine* residency = nullptr;  // the server's long-lived engine, driven only from the worker thread
    const mi::tok::Tokenizer* tokenizer = nullptr;  // immutable, loaded once by load()
    std::shared_ptr<mi::hip::EmbeddingCache> cache;
    std::string cache_prefix;
    bool replan = false;  // a plan-affecting row turned on: release before load so the budget is recomputed
    PlanFlags* planned_out = nullptr;  // the worker records the flags of a load that actually succeeded
    // Timing for progress estimates.
    std::chrono::steady_clock::time_point started;
    double last_callback_s = 0;
    double last_step_s = 0;
    int last_phase = -1;
    double max_fraction = 0;
    double est_total_s = 0, est_text_s = 0, est_dit_s = 0, est_denoise_s = 0, est_decode_s = 0, est_step_s = 0;
  };

  static RequestError busy_error() {
    return RequestError("busy", "a generate, preload or release is running; cancel it or wait until it ends (its done "
                                 "event, or the release's response)");
  }
  bool generating() const { return running_.load(); }

  std::string hello(const Params& p) {
    p.only({"client", "protocol_version", "devices"});
    if (const auto v = p.integer("protocol_version", 0, std::numeric_limits<std::int32_t>::max()); v && *v != kProtocolVersion) {
      throw RequestError("unsupported_protocol", "this server speaks protocol version " + std::to_string(kProtocolVersion));
    }
    std::vector<mi::hip::DeviceInfo> devices;
    std::string probe_error;
    try {
      devices = mi::hip::list_devices();
    } catch (const std::exception& e) {
      probe_error = e.what();
    }
    const bool with_devices = p.boolean("devices").value_or(false);
    std::size_t supported = 0;
    for (const mi::hip::DeviceInfo& d : devices) {
      if (d.unusable_reason.empty()) ++supported;
    }
    std::string devices_json;
    if (with_devices) {
      for (const mi::hip::DeviceInfo& d : devices) {
        std::uint64_t free_bytes = 0;
        try {
          mi::hip::Device device(d.index);
          free_bytes = device.free_memory();
        } catch (const std::exception&) {
          // Device memory is optional: report 0 rather than failing the whole handshake.
        }
        devices_json += std::string(devices_json.empty() ? "" : ",") + "{\"index\":" + std::to_string(d.index) +
                        ",\"name\":" + str(d.name) + ",\"arch\":" + str(d.arch) +
                        ",\"total_memory_bytes\":" + std::to_string(d.total_memory) +
                        ",\"free_memory_bytes\":" + std::to_string(free_bytes) + ",\"supported\":" +
                        tf(d.unusable_reason.empty()) + ",\"unsupported_reason\":" + str(d.unusable_reason) + "}";
      }
    }
    std::string values;
    for (const ValueTable& t : kValueTables) {
      std::string names;
      for (const char* const n : t.names) names += (names.empty() ? "" : ",") + str(n);
      values += (values.empty() ? "" : ",") + str(t.param) + ":[" + names + "]";
    }
    std::string message;
    if (!devices.empty()) {
      message = "HIP backend: " + std::to_string(devices.size()) + " device(s), " + std::to_string(supported) +
                " supported; kernels " + mi::hip::build_target();
    } else {
      message = "no HIP device found; generation will fail until a supported device is available";
      if (!probe_error.empty()) message += " (" + probe_error + ")";
    }
    return "{\"protocol_version\":" + std::to_string(kProtocolVersion) + ",\"server\":\"moss-server-hip\",\"version\":" +
           str(std::to_string(MI_VERSION_MAJOR) + "." + std::to_string(MI_VERSION_MINOR) + "." +
               std::to_string(MI_VERSION_PATCH)) +
           ",\"abi_version\":1"
           ",\"capabilities\":{\"preview\":true,\"comfyui_models\":false,\"model_files\":true,\"lora\":true,"
           "\"tiers\":true,\"samplers\":true,\"image_input\":true,\"hires\":true,\"distill\":false,\"system_cuda\":false,"
           "\"control\":false,\"accel\":true,\"preload\":true,\"release\":true,\"certificate_dirs\":false,"
           "\"te_host_pin\":false,\"progress_fraction\":true,\"inspect\":true,\"references\":false,\"check\":true,"
           "\"components\":false,\"vision_references\":false,\"vision_guidance\":false}"
           ",\"values\":{" + values + "}"
           ",\"probe\":{\"driver_cuda_version\":0,\"runtime_cuda_version\":0,\"driver_compatible\":false,"
           "\"device_count\":" + std::to_string(devices.size()) + ",\"supported_device_count\":" +
           std::to_string(supported) + ",\"build_flavour\":\"hip\",\"recommended_flavour\":\"hip\",\"message\":" +
           str(message) + ",\"cublaslt\":{\"source\":\"\",\"version\":0,\"path\":\"\",\"error\":\"not applicable to HIP\"}" +
           (with_devices ? ",\"devices\":[" + devices_json + "]" : std::string()) + "}}";
  }

  std::string load(const Params& p, const std::string& id) {
    EngineConfig e = engine_request(p);  // validates before any state changes, also while a job runs
    if (generating()) throw busy_error();
    join_worker();
    // Stage every fallible step before touching live state, so a failed load leaves the previous engine usable.
    mi::tok::Tokenizer tokenizer = mi::tok::Tokenizer::load(e.model / "tokenizer" / "tokenizer.json");
    std::unique_ptr<mi::hip::Device> new_device;
    mi::hip::Device* target = device_.get();
    if (target == nullptr || static_cast<std::int64_t>(target->info().index) != e.device) {
      new_device = std::make_unique<mi::hip::Device>(static_cast<int>(e.device));
      target = new_device.get();
    }
    // The old engine is destroyed on this thread during the commit; its DiT destructor syncs streams created on the
    // worker's device, so the right device must be current here on either branch.
    target->make_current();
    // A new load drops any resident weights, as on CUDA: a fresh engine loads them on the next preload/generation.
    std::unique_ptr<mi::hip::Engine> new_engine = std::make_unique<mi::hip::Engine>(*target);

    // Commit. Embeddings are keyed by the encoder's identity as well as the token ids: a new model or text encoder
    // must never reuse another model's bits for identical tokens.
    const fs::path te = e.te_file.empty() ? e.model / "text_encoder" : e.te_file;
    cache_prefix_ = "hip|moss-server|" + mi::util::path_utf8(mi::util::path_key(e.model)) + "|" +
                    mi::util::path_utf8(mi::util::path_key(te)) + "|" + std::to_string(e.device);
    engine_ = std::move(e);
    tokenizer_ = std::move(tokenizer);
    // Destroy the old engine while its device is still alive, then swap the device.
    resident_ = std::move(new_engine);
    if (new_device) device_ = std::move(new_device);
    loaded_ = true;
    planned_ = {};  // the new engine has no weights yet; the next job's hint plans them
    out_.log("info", "engine configured for " + mi::util::path_utf8(engine_.model) + " (mode " + engine_.mode +
                         ", device " + std::to_string(engine_.device) +
                         "); weights load on preload or the first generation and stay resident", id);
    if (!engine_.embedding_cache) {
      out_.log("info", "embedding_cache is disabled: text embeddings will not be looked up or stored", id);
    }
    if (!engine_.cache_dir.empty()) {
      out_.log("info", "cache_dir is not used by the HIP backend: the embedding cache is process-local", id);
    }
    return "{\"model\":" + str(mi::util::path_utf8(engine_.model)) + ",\"mode\":" + str(engine_.mode) +
           ",\"device\":" + std::to_string(engine_.device) + "}";
  }

  std::string generate(const Params& p, const std::string& id) {
    GenConfig g = gen_request(p, false);
    return start(std::move(g), id, Kind::kGenerate);
  }

  std::string preload(const Params& p, const std::string& id) {
    GenConfig g = gen_request(p, true);
    return start(std::move(g), id, Kind::kPreload);
  }

  std::optional<std::string> release(const Params& p, const std::string& id) {
    p.only({"keep_host_copy"});
    GenConfig g;
    g.keep_host_copy = p.boolean("keep_host_copy").value_or(true);
    start(std::move(g), id, Kind::kRelease);
    return std::nullopt;
  }

  std::string start(GenConfig g, const std::string& id, Kind kind) {
    if (!loaded_) throw RequestError("no_engine", "no model loaded; send \"load\" first");
    if (generating()) throw busy_error();
    join_worker();
    job_ = std::make_unique<Job>();
    job_->id = id;
    job_->kind = kind;
    const PlanFlags flags = plan_flags(g);
    bool replan = false;
    if (kind != Kind::kRelease) {
      replan = loaded_ && ((flags.cfg && !planned_.cfg) || (flags.slg && !planned_.slg) ||
                           (flags.fbcache && !planned_.fbcache));
    }
    auto w = std::make_unique<Work>();
    w->engine = engine_;
    w->gen = std::move(g);
    w->replan = replan;
    w->planned_out = &planned_;
    w->gen.mode = engine_.mode;
    w->gen.tier = engine_.tier;
    w->gen.dit_file = engine_.dit_file;
    w->gen.te_file = engine_.te_file;
    w->gen.vae_file = engine_.vae_file;
    w->id = id;
    w->job = job_.get();
    w->out = &out_;
    w->residency = resident_.get();
    w->tokenizer = &*tokenizer_;
    w->cache = cache_;
    w->cache_prefix = cache_prefix_;
    w->started = std::chrono::steady_clock::now();
    running_.store(true);
    try {
      worker_ = std::thread([this, work = std::move(w)]() mutable { run(*work); });
    } catch (...) {
      running_.store(false);
      throw;
    }
    return "{\"accepted\":true}";
  }

  std::string cancel(const Params& p) {
    p.only({"id"});
    const Value* want = p.find("id");
    if (want != nullptr && !want->is_string() && !want->is_int() && !want->is_null()) {
      throw RequestError("invalid_params", "\"id\" must be a string, an integer or null");
    }
    if (!generating()) return "{\"cancelling\":false}";
    const std::string running_id = job_->id;
    if (want != nullptr && id_json(want) != running_id) {
      return "{\"cancelling\":false,\"generating_id\":" + running_id + "}";
    }
    request_cancel();
    return "{\"cancelling\":true,\"generating_id\":" + running_id + "}";
  }

  static const char* phase_name(int phase) {
    switch (phase) {
      case 0: return "text_encoder";
      case 1: return "dit_load";
      case 2: return "denoise";
      case 3: return "decode";
      case 4: return "decode";  // the VAE encoder shares the name here (as CUDA does), but has an early time slot
      default: return "unknown";
    }
  }

  std::string status(const Params& p) {
    p.only({});
    const bool running = generating();
    const Kind kind = running ? job_->kind : Kind::kGenerate;
    const char* state = !loaded_      ? "unloaded"
                        : !running    ? "idle"
                        : kind == Kind::kPreload  ? "preloading"
                        : kind == Kind::kRelease  ? "releasing"
                                                  : "generating";
    std::string s = std::string("{\"state\":\"") + state + "\"";
    if (loaded_) s += ",\"model\":" + str(mi::util::path_utf8(engine_.model)) + ",\"mode\":" + str(engine_.mode);
    if (running) {
      s += ",\"generating_id\":" + job_->id;
      if (kind != Kind::kRelease) {
        const int phase = job_->phase.load();
        s += ",\"phase\":" + std::string(phase < 0 ? "null" : str(phase_name(phase))) +
             ",\"step\":" + std::to_string(job_->step.load()) +
             ",\"total_steps\":" + std::to_string(job_->total_steps.load()) +
             ",\"elapsed_seconds\":" + num(job_->elapsed.load()) +
             ",\"fraction\":" + or_null(job_->fraction.load()) +
             ",\"eta_seconds\":" + or_null(job_->eta.load());
      }
      s += std::string(",\"cancelling\":") + tf(job_->cancel.load());
    }
    return s + "}";
  }

  static std::string inspect_json(const std::string& file) {
    const fs::path path = mi::util::path_from_utf8(file);
    const mi::util::FileInfo info = mi::util::file_info(path);
    if (info.kind == mi::util::FileKind::kMissing) throw RequestError("io", "cannot read " + file + ": no such file");
    if (!info.regular()) throw RequestError("invalid_params", "\"" + file + "\" is not a regular file");
    const auto base = [&](const std::string& note) {
      return "{\"path\":" + str(file) + ",\"kind\":\"unknown\",\"loadable\":false,\"file_bytes\":" +
             std::to_string(info.size) + ",\"tensors\":0,\"note\":" + str(note) + "}";
    };
    std::ifstream in(path, std::ios::binary);
    if (!in) throw RequestError("io", "cannot read " + file);
    unsigned char len_bytes[8]{};
    in.read(reinterpret_cast<char*>(len_bytes), 8);
    if (in.gcount() != 8) return base("not a safetensors file: no 8-byte header length");
    std::uint64_t header_bytes = 0;
    for (int i = 7; i >= 0; --i) header_bytes = (header_bytes << 8) | len_bytes[static_cast<std::size_t>(i)];
    if (header_bytes == 0 || header_bytes > (std::size_t{8} << 20)) return base("not a safetensors file: invalid header length");
    std::string header(static_cast<std::size_t>(header_bytes), '\0');
    in.read(header.data(), static_cast<std::streamsize>(header.size()));
    if (in.gcount() != static_cast<std::streamsize>(header.size())) return base("truncated safetensors header");
    Value doc;
    try {
      doc = mi::json::parse(header);
    } catch (const std::exception&) {
      return base("malformed safetensors header");
    }
    if (!doc.is_object()) return base("malformed safetensors header");
    const mi::json::Object& obj = doc.as_object();
    std::size_t tensors = 0;
    bool is_dit = false, is_te = false, is_vae = false, is_lora = false;
    bool int8 = false, convrot = false, w4a4 = false;
    for (const auto& [key, value] : obj) {
      if (key == "__metadata__") continue;
      ++tensors;
      if (!value.is_object()) continue;
      const Value* dtype = value.find("dtype");
      const std::string dt = dtype != nullptr && dtype->is_string() ? dtype->as_string() : "";
      if (dt.find("F8") != std::string::npos || dt.find("I8") != std::string::npos ||
          dt.find("INT8") != std::string::npos || dt.find("E5M2") != std::string::npos) int8 = true;
      if (dt.find("F4") != std::string::npos || dt.find("W4") != std::string::npos) w4a4 = true;
      if (key.find("convrot") != std::string::npos || key.find("ConvRot") != std::string::npos) convrot = true;
      if (key.find("layers.") != std::string::npos || key.find("video_embedder") != std::string::npos ||
          key.find("final_linear_video") != std::string::npos || key.find("transformer") != std::string::npos) is_dit = true;
      if (key.find("qwen") != std::string::npos || key.find("text_embedder") != std::string::npos ||
          key.find("text_encoder") != std::string::npos) is_te = true;
      if (key.find("vae") != std::string::npos || key.find("decoder.") != std::string::npos ||
          key.find("encoder.") != std::string::npos) is_vae = true;
      if (key.find("lora_") != std::string::npos || key.find(".lora") != std::string::npos) is_lora = true;
    }
    const char* kind = is_dit ? "dit" : is_te ? "text_encoder" : is_vae ? "vae" : is_lora ? "lora" : "unknown";
    const std::string precision = w4a4 ? "w4a4" : int8 ? "int8" : "bf16";
    const std::string quant = convrot || int8 ? "int8_convrot256" : "";
    std::string out = "{\"path\":" + str(file) + ",\"kind\":" + str(kind) + ",\"loadable\":" +
                      tf(std::string_view(kind) != "unknown") + ",\"file_bytes\":" + std::to_string(info.size) +
                      ",\"tensors\":" + std::to_string(tensors) + ",\"note\":\"";
    if (std::string_view(kind) == "unknown") out += "no DiT, text encoder, VAE or LoRA tensor names found";
    out += "\"";
    if (std::string_view(kind) == "dit" || std::string_view(kind) == "text_encoder") {
      out += ",\"precision\":" + str(precision) + ",\"quantization\":" + str(quant);
    }
    if (std::string_view(kind) == "dit") {
      const bool bf16 = precision == "bf16";
      out += ",\"tiers\":[" + std::string(bf16 ? "\"reference\",\"high\"" : "\"high\"") + "],\"tier_reasons\":{";
      out += "\"reference\":" + str(bf16 ? std::string("Reference tier: bf16 weights, exact attention on HIP")
                                          : std::string("Reference tier needs bf16 weights; this DiT uses ") + precision) +
             ",\"high\":" +
             str(bf16 ? std::string("High tier: bf16 weights, q8_fp16 attention on HIP")
                      : std::string("High tier: ") + precision + (convrot ? " ConvRot" : "") + " GEMMs, q8_fp16 attention on HIP") +
             "}";
    }
    if (std::string_view(kind) == "lora") {
      out += ",\"base_model\":\"\",\"adapter_types\":[\"lora\"],\"lora_rank\":0,\"lora_adapters\":0,"
             "\"lora_unknown_keys\":0";
    }
    return out + "}";
  }

  std::optional<std::string> inspect(const Params& p, const std::string& id) {
    p.only({"path"});
    const std::optional<std::string> path = p.path("path");
    if (!path) throw RequestError("invalid_params", "\"path\" (the file to inspect) is required");
    return on_thread(inspections_, kMaxInspects, id, "inspect", [file = *path] { return inspect_json(file); });
  }

  std::string check_json(const Params& load_params, const Params& gen_params) {
    const auto refusal = [](const char* by, const std::string& code, const std::string& message) {
      return "{\"ok\":false,\"refused_by\":" + str(by) + ",\"error\":" + error_json(code, message) +
             ",\"planned\":false,\"plan\":null,\"explanation\":\"\",\"tier\":\"\",\"warnings\":[],\"notes\":[],"
             "\"gguf_convert_seconds\":0}";
    };
    EngineConfig e;
    try {
      e = engine_request(load_params);
    } catch (const RequestError& err) {
      return refusal("load", err.code, err.what());
    }
    GenConfig g;
    try {
      g = gen_request(gen_params, false, true);
    } catch (const RequestError& err) {
      return refusal("generate", err.code, err.what());
    }
    g.mode = e.mode;
    g.tier = e.tier;
    const std::string explanation = "Mode " + g.mode + ": " + std::to_string(g.width) + "x" + std::to_string(g.height) +
                                    ", " + std::to_string(g.steps) +
                                    " steps; HIP keeps weights resident between requests with the same engine config.";
    const std::string tier_reason = g.tier == "high"
                                        ? "High tier: INT8 ConvRot GEMMs, q8_fp16 attention on HIP"
                                        : "Reference tier: bf16 weights, exact attention on HIP";
    return "{\"ok\":true,\"refused_by\":null,\"error\":null,\"planned\":false,\"plan\":null,\"explanation\":" +
           str(explanation) + ",\"tier\":" + str(tier_reason) +
           ",\"warnings\":[],\"notes\":[\"HIP keeps one resident engine; preload loads its weights and release frees them\"]"
           ",\"gguf_convert_seconds\":0}";
  }

  std::optional<std::string> check(const Params& p, const std::string& id) {
    p.only({"load", "generate"});
    if (p.find("load") == nullptr) throw RequestError("invalid_params", "\"load\" (load's parameters) is required");
    if (p.find("generate") == nullptr) throw RequestError("invalid_params", "\"generate\" (generate's parameters) is required");
    auto load_doc = std::make_shared<Value>(*p.find("load"));
    auto gen_doc = std::make_shared<Value>(*p.find("generate"));
    return on_thread(checks_, 1, id, "check", [this, load_value = load_doc, gen_value = gen_doc] {
      return check_json(Params(load_value.get()), Params(gen_value.get()));
    });
  }

  std::string unload(const Params& p) {
    p.only({});
    if (generating()) throw busy_error();
    join_worker();
    const bool had = loaded_;
    if (device_) device_->make_current();
    resident_.reset();
    loaded_ = false;
    engine_ = EngineConfig{};
    // A new model must never inherit the old tokenizer, prefix or embeddings: start with an empty cache.
    tokenizer_.reset();
    cache_prefix_.clear();
    cache_ = std::make_shared<mi::hip::EmbeddingCache>();
    planned_ = {};
    return std::string("{\"unloaded\":") + tf(had) + "}";
  }

  template <class F>
  std::optional<std::string> on_thread(std::list<std::unique_ptr<Inspection>>& slots, std::size_t max,
                                       const std::string& id, const char* what, F answer) {
    slots.remove_if([](const std::unique_ptr<Inspection>& i) {
      if (!i->done.load()) return false;
      i->thread.join();
      return true;
    });
    if (slots.size() >= max) {
      throw RequestError("busy", max == 1 ? std::string("a ") + what + " is running; send it again after it answers"
                                           : std::to_string(max) + " " + what + "s are running; send it again after one answers");
    }
    auto slot = std::make_unique<Inspection>();
    Inspection* s = slot.get();
    std::string fallback = "{\"id\":" + id + ",\"error\":" +
                           error_json("internal", std::string(what) + " could not build its answer") + "}";
    s->thread = std::thread([this, slot_ptr = s, request_id = id, build_answer = std::move(answer),
                             fallback_line = std::move(fallback)] {
      std::string line;
      try {
        try {
          line = "{\"id\":" + request_id + ",\"result\":" + build_answer() + "}";
        } catch (const RequestError& e) {
          line = "{\"id\":" + request_id + ",\"error\":" + error_json(e.code, e.what()) + "}";
        } catch (const std::exception& e) {
          line = "{\"id\":" + request_id + ",\"error\":" + error_json("internal", e.what()) + "}";
        }
      } catch (...) {
        line.clear();
      }
      slot_ptr->done.store(true);
      try {
        out_.emit(line.empty() ? fallback_line : line);
      } catch (...) {
      }
    });
    slots.push_back(std::move(slot));
    return std::nullopt;
  }

  void join_threads() {
    for (auto* slots : {&inspections_, &checks_}) {
      for (const std::unique_ptr<Inspection>& i : *slots) i->thread.join();
      slots->clear();
    }
  }

  // ---------------------------------------------------------------- generation worker

  static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }

  static int phase_code(std::string_view stage) {
    if (stage == "text encoder" || stage == "text encoder load") return 0;
    if (stage == "encode") return 4;  // VAE encoder: the "decode" phase name, but an early time slot before denoise
    if (stage == "vae") return 3;
    if (stage == "denoise") return 2;
    return -1;
  }

  static void emit_progress(Work& w, int phase, int step, int total, double step_seconds) {
    Job& job = *w.job;
    if (phase < 0 || phase > 4) return;
    const double elapsed = now_s() - std::chrono::duration<double>(w.started.time_since_epoch()).count();
    // Ordered by when the work happens: text encoder, VAE encode (img2img), DiT load, denoise, VAE decode. The VAE
    // encoder keeps the "decode" phase name but moves out of the final decode's slot, so the fraction stays monotonic
    // and the last decode still carries the bar to ~0.99.
    const double base[5] = {0.0, 0.15, 0.20, 0.90, 0.10};
    const double span[5] = {0.10, 0.05, 0.70, 0.09, 0.05};
    const double within = total > 0 ? std::clamp(static_cast<double>(step) / static_cast<double>(total), 0.0, 1.0) : 0.0;
    double fraction = base[phase] + span[phase] * within;
    if (fraction < w.max_fraction) fraction = w.max_fraction;
    w.max_fraction = std::min(fraction, 0.999);
    double eta = std::max(0.0, w.est_total_s - elapsed);
    if (phase == 2 && w.last_step_s > 0 && total > step) eta = std::max(0.0, static_cast<double>(total - step) * w.last_step_s + w.est_decode_s);
    job.phase.store(phase);
    job.step.store(step);
    job.total_steps.store(total);
    job.elapsed.store(elapsed);
    job.fraction.store(w.max_fraction);
    job.eta.store(eta);
    w.out->emit("{\"event\":\"progress\",\"id\":" + job.id + ",\"phase\":" + str(phase_name(phase)) +
                ",\"step\":" + std::to_string(step) + ",\"total_steps\":" + std::to_string(total) +
                ",\"step_seconds\":" + num(step_seconds) + ",\"elapsed_seconds\":" + num(elapsed) +
                ",\"fraction\":" + num(w.max_fraction) + ",\"eta_seconds\":" + num(eta) + "}");
  }

  static void on_progress(const char* stage, int done, int total, void* user) {
    Work& w = *static_cast<Work*>(user);
    // generate.cpp reports "text encoder load" with done 1; like every other phase start it is step 0.
    if (std::string_view(stage) == "text encoder load" && done > 0) done = 0;
    const int phase = phase_code(stage);
    const double now = now_s();
    double step_seconds = 0;
    if (done > 0 && w.last_phase == phase && phase == 2) {
      step_seconds = now - w.last_callback_s;
      if (step_seconds > 0) w.last_step_s = step_seconds;
    }
    w.last_callback_s = now;
    w.last_phase = phase;
    emit_progress(w, phase, done, total, step_seconds);
  }

  static void on_preview(int step, int total, int width, int height, const std::uint8_t* rgb, void* user) {
    Work& w = *static_cast<Work*>(user);
    try {
      mi::pipeline::write_png_rgb8(w.gen.preview,
                                   std::span<const std::uint8_t>(rgb, static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3),
                                   width, height);
    } catch (const std::exception& e) {
      w.out->log("warning", std::string("preview not written: ") + e.what(), w.job->id);
      return;
    }
    w.out->emit("{\"event\":\"preview\",\"id\":" + w.job->id + ",\"step\":" + std::to_string(step) +
                ",\"total_steps\":" + std::to_string(total) + ",\"image\":" + str(mi::util::path_utf8(w.gen.preview)) +
                ",\"width\":" + std::to_string(width) + ",\"height\":" + std::to_string(height) + "}");
  }

  static void emit_plan(Work& w, const mi::tok::PromptTokenReport& cond, const mi::tok::PromptTokenReport& uncond) {
    const GenConfig& g = w.gen;
    // The plan's precision/source describe the file, not the requested tier (as in the final report).
    const std::string dit_path = g.dit_file.empty() ? mi::util::path_utf8(w.engine.model / "transformer")
                                                   : mi::util::path_utf8(g.dit_file);
    const std::string fp = dit_file_precision(fs::path(dit_path));
    const std::string precision = fp.empty() ? std::string("null") : str(fp);
    const std::string dit_source = fp.empty() ? std::string("null") : str(fp == "int8" ? "file" : "host_pinned");
    const float pixels = static_cast<float>(g.width) * static_cast<float>(g.height);
    const float scale = std::max(0.06f, pixels / 4'200'000.0f * 0.5f);
    w.est_step_s = static_cast<double>(scale);
    w.est_denoise_s = static_cast<double>(g.steps) * w.est_step_s;
    w.est_text_s = 1.0;
    w.est_dit_s = 2.5;
    w.est_decode_s = 0.5;
    w.est_total_s = w.est_text_s + w.est_dit_s + w.est_denoise_s + w.est_decode_s;
    const std::string residency = g.mode == "min_memory" ? "streamed" : "resident";
    const std::string explanation = "Mode " + g.mode + ", " + std::to_string(g.width) + "x" + std::to_string(g.height) +
                                    ", " + std::to_string(cond.total_tokens + uncond.total_tokens) +
                                    " tokens. The DiT is " + residency +
                                    " and its weights stay resident across requests with the same engine config.";
    const std::string plan = "{\"mode\":" + str(g.mode) + ",\"dit\":{\"residency\":" + str(residency) + ",\"precision\":" +
                             precision + ",\"attention\":" +
                             str(g.tier == "high" ? "q8_fp16" : "exact") +
                             ",\"resident_blocks\":" + std::to_string(g.mode == "min_memory" ? 0 : mi::hip::kDiTLayers) +
                             ",\"source\":" + dit_source +
                             "},\"vae\":{\"run\":true,\"tiled\":" + tf(g.mode == "min_memory") + "},\"estimate\":{" +
                             "\"total_s\":" + num(w.est_total_s) + ",\"text_encoder_s\":" + num(w.est_text_s) +
                             ",\"dit_load_s\":" + num(w.est_dit_s) + ",\"denoise_s\":" + num(w.est_denoise_s) +
                             ",\"decode_s\":" + num(w.est_decode_s) + ",\"steps\":" + std::to_string(g.steps) +
                             ",\"step_s\":" + num(w.est_step_s) + ",\"reference_prefill_s\":0,\"rates\":\"default\"" +
                             ",\"load_rates\":\"default\"}}";
    w.out->emit("{\"event\":\"plan\",\"id\":" + w.job->id + ",\"explanation\":" + str(explanation) +
                ",\"plan\":" + plan + "}");
  }

  static std::vector<std::string> warnings(const GenConfig& g, const mi::tok::PromptTokenReport& cond,
                                           const mi::tok::PromptTokenReport& uncond) {
    std::vector<std::string> out;
    for (const auto& [report, name] : {std::pair{&cond, "prompt"}, std::pair{&uncond, "negative prompt"}}) {
      if (report->truncated) {
        out.push_back(std::string(name) + " truncated to " + std::to_string(report->kept_tokens) + " of " +
                      std::to_string(report->total_tokens) + " tokens (" + std::to_string(report->dropped_tokens()) +
                      " dropped; max_sequence_length " + std::to_string(report->max_length) + ")");
      }
    }
    // The HIP engine does not expose the accelerator counters, so they are 0 here; the warning is still emitted with
    // the same wording and the active accelerators' names as the CUDA server's report-derived line.
    const bool truncating = std::fabs(g.cfg - 1.0) > 1e-12 && g.cfg_truncation < 1.0;
    const bool caching = g.step_cache == "fbcache";
    if (truncating || caching) {
      std::string active, what;
      if (truncating) {
        active = "cfg_truncation " + num(g.cfg_truncation);
        what = "CFG truncated on 0 steps";
      }
      if (caching) {
        active += (active.empty() ? "" : ", ") + std::string("step_cache fbcache ") +
                  (g.step_cache_threshold > 0 ? num(g.step_cache_threshold) : std::string("default"));
        what += (what.empty() ? "" : ", ") + std::string("step cache reused 0 of 0 DiT calls");
      }
      out.push_back("lossy accelerators (" + active + "): " + what);
    }
    if (std::fabs(g.step_cache_threshold) > 1e-12 && g.step_cache == "off") {
      out.push_back("step_cache_threshold has no effect without step_cache \"fbcache\"");
    }
    if (std::fabs(g.cfg - 1.0) <= 1e-12 && std::fabs(g.cfg_truncation - 1.0) > 1e-12) {
      out.push_back("cfg_truncation has no effect without CFG (cfg 1)");
    }
    if (!g.lora_placement.empty() && g.lora_placement != "default" && g.lora_placement != "side_branch") {
      out.push_back("LoRA merge is unsupported on this backend; running as a side branch");
    }
    if (!g.init_image.empty() && std::fabs(g.strength - 1.0) <= 1e-12 && g.mask.empty()) {
      out.push_back("image input: init image ignored at denoise strength 1 without a mask");
    }
    return out;
  }

  static std::string warnings_json(const std::vector<std::string>& w) {
    std::string out;
    for (const std::string& s : w) out += (out.empty() ? "" : ",") + str(s);
    return "[" + out + "]";
  }

  static std::string error_code_of(const std::exception& e) {
    if (const auto* re = dynamic_cast<const RequestError*>(&e)) return re->code;
    if (dynamic_cast<const std::invalid_argument*>(&e) != nullptr) return "invalid_argument";
    const std::string m = e.what();
    if (m.find("not found") != std::string::npos || m.find("cannot write") != std::string::npos) return "io";
    return "internal";
  }

  void run_generate(Work& w) {
    Job& job = *w.job;
    std::string done = "{\"event\":\"done\",\"id\":" + job.id;
    mi::tok::PromptTokenReport cond, uncond;
    std::string report_json_text, output, report_init;
    mi::hip::GenerateResult r;
    bool hires_ran = false;
    std::vector<std::string> warns;
    try {
      mi::hip::Engine& residency = *w.residency;
      mi::hip::Device& device = residency.device();
      if (!w.engine.dit_file.empty()) require_file(w.engine.dit_file, "dit_file");
      if (!w.engine.te_file.empty()) require_file(w.engine.te_file, "text_encoder_file");
      if (!w.engine.vae_file.empty()) require_file(w.engine.vae_file, "vae_file");
      if (!w.engine.time_embedding.empty()) require_file(w.engine.time_embedding, "time_embedding_file");
      const mi::tok::Tokenizer& tokenizer = *w.tokenizer;
      mi::hip::GenerateRequest g;
      g.model_dir = w.engine.model;
      g.dit_file = w.gen.dit_file;
      g.te_file = w.gen.te_file;
      g.vae_file = w.gen.vae_file;
      g.time_embedding_file = w.engine.time_embedding;
      // gen_request() has already checked every path and strength: hand the adapters to the engine, as the CLI does,
      // so the PNG metadata's and the report's LoRA list describe what actually ran.
      for (const LoraSpec& l : w.gen.loras) {
        g.loras.push_back({l.file, static_cast<float>(l.strength)});
      }
      g.cond_ids = mi::tok::encode_moss_prompt_report(tokenizer, w.gen.prompt, static_cast<std::size_t>(w.gen.max_seq), cond);
      const bool cfg = std::fabs(w.gen.cfg - 1.0) > 1e-12;
      if (cfg) {
        g.uncond_ids = mi::tok::encode_moss_prompt_report(tokenizer, w.gen.negative, static_cast<std::size_t>(w.gen.max_seq), uncond);
      }
      // Ensure the weights are resident. With an unchanged model/adapter configuration this is a cheap no-op; the
      // first request after load, preload or release pays the load and the next ones reuse it.
      // Plan with max_sequence_length rather than this prompt's exact token count: changing the prompt must not
      // re-plan (and reload) a resident engine, and max_seq bounds every later sequence at this engine config.
      // A newly enabled row (cfg / SLG / FBCache) does change the activation budget. Engine::load() ignores a hint
      // change when the weights' config is unchanged, so drop them here to force a plan with the current hint.
      if (w.replan) residency.release(false);
      const mi::hip::LoadInfo load_info = residency.load(residency_config(w.engine, w.gen), residency_hint(w.gen));
      *w.planned_out = plan_flags(w.gen);  // only a load that reached here can budget these rows
      emit_plan(w, cond, uncond);
      std::uint64_t seed = 0;
      if (w.gen.seed >= 0) seed = static_cast<std::uint64_t>(w.gen.seed);
      else {
        std::random_device rd;
        seed = std::uniform_int_distribution<std::uint64_t>(0, (std::uint64_t{1} << 32) - 1)(rd);
      }
      g.width = static_cast<std::uint32_t>(w.gen.width);
      g.height = static_cast<std::uint32_t>(w.gen.height);
      int width = w.gen.width, height = w.gen.height;
      g.denoise_strength = static_cast<float>(w.gen.strength);
      mi::pipeline::Image mask_image;
      if (!w.gen.init_image.empty() && (w.gen.strength < 1.0 || !w.gen.mask.empty())) {
        const mi::pipeline::Image image = mi::pipeline::load_image(mi::util::path_utf8(w.gen.init_image), 3);
        if (!w.gen.size_given) {
          g.width = static_cast<std::uint32_t>(std::max(16, static_cast<int>(image.width / 16) * 16));
          g.height = static_cast<std::uint32_t>(std::max(16, static_cast<int>(image.height / 16) * 16));
          width = static_cast<int>(g.width);
          height = static_cast<int>(g.height);
        }
        const mi::pipeline::Image sized = mi::pipeline::resize_to(image, width, height, mi::pipeline::parse_resize_mode(w.gen.resize));
        g.init_image.assign(sized.pixels.begin(), sized.pixels.end());
        report_init = mi::util::path_utf8(w.gen.init_image);
        if (!w.gen.mask.empty()) {
          mask_image = mi::pipeline::load_image(mi::util::path_utf8(w.gen.mask), 1);
          if (mask_image.width != image.width || mask_image.height != image.height) {
            throw std::invalid_argument("mask must have the init image's size (" + std::to_string(image.width) + "x" +
                                        std::to_string(image.height) + "), not " + std::to_string(mask_image.width) + "x" +
                                        std::to_string(mask_image.height) + ")");
          }
          const mi::pipeline::Image mask_sized = mi::pipeline::resize_to(mask_image, width, height,
                                                                         mi::pipeline::parse_resize_mode(w.gen.resize));
          g.latent_mask = mi::pipeline::latent_mask(mask_sized, static_cast<int>(height / 16), static_cast<int>(width / 16));
        }
      }
      g.noise = mi::pipeline::initial_noise(mi::pipeline::parse_noise_layout(w.gen.noise_layout), seed, mi::hip::kDiTLatentChannels,
                                            static_cast<int>(g.height / 16), static_cast<int>(g.width / 16));
      const mi::pipeline::FlowSampling flow{w.gen.shift, w.gen.flow_multiplier};
      const mi::pipeline::Schedule schedule = mi::pipeline::make_schedule(mi::pipeline::parse_scheduler(w.gen.scheduler),
                                                                          w.gen.steps, flow);
      g.sigmas = schedule.sigmas;
      g.timesteps = schedule.timesteps;
      g.cfg = static_cast<float>(w.gen.cfg);
      g.sampler = w.gen.sampler;
      g.eta = static_cast<float>(w.gen.eta);
      g.s_noise = static_cast<float>(w.gen.s_noise);
      g.seed = seed;
      g.cfg_truncation = static_cast<float>(w.gen.cfg_truncation);
      g.memory_mode = w.gen.mode == "min_memory" ? mi::hip::MemoryMode::kMinMemory
                      : w.gen.mode == "balanced" ? mi::hip::MemoryMode::kBalanced : mi::hip::MemoryMode::kMaxSpeed;
      if (w.gen.step_cache == "fbcache") {
        g.step_cache_threshold = w.gen.step_cache_threshold > 0 ? static_cast<float>(w.gen.step_cache_threshold) : 0.03f;
      }
      for (const int layer : w.gen.skip) g.uncond_skip.set(static_cast<std::size_t>(layer));
      for (const int layer : w.gen.slg) g.slg.set(static_cast<std::size_t>(layer));
      g.slg_scale = static_cast<float>(w.gen.slg_scale);
      g.slg_start = static_cast<float>(w.gen.slg_start);
      g.slg_stop = static_cast<float>(w.gen.slg_stop);
      g.vram_budget = static_cast<std::uint64_t>(std::max<std::int64_t>(0, w.engine.vram_budget));
      g.int8_dit = w.gen.tier == "high";
      g.decode = true;
      if (w.engine.embedding_cache) {
        g.embedding_lookup = [cache = w.cache, prefix = w.cache_prefix](const std::vector<std::int32_t>& ids,
                                                                        std::vector<std::uint16_t>& out) {
          return cache->find(mi::hip::embedding_key(prefix, ids), out);
        };
        g.embedding_store = [cache = w.cache, prefix = w.cache_prefix](const std::vector<std::int32_t>& ids,
                                                                       const std::vector<std::uint16_t>& emb) {
          cache->insert(mi::hip::embedding_key(prefix, ids), emb);
        };
      }
      g.progress = [&w](const char* stage, int step, int total) { on_progress(stage, step, total, &w); };
      g.cancelled = [&job] { return job.cancel.load(); };
      if (!w.gen.preview.empty()) {
        g.preview_every = w.gen.preview_every;
        g.on_preview = [&w](int step, int total, int pw, int ph, const std::uint8_t* rgb) {
          on_preview(step, total, pw, ph, rgb, &w);
        };
      }
      r = residency.run(g);
      // run() sees the weights as already resident; charge this request for the load it asked for above.
      if (!load_info.reused) {
        r.text_encoder_load_s = load_info.te_seconds;
        r.dit_load_s = load_info.dit_seconds;
      }
      if (w.gen.have_hires && !r.cancelled && !r.rgb.empty()) {
        mi::pipeline::Image first;
        first.width = r.width;
        first.height = r.height;
        first.channels = 3;
        first.pixels = r.rgb;
        const mi::pipeline::Image up = mi::pipeline::resize_to(first, w.gen.hires_width, w.gen.hires_height,
                                                                mi::pipeline::parse_resize_mode(w.gen.resize));
        mi::hip::GenerateRequest g2 = g;
        g2.width = static_cast<std::uint32_t>(w.gen.hires_width);
        g2.height = static_cast<std::uint32_t>(w.gen.hires_height);
        g2.noise = mi::pipeline::initial_noise(mi::pipeline::parse_noise_layout(w.gen.noise_layout), seed,
                                               mi::hip::kDiTLatentChannels, w.gen.hires_height / 16, w.gen.hires_width / 16);
        const int steps2 = w.gen.hires_steps > 0 ? w.gen.hires_steps : w.gen.steps;
        const mi::pipeline::Schedule sched2 = mi::pipeline::make_schedule(mi::pipeline::parse_scheduler(w.gen.scheduler),
                                                                          steps2, flow);
        g2.sigmas = sched2.sigmas;
        g2.timesteps = sched2.timesteps;
        g2.init_image = up.pixels;
        if (!mask_image.pixels.empty()) {
          const mi::pipeline::Image m2 = mi::pipeline::resize_to(mask_image, w.gen.hires_width, w.gen.hires_height,
                                                                 mi::pipeline::parse_resize_mode(w.gen.resize));
          g2.latent_mask = mi::pipeline::latent_mask(m2, w.gen.hires_height / 16, w.gen.hires_width / 16);
        }
        g2.denoise_strength = static_cast<float>(w.gen.hires_strength);
        // The same resident engine handles the hires pass; its DiT scratch grows to the larger latent grid.
        mi::hip::GenerateResult r2 = residency.run(g2);
        hires_ran = true;
        r = std::move(r2);
        width = w.gen.hires_width;
        height = w.gen.hires_height;
        if (w.gen.init_image.empty()) report_init = "hires upscale";
      }
      warns = warnings(w.gen, cond, uncond);
      std::string write_error;
      if (!r.cancelled) {
        std::vector<mi::pipeline::PngText> text;
        if (w.gen.save_metadata) {
          mi::pipeline::GenerationMetadata m;
          m.engine_version = std::to_string(MI_VERSION_MAJOR) + "." + std::to_string(MI_VERSION_MINOR) + "." +
                             std::to_string(MI_VERSION_PATCH);
          m.tier = w.gen.tier;
          m.models.push_back({"bundle", mi::util::path_utf8(mi::util::path_key(w.engine.model).filename()), ""});
          const auto add_model = [&](const char* key, const fs::path& p) {
            if (!p.empty()) m.models.push_back({key, mi::util::path_utf8(p.filename()), ""});
          };
          add_model("dit", w.gen.dit_file);
          add_model("te", w.gen.te_file);
          add_model("vae", w.gen.vae_file);
          for (const LoraSpec& l : w.gen.loras) {
            m.loras.push_back({mi::util::path_utf8(l.file.filename()), "", l.strength});
          }
          m.prompt = w.gen.prompt;
          m.negative_prompt = w.gen.negative;
          m.include_prompts = w.gen.include_prompts;
          m.sampler = w.gen.sampler;
          m.scheduler = mi::pipeline::scheduler_name(mi::pipeline::parse_scheduler(w.gen.scheduler));
          m.steps = final_pass_steps(w.gen, hires_ran);
          m.cfg = w.gen.cfg;
          m.shift = w.gen.shift;
          m.seed = seed;
          m.width = width;
          m.height = height;
          m.extra.emplace_back("noise_layout", mi::pipeline::noise_layout_name(mi::pipeline::parse_noise_layout(w.gen.noise_layout)));
          if (!report_init.empty()) {
            m.extra.emplace_back("init_image", mi::util::path_utf8(mi::util::path_key(fs::path(report_init)).filename()));
            char strength_buf[32];
            std::snprintf(strength_buf, sizeof strength_buf, "%g",
                          w.gen.init_image.empty() && w.gen.have_hires ? w.gen.hires_strength : w.gen.strength);
            m.extra.emplace_back("denoise_strength", strength_buf);
            if (!w.gen.mask.empty()) m.extra.emplace_back("mask", mi::util::path_utf8(mi::util::path_key(w.gen.mask).filename()));
          }
          if (!w.engine.time_embedding.empty()) {
            m.extra.emplace_back("time_embedding", mi::util::path_utf8(mi::util::path_key(w.engine.time_embedding).filename()));
          }
          m.extra.emplace_back("attention", g.int8_dit ? "q8_fp16" : "exact");
          m.extra.emplace_back("backend", "hip " + device.info().arch);
          text = mi::pipeline::generation_text_chunks(m);
        }
        try {
          mi::pipeline::write_png_rgb8(w.gen.output, r.rgb, static_cast<int>(r.width), static_cast<int>(r.height), text);
          output = mi::util::path_utf8(w.gen.output);
        } catch (const std::exception& e) {
          write_error = e.what();  // the generation ran: still report it, with the PNG write's error
        }
      }
      report_json_text = report_json(w.engine, w.gen, hires_ran, r, device, cond, uncond, seed, report_init, output);
      if (r.cancelled) {
        done += ",\"status\":\"cancelled\",\"steps_run\":" + std::to_string(r.steps_run) + ",\"report\":" + report_json_text;
      } else if (!write_error.empty()) {
        done += ",\"status\":\"error\",\"error\":" + error_json("io", write_error) + ",\"report\":" + report_json_text;
      } else {
        done += ",\"status\":\"ok\",\"image\":" + str(output) + ",\"report\":" + report_json_text;
      }
    } catch (const std::exception& e) {
      const std::string code = error_code_of(e);
      done += ",\"status\":\"error\",\"error\":" + error_json(code, e.what());
      if (!report_json_text.empty()) done += ",\"report\":" + report_json_text;
    }
    done += ",\"warnings\":" + warnings_json(warns) + "}";
    running_.store(false);  // idle before the done line goes out: the next generate may follow immediately
    out_.emit(done);
  }

  void run_preload(Work& w) {
    Job& job = *w.job;
    mi::tok::PromptTokenReport empty;
    emit_plan(w, empty, empty);
    // A preload never denoises: its fraction and ETA cover the load steps only.
    w.est_denoise_s = 0;
    w.est_total_s = w.est_text_s + w.est_dit_s + w.est_decode_s;
    emit_progress(w, 0, 0, 0, 0);  // text encoder load
    if (!w.gen.init_image.empty() || w.gen.have_hires) emit_progress(w, 4, 0, 0, 0);  // VAE encoder
    emit_progress(w, 1, 0, 0, 0);  // DiT load
    emit_progress(w, 3, 0, 0, 0);  // VAE decoder load
    const bool cancelled_before = job.cancel.load();
    mi::hip::LoadInfo li;
    if (!cancelled_before) {
      // Same hint-driven replanning as generate(): a newly enabled activation row must resize the DiT budget.
      if (w.replan) w.residency->release(false);
      li = w.residency->load(residency_config(w.engine, w.gen), residency_hint(w.gen));
      *w.planned_out = plan_flags(w.gen);
    }
    // A cancel that lands during the (non-interruptible) load is still reported, with an honest note.
    const bool cancelled = cancelled_before || job.cancel.load();
    // The protocol's preload_note describes what was NOT loaded; an empty string means the preload succeeded.
    const std::string note = cancelled ? (cancelled_before ? "cancelled before weights were loaded"
                                                           : "cancelled while the weights were loading")
                                       : std::string();
    // source is null when the DiT was already resident or was not loaded; note describes how bytes were read.
    const std::string source = cancelled || li.reused ? std::string("null") : str("files");
    const std::string load_note = li.reused ? std::string("already resident")
                                  : cancelled ? std::string("cancelled before any weights were loaded")
                                              : std::string("read from the model's safetensors files; kept resident");
    const std::string dit_load = "{\"source\":" + source + ",\"io\":null,\"bytes\":" +
                                 std::to_string(li.device_bytes) + ",\"seconds\":" + num(li.seconds) +
                                 ",\"note\":" + str(load_note) + "}";
    const std::string report = "{\"mode\":" + str(w.gen.mode) + ",\"tier\":" + str(w.gen.tier) +
                               ",\"preload_note\":" + str(note) + ",\"dit_load\":" + dit_load +
                               ",\"embedding_cache\":{\"hits\":0,\"te_skipped\":false},\"backend\":\"hip\"}";
    std::string done = "{\"event\":\"done\",\"id\":" + job.id +
                       (cancelled ? ",\"status\":\"cancelled\",\"steps_run\":0" : ",\"status\":\"ok\"") +
                       ",\"report\":" + report + ",\"preload_note\":" + str(note) +
                       ",\"dit_load\":" + dit_load + ",\"warnings\":[]}";
    running_.store(false);
    out_.emit(done);
  }

  void run_release(Work& w) {
    const bool cancelled_before = w.job->cancel.load();
    mi::hip::ReleaseInfo ri;
    if (!cancelled_before) {
      ri = w.residency->release(w.gen.keep_host_copy);
      *w.planned_out = {};  // no resident weights: the next job plans from scratch
    }
    const bool cancelled = cancelled_before || w.job->cancel.load();
    const std::string note = cancelled ? (cancelled_before ? "cancelled before it started"
                                                           : "cancelled while releasing")
                             : ri.had_weights ? ri.note
                                              : std::string();
    const std::string line = "{\"id\":" + w.job->id + ",\"result\":{\"cancelled\":" + tf(cancelled) +
                             ",\"seconds\":" + num(ri.seconds) +
                             ",\"vram_released_bytes\":" + std::to_string(ri.vram_released_bytes) +
                             ",\"host_copy_bytes\":" + std::to_string(ri.host_copy_bytes) +
                             ",\"host_copy_seconds\":" + num(ri.host_copy_seconds) +
                             ",\"dit_host_copy\":" + tf(ri.dit_host_copy) +
                             ",\"te_host_copy\":" + tf(ri.te_host_copy) +
                             ",\"note\":" + str(note) + "}}";
    running_.store(false);
    out_.emit(line);
  }

  void run(Work& w) {
    try {
      if (w.job->kind == Kind::kRelease) return run_release(w);
      if (w.job->kind == Kind::kPreload) return run_preload(w);
      run_generate(w);
    } catch (const std::exception& e) {
      // An exception escaping a worker thread would terminate the process. Report it on this job's wire instead.
      const bool release = w.job->kind == Kind::kRelease;
      const std::string line = release
                                   ? "{\"id\":" + w.job->id + ",\"error\":" + error_json(error_code_of(e), e.what()) + "}"
                                   : "{\"event\":\"done\",\"id\":" + w.job->id + ",\"status\":\"error\",\"error\":" +
                                         error_json(error_code_of(e), e.what()) + ",\"warnings\":[]}";
      running_.store(false);
      out_.emit(line);
    } catch (...) {
      const bool release = w.job->kind == Kind::kRelease;
      const std::string line = release
                                   ? "{\"id\":" + w.job->id + ",\"error\":" + error_json("internal", "unknown job error") + "}"
                                   : "{\"event\":\"done\",\"id\":" + w.job->id +
                                         ",\"status\":\"error\",\"error\":" + error_json("internal", "unknown job error") +
                                         ",\"warnings\":[]}";
      running_.store(false);
      out_.emit(line);
    }
  }

  void request_cancel() {
    if (!generating()) return;
    job_->cancel.store(true);
  }

  void join_worker() {
    if (worker_.joinable()) worker_.join();
  }

  Output& out_;
  bool loaded_ = false;
  EngineConfig engine_;
  // Long-lived device and resident engine. Both are created by load() and touched only on the worker thread after
  // join_worker(); load()/unload()/stop() recreate or destroy them while no job is running.
  std::unique_ptr<mi::hip::Device> device_;
  std::unique_ptr<mi::hip::Engine> resident_;
  std::optional<mi::tok::Tokenizer> tokenizer_;
  std::unique_ptr<Job> job_;
  std::thread worker_;
  std::list<std::unique_ptr<Inspection>> inspections_, checks_;
  std::atomic<bool> running_{false};
  std::shared_ptr<mi::hip::EmbeddingCache> cache_ = std::make_shared<mi::hip::EmbeddingCache>();
  std::string cache_prefix_;  // set by load() from the model, text encoder and device
  PlanFlags planned_;  // plan-affecting rows already budgeted into the resident engine
};

// ---------------------------------------------------------------- process plumbing

#ifdef _WIN32
void ignore_invalid_parameter(const wchar_t*, const wchar_t*, const wchar_t*, unsigned, uintptr_t) {}

bool ensure_std_fds() {
  const _invalid_parameter_handler old = _set_thread_local_invalid_parameter_handler(ignore_invalid_parameter);
  bool ok = true;
  for (int fd = 0; fd <= 2 && ok; ++fd) {
    const intptr_t h = _get_osfhandle(fd);
    if (h != -1 && h != -2) continue;
    const int nul = _open("NUL", (fd == 0 ? _O_RDONLY : _O_WRONLY) | _O_BINARY);
    ok = nul >= 0 && (nul == fd || (_dup2(nul, fd) == 0 && _close(nul) == 0));
  }
  _set_thread_local_invalid_parameter_handler(old);
  return ok;
}
#else
bool ensure_std_fds() {
  for (int fd = 0; fd <= 2; ++fd) {
    if (fcntl(fd, F_GETFD) != -1 || errno != EBADF) continue;
    const int nul = open("/dev/null", fd == 0 ? O_RDONLY : O_WRONLY);
    if (nul < 0) return false;
    if (nul != fd && (dup2(nul, fd) < 0 || close(nul) != 0)) return false;
  }
  return true;
}

bool same_file(int a, int b) {
  struct stat sa{}, sb{};
  return fstat(a, &sa) == 0 && fstat(b, &sb) == 0 && sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
}
#endif

std::FILE* claim_stdout() {
#ifdef _WIN32
  if (!ensure_std_fds()) return nullptr;
  _setmode(_fileno(stdin), _O_BINARY);
  const int fd = _dup(1);
  if (fd < 0) return nullptr;
  if (!SetHandleInformation(reinterpret_cast<HANDLE>(_get_osfhandle(fd)), HANDLE_FLAG_INHERIT, 0)) return nullptr;
  const HANDLE err = GetStdHandle(STD_ERROR_HANDLE);
  const bool stderr_usable = err != nullptr && err != INVALID_HANDLE_VALUE && GetFileType(err) != FILE_TYPE_UNKNOWN &&
                             _get_osfhandle(2) != _get_osfhandle(fd);
  if (stderr_usable) {
    if (_dup2(2, 1) != 0) return nullptr;
  } else {
    const int nul = _open("NUL", _O_WRONLY | _O_BINARY);
    if (nul < 0 || _dup2(nul, 1) != 0 || _dup2(nul, 2) != 0 || _close(nul) != 0) return nullptr;
  }
  _setmode(fd, _O_BINARY);
  return _fdopen(fd, "wb");
#else
  std::signal(SIGPIPE, SIG_IGN);
  if (!ensure_std_fds()) return nullptr;
  const int fd = fcntl(1, F_DUPFD_CLOEXEC, 3);
  if (fd < 0) return nullptr;
  if (isatty(2) || !same_file(2, fd)) {
    if (dup2(2, 1) < 0) return nullptr;
  } else {
    const int nul = open("/dev/null", O_WRONLY | O_CLOEXEC);
    if (nul < 0 || dup2(nul, 1) < 0 || dup2(nul, 2) < 0 || close(nul) != 0) return nullptr;
  }
  return fdopen(fd, "w");
#endif
}

long long parse_pid(const char* s) {
  long long v = 0;
  const char* end = s + std::char_traits<char>::length(s);
  const auto [ptr, ec] = std::from_chars(s, end, v);
  return ec == std::errc() && ptr == end && ptr != s && v > 0 && v <= std::numeric_limits<std::int32_t>::max() ? v : 0;
}

[[noreturn]] void parent_gone(long long pid) {
  std::fprintf(stderr, "moss-server-hip: parent process %lld exited; exiting\n", pid);
  std::_Exit(3);
}

bool start_parent_watchdog(long long pid) {
#ifdef _WIN32
  const HANDLE h = OpenProcess(SYNCHRONIZE, FALSE, static_cast<DWORD>(pid));
  if (h == nullptr) return false;
  if (WaitForSingleObject(h, 0) == WAIT_OBJECT_0) {
    CloseHandle(h);
    return false;
  }
  try {
    std::thread([h, pid] {
      WaitForSingleObject(h, INFINITE);
      CloseHandle(h);  // the watcher owns the handle; _Exit in parent_gone would otherwise leak it
      parent_gone(pid);
    }).detach();
  } catch (...) {
    CloseHandle(h);
    throw;
  }
#else
  const bool child = getppid() == static_cast<pid_t>(pid);
#ifdef __linux__
  if (child && (prctl(PR_SET_PDEATHSIG, SIGTERM) != 0 || getppid() != static_cast<pid_t>(pid))) return false;
#endif
  const auto alive = [pid, child] {
    if (child) return getppid() == static_cast<pid_t>(pid);
    return kill(static_cast<pid_t>(pid), 0) == 0 || errno == EPERM;
  };
  if (!alive()) return false;
  std::thread([alive, pid] {
    while (alive()) std::this_thread::sleep_for(std::chrono::milliseconds(250));
    parent_gone(pid);
  }).detach();
#endif
  return true;
}

bool read_line(std::string& line, bool& too_long) {
  line.clear();
  too_long = false;
  int c = 0;
  bool any = false;
  while ((c = std::fgetc(stdin)) != EOF) {
    any = true;
    if (c == '\n') break;
    if (line.size() < kMaxLineBytes) line += static_cast<char>(c);
    else too_long = true;
  }
  if (!line.empty() && line.back() == '\r') line.pop_back();
  return any;
}

int run_server(int argc, char** argv) {
  long long parent_pid = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--version") {
      std::printf("moss-server-hip %d.%d.%d (protocol %d, ABI %d)\n", MI_VERSION_MAJOR, MI_VERSION_MINOR, MI_VERSION_PATCH,
                  kProtocolVersion, 1);
      return 0;
    }
    if (a == "--parent-pid" && i + 1 < argc && (parent_pid = parse_pid(argv[i + 1])) > 0) {
      ++i;
      continue;
    }
    const bool help = a == "-h" || a == "--help";
    std::fprintf(stderr,
                 "usage: moss-server-hip [--version] [--parent-pid <pid>]\n"
                 "JSON-lines protocol on stdin/stdout, see docs/server-protocol.md.\n"
                 "  --parent-pid <pid>  exit when process <pid> (the launcher) exits\n");
    if (help) std::printf("usage: moss-server-hip [--version] [--parent-pid <pid>]\n");
    return help ? 0 : 2;
  }
  std::FILE* proto = claim_stdout();
  if (proto == nullptr) {
    std::fprintf(stderr, "moss-server-hip: cannot set up the protocol stream\n");
    return 1;
  }
  if (parent_pid > 0 && !start_parent_watchdog(parent_pid)) {
    std::fprintf(stderr, "moss-server-hip: parent process %lld is not running\n", parent_pid);
    return 1;
  }
  Output out(proto);
  Server server(out);
  std::string line;
  bool too_long = false;
  while (read_line(line, too_long)) {
    if (too_long) {
      server.reject_long_line();
      continue;
    }
    if (line.find_first_not_of(" \t") == std::string::npos) continue;
    if (!server.handle_line(line)) break;
  }
  server.stop();
  std::fclose(proto);
  return 0;
}

}  // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
  std::vector<std::string> utf8;
  utf8.reserve(static_cast<std::size_t>(argc));
  for (int i = 0; i < argc; ++i) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, nullptr, 0, nullptr, nullptr);
    std::string s(n > 0 ? static_cast<std::size_t>(n) : 1, '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, s.data(), n, nullptr, nullptr);
    s.pop_back();
    utf8.push_back(std::move(s));
  }
  std::vector<char*> args;
  args.reserve(utf8.size());
  for (std::string& s : utf8) args.push_back(s.data());
  return run_server(static_cast<int>(args.size()), args.data());
}
#else
int main(int argc, char** argv) { return run_server(argc, argv); }
#endif
