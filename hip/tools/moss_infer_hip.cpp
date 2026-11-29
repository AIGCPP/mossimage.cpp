// moss-infer-hip: text to image on the HIP backend, a standalone program for AMD GPUs through ROCm (Linux). It needs
// neither CUDA nor an NVIDIA driver, only ROCm 7's runtime; the binary holds the kernels of each architecture it was built
// for. Its flags are those of `moss-infer generate` that the backend runs, checked as the engine checks them; the
// tokenizer, the seed's initial noise, the schedule and the PNG writer are the engine's own sources, so a seed gives the
// same inputs as on CUDA. Exit status: 0 done, 1 failed, 2 a usage error or an unsupported request.
#include <atomic>
#include <chrono>
#include <csignal>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <functional>
#include <sstream>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// The engine's headers before the HIP ones (generate.h): those define __noinline__ as a macro, which libstdc++ uses.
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
#include "hip_block.h"
#include "npy.h"
#include "runtime.h"
#include "sampler.h"
#include "safetensors.h"

namespace {

namespace fs = std::filesystem;
using namespace mi;

// pipeline.h's request bounds (kMaxSide, kMaxPixels, kMaxSteps, kMaxSeed, kMaxVramBytes), which validate() applies;
// pipeline.h itself needs the CUDA headers.
constexpr int kMaxSide = 4096;
constexpr std::int64_t kMaxPixels = 4'200'000;
constexpr int kMaxSteps = 10000;
constexpr std::int64_t kMaxSeed = std::int64_t{1} << 53;
constexpr double kMaxVramBytes = static_cast<double>(std::uint64_t{1024} << 30);

constexpr const char* kUsage =
    "usage: moss-infer-hip [generate] --model <bundle_dir> --prompt <text> [-o <out.png>] [--latent-out <latents.npy>]\n"
    "    [--params <parameters.json>] [--json-report <report.json>] [--negative <text>] [--size <W>x<H>]\n"
    "    [--width N] [--height N] [--steps N] [--cfg X] [--shift X] [--seed N|-1] [--skip-layers \"22\"]\n"
    "    [--slg-layers \"\"] [--slg-scale X] [--slg-start X] [--slg-stop X] [--max-seq N]\n"
    "    [--sampler euler|ab2|euler_ancestral|heun|dpmpp_2m|dpmpp_2m_sde|er_sde|res_multistep]\n"
    "    [--scheduler moss|simple|normal|karras|exponential|beta|sgm_uniform] [--flow-multiplier X]\n"
    "    [--noise-layout official|batch_stream] [--noise-source philox|philox_device|brownian_tree]\n"
    "    [--eta X] [--s-noise X] [--dit <file>] [--te <file>] [--vae <file>]\n"
    "    [--lora <file> [--lora-scale S]]... [--lora-strict] [--lora-placement side_branch]  (merge is CUDA-only)\n"
    "    [--tier reference|high] [--mode min_memory|balanced|max_speed] [--attention auto|exact|q8*]\n"
    "    [--dit-blocks fused|fused_graphs|op_by_op] [--vram-budget GiB] [--vram-reserve MiB] [--vae-tiled]\n"
    "    [--host-ram-budget GiB] [--cache-dir <dir>] [--te-host-pin auto|on|off]\n"
    "    [--direct-io | --buffered-io] [--then-prompt <text>]...\n"
    "    [--cfg-truncation X] [--step-cache off|fbcache] [--step-cache-threshold X]\n"
    "    [--preview <png> [--preview-every N]] [--init-image <img> [--strength X] [--mask <img>] [--resize crop|fit|stretch]]\n"
    "    [--hires <W>x<H>|<scale> [--hires-strength X] [--hires-steps N]] [--distill <dir>] [--time-embedding <file>]\n"
    "    [--control <file> [--control-scale S] [--control-image kind=<img>] ...] [--reference <img>]... [--reference-max-edge N]\n"
    "    [--device N] [--no-metadata] [--quiet] [--verbose] [-h|--help] [--version] [--list-devices]\n"
    "Text to image with MOSS-Image on an AMD GPU through native HIP. CUDA flags are validated; CUDA-only values are\n"
    "reported. The defaults match CUDA's (1024x1024, 50 steps, cfg 3, shift 5, seed 42, skip layers 22). At least one of -o /\n"
    "--latent-out is required; without -o the VAE decode is skipped. --mode min_memory keeps zero DiT blocks resident\n"
    "(INT8 blocks stream from the file through a pinned ring) and uses a minimum-memory tiled VAE; balanced and\n"
    "max_speed keep as many as fit. Options needing CUDA-only machinery (GGUF cache, image conditioning, LoRA merging)\n"
    "print a clear notice. --then-prompt <text> writes one more image per extra prompt. --verbose adds the plan,\n"
    "device and peak-memory lines. --device picks a HIP device (default: the first usable one). Progress goes to stderr.\n";

// One --lora file and its strength; --lora-scale applies to the most recent file.
struct LoraSpec {
  fs::path file;
  float strength = 1.0f;
};

struct Args {
  fs::path model, out_png, out_latent, dit, te, vae, json_report, params, time_embedding;
  std::string prompt, negative;
  std::vector<LoraSpec> loras;  // --lora may be repeated; --lora-scale sets the most recent file's strength
  std::string lora_placement;
  bool lora_strict = false;
  std::string tier = "high";
  // The rest of the `moss-infer generate` option surface. Some are planner/kernel choices with no counterpart in this
  // backend (they are recorded and reported); the ones that change the sampling maths are passed to generate().
  std::string sampler = "euler", scheduler = "moss", noise_layout = "official", noise_source = "philox";
  std::string mode = "max_speed", attention = "auto", dit_blocks = "fused", cache_dir, te_host_pin = "auto";
  std::string init_image, mask, resize = "crop", hires, distill, dataspace;
  int hires_width = 0, hires_height = 0;
  double hires_scale = 0;
  double flow_multiplier = 1.0, eta = 1.0, s_noise = 1.0;  // CUDA's defaults (pipeline::Request / mi_gen_params_init)
  double slg_scale = 0.0, slg_start = 0.0, slg_stop = 1.0, cfg_truncation = 1.0;
  double step_cache_threshold = 0.0;
  std::vector<int> slg;
  std::vector<std::string> then_prompts, control_files, control_images, references;
  // Process-local embedding cache, wired by run_main() and copied into every --then-prompt follow-up's Args.
  std::function<bool(const std::vector<std::int32_t>&, std::vector<std::uint16_t>&)> embedding_lookup;
  std::function<void(const std::vector<std::int32_t>&, const std::vector<std::uint16_t>&)> embedding_store;
  double control_scale = 1.0, control_strength = 1.0, control_start = 0.0, control_end = 1.0;
  int reference_max_edge = 512, preview_every = 1;
  fs::path preview;
  float strength = 0.75f, hires_strength = 0.45f;
  int hires_steps = 0, vram_reserve = 0;
  double host_ram_budget = 0;
  std::string step_cache = "off";
  bool direct_io = false, buffered_io = false, vae_tiled = false;
  bool have_prompt = false, size_given = false, metadata = true, quiet = false, verbose = false, list = false, help = false,
       version = false;
  int width = 1024, height = 1024, steps = 50, max_seq = 4096, device = -1;
  double cfg = 3.0, shift = 5.0;
  std::uint64_t vram_budget = 0;
  std::int64_t seed = 42;
  std::vector<int> skip = {22};
};

// A usage error can be raised after parse() too (e.g. --mask's size is known only once the image is loaded). Keep the
// type distinct so run_main maps it to exit 2 while an engine's own std::invalid_argument stays a run failure (1).
struct UsageError : std::invalid_argument {
  explicit UsageError(const std::string& what) : std::invalid_argument(what) {}
};

[[noreturn]] void usage(const std::string& what) { throw UsageError(what); }

std::atomic<bool> g_interrupt{false};
extern "C" void on_sigint(int) {
  if (g_interrupt.exchange(true)) std::signal(SIGINT, SIG_DFL);  // a second Ctrl-C exits immediately
}

struct SignalGuard {
  ~SignalGuard() { std::signal(SIGINT, SIG_DFL); }
};

// The safetensors reader takes its unbuffered-I/O policy from MI_HIP_DIRECT_IO; the CUDA CLI's flags set it here so
// launchers can drive either binary unchanged. With neither flag the inherited environment still decides.
void set_direct_io_env(bool enable) {
#ifdef _WIN32
  // An empty value disables it: the reader now treats only a non-empty value as a request for unbuffered I/O, and
  // _putenv_s with a null value is invalid on the MS CRT.
  _putenv_s("MI_HIP_DIRECT_IO", enable ? "1" : "");
#else
  if (enable) ::setenv("MI_HIP_DIRECT_IO", "1", 1);
  else ::setenv("MI_HIP_DIRECT_IO", "", 1);
#endif
}

double number(const std::string& flag, const std::string& v) {
  std::size_t used = 0;
  double d = 0;
  try {
    d = std::stod(v, &used);
  } catch (const std::exception&) {
    usage(flag + " takes a number, got " + v);
  }
  if (used != v.size() || !std::isfinite(d)) usage(flag + " takes a finite number, got " + v);
  return d;
}

std::int64_t integer(const std::string& flag, const std::string& v) {
  std::size_t used = 0;
  long long i = 0;
  try {
    i = std::stoll(v, &used);
  } catch (const std::exception&) {
    usage(flag + " takes an integer, got " + v);
  }
  if (used != v.size()) usage(flag + " takes an integer, got " + v);
  return i;
}

int int32(const std::string& flag, const std::string& v) {
  const std::int64_t i = integer(flag, v);
  if (i < std::numeric_limits<int>::min() || i > std::numeric_limits<int>::max()) usage(flag + " is out of range");
  return static_cast<int>(i);
}

std::vector<int> layers(const std::string& v, const char* flag = "--skip-layers") {
  std::vector<int> out;
  std::size_t at = 0;
  while (at < v.size()) {
    const std::size_t comma = v.find(',', at);
    std::string item = v.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
    item.erase(0, item.find_first_not_of(' '));
    item.erase(item.find_last_not_of(' ') + 1);
    if (!item.empty()) {
      const int l = int32(flag, item);
      if (l < 0 || l >= hip::kDiTLayers) usage(std::string(flag) + " takes block indices in [0, 41]");
      out.push_back(l);
    }
    if (comma == std::string::npos) break;
    at = comma + 1;
  }
  return out;
}

std::string read_file(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + util::path_utf8(p));
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

// The subset of `moss-infer generate --params` this backend acts on. The file is applied once, before every
// command-line flag, so flags override these values regardless of argument order, exactly as in the CUDA CLI.
void apply_params(Args& a, const json::Value& doc) {
  if (!doc.is_object()) usage("--params: expected a JSON object");
  const json::Value* params = doc.find("parameters");
  std::int64_t version = 2;  // as pipeline::request_from_parameters: version 2 is the default
  if (params != nullptr) {
    if (const json::Value* v = doc.find("schema_version"); v != nullptr) {
      if (!v->is_int() || (v->as_int() != 1 && v->as_int() != 2)) usage("Unsupported generation metadata version.");
      version = v->as_int();
    }
    if (!params->is_object()) usage("--params: \"parameters\" must be an object");
  } else {
    params = &doc;
  }
  const json::Value& p = *params;
  const auto str = [&](const char* key, std::string& dst) {
    const json::Value* v = p.find(key);
    if (v == nullptr || v->is_null()) return;
    if (!v->is_string()) usage(std::string(key) + " must be a string");
    dst = v->as_string();
  };
  const auto num = [&](const char* key, double& dst) {
    const json::Value* v = p.find(key);
    if (v == nullptr || v->is_null()) return;
    if (!v->is_number()) usage(std::string(key) + " must be a number");
    dst = v->as_double();
  };
  const auto integer = [&](const char* key, std::int64_t& dst) {
    const json::Value* v = p.find(key);
    if (v == nullptr || v->is_null()) return;
    if (!v->is_int()) usage(std::string(key) + " must be an integer");
    dst = v->as_int();
  };
  str("prompt", a.prompt);
  if (!a.prompt.empty()) a.have_prompt = true;
  str("negative_prompt", a.negative);
  // The engine checks the int range; a bare int64 -> int cast would turn an out-of-range value into a valid small one.
  const auto checked_int = [&](const char* key, int& dst) {
    std::int64_t i = dst;
    integer(key, i);
    if (i < std::numeric_limits<int>::min() || i > std::numeric_limits<int>::max())
      usage(std::string(key) + " is out of range.");
    dst = static_cast<int>(i);
  };
  checked_int("height", a.height);
  checked_int("width", a.width);
  if (p.find("height") != nullptr || p.find("width") != nullptr) a.size_given = true;
  // img2img keys of the engine's parameters.json; a relative image path is relative to the parameters file.
  if (const json::Value* v = p.find("init_image"); v != nullptr && v->is_string()) {
    fs::path image = util::path_from_utf8(v->as_string());
    if (image.is_relative() && !a.params.empty()) image = a.params.parent_path() / image;
    a.init_image = util::path_utf8(image);
  }
  if (const json::Value* v = p.find("mask"); v != nullptr && v->is_string()) {
    fs::path mask = util::path_from_utf8(v->as_string());
    if (mask.is_relative() && !a.params.empty()) mask = a.params.parent_path() / mask;
    a.mask = util::path_utf8(mask);
  }
  if (const json::Value* v = p.find("hires"); v != nullptr && v->is_string()) a.hires = v->as_string();
  if (const json::Value* v = p.find("hires_strength"); v != nullptr && v->is_number()) {
    const double d = v->as_double();
    if (!std::isfinite(d) || d < 0 || d > 1) usage("hires_strength must be a finite number between 0 and 1");
    a.hires_strength = static_cast<float>(d);
  }
  if (p.find("hires_steps") != nullptr) {
    checked_int("hires_steps", a.hires_steps);
    if (a.hires_steps < 0 || a.hires_steps > kMaxSteps) usage("hires-steps must be between 0 and " + std::to_string(kMaxSteps) + ".");
  }
  if (const json::Value* v = p.find("denoise_strength"); v != nullptr && v->is_number()) {
    const double d = v->as_double();
    if (!std::isfinite(d) || d < 0 || d > 1) usage("denoise_strength must be a finite number between 0 and 1");
    a.strength = static_cast<float>(d);
  }
  checked_int("steps", a.steps);
  if (const json::Value* s = p.find("seed"); s != nullptr) {
    if (s->is_null())
      a.seed = -1;  // as in pipeline::request_from_parameters: a null seed is a random seed
    else {
      if (!s->is_int()) usage("seed must be an integer");
      a.seed = s->as_int();
    }
  }
  checked_int("max_sequence_length", a.max_seq);
  num("cfg", a.cfg);
  num("shift", a.shift);
  num("slg_scale", a.slg_scale);
  num("slg_start", a.slg_start);
  num("slg_stop", a.slg_stop);
  num("cfg_truncation", a.cfg_truncation);
  num("step_cache_threshold", a.step_cache_threshold);
  // Check here, not only in parse(): a non-finite value would slip through the later comparisons and reach the engine.
  if (!std::isfinite(a.cfg_truncation) || a.cfg_truncation < 0 || a.cfg_truncation > 1)
    usage("cfg_truncation must be a finite number between 0 and 1");
  if (!std::isfinite(a.step_cache_threshold) || a.step_cache_threshold < 0 || a.step_cache_threshold > 1)
    usage("step_cache_threshold must be a finite number between 0 and 1");
  str("step_cache", a.step_cache);
  const auto layer_list = [&](const char* key) {
    const json::Value* v = p.find(key);
    if (v == nullptr || v->is_null()) return std::string();
    if (!v->is_array()) usage(std::string(key) + " must be an array");
    std::string s;
    for (const json::Value& x : v->as_array()) {
      if (!x.is_int()) usage(std::string(key) + " must contain integers");
      if (!s.empty()) s += ',';
      s += std::to_string(x.as_int());
    }
    return s;
  };
  if (version == 1) {
    // Version 1 called negative-branch skipping "slg_layers" and could turn it off with "slg": false. It has no SLG
    // row, whatever the slg_* scalars say; parse() still validates those scalars when they are present.
    const json::Value* slg = p.find("slg");
    const bool enabled = slg == nullptr || (slg->is_bool() && slg->as_bool());
    a.skip = enabled && p.find("slg_layers") != nullptr ? layers(layer_list("slg_layers"), "slg_layers")
                                                        : std::vector<int>{};
    a.slg.clear();
  } else {
    if (p.find("uncond_skip_layers") != nullptr)
      a.skip = layers(layer_list("uncond_skip_layers"), "uncond_skip_layers");
    if (p.find("slg_layers") != nullptr) a.slg = layers(layer_list("slg_layers"), "slg_layers");
  }
}

// Human/JSON-readable name of the VAE path that ran, with the reason when tiling was a fallback.
std::string vae_decode_label(const hip::GenerateResult& r) {
  using P = hip::GenerateResult::VaeDecodePath;
  switch (r.vae_decode_path) {
    case P::kFull: return "full";
    case P::kTiledRequested: return "tiled (--vae-tiled)";
    case P::kTiledBudget: return "tiled (VRAM budget)";
    case P::kTiledMinMemory: return "tiled (min_memory)";
    case P::kTiledFallback: return "tiled (full decode failed: " + r.vae_decode_note + ")";
    case P::kNone: return "none";
  }
  return "unknown";
}

// GenerateResult does not expose the dtype the engine actually loaded, and --tier is only a request. Probe the file's
// safetensors header (the same test the DiT's planner uses) so the report describes the weights that ran. "": unknown.
std::string dit_file_precision(const fs::path& file) {
  try {
    const hip::st::Index index(file);
    const char* qkv = index.has("layers.0.proj.qkv.weight") ? "layers.0.proj.qkv.weight" : "layers.0.proj.q.weight";
    return index.at(qkv).dtype == "I8" ? "int8" : "bf16";
  } catch (const std::exception&) {
    return "";
  }
}

std::string json_escape(const std::string& s) {
  std::string out = "\"";
  for (const unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char b[8];
          std::snprintf(b, sizeof b, "\\u%04x", c);
          out += b;
        } else {
          out += static_cast<char>(c);
        }
    }
  }
  return out + '"';
}

// pipeline::vram_option_bytes: GiB to bytes, with its bounds and messages.
std::uint64_t vram_bytes(const std::string& flag, double gib) {
  if (!std::isfinite(gib) || gib <= 0) usage(flag + " must be a finite positive number.");
  const double bytes = gib * static_cast<double>(std::uint64_t{1} << 30);
  if (!(bytes <= kMaxVramBytes)) usage(flag + " must be at most 1024 GiB.");
  if (bytes < static_cast<double>(std::uint64_t{1} << 20)) usage(flag + " must be at least 1 MiB.");
  return static_cast<std::uint64_t>(bytes);
}

// Apply one command-line flag. --params is handled separately, after all flags have been collected.
void apply_flag(Args& a, const std::string& f, const std::string& v) {
  if (f == "--no-metadata") a.metadata = false;
  else if (f == "--direct-io") a.direct_io = true;
  else if (f == "--buffered-io") a.buffered_io = true;
  else if (f == "--lora-strict") a.lora_strict = true;
  else if (f == "--quiet") a.quiet = true;
  else if (f == "--verbose") a.verbose = true;
  else if (f == "--list-devices") a.list = true;
  else if (f == "--vae-tiled") a.vae_tiled = true;
  else if (f == "--json-report") a.json_report = util::path_from_utf8(v);
  else if (f == "--model") a.model = util::path_from_utf8(v);
  else if (f == "--dit") a.dit = util::path_from_utf8(v);
  else if (f == "--te") a.te = util::path_from_utf8(v);
  else if (f == "--vae") a.vae = util::path_from_utf8(v);
  else if (f == "--lora") a.loras.push_back({util::path_from_utf8(v), 1.0f});
  else if (f == "--lora-scale") {
    if (a.loras.empty()) usage("--lora-scale must follow a --lora.");
    a.loras.back().strength = static_cast<float>(number(f, v));
  }
  else if (f == "--lora-placement") a.lora_placement = v;
  else if (f == "--prompt") a.prompt = v, a.have_prompt = true;
  else if (f == "--negative") a.negative = v;
  else if (f == "-o" || f == "--output") a.out_png = util::path_from_utf8(v);
  else if (f == "--latent-out") a.out_latent = util::path_from_utf8(v);
  else if (f == "--size") {
    const std::size_t x = v.find('x');
    if (x == std::string::npos) usage("--size takes <W>x<H>");
    a.width = int32("--size", v.substr(0, x));
    a.height = int32("--size", v.substr(x + 1));
    a.size_given = true;
  }
  else if (f == "--width") a.width = int32(f, v), a.size_given = true;
  else if (f == "--height") a.height = int32(f, v), a.size_given = true;
  else if (f == "--steps") a.steps = int32(f, v);
  else if (f == "--cfg") a.cfg = number(f, v);
  else if (f == "--shift") a.shift = number(f, v);
  else if (f == "--seed") a.seed = integer(f, v);
  else if (f == "--skip-layers") a.skip = layers(v);
  else if (f == "--slg-layers") a.slg = layers(v);
  else if (f == "--slg-scale") a.slg_scale = number(f, v);
  else if (f == "--slg-start") a.slg_start = number(f, v);
  else if (f == "--slg-stop") a.slg_stop = number(f, v);
  else if (f == "--max-seq") a.max_seq = int32(f, v);
  else if (f == "--device") a.device = int32(f, v);
  else if (f == "--vram-budget") a.vram_budget = vram_bytes(f, number(f, v));
  else if (f == "--vram-reserve") a.vram_reserve = int32(f, v);
  else if (f == "--host-ram-budget") a.host_ram_budget = number(f, v);
  else if (f == "--sampler") {
    try {
      hip::sampler::parse(v);
    } catch (const std::exception&) {
      usage("--sampler takes euler, ab2, euler_ancestral, heun, dpmpp_2m, dpmpp_2m_sde, er_sde or res_multistep");
    }
    a.sampler = v;
  }
  else if (f == "--scheduler") {
    try { pipeline::parse_scheduler(v); } catch (const std::exception&) { usage("--scheduler takes moss, simple, normal, karras, exponential, beta or sgm_uniform"); }
    a.scheduler = v;
  }
  else if (f == "--flow-multiplier") a.flow_multiplier = number(f, v);
  else if (f == "--noise-layout") {
    try { pipeline::parse_noise_layout(v); } catch (const std::exception&) { usage("--noise-layout takes official or batch_stream"); }
    a.noise_layout = v;
  }
  else if (f == "--noise-source") {
    if (v != "philox" && v != "philox_device" && v != "brownian_tree") usage("--noise-source takes philox, philox_device or brownian_tree");
    a.noise_source = v;
  }
  else if (f == "--eta") a.eta = number(f, v);
  else if (f == "--s-noise") a.s_noise = number(f, v);
  else if (f == "--cfg-truncation") a.cfg_truncation = number(f, v);
  else if (f == "--step-cache") a.step_cache = v;
  else if (f == "--step-cache-threshold") a.step_cache_threshold = number(f, v);
  else if (f == "--mode") a.mode = v;
  else if (f == "--attention") a.attention = v;
  else if (f == "--dit-blocks") a.dit_blocks = v;
  else if (f == "--cache-dir") a.cache_dir = v;
  else if (f == "--te-host-pin") a.te_host_pin = v;
  else if (f == "--preview") a.preview = util::path_from_utf8(v);
  else if (f == "--preview-every") a.preview_every = int32(f, v);
  else if (f == "--init-image") a.init_image = v;
  else if (f == "--strength") a.strength = static_cast<float>(number(f, v));
  else if (f == "--mask") a.mask = v;
  else if (f == "--resize") a.resize = v;
  else if (f == "--hires") a.hires = v;
  else if (f == "--hires-strength") a.hires_strength = static_cast<float>(number(f, v));
  else if (f == "--hires-steps") a.hires_steps = int32(f, v);
  else if (f == "--distill") a.distill = v;
  else if (f == "--time-embedding") a.time_embedding = util::path_from_utf8(v);
  else if (f == "--dataspace") a.dataspace = v;
  else if (f == "--then-prompt") a.then_prompts.push_back(v);
  else if (f == "--control") a.control_files.push_back(v);
  else if (f == "--control-scale") a.control_scale = number(f, v);
  else if (f == "--control-image") a.control_images.push_back(v);
  else if (f == "--control-strength") a.control_strength = number(f, v);
  else if (f == "--control-start") a.control_start = number(f, v);
  else if (f == "--control-end") a.control_end = number(f, v);
  else if (f == "--reference") a.references.push_back(v);
  else if (f == "--reference-max-edge") a.reference_max_edge = int32(f, v);
  else if (f == "--tier") {
    // reference: bf16 weights; high: the INT8 ConvRot DiT (int8 x int8 -> int32 -> bf16), auto-detected per block from the
    // model's safetensors dtypes. The other tiers are CUDA-only.
    if (v != "reference" && v != "high") usage("moss-infer-hip runs --tier reference or high");
    a.tier = v;
  }
  else usage("unknown or unsupported flag " + f);
}

Args parse(const std::vector<std::string>& argv) {
  Args a;
  // Accept the CUDA CLI's `generate` / `check` subcommand prefix so the same launcher works with either binary.
  std::size_t first = 1;
  if (first < argv.size() && (argv[first] == "generate" || argv[first] == "check")) ++first;
  std::vector<std::pair<std::string, std::string>> flags;
  for (std::size_t i = first; i < argv.size(); ++i) {
    const std::string& f = argv[i];
    if (f == "-h" || f == "--help") {
      a.help = true;
      return a;
    }
    if (f == "--version") {
      a.version = true;
      return a;
    }
    if (f == "--no-metadata" || f == "--direct-io" || f == "--buffered-io" || f == "--lora-strict" ||
        f == "--quiet" || f == "--verbose" || f == "--list-devices" || f == "--vae-tiled") {
      flags.emplace_back(f, "");
      continue;
    }
    if (i + 1 >= argv.size()) usage(f + " needs a value");
    flags.emplace_back(f, argv[++i]);
  }
  // Like the CUDA CLI: read --params once, then apply every flag in command-line order, so a flag overrides the file
  // regardless of where --params appears in argv.
  for (const auto& [f, v] : flags)
    if (f == "--params") a.params = util::path_from_utf8(v);
  if (!a.params.empty()) apply_params(a, json::parse(read_file(a.params)));
  for (const auto& [f, v] : flags)
    if (f != "--params") apply_flag(a, f, v);
  // Planner and kernel-choice flags the HIP backend does not have. They are accepted (CUDA launchers can drive this
  // binary unchanged) but reported, rather than silently changing nothing.
  const auto note = [](const char* flag) {
    std::fprintf(stderr, "moss-infer-hip: note: %s has no effect on this backend\n", flag);
  };

#ifndef _WIN32
  if (a.direct_io || a.buffered_io) note("--direct-io/--buffered-io (unbuffered reads are Windows-only)");
#endif
  if (a.attention != "auto") note("--attention");
  if (a.dit_blocks != "fused") note("--dit-blocks");
  if (!a.cache_dir.empty()) note("--cache-dir");

  if (a.vram_reserve != 0) note("--vram-reserve");
  if (a.host_ram_budget != 0) note("--host-ram-budget");
  if (a.te_host_pin != "auto") note("--te-host-pin");
  if (!a.control_files.empty() || !a.control_images.empty()) note("--control");
  if (!a.references.empty()) note("--reference");

  if (!a.mask.empty() && a.init_image.empty()) usage("--mask needs --init-image.");
  // Validate here rather than when an image is loaded: a bad --resize is a usage error even if no path reaches it.
  try { pipeline::parse_resize_mode(a.resize); } catch (const std::exception&) { usage("--resize takes crop, fit or stretch"); }
  if (!a.hires.empty() && a.out_png.empty()) usage("--hires needs -o (the first pass must be decoded and upscaled).");
  if (!a.distill.empty()) note("--distill");
  if (!a.dataspace.empty()) note("--dataspace");
  if (a.noise_source != "philox") note("--noise-source");
  const bool stochastic = a.sampler == "euler_ancestral" || a.sampler == "dpmpp_2m_sde" || a.sampler == "er_sde";
  if (!stochastic && a.eta != 1) note("--eta");
  if (!stochastic && a.s_noise != 1) note("--s-noise");
  if (a.list) return a;
  if (a.model.empty() || !a.have_prompt) usage("--model and --prompt are required");
  if (a.out_png.empty() && a.out_latent.empty()) usage("at least one of -o / --latent-out is required");
  if (a.device < -1) usage("--device takes a device index, or -1 for the first usable device");
  // pipeline::validate()'s checks and messages, for the settings this program takes.
  if (tok::python_strip(a.prompt).empty()) usage("Enter a prompt.");
  if (a.height <= 0 || a.width <= 0 || a.height % 16 != 0 || a.width % 16 != 0) {
    usage("Height and width must be positive multiples of 16.");
  }
  if (a.height > kMaxSide || a.width > kMaxSide) usage("Height and width must be at most " + std::to_string(kMaxSide) + ".");
  if (std::int64_t{a.height} * a.width > kMaxPixels) {
    usage("Image size must be at most 4.2 megapixels (e.g. 2048x2048); the model is meant for 0.25 to 4 megapixels.");
  }
  if (a.steps < 1) usage("Steps and image count must be positive.");
  if (a.steps > kMaxSteps) usage("Steps must be at most " + std::to_string(kMaxSteps) + ".");
  if (!a.hires.empty()) {
    const std::size_t x = a.hires.find('x');
    if (x != std::string::npos) {
      a.hires_width = int32("--hires", a.hires.substr(0, x));
      a.hires_height = int32("--hires", a.hires.substr(x + 1));
      a.hires_scale = 0;
    } else {
      a.hires_scale = number("--hires", a.hires);
      if (!std::isfinite(a.hires_scale) || a.hires_scale <= 0)
        usage("--hires: the scale must be positive and finite.");
    }
    if (a.hires_width != 0 && (a.hires_width % 16 != 0 || a.hires_height % 16 != 0))
      usage("--hires: the target size must be positive multiples of 16.");
  }
  if (a.hires_steps < 0 || a.hires_steps > kMaxSteps)
    usage("--hires-steps must be between 0 and " + std::to_string(kMaxSteps) + ".");
  // These arrive as doubles but the sampler stores floats: a finite double above FLT_MAX would become inf here and
  // poison the latents, so reject it as a usage error rather than silently producing NaNs.
  const auto finite_f32 = [&](double v, const char* what) {
    if (!std::isfinite(v) || std::fabs(v) > static_cast<double>(std::numeric_limits<float>::max()))
      usage(std::string(what) + " must be finite and within the float range.");
  };
  finite_f32(a.cfg, "CFG");
  finite_f32(a.shift, "shift");
  finite_f32(a.slg_scale, "slg-scale");
  finite_f32(a.slg_start, "slg-start");
  finite_f32(a.slg_stop, "slg-stop");
  finite_f32(a.cfg_truncation, "cfg-truncation");
  finite_f32(a.hires_strength, "hires-strength");
  finite_f32(a.step_cache_threshold, "step-cache-threshold");
  finite_f32(a.eta, "eta");
  finite_f32(a.s_noise, "s-noise");
  if (a.cfg < 0 || a.shift <= 0) usage("CFG must be finite and nonnegative; shift must be finite and positive.");
  if (a.seed < -1 || a.seed >= kMaxSeed) usage("Seed must be -1 (random) or an integer from 0 to 2^53-1 (browser-safe range).");
  if (a.max_seq < 1 || a.max_seq > static_cast<int>(tok::kMossMaxSequenceLength)) {
    usage("Maximum text length must be between 1 and 4096.");
  }
  if (!std::isfinite(a.flow_multiplier) || a.flow_multiplier <= 0) usage("--flow-multiplier must be positive and finite.");
  if (a.eta < 0 || a.s_noise < 0) usage("--eta and --s-noise must be nonnegative.");
  if (a.cfg_truncation < 0 || a.cfg_truncation > 1) usage("--cfg-truncation must be between 0 and 1.");
  if (a.mode != "max_speed" && a.mode != "balanced" && a.mode != "min_memory")
    usage("--mode takes max_speed, balanced or min_memory.");
  if (a.step_cache != "off" && a.step_cache != "fbcache") usage("--step-cache takes off or fbcache.");
  if (a.step_cache_threshold < 0 || a.step_cache_threshold > 1)
    usage("--step-cache-threshold must be between 0 and 1.");
  if (a.te_host_pin != "auto" && a.te_host_pin != "on" && a.te_host_pin != "off")
    usage("--te-host-pin takes auto, on or off.");
  if (a.dit_blocks != "fused" && a.dit_blocks != "fused_graphs" && a.dit_blocks != "op_by_op")
    usage("--dit-blocks takes fused, fused_graphs or op_by_op.");
  if (!a.lora_placement.empty() && a.lora_placement != "default" && a.lora_placement != "merge" &&
      a.lora_placement != "side_branch")
    usage("--lora-placement takes default, merge or side_branch.");
  if (a.vram_reserve < 0) usage("--vram-reserve must be nonnegative.");
  if (a.host_ram_budget < 0) usage("--host-ram-budget must be nonnegative.");
  if (a.strength < 0 || a.strength > 1 || a.hires_strength < 0 || a.hires_strength > 1)
    usage("--strength and --hires-strength must be between 0 and 1.");
  if (a.strength != 0.75f && a.init_image.empty()) usage("--strength needs --init-image.");
  if (a.step_cache == "off" && a.step_cache_threshold != 0)
    std::fprintf(stderr, "warning: the step-cache threshold has no effect without --step-cache fbcache\n");
  if (a.cfg == 1 && a.cfg_truncation != 1)
    std::fprintf(stderr, "warning: CFG truncation has no effect without CFG (cfg 1)\n");
  // An empty window (start == stop) is allowed: the engine's half-open step test simply never enables SLG, as on CUDA.
  if (a.slg_scale < 0 || a.slg_start < 0 || a.slg_stop > 1 || a.slg_start > a.slg_stop) {
    usage("--slg-scale must be nonnegative and 0 <= --slg-start <= --slg-stop <= 1.");
  }
  if (a.direct_io && a.buffered_io) usage("--direct-io and --buffered-io contradict each other");
  return a;
}

int list_devices() {
  const std::vector<hip::DeviceInfo> devices = hip::list_devices();
  if (devices.empty()) std::printf("no HIP devices\n");
  for (const hip::DeviceInfo& d : devices) {
    std::printf("device %d: %s (%s), %.1f GiB\n", d.index, d.name.c_str(), d.arch.c_str(),
                static_cast<double>(d.total_memory) / static_cast<double>(1ull << 30));
    if (!d.unusable_reason.empty()) {
      std::printf("  unusable: %s\n", d.unusable_reason.c_str());
    } else {
      std::printf("  kernels: %s, %s\n", d.arch.c_str(), hip_block::leaf_name());
    }
  }
  return 0;
}

// <out>.<n><ext> for follow-up image n, as the CUDA CLI names them.
fs::path followup_path(const fs::path& out, std::size_t n) {
  fs::path p = out;
  p.replace_filename(util::path_utf8(out.stem()) + "." + std::to_string(n) + util::path_utf8(out.extension()));
  return p;
}

// With report_doc set, the JSON body (without the closing brace) is returned to run_main, which adds the followups.
int run(Args a, std::string* report_doc = nullptr) {
  std::string report_init;  // the init image path, when img2img actually ran
  pipeline::Image mask_image;  // kept for a hires pass at the target size
  hip::Device device(a.device);
  if (a.verbose && !a.quiet)
    std::fprintf(stderr, "hip: device %d, %s (%s); kernels: %s, %s\n", device.info().index, device.info().name.c_str(),
                 device.info().arch.c_str(), hip::build_target(), hip_block::leaf_name());
  for (const fs::path* p : {&a.dit, &a.te, &a.vae, &a.time_embedding}) {
    if (!p->empty() && !fs::is_regular_file(*p)) {
      throw std::runtime_error("moss-infer-hip: file not found: " + util::path_utf8(*p));
    }
  }
  for (const LoraSpec& l : a.loras) {
    if (!fs::is_regular_file(l.file))
      throw std::runtime_error("moss-infer-hip: file not found: " + util::path_utf8(l.file));
  }
  if (!a.loras.empty() && a.lora_placement != "side_branch") {
    std::fprintf(stderr, "warning: LoRA merge is unsupported on this backend; running as a side branch "
                         "(--lora-placement=%s)\n",
                 a.lora_placement.empty() ? "default" : a.lora_placement.c_str());
  }
  if (a.lora_strict) std::fprintf(stderr, "moss-infer-hip: note: --lora-strict is not enforced by this backend\n");

  const tok::Tokenizer tokenizer = tok::Tokenizer::load(a.model / "tokenizer" / "tokenizer.json");
  hip::GenerateRequest g;
  g.model_dir = a.model;
  g.dit_file = a.dit;
  g.te_file = a.te;
  g.vae_file = a.vae;
  g.time_embedding_file = a.time_embedding;
  for (const LoraSpec& l : a.loras) g.loras.push_back({l.file, l.strength});
  tok::PromptTokenReport cond_report, uncond_report;
  g.cond_ids = tok::encode_moss_prompt_report(tokenizer, a.prompt, static_cast<std::size_t>(a.max_seq), cond_report);
  const bool cfg = a.cfg != 1.0;
  if (cfg) {
    g.uncond_ids = tok::encode_moss_prompt_report(tokenizer, a.negative, static_cast<std::size_t>(a.max_seq), uncond_report);
  }
  for (const auto* t : {&cond_report, &uncond_report}) {
    if (t->truncated) {
      std::fprintf(stderr, "warning: %s truncated to %zu of %zu tokens (%zu dropped; --max-seq %zu)\n",
                   t == &cond_report ? "prompt" : "negative prompt", t->kept_tokens, t->total_tokens, t->dropped_tokens(),
                   t->max_length);
    }
  }

  std::uint64_t seed = 0;
  if (a.seed >= 0) {
    seed = static_cast<std::uint64_t>(a.seed);
  } else {  // as the engine: a random 32-bit seed, reported
    std::random_device rd;
    seed = std::uniform_int_distribution<std::uint64_t>(0, (std::uint64_t{1} << 32) - 1)(rd);
  }
  g.width = static_cast<std::uint32_t>(a.width);
  g.height = static_cast<std::uint32_t>(a.height);
  g.denoise_strength = static_cast<float>(a.strength);
  if (!a.init_image.empty() && (a.strength < 1.0f || !a.mask.empty())) {
    const pipeline::Image image = pipeline::load_image(a.init_image, 3);
    if (!a.size_given) {
      // As the CUDA CLI, an init image without an explicit --size sets the output size (a multiple of 16).
      g.width = static_cast<std::uint32_t>(std::max(16, static_cast<int>(image.width / 16) * 16));
      g.height = static_cast<std::uint32_t>(std::max(16, static_cast<int>(image.height / 16) * 16));
      a.width = static_cast<int>(g.width);
      a.height = static_cast<int>(g.height);
    }
    const pipeline::Image sized = pipeline::resize_to(image, static_cast<int>(g.width), static_cast<int>(g.height),
                                                      pipeline::parse_resize_mode(a.resize));
    g.init_image.assign(sized.pixels.begin(), sized.pixels.end());
    if (!a.mask.empty()) {
      mask_image = pipeline::load_image(a.mask, 1);
      if (mask_image.width != image.width || mask_image.height != image.height)
        usage("--mask must have the init image's size (" + std::to_string(image.width) + "x" +
              std::to_string(image.height) + "), not " + std::to_string(mask_image.width) + "x" +
              std::to_string(mask_image.height) + ")");
      const pipeline::Image mask_sized = pipeline::resize_to(mask_image, static_cast<int>(g.width),
                                                             static_cast<int>(g.height),
                                                             pipeline::parse_resize_mode(a.resize));
      g.latent_mask = pipeline::latent_mask(mask_sized, static_cast<int>(g.height / 16),
                                            static_cast<int>(g.width / 16));
    }
  }
  if (!a.hires.empty() && a.hires_scale > 0) {
    a.hires_width = std::max(16, static_cast<int>(std::lround(a.width * a.hires_scale / 16)) * 16);
    a.hires_height = std::max(16, static_cast<int>(std::lround(a.height * a.hires_scale / 16)) * 16);
  }
  if (!a.hires.empty() && (a.hires_width <= 0 || a.hires_height <= 0 || a.hires_width > kMaxSide ||
                           a.hires_height > kMaxSide || std::int64_t{a.hires_width} * a.hires_height > kMaxPixels))
    usage("--hires: the target size is outside the image size limit.");
  g.noise = pipeline::initial_noise(pipeline::parse_noise_layout(a.noise_layout), seed, hip::kDiTLatentChannels,
                                    a.height / 16, a.width / 16);
  const pipeline::FlowSampling flow{a.shift, a.flow_multiplier};
  const pipeline::Schedule schedule = pipeline::make_schedule(pipeline::parse_scheduler(a.scheduler), a.steps, flow);
  g.sigmas = schedule.sigmas;
  g.timesteps = schedule.timesteps;
  g.cfg = static_cast<float>(a.cfg);
  g.sampler = a.sampler;
  g.eta = static_cast<float>(a.eta);
  g.s_noise = static_cast<float>(a.s_noise);
  g.seed = seed;  // `seed` is unsigned and was already randomized above for a negative CLI seed
  g.cfg_truncation = static_cast<float>(a.cfg_truncation);
  g.memory_mode = a.mode == "min_memory" ? mi::hip::MemoryMode::kMinMemory
                  : a.mode == "balanced" ? mi::hip::MemoryMode::kBalanced
                                         : mi::hip::MemoryMode::kMaxSpeed;
  if (a.step_cache == "fbcache") g.step_cache_threshold = a.step_cache_threshold > 0 ? static_cast<float>(a.step_cache_threshold) : 0.03f;
  for (const int l : a.skip) g.uncond_skip.set(static_cast<std::size_t>(l));
  for (const int l : a.slg) g.slg.set(static_cast<std::size_t>(l));
  g.slg_scale = static_cast<float>(a.slg_scale);
  g.slg_start = static_cast<float>(a.slg_start);
  g.slg_stop = static_cast<float>(a.slg_stop);
  g.vram_budget = a.vram_budget;
  g.int8_dit = (a.tier == "high");
  g.vae_tiled = a.vae_tiled;
  g.embedding_lookup = a.embedding_lookup;
  g.embedding_store = a.embedding_store;
  g.verbose = a.verbose && !a.quiet;
  g.cancelled = [] { return g_interrupt.load(); };
  g.decode = !a.out_png.empty();
  if (!a.out_latent.empty()) {
    g.on_latents = [&](const std::vector<float>& latents) {
      hip::npy::save(a.out_latent, "<f4", {hip::kDiTLatentChannels, a.height / 16, a.width / 16}, latents.data(),
                     latents.size() * sizeof(float));
    };
  }
  if (!a.preview.empty()) {
    g.preview_every = a.preview_every;
    g.on_preview = [&](int, int, int width, int height, const std::uint8_t* rgb) {
      pipeline::write_png_rgb8(a.preview,
                               std::span<const std::uint8_t>(rgb, static_cast<std::size_t>(width) * height * 3), width,
                               height);
    };
  }
  double last = 0;
  if (!a.quiet) {
    g.progress = [&](const char* stage, int done, int total) {
      const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
      if (std::string_view(stage) == "denoise" && done > 0) {
        // Exactly the CUDA CLI's progress line: one redrawn line, no fixed-width padding.
        std::fprintf(stderr, "\rstep %d/%d  %.2f s/step ", done, total, now - last);
      } else if (done == 0 && a.verbose) {
        std::fprintf(stderr, "%s\n", stage);
      }
      last = now;
    };
  }

  if (a.direct_io || a.buffered_io) set_direct_io_env(a.direct_io);
  hip::GenerateResult r;
  // Steps scheduled for the pass that produced the final image: the hires pass when it ran, else the first pass.
  int steps_of_final_pass = a.steps;
  try {
    r = hip::generate(device, g);
    if (!a.hires.empty() && !r.cancelled && !r.rgb.empty()) {
      if (a.verbose) std::fprintf(stderr, "hires\n");
      // CUDA's hires fix: decode the first pass, Lanczos-upscale it in pixel space, VAE-encode at the target size,
      // then run a second pass from the image's latents with its own strength and schedule.
      pipeline::Image first;
      first.width = r.width;
      first.height = r.height;
      first.channels = 3;
      first.pixels = r.rgb;
      const pipeline::Image up = pipeline::resize_to(first, a.hires_width, a.hires_height,
                                                     pipeline::parse_resize_mode(a.resize));
      hip::GenerateRequest g2 = g;
      g2.width = static_cast<std::uint32_t>(a.hires_width);
      g2.height = static_cast<std::uint32_t>(a.hires_height);
      g2.noise = pipeline::initial_noise(pipeline::parse_noise_layout(a.noise_layout), seed,
                                         hip::kDiTLatentChannels, a.hires_height / 16, a.hires_width / 16);
      const int steps2 = a.hires_steps > 0 ? a.hires_steps : a.steps;
      const pipeline::Schedule sched2 = pipeline::make_schedule(pipeline::parse_scheduler(a.scheduler), steps2, flow);
      g2.sigmas = sched2.sigmas;
      g2.timesteps = sched2.timesteps;
      g2.init_image = up.pixels;
      if (!a.mask.empty()) {
        const pipeline::Image m2 = pipeline::resize_to(mask_image, a.hires_width, a.hires_height,
                                                       pipeline::parse_resize_mode(a.resize));
        g2.latent_mask = pipeline::latent_mask(m2, a.hires_height / 16, a.hires_width / 16);
      }
      g2.on_latents = nullptr;  // save the final latents below with the target shape
      g2.denoise_strength = a.hires_strength;
      hip::GenerateResult r2 = hip::generate(device, g2);
      const bool cancelled = r2.cancelled;
      r = std::move(r2);
      steps_of_final_pass = steps2;
      if (!cancelled) {
        a.width = a.hires_width;
        a.height = a.hires_height;
        if (!a.out_latent.empty())
          hip::npy::save(a.out_latent, "<f4", {hip::kDiTLatentChannels, a.hires_height / 16, a.hires_width / 16},
                         r.latents.data(), r.latents.size() * sizeof(float));
      }
      if (a.verbose) std::fprintf(stderr, "hires done\n");
    }
    if (r.img2img && !r.cancelled)
      report_init = a.init_image.empty() ? std::string("hires upscale") : util::path_utf8(a.init_image);
  } catch (const UsageError&) {
    throw;  // --mask's size check needs the image, but it is still a usage error (exit 2)
  } catch (const std::invalid_argument& e) {
    throw std::runtime_error(e.what());  // an internal check, not a usage error: the request was checked above
  }
  if (!a.quiet) std::fprintf(stderr, "\n");  // terminate the redrawn progress line before any message
  if (r.cancelled && !a.quiet)
    std::fprintf(stderr, "moss-infer-hip: cancelled after %d of %zu steps\n", r.steps_run, g.timesteps.size());
  if (!a.out_png.empty() && !r.cancelled) {
    std::vector<pipeline::PngText> text;
    if (a.metadata) {
      pipeline::GenerationMetadata m;
      m.engine_version = std::to_string(MI_VERSION_MAJOR) + "." + std::to_string(MI_VERSION_MINOR) + "." +
                         std::to_string(MI_VERSION_PATCH);
      m.tier = a.tier;
      m.models.push_back({"bundle", util::path_utf8(util::path_key(a.model).filename()), ""});
      const auto add_model = [&](const char* key, const fs::path& p) {
        if (!p.empty()) m.models.push_back({key, util::path_utf8(p.filename()), ""});
      };
      add_model("dit", a.dit);
      add_model("te", a.te);
      add_model("vae", a.vae);
      // The PNG writer reads LoRA names and strengths from `loras`, not from `models`; keep each file's strength so
      // the "Lora hashes" line and the generation record carry it, as in the CUDA CLI.
      for (const LoraSpec& l : a.loras)
        m.loras.push_back({util::path_utf8(l.file.filename()), "", l.strength});
      m.prompt = a.prompt;
      m.negative_prompt = a.negative;
      m.sampler = a.sampler;
      m.scheduler = pipeline::scheduler_name(pipeline::parse_scheduler(a.scheduler));
      m.steps = steps_of_final_pass;
      m.cfg = a.cfg;
      m.shift = a.shift;
      m.seed = seed;
      m.width = a.width;
      m.height = a.height;
      m.extra.emplace_back("noise_layout", pipeline::noise_layout_name(pipeline::parse_noise_layout(a.noise_layout)));
      if (!report_init.empty()) {
        m.extra.emplace_back("init_image", util::path_utf8(util::path_key(fs::path(report_init)).filename()));
        char strength_buf[32];
        std::snprintf(strength_buf, sizeof strength_buf, "%g",
                          a.init_image.empty() && !a.hires.empty() ? a.hires_strength : a.strength);
        m.extra.emplace_back("denoise_strength", strength_buf);
        if (!a.mask.empty())
          m.extra.emplace_back("mask", util::path_utf8(util::path_key(a.mask).filename()));
      }
      if (!a.time_embedding.empty())
        m.extra.emplace_back("time_embedding", util::path_utf8(util::path_key(a.time_embedding).filename()));
      m.extra.emplace_back("attention", g.int8_dit ? "q8_fp16" : "exact");
      m.extra.emplace_back("backend", "hip " + device.info().arch);
      text = pipeline::generation_text_chunks(m);
    }
    pipeline::write_png_rgb8(a.out_png, r.rgb, static_cast<int>(r.width), static_cast<int>(r.height), text);
    if (!a.quiet) std::fprintf(stderr, "wrote %s\n", util::path_utf8(a.out_png).c_str());
  }
  if (!a.json_report.empty() || report_doc != nullptr) {
    // The same six-significant-digit formatting and nested layout as the CUDA CLI's report, for fields this backend
    // actually knows. Fields for CUDA-only machinery (control, references, GGUF) stay null/empty.
    const auto num = [](double x) { char b[32]; std::snprintf(b, sizeof b, "%.6g", x); return std::string(b); };
    const auto str = [](const std::string& s) { return json_escape(s); };
    const auto path = [](const fs::path& p) { return json_escape(util::path_utf8(p)); };
    const auto bytes = [](const fs::path& p) -> std::uint64_t {
      std::error_code ec;
      if (p.empty()) return std::uint64_t{0};
      const std::uintmax_t n = fs::file_size(p, ec);
      return ec ? std::uint64_t{0} : static_cast<std::uint64_t>(n);
    };
    const auto list = [](const std::vector<int>& v) {
      std::string s = "[";
      for (std::size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
      return s + "]";
    };
    const std::string dit_path = a.dit.empty() ? util::path_utf8(a.model / "transformer") : util::path_utf8(a.dit);
    const std::string te_path = a.te.empty() ? util::path_utf8(a.model / "text_encoder") : util::path_utf8(a.te);
    const std::string attention = g.int8_dit ? "q8_fp16" : "exact";
    const bool lossy = a.step_cache != "off" || a.cfg_truncation != 1;
    const bool decode_ran = r.vae_decode_path != hip::GenerateResult::VaeDecodePath::kNone;
    const bool decode_tiled = decode_ran && r.vae_decode_path != hip::GenerateResult::VaeDecodePath::kFull;
    // The plan's tiling decision, before any full-decode failure fallback (which is runtime, not planned). A budget
    // that forces tiling is visible in the path the engine actually chose.
    const bool planned_tiled = a.vae_tiled || a.mode == "min_memory" ||
                               r.vae_decode_path == hip::GenerateResult::VaeDecodePath::kTiledBudget;
    const std::string file_precision = dit_file_precision(fs::path(dit_path));  // "" when the header cannot be read
    const auto precision_or_null = [&](const char* int8, const char* bf16) {
      return file_precision.empty() ? std::string("null") : str(file_precision == "int8" ? int8 : bf16);
    };
    const std::string dit_source = precision_or_null("file", "host_pinned");
    // The engine substitutes 0.03 when fbcache is requested with a 0 threshold; report the value that ran.
    const double fb_threshold = a.step_cache_threshold > 0 ? a.step_cache_threshold : 0.03;
    std::string doc = "{\n";
    doc += " \"request\": {\"model\": " + path(a.model) + ", \"prompt\": " + str(a.prompt) +
           ", \"negative_prompt\": " + str(a.negative) + ", \"height\": " + std::to_string(r.height) +
           ", \"width\": " + std::to_string(r.width) + ", \"steps\": " + std::to_string(a.steps) +
           ", \"cfg\": " + num(a.cfg) + ", \"shift\": " + num(a.shift) + ", \"seed\": " + std::to_string(seed) +
           ", \"uncond_skip_layers\": " + list(a.skip) + ", \"slg_layers\": " + list(a.slg) +
           ", \"slg_scale\": " + num(a.slg_scale) + ", \"slg_start\": " + num(a.slg_start) +
           ", \"slg_stop\": " + num(a.slg_stop) + ", \"max_sequence_length\": " + std::to_string(a.max_seq) +
           ", \"sampler\": " + str(a.sampler) + ", \"scheduler\": " + str(a.scheduler) +
           ", \"flow_multiplier\": " + num(a.flow_multiplier) + ", \"noise_layout\": " + str(a.noise_layout) +
           ", \"noise_source\": " + str(a.noise_source) + ", \"eta\": " + num(a.eta) +
           ", \"s_noise\": " + num(a.s_noise) + ", \"cfg_truncation\": " + num(a.cfg_truncation) +
           ", \"step_cache\": " + str(a.step_cache) + "},\n";
    doc += " \"seed_used\": " + std::to_string(seed) + ", \"steps_scheduled\": " + std::to_string(steps_of_final_pass) +
           ", \"steps_run\": " + std::to_string(r.steps_run) + ", \"cancelled\": " +
           std::string(r.cancelled ? "true" : "false") +
           ", \"cond_tokens\": " + std::to_string(cond_report.total_tokens) +
           ", \"uncond_tokens\": " + std::to_string(uncond_report.total_tokens) + ",\n";
    const auto token_obj = [](const tok::PromptTokenReport& t, int max_len) {
      return "{\"total\": " + std::to_string(t.total_tokens) + ", \"kept\": " + std::to_string(t.kept_tokens) +
             ", \"template\": " + std::to_string(t.template_tokens) + ", \"prompt\": " +
             std::to_string(t.prompt_tokens()) + ", \"dropped\": " + std::to_string(t.dropped_tokens()) +
             ", \"max_length\": " + std::to_string(max_len) + ", \"truncated\": " +
             (t.truncated ? "true" : "false") + "}";
    };
    doc += " \"tokens\": {\"prompt\": " + token_obj(cond_report, a.max_seq) + ", \"negative_prompt\": " +
           token_obj(uncond_report, 0) + "},\n";
    doc += " \"image\": " + (a.out_png.empty() || r.cancelled ? "null" : path(a.out_png)) + ", \"latents\": " +
           (a.out_latent.empty() ? "null" : path(a.out_latent)) + ",\n";
    doc += " \"mode\": " + str(a.mode) + ", \"img2img\": " +
           (report_init.empty() ? std::string("null")
                                : "{\"init_image\": " + str(report_init) + ", \"mask\": " + (a.mask.empty() ? std::string("null") : path(a.mask)) + ", \"denoise_strength\": " + num(!a.hires.empty() ? a.hires_strength : a.strength) +
                                      ", \"encoded\": true, \"hires\": " + (a.hires.empty() ? std::string("null") : "{\"width\": " + std::to_string(a.hires_width) + ", \"height\": " + std::to_string(a.hires_height) + ", \"strength\": " + num(a.hires_strength) + ", \"steps\": " + std::to_string(a.hires_steps > 0 ? a.hires_steps : a.steps) + ", \"upscaler\": \"lanczos\"}") + "}") +
           ", \"control\": null, \"references\": null,\n";
    doc += " \"accelerators\": {\"lossy\": " + std::string(lossy ? "true" : "false") + ", \"active\": " +
           str(lossy ? (a.step_cache == "off" ? "cfg_truncation" : "fbcache") : "off") +
           ", \"step_cache_threshold\": " + (a.step_cache == "off" ? std::string("null") : num(fb_threshold)) +
           ", \"cfg_truncated_steps\": 0, \"step_cache_calls\": 0, \"step_cache_reused\": 0, \"warnings\": []},\n";
    doc += " \"quality\": {\"tier\": " + str(a.tier) + ", \"time_embedding\": " +
           (a.time_embedding.empty() ? std::string("null") : path(a.time_embedding)) +
           ", \"config\": {\"dit_precision\": " +
           precision_or_null("int8_convrot", "bf16") + ", \"attention\": " + str(attention) +
           ", \"te_precision\": \"int8_convrot\"}, \"gpu_arch\": " + str(device.info().arch) +
           ", \"dit\": {\"path\": " + str(dit_path) + ", \"bytes\": " + std::to_string(bytes(a.dit)) +
           "}, \"te\": {\"path\": " + str(te_path) + ", \"bytes\": " + std::to_string(bytes(a.te)) + "}},\n";
    doc += " \"models\": {\"dit\": {\"source\": " + str(dit_path) + ", \"linears\": " +
           precision_or_null("int8_convrot256", "bf16") + ", \"tier\": " + str(a.tier) +
           "}, \"text_encoder\": {\"source\": " + str(te_path) + ", \"precision\": \"int8_convrot\"}"
           ", \"vae\": {\"source\": " + str(a.vae.empty() ? util::path_utf8(a.model / "vae") : util::path_utf8(a.vae)) +
           "}},\n";
    std::string lora_doc;
    for (const LoraSpec& l : a.loras) {
      if (!lora_doc.empty()) lora_doc += ", ";
      lora_doc += "{\"file\": " + path(l.file) + ", \"strength\": " + num(l.strength) +
                  ", \"placement\": \"side_branch\"}";
    }
    doc += " \"loras\": [" + lora_doc +
           "], \"lora_warnings\": [], \"lora_notes\": [], \"dit_blocks\": {\"path\": \"fused\", \"note\": \"\"},\n";
    doc += " \"plan\": {\"mode\": " + str(a.mode) + ", \"dit\": {\"residency\": " +
           str(r.dit_resident_blocks == hip::kDiTLayers ? "resident" : "streamed") +
           ", \"precision\": " + precision_or_null("int8", "bf16") +
           ", \"attention\": " + str("requested tier " + a.tier + ": " + attention) +
           ", \"resident_blocks\": " + std::to_string(r.dit_resident_blocks) +
           ", \"source\": " + dit_source +
           "}, \"vae\": {\"run\": " + (a.out_png.empty() ? "false" : "true") + ", \"tiled\": " +
           std::string(planned_tiled ? "true" : "false") +
           "}, \"explanation\": " + str(std::string("Mode ") + a.mode + ": " +
           std::to_string(r.dit_resident_blocks) + " of " + std::to_string(hip::kDiTLayers) +
           " DiT blocks resident; VAE " + vae_decode_label(r) + ". Attention " + attention +
           " is the expectation for the requested tier " + a.tier +
           "; the loaded DiT's dtype determines which kernels ran.") + "},\n";
    doc += " \"embedding_cache\": {\"hits\": " + std::to_string(r.te_cache_hits) + ", \"te_skipped\": " +
           std::string(r.te_skipped ? "true" : "false") + "},\n";
    doc += " \"decode\": {\"ran\": " + std::string(decode_ran ? "true" : "false") + ", \"tiled\": " +
           std::string(decode_tiled ? "true" : "false") +
           ", \"schedule\": " + str(vae_decode_label(r)) + ", \"planned_tiled\": " +
           std::string(planned_tiled ? "true" : "false") + "},\n";
    doc += " \"timings_s\": {\"total\": " + num(r.total_s) + ", \"load\": " +
           num(r.text_encoder_load_s + r.dit_load_s) + ", \"encode\": " + num(r.text_encoder_s) + ", \"vae_encode\": " + num(r.encode_s) +
           ", \"denoise\": " + num(r.denoise_s) + ", \"decode\": " + num(r.vae_s) +
           ", \"text_encoder_load\": " + num(r.text_encoder_load_s) + ", \"text_encoder\": " +
           num(r.text_encoder_s) + ", \"dit_load\": " + num(r.dit_load_s) + ", \"vae\": " + num(r.vae_s) +
           ", \"steps\": []},\n";
    doc += " \"memory_gib\": {\"device_peak\": " + num(r.peak_device_bytes / 1073741824.0) +
           ", \"dit_free_after_load\": " + num(r.dit_free_bytes / 1073741824.0) + "},\n";
    // The HIP engine does not expose its pinned-ring copy counters. Emit null for the four counters instead of a
    // fabricated zero; the streamed/resident split and source above are real values from GenerateResult/the file.
    doc += " \"dit_stream\": {\"streamed\": " +
           std::string(r.dit_resident_blocks == hip::kDiTLayers ? "false" : "true") +
           ", \"resident_blocks\": " + std::to_string(r.dit_resident_blocks) + ", \"source\": " +
           dit_source + ", \"bytes\": null, \"copy_s\": null, \"stall_s\": null, \"stalls\": null},\n";
    doc += " \"backend\": " + json_escape("hip " + device.info().arch);
    if (report_doc != nullptr) {
      *report_doc = std::move(doc);
    } else {
      std::ofstream out(a.json_report, std::ios::binary);
      if (!out) throw std::runtime_error("cannot write " + util::path_utf8(a.json_report));
      out << doc << "\n}\n";
    }
  }
  if (!a.quiet && !r.cancelled) {
    const std::string decode = vae_decode_label(r);
    std::fprintf(stderr, "seed %llu, %dx%d, %s tier, %s attention: %d steps, total %.2f s (load %.2f, encode %.2f, "
                         "denoise %.2f, decode %.2f), peak %.2f GiB\n",
                 static_cast<unsigned long long>(seed), r.width, r.height, a.tier.c_str(),
                 g.int8_dit ? "q8_fp16" : "exact", r.steps_run, r.total_s,
                 r.text_encoder_load_s + r.dit_load_s, r.text_encoder_s, r.denoise_s, r.vae_s,
                 static_cast<double>(r.peak_device_bytes) / static_cast<double>(1ull << 30));
    if (a.verbose) {
      std::fprintf(stderr,
                   "tokens: %zu cond, %zu uncond; mode %s; %d of %d DiT blocks resident, %.2f GiB free beside them; "
                   "VAE %s\n",
                   cond_report.total_tokens, uncond_report.total_tokens, a.mode.c_str(), r.dit_resident_blocks,
                   hip::kDiTLayers, static_cast<double>(r.dit_free_bytes) / static_cast<double>(1ull << 30),
                   decode.c_str());
      std::fprintf(stderr, "timings: text encoder load %.2f, text encoder %.2f, DiT load %.2f, denoise %.2f, VAE %.2f s\n",
                   r.text_encoder_load_s, r.text_encoder_s, r.dit_load_s, r.denoise_s, r.vae_s);
    }
  }
  return r.cancelled ? 130 : 0;
}

int run_main(const std::vector<std::string>& argv) {
  Args a;
  try {
    a = parse(argv);
  } catch (const std::invalid_argument& e) {
    if (e.what()[0] != '\0') std::fprintf(stderr, "moss-infer-hip: %s\n", e.what());
    std::fputs(kUsage, stderr);
    return 2;
  } catch (const std::exception& e) {
    // --params reads and parses a file: a missing or malformed file throws std::runtime_error, not
    // std::invalid_argument. Without this handler the exception escapes run_main() and terminates the process.
    std::fprintf(stderr, "moss-infer-hip: %s\n", e.what());
    std::fputs(kUsage, stderr);
    return 2;
  }
  if (a.help) {
    std::fputs(kUsage, stdout);
    return 0;
  }
  if (a.version) {
    std::printf("moss-infer-hip %d.%d.%d (kernels: %s)\n", MI_VERSION_MAJOR, MI_VERSION_MINOR, MI_VERSION_PATCH,
                hip::build_target());
    return 0;
  }
  const bool report = !a.json_report.empty();
  std::string main_doc;
  int result = 0;
  try {
    if (a.list) return list_devices();
    std::signal(SIGINT, on_sigint);
    const SignalGuard signal_guard;
    g_interrupt.store(false);
    // A process-local cache shared by the main prompt and its --then-prompt follow-ups: the unchanged negative
    // prompt's embedding is reused, and a request whose every sequence hits skips the encoder's load entirely.
    // The prefix carries everything the encoder's output bits depend on besides the token ids themselves.
    auto cache = std::make_shared<hip::EmbeddingCache>();
    std::string cache_prefix = util::path_utf8(a.model) + "|" + util::path_utf8(a.te);
    // Key by the effective encoder options, not the raw environment strings: "=0" and an unset variable select the
    // same numerics (and must share cache entries). Mirror generate.cpp's Engine::load() interpretation exactly.
    const char* ed = std::getenv("MI_HIP_TE_EXACT_DEQUANT");
    const char* pg = std::getenv("MI_HIP_TE_PACKED_GEMM");
    const char* dd = std::getenv("MI_HIP_TE_DEVICE_DEQUANT");
    const auto bit = [](bool on) { return std::string(on ? "1" : "0"); };
    cache_prefix += "|" + bit(ed != nullptr && std::strcmp(ed, "0") != 0) +
                    "|" + bit(pg == nullptr || std::strcmp(pg, "0") == 0) +
                    "|" + bit(dd == nullptr || std::strcmp(dd, "0") != 0);
    a.embedding_lookup = [cache, cache_prefix](const std::vector<std::int32_t>& ids,
                                               std::vector<std::uint16_t>& out) {
      return cache->find(hip::embedding_key(cache_prefix, ids), out);
    };
    a.embedding_store = [cache, cache_prefix](const std::vector<std::int32_t>& ids,
                                              const std::vector<std::uint16_t>& emb) {
      cache->insert(hip::embedding_key(cache_prefix, ids), emb);
    };
    const int first_rc = run(a, report ? &main_doc : nullptr);
    if (first_rc != 0 && first_rc != 130) {
      result = first_rc;
    } else {
      bool cancelled = first_rc == 130;
      if (!a.then_prompts.empty()) {
        std::string followups;
        for (std::size_t i = 0; i < a.then_prompts.size() && !cancelled; ++i) {
          Args b = a;
          b.prompt = a.then_prompts[i];
          b.have_prompt = true;
          b.out_png = a.out_png.empty() ? fs::path() : followup_path(a.out_png, i + 1);
          b.out_latent.clear();  // the CUDA CLI writes follow-up PNGs only
          b.then_prompts.clear();
          b.json_report.clear();
          std::string fr;
          // A failed follow-up still leaves a report for the completed prompts; record its status and stop there.
          int rc = 0;
          try {
            rc = run(b, report ? &fr : nullptr);
          } catch (const std::invalid_argument& e) {
            std::fprintf(stderr, "moss-infer-hip: %s\n", e.what());
            result = 2;
            break;
          } catch (const std::exception& e) {
            std::fprintf(stderr, "moss-infer-hip: %s\n", e.what());
            result = 1;
            break;
          }
          if (rc != 0 && rc != 130) {
            result = rc;
            break;
          }
          if (rc == 130) cancelled = true;
          if (report && rc != 130) followups += (followups.empty() ? "" : ",\n") + fr + "\n}";  // fr opens with "{"
        }
        if (report) main_doc += ",\n \"followups\": [" + followups + "]";
      }
      if (result == 0) result = cancelled ? 130 : 0;
    }
  } catch (const std::invalid_argument& e) {
    std::fprintf(stderr, "moss-infer-hip: %s\n", e.what());
    result = 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "moss-infer-hip: %s\n", e.what());
    result = 1;
  }
  // Written once, after every prompt: even a failed --then-prompt leaves the completed generations in the report.
  if (report && !main_doc.empty()) {
    std::ofstream out(a.json_report, std::ios::binary);
    if (!out) {
      std::fprintf(stderr, "moss-infer-hip: cannot write %s\n", util::path_utf8(a.json_report).c_str());
      return 1;
    }
    out << main_doc << "\n}\n";
  }
  return result;
}

}  // namespace

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

// char** argv is encoded in the process' ANSI code page on Windows, so characters outside that page (e.g. Chinese in
// --prompt) are lost. Take the UTF-16 command line and convert every argument to UTF-8, as the CUDA CLI's entry point
// does; the tokenizer and the JSON writer both expect UTF-8.
int wmain(int argc, wchar_t** argv) {
  std::vector<std::string> utf8;
  utf8.reserve(static_cast<std::size_t>(argc));
  for (int i = 0; i < argc; ++i) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, nullptr, 0, nullptr, nullptr);
    std::string s(n > 0 ? static_cast<std::size_t>(n) : 1, '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, s.data(), n, nullptr, nullptr);
    s.pop_back();  // the converted terminator
    utf8.push_back(std::move(s));
  }
  return run_main(utf8);
}
#else
int main(int argc, char** argv) { return run_main(std::vector<std::string>(argv, argv + argc)); }
#endif
