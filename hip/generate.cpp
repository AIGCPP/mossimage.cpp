// <chrono> before the HIP headers: their __noinline__ macro breaks libstdc++'s <format>, which <chrono> includes in C++20.
#include <chrono>

#include "generate.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <system_error>
#include <tuple>
#include <utility>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

#include "encoder_kernels.h"
#include "latent_preview.h"
#include "lora.h"
#include "sampler.h"
#include "safetensors.h"
#include "text_encoder.h"
#include "time_embedding.h"
#include "vae.h"
#include "vae_encoder.h"

namespace mi::hip {
namespace {

double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double gib(std::uint64_t bytes) { return static_cast<double>(bytes) / static_cast<double>(1ull << 30); }

// What the host can give to a pinned allocation: MemAvailable of /proc/meminfo on Linux (the page cache it would drop
// included), the physical memory the processes can use on Windows.
std::uint64_t host_available_bytes() {
#if defined(_WIN32)
  MEMORYSTATUSEX s{};
  s.dwLength = sizeof s;
  if (!GlobalMemoryStatusEx(&s)) return std::numeric_limits<std::uint64_t>::max();
  return s.ullAvailPhys;
#else
  std::ifstream in("/proc/meminfo");
  std::string key;
  std::uint64_t kib = 0;
  while (in >> key >> kib) {
    if (key == "MemAvailable:") return kib * 1024;
    in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
  }
  return std::numeric_limits<std::uint64_t>::max();  // unknown: not refused here
#endif
}

[[noreturn]] void fail(const std::string& what) { throw std::invalid_argument("hip generate: " + what); }

// The band height is the only tiling control. An invalid value must not turn a decode failure into a confusing planner
// exception, so warn and fall back to the default instead.
int band_tile_px() {
  constexpr int kDefault = 512;
  const char* s = std::getenv("MI_HIP_VAE_BAND_TILE_PX");
  if (s == nullptr || *s == '\0') return kDefault;
  char* end = nullptr;
  const long v = std::strtol(s, &end, 10);
  if (end != s && *end == '\0' && v >= 8 && v <= std::numeric_limits<int>::max() && v % 8 == 0)
    return static_cast<int>(v);
  std::fprintf(stderr,
               "moss-infer-hip: ignoring MI_HIP_VAE_BAND_TILE_PX=%s (want a positive multiple of 8); using %d\n", s,
               kDefault);
  return kDefault;
}

}  // namespace

bool LoadConfig::operator==(const LoadConfig& o) const {
  if (model_dir != o.model_dir || dit_file != o.dit_file || te_file != o.te_file || vae_file != o.vae_file ||
      time_embedding_file != o.time_embedding_file || vram_budget != o.vram_budget || memory_mode != o.memory_mode ||
      int8_dit != o.int8_dit || loras.size() != o.loras.size())
    return false;
  for (std::size_t i = 0; i < loras.size(); ++i) {
    if (loras[i].file != o.loras[i].file || loras[i].strength != o.loras[i].strength) return false;
  }
  return true;
}

struct Engine::State {
  Device& device;
  LoadConfig config;
  LoadHint hint;
  bool loaded = false;
  std::optional<Lora> lora;
  std::optional<VaeDecoder> vae;
  std::optional<TextEncoder> te;
  TextEncoderOptions te_options;
  bool release_te_after_run = true;
  std::optional<TimeEmbedding> time_embedding;
  std::optional<Dit> dit;
  // Load timings are charged to the first run that uses the weights, so the report keeps its historical shape.
  double te_load_s = 0, dit_load_s = 0;
  // The shape the resident weights were planned for. A later run outside it reloads, so an explicit VRAM budget and
  // streamed-block decisions stay honest instead of relying on lazy scratch growth alone.
  std::uint64_t planned_hw = 0;
  std::size_t planned_tokens = 0;
  // A run that returned early (cancel/exception) may still have work in flight on the DiT's streams.
  bool run_pending_drain = false;
  explicit State(Device& d) : device(d) {}
};

Engine::Engine(Device& device) : state_(std::make_unique<State>(device)) {
  // MI_HIP_KEEP_TE_RESIDENT keeps the encoder across runs for very short generations where its ~5 s rebuild costs
  // more than the few seconds the sampling loop saves. Freeing after each encode is the default.
  if (std::getenv("MI_HIP_KEEP_TE_RESIDENT") != nullptr) state_->release_te_after_run = false;
}
Engine::~Engine() = default;
bool Engine::loaded() const noexcept { return state_->loaded; }
const LoadConfig& Engine::config() const noexcept { return state_->config; }
Device& Engine::device() noexcept { return state_->device; }
void Engine::set_release_te_after_run(bool on) noexcept { state_->release_te_after_run = on; }

// One component's file: a single-file override, or the named component under the bundle directory.
std::filesystem::path component_path(const LoadConfig& cfg, const std::filesystem::path& file, const char* sub) {
  return file.empty() ? cfg.model_dir / sub : file;
}

LoadConfig config_from_request(const GenerateRequest& r) {
  LoadConfig c;
  c.model_dir = r.model_dir;
  c.dit_file = r.dit_file;
  c.te_file = r.te_file;
  c.vae_file = r.vae_file;
  c.time_embedding_file = r.time_embedding_file;
  c.loras = r.loras;
  c.vram_budget = r.vram_budget;
  c.memory_mode = r.memory_mode;
  c.int8_dit = r.int8_dit;
  return c;
}

LoadHint hint_from_request(const GenerateRequest& r) {
  LoadHint h;
  h.width = r.width;
  h.height = r.height;
  h.cond_tokens = r.cond_ids.size();
  h.uncond_tokens = r.uncond_ids.size();
  h.cfg = r.cfg != 1.0f;
  h.slg = r.slg.any() && r.slg_scale > 0;
  h.step_cache_threshold = r.step_cache_threshold;
  return h;
}

// The DiT's activation footprint for a given shape. Kept outside run() so load() can size the resident budget with
// the same arithmetic. FBCache charges five bf16 snapshots per row when it is enabled.
std::uint64_t activation_bytes_for(std::uint32_t width, std::uint32_t height,
                                   const std::vector<std::uint64_t>& lengths, bool int8, bool lora, int lora_rank,
                                   float step_cache_threshold) {
  constexpr std::uint64_t kBf16 = 2;
  const std::uint64_t hw = std::uint64_t{height / 16} * (width / 16);
  std::uint64_t tokens = 0, text_rows = 0, longest = 0;
  for (const std::uint64_t length : lengths) {
    tokens += hw + length;
    text_rows += length;
    longest = std::max(longest, length);
  }
  const std::uint64_t fb = step_cache_threshold > 0
                               ? 5 * hw * std::uint64_t{kDiTDim} * kBf16 * lengths.size() + 2 * sizeof(float)
                               : 0;
  return Dit::activation_bytes(tokens, lengths.size(), hw, int8, lora, lora_rank) + fb +
         longest * (kDiTTextDim + 2 * std::uint64_t{kDiTFfnDim}) * kBf16 + text_rows * kDiTDim * kBf16;
}

// The DiT's weight budget from the memory free at load time. Mirrors generate()'s original planner exactly, including
// the reserve, the rounding allowance, the explicit VRAM cap and the pinned-host check. `free` is the device memory
// left after the LoRA, the VAE and the text encoder have been constructed.
struct DitPlan {
  std::uint64_t activations, weights;
};
DitPlan plan_dit(Device& device, const LoadConfig& cfg, const LoadHint& hint, std::uint64_t lora_bytes,
                 int lora_rank, std::uint64_t vae_bytes, std::uint64_t free) {
  constexpr std::uint64_t kBf16 = 2, kMiB = std::uint64_t{1} << 20, kReserve = 512 * kMiB;
  constexpr std::uint64_t kWeightRounding = (kDiTLayers + 5) * 2 * kMiB;
  // On APUs hipMemGetInfo can report little or no free memory because pinned host buffers occupy the same shared
  // address space, yet hipMalloc can still back a bounded amount from system RAM. Allow half of the device's total
  // memory (capped at 8 GiB) rather than an unbounded 16 GiB: with the text encoder's raw int8 image no longer pinned,
  // an INT8 DiT's 42 blocks fit in that allowance, while the loader still cannot overcommit into the failed copy that
  // a 16 GiB allowance caused when the text encoder pinned ~10 GiB.
  const std::uint64_t kAllocatorSlack = std::min(std::uint64_t{8} << 30, device.info().total_memory / 2);
  constexpr std::uint64_t kHostSpare = std::uint64_t{1} << 30;
  const std::uint64_t budget_limit =
      cfg.vram_budget != 0 ? (cfg.vram_budget > lora_bytes ? cfg.vram_budget - lora_bytes : 0) : 0;
  std::vector<std::uint64_t> lengths{hint.cond_tokens};
  if (hint.cfg) lengths.push_back(hint.uncond_tokens);
  if (hint.slg) lengths.push_back(hint.cond_tokens);  // the SLG row reuses the cond tokens
  const std::uint64_t activations = activation_bytes_for(hint.width, hint.height, lengths, cfg.int8_dit,
                                                         lora_rank > 0, lora_rank, hint.step_cache_threshold);
  const std::uint64_t need = activations + kReserve;
  char msg[512];
  // A low reported free value is also the APU case where pinned host buffers leave too little room for even the DiT's
  // mandatory globals and two block slots. Apply the shared-RAM allowance there too, not only when `need` exceeds the
  // reported free, so a full-size prompt with LoRA does not fail the minimum-weight check before loading.
  if (cfg.vram_budget == 0 && (need > free || free - need < Dit::minimum_weight_bytes())) free = need + kAllocatorSlack;
  if (need > free) {
    std::snprintf(msg, sizeof msg,
                  "the DiT at %ux%u needs %.2f GiB of device memory beside its weights (activations %.2f GiB, reserve "
                  "%.2f GiB); %s has %.2f GiB free",
                  hint.width, hint.height, gib(need), gib(activations), gib(kReserve), device.info().name.c_str(), gib(free));
    throw std::runtime_error(msg);
  }
  std::uint64_t room = free - need;
  if (budget_limit != 0) {
    if (budget_limit <= vae_bytes + need) {
      std::snprintf(msg, sizeof msg,
                    "a VRAM budget of %.2f GiB leaves nothing for the DiT's weights: the VAE's weights take %.2f GiB "
                    "and the DiT at %ux%u needs %.2f GiB beside them",
                    gib(cfg.vram_budget), gib(vae_bytes), hint.width, hint.height, gib(need));
      throw std::runtime_error(msg);
    }
    room = std::min(room, budget_limit - vae_bytes - need);
  }
  std::uint64_t weights = room > kWeightRounding ? room - kWeightRounding : 0;
  if (weights < Dit::minimum_weight_bytes()) {
    std::snprintf(msg, sizeof msg,
                  "the memory left for the DiT's weights (%.2f GiB) is below the %.2f GiB they need at %ux%u",
                  gib(weights), gib(Dit::minimum_weight_bytes()), hint.width, hint.height);
    throw std::runtime_error(msg);
  }
  if (cfg.memory_mode == MemoryMode::kMinMemory) weights = Dit::minimum_weight_bytes();
  // Decide the real dtype from the file, not the requested tier; cache the probe per (path, device, file stamp) so a
  // hot-swapped weight file cannot keep the previous file's dtype.
  const bool actual_int8 = [&] {
    static std::mutex mutex;
    static std::map<std::tuple<std::filesystem::path, int, std::uintmax_t, std::filesystem::file_time_type>, bool> cache;
    const std::filesystem::path path = component_path(cfg, cfg.dit_file, "transformer");
    const auto stamp = [&] {
      std::error_code ec;
      const std::uintmax_t size = std::filesystem::file_size(path, ec);
      const auto mtime = std::filesystem::last_write_time(path, ec);
      if (ec) return std::make_pair(std::uintmax_t(-1), std::filesystem::file_time_type{});
      return std::make_pair(size, mtime);
    }();
    const auto key = std::make_tuple(path, device.info().index, stamp.first, stamp.second);
    std::lock_guard<std::mutex> lock(mutex);
    if (const auto it = cache.find(key); it != cache.end()) return it->second;
    try {
      const st::Index probe(path);
      // True only when every block is INT8. A mixed file must use the larger bf16 block size for budgeting, otherwise
      // later bf16 resident blocks can exceed the room reserved for them.
      bool value = true;
      for (int l = 0; l < kDiTLayers && value; ++l) {
        const std::string qkv = "layers." + std::to_string(l) + ".proj.qkv.weight";
        const std::string q = "layers." + std::to_string(l) + ".proj.q.weight";
        value = probe.has(qkv) ? probe.at(qkv).dtype == "I8" : probe.at(q).dtype == "I8";
      }
      return cache.emplace(key, value).first->second;
    } catch (...) {
      return cfg.int8_dit;
    }
  }();
  // An INT8 ConvRot block is about half a packed bf16 block; budget with the file's real size so most blocks stay
  // resident instead of being streamed from the safetensors file on every step.
  const int resident = Dit::resident_blocks_for(weights, actual_int8 ? Dit::int8_block_bytes() : Dit::block_bytes());
  const std::uint64_t pinned =
      actual_int8 ? kFileRingBytes + Dit::block_bytes()
                  : std::uint64_t(kDiTLayers - resident + (resident > 0 ? 1 : 0)) * Dit::block_bytes();
  if (const std::uint64_t available = host_available_bytes(); pinned + kHostSpare > available) {
    std::snprintf(msg, sizeof msg,
                  "the DiT keeps %d of %d blocks on the device; loading it pins %.2f GiB of host memory and leaves 1 "
                  "GiB, this machine has %.2f GiB available",
                  resident, kDiTLayers, gib(pinned), gib(available));
    throw std::runtime_error(msg);
  }
  return DitPlan{activations, weights};
}

LoadInfo Engine::load(const LoadConfig& cfg, const LoadHint& hint) {
  State& s = *state_;
  LoadInfo info;
  if (s.loaded && s.config == cfg) {
    info.reused = true;
    const std::uint64_t vae = s.vae ? s.vae->weight_bytes() : 0;
    const std::uint64_t lora = s.lora ? static_cast<std::uint64_t>(s.lora->device_bytes()) : 0;
    info.device_bytes = (s.dit ? s.dit->weight_bytes() : 0) + vae + lora;
    info.host_bytes = s.dit ? s.dit->host_weight_bytes() : 0;
    info.resident_blocks = s.dit ? s.dit->resident_blocks() : 0;
    info.note = "weights already resident";
    return info;
  }
  const double t_start = now_s();
  // The old DiT destructor syncs streams created on the worker's device, so make it current before tearing it down.
  s.device.make_current();
  // Clear every slot up front. A failed load then leaves no partial state that a retry could mistake for loaded
  // weights (a stale LoRA or step embedder would otherwise change pixels).
  s.dit.reset();
  s.te.reset();
  s.vae.reset();
  s.lora.reset();
  s.time_embedding.reset();
  s.loaded = false;
  s.te_load_s = s.dit_load_s = 0;
  s.run_pending_drain = false;
  s.planned_hw = std::uint64_t{hint.height / 16} * (hint.width / 16);
  s.planned_tokens = std::max(hint.cond_tokens, hint.uncond_tokens);
  s.config = cfg;
  s.hint = hint;

  // The same construction order as the one-shot pipeline: LoRA, VAE, text encoder, step embedder, DiT.
  if (!cfg.loras.empty()) {
    std::vector<Lora::Spec> specs;
    specs.reserve(cfg.loras.size());
    for (const GenerateRequest::LoraSpec& l : cfg.loras) specs.push_back({l.file, l.strength});
    s.lora.emplace(specs, kDiTLayers);
  }
  const std::uint64_t lora_bytes = s.lora ? static_cast<std::uint64_t>(s.lora->device_bytes()) : 0;
  if (cfg.vram_budget != 0 && lora_bytes >= cfg.vram_budget)
    fail("the LoRA's device weights (" + std::to_string(lora_bytes) + " bytes) leave nothing under the VRAM budget");

  s.vae.emplace(s.device, component_path(cfg, cfg.vae_file, "vae/diffusion_pytorch_model.safetensors"));
  s.vae->set_profile(std::getenv("MI_HIP_VAE_PROFILE") != nullptr);
  // With no explicit VRAM budget the DiT planner already assumes hipMalloc can use system shared memory when
  // hipMemGetInfo reports little free. The decode must apply the same rule: the resident DiT still holds its weights
  // while the VAE runs, so the reported free bytes can be 0 even though the allocations succeed.
  s.vae->set_ignore_free_memory(cfg.vram_budget == 0);
  const std::uint64_t vae_bytes = s.vae->weight_bytes();

  {
    double t0 = now_s();
    const char* ed = std::getenv("MI_HIP_TE_EXACT_DEQUANT");
    s.te_options.exact_dequant = ed != nullptr && std::strcmp(ed, "0") != 0;
    const char* pg = std::getenv("MI_HIP_TE_PACKED_GEMM");
    s.te_options.tiled_gemm = pg == nullptr || std::strcmp(pg, "0") == 0;
    s.te_options.packed = pg != nullptr && std::strcmp(pg, "0") != 0;
    const char* dd = std::getenv("MI_HIP_TE_DEVICE_DEQUANT");
    s.te_options.device_dequant = dd == nullptr || std::strcmp(dd, "0") != 0;
    s.te.emplace(s.device, component_path(cfg, cfg.te_file, "text_encoder"), s.te_options);
    s.te_load_s = now_s() - t0;
    info.te_seconds = s.te_load_s;
  }

  if (!cfg.time_embedding_file.empty()) s.time_embedding.emplace(load_time_embedding(cfg.time_embedding_file));

  double t0 = now_s();
  const DitPlan p = plan_dit(s.device, cfg, hint, lora_bytes, s.lora ? s.lora->max_rank() : 0, vae_bytes,
                             s.device.free_memory());
  DitOptions options;
  options.device_budget = p.weights;
  options.lora = s.lora ? &*s.lora : nullptr;
  options.step_cache_threshold = hint.step_cache_threshold;
  options.time_embedding = s.time_embedding ? &*s.time_embedding : nullptr;
  s.dit.emplace(s.device, component_path(cfg, cfg.dit_file, "transformer"), options);
  s.dit_load_s = now_s() - t0;
  info.dit_seconds = s.dit_load_s;
  info.resident_blocks = s.dit->resident_blocks();
  info.device_bytes = s.dit->weight_bytes() + vae_bytes + lora_bytes;
  info.host_bytes = s.dit->host_weight_bytes();
  info.seconds = now_s() - t_start;
  s.loaded = true;
  return info;
}

ReleaseInfo Engine::release(bool keep_host_copy) {
  State& s = *state_;
  ReleaseInfo info;
  const double t_start = now_s();
  s.device.make_current();
  // A failed load can leave partial weights engaged even though loaded is false; release still frees them so the
  // response's vram_released_bytes is honest.
  const bool had = s.loaded || s.dit || s.te || s.vae || s.lora || s.time_embedding;
  const std::uint64_t before = s.device.free_memory();
  // The DiT destructor drains both of its streams before freeing the pinned ring that its copies read.
  s.dit.reset();
  s.te.reset();
  s.vae.reset();
  s.lora.reset();
  s.time_embedding.reset();
  s.device.synchronize();
  const std::uint64_t after = s.device.free_memory();
  info.had_weights = had;
  info.vram_released_bytes = after > before ? after - before : 0;
  info.seconds = now_s() - t_start;
  s.loaded = false;
  // HIP has no in-memory DiT copy path: the files are read straight into the upload staging. The page cache still
  // holds them, so a later load is warm, but no explicit host copy is kept and nothing is reported as one.
  (void)keep_host_copy;
  info.note = "HIP keeps no DiT host copy; the weight files remain in the OS page cache";
  return info;
}

GenerateResult Engine::run(const GenerateRequest& r) {
  State& state = *state_;
  Device& device = state.device;
  device.make_current();
  const double t_start = now_s();
  const std::uint64_t total_mem = device.info().total_memory;
  GenerateResult out;
  const auto sample_peak = [&] {
    const std::uint64_t free = device.free_memory();
    out.peak_device_bytes = std::max(out.peak_device_bytes, total_mem > free ? total_mem - free : 0);
  };
  if (r.width == 0 || r.height == 0 || r.width % 16 != 0 || r.height % 16 != 0) fail("width and height must be multiples of 16");
  const std::uint32_t lh = r.height / 16, lw = r.width / 16;
  if (r.noise.size() != std::size_t{kDiTLatentChannels} * lh * lw) fail("noise must be [128, height / 16, width / 16]");
  if (r.timesteps.empty() || r.sigmas.size() != r.timesteps.size() + 1) fail("sigmas must have one more entry than timesteps");
  if (r.cond_ids.empty()) fail("the prompt has no tokens");
  const bool cfg = r.cfg != 1.0f;
  if (cfg && r.uncond_ids.empty()) fail("the negative prompt has no tokens");
  const bool slg_enabled = r.slg.any() && r.slg_scale > 0;
  // CUDA accepts an empty window (start == stop) as effectively off; keep that parity. The step condition below
  // uses a half-open interval, so an empty window simply never enables the SLG row.
  if (slg_enabled && !(r.slg_start >= 0 && r.slg_start <= r.slg_stop && r.slg_stop <= 1)) {
    fail("SLG needs 0 <= slg_start <= slg_stop <= 1");
  }
  const bool explicit_tile = std::getenv("MI_HIP_VAE_BAND_TILE_PX") != nullptr;
  const auto report = [&](const char* stage, int done, int total) {
    if (r.progress) r.progress(stage, done, total);
  };

  // Load on demand: a server can preload, but a one-shot caller or a run after release still works unchanged. load()
  // is a no-op when the config is unchanged and the weights are already resident. Only a load performed by this run
  // is charged to its report; a preload's time belongs to the preload's report.
  double own_te_load_s = 0, own_dit_load_s = 0;
  const LoadConfig load_cfg = config_from_request(r);
  LoadHint hint = hint_from_request(r);
  const std::uint64_t run_hw = std::uint64_t{r.height / 16} * (r.width / 16);
  const std::size_t tokens = std::max(r.cond_ids.size(), r.uncond_ids.size());
  // A shape or prompt larger than the one the resident budget was planned for can leave too little room for its
  // activations. Reload with the larger plan rather than relying on lazy scratch growth under a hard VRAM budget.
  const bool out_of_shape = state.loaded && (run_hw > state.planned_hw || tokens > state.planned_tokens);
  if (!state.loaded || state.config != load_cfg || out_of_shape) {
    if (out_of_shape) {
      hint.cond_tokens = std::max(hint.cond_tokens, state.planned_tokens);
      hint.uncond_tokens = std::max(hint.uncond_tokens, state.planned_tokens);
      // load()'s identity check covers the weights, not the plan. Clear the loaded flag so the new shape's budget is
      // actually recomputed instead of being reported as a no-op reuse.
      state.loaded = false;
    }
    load(load_cfg, hint);
    own_te_load_s = state.te_load_s;
    own_dit_load_s = state.dit_load_s;
  }
  state.run_pending_drain = true;

  out.width = r.width;
  out.height = r.height;
  // A component may be a single safetensors file (--dit/--te/--vae) instead of the bundle's directory.
  const auto component = [&](const std::filesystem::path& file, const char* sub) {
    return file.empty() ? r.model_dir / sub : file;
  };

  // The weights are owned by the resident state, not by this run.
  std::optional<Lora>& lora = state.lora;
  std::optional<VaeDecoder>& vae = state.vae;
  const std::uint64_t lora_bytes = lora ? static_cast<std::uint64_t>(lora->device_bytes()) : 0;
  const std::uint64_t budget_limit =
      r.vram_budget != 0 ? (r.vram_budget > lora_bytes ? r.vram_budget - lora_bytes : 0) : 0;

  // A full decode that fails is retried in tiles. With a resident DiT the decode no longer runs after its destruction,
  // so the exact band decoder is the fallback when the full frame does not fit the memory left at decode time.
  bool force_tiled = r.memory_mode == MemoryMode::kMinMemory;
  if (r.decode && vae) {
    // An explicit budget is a hard limit on the decode as well. If the full decode does not fit, use the exact band
    // decoder; refuse before the text encoder and the sampling steps only when even that does not fit.
    if (budget_limit != 0 && vae->weight_bytes() + vae->workspace_bytes(lh, lw) > budget_limit) {
      std::uint64_t tiled_bytes = 0;
      try {
        const std::uint64_t budget = budget_limit > vae->weight_bytes() ? budget_limit - vae->weight_bytes() : 0;
        tiled_bytes = explicit_tile
                          ? VaeDecoder::plan_tiled_min_memory(vae->base_channels(), lh, lw, band_tile_px()).workspace_bytes
                          : VaeDecoder::plan_tiled(vae->base_channels(), lh, lw, budget).workspace_bytes;
      } catch (const std::exception& e) {
        std::fprintf(stderr, "moss-infer-hip: no tiled VAE schedule: %s\n", e.what());
      }
      if (tiled_bytes != 0 && vae->weight_bytes() + tiled_bytes <= budget_limit) {
        std::fprintf(stderr, "moss-infer-hip: full VAE decode exceeds the VRAM budget; using the exact band decoder\n");
        force_tiled = true;
      } else {
        char msg[512];
        if (tiled_bytes != 0)
          std::snprintf(msg, sizeof msg,
                        "the VAE decode at %ux%u does not fit a VRAM budget of %.2f GiB: the weights take %.2f GiB, a "
                        "full decode %.2f GiB and the smallest band-tiled decode %.2f GiB",
                        r.width, r.height, gib(r.vram_budget), gib(vae->weight_bytes()),
                        gib(vae->workspace_bytes(lh, lw)), gib(tiled_bytes));
        else
          std::snprintf(msg, sizeof msg,
                        "the VAE decode at %ux%u does not fit a VRAM budget of %.2f GiB: the weights take %.2f GiB, a "
                        "full decode %.2f GiB, and no band-tiled schedule was found",
                        r.width, r.height, gib(r.vram_budget), gib(vae->weight_bytes()),
                        gib(vae->workspace_bytes(lh, lw)));
        throw std::runtime_error(msg);
      }
    }
  }

  const std::uint64_t hw = std::uint64_t{lh} * lw;
  constexpr std::uint64_t kActivationMargin = 64 * (std::uint64_t{1} << 20);
  // img2img's encoder is needed only when an init image is actually used; it is constructed per run and released
  // before the sampling loop. The decoder and the text encoder are owned by the resident state. The encoder's weights
  // and encode workspace share the decoder's hard VRAM budget; refuse before the text encoder if they do not fit.
  std::optional<VaeEncoder> encoder;
  if (!r.init_image.empty() && (r.denoise_strength < 1.0f || !r.latent_mask.empty())) {
    const std::size_t need = static_cast<std::size_t>(r.width) * r.height * 3;
    if (r.init_image.size() != need) fail("the init image must be [height, width, 3]");
    const std::uint64_t dec_bytes = vae ? vae->weight_bytes() : 0;
    const std::uint64_t enc_ws = VaeEncoder::workspace_bytes(static_cast<int>(r.height), static_cast<int>(r.width));
    if (budget_limit != 0 && dec_bytes + enc_ws > budget_limit) {
      char msg[512];
      std::snprintf(msg, sizeof msg,
                    "the VAE encode at %ux%u does not fit a VRAM budget of %.2f GiB: the decoder's weights take %.2f GiB "
                    "and the encoder's workspace %.2f GiB",
                    r.width, r.height, gib(r.vram_budget), gib(dec_bytes), gib(enc_ws));
      throw std::runtime_error(msg);
    }
    encoder.emplace(device, component(r.vae_file, "vae/diffusion_pytorch_model.safetensors"));
    encoder->set_ignore_free_memory(load_cfg.vram_budget == 0);
    // The encoder's weight size is known only after construction; include it in the same hard limit.
    const std::uint64_t vae_bytes = dec_bytes + encoder->weight_bytes();
    if (budget_limit != 0 && vae_bytes + enc_ws > budget_limit) {
      char msg[512];
      std::snprintf(msg, sizeof msg,
                    "the VAE encode at %ux%u does not fit a VRAM budget of %.2f GiB: the decoder's weights take %.2f GiB, "
                    "the encoder's weights %.2f GiB and its workspace %.2f GiB",
                    r.width, r.height, gib(r.vram_budget), gib(dec_bytes), gib(encoder->weight_bytes()), gib(enc_ws));
      throw std::runtime_error(msg);
    }
    out.img2img = true;
  }
  char budget[64];
  if (r.vram_budget != 0) {
    std::snprintf(budget, sizeof budget, "a VRAM budget of %.2f GiB", gib(r.vram_budget));
  } else {
    std::snprintf(budget, sizeof budget, "the automatic budget");
  }
  // The weights' budget was planned at load time. Re-evaluate the activations here with the DiT's real INT8 layout:
  // --tier is only a request, and --dit can override it.
  const auto activation_bytes = [&](const std::vector<std::uint64_t>& lengths, bool int8) {
    return activation_bytes_for(r.width, r.height, lengths, int8, lora.has_value(),
                                lora.has_value() ? lora->max_rank() : 0, r.step_cache_threshold);
  };

  // Text encoder: the weights stay resident; only the encode's own streams and staging are per run.
  std::vector<std::vector<std::uint16_t>> embeds;
  {
    double t0 = now_s();
    report("text encoder load", 0, 1);
    std::vector<std::vector<std::int32_t>> sequences{r.cond_ids};
    if (cfg) sequences.push_back(r.uncond_ids);
    embeds.resize(sequences.size());
    std::vector<std::size_t> missing;
    for (std::size_t i = 0; i < sequences.size(); ++i) {
      // A callback is free to return a stale/partial vector; only an exact [tokens, kDiTTextDim] size is a usable hit.
      const bool hit = r.embedding_lookup && r.embedding_lookup(sequences[i], embeds[i]) &&
                       embeds[i].size() == sequences[i].size() * static_cast<std::size_t>(kDiTTextDim);
      if (hit)
        ++out.te_cache_hits;
      else
        missing.push_back(i);
    }
    out.te_skipped = missing.empty();
    if (!missing.empty() && !state.te) {
      // A previous run freed the encoder (the default after each encode). Rebuild it with the same options so an
      // Engine reused for another generation stays correct.
      const double t0 = now_s();
      state.te.emplace(device, component_path(state.config, state.config.te_file, "text_encoder"), state.te_options);
      own_te_load_s = now_s() - t0;
    }
    if (!missing.empty()) {
      report("text encoder load", 1, 1);
      t0 = now_s();
      report("text encoder", 0, 1);
      std::vector<std::vector<std::int32_t>> pending;
      pending.reserve(missing.size());
      for (std::size_t i : missing) pending.push_back(sequences[i]);
      auto encoded = state.te->encode(pending);
      for (std::size_t k = 0; k < missing.size(); ++k) {
        embeds[missing[k]] = std::move(encoded[k]);
        if (r.embedding_store) r.embedding_store(sequences[missing[k]], embeds[missing[k]]);
      }
      out.text_encoder_s = now_s() - t0;
      out.text_encoder_load_s = own_te_load_s;  // 0 when the weights were already resident
      report("text encoder", 1, 1);
      if (state.release_te_after_run) {
        // Drop the TE's device weight buffers and streams before the sampling loop; on APUs that back device
        // allocations from shared RAM they would otherwise compete with the DiT's weights and activations. A 50-step
        // run saves far more than the ~5 s a later prompt spends rebuilding the encoder.
        state.te.reset();
        device.synchronize();
      }
    } else {
      // Every sequence came from the cache: the encoder's weights were never loaded, so both stages take no time.
      // Keep the same pair of progress notifications as a real encode (0 then 1 for each stage).
      report("text encoder load", 1, 1);
      report("text encoder", 0, 1);
      report("text encoder", 1, 1);
    }
  }
  if (r.cancelled && r.cancelled()) {
    out.cancelled = true;
    out.total_s = now_s() - t_start;
    return out;
  }

  // img2img: encode the image to the DiT latent grid, then release the encoder weights before the DiT loads.
  std::vector<float> z0;
  if (encoder) {
    const double t0 = now_s();
    report("encode", 0, 1);
    z0 = encoder->encode(r.init_image.data(), static_cast<int>(r.height), static_cast<int>(r.width));
    out.encode_s = now_s() - t0;
    encoder.reset();
    device.synchronize();
    report("encode", 1, 1);
  }

  // The replacement step embedder and the DiT are owned by the resident state; the DiT holds the step embedder's
  // pointer, so there is nothing to pass here.

  // DiT: resident, the text refiner once per prompt, then the steps.
  {
    std::vector<std::uint64_t> lengths;
    for (const auto& e : embeds) lengths.push_back(e.size() / kDiTTextDim);
    if (slg_enabled) lengths.push_back(embeds[0].size() / kDiTTextDim);  // the SLG row's third activation set
    // A new generation must not inherit the previous run's First-Block Cache snapshots or streaming event state.
    state.dit->set_step_cache_threshold(r.step_cache_threshold);
    state.dit->begin_run(state.run_pending_drain);
    Dit& dit = *state.dit;
    out.dit_load_s = own_dit_load_s;  // 0 when the weights were already resident
    out.dit_resident_blocks = dit.resident_blocks();
    // What is left must hold the activations; the reserve absorbs the runtime's own allocations and the rounding.
    out.dit_free_bytes = device.free_memory();
    // Re-evaluate with the loaded model's real activation mode: --tier high/reference is only a request, a
    // single-file --dit override can load INT8 tensors even when the tier says reference.
    const std::uint64_t activations = activation_bytes(lengths, dit.uses_int8());
    if (out.dit_free_bytes < activations + kActivationMargin) {
      char msg[512];
      std::snprintf(msg, sizeof msg,
                    "the DiT's weights take %.2f GiB of device memory (%s); beside them its activations at %ux%u need "
                    "%.2f GiB, %s reports %.2f GiB free",
                    gib(dit.weight_bytes()), budget, r.width, r.height, gib(activations + kActivationMargin),
                    device.info().name.c_str(), gib(out.dit_free_bytes));
      // With an explicit budget this is a real limit. With the automatic budget the report can be zero long before
      // shared memory is exhausted, so continue and let an actual hipMalloc failure report the real limit.
      if (r.vram_budget != 0) throw std::runtime_error(msg);
    }
    std::vector<DeviceBuffer> texts;
    texts.reserve(embeds.size());  // the rows point into it
    std::vector<Dit::Row> rows;
    for (std::size_t i = 0; i < embeds.size(); ++i) {
      const auto length = static_cast<std::uint32_t>(embeds[i].size() / kDiTTextDim);
      texts.push_back(dit.encode_text(embeds[i], length));
      rows.push_back({&texts.back(), length, i == 0 ? SkipSet{} : r.uncond_skip});
    }
    const std::vector<Dit::Row> cond_rows = {rows[0]};  // CFG truncation drops the uncond row in later steps
    // The SLG row reads the cond prompt's text with the listed blocks skipped; it exists only inside the window.
    const Dit::Row slg_row{rows[0].text, rows[0].length, r.slg};
    sample_peak();
    if (r.cancelled && r.cancelled()) {
      out.cancelled = true;
      out.total_s = now_s() - t_start;
      return out;
    }

    double t0 = now_s();
    // img2img drops the first `skip` steps and mixes the encoded image into the noise at the pass' first sigma,
    // exactly as the CUDA engine's strength_pass and flow_noise_scaling do.
    std::vector<float> sigmas = r.sigmas, timesteps = r.timesteps;
    int skip = 0;
    if (out.img2img) {
      const double nsteps = static_cast<double>(r.timesteps.size());
      skip = static_cast<int>(std::max(nsteps - std::min(nsteps * r.denoise_strength, nsteps), 0.0));
    }
    std::vector<float> latents = r.noise;
    if (skip >= static_cast<int>(timesteps.size())) {
      latents = z0;  // strength 0: the VAE round trip, no DiT steps
      sigmas.assign(1, 0.0f);
      timesteps.clear();
    } else {
      if (skip > 0) {
        sigmas.erase(sigmas.begin(), sigmas.begin() + skip);
        timesteps.erase(timesteps.begin(), timesteps.begin() + skip);
      }
      if (!z0.empty()) {
        const float sigma0 = sigmas.front(), keep = 1.0f - sigma0;
        for (std::size_t i = 0; i < latents.size(); ++i) latents[i] = sigma0 * latents[i] + keep * z0[i];
      }
    }
    const int steps = static_cast<int>(timesteps.size());
    const std::size_t n = latents.size();
    const hipStream_t st = dit.stream();
    const sampler::Kind sk = sampler::parse(r.sampler);
    const bool denoised = sampler::uses_denoised(sk);
    const int per = sampler::coefficients_per_step(sk);
    const std::vector<float> coef = sampler::coefficients(sk, sigmas, r.eta, st);
    const auto bytes = n * sizeof(float);
    DeviceBuffer lat_dev(bytes), pred_dev(bytes), old_dev(bytes), vc_dev(bytes), vu_dev(bytes), vs_dev(bytes), den2_dev(bytes),
                  tmp1(bytes), tmp2(bytes), noise_dev(bytes), dd_dev(bytes), olddd_dev(bytes);
    lat_dev.upload(latents.data(), bytes);
    float* cur = pred_dev.as<float>();
    float* prev = old_dev.as<float>();
    float* dd = dd_dev.as<float>();
    float* old_dd = olddd_dev.as<float>();
    // Inpainting keeps the init image's trajectory in the masked region at every step, with the seed's original noise.
    const bool inpaint = !r.latent_mask.empty() && !z0.empty();
    DeviceBuffer z0_dev, mask_dev, inpaint_noise_dev;
    std::size_t mask_plane = 0;
    if (inpaint) {
      mask_plane = r.latent_mask.size();
      if (mask_plane != static_cast<std::size_t>(lh) * lw) fail("the inpaint mask must have the latent grid's size");
      z0_dev = DeviceBuffer(bytes);
      z0_dev.upload(z0.data(), bytes);
      mask_dev = DeviceBuffer(mask_plane * sizeof(float));
      mask_dev.upload(r.latent_mask.data(), mask_plane * sizeof(float));
      inpaint_noise_dev = DeviceBuffer(bytes);
      inpaint_noise_dev.upload(r.noise.data(), bytes);
    }
    std::mt19937_64 rng(r.seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    // One pinned host buffer and one event for the whole run. DeviceBuffer::upload() would synchronize every device
    // stream before and after each stochastic step; the event only waits for the previous copy to finish reading this
    // buffer, and the copy itself stays ordered on the sampling stream.
    hip::HostBuffer noise_host(bytes);
    hip::Event noise_done;
    bool noise_pending = false;
    const auto draw_noise = [&] {
      if (noise_pending) noise_done.synchronize();
      float* p = noise_host.as<float>();
      for (std::size_t i = 0; i < n; ++i) p[i] = normal(rng);
      copy_async(noise_dev.data(), noise_host.data(), bytes, st);
      noise_done.record(st);
      noise_pending = true;
    };
    // The DiT head emits bf16 velocities; convert and combine them into the sampler's prediction buffer. `slg_index`
    // is the head's row index of the optional SLG row (-1 when absent), matching CUDA's guide_prediction().
    const auto combine = [&](const DeviceBuffer& head, bool guided, int slg_index, float sigma, float* out,
                             const float* model_input = nullptr) {
      const float* xi = model_input != nullptr ? model_input : lat_dev.as<float>();
      const auto* bits = reinterpret_cast<const std::uint16_t*>(head.data());
      sampler::bf16_to_float(bits, vc_dev.as<float>(), n, kDiTLatentChannels, static_cast<int>(hw), st);
      if (denoised) {
        if (guided && cfg) {
          sampler::bf16_to_float(bits + n, vu_dev.as<float>(), n, kDiTLatentChannels, static_cast<int>(hw), st);
          sampler::cfg_denoised(xi, vc_dev.as<float>(), vu_dev.as<float>(), sigma, r.cfg, out, n, st);
        } else {
          sampler::velocity_to_denoised(xi, vc_dev.as<float>(), sigma, out, n, st);
        }
        if (slg_index >= 0) {
          sampler::bf16_to_float(bits + slg_index * n, vs_dev.as<float>(), n, kDiTLatentChannels, static_cast<int>(hw),
                                 st);
          sampler::slg_denoised(xi, vc_dev.as<float>(), vs_dev.as<float>(), sigma, r.slg_scale, out, n, st);
        }
      } else {
        const bool two_rows = guided && cfg;
        sampler::bf16_velocity(bits, two_rows ? bits + n : bits, two_rows ? r.cfg : 0.0f, out, n, kDiTLatentChannels,
                               static_cast<int>(hw), st);
        if (slg_index >= 0) {
          sampler::bf16_to_float(bits + slg_index * n, vs_dev.as<float>(), n, kDiTLatentChannels, static_cast<int>(hw),
                                 st);
          // CUDA's guide_prediction() starts SLG from v_skip when there is no CFG row, and from the CFG prediction
          // otherwise. Without this copy cfg=1 + SLG would start from the cond row instead.
          if (!two_rows) sampler::copy_float(vs_dev.as<float>(), out, n, st);
          sampler::slg_velocity(out, vc_dev.as<float>(), vs_dev.as<float>(), r.slg_scale, n, st);
        }
      }
    };
    // Latent preview is opt-in: its buffers and the per-step copy of the previous latents exist only when the caller
    // asked for a preview, so the default path keeps its exact kernel sequence and memory footprint.
    const int preview_every = std::max(1, r.preview_every);  // the CUDA engine clamps, rather than rejecting, small values
    const bool preview_on = r.on_preview != nullptr;
    const std::size_t preview_bytes = static_cast<std::size_t>(r.width) * r.height * 3;
    DeviceBuffer prev_lat_dev, x0_dev, preview_rgb_dev, preview_ws;
    std::vector<std::uint8_t> preview_host;
    if (preview_on) {
      prev_lat_dev = DeviceBuffer(bytes);
      x0_dev = DeviceBuffer(bytes);
      preview_rgb_dev = DeviceBuffer(preview_bytes);
      preview_ws = DeviceBuffer(latent_preview::workspace_bytes(static_cast<int>(lh), static_cast<int>(lw)));
      preview_host.resize(preview_bytes);
      check(hipMemcpyAsync(prev_lat_dev.data(), lat_dev.data(), bytes, hipMemcpyDeviceToDevice, st),
            "hipMemcpyAsync preview seed");
    }
    // The CUDA CLI estimates x0 from this step's effective velocity (the last step's latents are their own x0), writes
    // the preview every N steps and on the last one, then keeps the current latents as the next step's `prev`.
    const auto finish_step = [&](int step) {
      out.steps_run = step;
      report("denoise", step, steps);
      if (inpaint) {
        const float sigma_now = sigmas[static_cast<std::size_t>(step)];
        encoder_kernels::inpaint_blend(lat_dev.as<float>(), z0_dev.as<float>(), inpaint_noise_dev.as<float>(),
                                       mask_dev.as<float>(), sigma_now, n, mask_plane, st);
      }
      if (!preview_on) return;
      const std::size_t si = static_cast<std::size_t>(step);
      if (step % preview_every == 0 || step == steps) {
        const double s_now = sigmas[si], s_prev = sigmas[si - 1];
        const float c = s_prev != s_now ? static_cast<float>(s_now / (s_prev - s_now)) : 0.0f;
        latent_preview::extrapolate(lat_dev.as<float>(), prev_lat_dev.as<float>(), c, x0_dev.as<float>(), n, st);
        latent_preview::preview(x0_dev.as<float>(), static_cast<int>(lh), static_cast<int>(lw),
                                preview_rgb_dev.as<std::uint8_t>(), static_cast<int>(r.height),
                                static_cast<int>(r.width), preview_ws.data(), preview_ws.bytes(), st);
        check(hipMemcpyAsync(preview_host.data(), preview_rgb_dev.data(), preview_bytes, hipMemcpyDeviceToHost, st),
              "hipMemcpyAsync preview readback");
        check(hipStreamSynchronize(st), "hipStreamSynchronize preview");  // the callback reads the host image now
        r.on_preview(step, steps, static_cast<int>(r.width), static_cast<int>(r.height), preview_host.data());
      }
      if (step < steps)
        check(hipMemcpyAsync(prev_lat_dev.data(), lat_dev.data(), bytes, hipMemcpyDeviceToDevice, st),
              "hipMemcpyAsync preview prev");
    };
    report("denoise", 0, steps);
    double h_prev = 0;
    for (int s = 0; s < steps; ++s) {
      if (r.cancelled && r.cancelled()) {
        out.cancelled = true;
        break;
      }
      const auto si = static_cast<std::size_t>(s);
      const float sigma = sigmas[si], sigma_next = sigmas[si + 1];
      const double pos = static_cast<double>(s) / steps;
      const bool guided = cfg && pos < r.cfg_truncation;
      // CUDA's skip window, and the SLG row only when cfg_active() == do_cfg() (cfg 1 runs SLG-simple too).
      const bool slg = slg_enabled && r.slg_start <= pos && pos < r.slg_stop && guided == cfg;
      std::vector<Dit::Row> slg_rows;
      int slg_index = -1;
      if (slg) {
        slg_rows.push_back(rows[0]);
        if (guided && cfg) slg_rows.push_back(rows[1]);
        slg_index = static_cast<int>(slg_rows.size());
        slg_rows.push_back(slg_row);
      }
      const DeviceBuffer& head = dit.forward(lat_dev, lh, lw, timesteps[si],
                                             slg ? slg_rows : (guided ? rows : cond_rows));
      if (sk == sampler::Kind::kEuler && !slg) {
        // Keep the original, bit-checked Euler path; SLG and the other algorithms use the generic path below.
        const float h0 = static_cast<float>(static_cast<double>(sigma_next) - static_cast<double>(sigma));
        dit.apply_sampler(lat_dev, head, lh, lw, r.cfg, h0, guided);
        finish_step(s + 1);
        continue;
      }
      combine(head, guided, slg_index, sigma, cur);
      const float* c = coef.empty() ? nullptr : coef.data() + si * per;
      const float h = static_cast<float>(static_cast<double>(sigma_next) - static_cast<double>(sigma));
      switch (sk) {
        case sampler::Kind::kEuler:
          sampler::velocity_euler(lat_dev.as<float>(), cur, h, n, st);
          break;
        case sampler::Kind::kAb2: {
          const double hd = static_cast<double>(sigma_next) - static_cast<double>(sigma);
          if (s == 0) sampler::velocity_euler(lat_dev.as<float>(), cur, static_cast<float>(hd), n, st);
          else {
            const float ratio = static_cast<float>(hd / (2.0 * h_prev));
            sampler::ab2(lat_dev.as<float>(), cur, prev, static_cast<float>(hd), 1.0f + ratio, ratio, n, st);
          }
          h_prev = hd;
          std::swap(cur, prev);
          break;
        }
        case sampler::Kind::kEulerAncestral:
          if (c[0] != 0.0f) {
            sampler::copy_float(cur, lat_dev.as<float>(), n, st);
          } else {
            if (r.eta > 0) draw_noise();
            sampler::ancestral(lat_dev.as<float>(), cur, r.eta > 0 ? noise_dev.as<float>() : nullptr, c[1], c[2], c[3],
                               c[4], r.s_noise, n, st);
          }
          break;
        case sampler::Kind::kHeun:
          if (sigma_next == 0.0f) {
            sampler::euler_denoised(lat_dev.as<float>(), cur, c[0], c[2], n, st);
          } else {
            sampler::heun_predict(lat_dev.as<float>(), cur, c[0], c[2], tmp1.as<float>(), tmp2.as<float>(), n, st);
            // Keep the second evaluation's row set in sync with the first one's: with CFG truncation past the window
            // only the cond row is needed, and combine() reads only that row anyway.
            const DeviceBuffer& head2 = dit.forward(tmp2, lh, lw, sigma_next * 1000.0f,
                                                    slg ? slg_rows : (guided ? rows : cond_rows));
            combine(head2, guided, slg_index, sigma_next, den2_dev.as<float>(), tmp2.as<float>());
            sampler::heun_correct(lat_dev.as<float>(), tmp1.as<float>(), tmp2.as<float>(), den2_dev.as<float>(), c[1],
                                  c[2], n, st);
          }
          break;
        case sampler::Kind::kDpmpp2m:
          sampler::dpm2m(lat_dev.as<float>(), cur, (s == 0 || sigma_next == 0.0f) ? nullptr : prev, c[0], c[1], c[2],
                         c[3], n, st);
          std::swap(cur, prev);
          break;
        case sampler::Kind::kDpmpp2mSde:
          if (c[0] != 0.0f) {
            sampler::copy_float(cur, lat_dev.as<float>(), n, st);
          } else {
            const bool add_noise = r.eta > 0 && r.s_noise > 0;
            if (add_noise) draw_noise();
            sampler::dpm2m_sde(lat_dev.as<float>(), cur, s > 0 ? prev : nullptr,
                               add_noise ? noise_dev.as<float>() : nullptr, c[1], c[2], c[3], c[5], c[4], r.s_noise, n,
                               st);
          }
          std::swap(cur, prev);
          break;
        case sampler::Kind::kErSde:
          if (c[0] != 0.0f) {
            sampler::copy_float(cur, lat_dev.as<float>(), n, st);
          } else {
            const int stage = std::min(3, s + 1);
            const bool add_noise = r.s_noise > 0;
            if (add_noise) draw_noise();
            sampler::er_sde(lat_dev.as<float>(), cur, prev, dd, old_dd, add_noise ? noise_dev.as<float>() : nullptr,
                            stage, c[1], c[2], c[3], c[4], c[5], c[6], c[8], r.s_noise, c[7], n, st);
            if (stage >= 2) std::swap(dd, old_dd);
          }
          std::swap(cur, prev);
          break;
        case sampler::Kind::kResMultistep:
          if (s == 0 || sigma_next == 0.0f) sampler::euler_denoised(lat_dev.as<float>(), cur, c[0], c[1], n, st);
          else sampler::res_multistep(lat_dev.as<float>(), cur, prev, c[2], c[3], c[4], c[5], n, st);
          std::swap(cur, prev);
          break;
      }
      finish_step(s + 1);
    }
    // All writes to lat_dev are on st; the device-wide synchronize below this block makes the bytes available to the
    // host before the VAE reads them, so a second pair of device-wide barriers inside download() is redundant.
    check(hipMemcpyAsync(latents.data(), lat_dev.data(), bytes, hipMemcpyDeviceToHost, st), "hipMemcpyAsync latents");
    out.denoise_s = now_s() - t0;
    sample_peak();
    out.latents = std::move(latents);
  }
  device.synchronize();
  state.run_pending_drain = false;  // every DiT stream is drained; the next run needs no begin_run() sync

  // VAE decode, after handing the final latents to the caller (a failed decode keeps them).
  if (r.on_latents && !out.cancelled) r.on_latents(out.latents);
  if (r.decode && !out.cancelled) {
    const double t0 = now_s();
    report("vae", 0, 1);
    VaeDecodeStats vst;
    // --vae-tiled requests tiling up front; a full decode that throws is retried the same way. This is an error
    // fallback, not a memory prediction. The exact band decoder is byte-identical to the full decode.
    const auto tiled = [&]() -> VaeDecodeStats {
      // An explicit band height in MI_HIP_VAE_BAND_TILE_PX still fixes it; otherwise pick the cheapest exact schedule
      // that fits the remaining workspace: a hard --vram-budget must be respected, otherwise what the device has free.
      const std::uint64_t workspace_budget =
          budget_limit != 0 && budget_limit > vae->weight_bytes() ? budget_limit - vae->weight_bytes()
                                                                  : device.free_memory();
      const VaeTilePlan plan = [&] {
        if (explicit_tile) return VaeDecoder::plan_tiled_min_memory(vae->base_channels(), lh, lw, band_tile_px());
        if (r.memory_mode == MemoryMode::kMinMemory)
          return VaeDecoder::plan_tiled_min_memory(vae->base_channels(), lh, lw, 8);
        try {
          return VaeDecoder::plan_tiled(vae->base_channels(), lh, lw, workspace_budget);
        } catch (const std::exception&) {
          // On APUs hipMemGetInfo can report 0 free even though hipMalloc still succeeds from shared RAM. A budget of
          // 0 has no band-tiled schedule; fall back to the minimum-memory tiled schedule and let the allocation that
          // actually fails, if any, report the real limit.
          return VaeDecoder::plan_tiled_min_memory(vae->base_channels(), lh, lw, band_tile_px());
        }
      }();
      if (r.verbose) std::fprintf(stderr, "moss-infer-hip: exact band-tiled VAE: %s\n", plan.describe().c_str());
      return vae->decode_tiled_exact(out.latents.data(), lh, lw, out.rgb, plan);
    };
    if (r.vae_tiled || force_tiled) {
      if (r.verbose)
        std::fprintf(stderr, "moss-infer-hip: VAE decode: exact band tiling (%s)\n",
                     r.vae_tiled ? "--vae-tiled"
                                 : r.memory_mode == MemoryMode::kMinMemory ? "--mode min_memory"
                                                                           : "explicit VRAM budget");
      out.vae_decode_path = r.vae_tiled ? GenerateResult::VaeDecodePath::kTiledRequested
                            : r.memory_mode == MemoryMode::kMinMemory ? GenerateResult::VaeDecodePath::kTiledMinMemory
                                                                      : GenerateResult::VaeDecodePath::kTiledBudget;
      vst = tiled();
    } else {
      if (r.verbose) std::fprintf(stderr, "moss-infer-hip: VAE decode: full frame\n");
      try {
        vst = vae->decode(out.latents.data(), lh, lw, out.rgb);
        out.vae_decode_path = GenerateResult::VaeDecodePath::kFull;
      } catch (const std::exception& e) {
        std::fprintf(stderr, "warning: full VAE decode failed (%s); falling back to exact band tiling\n", e.what());
        out.vae_decode_note = e.what();
        out.vae_decode_path = GenerateResult::VaeDecodePath::kTiledFallback;
        vst = tiled();
      }
    }
    if (r.verbose && !vst.profile.empty()) {
      std::fprintf(stderr, "[vae-op]");
      for (const auto& [name, ms] : vst.profile) std::fprintf(stderr, " %s=%.0fms", name.c_str(), ms);
      std::fprintf(stderr, "\n");
    }
    out.vae_s = now_s() - t0;
    sample_peak();
    report("vae", 1, 1);
  }
  out.total_s = now_s() - t_start;
  return out;
}

GenerateResult generate(Device& device, const GenerateRequest& r) {
  Engine engine(device);
  engine.set_release_te_after_run(true);  // one-shot: no later run can reuse the encoder
  const LoadInfo li = engine.load(config_from_request(r), hint_from_request(r));
  GenerateResult out = engine.run(r);
  // The one-shot form keeps its historical report: the load it just performed belongs to this generation.
  out.text_encoder_load_s = li.te_seconds;
  out.dit_load_s = li.dit_seconds;
  return out;
}

}  // namespace mi::hip
