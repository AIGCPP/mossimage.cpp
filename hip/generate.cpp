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

GenerateResult generate(Device& device, const GenerateRequest& r) {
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
  const bool explicit_tile = std::getenv("MI_HIP_VAE_BAND_TILE_PX") != nullptr;
  const auto report = [&](const char* stage, int done, int total) {
    if (r.progress) r.progress(stage, done, total);
  };

  out.width = r.width;
  out.height = r.height;
  // A component may be a single safetensors file (--dit/--te/--vae) instead of the bundle's directory.
  const auto component = [&](const std::filesystem::path& file, const char* sub) {
    return file.empty() ? r.model_dir / sub : file;
  };

  // The adapter holds device weights for the whole run. Allocate it before any memory budget is computed so that
  // the budget and the later activation check both account for it.
  std::optional<Lora> lora;
  if (!r.loras.empty()) {
    device.make_current();
    std::vector<Lora::Spec> specs;
    specs.reserve(r.loras.size());
    for (const GenerateRequest::LoraSpec& s : r.loras) specs.push_back({s.file, s.strength});
    lora.emplace(specs, kDiTLayers);
  }
  const std::uint64_t lora_bytes = lora != std::nullopt ? static_cast<std::uint64_t>(lora->device_bytes()) : 0;
  if (r.vram_budget != 0 && lora_bytes >= r.vram_budget)
    fail("the LoRA's device weights (" + std::to_string(lora_bytes) + " bytes) leave nothing under the VRAM budget");
  const std::uint64_t budget_limit =
      r.vram_budget != 0 ? r.vram_budget - lora_bytes : 0;  // the budget that remains for VAE + DiT

  // The VAE first (about 0.1 GiB of weights, kept through the run). A full decode that fails is retried in tiles
  // after the text encoder and DiT have been freed.
  std::optional<VaeDecoder> vae;
  bool force_tiled = r.memory_mode == MemoryMode::kMinMemory;
  if (r.decode) {
    vae.emplace(device, component(r.vae_file, "vae/diffusion_pytorch_model.safetensors"));
    vae->set_profile(std::getenv("MI_HIP_VAE_PROFILE") != nullptr);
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

  // The DiT's plan for the prompts' lengths: what it holds beside its weights, the steps' activations, the refiner's
  // scratch kept by the Dit (its input and SiTU-GLU buffers, at the longest prompt) and the refined text rows, plus a
  // reserve for the code objects and the runtime; and the device memory of its weights, what the device has free beside
  // that (the automatic budget) or what the VRAM budget leaves beside the VAE's weights and that, the smaller of the two,
  // less the allocations' rounding. INT8 blocks past it stream from the file through a pinned ring; bf16 ones from pinned
  // host copies. A budget below
  // Dit::minimum_weight_bytes() is refused, never raised: the weights then keep within it. Checked from the token counts
  // before the text encoder runs, so a run that cannot be held is refused without it, and again from the encoder's
  // output lengths with the memory free when the DiT loads.
  constexpr std::uint64_t kBf16 = 2, kMiB = std::uint64_t{1} << 20, kReserve = 512 * kMiB;
  // hipMalloc rounds an allocation up to 2 MiB at worst: the weights' (the globals, the two refiner blocks, each block
  // on the device, the two slots) and the activations' (about 20 buffers).
  constexpr std::uint64_t kWeightRounding = (kDiTLayers + 5) * 2 * kMiB, kActivationMargin = 64 * kMiB;
  // On APUs and dGPUs with a large BAR, hipMalloc can back allocations from system shared memory after hipMemGetInfo
  // has reported little or no free memory. With the automatic budget we therefore let the allocator decide instead of
  // refusing on that report; an explicit --vram-budget remains a hard limit.
  constexpr std::uint64_t kAllocatorSlack = 16ull << 30;
  const std::uint64_t hw = std::uint64_t{lh} * lw;
  // img2img loads the encoder alongside the decoder; both stay until the latents are ready, before the DiT loads.
  std::optional<VaeEncoder> encoder;
  if (!r.init_image.empty() && (r.denoise_strength < 1.0f || !r.latent_mask.empty())) {
    const std::size_t need = static_cast<std::size_t>(r.width) * r.height * 3;
    if (r.init_image.size() != need) fail("the init image must be [height, width, 3]");
    encoder.emplace(device, component(r.vae_file, "vae/diffusion_pytorch_model.safetensors"));
    out.img2img = true;
  }
  const std::uint64_t vae_bytes = (vae ? vae->weight_bytes() : 0) + (encoder ? encoder->weight_bytes() : 0);
  char budget[64];
  if (r.vram_budget != 0) {
    std::snprintf(budget, sizeof budget, "a VRAM budget of %.2f GiB", gib(r.vram_budget));
  } else {
    std::snprintf(budget, sizeof budget, "the automatic budget");
  }
  // Kept separate from plan() so the check after the DiT is loaded can re-evaluate it with the actual INT8 layout:
  // --tier is only a request, the loaded tensors decide which scratch Dit::forward() allocates.
  const auto activation_bytes = [&](const std::vector<std::uint64_t>& lengths, bool int8) {
    std::uint64_t tokens = 0, text_rows = 0, longest = 0;
    for (const std::uint64_t length : lengths) {
      tokens += hw + length;
      text_rows += length;
      longest = std::max(longest, length);
    }
    // The opt-in First-Block Cache keeps five bf16 video-token snapshots per row (x0, x1, r0, prev r0, tail residual),
    // plus a two-float reduction; charge them so an FBCache run cannot be planned out of memory.
    const std::uint64_t fb = r.step_cache_threshold > 0
                                 ? 5 * hw * std::uint64_t{kDiTDim} * kBf16 * lengths.size() + 2 * sizeof(float)
                                 : 0;
    return Dit::activation_bytes(tokens, lengths.size(), hw, int8, lora.has_value(),
                                 lora.has_value() ? lora->max_rank() : 0) +
           fb +
           longest * (kDiTTextDim + 2 * std::uint64_t{kDiTFfnDim}) * kBf16 + text_rows * kDiTDim * kBf16;
  };
  struct DitPlan {
    std::uint64_t activations, weights;
  };
  const auto plan = [&](const std::vector<std::uint64_t>& lengths, std::uint64_t free) {
    const std::uint64_t activations = activation_bytes(lengths, r.int8_dit);
    const std::uint64_t need = activations + kReserve;
    char msg[512];
    if (need > free && r.vram_budget == 0) free = need + kAllocatorSlack;
    if (need > free) {
      std::snprintf(msg, sizeof msg,
                    "the DiT at %ux%u needs %.2f GiB of device memory beside its weights (activations %.2f GiB, reserve "
                    "%.2f GiB); %s has %.2f GiB free",
                    r.width, r.height, gib(need), gib(activations), gib(kReserve), device.info().name.c_str(), gib(free));
      throw std::runtime_error(msg);
    }
    std::uint64_t room = free - need;
    if (budget_limit != 0) {
      if (budget_limit <= vae_bytes + need) {
        std::snprintf(msg, sizeof msg,
                      "%s leaves nothing for the DiT's weights: the VAE's weights take %.2f GiB and the DiT at %ux%u needs "
                      "%.2f GiB beside its weights (activations %.2f GiB, reserve %.2f GiB)",
                      budget, gib(vae_bytes), r.width, r.height, gib(need), gib(activations), gib(kReserve));
        throw std::runtime_error(msg);
      }
      room = std::min(room, budget_limit - vae_bytes - need);
    }
    std::uint64_t weights = room > kWeightRounding ? room - kWeightRounding : 0;
    if (weights < Dit::minimum_weight_bytes()) {
      std::snprintf(msg, sizeof msg,
                    "%s leaves %.2f GiB of device memory for the DiT's weights beside the %.2f GiB it needs at %ux%u (%s "
                    "has %.2f GiB free); the weights take at least %.2f GiB, their embedders, modulations and text "
                    "refiner and two slots for the streamed blocks",
                    budget, gib(weights), gib(need), r.width, r.height, device.info().name.c_str(), gib(free),
                    gib(Dit::minimum_weight_bytes()));
      throw std::runtime_error(msg);
    }
    // min_memory deliberately gives the DiT only its globals and two block slots: every block streams from the file.
    if (r.memory_mode == MemoryMode::kMinMemory) weights = Dit::minimum_weight_bytes();
    // The DiT's pinned host memory must be there to pin, with 1 GiB to spare for the rest of the process: the streamed
    // blocks, and the block-sized staging buffer the resident ones are uploaded through.
    const int resident = Dit::resident_blocks_for(weights);
    // The file decides the actual dtype: --tier is only a request, and --dit can override it. INT8 blocks stream from
    // the file through a pinned ring plus one reused staging block; bf16 blocks keep a full pinned copy each. The index
    // is immutable for the run, so probe it once per (path, device) instead of on both plan() calls of every generate.
    // Only successful probes are cached: a malformed index keeps the request's tier as the fallback, exactly as before,
    // and the real loader still reports it.
    const bool actual_int8 = [&] {
      static std::mutex mutex;
      static std::map<std::pair<std::filesystem::path, int>, bool> cache;
      const std::pair<std::filesystem::path, int> key{component(r.dit_file, "transformer"), device.info().index};
      std::lock_guard<std::mutex> lock(mutex);
      if (const auto it = cache.find(key); it != cache.end()) return it->second;
      try {
        const st::Index probe(key.first);
        const std::string qkv = "layers.0.proj.qkv.weight";
        const bool value = probe.has(qkv) ? probe.at(qkv).dtype == "I8" : probe.at("layers.0.proj.q.weight").dtype == "I8";
        return cache.emplace(key, value).first->second;
      } catch (...) {
        return r.int8_dit;  // the real loader will report a malformed file
      }
    }();
    const std::uint64_t pinned =
        actual_int8 ? kFileRingBytes + Dit::block_bytes()
                    : std::uint64_t(kDiTLayers - resident + (resident > 0 ? 1 : 0)) * Dit::block_bytes();
    constexpr std::uint64_t kHostSpare = std::uint64_t{1} << 30;
    if (const std::uint64_t available = host_available_bytes(); pinned + kHostSpare > available) {
      std::snprintf(msg, sizeof msg,
                    "%s keeps %d of the DiT's %d blocks on the device; loading it pins %.2f GiB of host memory (%s) and "
                    "leaves 1 GiB, this machine has %.2f GiB available",
                    budget, resident, kDiTLayers, gib(pinned),
                    actual_int8 ? "a pinned file ring and a staging block" : "the other blocks and a staging block",
                    gib(available));
      throw std::runtime_error(msg);
    }
    return DitPlan{activations, weights};
  };
  {
    std::vector<std::uint64_t> lengths{r.cond_ids.size()};
    if (cfg) lengths.push_back(r.uncond_ids.size());
    plan(lengths, device.free_memory());
  }

  // Text encoder: streamed layer by layer, freed before the DiT loads. The reset is explicit rather than relying on
  // the scope's destructor so the release happens right here, before the DiT's budget is measured; the synchronize
  // makes hipMemGetInfo see the reclaimed memory on drivers that defer the free until the queue drains.
  std::vector<std::vector<std::uint16_t>> embeds;
  {
    double t0 = now_s();
    report("text encoder load", 0, 1);
    TextEncoderOptions te_options;
    const char* ed = std::getenv("MI_HIP_TE_EXACT_DEQUANT");
    te_options.exact_dequant = ed != nullptr && std::strcmp(ed, "0") != 0;
    const char* pg = std::getenv("MI_HIP_TE_PACKED_GEMM");
    te_options.tiled_gemm = pg == nullptr || std::strcmp(pg, "0") == 0;
    const char* dd = std::getenv("MI_HIP_TE_DEVICE_DEQUANT");
    te_options.device_dequant = dd == nullptr || std::strcmp(dd, "0") != 0;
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
    if (!missing.empty()) {
      std::optional<TextEncoder> encoder;
      encoder.emplace(device, component(r.te_file, "text_encoder"), te_options);
      const double load_s = now_s() - t0;
      report("text encoder load", 1, 1);
      t0 = now_s();
      report("text encoder", 0, 1);
      std::vector<std::vector<std::int32_t>> pending;
      pending.reserve(missing.size());
      for (std::size_t i : missing) pending.push_back(sequences[i]);
      auto encoded = encoder->encode(pending);
      for (std::size_t k = 0; k < missing.size(); ++k) {
        embeds[missing[k]] = std::move(encoded[k]);
        if (r.embedding_store) r.embedding_store(sequences[missing[k]], embeds[missing[k]]);
      }
      out.text_encoder_s = now_s() - t0;
      out.text_encoder_load_s = load_s;
      report("text encoder", 1, 1);
      encoder.reset();
      device.synchronize();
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

  // The replacement step embedder is loaded once and kept alive through the DiT's steps.
  std::optional<TimeEmbedding> time_embedding;
  if (!r.time_embedding_file.empty()) time_embedding.emplace(load_time_embedding(r.time_embedding_file));

  // DiT: resident, the text refiner once per prompt, then the steps.
  {
    double t0 = now_s();
    std::vector<std::uint64_t> lengths;
    for (const auto& e : embeds) lengths.push_back(e.size() / kDiTTextDim);
    const DitPlan p = plan(lengths, device.free_memory());
    DitOptions options;
    options.device_budget = p.weights;  // >= Dit::minimum_weight_bytes(), so never 0 (every block resident)
    options.lora = lora.has_value() ? &*lora : nullptr;
    options.step_cache_threshold = r.step_cache_threshold;
    options.time_embedding = time_embedding.has_value() ? &*time_embedding : nullptr;
    Dit dit(device, component(r.dit_file, "transformer"), options);
    out.dit_resident_blocks = dit.resident_blocks();
    // What is left must hold the activations; the reserve absorbs the runtime's own allocations and the rounding.
    out.dit_free_bytes = device.free_memory();
    // Re-evaluate with the loaded model's real activation mode: --tier high/reference is only a request, a
    // single-file --dit override can load INT8 tensors even when the tier says reference.
    const std::uint64_t activations = std::max(p.activations, activation_bytes(lengths, dit.uses_int8()));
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
    out.dit_load_s = now_s() - t0;
    sample_peak();
    if (r.cancelled && r.cancelled()) {
      out.cancelled = true;
      out.total_s = now_s() - t_start;
      return out;
    }

    t0 = now_s();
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
    DeviceBuffer lat_dev(bytes), pred_dev(bytes), old_dev(bytes), vc_dev(bytes), vu_dev(bytes), den2_dev(bytes),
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
    const auto draw_noise = [&] {
      std::vector<float> host(n);
      for (float& v : host) v = normal(rng);
      noise_dev.upload(host.data(), bytes);
    };
    // The DiT head emits bf16 velocities; convert and combine them into the sampler's prediction buffer.
    const auto combine = [&](const DeviceBuffer& head, bool guided, float sigma, float* out,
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
      } else {
        const bool two_rows = guided && cfg;
        sampler::bf16_velocity(bits, two_rows ? bits + n : bits, two_rows ? r.cfg : 0.0f, out, n, kDiTLatentChannels,
                               static_cast<int>(hw), st);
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
      const bool guided = cfg && static_cast<double>(s) / steps < r.cfg_truncation;
      const DeviceBuffer& head = dit.forward(lat_dev, lh, lw, timesteps[si], guided ? rows : cond_rows);
      if (sk == sampler::Kind::kEuler) {
        // Keep the original, bit-checked Euler path; the generic sampler path below is for the other algorithms.
        const float h0 = static_cast<float>(static_cast<double>(sigma_next) - static_cast<double>(sigma));
        dit.apply_sampler(lat_dev, head, lh, lw, r.cfg, h0, guided);
        finish_step(s + 1);
        continue;
      }
      combine(head, guided, sigma, cur);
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
            const DeviceBuffer& head2 = dit.forward(tmp2, lh, lw, sigma_next * 1000.0f, rows);
            combine(head2, guided, sigma_next, den2_dev.as<float>(), tmp2.as<float>());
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
    lat_dev.download(latents.data(), latents.size() * sizeof(float));
    out.denoise_s = now_s() - t0;
    sample_peak();
    out.latents = std::move(latents);
  }
  device.synchronize();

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
        return VaeDecoder::plan_tiled(vae->base_channels(), lh, lw, workspace_budget);
      }();
      if (r.verbose) std::fprintf(stderr, "moss-infer-hip: exact band-tiled VAE: %s\n", plan.describe().c_str());
      return vae->decode_tiled_exact(out.latents.data(), lh, lw, out.rgb, plan);
    };
    if (r.vae_tiled || force_tiled) {
      if (r.verbose)
        std::fprintf(stderr, "moss-infer-hip: VAE decode: exact band tiling (%s)\n",
                     r.vae_tiled ? "--vae-tiled"
                                 : r.memory_mode == MemoryMode::kMinMemory ? "--mode min_memory" : "explicit VRAM budget");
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

}  // namespace mi::hip
