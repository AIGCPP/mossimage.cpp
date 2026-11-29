// Text to image on the HIP backend: the text encoder, the DiT's sampling loop with CFG and the official Euler step, and
// the VAE decode. `generate()` is the one-shot form used by the CLI; `Engine` is the same pipeline split into load, run
// and release so a server can keep the weights resident between generations. Both share one implementation, so a seed
// gives the same inputs and the same pixels on either path. The caller supplies what the engine computes on the host for
// any backend: token ids (tokenizer and chat template), the initial noise (the seed's torch-compatible draw) and the
// schedule, so a seed gives the same inputs as on CUDA.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "dit.h"
#include "runtime.h"

namespace mi::hip {

enum class MemoryMode { kMaxSpeed, kBalanced, kMinMemory };

struct GenerateRequest {
  std::filesystem::path model_dir;  // MOSS-Image directory: tokenizer/ and the configs
  // Optional single-file overrides; empty: the corresponding directory under model_dir.
  std::filesystem::path dit_file, te_file, vae_file;
  std::filesystem::path time_embedding_file;  // optional distill-bundle step embedder replacement
  struct LoraSpec {
    std::filesystem::path file;
    float strength = 1.0f;
  };
  std::vector<LoraSpec> loras;  // LoRA safetensors applied to the DiT blocks; empty: none
  std::vector<std::int32_t> cond_ids;
  std::vector<std::int32_t> uncond_ids;  // unused when cfg == 1
  std::uint32_t width = 0, height = 0;   // pixels, multiples of 16
  std::vector<float> noise;              // f32 [128, height / 16, width / 16]
  std::vector<float> sigmas;             // steps + 1
  std::vector<float> timesteps;          // steps
  float cfg = 3.0f;
  std::string sampler = "euler";  // euler, ab2, euler_ancestral, heun, dpmpp_2m, dpmpp_2m_sde, er_sde, res_multistep
  float eta = 0.0f, s_noise = 1.0f;
  std::uint64_t seed = 42;        // used only by the stochastic samplers' noise draws
  // Opt-in (1 = off): run the uncond row only for the first fraction of the steps, as the engine's CFG truncation.
  float cfg_truncation = 1.0f;
  // Opt-in First-Block Cache threshold; 0 disables it.
  float step_cache_threshold = 0.0f;
  SkipSet uncond_skip;
  // SLG (skip-layer guidance): a third row with the cond prompt and these blocks skipped. On the steps in
  // [slg_start, slg_stop) the prediction becomes pred + slg_scale * (cond - skipped), as in the CUDA engine.
  // Off when the set is empty or slg_scale == 0.
  SkipSet slg;
  float slg_scale = 0.0f, slg_start = 0.0f, slg_stop = 1.0f;
  // The run's device memory in bytes, as the engine's --vram-budget: the VAE's and the DiT's weights, the DiT's
  // activations and a reserve for the code objects and the runtime. The DiT's blocks past what it leaves stream from
  // pinned host memory every step. 0: the automatic budget, what the device has free.
  std::uint64_t vram_budget = 0;
  // min_memory forces zero resident blocks (file-backed streaming) and a minimum-memory tiled VAE; the other modes
  // keep as many blocks resident as the budget allows. An explicit --vram-budget remains a hard cap in every mode.
  MemoryMode memory_mode = MemoryMode::kMaxSpeed;
  // Whether the DiT's blocks use the INT8 ConvRot path. The planner adds its activation scratch only then; a bf16
  // ("reference") DiT does not allocate those buffers.
  bool int8_dit = true;
  // img2img: an RGB8 image [height, width, 3] to VAE-encode into the starting latents. strength < 1 skips the first
  // steps of the schedule and mixes the image's latents into the initial noise, as in the CUDA engine.
  std::vector<std::uint8_t> init_image;
  std::vector<float> latent_mask;  // [height / 16, width / 16], 0 = keep the init image, 1 = regenerate that region
  float denoise_strength = 1.0f;
  bool decode = true;  // false: stop at the final latents
  bool verbose = false;  // print the HIP-only device/copy/progress details (off matches the CUDA CLI's output)
  bool vae_tiled = false;  // --vae-tiled: decode in tiles; MI_HIP_VAE_BAND_TILE_PX sets the band height
  // Called with the final latents before the decode.
  std::function<void(const std::vector<float>& latents)> on_latents;
  // Latent preview (opt-in): after step `step` of `total`, on every Nth step and always on the last, called with the
  // preview image [width, height, 3]. No VAE decode is involved. 0 disables it; the default path pays no extra work.
  int preview_every = 0;
  std::function<void(int step, int total, int width, int height, const std::uint8_t* rgb)> on_preview;
  // Optional process-local cache of text embeddings (bf16 bits [tokens, kDiTTextDim]). Called for each sequence before
  // the text encoder runs; a hit skips that encode, and every miss is stored afterwards. The caller's key must encode
  // the encoder's identity and numerics as well as the token ids passed here.
  std::function<bool(const std::vector<std::int32_t>& ids, std::vector<std::uint16_t>& embedding)> embedding_lookup;
  std::function<void(const std::vector<std::int32_t>& ids, const std::vector<std::uint16_t>& embedding)> embedding_store;
  // stage: "text encoder", "denoise", "vae"; done of total within it.
  std::function<void(const char* stage, int done, int total)> progress;
  // Called before each sampling step; returning true stops the loop (SIGINT in the CLI).
  std::function<bool()> cancelled;
};

struct GenerateResult {
  std::uint32_t width = 0, height = 0;
  std::vector<std::uint8_t> rgb;  // [height, width, 3]; empty without the decode
  std::vector<float> latents;     // the final latents, f32 [128, height / 16, width / 16]
  double text_encoder_s = 0, text_encoder_load_s = 0, dit_load_s = 0, denoise_s = 0, vae_s = 0, encode_s = 0;
  bool img2img = false;  // an init image was encoded and the schedule was truncated by its strength
  bool cancelled = false;                 // stopped by GenerateRequest::cancelled
  int steps_run = 0;                      // sampling steps actually executed
  double total_s = 0;                     // wall time of generate(), as in the CUDA CLI's summary
  std::uint64_t peak_device_bytes = 0;    // largest observed device footprint, sampled after each phase
  // Which VAE path actually ran, including the reason when tiling was used instead of a full decode.
  enum class VaeDecodePath { kNone, kFull, kTiledRequested, kTiledBudget, kTiledMinMemory, kTiledFallback, kTiledLowMem };
  VaeDecodePath vae_decode_path = VaeDecodePath::kNone;
  std::string vae_decode_note;  // the original full-decode error, when that decode failed and tiling was retried
  int dit_resident_blocks = 0;  // of 42; the rest streamed from host memory every step
  std::uint64_t dit_free_bytes = 0;  // device memory free once the DiT's weights loaded, for its activations
  int te_cache_hits = 0;    // sequences served by the embedding cache
  bool te_skipped = false;  // every sequence hit: the text encoder did not run
};

// The identity of the weights an Engine holds. Two configs are equal when no weight, adapter or memory layout has to
// change; a different prompt or image size is not part of this (the DiT's scratch grows lazily, its weights do not).
struct LoadConfig {
  std::filesystem::path model_dir;
  std::filesystem::path dit_file, te_file, vae_file, time_embedding_file;
  std::vector<GenerateRequest::LoraSpec> loras;
  std::uint64_t vram_budget = 0;
  MemoryMode memory_mode = MemoryMode::kMaxSpeed;
  bool int8_dit = true;
  bool operator==(const LoadConfig& o) const;
  bool operator!=(const LoadConfig& o) const { return !(*this == o); }
};

// Shape information used once, when weights are actually loaded, to size the DiT's device budget. It does not affect
// LoadConfig's identity: a later run at another size reuses the loaded weights and grows its scratch as needed.
struct LoadHint {
  std::uint32_t width = 1024, height = 1024;
  std::size_t cond_tokens = 4096, uncond_tokens = 4096;
  bool cfg = true;
  bool slg = false;  // budget the third DiT row of an SLG run
  float step_cache_threshold = 0;
};

struct LoadInfo {
  double seconds = 0;       // the whole load; 0 when the weights were already resident
  double te_seconds = 0;    // text encoder construction (charged to the first run's report)
  double dit_seconds = 0;   // DiT weight load (charged to the first run's report)
  std::uint64_t device_bytes = 0;
  std::uint64_t host_bytes = 0;
  int resident_blocks = 0;
  bool reused = false;
  std::string note;
};

struct ReleaseInfo {
  bool had_weights = false;
  double seconds = 0;
  std::uint64_t vram_released_bytes = 0;
  std::uint64_t host_copy_bytes = 0;
  double host_copy_seconds = 0;
  bool dit_host_copy = false;
  bool te_host_copy = false;
  std::string note;
};

// The resident pipeline. Every method is called from one worker thread at a time; the caller owns that serialization.
// `load()` is idempotent for an unchanged config, `run()` loads on demand if nothing is resident, and `release()` frees
// the weights but keeps the engine so the next run can load again without another `load()` call.
class Engine {
 public:
  explicit Engine(Device& device);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  bool loaded() const noexcept;
  const LoadConfig& config() const noexcept;
  Device& device() noexcept;
  // Free the text encoder after each encode (the default). Its large pinned host image otherwise sits in system RAM
  // during the whole sampling loop and measurably slows every step on APUs with shared device memory. The next run
  // rebuilds it from the stored options. MI_HIP_KEEP_TE_RESIDENT opts out for very short generations.
  void set_release_te_after_run(bool on) noexcept;

  LoadInfo load(const LoadConfig& cfg, const LoadHint& hint = {});
  GenerateResult run(const GenerateRequest& r);
  ReleaseInfo release(bool keep_host_copy);

 private:
  struct State;
  std::unique_ptr<State> state_;
};

// One-shot form: load the weights described by `request`, run it, and free everything. The CLI uses this; the server
// uses Engine directly so consecutive generations share the loaded weights.
GenerateResult generate(Device& device, const GenerateRequest& request);

}  // namespace mi::hip
