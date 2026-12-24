// End-to-end text-to-image, img2img, and inpainting on the Vulkan backend: text encoder, DiT (BF16 or INT8 ConvRot,
// with optional host-merged LoRAs), multi-sampler denoising loop, and FLUX.2 VAE encoder/decoder (untiled or exact
// row-band tiled).
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "block.h"
#include "dit.h"
#include "runtime.h"

namespace mi::vk {

enum class VkSampler { kEuler, kAb2, kHeun, kDpmpp2m, kEulerAncestral, kResMultistep };
const char* vk_sampler_name(VkSampler s);
VkSampler parse_vk_sampler(std::string_view name);

struct GenerateRequest {
  std::filesystem::path model_dir;  // MOSS-Image directory: text_encoder/, transformer/, vae/
  std::filesystem::path dit_path;   // optional override (e.g. single INT8 ConvRot .safetensors file)
  std::vector<std::int32_t> cond_ids;
  std::vector<std::int32_t> uncond_ids;  // unused when cfg == 1
  std::uint32_t width = 0, height = 0;   // pixels, multiples of 16
  std::vector<float> noise;              // f32 [128, height / 16, width / 16]
  std::vector<float> sigmas;             // steps + 1
  std::vector<float> timesteps;          // steps
  VkSampler sampler = VkSampler::kEuler;
  bool official_euler = true;  // true for moss scheduler + euler (velocity space); false for k-diffusion denoised space
  std::uint64_t seed = 42;     // for stochastic samplers (euler_ancestral)
  float cfg = 3.0f;
  SkipSet uncond_skip;
  bool decode = true;
  std::uint64_t vram_budget = 0;
  std::uint32_t vae_tile = 0;  // 0: auto-tile if needed; >0: force exact tiled VAE decode with this tile height
  // Optional img2img / inpainting: init_rgb [height * width * 3] RGB8, optional latent mask [height/16 * width/16].
  std::vector<std::uint8_t> init_rgb;
  std::vector<float> mask;
  // Optional host-side LoRA merge callbacks (passed into DitOptions).
  std::function<void(const std::string& module, std::uint16_t* w, std::int64_t n, std::int64_t k, std::uint16_t* bias)>
      merge_bf16;
  std::function<void(const std::string& module, std::int8_t* q, float* scale, std::int64_t n, std::int64_t k, int group)>
      merge_int8;
  // Optional deterministic per-step Gaussian noise callback for euler_ancestral.
  std::function<std::vector<float>(std::uint64_t step_seed, std::size_t n)> step_noise;
  std::function<void(const std::vector<float>& latents)> on_latents;
  std::function<void(const char* stage, int done, int total)> progress;
};

struct GenerateResult {
  std::uint32_t width = 0, height = 0;
  std::vector<std::uint8_t> rgb;
  std::vector<float> latents;
  double text_encoder_s = 0, vae_encode_s = 0, dit_load_s = 0, denoise_s = 0, vae_s = 0;
  int dit_resident_blocks = 0;
  bool dit_quantized = false;
  int dit_int8_blocks = 0;
  bool vae_tiled = false;
  std::uint32_t vae_tile_rows = 0;
  std::string vae_path;
};

GenerateResult generate(Device& device, BlockPath path, const GenerateRequest& request);

}  // namespace mi::vk
