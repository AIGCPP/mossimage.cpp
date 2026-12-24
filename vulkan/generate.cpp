#include "generate.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>

#include "text_encoder.h"
#include "vae.h"

namespace mi::vk {
namespace {

double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

[[noreturn]] void fail(const std::string& what) { throw std::invalid_argument("vulkan generate: " + what); }

std::vector<float> default_step_noise(std::uint64_t seed, std::size_t n) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = dist(rng);
  return out;
}

// diffusers per-step inpainting blend (matching pipeline_image.cpp::inpaint_blend):
//   proper = sigma * noise + (1 - sigma) * z0
//   x      = (1 - m) * proper + m * x
void blend_inpaint(std::vector<float>& x, const std::vector<float>& z0, const std::vector<float>& noise,
                   const std::vector<float>& mask, std::uint32_t lh, std::uint32_t lw, float sigma) {
  const std::size_t hw = std::size_t{lh} * lw;
  const float one_minus_s = 1.0f - sigma;
  for (std::size_t c = 0; c < static_cast<std::size_t>(kDiTLatentChannels); ++c) {
    float* xc = x.data() + c * hw;
    const float* zc = z0.data() + c * hw;
    const float* nc = noise.data() + c * hw;
    for (std::size_t p = 0; p < hw; ++p) {
      const float m = mask[p];
      const float proper = sigma == 0.0f ? zc[p] : (sigma * nc[p] + one_minus_s * zc[p]);
      xc[p] = (1.0f - m) * proper + m * xc[p];
    }
  }
}

}  // namespace

const char* vk_sampler_name(VkSampler s) {
  switch (s) {
    case VkSampler::kEuler: return "euler";
    case VkSampler::kAb2: return "ab2";
    case VkSampler::kHeun: return "heun";
    case VkSampler::kDpmpp2m: return "dpmpp_2m";
    case VkSampler::kEulerAncestral: return "euler_ancestral";
    case VkSampler::kResMultistep: return "res_multistep";
  }
  return "euler";
}

VkSampler parse_vk_sampler(std::string_view name) {
  if (name == "euler") return VkSampler::kEuler;
  if (name == "ab2") return VkSampler::kAb2;
  if (name == "heun") return VkSampler::kHeun;
  if (name == "dpmpp_2m") return VkSampler::kDpmpp2m;
  if (name == "euler_ancestral") return VkSampler::kEulerAncestral;
  if (name == "res_multistep") return VkSampler::kResMultistep;
  throw std::invalid_argument("unsupported sampler \"" + std::string(name) +
                              "\" (supported: euler, ab2, heun, dpmpp_2m, euler_ancestral, res_multistep)");
}

GenerateResult generate(Device& device, BlockPath path, const GenerateRequest& r) {
  if (r.width == 0 || r.height == 0 || r.width % 16 != 0 || r.height % 16 != 0) fail("width and height must be multiples of 16");
  const std::uint32_t lh = r.height / 16, lw = r.width / 16;
  const std::size_t n_lat = std::size_t{kDiTLatentChannels} * lh * lw;
  if (r.noise.size() != n_lat) fail("noise must be [128, height / 16, width / 16]");
  if (r.timesteps.empty() || r.sigmas.size() != r.timesteps.size() + 1) fail("sigmas must have one more entry than timesteps");
  if (r.cond_ids.empty()) fail("the prompt has no tokens");
  const bool cfg = r.cfg != 1.0f;
  if (cfg && r.uncond_ids.empty()) fail("the negative prompt has no tokens");
  const bool has_init = !r.init_rgb.empty();
  if (has_init && r.init_rgb.size() != std::size_t{r.height} * r.width * 3) fail("init_rgb must be [height, width, 3]");
  const bool has_mask = !r.mask.empty();
  if (has_mask && (!has_init || r.mask.size() != std::size_t{lh} * lw)) fail("mask requires init_rgb and size [h/16, w/16]");
  const auto report = [&](const char* stage, int done, int total) {
    if (r.progress) r.progress(stage, done, total);
  };

  GenerateResult out;
  out.width = r.width;
  out.height = r.height;

  const VaePath vae_path = vae_path_for(device.info().caps, path);
  out.vae_path = vae_path_name(vae_path);
  const std::filesystem::path vae_file = r.model_dir / "vae" / "diffusion_pytorch_model.safetensors";

  std::optional<VaeDecoder> vae;
  if (r.decode) vae.emplace(device, vae_file, vae_path);

  const std::uint64_t vae_weights = vae ? vae->weight_bytes() : 0;
  const auto available = [&] {
    const std::uint64_t free = device.free_device_memory();
    if (r.vram_budget == 0) return free;
    return std::min(free, r.vram_budget > vae_weights ? r.vram_budget - vae_weights : 0);
  };
  const auto budget_note = [&]() -> std::string {
    if (r.vram_budget == 0 || available() >= device.free_device_memory()) return "";
    return " within --vram-budget " + std::to_string(r.vram_budget >> 20) + " MiB";
  };

  if (r.decode) {
    const std::uint64_t avail = available();
    const std::uint64_t min_need = vae->min_tiled_workspace_bytes(lh, lw);
    if (min_need > avail) {
      throw std::runtime_error("the tiled VAE decode at " + std::to_string(r.width) + "x" + std::to_string(r.height) +
                               " needs at least " + std::to_string(min_need >> 20) + " MiB of device memory; " +
                               device.info().name + " has " + std::to_string(avail >> 20) + " MiB free" + budget_note());
    }
    vae->set_tiling(avail, r.vae_tile);
  }

  // Optional VAE encode for img2img / inpainting (freed before text encoder & DiT).
  std::vector<float> z0;
  if (has_init) {
    const double t0 = now_s();
    report("vae encode", 0, 1);
    VaeEncoder encoder(device, vae_file, vae_path);
    encoder.set_memory_budget(available());
    z0 = encoder.encode(r.init_rgb.data(), r.height, r.width);
    out.vae_encode_s = now_s() - t0;
    report("vae encode", 1, 1);
  }

  constexpr std::uint64_t kReserve = std::uint64_t{512} << 20;
  const auto refuse_dit = [&](std::uint64_t least) {
    throw std::runtime_error("the DiT at " + std::to_string(r.width) + "x" + std::to_string(r.height) + " needs at least " +
                             std::to_string(least >> 20) + " MiB of device memory; " + std::to_string(available() >> 20) +
                             " MiB are free" + budget_note());
  };

  // Text encoder: streamed layer by layer, freed before the DiT loads.
  std::vector<std::vector<std::uint16_t>> embeds;
  {
    const double t0 = now_s();
    report("text encoder", 0, 1);
    TextEncoder encoder(device, r.model_dir / "text_encoder", path);
    std::vector<std::vector<std::int32_t>> sequences{r.cond_ids};
    if (cfg) sequences.push_back(r.uncond_ids);
    embeds = encoder.encode(sequences);
    out.text_encoder_s = now_s() - t0;
    report("text encoder", 1, 1);
  }

  // DiT: BF16 or INT8 ConvRot, with optional host-merged LoRAs.
  {
    double t0 = now_s();
    const BlockKernels kernels(device, path);
    std::uint64_t tokens = 0;
    for (const auto& e : embeds) tokens += std::uint64_t{lh} * lw + e.size() / kDiTTextDim;
    const std::filesystem::path dit_src = r.dit_path.empty() ? (r.model_dir / "transformer") : r.dit_path;
    const bool likely_quant = !r.dit_path.empty() && std::filesystem::is_regular_file(dit_src);
    const std::uint64_t free = available();
    const std::uint64_t need = Dit::activation_bytes(tokens, std::uint64_t{lh} * lw, likely_quant) + kReserve;
    if (r.vram_budget != 0 && need + Dit::minimum_weight_bytes(likely_quant) > free) {
      refuse_dit(need + Dit::minimum_weight_bytes(likely_quant));
    }
    DitOptions options;
    options.device_budget = free > need ? free - need : 1;
    options.merge_bf16 = r.merge_bf16;
    options.merge_int8 = r.merge_int8;
    Dit dit(device, kernels, dit_src, options);
    out.dit_resident_blocks = dit.resident_blocks();
    out.dit_quantized = dit.quantized();
    out.dit_int8_blocks = dit.int8_blocks();

    std::vector<std::unique_ptr<Buffer>> texts;
    std::vector<Dit::Row> rows;
    for (std::size_t i = 0; i < embeds.size(); ++i) {
      const auto length = static_cast<std::uint32_t>(embeds[i].size() / kDiTTextDim);
      texts.push_back(dit.encode_text(embeds[i], length));
      rows.push_back({texts.back().get(), length, i == 0 ? SkipSet{} : r.uncond_skip});
    }
    out.dit_load_s = now_s() - t0;

    // Initial latents: flow noise scaling x = sigma[0] * noise + (1 - sigma[0]) * z0.
    std::vector<float> latents(n_lat);
    const float s0 = r.sigmas[0];
    if (has_init) {
      const float one_m_s0 = 1.0f - s0;
      for (std::size_t i = 0; i < n_lat; ++i) latents[i] = s0 * r.noise[i] + one_m_s0 * z0[i];
    } else if (s0 == 1.0f) {
      latents = r.noise;
    } else {
      for (std::size_t i = 0; i < n_lat; ++i) latents[i] = s0 * r.noise[i];
    }

    const bool velocity_space = (r.sampler == VkSampler::kAb2) || (r.sampler == VkSampler::kEuler && r.official_euler);
    auto eval_model = [&](const std::vector<float>& x, float sigma, float timestep) -> std::vector<float> {
      const std::vector<std::vector<float>> pred = dit.forward(x, lh, lw, timestep, rows);
      std::vector<float> res(n_lat);
      if (velocity_space) {
        for (std::size_t i = 0; i < n_lat; ++i) {
          float v = pred[0][i];
          if (cfg) {
            const float diff = pred[0][i] - pred[1][i];
            const float scaled = r.cfg * diff;
            v = pred[1][i] + scaled;
          }
          res[i] = v;
        }
      } else {
        // Denoised space: D = x - sigma * v, CFG in denoised space (matching sampler_driver.h::cfg_denoised).
        for (std::size_t i = 0; i < n_lat; ++i) {
          const float dc = x[i] - pred[0][i] * sigma;
          if (cfg) {
            const float du = x[i] - pred[1][i] * sigma;
            res[i] = du + (dc - du) * r.cfg;
          } else {
            res[i] = dc;
          }
        }
      }
      return res;
    };

    t0 = now_s();
    const int steps = static_cast<int>(r.timesteps.size());
    std::vector<float> prev_pred;
    double prev_h = 0.0;
    report("denoise", 0, steps);
    for (int s = 0; s < steps; ++s) {
      const auto si = static_cast<std::size_t>(s);
      const float sigma = r.sigmas[si];
      const float sigma_next = r.sigmas[si + 1];
      const float timestep = r.timesteps[si];
      const std::vector<float> p = eval_model(latents, sigma, timestep);

      if (r.sampler == VkSampler::kEuler) {
        if (r.official_euler) {
          const float h = static_cast<float>(static_cast<double>(sigma_next) - static_cast<double>(sigma));
          for (std::size_t i = 0; i < n_lat; ++i) latents[i] = latents[i] + h * p[i];
        } else if (sigma_next == 0.0f) {
          latents = p;
        } else {
          const float dt = sigma_next - sigma;
          for (std::size_t i = 0; i < n_lat; ++i) {
            const float d = (latents[i] - p[i]) / sigma;
            latents[i] = latents[i] + d * dt;
          }
        }
      } else if (r.sampler == VkSampler::kAb2) {
        const double h = static_cast<double>(sigma_next) - static_cast<double>(sigma);
        const float hf = static_cast<float>(h);
        if (s == 0 || prev_h == 0.0) {
          for (std::size_t i = 0; i < n_lat; ++i) latents[i] = latents[i] + hf * p[i];
        } else {
          const float rr = static_cast<float>(h / (2.0 * prev_h));
          const float a = 1.0f + rr;
          for (std::size_t i = 0; i < n_lat; ++i) latents[i] = latents[i] + hf * (a * p[i] - rr * prev_pred[i]);
        }
        prev_pred = p;
        prev_h = h;
      } else if (r.sampler == VkSampler::kHeun) {
        if (sigma_next == 0.0f) {
          latents = p;
        } else {
          const float dt = sigma_next - sigma;
          std::vector<float> d1(n_lat), x_pred(n_lat);
          for (std::size_t i = 0; i < n_lat; ++i) {
            d1[i] = (latents[i] - p[i]) / sigma;
            x_pred[i] = latents[i] + d1[i] * dt;
          }
          const std::vector<float> p2 = eval_model(x_pred, sigma_next, sigma_next * 1000.0f);
          for (std::size_t i = 0; i < n_lat; ++i) {
            const float d2 = (x_pred[i] - p2[i]) / sigma_next;
            latents[i] = latents[i] + 0.5f * (d1[i] + d2) * dt;
          }
        }
      } else if (r.sampler == VkSampler::kDpmpp2m) {
        if (sigma_next == 0.0f) {
          latents = p;
        } else {
          const double t = -std::log(static_cast<double>(sigma));
          const double t_next = -std::log(static_cast<double>(sigma_next));
          const double h = t_next - t;
          const float ratio = static_cast<float>(static_cast<double>(sigma_next) / static_cast<double>(sigma));
          const float phi1 = static_cast<float>(-std::expm1(-h));
          if (s == 0 || prev_h == 0.0) {
            for (std::size_t i = 0; i < n_lat; ++i) latents[i] = ratio * latents[i] + phi1 * p[i];
          } else {
            const float rr = static_cast<float>(prev_h / h);
            const float c1 = 1.0f + 0.5f / rr;
            const float c2 = 0.5f / rr;
            for (std::size_t i = 0; i < n_lat; ++i) {
              const float d_corr = c1 * p[i] - c2 * prev_pred[i];
              latents[i] = ratio * latents[i] + phi1 * d_corr;
            }
          }
          prev_pred = p;
          prev_h = h;
        }
      } else if (r.sampler == VkSampler::kEulerAncestral) {
        if (sigma_next == 0.0f) {
          latents = p;
        } else {
          const double sd = static_cast<double>(sigma_next) * (1.0 + (static_cast<double>(sigma_next) / static_cast<double>(sigma) - 1.0));
          const float r_down = static_cast<float>(sd / static_cast<double>(sigma));
          const float one_m_r = 1.0f - r_down;
          const double a_n = 1.0 - static_cast<double>(sigma_next);
          const double a_d = 1.0 - sd;
          const double alpha_ratio = a_d > 0.0 ? (a_n / a_d) : 1.0;
          const double var = std::max(0.0, static_cast<double>(sigma_next) * sigma_next - sd * sd * alpha_ratio * alpha_ratio);
          const float noise_std = static_cast<float>(std::sqrt(var));
          const float ar_f = static_cast<float>(alpha_ratio);
          const std::uint64_t step_seed = r.seed + static_cast<std::uint64_t>(s) * 0x9e3779b97f4a7c15ull + 1ull;
          const std::vector<float> eps = r.step_noise ? r.step_noise(step_seed, n_lat) : default_step_noise(step_seed, n_lat);
          for (std::size_t i = 0; i < n_lat; ++i) {
            const float x_down = r_down * latents[i] + one_m_r * p[i];
            latents[i] = ar_f * x_down + noise_std * eps[i];
          }
        }
      } else if (r.sampler == VkSampler::kResMultistep) {
        if (sigma_next == 0.0f) {
          latents = p;
        } else {
          const double t = -std::log(static_cast<double>(sigma));
          const double t_next = -std::log(static_cast<double>(sigma_next));
          const double h = t_next - t;
          const float eh = static_cast<float>(std::exp(-h));
          const double phi1_d = -std::expm1(-h) / h;
          if (s == 0 || prev_h == 0.0) {
            const float c1 = static_cast<float>(h * phi1_d);
            for (std::size_t i = 0; i < n_lat; ++i) latents[i] = eh * latents[i] + c1 * p[i];
          } else {
            const double phi2_d = (1.0 - phi1_d) / h;
            const double c2 = -prev_h / h;
            const double b2 = phi2_d / c2;
            const double b1 = phi1_d - b2;
            const float w1 = static_cast<float>(h * b1);
            const float w2 = static_cast<float>(h * b2);
            for (std::size_t i = 0; i < n_lat; ++i) latents[i] = eh * latents[i] + w1 * p[i] + w2 * prev_pred[i];
          }
          prev_pred = p;
          prev_h = h;
        }
      }

      if (has_mask) blend_inpaint(latents, z0, r.noise, r.mask, lh, lw, sigma_next);
      report("denoise", s + 1, steps);
    }
    out.denoise_s = now_s() - t0;
    out.latents = std::move(latents);
  }

  if (r.on_latents) r.on_latents(out.latents);
  if (r.decode) {
    const double t0 = now_s();
    report("vae", 0, 1);
    const VaeDecodeStats vs = vae->decode(out.latents.data(), lh, lw, out.rgb);
    out.vae_s = now_s() - t0;
    out.vae_tiled = vs.tiled;
    out.vae_tile_rows = vs.tile_rows;
    report("vae", 1, 1);
  }
  return out;
}

}  // namespace mi::vk
