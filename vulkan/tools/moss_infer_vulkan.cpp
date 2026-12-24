// moss-infer-vulkan: standalone text-to-image, img2img, and inpainting program on the Vulkan backend.
// Needs neither CUDA nor an NVIDIA driver, only a Vulkan 1.2+ driver (Vulkan 1.3 + VK_KHR_cooperative_matrix for
// Tensor Core / WMMA acceleration). Supports BF16 and INT8 ConvRot DiTs, LoRA/LoHa/LoKr merging, multiple samplers
// and schedulers, exact tiled VAE decoding, and img2img / inpainting.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "generate.h"
#include "lora.h"
#include "mossinfer/mossinfer.h"
#include "npy.h"
#include "pipeline/pipeline_image.h"
#include "pipeline/png_writer.h"
#include "pipeline/rng_torch_compat.h"
#include "pipeline/samplers/initial_noise.h"
#include "pipeline/samplers/schedules.h"
#include "runtime.h"
#include "tokenizer/prompt_tokens.h"
#include "tokenizer/qwen_bpe.h"
#include "util/path.h"
#include "util/regular_file.h"
#include "vae.h"

namespace {

namespace fs = std::filesystem;
using namespace mi;

constexpr int kMaxSide = 4096;
constexpr std::int64_t kMaxPixels = 4'200'000;
constexpr int kMaxSteps = 10000;
constexpr std::int64_t kMaxSeed = std::int64_t{1} << 53;
constexpr double kMaxVramBytes = static_cast<double>(std::uint64_t{1024} << 30);

constexpr const char* kUsage =
    "usage: moss-infer-vulkan --model <bundle_dir> --prompt <text> [-o <out.png>] [--latent-out <latents.npy>]\n"
    "                         [--dit <file.safetensors>] [--negative <text>] [--size <W>x<H>] [--width N] [--height N]\n"
    "                         [--steps N] [--cfg X] [--shift X] [--seed N|-1] [--skip-layers \"22\"] [--max-seq N]\n"
    "                         [--sampler euler|ab2|heun|dpmpp_2m|euler_ancestral|res_multistep]\n"
    "                         [--scheduler moss|simple|normal|karras|exponential|beta|sgm_uniform]\n"
    "                         [--lora <file>[:scale]]... [--lora-scale X]\n"
    "                         [--init-image <png|jpg>] [--strength X] [--mask <png|jpg>] [--resize crop|fit|stretch]\n"
    "                         [--tier reference|high] [--device N] [--kernels coop|coop-f16|plain]\n"
    "                         [--vram-budget GiB] [--vae-tile px] [--no-metadata] [--quiet]\n"
    "       moss-infer-vulkan --list-devices | --version | --help\n";

struct Args {
  fs::path model, dit, out_png, out_latent, init_image, mask;
  std::string prompt, negative;
  bool have_prompt = false, metadata = true, quiet = false, list = false, help = false, version = false;
  int width = 1024, height = 1024, steps = 50, max_seq = 4096, device = -1, vae_tile = 0;
  double cfg = 3.0, shift = 5.0, strength = -1.0;
  std::uint64_t vram_budget = 0;
  std::int64_t seed = 42;
  std::vector<int> skip = {22};
  std::string kernels, tier, sampler = "euler", scheduler = "moss", resize = "crop";
  std::vector<vk::LoraSpec> loras;
};

[[noreturn]] void usage(const std::string& what) { throw std::invalid_argument(what); }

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

std::vector<int> layers(const std::string& v) {
  std::vector<int> out;
  std::size_t at = 0;
  while (at < v.size()) {
    const std::size_t comma = v.find(',', at);
    std::string item = v.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
    const std::size_t first = item.find_first_not_of(' ');
    if (first != std::string::npos) {
      item = item.substr(first, item.find_last_not_of(' ') - first + 1);
      const int l = int32("--skip-layers", item);
      if (l < 0 || l >= vk::kDiTLayers) usage("--skip-layers takes block indices in [0, 41]");
      out.push_back(l);
    }
    if (comma == std::string::npos) break;
    at = comma + 1;
  }
  return out;
}

std::uint64_t vram_bytes(const std::string& flag, double gib) {
  if (!std::isfinite(gib) || gib <= 0) usage(flag + " must be a finite positive number.");
  const double bytes = gib * static_cast<double>(std::uint64_t{1} << 30);
  if (!(bytes <= kMaxVramBytes)) usage(flag + " must be at most 1024 GiB.");
  if (bytes < static_cast<double>(std::uint64_t{1} << 20)) usage(flag + " must be at least 1 MiB.");
  return static_cast<std::uint64_t>(bytes);
}

vk::LoraSpec parse_lora_spec(const std::string& v) {
  // Support "<path>:<strength>" when trailing part after ':' parses as a finite float and the file itself doesn't exist.
  if (!fs::exists(util::path_from_utf8(v))) {
    const std::size_t colon = v.rfind(':');
    if (colon != std::string::npos && colon > 1) {
      try {
        const double s = number("--lora", v.substr(colon + 1));
        return {util::path_from_utf8(v.substr(0, colon)), static_cast<float>(s)};
      } catch (const std::invalid_argument&) {
      }
    }
  }
  return {util::path_from_utf8(v), 1.0f};
}

Args parse(const std::vector<std::string>& argv) {
  Args a;
  for (std::size_t i = 1; i < argv.size(); ++i) {
    const std::string& f = argv[i];
    if (f == "--no-metadata") { a.metadata = false; continue; }
    if (f == "--quiet") { a.quiet = true; continue; }
    if (f == "--list-devices") { a.list = true; continue; }
    if (f == "-h" || f == "--help") { a.help = true; return a; }
    if (f == "--version") { a.version = true; return a; }
    if (i + 1 >= argv.size()) usage(f + " needs a value");
    const std::string& v = argv[++i];
    if (f == "--model") a.model = util::path_from_utf8(v);
    else if (f == "--dit") a.dit = util::path_from_utf8(v);
    else if (f == "--prompt") a.prompt = v, a.have_prompt = true;
    else if (f == "--negative") a.negative = v;
    else if (f == "-o" || f == "--output") a.out_png = util::path_from_utf8(v);
    else if (f == "--latent-out") a.out_latent = util::path_from_utf8(v);
    else if (f == "--init-image") a.init_image = util::path_from_utf8(v);
    else if (f == "--mask") a.mask = util::path_from_utf8(v);
    else if (f == "--strength") a.strength = number(f, v);
    else if (f == "--resize") a.resize = v;
    else if (f == "--sampler") a.sampler = v;
    else if (f == "--scheduler") a.scheduler = v;
    else if (f == "--lora") a.loras.push_back(parse_lora_spec(v));
    else if (f == "--lora-scale") {
      if (a.loras.empty()) usage("--lora-scale must follow --lora");
      a.loras.back().strength = static_cast<float>(number(f, v));
    } else if (f == "--size") {
      const std::size_t x = v.find('x');
      if (x == std::string::npos) usage("--size takes <W>x<H>");
      a.width = int32("--size", v.substr(0, x));
      a.height = int32("--size", v.substr(x + 1));
    }
    else if (f == "--width") a.width = int32(f, v);
    else if (f == "--height") a.height = int32(f, v);
    else if (f == "--steps") a.steps = int32(f, v);
    else if (f == "--cfg") a.cfg = number(f, v);
    else if (f == "--shift") a.shift = number(f, v);
    else if (f == "--seed") a.seed = integer(f, v);
    else if (f == "--skip-layers") a.skip = layers(v);
    else if (f == "--max-seq") a.max_seq = int32(f, v);
    else if (f == "--device") a.device = int32(f, v);
    else if (f == "--kernels") a.kernels = v;
    else if (f == "--vram-budget") a.vram_budget = vram_bytes(f, number(f, v));
    else if (f == "--vae-tile") a.vae_tile = int32(f, v);
    else if (f == "--tier") {
      if (v != "reference" && v != "high") usage("moss-infer-vulkan supports --tier reference or high");
      a.tier = v;
    }
    else usage("unknown or unsupported flag " + f);
  }
  if (a.list) return a;
  if (a.model.empty() || !a.have_prompt) usage("--model and --prompt are required");
  if (a.out_png.empty() && a.out_latent.empty()) usage("at least one of -o / --latent-out is required");
  if (a.device < -1) usage("--device takes a device index, or -1 for the first usable device");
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
  if (a.cfg < 0 || a.shift <= 0) usage("CFG must be finite and nonnegative; shift must be finite and positive.");
  if (a.seed < -1 || a.seed >= kMaxSeed) usage("Seed must be -1 (random) or an integer from 0 to 2^53-1 (browser-safe range).");
  if (a.max_seq < 1 || a.max_seq > static_cast<int>(tok::kMossMaxSequenceLength)) {
    usage("Maximum text length must be between 1 and 4096.");
  }
  if (!a.kernels.empty() && a.kernels != "coop" && a.kernels != "coop-f16" && a.kernels != "plain") {
    usage("--kernels takes coop, coop-f16 or plain");
  }
  if (a.vae_tile < 0 || (a.vae_tile > 0 && a.vae_tile % 8 != 0)) {
    usage("--vae-tile must be 0 (auto) or a positive multiple of 8");
  }
  if (!a.mask.empty() && a.init_image.empty()) usage("--mask requires --init-image");
  if (a.strength >= 0.0) {
    if (a.strength <= 0.0 || a.strength > 1.0) usage("--strength must be in (0, 1]");
  } else {
    a.strength = a.init_image.empty() ? 1.0 : 0.75;
  }
  (void)vk::parse_vk_sampler(a.sampler);
  (void)pipeline::parse_scheduler(a.scheduler);
  (void)pipeline::parse_resize_mode(a.resize);
  return a;
}

int list_devices() {
  const std::vector<vk::DeviceInfo> devices = vk::list_devices();
  if (devices.empty()) std::printf("no Vulkan devices\n");
  for (const vk::DeviceInfo& d : devices) {
    std::printf("device %u: %s [%04x:%04x]%s\n", d.index, d.name.c_str(), d.vendor_id, d.device_id,
                d.discrete ? " discrete" : "");
    if (!d.unusable_reason.empty()) {
      std::printf("  unusable: %s\n", d.unusable_reason.c_str());
    } else {
      const std::string no_coop = vk::no_coop_reason(d.caps);
      std::printf("  kernels: %s%s; vae: %s; int8-coop: %s\n",
                  vk::block_path_name(vk::default_block_path(d.caps)),
                  no_coop.empty() ? "" : (" (no coop: " + no_coop + ")").c_str(),
                  vk::vae_path_name(vk::default_vae_path(d.caps)),
                  d.caps.coop_int8 ? ("16x16x" + std::to_string(d.caps.coop_int8_k)).c_str()
                                   : ("no (" + d.caps.coop_int8_reason + ")").c_str());
    }
  }
  return 0;
}

int run(const Args& a) {
  vk::Device device(a.device);
  const vk::Capabilities& caps = device.info().caps;
  const vk::BlockPath path = a.kernels.empty() ? vk::default_block_path(caps) : vk::block_path_from_name(a.kernels);
  if (path == vk::BlockPath::kCoop && !caps.coop_bf16) {
    throw std::invalid_argument(device.info().name + " cannot run --kernels coop: " + caps.coop_bf16_reason);
  }
  if (path == vk::BlockPath::kCoopF16 && !caps.coop_f16) {
    throw std::invalid_argument(device.info().name + " cannot run --kernels coop-f16: " + caps.coop_f16_reason);
  }
  const std::string no_coop = vk::no_coop_reason(caps);
  std::fprintf(stderr, "vulkan: device %u, %s; kernels: %s%s; vae: %s\n", device.info().index,
               device.info().name.c_str(), vk::block_path_name(path),
               no_coop.empty() ? "" : (" (no coop: " + no_coop + ")").c_str(),
               vk::vae_path_name(vk::vae_path_for(caps, path)));

  const tok::Tokenizer tokenizer = tok::Tokenizer::load(a.model / "tokenizer" / "tokenizer.json");
  vk::GenerateRequest g;
  g.model_dir = a.model;
  g.dit_path = a.dit;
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
  } else {
    std::random_device rd;
    seed = std::uniform_int_distribution<std::uint64_t>(0, (std::uint64_t{1} << 32) - 1)(rd);
  }
  g.width = static_cast<std::uint32_t>(a.width);
  g.height = static_cast<std::uint32_t>(a.height);
  g.seed = seed;
  g.noise = pipeline::initial_noise(pipeline::NoiseLayout::kOfficial, seed, vk::kDiTLatentChannels, a.height / 16, a.width / 16);

  const pipeline::SchedulerKind sched_kind = pipeline::parse_scheduler(a.scheduler);
  const vk::VkSampler sampler_kind = vk::parse_vk_sampler(a.sampler);
  pipeline::Schedule schedule = pipeline::make_schedule(sched_kind, a.steps, {a.shift, 1.0});
  if (!a.init_image.empty()) {
    const pipeline::ResizeMode rmode = pipeline::parse_resize_mode(a.resize);
    const pipeline::Image raw = pipeline::load_image(a.init_image, 3);
    const pipeline::Image sized = pipeline::resize_to(raw, a.width, a.height, rmode);
    g.init_rgb = sized.pixels;
    if (!a.mask.empty()) {
      const pipeline::Image mraw = pipeline::load_image(a.mask, 1);
      const pipeline::Image msized = pipeline::resize_to(mraw, a.width, a.height, rmode);
      g.mask = pipeline::latent_mask(msized, a.height / 16, a.width / 16);
    }
    const int start = pipeline::strength_start_step(schedule.num_steps(), a.strength);
    if (start >= schedule.num_steps()) usage("--strength is too small for this step count (0 steps remaining)");
    schedule.sigmas.erase(schedule.sigmas.begin(), schedule.sigmas.begin() + start);
    schedule.timesteps.erase(schedule.timesteps.begin(), schedule.timesteps.begin() + start);
  }

  g.sigmas = schedule.sigmas;
  g.timesteps = schedule.timesteps;
  g.sampler = sampler_kind;
  g.official_euler = (sched_kind == pipeline::SchedulerKind::kMoss && sampler_kind == vk::VkSampler::kEuler);
  g.cfg = static_cast<float>(a.cfg);
  for (const int l : a.skip) g.uncond_skip.set(static_cast<std::size_t>(l));
  g.vram_budget = a.vram_budget;
  g.vae_tile = static_cast<std::uint32_t>(a.vae_tile);
  g.decode = !a.out_png.empty();
  g.step_noise = [](std::uint64_t s, std::size_t n) { return rng::torch_cpu_randn(s, static_cast<std::int64_t>(n)); };

  std::unique_ptr<vk::LoraMerger> lora_merger;
  if (!a.loras.empty()) {
    lora_merger = std::make_unique<vk::LoraMerger>(a.loras);
    for (const std::string& w : lora_merger->warnings()) std::fprintf(stderr, "warning: %s\n", w.c_str());
    if (!a.quiet) std::fprintf(stderr, "vulkan: loaded %d LoRA adapter(s) from %zu file(s)\n", lora_merger->matched_adapters(), a.loras.size());
    g.merge_bf16 = [lm = lora_merger.get()](const std::string& mod, std::uint16_t* w, std::int64_t n, std::int64_t k, std::uint16_t* b) {
      lm->merge_bf16(mod, w, n, k, b);
    };
    g.merge_int8 = [lm = lora_merger.get()](const std::string& mod, std::int8_t* q, float* sc, std::int64_t n, std::int64_t k, int grp) {
      lm->merge_int8(mod, q, sc, n, k, grp);
    };
  }

  if (!a.out_latent.empty()) {
    g.on_latents = [&](const std::vector<float>& latents) {
      vk::npy::save(a.out_latent, "<f4", {vk::kDiTLatentChannels, a.height / 16, a.width / 16}, latents.data(),
                    latents.size() * sizeof(float));
    };
  }
  double last = 0;
  if (!a.quiet) {
    g.progress = [&](const char* stage, int done, int total) {
      const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
      if (std::string_view(stage) == "denoise" && done > 0) {
        std::fprintf(stderr, "denoise %d/%d %.2f s\n", done, total, now - last);
      } else if (done == 0) {
        std::fprintf(stderr, "%s\n", stage);
      }
      last = now;
    };
  }

  vk::GenerateResult r;
  try {
    r = vk::generate(device, path, g);
  } catch (const std::invalid_argument& e) {
    throw std::runtime_error(e.what());
  }
  if (!a.out_png.empty()) {
    std::vector<pipeline::PngText> text;
    if (a.metadata) {
      pipeline::GenerationMetadata m;
      m.engine_version = std::to_string(MI_VERSION_MAJOR) + "." + std::to_string(MI_VERSION_MINOR) + "." +
                         std::to_string(MI_VERSION_PATCH);
      m.tier = r.dit_quantized ? "high" : "reference";
      m.models.push_back({"bundle", util::path_utf8(util::path_key(a.model).filename()), ""});
      m.prompt = a.prompt;
      m.negative_prompt = a.negative;
      m.sampler = vk::vk_sampler_name(sampler_kind);
      m.scheduler = pipeline::scheduler_name(sched_kind);
      m.steps = static_cast<int>(g.timesteps.size());
      m.cfg = a.cfg;
      m.shift = a.shift;
      m.seed = seed;
      m.width = a.width;
      m.height = a.height;
      m.extra.emplace_back("noise_layout", pipeline::noise_layout_name(pipeline::NoiseLayout::kOfficial));
      m.extra.emplace_back("backend", std::string("vulkan ") + vk::block_path_name(path) +
                                          (r.dit_quantized ? " int8" : " bf16"));
      text = pipeline::generation_text_chunks(m);
    }
    pipeline::write_png_rgb8(a.out_png, r.rgb, static_cast<int>(r.width), static_cast<int>(r.height), text);
  }
  if (!a.quiet) {
    std::fprintf(stderr,
                 "done: seed %llu; text encoder %.1f s, DiT load %.1f s (%d/42 resident%s), denoise %.1f s (%.2f s/step), "
                 "VAE %.1f s (%s%s)\n",
                 static_cast<unsigned long long>(seed), r.text_encoder_s, r.dit_load_s, r.dit_resident_blocks,
                 r.dit_quantized ? (", " + std::to_string(r.dit_int8_blocks) + " INT8").c_str() : "",
                 r.denoise_s, r.denoise_s / static_cast<double>(g.timesteps.size()), r.vae_s, r.vae_path.c_str(),
                 r.vae_tiled ? (", tiled " + std::to_string(r.vae_tile_rows) + " px").c_str() : "");
  }
  return 0;
}

int run_main(const std::vector<std::string>& argv) {
  Args a;
  try {
    a = parse(argv);
  } catch (const std::invalid_argument& e) {
    if (e.what()[0] != '\0') std::fprintf(stderr, "moss-infer-vulkan: %s\n", e.what());
    std::fputs(kUsage, stderr);
    return 2;
  }
  if (a.help) { std::fputs(kUsage, stdout); return 0; }
  if (a.version) {
    std::printf("moss-infer-vulkan %d.%d.%d\n", MI_VERSION_MAJOR, MI_VERSION_MINOR, MI_VERSION_PATCH);
    return 0;
  }
  try {
    return a.list ? list_devices() : run(a);
  } catch (const std::invalid_argument& e) {
    std::fprintf(stderr, "moss-infer-vulkan: %s\n", e.what());
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "moss-infer-vulkan: %s\n", e.what());
    return 1;
  }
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

int wmain(int argc, wchar_t** argv) {
  std::vector<std::string> utf8;
  for (int i = 0; i < argc; ++i) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, nullptr, 0, nullptr, nullptr);
    std::string s(n > 0 ? static_cast<std::size_t>(n) : 1, '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, s.data(), n, nullptr, nullptr);
    s.pop_back();
    utf8.push_back(std::move(s));
  }
  return run_main(utf8);
}
#else
int main(int argc, char** argv) { return run_main(std::vector<std::string>(argv, argv + argc)); }
#endif
