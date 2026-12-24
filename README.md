# MossInfer (`mossimage.cpp`)

A native C++/CUDA inference engine for MOSS-Image (5B DiT, Qwen3.5-9B vision-language text encoder, FLUX.2 VAE), with no PyTorch or Python at run time. It plans memory against the GPU it finds and streams the model when it does not fit.

Version 2.4.0. The primary target is the official MOSS-Image Base and SFT models on RTX 30 series and newer NVIDIA GPUs, with an INT8 DiT recommended for everyday use. Community file formats and older or non-CUDA GPUs are supported as secondary targets; other models are refused ([supported models](#supported-models)).

## Capabilities

- **Generation and editing:** text-to-image, img2img, inpainting, hires fix, reference-image editing (`moss-edit-lora` edit adapters, including baking into INT8 DiTs via `moss-infer quantize --lora`), Qwen3.5 vision-tower references (C API and `moss-server`), and colour/depth control adapters.
- **Quality tiers:** `reference` (bf16, exact), `high` (loaded DiT GEMMs with 8-bit attention; `--bf16-fast` accelerates unquantized bf16 DiTs via 2-level FP16 on `sm_80+`, 1.41× faster on RTX 5090 at 29.05 dB PSNR) and `turbo` (4-bit DiT: INT4 ConvRot, or NVFP4 on RTX 50). An INT8 DiT with `high` is the everyday choice: 2.5× the bf16 speed on an RTX 5090, in 40 % less VRAM ([performance](docs/integration.md#performance)). Under `max_speed`, GPUs with sufficient VRAM keep the Qwen3.5-9B text encoder resident in VRAM (`18 ms` warm encode, 0 GiB pinned host RAM, bit-identical).
- **Adapters and accelerators:** runtime LoRAs (PEFT, kohya, LyCORIS LoHa/LoKr, full deltas), few-step distill bundles, and opt-in lossy accelerators (`fbcache` step cache, CFG truncation; [docs/accelerators.md](docs/accelerators.md)).
- **Integration surfaces:** `moss-infer` CLI, `libmossinfer` C library ([docs/c-api.md](docs/c-api.md)) and `moss-server` JSON-lines sidecar ([docs/server-protocol.md](docs/server-protocol.md)). Upgrading from 1.x: [migration](docs/integration.md#migrating-from-1x).

```sh
moss-infer generate --model MOSS-Image/sft --dit moss_image_sft_int8_convrot.safetensors --tier high \
  --prompt "a red apple on a wooden table" -o apple.png
```

## Backends and releases

Prebuilt packages (with `SHA256SUMS`) are published on [GitHub Releases](https://github.com/AIGCPP/mossimage.cpp/releases). Every CUDA flavour ships both a full archive (bundled cuBLASLt) and a smaller `-system-cuda` archive.

| Target | Packages / presets | Scope | Details |
|---|---|---|---|
| NVIDIA Ampere+ (`sm_80`, `sm_89`, `sm_120`) | Linux & Windows, CUDA 12 / 13 (`linux-cuda13`, `linux-cuda12`, `windows-msvc-cuda13`, `windows-msvc-cuda12`) | Primary: all tiers (`reference`, `high`, `turbo`; NVFP4 on RTX 50), editing, vision references, control adapters, LoRAs | [docs/integration.md](docs/integration.md#support-status) |
| NVIDIA Turing (`sm_75`, e.g. RTX 20xx / T4) | Windows CUDA 13 (`windows-msvc-cuda13-sm75`), or any preset with `-DMOSSINFER_SM75=ON` | All three tiers (fp16/INT8 GEMMs, `sm_75` exact attention; unset attention resolves to `exact`), img2img, inpainting, reference images, hires fix, merged LoRAs | [docs/sm75.md](docs/sm75.md) |
| NVIDIA Volta (`sm_70`, Tesla V100) | Linux CUDA 12 (`linux-cuda12-sm70`, `-DMOSSINFER_SM70=ON`) | All three tiers (fp16 exact attention, exact INT8 accumulation; unset attention resolves to `exact`), img2img, inpainting, reference images, hires fix, merged LoRAs | [docs/sm70.md](docs/sm70.md) |
| AMD ROCm 7 (Linux) | `moss-infer-hip` (`gfx1100`, `gfx1200`, `gfx1201`; validated on RX 9060 XT) | Standalone txt2img at `reference` tier (bf16) | [docs/hip.md](docs/hip.md) |
| Other GPUs (AMD, Intel, older NVIDIA) | `moss-infer-vulkan` (Linux & Windows) | Standalone Vulkan backend: bf16 and INT8 ConvRot DiTs, `coop-f16` VAE, exact tiled decode, img2img/inpainting, merged LoRAs, and 6 samplers | [docs/vulkan.md](docs/vulkan.md) |

## Benchmarks

Speed against GPU memory on an RTX 5090 at 50 steps, where down and to the left is better. `owoinfer` in the charts is an earlier name for this engine. Memory is the whole-process peak, which for ComfyUI includes models it keeps cached while memory is free. The official pipeline runs use the base model and the other runs use SFT, and samplers differ between implementations. At 2048×2048 the official pipeline runs out of memory in the VAE decode.

![Step time against peak GPU memory at 1024×1024 for owoinfer, ComfyUI and official PyTorch](assets/comparison_1024x1024.png)

![Step time against peak GPU memory at 2048×2048 for owoinfer, ComfyUI and official PyTorch](assets/comparison_2048x2048.png)

The same peaks on their own. The official PyTorch runs use bf16 only, and ComfyUI's peak is not a minimum requirement.

![Peak GPU memory at 1024×1024 and 2048×2048 for owoinfer, ComfyUI and official PyTorch](assets/comparison_peak_vram.png)

Lowest VRAM against normal use at 1024×1024. `min_memory` streams the DiT and costs about 3 % per step here. The engine runs use a 4096-token prompt and the official pipeline runs use a 282-token prompt.

![Step time against peak GPU memory at 1024×1024 in low-VRAM and normal modes for owoinfer and official PyTorch](assets/comparison_1024x1024_low_vram.png)

## Documentation

- [docs/integration.md](docs/integration.md): building the engine into an application, full support matrix, model formats and performance. Start here.
- [docs/c-api.md](docs/c-api.md): the C library, `include/mossinfer/mossinfer.h`.
- [docs/server-protocol.md](docs/server-protocol.md): `moss-server`, the JSON-lines sidecar process.
- [docs/accelerators.md](docs/accelerators.md): opt-in lossy accelerators (`fbcache`, CFG truncation).
- [docs/sm75.md](docs/sm75.md) / [docs/sm75-quantization.md](docs/sm75-quantization.md): Turing (`sm_75`) support, quantized tiers and RTX 2080 Ti benchmarks.
- [docs/sm70.md](docs/sm70.md): Volta (Tesla V100, `sm_70`) CUDA 12 build, exact INT8 accumulation, validation and performance.
- [docs/hip.md](docs/hip.md): `moss-infer-hip`, the ROCm 7 backend for AMD GPUs on Linux.
- [docs/vulkan.md](docs/vulkan.md): `moss-infer-vulkan`, the Vulkan fallback for GPUs the CUDA engine does not support.
- [CONTRIBUTING.md](CONTRIBUTING.md): build presets, testing, commit conventions and pull request guidelines.

## Build from source

Requirements: CUDA 12.x or 13.x, CMake ≥ 3.28, Ninja (Linux: GCC ≥ 12 and GoogleTest; Windows: a Visual Studio 2022 x64 developer prompt).

```sh
cmake --preset linux-cuda13 && cmake --build --preset linux-cuda13
CUDA_VISIBLE_DEVICES="" ctest --preset linux-cuda13 -L '^cpu$'
```

Other release presets: `linux-cuda12`, `linux-cuda12-sm70`, `windows-msvc-cuda13`, `windows-msvc-cuda13-sm75`, `windows-msvc-cuda12` ([docs/integration.md](docs/integration.md#getting-the-binaries)); development presets: `dev`, `dev-sccache` ([CONTRIBUTING.md](CONTRIBUTING.md)). The standard presets remain Ampere-or-newer.

## Supported models

The engine runs one architecture, MOSS-Image: the 5B DiT, the Qwen3.5-9B text encoder (with its vision tower) and the FLUX.2 VAE. It identifies a model from its configs and safetensors headers, and refuses anything else with a message naming what it found.

**Primary.** `OpenMOSS-Team/MOSS-Image-Base` and `OpenMOSS-Team/MOSS-Image-SFT` (or the ModelScope copies), and fine-tunes with the same architecture, in bf16 or with an INT8 ConvRot DiT (tier `high`, the everyday choice).

**Secondary.** These also load, on top of the primary models:

| Component | What loads |
|---|---|
| DiT file | INT8 ConvRot (including files with extra non-block INT8 linears, dequantized at load), INT4 ConvRot (tier `turbo`), NVFP4 (tier `turbo`, RTX 50 only); W4A8 GPTQ (converted via `moss-infer quantize`); GGUF Q8_0, Q6_K, Q5_K, Q4_K, Q4_0, BF16 and F16 (converted once on first load) |
| Text encoder file | INT8 ConvRot, W4A8 GPTQ |
| VAE file | FLUX.2 VAE, full or small |
| LoRAs and adapters | PEFT, kohya, LyCORIS LoHa / LoKr and full-delta LoRAs; edit adapters (`moss-edit-lora`, also bakeable into INT8 DiTs); distill LoRAs and bundles; colour and depth control adapters (Ampere or newer) |

Not supported: other OpenMOSS models (MOSS-VL, MOVA, MOSS-TTS and others), text encoders of other sizes, torchao and FP8 weights, and MLX, SDNQ, DFloat11 and PyTorch `.bin` / `.pt` files. [docs/integration.md](docs/integration.md#supported-models) lists the files and revisions, how each one loads, and what the engine says when it refuses one.

## Community and contributors

- User and developer QQ group: `1044887698` (please discuss larger changes before opening a pull request; see [CONTRIBUTING.md](CONTRIBUTING.md))

Contributors:

- [xycld](https://github.com/xycld): the engine
- [CloverIris](https://github.com/CloverIris): Turing (`sm_75`) support
- [ArchitektSpeer](https://github.com/ArchitektSpeer): Qwen3.5 vision tower and vision references
- [samyycX](https://github.com/samyycX): Volta (`sm_70`) support
- [LuXuxue](https://github.com/LuXuxue): extra non-block INT8 DiT linear loading

## License

Licensed under Apache-2.0 (`LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`).
