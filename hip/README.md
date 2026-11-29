# HIP backend

MOSS-Image's native kernels for AMD GPUs through ROCm 7, and the same sources through HIP's NVIDIA headers, which run them on a CUDA device with a scalar leaf for checking. It is its own CMake project; the engine's build does not include this directory, and nothing here needs CUDA on AMD. `moss-infer-hip` is the standalone CLI: it accepts the `moss-infer generate` flags this backend runs, with the engine's tokenizer, noise, schedule and PNG writer compiled in, so a seed gives the same inputs as on CUDA. The release package installs it together with the `moss-server-hip` sidecar (below).

| Target | Compiler | Leaf (`mma_leaf.h`) |
|---|---|---|
| `gfx1100` (RDNA3) | ROCm clang | rocWMMA, `v_wmma_f32_16x16x16_bf16` |
| `gfx1200`, `gfx1201` (RDNA4) | ROCm clang | rocWMMA, `v_wmma_f32_16x16x16_bf16` |
| `gfx1035` (RDNA2) | ROCm clang | `v_dot2_f32_f16` on bf16 converted to fp16; `v_dot4_i32_i8` for the INT8 GEMM |
| `nvidia` | nvcc with HIP's NVIDIA headers | scalar: the exact bf16*bf16 product in fp32, then add, K ascending |

RDNA2 has no matrix cores and no bf16 instructions: `mma_leaf.h` converts bf16 operands to fp16 on load and accumulates with fp16 dot products, `int8_gemm.hip` uses a VALU tile with `V_DOT4_I32_I8`, and the DiT's attention uses `sage_attn_gfx103x.hip` (int8 Q/K and fp16 V) instead of the WMMA-only int8 SageAttention. Runtime dispatch checks the selected device's architecture (`device_is_rdna2()` for the DiT kernels, `Device::info().arch` for the VAE's operand precision).

An AMD build holds a code object for each architecture in `HIP_TARGET` (a CMake list) and runs on those only; `gfx1103;gfx1035` produces one exe for both. It needs ROCm 7 at run time (`libamdhip64.so.7`). The `mma_leaf.h`-based DiT block kernels (`block_kernels.hip`) launch one wave (32 threads) per workgroup and depend on that wavefront lockstep; other kernels choose their own tile sizes and thread counts. On Windows, clang-cl's `/Fo` makes the ROCm driver duplicate one architecture's code object under every target name, so the CMake compile rule is changed to use `-o`.

## Features

- `--tier high` / `--tier reference` are requests, not dtype overrides: `reference` asks for bf16 GEMMs and exact attention where the file allows, `high` for the file's own GEMMs. An INT8 ConvRot DiT runs its INT8 kernels (native gfx11 WMMA intrinsics or RDNA2 dot-product kernels) under either tier
- Runtime LoRA on all four DiT GEMMs, fused into the base GEMM's fp32 accumulator before bf16 rounding. `--lora` is repeatable with a per-file `--lora-scale`; adapters on one site are concatenated into one higher-rank side branch
- Euler keeps its original bit-checked path; `ab2`, `euler_ancestral`, `heun`, `dpmpp_2m`, `dpmpp_2m_sde`, `er_sde` and `res_multistep` are also available (stochastic samplers use a host RNG, so they are not bit-identical to CUDA)
- `--preview <png> [--preview-every N]` writes a fitted linear latent-preview PNG without decoding
- A process-local embedding cache reuses prompt sequences across `--then-prompt` follow-ups; an all-hit request skips the text encoder
- `--time-embedding FILE` installs a distill bundle's fp32 replacement step embedder
- `--init-image FILE [--strength X] [--resize crop|fit|stretch] [--mask FILE]` runs img2img/inpainting: the image is VAE-encoded, the schedule truncated by strength, and the initial latent mixes image and noise; the mask is downsampled to the latent grid and blended every step
- `--hires WxH|<scale> [--hires-strength X] [--hires-steps N]` decodes, Lanczos-upscales, re-encodes and refines in a second pass
- `--cfg-truncation X` and `--step-cache fbcache --step-cache-threshold T` are opt-in and off by default
- `--slg-layers "22" [--slg-scale S] [--slg-start X] [--slg-stop X]` runs skip-layer guidance like CUDA's: a third cond row with those blocks skipped on the steps in `[start, stop)`, added to the prediction by `scale * (cond - skipped)`. Off by default; `--eta` / `--s-noise` default to CUDA's 1.0 for the stochastic samplers
- INT8 SageAttention-style attention: u8 probabilities on matrix-core devices, int8 Q/K with fp16 V on RDNA2
- UTF-8 prompts, single-file `--dit`/`--te`/`--vae` overrides, ComfyUI's `model.diffusion_model.` / `diffusion_model.` tensor prefixes, StarNodes-style INT8 ConvRot globals dequantized to bf16 on load via `_quantization_metadata`. Flags needing CUDA-only machinery (control, references, GGUF, dataspace) are accepted but print a no-effect notice.

## Usage

```bat
moss-infer-hip generate --model <bundle> --dit <file> --te <file> --vae <file> ^
  --prompt "..." --tier high --steps 30 --cfg 4 [options] -o out.png
```

`--model` supplies the tokenizer and configs; the weight arguments are optional single-file overrides. Progress goes to stderr (`step N/M  S s/step`, `wrote <path>`, a CUDA-style summary); `--json-report` writes the CUDA report layout with `followups` for `--then-prompt` (also when a follow-up fails); exit codes are 0, 1 (failure), 2 (usage, including a bad `--resize` or a mismatched `--mask`, even when detected after loading an image) and 130 (Ctrl-C).

`moss-server-hip` is the same engine behind the CUDA server's JSON-lines protocol v2 ([docs/server-protocol.md](../docs/server-protocol.md)): `moss-server-hip [--version] [--parent-pid <pid>]` speaks one JSON request per line on stdin/stdout. It implements `hello`, `load`, `generate`, `preload`, `release`, `cancel`, `status`, `unload`, `inspect`, `check` and `shutdown` with the same request/response/event shapes and error codes; `plan`, `progress` (the phases the HIP engine reports), `preview` and `done` carry the same fields, and `done.report` is the CLI's report layout. Capabilities that need CUDA-only machinery (control adapters, reference images, vision references, components, GGUF, dataspace, distill bundles) are reported false and their parameters are rejected as `invalid_params` (`distill` is refused by `generate`, though `--time-embedding` accepts a distill bundle's step embedder through `load`). Like the CUDA server it keeps one resident engine: `preload` loads the text encoder, VAE and DiT and later generations with the same model configuration reuse them; `release` frees the device memory but keeps the engine, so the next generation reloads without another `load`. Enabling CFG, SLG or FBCache after the weights are resident forces a reload so the DiT's activation budget includes the extra row/snapshots; turning them off only leaves spare room. HIP has no in-memory DiT copy path, so `release` reports `host_copy_bytes` 0 and `dit_host_copy` false (the weight files stay in the OS page cache). `unload` also drops the tokenizer and embedding cache. `--parent-pid` and the stdout/stderr framing behave as in the CUDA server.

### Memory and weight reads

Safetensors tensors use positional, overlapped reads on Windows (no shared file position, so reader threads keep several reads in flight) and `pread` elsewhere; the text encoder's embedding table is mapped read-only. `MI_HIP_DIRECT_IO` opens weight files with `FILE_FLAG_NO_BUFFERING` (cold loads only; slower on a warm cache; unsupported filesystems silently fall back; a final partial sector stays buffered). `--direct-io` / `--buffered-io` override that environment on Windows; on Linux they have no effect (unbuffered reads are Windows-only).

`--mode min_memory` keeps zero DiT blocks resident and uses a minimum-memory tiled VAE; `balanced` / `max_speed` (default) keep as many blocks as fit. With a `--vram-budget` that leaves blocks out, INT8 ConvRot blocks are read into an 8 x 16 MiB pinned ring and copied into a device slot while the previous block computes: pinned host memory drops from ~4.6 GiB to 128 MiB plus one reused 108 MiB staging block, with bit-identical results for file-backed INT8 ConvRot blocks (the same bytes are staged into the device slot). bf16 blocks still keep full pinned copies (the staging buffer is allocated before the first block is packed), but the measured streamed-vs-resident comparison above covers INT8 ConvRot models.

### VAE tiling

The report's `decode.planned_tiled` is the plan before any fallback, and its DiT precision/source describe the file's actual dtype rather than the requested tier. Counters the HIP engine does not expose (the DiT stream's bytes/copy/stall) are `null`, not fabricated zeros.

The decoder runs a full frame by default and retries in exact bands on failure; `--vae-tiled` requests bands up front. Band decoding computes GroupNorm over the whole image, so there are no tile seams; `hip_vae_check` validates byte-identical output against the full decode for the golden cases and architectures it covers (a checked result, not a universal guarantee).

| Variable | Effect |
|---|---|
| `MI_HIP_VAE_BAND_TILE_PX` | band height in image pixels (default 512) |
| `MI_HIP_VAE_FP16`, `MI_HIP_VAE_FP16_ACT` | gfx1035: one fp16 operand per MAC / fp16 activation buffers (both default on); `=0` restores TF32 / fp32 |
| `MI_HIP_VAE_BF16`, `MI_HIP_VAE_BF16_ACT` | gfx11/gfx12: one bf16 operand per MAC / bf16 activation buffers (both default on); `=0` restores TF32 / fp32 |
| `MI_HIP_VAE_ATTN_PIECES`, `MI_HIP_VAE_PROFILE` | 3-piece attention in round-0/TF32 builds (NVIDIA check builds and AMD with `MI_HIP_VAE_FP16=0`/`MI_HIP_VAE_BF16=0`; ignored by the one-product fp16/bf16 paths); per-op timings |

On gfx1035 the fp16 path is about 50x faster than four-piece TF32; on gfx1103 at 512x512 the bf16 path takes 0.3 s instead of 1.0 s. Accumulation, GroupNorm statistics, conv_out and RGB8 rounding stay fp32, so full and banded decodes remain byte-identical in each mode.

## Files

| File | |
|---|---|
| `hip_block.h`, `block_kernels.hip` | One DiT block's kernels and launches: RMSNorm with modulation, GEMMs (plain, gated residual, SiTU-GLU), QK norm with RoPE, varlen attention, operand packing. Checked against host replays by the tools below. |
| `gemm_tile.h` | The per-wave GEMM walk shared by the kernels: fragment loads with zero-padded tails, K-ascending walk, tile order, epilogues and launch helpers. |
| `dit_kernels.h`, `dit_kernels.hip` | The DiT's other ops: linears with bias, the text refiner's un-modulated RMSNorm, SiLU, SiTU-GLU over `[hidden \| gate]`. |
| `dit.h`, `dit.cpp` | The whole DiT (below), including FBCache and file-backed block streaming. |
| `mma_leaf.h`, `bf16_leaf.h`, `device_math.h` | The 16x16x16 leaves (gfx11 WMMA, raw gfx11 bf16 WMMA, RDNA2 dot products, NVIDIA scalar) and bf16 conversions / rounded fp32 operations. |
| `sampler.h`, `sampler.hip` | The non-Euler sampler kernels and coefficient computation. |
| `latent_preview.h`, `latent_preview.hip`, `preview_coefficients.h` | The fitted linear latent-preview projection/resample and the CUDA-generated coefficient table. |
| `lora.h`, `lora.cpp`, `lora.hip` | Runtime multi-file LoRA factors and the fused side-branch GEMM. |
| `embedding_cache.h` | Process-local LRU of text embeddings for `--then-prompt`. |
| `time_embedding.h/.cpp`, `time_embedding_kernels.h`, `time_embedding.hip` | Distill-bundle replacement step embedder (fp32 MLP and modulation matvecs). |
| `vae.h`, `vae.cpp` | FLUX.2 VAE decoder: latents [128, h, w] to RGB8 [16h, 16w, 3]; exact band tiling and a cost-based tile planner. |
| `vae_encoder.h/.cpp`, `encoder_kernels.h/.hip` | VAE encoder for img2img/inpainting/hires: RGB8 to normalized latents. |
| `vae_kernels.h`, `vae_kernels.hip` | Decoder kernels: fp32 accumulation with TF32/fp16/bf16 operands and matching activation storage; exact GroupNorm statistics. |
| `runtime.h`, `runtime.cpp` | `mi::hip`: device listing and choice, device and pinned host buffers, streams, events, error checks. |
| `safetensors.h/.cpp`, `npy.h`, `half.h` | Host-only: the safetensors reader (one file or a sharded directory), the `.npy` reader/writer, fp16/bf16 conversions. |
| `weights_test_seams_stub.cpp` | Host-only stub of the weights module's test seams for the image file reader. |
| `text_encoder.h/.cpp`, `te_kernels.h/.hip`, `te_dequant.h/.hip` | Qwen3.5 text encoder, its kernels and device/host INT8 ConvRot dequantization. |
| `generate.h/.cpp` | Text to image: VAE first, text encoder, DiT loop with CFG, img2img/inpaint/hires passes, VAE decode; explicit VRAM budgets are checked before the first step. |
| `tools/moss_infer_hip.cpp` | The standalone CLI and its JSON report; shares the engine's tokenizer, noise, schedule, PNG writer and image utilities. |
| `check_device.sh` | Static check of an AMD device build from its assembly and code object. |

## Building

`ROCM_PATH` is the ROCm 7 root holding `include/hip` and `lib/llvm`, as a CMake cache variable or in the environment. `tools/hip_vae_check` also needs zlib (`zlib1g-dev` or `zlib-devel`).

```sh
cmake -S hip -B build-hip-amd -G Ninja "-DHIP_TARGET=gfx1103;gfx1035"   # any ROCm list; dual-arch builds run on both
cmake --build build-hip-amd -j4
cpack --config build-hip-amd/CPackConfig.cmake  # mossinfer-<version>-linux-hip-x86_64.tar.gz
cmake -S hip -B build-hip-nvidia -G Ninja -DHIP_TARGET=nvidia     # CMAKE_CUDA_ARCHITECTURES, default 89
cmake --build build-hip-nvidia -j4
build-hip-amd/hip_check --list    # the devices HIP sees and whether this build runs on each
build-hip-amd/moss-infer-hip --model MODEL --prompt "..." -o out.png [--size WxH] [--steps N]
```

On Windows, `hip\build-win.bat` loads the MSVC environment, discovers the TheRock SDK with `rocm-sdk path --root` (or `ROCM_PATH`), configures with Ninja (`MI_HIP_WERROR=OFF`, tools off) and copies `moss-infer-hip.exe`, `moss-server-hip.exe` plus `amdhip64*.dll`, `rocm_kpack.dll` and `amd_comgr.dll` into the repository's `dist\`. `HIP_TARGET` defaults to `gfx1103;gfx1035`; intermediates stay in the git-ignored `build\windows-msvc-hip-gfx1035-gfx1103\`, beside the CUDA build directories (the suffix follows `HIP_TARGET`).

Warnings are errors by default (`MI_HIP_WERROR`); the Windows driver turns them off. An AMD build compiles each kernel's device code again per architecture. The static check (`check_device.sh`, Unix hosts only) runs only for the matrix-core architectures in `HIP_TARGET` — `gfx103x` is excluded — and only on `block_kernels.hip`, `dit_kernels.hip`, `te_kernels.hip` and `vae_kernels.hip`: it reads each source's assembly and code object for expected WMMA counts, wave/workgroup size 32, no scratch, spills or dynamic stack, and no undefined symbols. gfx103x's dot-product and quantizer kernels have no WMMA counts to check and are verified by their dedicated tools instead. The executables find `libamdhip64` in `$ROCM_PATH/lib` in the build tree and on the installed RUNPATH (`/opt/rocm/lib`). Checks exit 0 on success, 1 on failure and 2 when no device runs this build.

## Runtime

`mi::hip::Device(index)` makes a device current; `index < 0` takes the first device this build runs on. `DeviceBuffer` and `HostBuffer` (page-locked, the source of asynchronous copies) free their memory when destroyed; `Stream` is non-blocking; `Event` records, waits across streams and times. Every failing HIP call throws `std::runtime_error` naming the call and error string; kernel launches check the launch the same way. Kernel entry points take device pointers to bf16 bits (`std::uint16_t`) and a stream, launch asynchronously and allocate nothing; operands are 16-byte aligned with row strides that are multiples of 8 elements.

## DiT

`dit.h` runs MOSSImageTransformer with the op order and rounding of the engine's CUDA forward: the time embedding (a float64 sinusoid on the host, then the bf16 MLP and modulations), the video embedder, the text refiner once per prompt, the 42 blocks over the rows' joint sequences `[video_r | text_r]`, and the head. Rows skipping a block run as separate varlen batches; the RoPE table is a kernel using the engine's expressions. CFG and the Euler step belong to the caller; a forward beyond `kMaxRunRows` (61506 joint tokens) is refused.

bf16 blocks use the packed path (weights packed on the host at load, ~216 MiB per block); INT8 ConvRot blocks use `int8_block` (~109 MiB per block). `DitOptions::device_budget` caps weight memory; blocks past it stream from the safetensors file into an 8 x 16 MiB pinned ring and two device slots, each copy waiting for the block that last used its slot. Without a budget every block is resident; streaming does not change a bit of the result. Activations at 1024x1024 with a 62-token and a 10-token prompt take about 0.7 GiB. The refiner's norm follows torch's reduce order for its row count; GEMMs accumulate in fp32 with K ascending, so sums can differ in the last bit before rounding.

## Implementation notes

- `int8_leaf.h` uses raw `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` intrinsics, not rocWMMA: each lane holds a whole 16-byte K-step, accumulator element `e` is row `2*e + lane/16`, column `lane % 16`.
- On matrix-core devices the INT8 and bf16 GEMMs share an LDS-staged software-pipelined 128x128 tile (512-thread 2x2 fragment grid for shallow K, 128-thread 4x4 for deep K); RDNA2 uses a 64x64 / 256-thread bf16 tile and a 128x128 / 256-thread VALU INT8 tile.
- Attention evaluates `Sᵀ = K·Qᵀ` and `Oᵀ = Vᵀ·Pᵀ` in 128-query / 64-key tiles with u8 probabilities in registers; Q/K/V offsets come from `cu_seqlens` on device. V padding contributes nothing to PV: the RDNA2 path zeroes masked V explicitly in its LDS staging, and the matrix-core int8 path gives those keys zero probability (integer `0 * garbage = 0`).
- The text encoder's INT8 ConvRot weights dequantize to bf16 on the host or device via the same radix-4 H4 butterfly stages (`dequant_fast.h`, `te_dequant.hip`), O(g log g) instead of O(g²). `MI_HIP_TE_EXACT_DEQUANT` selects the slower bit-exact reference; `MI_HIP_TE_DEVICE_DEQUANT=0` and `MI_HIP_TE_PACKED_GEMM` select the alternative GEMM paths.
- The DiT attention head stride is the head dimension (128), not the full residual width; the LoRA delta is added before the base GEMM's bf16 rounding, not after.
- Grids that scale with token count are chunked to stay within driver limits; partial M tiles are padded and launch errors are checked. `MI_HIP_OP_TIME` prints a per-op DiT timing breakdown.
- The text encoder's raw INT8 layer bytes are read from the safetensors file into the pinned layer staging at encode time, not pinned as a whole ~10 GiB host image at load time. This keeps device-addressable memory free on APUs for the DiT's resident blocks. Both the one-shot CLI and the server still release the encoder's device buffers after each encode, so they do not compete with sampling; rebuilding it for the next prompt costs about 5 s, far less than the seconds saved per step on a long generation. `MI_HIP_KEEP_TE_RESIDENT=1` keeps it across runs instead, for very short generations. Both paths produce identical images.

## Checks and benchmarks

Run the standalone checks on a device this build targets (`MOSSINFER_HIP_TOOLS=ON`, off in `build-win.bat`):

- `hip_check` — runtime smoke test; `hip_int8_gemm_check`, `hip_bf16_gemm_check`, `hip_int8_attn_probe`, `hip_attn_probe` — kernels against host references
- `hip_vae_check` — decoder kernels against host replays, golden latents against reference PNGs (PSNR / identical bytes), non-square decodes, size limits; golden PNGs need zlib (`MI_HIP_VAE_NO_ZLIB` builds without them)
- `hip_fused_quant_check` — fused SiTU-GLU + ConvRot quantizer against the two separate ops (byte-identical)
- `hip_dit_run` — the DiT loop on a golden case; it fails below cosine 0.99988 on step 0 or 0.95 on the final latent, on a NaN, and (with `--expect`) on any bit difference from a saved run
- Benchmarks: `hip_int8_gemm_bench`, `hip_bf16_gemm_bench`, `hip_rotate_quantize_bench`, `hip_lora_info`, `hip_te_profile`, `hip_dequant_fast_check` — device-dependent throughput / shape / timing reports, not correctness gates
- Build-test-only debug switches (accepted by the standalone check tools, not by `moss-infer-hip` or `moss-server-hip`): `MI_ATTN_QKV`, `MI_I8ATTN_BACKEND`, `MI_I8ATTN_BENCH`, `MI_I8ATTN_DEBUG`, `MI_I8ATTN_DEQ`

Known gfx1103 limitation: the `exact` sub-checks of `hip_check`, `hip_dit_kernel_check`, `hip_te_kernel_check` and `hip_vae_check` fail at baseline on near-zero outputs by about one bf16 ULP (checked against the CUDA backend's images, both HIP builds score about the same PSNR). This is a device math-library/compiler rounding difference, not a regression; their non-exact sub-checks and the INT8/fused-quant/dequant checks are gates. `hip_vae_check`'s one-product `piece_gemm`/softmax and 16-bit output paths are covered indirectly by the golden decode, not yet by dedicated KAT cases.
