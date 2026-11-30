# Quantized models on sm_75: status

A build configured with `-DMOSSINFER_SM75=ON` runs all three quality tiers on Turing (compute capability 7.5):
bf16 `reference`, INT8 `high` and 4-bit `turbo`. This page records what each tier actually runs on this architecture
and the kernels behind it; [sm75.md](sm75.md) has the build, the full kernel table and the performance numbers.

## What the tiers mean

| Tier | Weights | Attention | What the loaded DiT must be |
|---|---|---|---|
| `reference` | bf16, exact | `exact` | a bf16 DiT and text encoder |
| `high` | INT8 ConvRot (W8A8), or the bundle's bf16 GEMMs | `q8_fp16` by default (8-bit QK with native DP4A); `exact` on explicit request | an INT8 ConvRot DiT **file**, or the bf16 DiT — with the default `q8_fp16` the bf16 bundle runs `high` too |
| `turbo` | INT4 ConvRot (`convrot_w4a4`) or NVFP4 | `q8_fp16` by default | an INT4 DiT file (NVFP4 needs an RTX 50) |

`planner::resolve_tier` (`src/planner/planner.cpp`) fixes the combination from the tier, the loaded files and the
device:

- An unset `attention` picks the first of `kTierAttention = {q8_fp8, q8_fp16}` the device/build runs. Turing has its
  own `q8_fp16` kernel, so it picks `q8_fp16`: QK uses native DP4A and there is no e4m3 MMA, so `q8_fp8` is refused.
  Volta has no 8-bit kernel and keeps the explicit `exact` fallback.
- Tier `high` with an **explicit** `exact` attention on a bf16 DiT is "the Reference configuration" and is refused;
  with the default `q8_fp16` the bf16 bundle runs `high`.
- Tier `turbo` accepts only a 4-bit file; NVFP4 is refused on every non-Blackwell GPU.
- An explicit 8-bit `attention` the GPU or build cannot run is refused with the reason naming it.

The `q8_fp16` pre-pass stages q/k/v for every token, so at large latents its plan can exceed the dedicated-VRAM arena;
the planner then refuses the plan unless the caller asks for `attention=exact`.

## What already works on sm_75

Measured on an RTX 2080 8 GiB with the SFT bundle (`balanced`), this branch:

| Configuration | DiT file | Denoise, 256^2, 8 steps | Denoise, 1024^2, 2 steps | Device peak |
|---|---|---|---|---|
| `reference` | bf16 bundle | 7.50 s (0.94 s/step) | 8.60 s (4.3 s/step) | 6.37 GiB |
| `high` | INT8 ConvRot, 5.04 GB | **0.99 s (0.12 s/step)** | **5.18 s (2.54 s/step)** | 5.27 GiB |
| `turbo` | INT4 ConvRot, 2.83 GB | 1.14 s (0.14 s/step) | 5.16 s (2.57 s/step) | 3.06 GiB |

- The INT8 GEMMs are native tiled `__dp4a` GEMMs, not the sm_80 tensor-core MMA, with the dequantize+bias,
  gated-residual and SiTU-GLU epilogues under `src/kernels/sm75/int8_gemm_sm75.cu`. One tile configuration,
  **64x32x128** (BM x BN x BK), fits Turing's 64 KiB of shared memory, so forcing another tile is refused
  (`check_sm75_tile`). The int32 accumulation and the epilogues are bit-exact.
- `q8_fp16` attention is a Turing kernel (`src/kernels/sm75/attention_q8_sm75.cu`), not the Volta or Ampere
  SageAttention path: q and k are quantized per row in a pre-pass (amax/127), **QK^T uses native DP4A** (four signed
  byte MACs per instruction), v becomes fp16 and P·V uses the existing `m16n8k8` path. It reuses the exact kernel's
  skeleton — 64 queries per CTA, 4 warps, 16 rows per warp, 32 keys per tile, fp32 online softmax. `q8_fp8` stays
  refused (no e4m3 MMA on Turing). This is a bandwidth/footprint path on Turing: its DP4A QK does the same MACs per
  instruction as the fp16 MMA it replaces, so at 256^2 and 1024^2 it is within noise of exact attention
  (0.96 vs 0.94 s/step; 4.39 vs 4.30 s/step). Tier `high` now also runs on a **bf16 DiT** (`high: DiT bf16,
  q8_fp16 attention`), matching the exact path at cosine 0.9986 at 256^2 and running at 1024^2.
- INT4 weights stay packed and are unpacked into the INT8 GEMM (`quant4/w4a8_decode.cu`), so `turbo` is correct on
  Turing (about 1.5x the INT8 step in the planner's price, not a native 4-bit MMA).
- `moss-infer quantize` runs on an 8 GiB Turing card: the 5B DiT became a 5.04 GB INT8 ConvRot file in 49 s
  (252 GEMMs quantized, 0 kept bf16). `moss-infer quantize --format int4` writes the Turbo tier's `convrot_w4a4`
  format: packed W4 (`[N, K/2]`, even column the low nibble), a per-row f32 scale, 256-column rotation groups and
  `_quantization_metadata` (`format_version 1.0`, per-layer `convrot_w4a4`, `convrot_groupsize 256`,
  `quant_group_size 64`). `--recipe mse` (default) uses comfy-kitchen's clipping-ratio search, `--recipe rtn` uses
  absmax; LoRA merging and `--keep-bf16` work as for INT8, and K must be a multiple of 256. The 2.83 GB file takes
  55 s with `rtn` and 283 s with `mse`; dequantized weights match a published community `convrot_w4a4` file at
  cosine 0.9993, bf16 tensors are bit-identical, and the file loads and runs `tier turbo` on Turing.
- Runtime LoRAs run as an **fp32 side branch**, not as an offline merge: the A/B/t/Δ GEMMs use cuBLASLt fp32, Δ is
  rounded once to bf16 and added inside the INT8 DP4A GEMM's epilogue, so the ConvRot weights need no requantization
  and a strength change costs no reload. The bf16 `reference` tier uses the same fp32 side-branch path on bf16
  modules. `turbo` (INT4 ConvRot) with LoRA is refused up front, with the reason and the `high`/`reference`
  alternatives named; control adapters need the fused sm_80+ LoRA kernels and are refused too.
- The VAE stays fp32 SIMT either way (see `docs/sm75.md`).

## Remaining work (app side)

MossStudio decides what to download and which tiers to show. A Turing card should be able to run `quantize` (engine
CLI) or fetch INT8/INT4 files, and the tier selector should enable `high`/`turbo` when one is loaded. The engine side
of the INT4 writer, 8-bit attention and runtime LoRA is done; no engine tier rule special-cases sm_75 any more.

## Test matrix

- `sm75_check int8` (existing) plus a `quantize` -> load -> generate round trip for INT8 and INT4 at 256^2 and 1024^2.
- `high`/`turbo` with `--attention exact` and `q8_fp16` (the default): same prompt and seed, check the report's tier
  line and `quality.gpu_arch`.
- LoRA: `--tier reference`, `--tier high --lora` (fp32 side branch, no requantization warning), `--tier turbo --lora`
  (clear refusal).
- Regression: `sm75_check` all cases, and the OFF build (`MOSSINFER_SM75=OFF`) still compiles and passes.
