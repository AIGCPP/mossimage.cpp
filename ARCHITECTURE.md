# Why MossInfer works this way

A caller supplies the weights, quality tier and generation settings. The engine can move weights, split
work and reuse results to fit a smaller GPU. Those choices must preserve the requested computation.
The useful review question is what a caller could observe if one of those choices changed.

The CUDA [CLI](src/tools/cli/cmd_generate.cpp) drives the pipeline directly. The [server](tools/server/main.cpp)
uses the public [C API](include/mossinfer/mossinfer.h), whose [adapters](src/api/) translate to the same
[pipeline](src/pipeline/pipeline.cpp). A [component session](src/pipeline/session.h) lets a host drive the
sampling loop while sharing the engine's models, memory plan and job gate. Vulkan and HIP ship separately.

## Model files and adapters

Kernels assume specific tensor shapes. The [model checks](src/weights/supported_model.h) use the architecture
and tensor headers so fine-tunes work even when class names or file hashes change. Check ranks, products, offsets,
packed sizes and scales before allocating or reading. Opening a FIFO as weights can hang a launcher. Keep
user paths behind the [regular-file checks](src/util/regular_file.h), including metadata queries on Windows.
See the [container](tests/unit/test_safetensors.cpp) and [quantized layout tests](tests/unit/test_quant_format.cpp).

File size can be a poor predictor of live memory. For example, the [DiT loader](src/models/moss_dit/moss_dit.cpp)
expands INT8 globals and text-embedder linears to bf16. It drops their row scales and keeps the up and gate
weights adjacent for fusion. Check mixed files against `Planner.ShapesFromIndexAccountsForDequantizedExtraLinears` in
[test_planner.cpp](tests/unit/test_planner.cpp). [GGUF](src/pipeline/gguf_dit.h) is converted once to a native
format. A reader holds a shared lock while using the file so a concurrent sweep cannot evict it.

[LoRA placement](src/models/lora/lora.h) trades extra compute for cheap strength changes. Side branches
leave the base untouched. A merge needs pristine weights or a reload when the strength changes to avoid
accumulating deltas. Try A → B → A and compare with a fresh A. Check [runtime and baked scaling](tests/unit/test_lora_format.cpp)
and the requantization warning on an affected INT8 merge.

## Prompt and image conditioning

The [tokenizer](src/tokenizer/prompt_tokens.h) applies the chat template before truncation to match the
official pipeline. Trimming the raw prompt first changes the closing tokens. A hit in the
[embedding cache](src/pipeline/embedding_cache.h) bypasses the encoder, so the key must identify the actual
tokens, length limit, encoder weights and numerics. Vision placeholders can be identical for different
images. Check the [patch and grid identity](tests/unit/test_qwen35_vision.cpp), including a text-only run
after a vision run. A partial cache file must never become visible to another process.

Three inputs that look like reference images enter at different stages. [Vision](src/models/qwen35_vision/vision_encoder.h)
replaces prompt tokens. [Edit references](tests/unit/test_edit_references.cpp) prefill DiT keys and values.
[Control](src/models/control/control.h) widens the input embedder and supplies clean latents, with zeros for
absent or inactive channels as in training. Check the first step on either side of a window and the next
request with the reference removed. For inpainting, [image and mask geometry](src/pipeline/pipeline_image.h)
must stay aligned through resizing, binarization and projection to the latent grid.

## Planning and memory

The [planner](src/planner/planner.h) compares feasible placements using model workspace queries. Computing
sizes twice would let the estimate drift from the allocation. Persistent weights and temporary activations
grow from opposite ends of one [arena](src/runtime/device_arena.h). Count what is live together at each
phase, including retained weights, staging, graph storage and scratch on the appropriate device or host.
The explicit VRAM cap includes the CUDA context. A mode's host target can be exceeded when necessary.
An explicit host limit is binding. Check the [budget sweep and held allocations](tests/unit/test_planner.cpp).

Keeping the text encoder on the GPU saves warm transfers. Streaming DiT blocks lets a smaller device finish
the same image. Test a boundary where one more block stops fitting. Compare [streamed and resident DiT
outputs](tests/unit/test_dit_stream.cpp) and [encoder outputs](tests/unit/test_qwen35_text_stream.cpp) bit
for bit on the same build and device. A lower budget can cost time without changing quality.

## Streams, jobs and reuse

[Pinned slots](src/runtime/pinned_ring.h) overlap disk reads, copies and compute. A slot becomes writable
after its copy completes. The destination remains live until its last consumer finishes. Arena rollback
only moves a host cursor. Follow the event or stream order across reuse, including exceptions after a
partial enqueue. See [the vision rollback fix](https://github.com/AIGCPP/mossimage.cpp/commit/927626a758ce5dd9165dd18e14a9104cb4637942).

The [job gate](src/runtime/job_gate.h) serializes work per engine. Closing a run must exclude new calls
before waiting for the old one, and cancellation belongs to the running job. Check [concurrent endings](tests/unit/test_job_gate.cpp)
and the first generation after cancellation. A cancelled generation still returns a result with timings.
A CUDA failure can require freeing the engine. For caller-owned device tensors, trace [both stream
handoffs](src/runtime/exchange.h) and check the entire mapped range on the selected device.

## Denoising and numerical accuracy

The [initial noise](src/pipeline/samplers/initial_noise.h) reproduces seed and batch layout. Per-step noise
has its own generator. The [sampler](src/pipeline/sampler.h) combines predictions in velocity or denoised
space according to the algorithm. Reordering equivalent expressions can change rounding on every step.
Use the [driver's reference](src/pipeline/samplers/sampler_driver.h) and [schedule tests](tests/unit/test_sampler_schedules.cpp)
to distinguish bit-exact checks from bounded error. Compare the first divergent intermediate before judging a final PNG.

Guidance windows use the step within the active pass. A corrector can make another model call in that
same step. Compare the [component row selection](src/pipeline/row_select.h) with the [full generation
trace](tests/unit/test_component_gpu.cpp). Check a short prompt alongside a long one. A too-small
[maximum sequence length](src/core/varlen.h) can silently drop the tail of a kernel launch.

## Kernels and caches

The [fused bf16 block](src/models/moss_dit/dit_block_fused.h) avoids materializing intermediates but keeps
their rounding points. A different cuBLASLt algorithm can change accumulation order even at the same
precision. The [self-check](src/pipeline/hardware_profile.h) validates routes for this hardware and library.
Check an unvalidated shape that takes the unfused path, including its larger workspace.

[Two-level FP16](src/kernels/fp16_2lvl/fp16_2lvl.h) deliberately trades some accuracy for
throughput. Row scaling bounds the operands and periodic promotion to fp32 limits the partial sum.
Changing the chunk length changes that bound. Check extreme rows as well as typical images and keep this
option out of `reference`. For [quantized blocks](src/models/moss_dit/dit_block_quant.h), follow the
actual format of each linear through packing, accumulation and rescaling. A single file can mix formats.

Two caches have different correctness rules. A [CUDA graph](src/models/moss_dit/dit_graph.h) captures
addresses and arguments. Replaying it requires the same bindings, row lengths, skip sets and kernel route.
The optional [step cache](src/pipeline/accel/accel.h) intentionally approximates later blocks using the last
full evaluation. A newly active row or changed control window can invalidate that reuse. Check the
[disabled path and window boundaries](tests/unit/test_accel.cpp) and the [reported quality settings](src/pipeline/quality_report.h).

## Image output

The [VAE](src/models/flux2_vae/flux2_vae.h) keeps global attention in the untiled head. Its tail uses
overlapping input bands for convolutions and counts each owned row once for whole-image GroupNorm.
Per-tile statistics would change the image with the memory budget. Check [byte equality at tile boundaries](tests/unit/test_flux2_vae.cpp)
against an untiled decode in the same mode. Cross-implementation reference comparisons have their own tolerances.
When comparing pixels, exclude file metadata. When reviewing [PNG metadata](src/pipeline/png_writer.h), check
both text formats for prompt suppression and model names for local directory leakage.

## Public interfaces

An old binary supplies its own buffer sizes. Preserve offsets and enum values, read and write only the
recognized `struct_size`, and default absent trailing fields. Check [old callers](tests/c/test_abi_compat.c)
and [frozen layouts](tests/c/test_abi_layout.c). The [versioning rules](docs/integration.md#versioning)
distinguish binary, caller-visible and server protocol changes.

Launchers use [file inspection](src/api/file_inspect.h) without CUDA. A dry run with `mi_check` can
initialize CUDA but must leave files untouched. A first GGUF check can succeed without a plan because
conversion has yet to establish the native sizes. See [dry-run tests](tests/unit/test_c_api_check.cpp).

The [server](docs/server-protocol.md) is a local sidecar. The launcher decides which paths the caller may
use. Invalid parameters fail before acceptance. A later image decoding failure belongs in the accepted
job's `done` event. Match responses by ID and terminal events to jobs, including on cancellation.
Slow clients and abandoned jobs must not leave
unbounded queues or live mappings. Check [protocol ordering](tests/server/test_protocol.py) and
[shared-memory ownership and cleanup](tests/server/test_shm.py).

## Hardware and distribution

Trace support from the [build](cmake/modules/) through the [probe](src/backend/probe.cpp) to dispatch and
the reported tier. Volta and Turing lack instructions used by newer kernels. Their separate builds can
resolve unset attention to exact. [NVFP4](cmake/modules/nvfp4.cmake) requires both the specialised kernels
and a supported device. An explicitly requested unsupported mode needs a clear refusal.

[Vulkan](vulkan/) and [HIP](hip/) are separate programs with different feature sets. For a shared change,
follow the inputs each one actually uses. Compare the affected intermediate with that backend's reference.
Vulkan software checks and HIP device compilation leave real hardware performance untested.

The [cuBLASLt shim](src/backend/cublaslt_shim.cpp) lets probing work without a usable library and supports
both bundled and system packages. Exporting the shim can intercept the loaded library's own calls.
Check [installed packages](.github/scripts/check_package.py), including the CMake consumer. The
[release gate](.github/scripts/release_gate.sh) checks the tagged commit on main because PR CI may have
tested a different merge commit.
