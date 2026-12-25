# Contributing

Start with the relevant section of [Why MossInfer works this way](ARCHITECTURE.md). It links each design
decision to its implementation and regression tests. The [review rules](AGENTS.md#code-review-rules) cover
the guarantees shared across modules.

## Build and test

For the CUDA engine, use CUDA 12.4 or newer in the 12.x series, or CUDA 13.x, with CMake ≥ 3.28 and Ninja.
Use GCC ≥ 12 and GoogleTest on Linux or a Visual Studio 2022 x64 developer prompt on Windows. CUDA 12
release presets target 12.8 or newer. The standalone [Vulkan](docs/vulkan.md#building) and
[HIP](docs/hip.md#building) builds have their own requirements.

For a Linux development build, start with the CPU tests. These need the CUDA toolkit to build but no GPU
to run. The `dev` preset targets compute capability 8.9. For another target, add
`-DCMAKE_CUDA_ARCHITECTURES=<cc>` at configure time. See the [release presets](README.md#backends-and-releases)
for Volta, Turing and Windows.

```sh
cmake --preset dev && cmake --build --preset dev
CUDA_VISIBLE_DEVICES="" ctest --preset dev -L '^cpu$'
```

For GPU work, select the affected tests. These commands list GPU cases without the `golden` label, then
run the step-cache arithmetic and reuse tests on synthetic inputs.

```sh
ctest --preset dev -N -L '^gpu$' -LE '^golden$'
ctest --preset dev -L '^gpu$' -LE '^golden$' -R '^GpuAccel\.'
```

- The [test labels](cmake/modules/test_labels.cmake) describe the data and device requirements. An unfiltered
  run includes `golden` tests that read `tests/golden/**/*.npy`. These files are absent from a fresh checkout
  and some cases fail without them. CUDA 12 release test presets also exclude `bitexact_cu13`, which uses
  the CUDA 13.4 reference.
- For model-backed tests, set `MOSS_WEIGHTS` to the directory containing `base/` and `sft/`. For the C examples
  and server GPU tests, pass `-DMOSSINFER_TEST_WEIGHTS="$MOSS_WEIGHTS"` when configuring. Some tests use
  `MOSS_COMMUNITY_MODELS` or specific fixtures. Read the skip messages and say which cases actually ran.
- CI builds the release packages. It runs the CUDA presets' CPU and package checks, exercises Vulkan on
  Linux with lavapipe and checks HIP device compilation. It has no physical GPU. A kernel, planner or
  pipeline change needs a run on the affected hardware, identified in the PR. If you lack that hardware,
  open a draft and identify the run you need help with.

## Branches

Branch from `main` and name the branch for the kind of change: `feat/`, `fix/`, `perf/`, `refactor/`, `docs/`, `ci/`,
`test/`, and `release/X.Y.Z` for a version bump. Open a draft pull request to run CI on work in progress.

## Commits

Use `area: what changes` in the imperative, without a final period. Areas include `cuda`, `kernels`, `pipeline`,
`planner`, `weights`, `quantize`, `capi`, `server`, `cli`, `sm75`, `sm70`, `vulkan`, `hip`, `build`, `ci`, `release`,
`docs`, `tests`.

```
vulkan: count the DiT's weights in --vram-budget with every block streamed
capi: report the preload's plan before its first phase
```

The body says why, and what the change costs in speed or memory if anything.

## Pull requests

`main` takes changes through pull requests only. Small changes are squash-merged with the pull request's title as the
commit subject. A branch whose commits each build and tell a story (a new backend, a series of kernels) is merged
with a merge commit.

Explain the constraint behind the change and which behaviour must stay the same. For a fix, give a case
that fails before and passes after. For a new path, compare it with the path it replaces and exercise a
boundary case. For example, force the planner to stream one more block. Compare the output bytes with
the resident run and check that peak arena use fits the new plan. For an interface change, show how
an older caller behaves. When a design decision changes, update its rationale and the test that protects it.

### Performance and quality

Preserve the speed of existing paths. For a hot path, report before and after s/step and peak VRAM.
Include end-to-end or phase time when the work happens outside denoising, and host RAM if data moved there.

- Give both revisions and a reproducible command. Keep the GPU, build flavour, model files, seed, prompt,
  resolution, sampler, steps, tier, memory budget and other settings fixed except for the change under test.
- Separate cold starts from warm runs and distinguish cache hits from misses. Report warmups, repeat count,
  spread and how you measured the peak. Compare like statistics. A process peak and an arena peak measure
  different things.
- Check outputs with the affected path's existing test or reference. For an exact change, compare the
  relevant tensors or pixels. For an intentional approximation, name the baseline, metric and observed
  error, and check the default path with the option off.

## Releases

Maintainers release from `main`. A `release/X.Y.Z` pull request bumps `MI_VERSION_*` in
`include/mossinfer/mossinfer.h` and the version strings in the docs. After it merges and CI passes on `main`, a signed
`vX.Y.Z` tag on the merge commit starts `.github/workflows/release.yml`, which builds, checks and publishes the
packages. `vX.Y.Z-rcN` tags publish pre-releases. Release tags cannot be moved or deleted.
