// Samplers for the HIP backend, ported from src/pipeline/samplers/sampler_kernels.cu. All arithmetic is fp32 with the
// same rounding order as the CUDA kernels; coefficients are evaluated on the device and copied back once per run.
#pragma once

#include <hip/hip_runtime_api.h>

#include <cstdint>
#include <string>
#include <vector>

namespace mi::hip::sampler {

enum class Kind { kEuler, kAb2, kEulerAncestral, kHeun, kDpmpp2m, kDpmpp2mSde, kErSde, kResMultistep };

Kind parse(const std::string& name);  // throws std::invalid_argument for an unknown name
const char* name(Kind kind);
bool stochastic(Kind kind);
bool uses_denoised(Kind kind);  // true when the model prediction must be converted from velocity to x0
int coefficients_per_step(Kind kind);
bool needs_eta(Kind kind);

// Per-step coefficients for `sigmas` (steps + 1 values) on the device, returned to the host.
std::vector<float> coefficients(Kind kind, const std::vector<float>& sigmas, float eta, hipStream_t stream);

// The DiT head is [hw, 128] while the sampler works on [128, hw]; these kernels do the transposed read.
void bf16_to_float(const std::uint16_t* in, float* out, std::int64_t n, int c, int hw, hipStream_t stream);
void copy_float(const float* in, float* out, std::int64_t n, hipStream_t stream);
void bf16_velocity(const std::uint16_t* cond, const std::uint16_t* uncond, float cfg, float* out, std::int64_t n,
                   int c, int hw, hipStream_t stream);
void euler_denoised(float* x, const float* den, float sigma, float dt, std::int64_t n, hipStream_t stream);
void velocity_euler(float* x, const float* v, float h, std::int64_t n, hipStream_t stream);
void velocity_to_denoised(const float* x, const float* v, float sigma, float* out, std::int64_t n, hipStream_t stream);
void cfg_denoised(const float* x, const float* vc, const float* vu, float sigma, float cfg, float* out,
                  std::int64_t n, hipStream_t stream);
// Skip-layer guidance: CUDA's slg_velocity / slg_denoised, in that order and with the same fp32 rounding.
void slg_velocity(float* pred, const float* cond, const float* skipped, float scale, std::int64_t n, hipStream_t stream);
void slg_denoised(const float* x, const float* vc, const float* vs, float sigma, float scale, float* out,
                  std::int64_t n, hipStream_t stream);
void ab2(float* x, const float* v, const float* v_prev, float h, float a, float b, std::int64_t n, hipStream_t stream);
void ancestral(float* x, const float* den, const float* noise, float ratio, float keep, float alpha, float renoise,
               float s_noise, std::int64_t n, hipStream_t stream);
void heun_predict(const float* x, const float* den, float s, float dt, float* d, float* x2, std::int64_t n,
                  hipStream_t stream);
void heun_correct(float* x, const float* d, const float* x2, const float* den2, float s_next, float dt,
                  std::int64_t n, hipStream_t stream);
void dpm2m(float* x, const float* den, const float* old, float c1, float c2, float a, float q, std::int64_t n,
           hipStream_t stream);
void dpm2m_sde(float* x, const float* den, const float* old, const float* noise, float c1, float c2, float c3,
               float s_next, float c_noise, float s_noise, std::int64_t n, hipStream_t stream);
void er_sde(float* x, const float* den, const float* old, float* dd, const float* old_dd, const float* noise, int stage,
            float c1, float c2, float s2, float div2, float s3, float div3, float alpha, float s_noise,
            float c_noise, std::int64_t n, hipStream_t stream);
void res_multistep(float* x, const float* den, const float* old, float e, float h, float b1, float b2,
                   std::int64_t n, hipStream_t stream);

}  // namespace mi::hip::sampler
