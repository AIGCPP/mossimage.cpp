// Device sampler kernels, ported from src/pipeline/samplers/sampler_kernels.cu. The coefficient formulas and update
// order follow the CUDA source exactly so the same seed/sigma schedule gives the same latents (stochastic samplers
// use a host-generated noise sequence, so only their deterministic parts are bit-identical).
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

#include "device_math.h"
#include "hip_block.h"
#include "sampler.h"

namespace mi::hip::sampler {
namespace {

constexpr int kThreads = 256;
constexpr float kInv200 = 1.0f / 200.0f;

unsigned blocks(std::int64_t n) {
  // Match the CUDA backend's cap (src/pipeline/samplers/sampler_kernels.cu:17-20). Every sampler kernel below is a
  // grid-stride loop, so the limit can be lowered without dropping elements or changing the iteration order.
  constexpr std::int64_t kCap = 65535LL * 8;
  std::int64_t b = (n + kThreads - 1) / kThreads;
  if (b > kCap) b = kCap;
  // Some drivers expose a smaller x-grid limit than the CUDA cap. Clamp to it: the grid-stride loop then covers the
  // same elements in the same order, so this is a safe segmentation rather than a change of results.
  int device = 0;
  const hipError_t get = hipGetDevice(&device);
  if (get == hipSuccess) {
    // The attribute does not change for a device; query it once per device instead of on every sampler launch.
    static std::mutex mutex;
    static std::map<int, int> limits;
    std::lock_guard<std::mutex> lock(mutex);
    auto it = limits.find(device);
    if (it == limits.end()) {
      int limit = 0;
      const hipError_t attr = hipDeviceGetAttribute(&limit, hipDeviceAttributeMaxGridDimX, device);
      if (attr != hipSuccess) (void)hipGetLastError();  // a probe failure is not a kernel-launch failure
      it = limits.emplace(device, attr == hipSuccess ? limit : 0).first;
    }
    if (it->second > 0 && b > it->second) b = it->second;
  } else {
    (void)hipGetLastError();
  }
  return static_cast<unsigned>(b);
}

__device__ __forceinline__ float add(float a, float b) { return a + b; }
__device__ __forceinline__ float sub(float a, float b) { return a - b; }
__device__ __forceinline__ float mul(float a, float b) { return a * b; }
__device__ __forceinline__ float divide(float a, float b) { return a / b; }
__device__ float expm1_rn(float x) { return static_cast<float>(expm1(static_cast<double>(x))); }
__device__ float t_fn(float s) { return -logf(s); }
__device__ float half_log_snr(float s) { return -logf(divide(s, sub(1.0f, s))); }
__device__ float nan0(float x) { return isnan(x) ? 0.0f : x; }
__device__ float er_scaler(float x) { return mul(x, add(expf(powf(x, 0.3f)), 10.0f)); }

__device__ float torch_sum200(const float* v) {
  constexpr int kN = 200, kLanes = 32, kVec = 4;
  float lane[kLanes];
  for (int l = 0; l < kLanes; ++l) {
    float p[kVec] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int idx = l; idx * kVec + kVec - 1 < kN; idx += kLanes)
      for (int i = 0; i < kVec; ++i) p[i] = add(p[i], v[idx * kVec + i]);
    lane[l] = add(add(add(p[0], p[1]), p[2]), p[3]);
  }
#pragma unroll
  for (int offset = kLanes / 2; offset > 0; offset >>= 1)
    for (int l = 0; l + offset < kLanes; ++l) lane[l] = add(lane[l], lane[l + offset]);
  return lane[0];
}

// Coefficient layout, identical to sampler_kernels.h.
enum { kEulCount = 2, kAncCount = 5, kHeuCount = 3, kDpmCount = 4, kSdeCount = 6, kErCount = 9, kResCount = 6 };

__global__ void coef_kernel(int kind, const float* sig, int steps, float eta, float eta1, float* c) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  for (int i = 0; i < steps; ++i) {
    const float s = sig[i], sn = sig[i + 1];
    if (kind == 0) {  // euler
      float* o = c + i * kEulCount;
      o[0] = s;
      o[1] = sub(sn, s);
    } else if (kind == 3) {  // heun
      float* o = c + i * kHeuCount;
      o[0] = s;
      o[1] = sn;
      o[2] = sub(sn, s);
    } else if (kind == 2) {  // ancestral
      float* o = c + i * kAncCount;
      o[0] = sn == 0.0f ? 1.0f : 0.0f;
      const float ratio = add(1.0f, mul(sub(divide(sn, s), 1.0f), eta));
      const float sd = mul(sn, ratio);
      const float a1 = sub(1.0f, sn), ad = sub(1.0f, sd);
      const float r2 = divide(sd, s);
      o[1] = r2;
      o[2] = sub(1.0f, r2);
      o[3] = divide(a1, ad);
      o[4] = sqrtf(sub(mul(sn, sn), divide(mul(mul(sd, sd), mul(a1, a1)), mul(ad, ad))));
    } else if (kind == 4) {  // dpm2m
      float* o = c + i * kDpmCount;
      const float t = t_fn(s), tn = t_fn(sn), h = sub(tn, t);
      o[0] = divide(expf(-tn), expf(-t));
      o[1] = expm1_rn(-h);
      o[2] = 0.0f;
      o[3] = 0.0f;
      if (i > 0) {
        const float h_last = sub(t, t_fn(sig[i - 1])), r = divide(h_last, h), q = divide(1.0f, mul(2.0f, r));
        o[2] = add(1.0f, q);
        o[3] = q;
      }
    } else if (kind == 5) {  // sde
      float* o = c + i * kSdeCount;
      o[0] = sn == 0.0f ? 1.0f : 0.0f;
      o[5] = sn;
      const float ls = half_log_snr(s), lt = half_log_snr(sn), h = sub(lt, ls), h_eta = mul(h, eta1);
      const float alpha_t = mul(sn, expf(lt)), em = -expm1_rn(-h_eta);
      o[1] = mul(divide(sn, s), expf(mul(-h, eta)));
      o[2] = mul(alpha_t, em);
      o[3] = 0.0f;
      if (i > 0) {
        const float h_last = sub(half_log_snr(s), half_log_snr(sig[i - 1]));
        o[3] = mul(mul(mul(0.5f, alpha_t), em), divide(1.0f, h_last / h));
      }
      o[4] = sqrtf(-expm1_rn(mul(mul(-2.0f, h), eta)));
    } else if (kind == 6) {  // er_sde
      float* o = c + i * kErCount;
      for (int k = 0; k < kErCount; ++k) o[k] = 0.0f;
      o[0] = sn == 0.0f ? 1.0f : 0.0f;
      const auto lam = [&](int k) { return expf(-half_log_snr(sig[k])); };
      const float ls = lam(i), lt = lam(i + 1);
      const float alpha_s = divide(s, ls), alpha_t = divide(sn, lt);
      const float r_alpha = divide(alpha_t, alpha_s), r = divide(er_scaler(lt), er_scaler(ls));
      o[8] = alpha_t;
      o[1] = mul(r_alpha, r);
      o[2] = mul(alpha_t, sub(1.0f, r));
      if (i >= 1) {
        const float dt = sub(lt, ls), step = mul(-dt, kInv200);
        float terms1[200], terms2[200];
        for (int j = 0; j < 200; ++j) {
          const float pos = add(lt, mul(static_cast<float>(j), step)), scaled = er_scaler(pos);
          terms1[j] = divide(1.0f, scaled);
          terms2[j] = divide(sub(pos, ls), scaled);
        }
        const float s_1 = mul(torch_sum200(terms1), step);
        o[4] = sub(ls, lam(i - 1));
        o[3] = mul(alpha_t, add(dt, mul(s_1, er_scaler(lt))));
        if (i >= 2) {
          const float s_u = mul(torch_sum200(terms2), step);
          o[6] = mul(sub(ls, lam(i - 2)), 0.5f);  // kErDiv3
          o[5] = mul(alpha_t, add(mul(mul(dt, dt), 0.5f), mul(s_u, er_scaler(lt))));  // kErS3
        }
      }
      o[7] = nan0(sqrtf(sub(mul(lt, lt), mul(mul(ls, ls), mul(r, r)))));
    } else if (kind == 7) {  // res
      float* o = c + i * kResCount;
      for (int k = 0; k < kResCount; ++k) o[k] = 0.0f;
      o[0] = s;
      o[1] = sub(sn, s);
      if (i > 0 && sn != 0.0f) {
        const float t = t_fn(s), t_old = t, t_next = t_fn(sn), t_prev = t_fn(sig[i - 1]);
        const float h = sub(t_next, t), c2 = divide(sub(t_prev, t_old), h);
        const float phi1 = divide(expm1_rn(-h), -h), phi2 = divide(sub(phi1, 1.0f), -h);
        o[4] = nan0(sub(phi1, divide(phi2, c2)));
        o[5] = nan0(divide(phi2, c2));
        o[2] = expf(-h);
        o[3] = h;
      }
    }
  }
}

#define GRID_LOOP(i, n)                                                                                       \
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < (n);              \
       i += static_cast<std::int64_t>(gridDim.x) * blockDim.x)

template <class F>
void launch(F kernel, std::int64_t n, hipStream_t stream) {
  if (n <= 0) return;
  kernel<<<blocks(n), kThreads, 0, stream>>>(n);
}

// Generic elementwise kernels keep the port small; each takes its arguments by value in a POD struct.
template <int kOp>
struct Args {
  float *x, *a, *b, *c, *d;
  float f0, f1, f2, f3, f4, f5, f6, f7;
  int stage;
};

__global__ void vec_kernel(const Args<0> a, std::int64_t n) {
  GRID_LOOP(i, n) { a.x[i] = add(a.x[i], mul(a.f0, a.a[i])); }
}
__global__ void bf16_velocity_kernel(const std::uint16_t* cond, const std::uint16_t* uncond, float cfg, float* out,
                                     std::int64_t n, int c, int hw) {
  GRID_LOOP(i, n) {
    const std::int64_t at = static_cast<std::int64_t>(i % hw) * c + i / hw;
    const float cv = hip_block::detail::bits_to_float(static_cast<std::uint32_t>(cond[at]) << 16);
    const float uv = hip_block::detail::bits_to_float(static_cast<std::uint32_t>(uncond[at]) << 16);
    out[i] = add(uv, mul(cfg, sub(cv, uv)));
  }
}
__global__ void bf16_to_float_kernel(const std::uint16_t* in, float* out, std::int64_t n, int c, int hw) {
  GRID_LOOP(i, n) {
    const std::int64_t at = static_cast<std::int64_t>(i % hw) * c + i / hw;
    out[i] = hip_block::detail::bits_to_float(static_cast<std::uint32_t>(in[at]) << 16);
  }
}
__global__ void cfg_vel_kernel(Args<11> a, std::int64_t n) {
  GRID_LOOP(i, n) { a.c[i] = add(a.b[i], mul(a.f0, sub(a.a[i], a.b[i]))); }
}
__global__ void copy_float_kernel(const float* in, float* out, std::int64_t n) {
  GRID_LOOP(i, n) { out[i] = in[i]; }
}
__global__ void euler_den_kernel(Args<12> a, std::int64_t n) {
  GRID_LOOP(i, n) {
    const float d = divide(sub(a.x[i], a.a[i]), a.f0);
    a.x[i] = add(a.x[i], mul(d, a.f1));
  }
}
__global__ void v2d_kernel(Args<1> a, std::int64_t n) {
  GRID_LOOP(i, n) { a.c[i] = sub(a.x[i], mul(a.a[i], a.f0)); }
}
__global__ void cfg_den_kernel(Args<2> a, std::int64_t n) {
  GRID_LOOP(i, n) {
    const float dc = sub(a.x[i], mul(a.a[i], a.f0)), du = sub(a.x[i], mul(a.b[i], a.f0));
    a.c[i] = add(du, mul(sub(dc, du), a.f1));
  }
}
__global__ void slg_vel_kernel(Args<13> a, std::int64_t n) {
  GRID_LOOP(i, n) { a.x[i] = add(a.x[i], mul(a.f0, sub(a.a[i], a.b[i]))); }
}
__global__ void slg_den_kernel(Args<14> a, std::int64_t n) {
  GRID_LOOP(i, n) {
    const float dc = sub(a.x[i], mul(a.a[i], a.f0)), ds = sub(a.x[i], mul(a.b[i], a.f0));
    a.c[i] = add(a.c[i], mul(sub(dc, ds), a.f1));
  }
}
__global__ void ab2_kernel(Args<3> a, std::int64_t n) {
  GRID_LOOP(i, n) {
    const float d = sub(mul(a.f1, a.a[i]), mul(a.f2, a.b[i]));
    a.x[i] = add(a.x[i], mul(a.f0, d));
  }
}
__global__ void ancestral_kernel(Args<4> a, std::int64_t n) {
  GRID_LOOP(i, n) {
    float y = add(mul(a.f0, a.x[i]), mul(a.f1, a.a[i]));
    // CUDA: (noise * s_noise) * renoise. f3 = renoise, f4 = s_noise from the host wrapper.
    if (a.b != nullptr) y = add(mul(a.f2, y), mul(mul(a.b[i], a.f4), a.f3));
    a.x[i] = y;
  }
}
__global__ void heun_predict_kernel(Args<5> a, std::int64_t n) {
  GRID_LOOP(i, n) {
    const float di = divide(sub(a.x[i], a.a[i]), a.f0);
    a.c[i] = di;
    a.d[i] = add(a.x[i], mul(di, a.f1));
  }
}
__global__ void heun_correct_kernel(Args<6> a, std::int64_t n) {
  GRID_LOOP(i, n) {
    const float d2 = divide(sub(a.d[i], a.b[i]), a.f0);
    const float dp = mul(add(a.a[i], d2), 0.5f);
    a.x[i] = add(a.x[i], mul(dp, a.f1));
  }
}
__global__ void dpm2m_kernel(Args<7> a, std::int64_t n) {
  GRID_LOOP(i, n) {
    const float dd = a.b == nullptr ? a.a[i] : sub(mul(a.f2, a.a[i]), mul(a.f3, a.b[i]));
    a.x[i] = sub(mul(a.f0, a.x[i]), mul(a.f1, dd));
  }
}
__global__ void dpm2m_sde_kernel(Args<8> a, std::int64_t n) {
  GRID_LOOP(i, n) {
    float y = add(mul(a.f0, a.x[i]), mul(a.f1, a.a[i]));
    if (a.b != nullptr) y = add(y, mul(a.f2, sub(a.a[i], a.b[i])));
    if (a.c != nullptr) y = add(y, mul(mul(mul(a.c[i], a.f3), a.f4), a.f5));
    a.x[i] = y;
  }
}
struct ErArgs {
  float *x, *den, *old, *dd, *old_dd, *noise;
  int stage;
  float c1, c2, s2, div2, s3, div3, alpha, s_noise, c_noise;
};

__global__ void er_sde_kernel(ErArgs a, std::int64_t n) {
  GRID_LOOP(i, n) {
    float y = add(mul(a.c1, a.x[i]), mul(a.c2, a.den[i]));
    if (a.stage >= 2) {
      const float ddi = divide(sub(a.den[i], a.old[i]), a.div2);
      y = add(y, mul(a.s2, ddi));
      if (a.stage >= 3) y = add(y, mul(a.s3, divide(sub(ddi, a.old_dd[i]), a.div3)));
      a.dd[i] = ddi;
    }
    if (a.noise != nullptr) y = add(y, mul(mul(mul(a.alpha, a.noise[i]), a.s_noise), a.c_noise));
    a.x[i] = y;
  }
}
__global__ void res_kernel(Args<10> a, std::int64_t n) {
  GRID_LOOP(i, n) { a.x[i] = add(mul(a.f0, a.x[i]), mul(a.f1, add(mul(a.f2, a.a[i]), mul(a.f3, a.b[i])))); }
}

template <int kOp, void (*Kernel)(Args<kOp>, std::int64_t)>
void run(std::int64_t n, hipStream_t stream, Args<kOp> a) {
  if (n <= 0) return;
  Kernel<<<blocks(n), kThreads, 0, stream>>>(a, n);
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("sampler: ") + hipGetErrorString(e));
}

}  // namespace

Kind parse(const std::string& s) {
  if (s == "euler") return Kind::kEuler;
  if (s == "ab2") return Kind::kAb2;
  if (s == "euler_ancestral") return Kind::kEulerAncestral;
  if (s == "heun") return Kind::kHeun;
  if (s == "dpmpp_2m") return Kind::kDpmpp2m;
  if (s == "dpmpp_2m_sde") return Kind::kDpmpp2mSde;
  if (s == "er_sde") return Kind::kErSde;
  if (s == "res_multistep") return Kind::kResMultistep;
  throw std::invalid_argument("--sampler takes euler, ab2, euler_ancestral, heun, dpmpp_2m, dpmpp_2m_sde, er_sde or "
                             "res_multistep");
}

const char* name(Kind k) {
  switch (k) {
    case Kind::kEuler: return "euler";
    case Kind::kAb2: return "ab2";
    case Kind::kEulerAncestral: return "euler_ancestral";
    case Kind::kHeun: return "heun";
    case Kind::kDpmpp2m: return "dpmpp_2m";
    case Kind::kDpmpp2mSde: return "dpmpp_2m_sde";
    case Kind::kErSde: return "er_sde";
    case Kind::kResMultistep: return "res_multistep";
  }
  return "?";
}

bool stochastic(Kind k) { return k == Kind::kEulerAncestral || k == Kind::kDpmpp2mSde || k == Kind::kErSde; }
bool uses_denoised(Kind k) { return k != Kind::kEuler && k != Kind::kAb2; }
int coefficients_per_step(Kind k) {
  switch (k) {
    case Kind::kEuler: return kEulCount;
    case Kind::kEulerAncestral: return kAncCount;
    case Kind::kHeun: return kHeuCount;
    case Kind::kDpmpp2m: return kDpmCount;
    case Kind::kDpmpp2mSde: return kSdeCount;
    case Kind::kErSde: return kErCount;
    case Kind::kResMultistep: return kResCount;
    case Kind::kAb2: return 0;
  }
  return 0;
}
bool needs_eta(Kind k) { return stochastic(k); }

std::vector<float> coefficients(Kind kind, const std::vector<float>& sigmas, float eta, hipStream_t stream) {
  const int steps = static_cast<int>(sigmas.size()) - 1, per = coefficients_per_step(kind);
  if (steps <= 0 || per == 0) return {};
  std::vector<float> host(static_cast<std::size_t>(steps) * per);
  float* d_sig = nullptr;
  float* d_coef = nullptr;
  // Every failure path releases both buffers; in particular a failed copy/sync must never be returned as if it
  // were a complete set of coefficients (that would silently poison every latent of the run).
  auto release = [&]() {
    if (d_sig) {
      (void)hipFree(d_sig);
      d_sig = nullptr;
    }
    if (d_coef) {
      (void)hipFree(d_coef);
      d_coef = nullptr;
    }
  };
  auto fail = [&](const char* call, hipError_t e) {
    release();
    throw std::runtime_error(std::string("sampler: ") + call + " failed: " + hipGetErrorString(e));
  };

  const hipError_t alloc_sig = hipMalloc(&d_sig, sigmas.size() * sizeof(float));
  if (alloc_sig != hipSuccess) fail("hipMalloc(d_sig)", alloc_sig);
  const hipError_t alloc_coef = hipMalloc(&d_coef, host.size() * sizeof(float));
  if (alloc_coef != hipSuccess) fail("hipMalloc(d_coef)", alloc_coef);
  // The kernel runs on the caller's non-blocking stream; the readback must be ordered there too, otherwise a
  // null-stream hipMemcpy can observe uninitialized coefficients.
  const hipError_t upload =
      hipMemcpyAsync(d_sig, sigmas.data(), sigmas.size() * sizeof(float), hipMemcpyHostToDevice, stream);
  if (upload != hipSuccess) fail("hipMemcpyAsync(d_sig H2D)", upload);
  const int kind_id = static_cast<int>(kind);
  const float eta_plus_one = static_cast<float>(static_cast<double>(eta) + 1.0);
  coef_kernel<<<dim3(1), dim3(1), 0, stream>>>(kind_id, d_sig, steps, eta, eta_plus_one, d_coef);
  const hipError_t launch = hipGetLastError();
  if (launch != hipSuccess) fail("coef_kernel launch", launch);
  const hipError_t readback =
      hipMemcpyAsync(host.data(), d_coef, host.size() * sizeof(float), hipMemcpyDeviceToHost, stream);
  if (readback != hipSuccess) fail("hipMemcpyAsync(host D2H)", readback);
  const hipError_t sync = hipStreamSynchronize(stream);
  if (sync != hipSuccess) fail("hipStreamSynchronize", sync);
  const hipError_t free_sig = hipFree(d_sig);
  d_sig = nullptr;
  if (free_sig != hipSuccess) fail("hipFree(d_sig)", free_sig);
  const hipError_t free_coef = hipFree(d_coef);
  d_coef = nullptr;
  if (free_coef != hipSuccess) fail("hipFree(d_coef)", free_coef);
  return host;
}

void bf16_to_float(const std::uint16_t* in, float* out, std::int64_t n, int c, int hw, hipStream_t stream) {
  if (n <= 0) return;
  bf16_to_float_kernel<<<blocks(n), kThreads, 0, stream>>>(in, out, n, c, hw);
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("sampler: ") + hipGetErrorString(e));
}

void copy_float(const float* in, float* out, std::int64_t n, hipStream_t stream) {
  if (n <= 0) return;
  copy_float_kernel<<<blocks(n), kThreads, 0, stream>>>(in, out, n);
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("sampler: ") + hipGetErrorString(e));
}

void bf16_velocity(const std::uint16_t* cond, const std::uint16_t* uncond, float cfg, float* out, std::int64_t n,
                   int c, int hw, hipStream_t stream) {
  if (n <= 0) return;
  bf16_velocity_kernel<<<blocks(n), kThreads, 0, stream>>>(cond, uncond, cfg, out, n, c, hw);
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) throw std::runtime_error(std::string("sampler: ") + hipGetErrorString(e));
}

void euler_denoised(float* x, const float* den, float sigma, float dt, std::int64_t n, hipStream_t stream) {
  run<12, euler_den_kernel>(n, stream, Args<12>{x, const_cast<float*>(den), nullptr, nullptr, nullptr, sigma, dt, 0, 0, 0,
                                                 0, 0, 0, 0});
}

void velocity_euler(float* x, const float* v, float h, std::int64_t n, hipStream_t stream) {
  run<0, vec_kernel>( n, stream, Args<0>{x, const_cast<float*>(v), nullptr, nullptr, nullptr, h, 0, 0, 0, 0, 0, 0, 0, 0});
}

void velocity_to_denoised(const float* x, const float* v, float sigma, float* out, std::int64_t n, hipStream_t stream) {
  run<1, v2d_kernel>( n, stream, Args<1>{const_cast<float*>(x), const_cast<float*>(v), nullptr, out, nullptr, sigma, 0, 0, 0, 0, 0, 0, 0, 0});
}

void cfg_denoised(const float* x, const float* vc, const float* vu, float sigma, float cfg, float* out,
                  std::int64_t n, hipStream_t stream) {
  run<2, cfg_den_kernel>( n, stream,
         Args<2>{const_cast<float*>(x), const_cast<float*>(vc), const_cast<float*>(vu), out, nullptr, sigma, cfg, 0, 0, 0, 0, 0, 0, 0});
}

void slg_velocity(float* pred, const float* cond, const float* skipped, float scale, std::int64_t n, hipStream_t stream) {
  run<13, slg_vel_kernel>(n, stream,
          Args<13>{pred, const_cast<float*>(cond), const_cast<float*>(skipped), nullptr, nullptr, scale, 0, 0, 0, 0, 0, 0, 0, 0});
}

void slg_denoised(const float* x, const float* vc, const float* vs, float sigma, float scale, float* out,
                  std::int64_t n, hipStream_t stream) {
  run<14, slg_den_kernel>(n, stream,
          Args<14>{const_cast<float*>(x), const_cast<float*>(vc), const_cast<float*>(vs), out, nullptr, sigma, scale, 0, 0, 0, 0, 0, 0, 0});
}

void ab2(float* x, const float* v, const float* v_prev, float h, float a, float b, std::int64_t n,
         hipStream_t stream) {
  run<3, ab2_kernel>( n, stream,
         Args<3>{x, const_cast<float*>(v), const_cast<float*>(v_prev), nullptr, nullptr, h, a, b, 0, 0, 0, 0, 0, 0});
}

void ancestral(float* x, const float* den, const float* noise, float ratio, float keep, float alpha, float renoise,
               float s_noise, std::int64_t n, hipStream_t stream) {
  run<4, ancestral_kernel>( n, stream,
         Args<4>{x, const_cast<float*>(den), const_cast<float*>(noise), nullptr, nullptr, ratio, keep, alpha, renoise,
                 s_noise, 0, 0, 0, 0});
}

void heun_predict(const float* x, const float* den, float s, float dt, float* d, float* x2, std::int64_t n,
                  hipStream_t stream) {
  run<5, heun_predict_kernel>( n, stream,
         Args<5>{const_cast<float*>(x), const_cast<float*>(den), nullptr, d, x2, s, dt, 0, 0, 0, 0, 0, 0, 0});
}

void heun_correct(float* x, const float* d, const float* x2, const float* den2, float s_next, float dt,
                  std::int64_t n, hipStream_t stream) {
  run<6, heun_correct_kernel>( n, stream,
         Args<6>{x, const_cast<float*>(d), const_cast<float*>(den2), nullptr, const_cast<float*>(x2), s_next, dt,
                 0, 0, 0, 0, 0, 0, 0});
}

void dpm2m(float* x, const float* den, const float* old, float c1, float c2, float a, float q, std::int64_t n,
           hipStream_t stream) {
  run<7, dpm2m_kernel>( n, stream,
         Args<7>{x, const_cast<float*>(den), const_cast<float*>(old), nullptr, nullptr, c1, c2, a, q, 0, 0, 0, 0, 0});
}

void dpm2m_sde(float* x, const float* den, const float* old, const float* noise, float c1, float c2, float c3,
               float s_next, float c_noise, float s_noise, std::int64_t n, hipStream_t stream) {
  run<8, dpm2m_sde_kernel>( n, stream,
         Args<8>{x, const_cast<float*>(den), const_cast<float*>(old), const_cast<float*>(noise), nullptr, c1, c2, c3,
                 s_next, c_noise, s_noise, 0, 0, 0});
}

void er_sde(float* x, const float* den, const float* old, float* dd, const float* old_dd, const float* noise, int stage,
            float c1, float c2, float s2, float div2, float s3, float div3, float alpha, float s_noise,
            float c_noise, std::int64_t n, hipStream_t stream) {
  if (n <= 0) return;
  er_sde_kernel<<<blocks(n), kThreads, 0, stream>>>(
      ErArgs{x, const_cast<float*>(den), const_cast<float*>(old), dd, const_cast<float*>(old_dd),
             const_cast<float*>(noise), stage, c1, c2, s2, div2, s3, div3, alpha, s_noise, c_noise},
      n);
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess) throw std::runtime_error(std::string("sampler: ") + hipGetErrorString(err));
}

void res_multistep(float* x, const float* den, const float* old, float e, float h, float b1, float b2,
                   std::int64_t n, hipStream_t stream) {
  run<10, res_kernel>( n, stream,
          Args<10>{x, const_cast<float*>(den), const_cast<float*>(old), nullptr, nullptr, e, h, b1, b2, 0, 0, 0, 0, 0});
}

}  // namespace mi::hip::sampler
