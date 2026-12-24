#include "vae.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>

#include "safetensors.h"

namespace mi::vk {
namespace {

const std::uint32_t kConvCoopSpirv[] = {
#include "vae_conv_coop.spv.inc"
};
const std::uint32_t kConvF16CoopSpirv[] = {
#include "vae_conv_f16_coop.spv.inc"
};
const std::uint32_t kConvPlainSpirv[] = {
#include "vae_conv_plain.spv.inc"
};
const std::uint32_t kConvNarrowSpirv[] = {
#include "vae_conv_narrow.spv.inc"
};
const std::uint32_t kGnStatsSpirv[] = {
#include "vae_gn_stats.spv.inc"
};
const std::uint32_t kGnFinalizeSpirv[] = {
#include "vae_gn_finalize.spv.inc"
};
const std::uint32_t kGnApplySpirv[] = {
#include "vae_gn_apply.spv.inc"
};
const std::uint32_t kSoftmaxSpirv[] = {
#include "vae_softmax.spv.inc"
};
const std::uint32_t kTransposeSpirv[] = {
#include "vae_transpose.spv.inc"
};
const std::uint32_t kUnpackSpirv[] = {
#include "vae_latent_unpack.spv.inc"
};
const std::uint32_t kRgb8Spirv[] = {
#include "vae_rgb8.spv.inc"
};
const std::uint32_t kEncPreprocessSpirv[] = {
#include "vae_enc_preprocess.spv.inc"
};
const std::uint32_t kEncLatentOutSpirv[] = {
#include "vae_enc_latent_out.spv.inc"
};

struct ConvPush {
  std::uint64_t a, b, out, bias, residual;
  std::uint32_t m, n, k, lda, ldb, ldo, h, w, c, m0;
};
struct GnStatsPush {
  std::uint64_t x, part;
  std::uint32_t pixels, c, ppc, chunks;
};
struct GnFinalizePush {
  std::uint64_t part, stats;
  std::uint32_t chunks;
  float eps;
};
struct GnApplyPush {
  std::uint64_t x, y, stats, gamma, beta;
  std::uint32_t quads, c, silu;
};
struct SoftmaxPush {
  std::uint64_t s;
  std::uint32_t rows, l, ld;
  float scale;
};
struct TransposePush {
  std::uint64_t in, out;
  std::uint32_t r, c, ld_in, ld_out;
};
struct UnpackPush {
  std::uint64_t z, scale, mean, y;
  std::uint32_t h, w;
};
struct Rgb8Push {
  std::uint64_t x, rgb;
  std::uint32_t n;
};
struct EncPreprocessPush {
  std::uint64_t rgb, out;
  std::uint32_t pixels;
  std::uint32_t pad = 0;
};
struct EncLatentOutPush {
  std::uint64_t moments, scale, mean, z;
  std::uint32_t h, w;
};

constexpr std::uint32_t kCoopSubgroup = 32;
constexpr std::uint32_t kGroups = 32;
constexpr float kResnetEps = 1e-6f;
constexpr float kBatchNormEps = 1e-4f;
constexpr std::uint32_t kGnChunkElems = 32768;

void require(bool condition, const std::string& message) {
  if (!condition) throw std::invalid_argument("vulkan vae: " + message);
}

std::uint32_t div_up(std::uint64_t a, std::uint64_t b) { return static_cast<std::uint32_t>((a + b - 1) / b); }

void dispatch_1d(const Pipeline& p, VkCommandBuffer cb, const void* push, std::uint32_t groups) {
  if (groups == 0) return;
  const std::uint32_t x = std::min<std::uint32_t>(groups, 65535);
  p.dispatch(cb, push, x, div_up(groups, x));
}

}  // namespace

const char* vae_path_name(VaePath path) {
  switch (path) {
    case VaePath::kCoop: return "coop";
    case VaePath::kCoopF16: return "coop-f16";
    case VaePath::kPlain: return "plain";
  }
  return "?";
}

VaePath default_vae_path(const Capabilities& caps) {
  // FP16 coopmat represents TF32 in 1 term (half the MMAs of bf16's 2 terms) and FP32 in 2 terms (22-bit),
  // making it both ~12% faster and >10x more accurate than bf16 coop on the VAE (verified on RTX 5090).
  if (caps.coop_f16 && caps.subgroup_arithmetic) return VaePath::kCoopF16;
  if (caps.coop_bf16) return VaePath::kCoop;
  return VaePath::kPlain;
}

VaePath vae_path_for(const Capabilities& caps, BlockPath block_path) {
  if (block_path == BlockPath::kCoop || block_path == BlockPath::kCoopF16) {
    if (caps.coop_f16 && caps.subgroup_arithmetic) return VaePath::kCoopF16;
    if (block_path == BlockPath::kCoop && caps.coop_bf16) return VaePath::kCoop;
  }
  return VaePath::kPlain;
}

std::uint32_t VaeKernels::gn_ppc(std::uint32_t c) { return std::max<std::uint32_t>(1, kGnChunkElems / c); }

std::uint32_t VaeKernels::gn_chunks(std::uint32_t pixels, std::uint32_t c) { return div_up(pixels, gn_ppc(c)); }

std::uint64_t VaeKernels::gn_part_bytes(std::uint32_t pixels, std::uint32_t c) {
  return static_cast<std::uint64_t>(gn_chunks(pixels, c)) * kGroups * 16;
}

VaeKernels::VaeKernels(Device& device) : VaeKernels(device, default_vae_path(device.info().caps)) {}

VaeKernels::VaeKernels(Device& device, VaePath path) : device_(device), path_(path) {
  if (path == VaePath::kCoop && !device.info().caps.coop_bf16) {
    throw std::runtime_error(device.info().name + " cannot run the bf16 cooperative-matrix VAE: " +
                             device.info().caps.coop_bf16_reason);
  }
  if (path == VaePath::kCoopF16 && (!device.info().caps.coop_f16 || !device.info().caps.subgroup_arithmetic)) {
    throw std::runtime_error(device.info().name + " cannot run the f16 cooperative-matrix VAE: " +
                             (device.info().caps.coop_f16 ? "no subgroup arithmetic" : device.info().caps.coop_f16_reason));
  }
  gn_stats_ = std::make_unique<Pipeline>(device, kGnStatsSpirv, sizeof(kGnStatsSpirv), sizeof(GnStatsPush));
  gn_finalize_ = std::make_unique<Pipeline>(device, kGnFinalizeSpirv, sizeof(kGnFinalizeSpirv), sizeof(GnFinalizePush));
  gn_apply_ = std::make_unique<Pipeline>(device, kGnApplySpirv, sizeof(kGnApplySpirv), sizeof(GnApplyPush));
  softmax_ = std::make_unique<Pipeline>(device, kSoftmaxSpirv, sizeof(kSoftmaxSpirv), sizeof(SoftmaxPush));
  transpose_ = std::make_unique<Pipeline>(device, kTransposeSpirv, sizeof(kTransposeSpirv), sizeof(TransposePush));
  unpack_ = std::make_unique<Pipeline>(device, kUnpackSpirv, sizeof(kUnpackSpirv), sizeof(UnpackPush));
  rgb8_ = std::make_unique<Pipeline>(device, kRgb8Spirv, sizeof(kRgb8Spirv), sizeof(Rgb8Push));
}

VaeKernels::~VaeKernels() = default;

const Pipeline& VaeKernels::conv_pipeline(const ConvArgs& a, VaePrecision precision, std::uint32_t& tile_rows,
                                          std::uint32_t& tile_cols) const {
  const std::uint32_t taps = a.taps;
  const std::uint32_t mode = a.downsample ? 2u : (a.upsample ? 1u : 0u);
  if (path_ == VaePath::kCoop && a.n >= 64) {
    const std::uint32_t fn = a.n % 128 == 0 ? 4 : a.n % 96 == 0 ? 3 : a.n % 64 == 0 ? 2 : 4;
    std::uint32_t a_terms = 2, b_terms = a.b_bf16 ? 1 : 2, tf32 = 0;
    if (precision == VaePrecision::kTf32) tf32 = 1;
    if (precision == VaePrecision::kFp32) a_terms = 3;
    const std::uint32_t shared = 2 * (a_terms * 128 + b_terms * 32 * fn) * 2 * 16;
    require(shared <= device_.info().caps.shared_memory_bytes,
            "the cooperative-matrix convolution needs " + std::to_string(shared) + " bytes of shared memory");
    tile_rows = 128;
    tile_cols = 32 * fn;
    const std::vector<std::uint32_t> key = {0, taps, mode, a_terms, b_terms, tf32, fn};
    auto& p = conv_[key];
    if (!p) {
      p = std::make_unique<Pipeline>(device_, kConvCoopSpirv, sizeof(kConvCoopSpirv), sizeof(ConvPush), kCoopSubgroup,
                                     std::vector<std::uint32_t>{taps, mode, a_terms, b_terms, tf32, fn});
    }
    return *p;
  }
  if (path_ == VaePath::kCoopF16 && a.n >= 64) {
    const std::uint32_t fn = a.n % 128 == 0 ? 4 : a.n % 96 == 0 ? 3 : a.n % 64 == 0 ? 2 : 4;
    // FP16 has 11 bits of significand = exact TF32 in 1 term, 22-bit FP32 in 2 terms.
    const std::uint32_t tf32 = precision == VaePrecision::kTf32 ? 1u : 0u;
    const std::uint32_t a_terms = tf32 != 0u ? 1u : 2u;
    const std::uint32_t b_terms = (tf32 != 0u || a.b_bf16) ? 1u : 2u;
    tile_rows = 128;
    tile_cols = 32 * fn;
    const std::vector<std::uint32_t> key = {3, taps, mode, a_terms, b_terms, tf32, fn};
    auto& p = conv_[key];
    if (!p) {
      p = std::make_unique<Pipeline>(device_, kConvF16CoopSpirv, sizeof(kConvF16CoopSpirv), sizeof(ConvPush),
                                     kCoopSubgroup, std::vector<std::uint32_t>{taps, mode, a_terms, b_terms, tf32, fn});
    }
    return *p;
  }
  const std::uint32_t tf32 = precision == VaePrecision::kTf32 ? 1 : 0;
  if (a.n <= 4) {
    tile_rows = 256;
    tile_cols = 4;
    const std::vector<std::uint32_t> key = {2, taps, mode, tf32};
    auto& p = conv_[key];
    if (!p) {
      p = std::make_unique<Pipeline>(device_, kConvNarrowSpirv, sizeof(kConvNarrowSpirv), sizeof(ConvPush), 0,
                                     std::vector<std::uint32_t>{taps, mode, tf32});
    }
    return *p;
  }
  const std::uint32_t tn = a.n % 96 == 0 ? 6 : 4;
  tile_rows = 128;
  tile_cols = 16 * tn;
  const std::vector<std::uint32_t> key = {1, taps, mode, tf32, tn};
  auto& p = conv_[key];
  if (!p) {
    p = std::make_unique<Pipeline>(device_, kConvPlainSpirv, sizeof(kConvPlainSpirv), sizeof(ConvPush), 0,
                                   std::vector<std::uint32_t>{taps, mode, tf32, tn});
  }
  return *p;
}

void VaeKernels::record_conv(VkCommandBuffer cb, const ConvArgs& a, VaePrecision precision) const {
  require(a.taps == 0 || a.taps == 1 || a.taps == 9, "conv: taps must be 0, 1 or 9");
  require(!(a.upsample && a.downsample), "conv: cannot both upsample and downsample");
  require(a.n > 0 && a.k > 0 && a.k % 4 == 0 && a.m0 <= a.m, "conv: bad shape (k must be a multiple of 4)");
  require(a.ldb % 4 == 0 && a.ldb >= a.k && a.ldo >= a.n, "conv: ldb must be a multiple of 4; ldb, ldo must cover k, n");
  require(a.ldo % 4 == 0 || path_ == VaePath::kPlain || a.n < 64, "conv: ldo must be a multiple of 4");
  require(a.a % 16 == 0 && a.b % 16 == 0 && a.out % 16 == 0 && a.residual % 16 == 0, "conv: addresses must be 16-byte aligned");
  std::uint32_t lda_field = a.lda;
  if (a.taps == 0) {
    require(a.lda % 4 == 0 && a.lda >= a.k, "conv: lda must be a multiple of 4 covering k");
  } else {
    require(a.c % 8 == 0 && a.k == a.taps * a.c && a.h > 0 && a.w > 0 && a.m <= a.h * a.w,
            "conv: c must be a multiple of 8, k = taps * c and rows within h * w");
    require(!a.upsample || (a.taps == 9 && a.h % 2 == 0 && a.w % 2 == 0), "conv: upsample needs a 3x3 conv and an even output");
    if (a.downsample) {
      require(a.taps == 9, "conv: downsample needs a 3x3 conv");
      lda_field = a.in_h > 0 ? a.in_h : 2 * a.h;
    }
  }
  if (a.m == a.m0) return;
  std::uint32_t tile_rows = 0, tile_cols = 0;
  const Pipeline& p = conv_pipeline(a, precision, tile_rows, tile_cols);
  const ConvPush push{a.a, a.b, a.out, a.bias, a.residual, a.m, a.n, a.k, lda_field, a.ldb, a.ldo, a.h, a.w, a.c, a.m0};
  const std::uint32_t rows_groups = div_up(a.m - a.m0, tile_rows);
  require(rows_groups <= 65535, "conv: too many rows for one dispatch; split it into bands");
  p.dispatch(cb, &push, div_up(a.n, tile_cols), rows_groups);
  compute_barrier(cb);
}

void VaeKernels::record_gn_stats_partial(VkCommandBuffer cb, VkDeviceAddress x, std::uint32_t pixels, std::uint32_t c,
                                         VkDeviceAddress part, std::uint32_t ppc, std::uint32_t chunks) const {
  require(c % kGroups == 0 && c % 4 == 0 && c <= 1024 && pixels > 0, "group norm: c must be a multiple of 32 up to 1024");
  require(x % 16 == 0 && part % 16 == 0, "group norm: x and part must be 16-byte aligned");
  const GnStatsPush sp{x, part, pixels, c, ppc, chunks};
  dispatch_1d(*gn_stats_, cb, &sp, chunks);
  compute_barrier(cb);
}

void VaeKernels::record_gn_finalize(VkCommandBuffer cb, VkDeviceAddress part, VkDeviceAddress stats,
                                    std::uint32_t chunks, float eps) const {
  require(part % 16 == 0 && stats % 8 == 0 && chunks > 0, "group norm finalize: bad address or chunks");
  const GnFinalizePush fp{part, stats, chunks, eps};
  gn_finalize_->dispatch(cb, &fp, kGroups, 1);
  compute_barrier(cb);
}

void VaeKernels::record_gn_stats(VkCommandBuffer cb, VkDeviceAddress x, std::uint32_t pixels, std::uint32_t c,
                                 VkDeviceAddress part, VkDeviceAddress stats, float eps) const {
  const std::uint32_t ppc = gn_ppc(c), chunks = div_up(pixels, ppc);
  record_gn_stats_partial(cb, x, pixels, c, part, ppc, chunks);
  record_gn_finalize(cb, part, stats, chunks, eps);
}

void VaeKernels::record_gn_apply(VkCommandBuffer cb, VkDeviceAddress x, VkDeviceAddress y, std::uint32_t pixels,
                                 std::uint32_t c, VkDeviceAddress stats, VkDeviceAddress gamma, VkDeviceAddress beta,
                                 bool silu) const {
  require(c % kGroups == 0 && c % 4 == 0, "group norm: c must be a multiple of 32");
  require(x % 16 == 0 && y % 16 == 0, "group norm: x and y must be 16-byte aligned");
  const std::uint64_t quads = static_cast<std::uint64_t>(pixels) * c / 4;
  require(quads < (1ull << 32), "group norm: tensor too large");
  const GnApplyPush push{x, y, stats, gamma, beta, static_cast<std::uint32_t>(quads), c, silu ? 1u : 0u};
  dispatch_1d(*gn_apply_, cb, &push, div_up(quads, 256));
  compute_barrier(cb);
}

void VaeKernels::record_softmax(VkCommandBuffer cb, VkDeviceAddress s, std::uint32_t rows, std::uint32_t l,
                                std::uint32_t ld, float scale) const {
  require(ld >= l, "softmax: ld must cover l");
  const SoftmaxPush push{s, rows, l, ld, scale};
  dispatch_1d(*softmax_, cb, &push, rows);
  compute_barrier(cb);
}

void VaeKernels::record_transpose(VkCommandBuffer cb, VkDeviceAddress in, VkDeviceAddress out, std::uint32_t r_count,
                                  std::uint32_t c_count, std::uint32_t ld_in, std::uint32_t ld_out) const {
  require(ld_in >= c_count && ld_out >= r_count, "transpose: strides must cover the rows");
  require(div_up(r_count, 32) <= 65535 && div_up(c_count, 32) <= 65535, "transpose: too large");
  const TransposePush push{in, out, r_count, c_count, ld_in, ld_out};
  transpose_->dispatch(cb, &push, div_up(c_count, 32), div_up(r_count, 32));
  compute_barrier(cb);
}

void VaeKernels::record_latent_unpack(VkCommandBuffer cb, VkDeviceAddress z, VkDeviceAddress scale, VkDeviceAddress mean,
                                      VkDeviceAddress y, std::uint32_t h, std::uint32_t w) const {
  const std::uint64_t n = static_cast<std::uint64_t>(h) * w * 128;
  require(n < (1ull << 32), "latent unpack: too large");
  const UnpackPush push{z, scale, mean, y, h, w};
  dispatch_1d(*unpack_, cb, &push, div_up(n, 256));
  compute_barrier(cb);
}

void VaeKernels::record_rgb8(VkCommandBuffer cb, VkDeviceAddress x, VkDeviceAddress rgb, std::uint32_t n) const {
  require(rgb % 4 == 0, "rgb8: rgb must be 4-byte aligned");
  const Rgb8Push push{x, rgb, n};
  dispatch_1d(*rgb8_, cb, &push, div_up(div_up(n, 4), 256));
  compute_barrier(cb);
}

void VaeKernels::record_enc_preprocess(VkCommandBuffer cb, VkDeviceAddress rgb, VkDeviceAddress out,
                                       std::uint32_t pixels) const {
  require(rgb % 4 == 0 && out % 16 == 0, "enc_preprocess: alignment");
  if (!enc_preprocess_) {
    enc_preprocess_ = std::make_unique<Pipeline>(device_, kEncPreprocessSpirv, sizeof(kEncPreprocessSpirv),
                                                 sizeof(EncPreprocessPush));
  }
  const EncPreprocessPush push{rgb, out, pixels};
  dispatch_1d(*enc_preprocess_, cb, &push, div_up(pixels, 256));
  compute_barrier(cb);
}

void VaeKernels::record_enc_latent_out(VkCommandBuffer cb, VkDeviceAddress moments, VkDeviceAddress scale,
                                       VkDeviceAddress mean, VkDeviceAddress z, std::uint32_t h,
                                       std::uint32_t w) const {
  const std::uint64_t n = static_cast<std::uint64_t>(h) * w * 128;
  require(n < (1ull << 32), "enc_latent_out: too large");
  if (!enc_latent_out_) {
    enc_latent_out_ = std::make_unique<Pipeline>(device_, kEncLatentOutSpirv, sizeof(kEncLatentOutSpirv),
                                                 sizeof(EncLatentOutPush));
  }
  const EncLatentOutPush push{moments, scale, mean, z, h, w};
  dispatch_1d(*enc_latent_out_, cb, &push, div_up(n, 256));
  compute_barrier(cb);
}

// ---- Common VAE Helpers -----------------------------------------------------------------------------------------------

namespace {

struct Conv {
  VkDeviceAddress w = 0, b = 0;  // fp32 [k, r, r, c] (KRSC), [k]
  std::uint32_t k = 0, c = 0, r = 0;
  bool bf16 = false;
};
struct Norm {
  VkDeviceAddress gamma = 0, beta = 0;
  std::uint32_t c = 0;
};
struct Resnet {
  Norm norm1, norm2;
  Conv conv1, conv2, shortcut;
  std::uint32_t in = 0, out = 0;
};

constexpr int kUpBlocks = 4, kResnetsPerBlock = 3;
constexpr std::uint64_t kAlign = 256;
std::uint64_t align_up(std::uint64_t v, std::uint64_t a = kAlign) { return (v + a - 1) / a * a; }

bool all_bf16(const std::vector<float>& v) {
  return std::all_of(v.begin(), v.end(), [](float f) {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return (u & 0xffffu) == 0;
  });
}

class Packer {
 public:
  explicit Packer(st::File& file) : file_(file) { data_.resize(16); }

  VkDeviceAddress add(const std::vector<float>& v) {
    const std::size_t at = data_.size();
    data_.insert(data_.end(), v.begin(), v.end());
    data_.resize(align_up(data_.size(), 16));
    return at * 4;
  }
  std::vector<float> read(const std::string& name, std::initializer_list<std::int64_t> shape) {
    const st::TensorInfo* t = file_.find(name);
    if (t == nullptr) throw std::runtime_error("vulkan vae: weight '" + name + "' missing");
    if (t->shape != std::vector<std::int64_t>(shape)) {
      throw std::runtime_error("vulkan vae: weight '" + name + "' has an unexpected shape");
    }
    return file_.read_f32(name);
  }
  Conv conv(const std::string& p, std::uint32_t k, std::uint32_t c, std::uint32_t r, std::uint32_t pad_c = 0) {
    const std::uint32_t dst_c = pad_c > 0 ? pad_c : c;
    const std::vector<float> kcrs = read(p + ".weight", {k, c, r, r});
    std::vector<float> krsc(static_cast<std::size_t>(k) * r * r * dst_c, 0.0f);
    for (std::uint32_t ki = 0; ki < k; ++ki) {
      for (std::uint32_t ci = 0; ci < c; ++ci) {
        for (std::uint32_t t = 0; t < r * r; ++t) krsc[(ki * r * r + t) * dst_c + ci] = kcrs[(ki * c + ci) * r * r + t];
      }
    }
    Conv cv;
    cv.k = k;
    cv.c = dst_c;
    cv.r = r;
    cv.bf16 = all_bf16(krsc);
    cv.w = add(krsc);
    cv.b = add(read(p + ".bias", {k}));
    return cv;
  }
  Norm norm(const std::string& p, std::uint32_t c) {
    Norm n;
    n.c = c;
    n.gamma = add(read(p + ".weight", {c}));
    n.beta = add(read(p + ".bias", {c}));
    return n;
  }
  Resnet resnet(const std::string& p, std::uint32_t in, std::uint32_t out) {
    Resnet r;
    r.in = in;
    r.out = out;
    r.norm1 = norm(p + ".norm1", in);
    r.conv1 = conv(p + ".conv1", out, in, 3);
    r.norm2 = norm(p + ".norm2", out);
    r.conv2 = conv(p + ".conv2", out, out, 3);
    if (in != out) r.shortcut = conv(p + ".conv_shortcut", out, in, 1);
    return r;
  }
  const std::vector<float>& data() const { return data_; }

 private:
  st::File& file_;
  std::vector<float> data_;
};

void relocate(VkDeviceAddress& a, VkDeviceAddress base) {
  if (a != 0) a += base;
}
void relocate(Conv& c, VkDeviceAddress base) {
  relocate(c.w, base);
  relocate(c.b, base);
}
void relocate(Norm& n, VkDeviceAddress base) {
  relocate(n.gamma, base);
  relocate(n.beta, base);
}
void relocate(Resnet& r, VkDeviceAddress base) {
  relocate(r.norm1, base);
  relocate(r.norm2, base);
  relocate(r.conv1, base);
  relocate(r.conv2, base);
  relocate(r.shortcut, base);
}

class Submitter {
 public:
  static constexpr std::uint64_t kElementCost = 32;
  Submitter(Device& device, std::uint64_t budget, std::vector<std::pair<std::string, double>>* profile)
      : device_(device), budget_(budget), profile_(profile) {}
  void add(const std::string& name, std::uint64_t cost, std::function<void(VkCommandBuffer)> op) {
    if (profile_ != nullptr) {
      const auto t0 = std::chrono::steady_clock::now();
      device_.run(op);
      ++submits_;
      const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      auto it = std::find_if(profile_->begin(), profile_->end(), [&](const auto& e) { return e.first == name; });
      if (it == profile_->end()) profile_->emplace_back(name, s);
      else it->second += s;
      return;
    }
    if (!ops_.empty() && cost_ + cost > budget_) flush();
    ops_.push_back(std::move(op));
    cost_ += cost;
  }
  void flush() {
    if (ops_.empty()) return;
    device_.run([&](VkCommandBuffer cb) {
      for (const auto& op : ops_) op(cb);
    });
    ops_.clear();
    cost_ = 0;
    ++submits_;
  }
  int submits() const { return submits_; }

 private:
  Device& device_;
  std::uint64_t budget_;
  std::vector<std::pair<std::string, double>>* profile_;
  std::vector<std::function<void(VkCommandBuffer)>> ops_;
  std::uint64_t cost_ = 0;
  int submits_ = 0;
};

std::string dims(std::uint32_t h, std::uint32_t w) { return " @" + std::to_string(h) + "x" + std::to_string(w); }

class Run {
 public:
  Run(const VaeKernels& k, Submitter& s, std::uint64_t max_macs, VkDeviceAddress part, VkDeviceAddress stats)
      : k_(k), s_(s), max_macs_(max_macs), part_(part), stats_(stats) {}

  void gemm(const std::string& name, ConvArgs a, VaePrecision precision) {
    const std::uint64_t per_row = static_cast<std::uint64_t>(a.n) * a.k;
    const std::uint64_t rows = std::min<std::uint64_t>(
        65535ull * VaeKernels::kRowAlign,
        std::max<std::uint64_t>(VaeKernels::kRowAlign, max_macs_ / per_row / VaeKernels::kRowAlign * VaeKernels::kRowAlign));
    const std::uint32_t end = a.m;
    for (std::uint64_t m0 = a.m0; m0 < end; m0 += rows) {
      a.m0 = static_cast<std::uint32_t>(m0);
      a.m = static_cast<std::uint32_t>(std::min<std::uint64_t>(end, m0 + rows));
      s_.add(name, (a.m - a.m0) * per_row, [this, a, precision](VkCommandBuffer cb) { k_.record_conv(cb, a, precision); });
    }
  }
  void conv(const Conv& cv, VkDeviceAddress x, std::uint32_t h, std::uint32_t w, VkDeviceAddress y,
            VkDeviceAddress residual = 0, bool upsample = false, bool downsample = false, std::uint32_t in_h = 0,
            VaePrecision prec = VaePrecision::kTf32) {
    ConvArgs a;
    a.a = x;
    a.b = cv.w;
    a.out = y;
    a.bias = cv.b;
    a.residual = residual;
    a.m = h * w;
    a.n = cv.k;
    a.k = cv.r * cv.r * cv.c;
    a.ldb = a.k;
    a.ldo = cv.k;
    a.taps = cv.r * cv.r;
    a.upsample = upsample;
    a.downsample = downsample;
    a.in_h = in_h;
    a.h = h;
    a.w = w;
    a.c = cv.c;
    a.b_bf16 = cv.bf16;
    const std::string name = "conv " + std::to_string(cv.r) + "x" + std::to_string(cv.r) + " " + std::to_string(cv.c) + "->" +
                             std::to_string(cv.k) + (upsample ? " up" : downsample ? " down" : "") + dims(h, w);
    gemm(name, a, prec);
  }
  void norm(const Norm& n, VkDeviceAddress x, std::uint32_t pixels, VkDeviceAddress y, bool silu) {
    const std::uint64_t cost = static_cast<std::uint64_t>(pixels) * n.c * Submitter::kElementCost;
    const std::string shape = " " + std::to_string(n.c) + " ch, " + std::to_string(pixels) + " px";
    s_.add("group_norm stats" + shape, cost,
           [this, x, pixels, c = n.c](VkCommandBuffer cb) { k_.record_gn_stats(cb, x, pixels, c, part_, stats_, kResnetEps); });
    s_.add(std::string(silu ? "group_norm+silu apply" : "group_norm apply") + shape, cost,
           [this, n, x, y, pixels, silu](VkCommandBuffer cb) {
             k_.record_gn_apply(cb, x, y, pixels, n.c, stats_, n.gamma, n.beta, silu);
           });
  }
  void norm_with_stats(const Norm& n, VkDeviceAddress x, std::uint32_t pixels, VkDeviceAddress y,
                       VkDeviceAddress stats_addr, bool silu) {
    const std::uint64_t cost = static_cast<std::uint64_t>(pixels) * n.c * Submitter::kElementCost;
    s_.add("group_norm apply", cost, [this, n, x, y, pixels, stats_addr, silu](VkCommandBuffer cb) {
      k_.record_gn_apply(cb, x, y, pixels, n.c, stats_addr, n.gamma, n.beta, silu);
    });
  }
  void norm_stats_partial(VkDeviceAddress x, std::uint32_t pixels, std::uint32_t c, VkDeviceAddress part_addr,
                          std::uint32_t ppc, std::uint32_t chunks) {
    const std::uint64_t cost = static_cast<std::uint64_t>(pixels) * c * Submitter::kElementCost;
    s_.add("group_norm partial", cost, [this, x, pixels, c, part_addr, ppc, chunks](VkCommandBuffer cb) {
      k_.record_gn_stats_partial(cb, x, pixels, c, part_addr, ppc, chunks);
    });
  }
  void norm_finalize(VkDeviceAddress part_addr, VkDeviceAddress stats_addr, std::uint32_t chunks) {
    s_.add("group_norm finalize", 1024, [this, part_addr, stats_addr, chunks](VkCommandBuffer cb) {
      k_.record_gn_finalize(cb, part_addr, stats_addr, chunks, kResnetEps);
    });
  }
  VkDeviceAddress resnet(const Resnet& r, VkDeviceAddress x, VkDeviceAddress a, VkDeviceAddress b, std::uint32_t h,
                         std::uint32_t w, VaePrecision prec = VaePrecision::kTf32) {
    const std::uint32_t px = h * w;
    if (r.shortcut.k != 0) {
      conv(r.shortcut, x, h, w, a, 0, false, false, 0, prec);
      norm(r.norm1, x, px, x, true);
      conv(r.conv1, x, h, w, b, 0, false, false, 0, prec);
      norm(r.norm2, b, px, b, true);
      conv(r.conv2, b, h, w, a, a, false, false, 0, prec);
      return a;
    }
    norm(r.norm1, x, px, a, true);
    conv(r.conv1, a, h, w, b, 0, false, false, 0, prec);
    norm(r.norm2, b, px, b, true);
    conv(r.conv2, b, h, w, x, x, false, false, 0, prec);
    return x;
  }
  void attention(const Norm& attn_norm, const Conv& qkv_w, const Conv& attn_out_w, VkDeviceAddress x, VkDeviceAddress ws,
                 std::uint32_t l_tokens, std::uint32_t mid, std::uint32_t slab) {
    const VkDeviceAddress xn = ws, qkv = xn + align_up(static_cast<std::uint64_t>(l_tokens) * mid * 4),
                          vt = qkv + align_up(static_cast<std::uint64_t>(l_tokens) * 3 * mid * 4),
                          scores = vt + align_up(static_cast<std::uint64_t>(l_tokens) * mid * 4);
    norm(attn_norm, x, l_tokens, xn, false);
    ConvArgs p;
    p.a = xn; p.b = qkv_w.w; p.bias = qkv_w.b; p.out = qkv;
    p.m = l_tokens; p.n = 3 * mid; p.k = mid; p.lda = mid; p.ldb = mid; p.ldo = 3 * mid;
    p.b_bf16 = qkv_w.bf16;
    gemm("attention qkv", p, VaePrecision::kFp32);
    s_.add("attention transpose V", static_cast<std::uint64_t>(l_tokens) * mid * Submitter::kElementCost,
           [this, qkv, vt, l_tokens, mid](VkCommandBuffer cb) {
             k_.record_transpose(cb, qkv + 2ull * mid * 4, vt, l_tokens, mid, 3 * mid, l_tokens);
           });
    const float scale = 1.0f / std::sqrt(static_cast<float>(mid));
    const VkDeviceAddress o = xn;
    for (std::uint32_t r0 = 0; r0 < l_tokens; r0 += slab) {
      const std::uint32_t rows = std::min(slab, l_tokens - r0);
      ConvArgs s;
      s.a = qkv + static_cast<std::uint64_t>(r0) * 3 * mid * 4;
      s.b = qkv + static_cast<std::uint64_t>(mid) * 4;
      s.out = scores;
      s.m = rows; s.n = l_tokens; s.k = mid; s.lda = 3 * mid; s.ldb = 3 * mid; s.ldo = l_tokens;
      gemm("attention scores", s, VaePrecision::kSplit16);
      s_.add("attention softmax", static_cast<std::uint64_t>(rows) * l_tokens * Submitter::kElementCost,
             [this, scores, rows, l_tokens, scale](VkCommandBuffer cb) {
               k_.record_softmax(cb, scores, rows, l_tokens, l_tokens, scale);
             });
      ConvArgs pv;
      pv.a = scores; pv.b = vt; pv.out = o + static_cast<std::uint64_t>(r0) * mid * 4;
      pv.m = rows; pv.n = mid; pv.k = l_tokens; pv.lda = l_tokens; pv.ldb = l_tokens; pv.ldo = mid;
      gemm("attention P V", pv, VaePrecision::kSplit16);
    }
    ConvArgs out;
    out.a = o; out.b = attn_out_w.w; out.bias = attn_out_w.b; out.residual = x; out.out = x;
    out.m = l_tokens; out.n = mid; out.k = mid; out.lda = mid; out.ldb = mid; out.ldo = mid;
    out.b_bf16 = attn_out_w.bf16;
    gemm("attention out", out, VaePrecision::kFp32);
  }

 private:
  const VaeKernels& k_;
  Submitter& s_;
  std::uint64_t max_macs_;
  VkDeviceAddress part_, stats_;
};

}  // namespace

// ---- VaeDecoder -------------------------------------------------------------------------------------------------------

struct VaeDecoder::Weights {
  std::unique_ptr<Buffer> buffer;
  VkDeviceAddress bn_scale = 0, bn_mean = 0;
  Conv post_quant, conv_in, conv_out, qkv, attn_out;
  Norm attn_norm, norm_out;
  Resnet mid[2];
  Resnet up[kUpBlocks][kResnetsPerBlock];
  Conv upsampler[kUpBlocks - 1];
};

VaeDecoder::VaeDecoder(Device& device, const std::filesystem::path& path)
    : VaeDecoder(device, path, default_vae_path(device.info().caps)) {}

VaeDecoder::VaeDecoder(Device& device, const std::filesystem::path& path, VaePath vae_path)
    : device_(device), kernels_(std::make_unique<VaeKernels>(device, vae_path)), weights_(std::make_unique<Weights>()) {
  st::File file(path);
  const st::TensorInfo* conv_in = file.find("decoder.conv_in.weight");
  if (conv_in == nullptr || conv_in->shape.size() != 4 || conv_in->shape[0] % 4 != 0 || conv_in->shape[1] != 32) {
    throw std::runtime_error("vulkan vae: " + file.path() + " has no FLUX.2 decoder.conv_in.weight [4c, 32, 3, 3]");
  }
  base_ = static_cast<int>(conv_in->shape[0] / 4);
  require(base_ % 32 == 0, "decoder widths must be multiples of 32");
  const auto c = static_cast<std::uint32_t>(base_), mid = 4 * c;
  Weights& w = *weights_;
  Packer pk(file);

  std::vector<float> mean = pk.read("bn.running_mean", {128}), var = pk.read("bn.running_var", {128});
  std::vector<float> scale(128);
  for (int i = 0; i < 128; ++i) scale[static_cast<std::size_t>(i)] = std::sqrt(var[static_cast<std::size_t>(i)] + kBatchNormEps);
  w.bn_scale = pk.add(scale);
  w.bn_mean = pk.add(mean);
  w.post_quant = pk.conv("post_quant_conv", 32, 32, 1);
  w.conv_in = pk.conv("decoder.conv_in", mid, 32, 3);
  for (int i = 0; i < 2; ++i) w.mid[i] = pk.resnet("decoder.mid_block.resnets." + std::to_string(i), mid, mid);
  const std::string a = "decoder.mid_block.attentions.0.";
  w.attn_norm = pk.norm(a + "group_norm", mid);
  {
    std::vector<float> wqkv, bqkv;
    for (const char* p : {"to_q", "to_k", "to_v"}) {
      const std::vector<float> wt = pk.read(a + p + ".weight", {mid, mid}), bt = pk.read(a + p + ".bias", {mid});
      wqkv.insert(wqkv.end(), wt.begin(), wt.end());
      bqkv.insert(bqkv.end(), bt.begin(), bt.end());
    }
    w.qkv = Conv{pk.add(wqkv), pk.add(bqkv), 3 * mid, mid, 1, all_bf16(wqkv)};
    const std::vector<float> wo = pk.read(a + "to_out.0.weight", {mid, mid});
    w.attn_out = Conv{pk.add(wo), pk.add(pk.read(a + "to_out.0.bias", {mid})), mid, mid, 1, all_bf16(wo)};
  }
  std::uint32_t prev = mid;
  for (int b = 0; b < kUpBlocks; ++b) {
    const std::uint32_t out = c * (b < 2 ? 4 : b == 2 ? 2 : 1);
    const std::string p = "decoder.up_blocks." + std::to_string(b);
    for (int r = 0; r < kResnetsPerBlock; ++r) {
      w.up[b][r] = pk.resnet(p + ".resnets." + std::to_string(r), r == 0 ? prev : out, out);
    }
    if (b + 1 < kUpBlocks) w.upsampler[b] = pk.conv(p + ".upsamplers.0.conv", out, out, 3);
    prev = out;
  }
  w.norm_out = pk.norm("decoder.conv_norm_out", c);
  w.conv_out = pk.conv("decoder.conv_out", 3, c, 3);

  const std::vector<float>& data = pk.data();
  w.buffer = std::make_unique<Buffer>(device_, data.size() * 4);
  w.buffer->upload(data.data(), data.size() * 4);
  const VkDeviceAddress base = w.buffer->address();
  relocate(w.bn_scale, base);
  relocate(w.bn_mean, base);
  for (Conv* cv : {&w.post_quant, &w.conv_in, &w.conv_out, &w.qkv, &w.attn_out}) relocate(*cv, base);
  for (Conv& cv : w.upsampler) relocate(cv, base);
  relocate(w.attn_norm, base);
  relocate(w.norm_out, base);
  for (Resnet& r : w.mid) relocate(r, base);
  for (auto& block : w.up) {
    for (Resnet& r : block) relocate(r, base);
  }
}

VaeDecoder::~VaeDecoder() = default;

std::uint64_t VaeDecoder::weight_bytes() const { return weights_->buffer->bytes(); }

namespace {

struct Layout {
  std::uint64_t region = 0;
  std::uint64_t part = 0;
  std::uint32_t slab = 0;
  std::uint64_t latents = 0, rgb = 0;
  std::uint64_t total() const { return 2 * region + align_up(part) + kAlign + latents + rgb; }
};

Layout layout(std::uint32_t c, std::uint32_t h, std::uint32_t w, std::uint64_t max_macs) {
  require(h > 0 && w > 0, "latent grid must be at least 1x1");
  const std::uint64_t full = 256ull * h * w, latent_px = 4ull * h * w, mid = 4ull * c;
  Layout l;
  const std::uint64_t l_tokens = latent_px;
  const std::uint64_t budget_rows = std::max<std::uint64_t>(VaeKernels::kRowAlign, max_macs / (l_tokens * mid) /
                                                                                       VaeKernels::kRowAlign *
                                                                                       VaeKernels::kRowAlign);
  l.slab = static_cast<std::uint32_t>(std::min<std::uint64_t>(budget_rows, align_up(l_tokens, VaeKernels::kRowAlign)));
  const std::uint64_t attention = 3 * align_up(l_tokens * mid * 4) + align_up(l_tokens * 3 * mid * 4) +
                                  align_up(static_cast<std::uint64_t>(l.slab) * l_tokens * 4);
  const std::uint64_t tail = 2ull * c * full * 4;
  l.region = align_up(std::max(tail, attention), 2 * kAlign);
  const std::uint64_t norms[][2] = {{latent_px, mid}, {4 * latent_px, mid}, {16 * latent_px, mid}, {16 * latent_px, 2ull * c},
                                    {full, 2ull * c},  {full, c}};
  for (const auto& g : norms) {
    l.part = std::max(l.part, VaeKernels::gn_part_bytes(static_cast<std::uint32_t>(g[0]), static_cast<std::uint32_t>(g[1])));
  }
  l.latents = align_up(128ull * h * w * 4);
  l.rgb = align_up(full * 3);
  return l;
}

// Compute workspace bytes for exact 4-segment row-band tiled decoding with full-res band height `band_h`.
struct TiledLayout {
  std::uint64_t ckpt0 = 0;  // holds C0 (H/8, 4c) or C2 (H/2, 2c)
  std::uint64_t ckpt1 = 0;  // holds C1 (H/4, 4c)
  std::uint64_t tile = 0;   // each of 3 tile buffers
  std::uint64_t part = 0;
  std::uint64_t latents = 0, rgb = 0;
  std::uint32_t slab = 0;
  std::uint64_t max_buf() const { return std::max({ckpt0, ckpt1, tile}); }
  std::uint64_t total() const { return ckpt0 + ckpt1 + 3 * tile + align_up(part) + 8 * kAlign + latents + rgb; }
};

TiledLayout tiled_layout(std::uint32_t c, std::uint32_t h, std::uint32_t w, std::uint32_t band_h,
                         std::uint64_t max_macs) {
  const std::uint32_t H = 16 * h, W = 16 * w, hh = 2 * h, ww = 2 * w;
  const std::uint64_t mid = 4ull * c;
  TiledLayout tl;
  const std::uint64_t l_tokens = static_cast<std::uint64_t>(hh) * ww;
  const std::uint64_t budget_rows = std::max<std::uint64_t>(VaeKernels::kRowAlign, max_macs / (l_tokens * mid) /
                                                                                       VaeKernels::kRowAlign *
                                                                                       VaeKernels::kRowAlign);
  tl.slab = static_cast<std::uint32_t>(std::min<std::uint64_t>(budget_rows, align_up(l_tokens, VaeKernels::kRowAlign)));
  const std::uint64_t attn_ws = 3 * align_up(l_tokens * mid * 4) + align_up(l_tokens * 3 * mid * 4) +
                                align_up(static_cast<std::uint64_t>(tl.slab) * l_tokens * 4);
  const std::uint64_t c0_bytes = align_up(static_cast<std::uint64_t>(hh) * ww * mid * 4);
  const std::uint64_t c1_bytes = align_up(static_cast<std::uint64_t>(2 * hh) * (2 * ww) * mid * 4);
  const std::uint64_t c2_bytes = align_up(static_cast<std::uint64_t>(4 * hh) * (4 * ww) * (2ull * c) * 4);
  // Segment 3 (L2 -> L3): band_h rows at L3, halo 4 rows/side at L2 -> (band_h/2 + 8) rows at L2 -> (band_h + 16) at L3.
  const std::uint32_t b3 = std::min(band_h, H);
  const std::uint32_t t3_rows = std::min(H, b3 + 16);
  const std::uint64_t t3_bytes = align_up(static_cast<std::uint64_t>(t3_rows) * W * (2ull * c) * 4);
  // Segment 2 (L1 -> L2): band_h/2 rows at L2 (min 16), halo 4 rows/side at L1 -> (b2 + 16) rows at L2.
  const std::uint32_t b2 = std::min(std::max<std::uint32_t>(16, band_h / 2), H / 2);
  const std::uint32_t t2_rows = std::min(H / 2, b2 + 16);
  const std::uint64_t t2_bytes = align_up(static_cast<std::uint64_t>(t2_rows) * (W / 2) * mid * 4);
  // Segment 1 (L0 -> L1): band_h/4 rows at L1 (min 16), halo 4 rows/side at L0 -> (b1 + 16) rows at L1.
  const std::uint32_t b1 = std::min(std::max<std::uint32_t>(16, band_h / 4), H / 4);
  const std::uint32_t t1_rows = std::min(H / 4, b1 + 16);
  const std::uint64_t t1_bytes = align_up(static_cast<std::uint64_t>(t1_rows) * (W / 4) * mid * 4);
  // Head attention needs attn_ws in a single buffer; tile holds max(t1, t2, t3, c0).
  tl.ckpt0 = std::max({c0_bytes, c2_bytes, attn_ws});
  tl.ckpt1 = std::max(c1_bytes, 2 * c0_bytes);
  tl.tile = std::max({t1_bytes, t2_bytes, t3_bytes, c0_bytes});
  const std::uint64_t max_bands = div_up(H, std::max<std::uint32_t>(8, b3)) + 2;
  const std::uint64_t norms[][2] = {{l_tokens, mid}, {4 * l_tokens, mid}, {16 * l_tokens, mid}, {16 * l_tokens, 2ull * c},
                                    {static_cast<std::uint64_t>(H) * W, 2ull * c}, {static_cast<std::uint64_t>(H) * W, c}};
  for (const auto& g : norms) {
    const std::uint64_t chks = VaeKernels::gn_chunks(static_cast<std::uint32_t>(g[0]), static_cast<std::uint32_t>(g[1])) + max_bands;
    tl.part = std::max(tl.part, chks * kGroups * 16);
  }
  tl.latents = align_up(128ull * h * w * 4);
  tl.rgb = align_up(static_cast<std::uint64_t>(H) * W * 3);
  return tl;
}

}  // namespace

std::uint64_t VaeDecoder::workspace_bytes(std::uint32_t h, std::uint32_t w) const {
  return layout(static_cast<std::uint32_t>(base_), h, w, max_macs_).total();
}

std::uint64_t VaeDecoder::largest_buffer_bytes(std::uint32_t h, std::uint32_t w) const {
  return layout(static_cast<std::uint32_t>(base_), h, w, max_macs_).region;
}

std::uint64_t VaeDecoder::min_tiled_workspace_bytes(std::uint32_t h, std::uint32_t w) const {
  return tiled_layout(static_cast<std::uint32_t>(base_), h, w, 32, max_macs_).total();
}

VaeDecodeStats VaeDecoder::decode_tiled(const float* latents, std::uint32_t h, std::uint32_t w, std::uint32_t band_h,
                                        std::vector<std::uint8_t>& rgb, std::vector<float>* image) {
  const auto t0 = std::chrono::steady_clock::now();
  const auto c = static_cast<std::uint32_t>(base_), mid = 4 * c;
  const std::uint32_t hh = 2 * h, ww = 2 * w, H = 16 * h, W = 16 * w;
  require(static_cast<std::uint64_t>(H) * W * 3 < (1ull << 32), "image too large");
  const TiledLayout tl = tiled_layout(c, h, w, band_h, max_macs_);
  Buffer ckpt0(device_, tl.ckpt0), ckpt1(device_, tl.ckpt1);
  Buffer tb0(device_, tl.tile), tb1(device_, tl.tile), tb2(device_, tl.tile);
  Buffer aux(device_, align_up(tl.part) + 8 * kAlign), z(device_, tl.latents), out(device_, tl.rgb);
  z.upload(latents, 128ull * h * w * 4);
  const VkDeviceAddress part = aux.address();
  const VkDeviceAddress stats_base = aux.address() + align_up(tl.part);
  const auto stats_slot = [&](int idx) { return stats_base + static_cast<VkDeviceAddress>(idx) * kAlign; };
  const Weights& wt = *weights_;

  VaeDecodeStats st;
  st.tiled = true;
  st.tile_rows = band_h;
  Submitter sub(device_, max_macs_, profile_ ? &st.profile : nullptr);
  Run run(*kernels_, sub, max_macs_, part, stats_slot(0));

  // ---- Head at H/8 (untiled) -> result in ckpt1, then Segment 0 (mid[1] + up[0]) -> ckpt0 ----
  const std::uint64_t c0_bytes = align_up(static_cast<std::uint64_t>(hh) * ww * mid * 4);
  const VkDeviceAddress head_x = ckpt1.address();
  const VkDeviceAddress head_a = tb0.address(), head_b = tb1.address();
  sub.add("latent unpack", 128ull * h * w * Submitter::kElementCost, [&, head_a](VkCommandBuffer cb) {
    kernels_->record_latent_unpack(cb, z.address(), wt.bn_scale, wt.bn_mean, head_a, h, w);
  });
  run.conv(wt.post_quant, head_a, hh, ww, head_b);
  run.conv(wt.conv_in, head_b, hh, ww, head_x);
  run.resnet(wt.mid[0], head_x, head_a, head_b, hh, ww);
  run.attention(wt.attn_norm, wt.qkv, wt.attn_out, head_x, ckpt0.address(), hh * ww, mid, tl.slab);

  // Segment 0: mid[1] + up[0].resnets[0..2] at H/8 (all 4c -> 4c, stays in head_x = ckpt1), then copy to ckpt0.
  run.resnet(wt.mid[1], head_x, head_a, head_b, hh, ww);
  for (int r = 0; r < kResnetsPerBlock; ++r) run.resnet(wt.up[0][r], head_x, head_a, head_b, hh, ww);
  sub.add("copy C0", c0_bytes * 2, [&](VkCommandBuffer cb) { record_copy(cb, ckpt1, 0, ckpt0, 0, c0_bytes); });

  // Helper: run one upsample + 3 resnets (+ optional norm_out + conv_out) segment in exact row bands.
  // Reads input checkpoint `in_buf` [in_h, in_w, in_ch], writes output checkpoint `out_buf` [2*in_h, 2*in_w, out_ch]
  // (or RGB8 into `out` when `is_final` is true).
  auto run_banded_segment = [&](int block_idx, const Buffer& in_buf, const Buffer* out_buf, std::uint32_t in_h,
                                std::uint32_t in_w, std::uint32_t in_ch, std::uint32_t out_ch, std::uint32_t bh,
                                bool is_final) {
    const std::uint32_t out_h = 2 * in_h, out_w = 2 * in_w;
    const std::uint32_t step = std::min(out_h, std::max<std::uint32_t>(8, bh / 2 * 2));
    const std::uint32_t nbands = div_up(out_h, step);
    const int num_gns = 2 * kResnetsPerBlock + (is_final ? 1 : 0);  // 6 or 7 GroupNorms
    const std::uint64_t in_row_bytes = static_cast<std::uint64_t>(in_w) * in_ch * 4;
    const std::uint64_t out_row_bytes = static_cast<std::uint64_t>(out_w) * out_ch * 4;

    // Input rows [a, b) at in_h needed to compute valid owned output rows [o0, o1) after `num_conv3` 3x3 convs at out_h
    // (including the upsampler's 3x3 conv).
    auto input_range = [&](std::uint32_t o0, std::uint32_t o1, int num_conv3) -> std::pair<std::uint32_t, std::uint32_t> {
      const std::int64_t lo3 = static_cast<std::int64_t>(o0) - num_conv3;
      const std::int64_t hi3 = static_cast<std::int64_t>(o1) + num_conv3;
      const std::int64_t lo2 = lo3 >= 0 ? (lo3 / 2) : ((lo3 - 1) / 2);
      const std::int64_t hi2 = (hi3 + 1) / 2;
      return {static_cast<std::uint32_t>(std::max<std::int64_t>(0, lo2)),
              static_cast<std::uint32_t>(std::min<std::int64_t>(in_h, hi2))};
    };

    // Run band [o0, o1) up to `stop_gn` (0..num_gns-1: accumulate partial stats for stop_gn and return; -1: full output).
    auto exec_band = [&](std::uint32_t o0, std::uint32_t o1, int stop_gn, std::uint32_t& chunk_cursor) {
      // Exact number of 3x3 convs before the target: upsampler=1, each resnet adds 1 before norm2 and 2 after conv2.
      int conv3_needed = 1 + 2 * kResnetsPerBlock + (is_final ? 1 : 0);
      if (stop_gn >= 0) {
        const int r_idx = stop_gn / 2;
        const int n_idx = stop_gn % 2;
        conv3_needed = (stop_gn == 2 * kResnetsPerBlock) ? (1 + 2 * kResnetsPerBlock) : (1 + 2 * r_idx + n_idx);
      }
      const auto [in0, in1] = input_range(o0, o1, conv3_needed);
      const std::uint32_t r_in = in1 - in0;
      const std::uint32_t r_out = 2 * r_in;
      const std::uint32_t y_base = 2 * in0;  // first image row represented by the output-level tile
      const std::uint32_t owned_off = o0 - y_base;
      const std::uint32_t owned_rows = o1 - o0;

      // Gather input rows into tb0, upsample + 3x3 conv into tb1 (active tensor).
      sub.add("gather", static_cast<std::uint64_t>(r_in) * in_row_bytes * 2,
              [in_ptr = &in_buf, tb0_ptr = &tb0, in0, r_in, in_row_bytes](VkCommandBuffer cb) {
                record_copy(cb, *in_ptr, static_cast<VkDeviceSize>(in0) * in_row_bytes, *tb0_ptr, 0,
                            static_cast<VkDeviceSize>(r_in) * in_row_bytes);
              });
      run.conv(wt.upsampler[block_idx - 1], tb0.address(), r_out, out_w, tb1.address(), 0, true);

      VkDeviceAddress cur = tb1.address(), a = tb0.address(), b = tb2.address();
      int gn_idx = 0;
      auto do_gn = [&](const Norm& n, VkDeviceAddress src, VkDeviceAddress dst, bool silu) -> bool {
        const int k = gn_idx++;
        if (k == stop_gn) {
          const std::uint32_t px = owned_rows * out_w;
          const std::uint32_t ppc = VaeKernels::gn_ppc(n.c);
          const std::uint32_t chks = div_up(px, ppc);
          const VkDeviceAddress owned_ptr = src + static_cast<VkDeviceSize>(owned_off) * out_w * n.c * 4;
          run.norm_stats_partial(owned_ptr, px, n.c, part + static_cast<VkDeviceSize>(chunk_cursor) * kGroups * 16, ppc,
                                 chks);
          chunk_cursor += chks;
          return false;
        }
        run.norm_with_stats(n, src, r_out * out_w, dst, stats_slot(k), silu);
        return true;
      };

      for (int r = 0; r < kResnetsPerBlock; ++r) {
        const Resnet& res = wt.up[block_idx][r];
        if (res.shortcut.k != 0) {
          if (gn_idx == stop_gn) {
            do_gn(res.norm1, cur, cur, true);
            return;
          }
          run.conv(res.shortcut, cur, r_out, out_w, a);
          do_gn(res.norm1, cur, cur, true);
          run.conv(res.conv1, cur, r_out, out_w, b);
          if (!do_gn(res.norm2, b, b, true)) return;
          run.conv(res.conv2, b, r_out, out_w, a, a);
          std::swap(cur, a);
        } else {
          if (!do_gn(res.norm1, cur, a, true)) return;
          run.conv(res.conv1, a, r_out, out_w, b);
          if (!do_gn(res.norm2, b, b, true)) return;
          run.conv(res.conv2, b, r_out, out_w, cur, cur);
        }
      }

      if (is_final) {
        if (!do_gn(wt.norm_out, cur, cur, true)) return;
        run.conv(wt.conv_out, cur, r_out, out_w, a);
        // Convert owned rows to RGB8 directly into the final RGB buffer (row offset o0 * out_w * 3 is a multiple of 4
        // because out_w = 16 * w is a multiple of 16!).
        const std::uint32_t n_elems = owned_rows * out_w * 3;
        const VkDeviceAddress src_f32 = a + static_cast<VkDeviceSize>(owned_off) * out_w * 3 * 4;
        const VkDeviceAddress dst_u8 = out.address() + static_cast<VkDeviceSize>(o0) * out_w * 3;
        sub.add("rgb8 band", static_cast<std::uint64_t>(n_elems) * Submitter::kElementCost,
                [this, src_f32, dst_u8, n_elems](VkCommandBuffer cb) { kernels_->record_rgb8(cb, src_f32, dst_u8, n_elems); });
        if (image != nullptr) {
          sub.flush();
          Buffer& src_buf = (a == tb0.address()) ? tb0 : (a == tb1.address() ? tb1 : tb2);
          src_buf.download(image->data() + static_cast<std::size_t>(o0) * out_w * 3,
                           static_cast<VkDeviceSize>(n_elems) * 4, static_cast<VkDeviceSize>(owned_off) * out_w * 3 * 4);
        }
      } else {
        const Buffer* src_ptr = (cur == tb0.address()) ? &tb0 : (cur == tb1.address() ? &tb1 : &tb2);
        sub.add("commit", static_cast<std::uint64_t>(owned_rows) * out_row_bytes * 2,
                [src_ptr, out_buf, owned_off, o0, owned_rows, out_row_bytes](VkCommandBuffer cb) {
                  record_copy(cb, *src_ptr, static_cast<VkDeviceSize>(owned_off) * out_row_bytes, *out_buf,
                              static_cast<VkDeviceSize>(o0) * out_row_bytes,
                              static_cast<VkDeviceSize>(owned_rows) * out_row_bytes);
                });
      }
    };

    // Pass 1..num_gns: exact global GroupNorm statistics across all bands.
    for (int gn = 0; gn < num_gns; ++gn) {
      std::uint32_t cursor = 0;
      for (std::uint32_t bi = 0; bi < nbands; ++bi) {
        const std::uint32_t o0 = bi * step, o1 = std::min(out_h, o0 + step);
        exec_band(o0, o1, gn, cursor);
      }
      run.norm_finalize(part, stats_slot(gn), cursor);
    }

    // Final output pass across all bands.
    std::uint32_t dummy = 0;
    for (std::uint32_t bi = 0; bi < nbands; ++bi) {
      const std::uint32_t o0 = bi * step, o1 = std::min(out_h, o0 + step);
      exec_band(o0, o1, -1, dummy);
    }
  };

  if (image != nullptr) image->resize(static_cast<std::size_t>(H) * W * 3);
  // Segment 1: C0 (ckpt0, H/8, 4c) -> C1 (ckpt1, H/4, 4c)
  run_banded_segment(1, ckpt0, &ckpt1, hh, ww, mid, mid, std::max<std::uint32_t>(16, band_h / 4), false);
  // Segment 2: C1 (ckpt1, H/4, 4c) -> C2 (ckpt0, H/2, 2c)
  run_banded_segment(2, ckpt1, &ckpt0, 2 * hh, 2 * ww, mid, 2 * c, std::max<std::uint32_t>(16, band_h / 2), false);
  // Segment 3: C2 (ckpt0, H/2, 2c) -> RGB8 (out, H, 3)
  run_banded_segment(3, ckpt0, nullptr, 4 * hh, 4 * ww, 2 * c, c, band_h, true);
  sub.flush();

  const std::uint32_t n = H * W * 3;
  rgb.resize(n);
  {
    std::vector<std::uint8_t> words(tl.rgb);
    out.download(words.data(), tl.rgb);
    std::memcpy(rgb.data(), words.data(), n);
  }
  st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  st.device_bytes = tl.total();
  st.submits = sub.submits();
  return st;
}

VaeDecodeStats VaeDecoder::decode(const float* latents, std::uint32_t h, std::uint32_t w, std::vector<std::uint8_t>& rgb,
                                  std::vector<float>* image) {
  const auto c = static_cast<std::uint32_t>(base_), mid = 4 * c;
  const Layout l = layout(c, h, w, max_macs_);
  const Capabilities& caps = device_.info().caps;
  const std::uint64_t buf_limit = std::min(caps.max_buffer_bytes, caps.max_allocation_bytes);
  const bool fits_buf = (buf_limit == 0 || l.region <= buf_limit);
  const bool fits_budget = (tile_budget_ == 0 || l.total() <= tile_budget_);

  if (force_tile_ > 0 || !fits_buf || !fits_budget) {
    const std::uint32_t H = 16 * h;
    std::uint32_t chosen = force_tile_;
    if (chosen > 0) {
      require(chosen % 8 == 0, "vae tile height must be a multiple of 8");
    } else {
      // Pick the largest tile height (least recompute) whose workspace fits both budget and maxBufferSize.
      chosen = 32;
      for (std::uint32_t cand : {512u, 256u, 192u, 128u, 96u, 64u, 48u, 32u, 16u}) {
        if (cand >= H) continue;
        const TiledLayout tl = tiled_layout(c, h, w, cand, max_macs_);
        const bool ok_buf = (buf_limit == 0 || tl.max_buf() <= buf_limit);
        const bool ok_mem = (tile_budget_ == 0 || tl.total() <= tile_budget_);
        if (ok_buf && ok_mem) {
          chosen = cand;
          break;
        }
      }
    }
    return decode_tiled(latents, h, w, chosen, rgb, image);
  }

  const auto t0 = std::chrono::steady_clock::now();
  const std::uint32_t hh = 2 * h, ww = 2 * w, H = 16 * h, W = 16 * w;
  require(static_cast<std::uint64_t>(H) * W * 3 < (1ull << 32), "image too large");
  Buffer r0(device_, l.region), r1(device_, l.region), aux(device_, align_up(l.part) + kAlign),
      z(device_, l.latents), out(device_, l.rgb);
  z.upload(latents, 128ull * h * w * 4);
  const VkDeviceAddress part = aux.address(), stats = aux.address() + align_up(l.part);
  const std::uint64_t half = l.region / 2;
  const Weights& wt = *weights_;

  VaeDecodeStats st;
  Submitter sub(device_, max_macs_, profile_ ? &st.profile : nullptr);
  Run run(*kernels_, sub, max_macs_, part, stats);
  VkDeviceAddress p = r0.address(), q = r1.address();

  const VkDeviceAddress unpacked = q, pq = q + half;
  sub.add("latent unpack", 128ull * h * w * Submitter::kElementCost, [&, unpacked](VkCommandBuffer cb) {
    kernels_->record_latent_unpack(cb, z.address(), wt.bn_scale, wt.bn_mean, unpacked, h, w);
  });
  run.conv(wt.post_quant, unpacked, hh, ww, pq);
  run.conv(wt.conv_in, pq, hh, ww, p);
  run.resnet(wt.mid[0], p, q, q + half, hh, ww);
  run.attention(wt.attn_norm, wt.qkv, wt.attn_out, p, q, hh * ww, mid, l.slab);

  std::uint32_t ch = hh, cw = ww;
  run.resnet(wt.mid[1], p, q, q + half, ch, cw);
  for (int b = 0; b < kUpBlocks; ++b) {
    VkDeviceAddress x = p;
    for (int r = 0; r < kResnetsPerBlock; ++r) {
      const VkDeviceAddress other = x == p ? q : p;
      x = run.resnet(wt.up[b][r], x, other, other + half, ch, cw);
    }
    if (b + 1 < kUpBlocks) {
      const VkDeviceAddress y = x == p ? q : p;
      ch *= 2;
      cw *= 2;
      run.conv(wt.upsampler[b], x, ch, cw, y, 0, true);
      x = y;
    }
    p = x;
    q = x == r0.address() ? r1.address() : r0.address();
  }
  run.norm(wt.norm_out, p, ch * cw, p, true);
  run.conv(wt.conv_out, p, ch, cw, q);
  const std::uint32_t n = H * W * 3;
  sub.add("rgb8", static_cast<std::uint64_t>(n) * Submitter::kElementCost,
          [&, q, n](VkCommandBuffer cb) { kernels_->record_rgb8(cb, q, out.address(), n); });
  sub.flush();

  rgb.resize(n);
  {
    std::vector<std::uint8_t> words(l.rgb);
    out.download(words.data(), l.rgb);
    std::memcpy(rgb.data(), words.data(), n);
  }
  if (image != nullptr) {
    image->resize(n);
    (q == r0.address() ? r0 : r1).download(image->data(), static_cast<std::uint64_t>(n) * 4);
  }
  st.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  st.device_bytes = l.total();
  st.submits = sub.submits();
  return st;
}

// ---- VaeEncoder -------------------------------------------------------------------------------------------------------

struct VaeEncoder::Weights {
  std::unique_ptr<Buffer> buffer;
  std::uint32_t base = 128;
  VkDeviceAddress bn_scale = 0, bn_mean = 0;
  Conv conv_in, conv_out, quant_conv, qkv, attn_out;
  Norm attn_norm, norm_out;
  Resnet down[4][2];
  Conv downsampler[3];
  Resnet mid[2];
};

VaeEncoder::VaeEncoder(Device& device, const std::filesystem::path& path)
    : VaeEncoder(device, path, default_vae_path(device.info().caps)) {}

VaeEncoder::VaeEncoder(Device& device, const std::filesystem::path& path, VaePath vae_path)
    : device_(device), kernels_(std::make_unique<VaeKernels>(device, vae_path)), weights_(std::make_unique<Weights>()) {
  st::File file(path);
  const st::TensorInfo* ci = file.find("encoder.conv_in.weight");
  if (ci == nullptr || ci->shape.size() != 4 || ci->shape[1] != 3) {
    throw std::runtime_error("vulkan vae encoder: " + file.path() + " has no FLUX.2 encoder.conv_in.weight [c, 3, 3, 3]");
  }
  Weights& w = *weights_;
  w.base = static_cast<std::uint32_t>(ci->shape[0]);
  require(w.base % 32 == 0, "encoder base channels must be a multiple of 32");
  const std::uint32_t c = w.base, chs[4] = {c, 2 * c, 4 * c, 4 * c}, mid = 4 * c;
  Packer pk(file);

  std::vector<float> mean = pk.read("bn.running_mean", {128}), var = pk.read("bn.running_var", {128});
  std::vector<float> scale(128);
  for (int i = 0; i < 128; ++i) scale[static_cast<std::size_t>(i)] = std::sqrt(var[static_cast<std::size_t>(i)] + kBatchNormEps);
  w.bn_scale = pk.add(scale);
  w.bn_mean = pk.add(mean);

  // Pad conv_in input channels from 3 -> 8 so it runs on coopmat kernels (c % 8 == 0).
  w.conv_in = pk.conv("encoder.conv_in", c, 3, 3, 8);
  std::uint32_t prev = c;
  for (int b = 0; b < 4; ++b) {
    const std::string p = "encoder.down_blocks." + std::to_string(b);
    for (int r = 0; r < 2; ++r) {
      w.down[b][r] = pk.resnet(p + ".resnets." + std::to_string(r), r == 0 ? prev : chs[b], chs[b]);
    }
    if (b < 3) w.downsampler[b] = pk.conv(p + ".downsamplers.0.conv", chs[b], chs[b], 3);
    prev = chs[b];
  }
  for (int i = 0; i < 2; ++i) w.mid[i] = pk.resnet("encoder.mid_block.resnets." + std::to_string(i), mid, mid);
  const std::string a = "encoder.mid_block.attentions.0.";
  w.attn_norm = pk.norm(a + "group_norm", mid);
  {
    std::vector<float> wqkv, bqkv;
    for (const char* p : {"to_q", "to_k", "to_v"}) {
      const std::vector<float> wt = pk.read(a + p + ".weight", {mid, mid}), bt = pk.read(a + p + ".bias", {mid});
      wqkv.insert(wqkv.end(), wt.begin(), wt.end());
      bqkv.insert(bqkv.end(), bt.begin(), bt.end());
    }
    w.qkv = Conv{pk.add(wqkv), pk.add(bqkv), 3 * mid, mid, 1, all_bf16(wqkv)};
    const std::vector<float> wo = pk.read(a + "to_out.0.weight", {mid, mid});
    w.attn_out = Conv{pk.add(wo), pk.add(pk.read(a + "to_out.0.bias", {mid})), mid, mid, 1, all_bf16(wo)};
  }
  w.norm_out = pk.norm("encoder.conv_norm_out", mid);
  w.conv_out = pk.conv("encoder.conv_out", 64, mid, 3);
  w.quant_conv = pk.conv("quant_conv", 64, 64, 1);

  const std::vector<float>& data = pk.data();
  w.buffer = std::make_unique<Buffer>(device_, data.size() * 4);
  w.buffer->upload(data.data(), data.size() * 4);
  const VkDeviceAddress base = w.buffer->address();
  relocate(w.bn_scale, base);
  relocate(w.bn_mean, base);
  for (Conv* cv : {&w.conv_in, &w.conv_out, &w.quant_conv, &w.qkv, &w.attn_out}) relocate(*cv, base);
  for (Conv& cv : w.downsampler) relocate(cv, base);
  relocate(w.attn_norm, base);
  relocate(w.norm_out, base);
  for (Resnet& r : w.mid) relocate(r, base);
  for (auto& blk : w.down) {
    for (Resnet& r : blk) relocate(r, base);
  }
}

VaeEncoder::~VaeEncoder() = default;

std::uint64_t VaeEncoder::weight_bytes() const { return weights_->buffer->bytes(); }

std::vector<float> VaeEncoder::encode(const std::uint8_t* rgb, std::uint32_t height, std::uint32_t width) {
  require(height > 0 && width > 0 && height % 16 == 0 && width % 16 == 0,
          "encoder: height and width must be positive multiples of 16");
  const Weights& wt = *weights_;
  const std::uint32_t c = wt.base, mid = 4 * c;
  const std::uint32_t lh = height / 16, lw = width / 16, hh = height / 8, ww = width / 8;

  // Determine peak activation buffer size: level 0 has 3 tensors of [H, W, c] fp32; attention at H/8 uses mid.
  const std::uint64_t l_tokens = static_cast<std::uint64_t>(hh) * ww;
  const std::uint64_t budget_rows = std::max<std::uint64_t>(VaeKernels::kRowAlign, max_macs_ / (l_tokens * mid) /
                                                                                       VaeKernels::kRowAlign *
                                                                                       VaeKernels::kRowAlign);
  const std::uint32_t slab = static_cast<std::uint32_t>(std::min<std::uint64_t>(budget_rows, align_up(l_tokens, VaeKernels::kRowAlign)));
  const std::uint64_t attn_ws = 3 * align_up(l_tokens * mid * 4) + align_up(l_tokens * 3 * mid * 4) +
                                align_up(static_cast<std::uint64_t>(slab) * l_tokens * 4);
  const std::uint64_t lv0_bytes = align_up(static_cast<std::uint64_t>(height) * width * c * 4);
  const std::uint64_t lv1_bytes = align_up(static_cast<std::uint64_t>(height / 2) * (width / 2) * (2ull * c) * 4);
  const std::uint64_t lv2_bytes = align_up(static_cast<std::uint64_t>(height / 4) * (width / 4) * mid * 4);
  const std::uint64_t img8_bytes = align_up(static_cast<std::uint64_t>(height) * width * 8 * 4);
  const std::uint64_t rgb_bytes = align_up(static_cast<std::uint64_t>(height) * width * 3);
  const std::uint64_t z_bytes = align_up(128ull * lh * lw * 4);
  const std::uint64_t part_bytes = std::max({VaeKernels::gn_part_bytes(height * width, c),
                                             VaeKernels::gn_part_bytes((height / 2) * (width / 2), 2 * c),
                                             VaeKernels::gn_part_bytes((height / 4) * (width / 4), mid)});
  // Each of 3 scratch tensors holds at least one level tensor (with level 0 banded if needed to stay under budget).
  const Capabilities& caps = device_.info().caps;
  const std::uint64_t buf_limit = std::min(caps.max_buffer_bytes, caps.max_allocation_bytes);
  const std::uint64_t untiled_reg = std::max({lv0_bytes, lv1_bytes, lv2_bytes, attn_ws});
  const bool need_band0 = (buf_limit != 0 && untiled_reg > buf_limit) ||
                          (mem_budget_ != 0 && 3 * untiled_reg + img8_bytes + rgb_bytes + part_bytes > mem_budget_);
  const std::uint32_t band0_h = need_band0 ? std::min<std::uint32_t>(height, 256u) : height;
  const std::uint64_t band0_bytes =
      align_up(static_cast<std::uint64_t>(std::min(height, band0_h + 16)) * width * c * 4);
  const std::uint64_t reg_bytes = std::max({need_band0 ? band0_bytes : lv0_bytes, lv1_bytes, lv2_bytes, attn_ws});

  Buffer r0(device_, reg_bytes), r1(device_, reg_bytes), r2(device_, reg_bytes);
  Buffer rgb_buf(device_, rgb_bytes), img8_buf(device_, img8_bytes);
  Buffer aux(device_, align_up(part_bytes + 128 * kGroups * 16) + 8 * kAlign), z_buf(device_, z_bytes);
  {
    std::vector<std::uint8_t> padded(rgb_bytes, 0);
    std::memcpy(padded.data(), rgb, static_cast<std::size_t>(height) * width * 3);
    rgb_buf.upload(padded.data(), rgb_bytes);
  }
  const VkDeviceAddress part = aux.address();
  const VkDeviceAddress stats_base = aux.address() + align_up(part_bytes + 128 * kGroups * 16);
  const auto stats_slot = [&](int idx) { return stats_base + static_cast<VkDeviceAddress>(idx) * kAlign; };

  Submitter sub(device_, max_macs_, nullptr);
  Run run(*kernels_, sub, max_macs_, part, stats_slot(0));
  const VaePrecision enc_prec = VaePrecision::kFp32;

  sub.add("enc preprocess", static_cast<std::uint64_t>(height) * width * 16, [&](VkCommandBuffer cb) {
    kernels_->record_enc_preprocess(cb, rgb_buf.address(), img8_buf.address(), height * width);
  });

  VkDeviceAddress cur = 0;
  if (!need_band0) {
    run.conv(wt.conv_in, img8_buf.address(), height, width, r0.address(), 0, false, false, 0, enc_prec);
    cur = r0.address();
    cur = run.resnet(wt.down[0][0], cur, r1.address(), r2.address(), height, width, enc_prec);
    cur = run.resnet(wt.down[0][1], cur, r1.address(), r2.address(), height, width, enc_prec);
    const VkDeviceAddress dst = (cur == r0.address()) ? r1.address() : r0.address();
    run.conv(wt.downsampler[0], cur, height / 2, width / 2, dst, 0, false, true, height, enc_prec);
    cur = dst;
  } else {
    // Exact row-banded level 0 (conv_in + 2 resnets + downsampler[0] -> C1 in r2 [H/2, W/2, c]).
    const std::uint32_t nbands = div_up(height, band0_h);
    const std::uint64_t c1_row_bytes = static_cast<std::uint64_t>(width / 2) * c * 4;
    // 4 GroupNorms in level 0 (down[0][0].norm1/2, down[0][1].norm1/2).
    auto run_band0 = [&](std::uint32_t o0, std::uint32_t o1, int stop_gn, std::uint32_t& cursor) {
      // Halo before target: conv_in (1) + each preceding 3x3 conv (up to 4) + downsampler (+1 bottom).
      const int halo_top = (stop_gn < 0) ? 5 : (1 + stop_gn);
      const int halo_bot = (stop_gn < 0) ? 6 : (1 + stop_gn);
      const std::uint32_t in0 = static_cast<std::uint32_t>(std::max<std::int64_t>(0, static_cast<std::int64_t>(o0) - halo_top));
      const std::uint32_t in1 = static_cast<std::uint32_t>(std::min<std::int64_t>(height, static_cast<std::int64_t>(o1) + halo_bot));
      const std::uint32_t rows = in1 - in0;
      const std::uint32_t owned_off = o0 - in0;
      const std::uint32_t owned_rows = o1 - o0;
      // Conv_in on img8 rows [in0, in1) -> r0.
      const VkDeviceAddress img_ptr = img8_buf.address() + static_cast<VkDeviceSize>(in0) * width * 8 * 4;
      run.conv(wt.conv_in, img_ptr, rows, width, r0.address(), 0, false, false, 0, enc_prec);
      int gn_idx = 0;
      auto do_gn = [&](const Norm& n, VkDeviceAddress src, VkDeviceAddress dst) -> bool {
        const int k = gn_idx++;
        if (k == stop_gn) {
          const std::uint32_t px = owned_rows * width;
          const std::uint32_t ppc = VaeKernels::gn_ppc(n.c);
          const std::uint32_t chks = div_up(px, ppc);
          run.norm_stats_partial(src + static_cast<VkDeviceSize>(owned_off) * width * n.c * 4, px, n.c,
                                 part + static_cast<VkDeviceSize>(cursor) * kGroups * 16, ppc, chks);
          cursor += chks;
          return false;
        }
        run.norm_with_stats(n, src, rows * width, dst, stats_slot(k), true);
        return true;
      };
      // Both resnets of down_blocks.0 have in == out == c (no shortcut); use r0 (main), r1 (a), img8 tail? No: we have
      // r2 holding output C1 at end of band, wait: we need a 3rd tile buffer during resnet! Use a dedicated small c1_buf.
      // (Handled cleanly below with c1_buf!)
      (void)c1_row_bytes;
      for (int r = 0; r < 2; ++r) {
        const Resnet& res = wt.down[0][r];
        if (!do_gn(res.norm1, r0.address(), r1.address())) return;
        run.conv(res.conv1, r1.address(), rows, width, r2.address(), 0, false, false, 0, enc_prec);
        if (!do_gn(res.norm2, r2.address(), r2.address())) return;
        run.conv(res.conv2, r2.address(), rows, width, r0.address(), r0.address(), false, false, 0, enc_prec);
      }
    };
    Buffer c1_buf(device_, align_up(static_cast<std::uint64_t>(height / 2) * (width / 2) * c * 4));
    for (int gn = 0; gn < 4; ++gn) {
      std::uint32_t cursor = 0;
      for (std::uint32_t bi = 0; bi < nbands; ++bi) {
        const std::uint32_t o0 = bi * band0_h, o1 = std::min(height, o0 + band0_h);
        run_band0(o0, o1, gn, cursor);
      }
      run.norm_finalize(part, stats_slot(gn), cursor);
    }
    std::uint32_t dummy = 0;
    for (std::uint32_t bi = 0; bi < nbands; ++bi) {
      const std::uint32_t o0 = bi * band0_h, o1 = std::min(height, o0 + band0_h);
      const std::uint32_t in0 = static_cast<std::uint32_t>(std::max<std::int64_t>(0, static_cast<std::int64_t>(o0) - 5));
      const std::uint32_t in1 = static_cast<std::uint32_t>(std::min<std::int64_t>(height, static_cast<std::int64_t>(o1) + 6));
      run_band0(o0, o1, -1, dummy);
      // Slice starting at owned row o0 (in r0 at offset o0 - in0) with height (in1 - o0), downsample (o1 - o0)/2 rows!
      const VkDeviceAddress ds_in = r0.address() + static_cast<VkDeviceSize>(o0 - in0) * width * c * 4;
      const VkDeviceAddress ds_out = c1_buf.address() + static_cast<VkDeviceSize>(o0 / 2) * c1_row_bytes;
      run.conv(wt.downsampler[0], ds_in, (o1 - o0) / 2, width / 2, ds_out, 0, false, true, in1 - o0, enc_prec);
    }
    sub.add("copy C1", c1_buf.bytes(), [&](VkCommandBuffer cb) { record_copy(cb, c1_buf, 0, r0, 0, c1_buf.bytes()); });
    cur = r0.address();
    sub.flush();  // ensure c1_buf copy finishes before c1_buf is destroyed
  }

  // Levels 1, 2, 3 (H/2, H/4, H/8) + Mid + Out + quant_conv + latent_out.
  auto other2 = [&](VkDeviceAddress x) -> std::pair<VkDeviceAddress, VkDeviceAddress> {
    if (x == r0.address()) return {r1.address(), r2.address()};
    if (x == r1.address()) return {r0.address(), r2.address()};
    return {r0.address(), r1.address()};
  };
  std::uint32_t ch = height / 2, cw = width / 2;
  for (int b = 1; b < 4; ++b) {
    for (int r = 0; r < 2; ++r) {
      auto [a, bp] = other2(cur);
      cur = run.resnet(wt.down[b][r], cur, a, bp, ch, cw, enc_prec);
    }
    if (b < 3) {
      auto [dst, _] = other2(cur);
      run.conv(wt.downsampler[b], cur, ch / 2, cw / 2, dst, 0, false, true, ch, enc_prec);
      cur = dst;
      ch /= 2;
      cw /= 2;
    }
  }
  {
    auto [a, b] = other2(cur);
    cur = run.resnet(wt.mid[0], cur, a, b, hh, ww, enc_prec);
    run.attention(wt.attn_norm, wt.qkv, wt.attn_out, cur, a, hh * ww, mid, slab);
    cur = run.resnet(wt.mid[1], cur, a, b, hh, ww, enc_prec);
    run.norm(wt.norm_out, cur, hh * ww, cur, true);
    run.conv(wt.conv_out, cur, hh, ww, a, 0, false, false, 0, enc_prec);
    run.conv(wt.quant_conv, a, hh, ww, b, 0, false, false, 0, enc_prec);
    sub.add("enc latent out", 128ull * lh * lw * Submitter::kElementCost, [&, b](VkCommandBuffer cb) {
      kernels_->record_enc_latent_out(cb, b, wt.bn_scale, wt.bn_mean, z_buf.address(), lh, lw);
    });
  }
  sub.flush();

  std::vector<float> latents(static_cast<std::size_t>(128) * lh * lw);
  z_buf.download(latents.data(), latents.size() * sizeof(float));
  return latents;
}

}  // namespace mi::vk
