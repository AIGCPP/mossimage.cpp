#include "block.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace mi::vk {
namespace {

const std::uint32_t kGemmSpirv[] = {
#include "gemm_plain.spv.inc"
};
const std::uint32_t kGemmCoopSpirv[] = {
#include "gemm_bf16_coop.spv.inc"
};
const std::uint32_t kNormSpirv[] = {
#include "norm_modulate.spv.inc"
};
const std::uint32_t kQkSpirv[] = {
#include "qk_norm_rope.spv.inc"
};
const std::uint32_t kElementwiseSpirv[] = {
#include "elementwise.spv.inc"
};
const std::uint32_t kAttentionSpirv[] = {
#include "attention_plain.spv.inc"
};
const std::uint32_t kAttentionCoopSpirv[] = {
#include "attention_coop.spv.inc"
};
const std::uint32_t kGemmCoopF16Spirv[] = {
#include "gemm_f16_coop.spv.inc"
};
const std::uint32_t kAttentionCoopF16Spirv[] = {
#include "attention_f16_coop.spv.inc"
};
const std::uint32_t kRowScaleSpirv[] = {
#include "row_scale.spv.inc"
};
const std::uint32_t kRotateQuantSpirv[] = {
#include "rotate_quantize.spv.inc"
};
const std::uint32_t kGemmInt8K32CoopSpirv[] = {
#include "gemm_int8_k32_coop.spv.inc"
};
const std::uint32_t kGemmInt8K16CoopSpirv[] = {
#include "gemm_int8_k16_coop.spv.inc"
};
const std::uint32_t kGemmInt8PlainSpirv[] = {
#include "gemm_int8_plain.spv.inc"
};

struct GemmPush {
  std::uint64_t a, b, out, gate;
  std::uint32_t m, n, k, lda, ldb, ldo;
  std::uint64_t a_exponents, b_exponents;  // kCoopF16: row exponents; INT8: x_scale, w_scale
};
struct RotateQuantPush {
  std::uint64_t x, q, scale, weight, mod_scale, mod_shift;
  std::uint32_t m, k, ldx, ldq;
  float factor;
  std::uint32_t pad = 0;
};
struct RowScalePush {
  std::uint64_t a, exponents;
  std::uint32_t m, k, lda;
  std::uint32_t pad = 0;  // sizeof is pushed: no indeterminate bytes
};
constexpr std::uint32_t kRowScaleRows = 8;         // rows per row_scale.comp workgroup
constexpr std::uint32_t kMaxF16GemmRows = 1u << 20;  // rows of A, and of B, that row_exponents_ holds
struct NormPush {
  std::uint64_t x, weight, scale, shift, out;
  std::uint32_t ldx, ldo, d;
  float factor;
};
struct QkPush {
  std::uint64_t qkv, q_norm, k_norm, table;
  std::uint32_t ld, table_ld, heads;
  float factor;
};

struct AttentionPush {  // attention_coop.comp and attention_plain.comp
  std::uint64_t q, k, v, o;
  std::uint32_t ldq, ldk, ldv, ldo, hsq, hsk, hsv, hso, q_row0, k_row0, seqlen_q, seqlen_k;
  float log2_scale;
};
constexpr std::uint32_t kCoopAttentionRows = 64, kPlainAttentionRows = 32;

enum GemmMode : std::uint32_t { kF32 = 0, kBF16 = 1, kGated = 2, kSitu = 3, kBias = 4, kBiasResidual = 5 };

struct ElementwisePush {
  std::uint64_t a, b, out;
  std::uint32_t n;
};

constexpr std::uint32_t kCoopSubgroup = 32;
constexpr std::uint32_t kCoopTileRows = 128, kCoopTileCols = 128;

std::unique_ptr<Pipeline> gemm_pipeline(Device& device, BlockPath path, GemmMode mode) {
  const auto m = static_cast<std::uint32_t>(mode);
  if (path == BlockPath::kCoop) {
    return std::make_unique<Pipeline>(device, kGemmCoopSpirv, sizeof(kGemmCoopSpirv), sizeof(GemmPush), kCoopSubgroup,
                                      std::vector<std::uint32_t>{m});
  }
  if (path == BlockPath::kCoopF16) {
    return std::make_unique<Pipeline>(device, kGemmCoopF16Spirv, sizeof(kGemmCoopF16Spirv), sizeof(GemmPush),
                                      kCoopSubgroup, std::vector<std::uint32_t>{m});
  }
  return std::make_unique<Pipeline>(device, kGemmSpirv, sizeof(kGemmSpirv), sizeof(GemmPush), 0,
                                    std::vector<std::uint32_t>{1u, m});
}

void require(bool condition, const std::string& message) {
  if (!condition) throw std::invalid_argument("vulkan block: " + message);
}

constexpr std::uint32_t kGemmTileRows = 128, kGemmTileCols = 128;

bool is_coop(BlockPath path) { return path != BlockPath::kPlain; }

}  // namespace

const char* block_path_name(BlockPath path) {
  switch (path) {
    case BlockPath::kCoop: return "coop";
    case BlockPath::kCoopF16: return "coop-f16";
    case BlockPath::kPlain: return "plain";
  }
  return "?";
}

BlockPath block_path_from_name(const std::string& name) {
  if (name == "coop") return BlockPath::kCoop;
  if (name == "coop-f16") return BlockPath::kCoopF16;
  if (name == "plain") return BlockPath::kPlain;
  throw std::invalid_argument("kernels must be coop, coop-f16 or plain, not \"" + name + "\"");
}

BlockPath default_block_path(const Capabilities& caps) {
  return caps.coop_bf16 ? BlockPath::kCoop : caps.coop_f16 ? BlockPath::kCoopF16 : BlockPath::kPlain;
}

std::string no_coop_reason(const Capabilities& caps) {
  if (caps.coop_bf16 || caps.coop_f16) return {};
  if (caps.coop_bf16_reason == caps.coop_f16_reason) return caps.coop_bf16_reason;
  return "bf16: " + caps.coop_bf16_reason + "; f16: " + caps.coop_f16_reason;
}

std::vector<std::int32_t> compute_bf16_row_exponents(const std::uint16_t* data, std::uint32_t rows, std::uint32_t cols) {
  std::vector<std::int32_t> out(rows, 0);
  for (std::uint32_t r = 0; r < rows; ++r) {
    const std::uint16_t* row = data + std::uint64_t{r} * cols;
    std::uint32_t top = 0;
    for (std::uint32_t c = 0; c < cols; ++c) {
      const std::uint32_t mag = static_cast<std::uint32_t>(row[c]) & 0x7fffu;
      if (mag < 0x7f80u && mag > top) top = mag;
    }
    if (top != 0u) {
      const std::int32_t biased = static_cast<std::int32_t>(top >> 7);
      out[r] = std::max(biased - 127 - 15, -126);
    }
  }
  return out;
}

void BlockKernels::dispatch_gemm(const Pipeline& pipeline, std::uint32_t mode, VkCommandBuffer cb, VkDeviceAddress a,
                                 VkDeviceAddress b, VkDeviceAddress out, VkDeviceAddress gate, std::uint32_t m,
                                 std::uint32_t n, std::uint32_t k, std::uint32_t lda, std::uint32_t ldb,
                                 std::uint32_t ldo, VkDeviceAddress b_exponents) const {
  const std::uint32_t align = is_coop(path_) ? 8 : 4;
  require(m > 0 && n > 0 && k > 0, "bad GEMM shape");
  require(n % align == 0 && k % align == 0 && lda % align == 0 && ldb % align == 0 && ldo % align == 0,
          "GEMM N, K and strides must be multiples of " + std::to_string(align));
  GemmPush push{a, b, out, gate, m, n, k, lda, ldb, ldo, 0, 0};
  if (path_ == BlockPath::kCoopF16) {
    const std::uint32_t b_rows = mode == kSitu ? 2 * n : n;
    require(m <= kMaxF16GemmRows && b_rows <= kMaxF16GemmRows,
            "GEMM M and N must be at most " + std::to_string(kMaxF16GemmRows) + " on coop-f16");
    push.a_exponents = row_exponents_->address();
    const auto dispatch_scale = [&](const RowScalePush& scale) {
      const std::uint32_t groups = (scale.m + kRowScaleRows - 1) / kRowScaleRows, x = std::min<std::uint32_t>(groups, 65535);
      row_scale_->dispatch(cb, &scale, x, (groups + x - 1) / x);
    };
    dispatch_scale(RowScalePush{a, push.a_exponents, m, k, lda});
    if (b_exponents != 0) {
      push.b_exponents = b_exponents;
    } else {
      push.b_exponents = push.a_exponents + VkDeviceAddress{kMaxF16GemmRows} * 4;
      dispatch_scale(RowScalePush{b, push.b_exponents, b_rows, k, ldb});
    }
    compute_barrier(cb);
  }
  if (is_coop(path_)) {
    // The shader numbers tiles y * x_count + x and walks them in bands of N tiles.
    const std::uint32_t cols = mode == kSitu ? kCoopTileCols / 2 : kCoopTileCols;
    pipeline.dispatch(cb, &push, (n + cols - 1) / cols, (m + kCoopTileRows - 1) / kCoopTileRows);
  } else {
    const std::uint32_t cols = mode == kSitu ? kGemmTileCols / 2 : kGemmTileCols;
    pipeline.dispatch(cb, &push, (n + cols - 1) / cols, (m + kGemmTileRows - 1) / kGemmTileRows);
  }
  compute_barrier(cb);
}

BlockKernels::BlockKernels(Device& device) : BlockKernels(device, default_block_path(device.info().caps)) {}

BlockKernels::BlockKernels(Device& device, BlockPath path) : device_(device), path_(path) {
  const Capabilities& caps = device.info().caps;
  if (path == BlockPath::kCoop && !caps.coop_bf16) {
    throw std::runtime_error(device.info().name + " cannot run the bf16 cooperative-matrix kernels: " +
                             caps.coop_bf16_reason);
  }
  if (path == BlockPath::kCoopF16 && !caps.coop_f16) {
    throw std::runtime_error(device.info().name + " cannot run the f16 cooperative-matrix kernels: " +
                             caps.coop_f16_reason);
  }
  gemm_bf16_ = gemm_pipeline(device, path, kBF16);
  gemm_gated_ = gemm_pipeline(device, path, kGated);
  gemm_situ_ = gemm_pipeline(device, path, kSitu);
  gemm_bias_ = gemm_pipeline(device, path, kBias);
  gemm_bias_residual_ = gemm_pipeline(device, path, kBiasResidual);
  silu_ = std::make_unique<Pipeline>(device, kElementwiseSpirv, sizeof(kElementwiseSpirv), sizeof(ElementwisePush), 0,
                                     std::vector<std::uint32_t>{0u});
  situ_ = std::make_unique<Pipeline>(device, kElementwiseSpirv, sizeof(kElementwiseSpirv), sizeof(ElementwisePush), 0,
                                     std::vector<std::uint32_t>{1u});
  norm_modulate_ = std::make_unique<Pipeline>(device, kNormSpirv, sizeof(kNormSpirv), sizeof(NormPush));
  qk_norm_rope_ = std::make_unique<Pipeline>(device, kQkSpirv, sizeof(kQkSpirv), sizeof(QkPush));
  if (path == BlockPath::kCoop) {
    attention_ = std::make_unique<Pipeline>(device, kAttentionCoopSpirv, sizeof(kAttentionCoopSpirv),
                                            sizeof(AttentionPush), kCoopSubgroup);
  } else if (path == BlockPath::kCoopF16) {
    attention_ = std::make_unique<Pipeline>(device, kAttentionCoopF16Spirv, sizeof(kAttentionCoopF16Spirv),
                                            sizeof(AttentionPush), kCoopSubgroup);
    row_scale_ = std::make_unique<Pipeline>(device, kRowScaleSpirv, sizeof(kRowScaleSpirv), sizeof(RowScalePush));
    row_exponents_ = std::make_unique<Buffer>(device, VkDeviceSize{kMaxF16GemmRows} * 4 * 2);
  } else {
    attention_ = std::make_unique<Pipeline>(device, kAttentionSpirv, sizeof(kAttentionSpirv), sizeof(AttentionPush));
  }
}

BlockKernels::~BlockKernels() = default;

void BlockKernels::record_norm_modulate(VkCommandBuffer cb, VkDeviceAddress x, std::uint32_t ldx, VkDeviceAddress weight,
                                        VkDeviceAddress scale, VkDeviceAddress shift, VkDeviceAddress out,
                                        std::uint32_t ldo, std::uint32_t rows, std::uint32_t d) const {
  require(d % 4 == 0 && ldx % 4 == 0 && ldo % 4 == 0, "norm: d and strides must be multiples of 4");
  if (rows == 0) return;
  // torch's MeanOps factor.
  const float factor = static_cast<float>(rows) / static_cast<float>(static_cast<std::uint64_t>(rows) * d);
  const NormPush push{x, weight, scale, shift, out, ldx, ldo, d, factor};
  norm_modulate_->dispatch(cb, &push, rows, 1);
  compute_barrier(cb);
}

bool BlockKernels::has_int8_coop() const {
  return path_ != BlockPath::kPlain && device_.info().caps.coop_int8;
}

void BlockKernels::ensure_int8() const {
  if (int8_ready_) return;
  const Capabilities& caps = device_.info().caps;
  int8_coop_ = (path_ != BlockPath::kPlain && caps.coop_int8);
  const auto make_int8 = [&](GemmMode mode) {
    const auto m = static_cast<std::uint32_t>(mode);
    if (int8_coop_) {
      if (caps.coop_int8_k == 32) {
        return std::make_unique<Pipeline>(device_, kGemmInt8K32CoopSpirv, sizeof(kGemmInt8K32CoopSpirv),
                                          sizeof(GemmPush), kCoopSubgroup, std::vector<std::uint32_t>{m});
      }
      return std::make_unique<Pipeline>(device_, kGemmInt8K16CoopSpirv, sizeof(kGemmInt8K16CoopSpirv),
                                        sizeof(GemmPush), kCoopSubgroup, std::vector<std::uint32_t>{m});
    }
    return std::make_unique<Pipeline>(device_, kGemmInt8PlainSpirv, sizeof(kGemmInt8PlainSpirv),
                                      sizeof(GemmPush), 0, std::vector<std::uint32_t>{m});
  };
  int8_bf16_ = make_int8(kBF16);
  int8_gated_ = make_int8(kGated);
  int8_situ_ = make_int8(kSitu);
  int8_ready_ = true;
}

const Pipeline& BlockKernels::rotate_pipeline(bool norm_mod, bool rotate, std::uint32_t k) const {
  const std::uint32_t idx = k <= 4096u ? 0u : k <= 8192u ? 1u : 2u;
  const std::uint32_t passes = idx == 0u ? 1u : idx == 1u ? 2u : 4u;
  auto& slot = (norm_mod ? rot_norm_ : rot_plain_)[rotate ? 1 : 0][idx];
  if (!slot) {
    slot = std::make_unique<Pipeline>(device_, kRotateQuantSpirv, sizeof(kRotateQuantSpirv), sizeof(RotateQuantPush), 0,
                                      std::vector<std::uint32_t>{norm_mod ? 1u : 0u, rotate ? 1u : 0u, passes});
  }
  return *slot;
}

void BlockKernels::record_rotate_quantize(VkCommandBuffer cb, VkDeviceAddress x, std::uint32_t ldx, VkDeviceAddress q,
                                          std::uint32_t ldq, VkDeviceAddress scale, std::uint32_t m, std::uint32_t k,
                                          bool rotate) const {
  require(k > 0 && k % 256 == 0 && k <= 16384 && ldx % 8 == 0 && ldq % 16 == 0,
          "rotate_quantize: k must be a multiple of 256 up to 16384, ldx % 8 == 0, ldq % 16 == 0");
  if (m == 0) return;
  const RotateQuantPush push{x, q, scale, 0, 0, 0, m, k, ldx, ldq, 0.0f};
  const std::uint32_t gx = std::min<std::uint32_t>(m, 65535);
  rotate_pipeline(false, rotate, k).dispatch(cb, &push, gx, (m + gx - 1) / gx);
  compute_barrier(cb);
}

void BlockKernels::record_norm_modulate_rotate_quantize(VkCommandBuffer cb, VkDeviceAddress x, std::uint32_t ldx,
                                                        VkDeviceAddress weight, VkDeviceAddress mod_scale,
                                                        VkDeviceAddress mod_shift, VkDeviceAddress q, std::uint32_t ldq,
                                                        VkDeviceAddress scale, std::uint32_t m, std::uint32_t k,
                                                        bool rotate) const {
  require(k > 0 && k % 256 == 0 && k <= 16384 && ldx % 8 == 0 && ldq % 16 == 0,
          "norm_modulate_rotate_quantize: k must be a multiple of 256 up to 16384, ldx % 8 == 0, ldq % 16 == 0");
  if (m == 0) return;
  const float factor = static_cast<float>(m) / static_cast<float>(static_cast<std::uint64_t>(m) * k);
  const RotateQuantPush push{x, q, scale, weight, mod_scale, mod_shift, m, k, ldx, ldq, factor};
  const std::uint32_t gx = std::min<std::uint32_t>(m, 65535);
  rotate_pipeline(true, rotate, k).dispatch(cb, &push, gx, (m + gx - 1) / gx);
  compute_barrier(cb);
}

void BlockKernels::dispatch_int8_gemm(const Pipeline& pipeline, std::uint32_t mode, VkCommandBuffer cb,
                                      VkDeviceAddress a_q, VkDeviceAddress b_q, VkDeviceAddress out,
                                      VkDeviceAddress gate, VkDeviceAddress x_scale, VkDeviceAddress w_scale,
                                      std::uint32_t m, std::uint32_t n, std::uint32_t k, std::uint32_t lda,
                                      std::uint32_t ldb, std::uint32_t ldo) const {
  const std::uint32_t k_align = int8_coop_ ? 64u : 8u;
  const std::uint32_t n_align = int8_coop_ ? 8u : 4u;
  require(m > 0 && n > 0 && k > 0 && n % n_align == 0 && k % k_align == 0 && lda % 16 == 0 && ldb % 16 == 0 &&
              ldo % n_align == 0,
          "INT8 GEMM shape or stride misaligned");
  const GemmPush push{a_q, b_q, out, gate, m, n, k, lda, ldb, ldo, x_scale, w_scale};
  const std::uint32_t cols = mode == kSitu ? kCoopTileCols / 2 : kCoopTileCols;
  pipeline.dispatch(cb, &push, (n + cols - 1) / cols, (m + kCoopTileRows - 1) / kCoopTileRows);
  compute_barrier(cb);
}

void BlockKernels::record_int8_gemm(VkCommandBuffer cb, VkDeviceAddress out, std::uint32_t ldo, VkDeviceAddress x_q,
                                    std::uint32_t ldx, VkDeviceAddress x_scale, VkDeviceAddress w_q, std::uint32_t ldw,
                                    VkDeviceAddress w_scale, std::uint32_t m, std::uint32_t n, std::uint32_t k) const {
  ensure_int8();
  dispatch_int8_gemm(*int8_bf16_, kBF16, cb, x_q, w_q, out, 0, x_scale, w_scale, m, n, k, ldx, ldw, ldo);
}

void BlockKernels::record_int8_gemm_gated_residual(VkCommandBuffer cb, VkDeviceAddress residual, std::uint32_t ldr,
                                                   VkDeviceAddress x_q, std::uint32_t ldx, VkDeviceAddress x_scale,
                                                   VkDeviceAddress w_q, std::uint32_t ldw, VkDeviceAddress w_scale,
                                                   VkDeviceAddress gate, std::uint32_t m, std::uint32_t n,
                                                   std::uint32_t k) const {
  ensure_int8();
  dispatch_int8_gemm(*int8_gated_, kGated, cb, x_q, w_q, residual, gate, x_scale, w_scale, m, n, k, ldx, ldw, ldr);
}

void BlockKernels::record_int8_gemm_situ_glu(VkCommandBuffer cb, VkDeviceAddress out, std::uint32_t ldo,
                                             VkDeviceAddress x_q, std::uint32_t ldx, VkDeviceAddress x_scale,
                                             VkDeviceAddress w_q, std::uint32_t ldw, VkDeviceAddress w_scale,
                                             std::uint32_t m, std::uint32_t f, std::uint32_t k) const {
  ensure_int8();
  dispatch_int8_gemm(*int8_situ_, kSitu, cb, x_q, w_q, out, 0, x_scale, w_scale, m, f, k, ldx, ldw, ldo);
}

void BlockKernels::record_gemm(VkCommandBuffer cb, VkDeviceAddress out, std::uint32_t ldo, VkDeviceAddress x,
                               std::uint32_t ldx, VkDeviceAddress w, std::uint32_t ldw, std::uint32_t m, std::uint32_t n,
                               std::uint32_t k, VkDeviceAddress b_exponents) const {
  dispatch_gemm(*gemm_bf16_, kBF16, cb, x, w, out, 0, m, n, k, ldx, ldw, ldo, b_exponents);
}

void BlockKernels::record_gemm_gated_residual(VkCommandBuffer cb, VkDeviceAddress residual, std::uint32_t ldr,
                                              VkDeviceAddress x, std::uint32_t ldx, VkDeviceAddress w, std::uint32_t ldw,
                                              VkDeviceAddress gate, std::uint32_t m, std::uint32_t n,
                                              std::uint32_t k, VkDeviceAddress b_exponents) const {
  dispatch_gemm(*gemm_gated_, kGated, cb, x, w, residual, gate, m, n, k, ldx, ldw, ldr, b_exponents);
}

void BlockKernels::record_gemm_situ_glu(VkCommandBuffer cb, VkDeviceAddress out, std::uint32_t ldo, VkDeviceAddress x,
                                        std::uint32_t ldx, VkDeviceAddress w_up_gate, std::uint32_t ldw, std::uint32_t m,
                                        std::uint32_t f, std::uint32_t k, VkDeviceAddress b_exponents) const {
  dispatch_gemm(*gemm_situ_, kSitu, cb, x, w_up_gate, out, 0, m, f, k, ldx, ldw, ldo, b_exponents);
}

void BlockKernels::record_gemm_bias(VkCommandBuffer cb, VkDeviceAddress out, std::uint32_t ldo, VkDeviceAddress x,
                                    std::uint32_t ldx, VkDeviceAddress w, std::uint32_t ldw, VkDeviceAddress bias,
                                    std::uint32_t m, std::uint32_t n, std::uint32_t k,
                                    VkDeviceAddress b_exponents) const {
  dispatch_gemm(*gemm_bias_, kBias, cb, x, w, out, bias, m, n, k, ldx, ldw, ldo, b_exponents);
}

void BlockKernels::record_gemm_bias_residual(VkCommandBuffer cb, VkDeviceAddress residual, std::uint32_t ldr,
                                             VkDeviceAddress x, std::uint32_t ldx, VkDeviceAddress w, std::uint32_t ldw,
                                             VkDeviceAddress bias, std::uint32_t m, std::uint32_t n,
                                             std::uint32_t k, VkDeviceAddress b_exponents) const {
  dispatch_gemm(*gemm_bias_residual_, kBiasResidual, cb, x, w, residual, bias, m, n, k, ldx, ldw, ldr, b_exponents);
}

void BlockKernels::record_norm(VkCommandBuffer cb, VkDeviceAddress x, std::uint32_t ldx, VkDeviceAddress weight,
                               VkDeviceAddress out, std::uint32_t ldo, std::uint32_t rows, std::uint32_t d) const {
  record_norm_modulate(cb, x, ldx, weight, 0, 0, out, ldo, rows, d);
}

namespace {
void dispatch_elementwise(const Pipeline& p, VkCommandBuffer cb, const ElementwisePush& push) {
  require(push.n % 4 == 0, "elementwise: n must be a multiple of 4");
  if (push.n == 0) return;
  const std::uint32_t groups = (push.n / 4 + 63) / 64, x = std::min<std::uint32_t>(groups, 65535);
  p.dispatch(cb, &push, x, (groups + x - 1) / x);
  compute_barrier(cb);
}
}  // namespace

void BlockKernels::record_silu(VkCommandBuffer cb, VkDeviceAddress a, VkDeviceAddress out, std::uint32_t n) const {
  dispatch_elementwise(*silu_, cb, ElementwisePush{a, 0, out, n});
}

void BlockKernels::record_situ(VkCommandBuffer cb, VkDeviceAddress hidden, VkDeviceAddress gate, VkDeviceAddress out,
                               std::uint32_t n) const {
  dispatch_elementwise(*situ_, cb, ElementwisePush{hidden, gate, out, n});
}

void BlockKernels::record_qk_norm_rope(VkCommandBuffer cb, VkDeviceAddress qkv, std::uint32_t ld, std::uint32_t tokens,
                                       std::uint32_t heads, VkDeviceAddress q_norm, VkDeviceAddress k_norm,
                                       VkDeviceAddress table, std::uint32_t table_ld) const {
  require(ld % 4 == 0 && table_ld % 4 == 0, "qk_norm_rope: strides must be multiples of 4");
  if (tokens == 0) return;
  // rms_norm_moss on a [L, heads, 128] head view sees L * heads rows.
  const std::uint64_t rows = static_cast<std::uint64_t>(tokens) * heads;
  const float factor = static_cast<float>(rows) / static_cast<float>(rows * kDiTHeadDim);
  const QkPush push{qkv, q_norm, k_norm, table, ld, table_ld, heads, factor};
  qk_norm_rope_->dispatch(cb, &push, 2 * heads, tokens);
  compute_barrier(cb);
}

void BlockKernels::record_attention(VkCommandBuffer cb, const AttentionArgs& a) const {
  require(a.cu_q.size() == a.cu_k.size() && a.cu_q.size() >= 2, "attention: cu_q and cu_k must describe the same batch");
  // In double then rounded, as FlashAttention (float * M_LOG2E): keeps the exp2 argument bit-identical.
  const float log2_scale = static_cast<float>(static_cast<double>(a.scale) * 1.4426950408889634074);
  if (is_coop(path_)) {
    require(a.ldq % 8 == 0 && a.ldk % 8 == 0 && a.ldv % 8 == 0 && a.ldo % 8 == 0 && a.hsq % 8 == 0 && a.hsk % 8 == 0 &&
                a.hsv % 8 == 0 && a.hso % 8 == 0,
            "attention: strides must be multiples of 8 on the cooperative-matrix path");
  }
  for (std::size_t b = 0; b + 1 < a.cu_q.size(); ++b) {
    const std::int32_t seqlen_q = a.cu_q[b + 1] - a.cu_q[b], seqlen_k = a.cu_k[b + 1] - a.cu_k[b];
    if (seqlen_q <= 0) continue;
    require(seqlen_k > 0, "attention: a sequence with queries has no keys");
    const AttentionPush push{a.q, a.k, a.v, a.o, a.ldq, a.ldk, a.ldv, a.ldo, a.hsq, a.hsk, a.hsv, a.hso,
                             static_cast<std::uint32_t>(a.cu_q[b]), static_cast<std::uint32_t>(a.cu_k[b]),
                             static_cast<std::uint32_t>(seqlen_q), static_cast<std::uint32_t>(seqlen_k), log2_scale};
    const std::uint32_t rows = is_coop(path_) ? kCoopAttentionRows : kPlainAttentionRows;
    attention_->dispatch(cb, &push, a.heads, (static_cast<std::uint32_t>(seqlen_q) + rows - 1) / rows);
  }
  compute_barrier(cb);
}

const char* block_op_name(int op) {
  static constexpr const char* kNames[kBlockOps] = {"norm1+modulate",   "qkv gemm",       "qk_norm_rope",      "attention",
                                                    "o gemm+gated_res", "norm2+modulate", "up_gate gemm+situ", "down gemm+gated_res"};
  return kNames[op];
}

void record_block_op(const BlockKernels& k, VkCommandBuffer cb, int op, const BlockWeights& w, const BlockBuffers& b) {
  constexpr std::uint32_t ldx = kDiTDim, ldq = 3 * kDiTDim, ldf = kDiTFfnDim, dim = kDiTDim, head = kDiTHeadDim;
  const auto mod = [&](int i) { return b.mod + static_cast<VkDeviceAddress>(i) * kDiTDim * 2; };
  const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(kDiTHeadDim)));
  switch (op) {
    case 0:
      if (w.qkv_scale != 0) {
        k.record_norm_modulate_rotate_quantize(cb, b.x, ldx, w.norm1, mod(1), mod(0), b.q_act, dim, b.q_scale,
                                               b.tokens, dim, w.qkv_rot);
      } else {
        k.record_norm_modulate(cb, b.x, ldx, w.norm1, mod(1), mod(0), b.y, ldx, b.tokens, dim);
      }
      break;
    case 1:
      if (w.qkv_scale != 0) {
        k.record_int8_gemm(cb, b.qkv, ldq, b.q_act, dim, b.q_scale, w.qkv, dim, w.qkv_scale, b.tokens, 3 * dim, dim);
      } else {
        k.record_gemm(cb, b.qkv, ldq, b.y, ldx, w.qkv, dim, b.tokens, 3 * dim, dim, w.qkv_exp);
      }
      break;
    case 2: k.record_qk_norm_rope(cb, b.qkv, ldq, b.tokens, kDiTHeads, w.q_norm, w.k_norm, b.rope, head); break;
    case 3: {
      const VkDeviceAddress kv = b.qkv + static_cast<VkDeviceAddress>(dim) * 2;
      const AttentionArgs args{b.qkv, kv, kv + static_cast<VkDeviceAddress>(dim) * 2, b.attn, ldq, ldq, ldq, ldx,
                               head, head, head, head, b.cu_seqlens, b.cu_seqlens, kDiTHeads, scale};
      k.record_attention(cb, args);
      break;
    }
    case 4:
      if (w.o_scale != 0) {
        k.record_rotate_quantize(cb, b.attn, ldx, b.q_act, dim, b.q_scale, b.tokens, dim, w.o_rot);
        k.record_int8_gemm_gated_residual(cb, b.x, ldx, b.q_act, dim, b.q_scale, w.o, dim, w.o_scale, mod(2), b.tokens,
                                          dim, dim);
      } else {
        k.record_gemm_gated_residual(cb, b.x, ldx, b.attn, ldx, w.o, dim, mod(2), b.tokens, dim, dim, w.o_exp);
      }
      break;
    case 5:
      if (w.up_gate_scale != 0) {
        k.record_norm_modulate_rotate_quantize(cb, b.x, ldx, w.norm2, mod(4), mod(3), b.q_act, dim, b.q_scale,
                                               b.tokens, dim, w.up_gate_rot);
      } else {
        k.record_norm_modulate(cb, b.x, ldx, w.norm2, mod(4), mod(3), b.y, ldx, b.tokens, dim);
      }
      break;
    case 6:
      if (w.up_gate_scale != 0) {
        k.record_int8_gemm_situ_glu(cb, b.ffn, ldf, b.q_act, dim, b.q_scale, w.up_gate, dim, w.up_gate_scale, b.tokens,
                                    kDiTFfnDim, dim);
      } else {
        k.record_gemm_situ_glu(cb, b.ffn, ldf, b.y, ldx, w.up_gate, dim, b.tokens, kDiTFfnDim, dim, w.up_gate_exp);
      }
      break;
    case 7:
      if (w.down_scale != 0) {
        k.record_rotate_quantize(cb, b.ffn, ldf, b.q_act, kDiTFfnDim, b.q_scale, b.tokens, kDiTFfnDim, w.down_rot);
        k.record_int8_gemm_gated_residual(cb, b.x, ldx, b.q_act, kDiTFfnDim, b.q_scale, w.down, kDiTFfnDim,
                                          w.down_scale, mod(5), b.tokens, dim, kDiTFfnDim);
      } else {
        k.record_gemm_gated_residual(cb, b.x, ldx, b.ffn, ldf, w.down, kDiTFfnDim, mod(5), b.tokens, dim, kDiTFfnDim,
                                     w.down_exp);
      }
      break;
    default: throw std::invalid_argument("vulkan block: no such op");
  }
}

}  // namespace mi::vk
