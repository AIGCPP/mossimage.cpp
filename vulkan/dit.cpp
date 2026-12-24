#include "dit.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>

#include "safetensors.h"

namespace mi::vk {
namespace {

constexpr std::uint32_t kDim = kDiTDim, kFfn = kDiTFfnDim, kHead = kDiTHeadDim, kQkv = 3 * kDiTDim;
constexpr VkDeviceSize kBf16 = 2;

using Shapes = std::vector<std::vector<std::int64_t>>;
constexpr std::int64_t kD = kDim, kF = kFfn, kH = kHead;
const Shapes kGlobalShapes = {{kD, kDiTLatentChannels}, {kD}, {kD, kDiTFreqDim}, {kD}, {kD, kD}, {kD}, {6 * kD, kD},
                              {6 * kD}, {2 * kD, kD}, {2 * kD}, {kD}, {kDiTLatentChannels, kD}, {kD, kDiTTextDim}, {kD}};
const Shapes kTextBlockShapes = {{kD}, {kD}, {kH}, {kH}, {3 * kD, kD}, {3 * kD}, {kD, kD}, {kD},
                                 {kF, kD}, {kF}, {kF, kD}, {kF}, {kD, kF}, {kD}};
const Shapes kBlockShapesBf16 = {{kD}, {kD}, {kH}, {kH}, {kD, kD}, {kD, kD}, {kD, kD}, {kD, kD}, {2 * kF, kD}, {kD, kF}};

std::uint64_t align256(std::uint64_t n) { return (n + 255) & ~std::uint64_t{255}; }

std::uint64_t placed_bytes(const Shapes& shapes, std::uint64_t elem_bytes = kBf16) {
  std::uint64_t total = 0;
  for (const auto& shape : shapes) {
    std::uint64_t n = elem_bytes;
    for (const std::int64_t e : shape) n *= static_cast<std::uint64_t>(e);
    total += align256(n);
  }
  return total;
}

std::uint64_t block_bytes_int8() {
  // 4 norms (bf16), 4 int8 weights (qkv 9216x3072, o 3072x3072, up_gate 16384x3072, down 3072x8192), 4 f32 scales.
  return align256(kDim * kBf16) * 2 + align256(kHead * kBf16) * 2 + align256(std::uint64_t{kQkv} * kDim) +
         align256(std::uint64_t{kDim} * kDim) + align256(std::uint64_t{2 * kFfn} * kDim) +
         align256(std::uint64_t{kDim} * kFfn) + align256(std::uint64_t{kQkv} * 4) + align256(std::uint64_t{kDim} * 4) +
         align256(std::uint64_t{2 * kFfn} * 4) + align256(std::uint64_t{kDim} * 4);
}

// The RoPE band frequencies 1 / 10000^(i / 16), as the reference builds them in fp32 on the CPU (kernels/basic/rope.h).
constexpr std::uint32_t kBandBits[16] = {0x3f800000, 0x3f0ff59a, 0x3ea1e89b, 0x3e361887, 0x3dcccccd, 0x3d6655c2,
                                         0x3d0186e3, 0x3c91ad39, 0x3c23d70a, 0x3bb8449c, 0x3b4f3e38, 0x3ae91528,
                                         0x3a83126f, 0x3a136a16, 0x39a5cb60, 0x393a7753};

std::uint16_t to_bf16(float v) {
  const auto u = std::bit_cast<std::uint32_t>(v);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
  return static_cast<std::uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float from_bf16(std::uint16_t b) { return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16); }

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("vulkan dit: " + what); }

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

VkDeviceAddress at(const Buffer& b, VkDeviceSize byte_offset) { return b.address() + byte_offset; }

// Detect optional ComfyUI prefix in single-file checkpoints.
std::string detect_prefix(const st::Index& index) {
  for (const char* p : {"", "diffusion_model.", "model.diffusion_model."}) {
    if (index.has(std::string(p) + "video_embedder.weight")) return p;
  }
  fail("cannot find video_embedder.weight (expected MOSS-Image DiT safetensors)");
}

// Parse convrot_groupsize from a comfy_quant U8 JSON tensor; returns 0 if absent or convrot is false.
int read_convrot_group(const st::Index& index, const std::string& key) {
  if (!index.has(key)) return 0;
  const st::TensorInfo& t = index.at(key);
  std::string s(static_cast<std::size_t>(t.bytes), '\0');
  index.read_into(key, s.data(), t.bytes);
  if (s.find("\"convrot\": true") == std::string::npos && s.find("\"convrot\":true") == std::string::npos) return 0;
  const std::size_t at_pos = s.find("convrot_groupsize");
  if (at_pos == std::string::npos) return 0;
  const std::size_t colon = s.find(':', at_pos);
  if (colon == std::string::npos) return 0;
  return std::stoi(s.substr(colon + 1));
}

// Regular Hadamard H4 sign: H4[a][b] = (a + b == 3) ? -1 : +1; kron^n(H4) / sqrt(g) for power-of-4 g.
void dequant_convrot_to_bf16(const std::int8_t* q, const float* scale, std::int64_t rows, std::int64_t cols, int group,
                             std::uint16_t* dst) {
  if (group <= 0) {
    for (std::int64_t r = 0; r < rows; ++r) {
      const float s = scale[r];
      for (std::int64_t c = 0; c < cols; ++c) {
        dst[r * cols + c] = to_bf16(static_cast<float>(q[r * cols + c]) * s);
      }
    }
    return;
  }
  // Fast radix-4 Walsh-Hadamard transform per group of size `group` (power of 4).
  const auto g = static_cast<std::size_t>(group);
  std::vector<float> buf(g);
  for (std::int64_t r = 0; r < rows; ++r) {
    const float s = scale[r];
    for (std::int64_t c0 = 0; c0 < cols; c0 += group) {
      for (std::size_t i = 0; i < g; ++i) buf[i] = static_cast<float>(q[r * cols + c0 + static_cast<std::int64_t>(i)]) * s;
      for (std::size_t stride = 1; stride < g; stride *= 4) {
        for (std::size_t blk = 0; blk < g; blk += stride * 4) {
          for (std::size_t j = 0; j < stride; ++j) {
            const float a = buf[blk + j];
            const float b = buf[blk + j + stride];
            const float c = buf[blk + j + 2 * stride];
            const float d = buf[blk + j + 3 * stride];
            const float sum = 0.5f * (a + b + c + d);
            buf[blk + j] = sum - d;
            buf[blk + j + stride] = sum - c;
            buf[blk + j + 2 * stride] = sum - b;
            buf[blk + j + 3 * stride] = sum - a;
          }
        }
      }
      for (std::size_t i = 0; i < g; ++i) dst[r * cols + c0 + static_cast<std::int64_t>(i)] = to_bf16(buf[i]);
    }
  }
}

void read_f32_scale(const st::Index& index, const std::string& key, float* dst, std::int64_t n) {
  const st::TensorInfo& t = index.at(key);
  if (t.dtype != "F32" || t.bytes != static_cast<std::uint64_t>(n) * 4) {
    fail(key + " must be F32 with " + std::to_string(n) + " elements");
  }
  index.read_into(key, dst, t.bytes);
}

// Read any BF16 or F32 tensor as BF16 host words.
std::vector<std::uint16_t> read_as_bf16(const st::Index& index, const std::string& key,
                                        const std::vector<std::int64_t>& expected_shape) {
  const st::TensorInfo& t = index.at(key);
  if (t.shape != expected_shape) fail(key + " has an unexpected shape");
  std::uint64_t count = 1;
  for (std::int64_t d : expected_shape) count *= static_cast<std::uint64_t>(d);
  std::vector<std::uint16_t> out(count);
  if (t.dtype == "BF16") {
    index.read_into(key, out.data(), count * 2);
  } else if (t.dtype == "F32") {
    std::vector<float> tmp(count);
    index.read_into(key, tmp.data(), count * 4);
    for (std::uint64_t i = 0; i < count; ++i) out[i] = to_bf16(tmp[i]);
  } else {
    fail(key + " has unsupported dtype " + t.dtype);
  }
  return out;
}

// Host-side collector for coop-f16 B row-scale exponents (packed into one small device buffer).
struct ExpPacker {
  bool enabled = false;
  std::vector<std::int32_t> data;
  std::vector<VkDeviceAddress*> refs;

  void add(const std::uint16_t* w, std::uint32_t rows, std::uint32_t cols, VkDeviceAddress& target) {
    if (!enabled) {
      target = 0;
      return;
    }
    const std::size_t off = data.size();
    const std::vector<std::int32_t> exp = compute_bf16_row_exponents(w, rows, cols);
    data.insert(data.end(), exp.begin(), exp.end());
    while (data.size() % 4 != 0) data.push_back(0);
    target = static_cast<VkDeviceAddress>(off) * 4;
    refs.push_back(&target);
  }

  std::unique_ptr<Buffer> finish(Device& device, std::uint64_t& weight_bytes) {
    if (!enabled || data.empty()) return nullptr;
    auto buf = std::make_unique<Buffer>(device, static_cast<VkDeviceSize>(data.size()) * 4);
    buf->upload(data.data(), buf->bytes());
    weight_bytes += buf->bytes();
    const VkDeviceAddress base = buf->address();
    for (VkDeviceAddress* r : refs) *r += base;
    return buf;
  }
};

}  // namespace

std::vector<std::uint16_t> rope_table(std::uint32_t height, std::uint32_t width, std::uint32_t text_length) {
  const std::uint64_t hw = std::uint64_t{height} * width, n = hw + text_length;
  const float h_mid = static_cast<float>((static_cast<double>(height) - 1.0) / 2.0);
  const float w_mid = static_cast<float>((static_cast<double>(width) - 1.0) / 2.0);
  std::vector<std::uint16_t> out(n * kHead);
  for (std::uint64_t r = 0; r < n; ++r) {
    for (std::uint32_t p = 0; p < 64; ++p) {
      const std::uint32_t axis = p >> 4, band = p & 15;
      float coord = 0.0f;
      if (r < hw) {
        if (axis == 1) coord = static_cast<float>(text_length);
        if (axis == 2) coord = static_cast<float>(r / width) - h_mid;
        if (axis == 3) coord = static_cast<float>(r % width) - w_mid;
      } else if (axis == 1) {
        coord = static_cast<float>(r - hw);
      }
      const float phase = coord * std::bit_cast<float>(kBandBits[band]);
      out[r * kHead + p] = to_bf16(std::sin(phase));
      out[r * kHead + 64 + p] = to_bf16(std::cos(phase));
    }
  }
  return out;
}

Dit::Dit(Device& device, const BlockKernels& kernels, const std::filesystem::path& transformer_path,
         const DitOptions& options)
    : device_(device), kernels_(kernels) {
  max_gflop_ = options.submit_gflop > 0 ? options.submit_gflop : kernels.path() != BlockPath::kPlain ? 200.0 : 20.0;
  const st::Index index(transformer_path);
  const std::string pfx = detect_prefix(index);

  ExpPacker exps;
  exps.enabled = (kernels_.path() == BlockPath::kCoopF16);

  // Read a BF16 linear (dequantizing on host if a single-file checkpoint quantized a global/text linear), merge LoRA,
  // and optionally collect coop-f16 B exponents.
  auto load_bf16_linear = [&](const std::string& module, std::int64_t n, std::int64_t k, bool has_bias,
                              std::vector<std::uint16_t>& w_out, std::vector<std::uint16_t>& b_out) {
    const std::string wkey = pfx + module + ".weight";
    const st::TensorInfo& wt = index.at(wkey);
    if (wt.shape != std::vector<std::int64_t>{n, k}) fail(wkey + " has an unexpected shape");
    w_out.resize(static_cast<std::size_t>(n * k));
    if (wt.dtype == "I8") {
      std::vector<std::int8_t> q(static_cast<std::size_t>(n * k));
      std::vector<float> sc(static_cast<std::size_t>(n));
      index.read_into(wkey, q.data(), q.size());
      read_f32_scale(index, pfx + module + ".weight_scale", sc.data(), n);
      const int grp = read_convrot_group(index, pfx + module + ".comfy_quant");
      dequant_convrot_to_bf16(q.data(), sc.data(), n, k, grp, w_out.data());
    } else if (wt.dtype == "BF16") {
      index.read_into(wkey, w_out.data(), w_out.size() * 2);
    } else if (wt.dtype == "F32") {
      w_out = read_as_bf16(index, wkey, {n, k});
    } else {
      fail(wkey + " has unsupported dtype " + wt.dtype);
    }
    if (has_bias) {
      b_out = read_as_bf16(index, pfx + module + ".bias", {n});
    } else {
      b_out.clear();
    }
    if (options.merge_bf16) {
      options.merge_bf16(module, w_out.data(), n, k, has_bias ? b_out.data() : nullptr);
    }
  };

  // Pack a list of byte blobs into one device or staging buffer at 256-byte offsets, reusing a single host-visible
  // staging buffer so each block takes one vkCmdCopyBuffer instead of per-tensor allocations and queue waits.
  struct Blob {
    std::vector<std::byte> bytes;
  };
  std::unique_ptr<Buffer> upload_staging;
  auto commit_blobs = [&](const std::vector<Blob>& blobs, Buffer::Kind kind) {
    std::vector<VkDeviceSize> offsets;
    offsets.reserve(blobs.size());
    VkDeviceSize total = 0;
    for (const Blob& b : blobs) {
      offsets.push_back(total);
      total += align256(b.bytes.size());
    }
    owned_.push_back(std::make_unique<Buffer>(device_, total, kind, kind == Buffer::Kind::kStaging));
    Buffer& buf = *owned_.back();
    if (kind == Buffer::Kind::kStaging) {
      auto* dst = static_cast<std::byte*>(buf.mapped());
      for (std::size_t i = 0; i < blobs.size(); ++i) {
        if (!blobs[i].bytes.empty()) std::memcpy(dst + offsets[i], blobs[i].bytes.data(), blobs[i].bytes.size());
      }
      host_weight_bytes_ += total;
    } else {
      if (!upload_staging || upload_staging->bytes() < total) {
        upload_staging.reset();
        upload_staging = std::make_unique<Buffer>(device_, total, Buffer::Kind::kStaging);
      }
      auto* dst = static_cast<std::byte*>(upload_staging->mapped());
      for (std::size_t i = 0; i < blobs.size(); ++i) {
        if (!blobs[i].bytes.empty()) std::memcpy(dst + offsets[i], blobs[i].bytes.data(), blobs[i].bytes.size());
      }
      device_.run([&](VkCommandBuffer cb) { record_copy(cb, *upload_staging, 0, buf, 0, total); });
      weight_bytes_ += total;
    }
    return offsets;
  };
  auto to_blob = [](const auto& vec) {
    Blob b;
    b.bytes.resize(vec.size() * sizeof(vec[0]));
    if (!b.bytes.empty()) std::memcpy(b.bytes.data(), vec.data(), b.bytes.size());
    return b;
  };

  // ---- Globals ----
  {
    std::vector<Blob> blobs;
    std::vector<std::uint16_t> w, b;
    auto push_lin = [&](const std::string& mod, std::int64_t n, std::int64_t k, bool bias, VkDeviceAddress& exp_slot) {
      load_bf16_linear(mod, n, k, bias, w, b);
      exps.add(w.data(), static_cast<std::uint32_t>(n), static_cast<std::uint32_t>(k), exp_slot);
      blobs.push_back(to_blob(w));
      if (bias) blobs.push_back(to_blob(b));
    };
    push_lin("video_embedder", kD, kDiTLatentChannels, true, g_.video_exp);
    push_lin("time_embedding.0", kD, kDiTFreqDim, true, g_.time0_exp);
    push_lin("time_embedding.2", kD, kD, true, g_.time2_exp);
    push_lin("shared_block_modulation", 6 * kD, kD, true, g_.mod_exp);
    push_lin("video_head_modulation", 2 * kD, kD, true, g_.head_exp);
    blobs.push_back(to_blob(read_as_bf16(index, pfx + "final_norm_video.weight", {kD})));
    push_lin("final_linear_video", kDiTLatentChannels, kD, false, g_.final_exp);
    push_lin("text_embedder.proj", kD, kDiTTextDim, true, g_.text_exp);

    const auto o = commit_blobs(blobs, Buffer::Kind::kDevice);
    const VkDeviceAddress base = owned_.back()->address();
    g_.video_w = base + o[0]; g_.video_b = base + o[1];
    g_.time0_w = base + o[2]; g_.time0_b = base + o[3];
    g_.time2_w = base + o[4]; g_.time2_b = base + o[5];
    g_.mod_w = base + o[6]; g_.mod_b = base + o[7];
    g_.head_w = base + o[8]; g_.head_b = base + o[9];
    g_.final_norm = base + o[10];
    g_.final_w = base + o[11];
    g_.text_w = base + o[12]; g_.text_b = base + o[13];
  }

  // ---- Text refiner (2 blocks) ----
  text_blocks_.resize(2);
  for (int bi = 0; bi < 2; ++bi) {
    const std::string p = "text_embedder.blocks." + std::to_string(bi) + ".";
    TextWeights& tw = text_blocks_[static_cast<std::size_t>(bi)];
    std::vector<Blob> blobs;
    blobs.push_back(to_blob(read_as_bf16(index, pfx + p + "norm1.weight", {kD})));
    blobs.push_back(to_blob(read_as_bf16(index, pfx + p + "norm2.weight", {kD})));
    blobs.push_back(to_blob(read_as_bf16(index, pfx + p + "q_norm.weight", {kH})));
    blobs.push_back(to_blob(read_as_bf16(index, pfx + p + "k_norm.weight", {kH})));
    std::vector<std::uint16_t> w, b;
    auto push_lin = [&](const std::string& mod, std::int64_t n, std::int64_t k, VkDeviceAddress& exp_slot) {
      load_bf16_linear(mod, n, k, true, w, b);
      exps.add(w.data(), static_cast<std::uint32_t>(n), static_cast<std::uint32_t>(k), exp_slot);
      blobs.push_back(to_blob(w));
      blobs.push_back(to_blob(b));
    };
    push_lin(p + "qkv", 3 * kD, kD, tw.qkv_exp);
    push_lin(p + "proj", kD, kD, tw.proj_exp);
    push_lin(p + "ffn_up", kF, kD, tw.up_exp);
    push_lin(p + "ffn_gate", kF, kD, tw.gate_exp);
    push_lin(p + "ffn_down", kD, kF, tw.down_exp);
    const auto o = commit_blobs(blobs, Buffer::Kind::kDevice);
    const VkDeviceAddress base = owned_.back()->address();
    tw.norm1 = base + o[0]; tw.norm2 = base + o[1]; tw.q_norm = base + o[2]; tw.k_norm = base + o[3];
    tw.qkv_w = base + o[4]; tw.qkv_b = base + o[5];
    tw.proj_w = base + o[6]; tw.proj_b = base + o[7];
    tw.up_w = base + o[8]; tw.up_b = base + o[9];
    tw.gate_w = base + o[10]; tw.gate_b = base + o[11];
    tw.down_w = base + o[12]; tw.down_b = base + o[13];
  }

  // ---- 42 DiT blocks (BF16, INT8 ConvRot, or mixed) ----
  auto linear_is_int8 = [&](int l, const std::string& suffix) -> bool {
    const std::string p = pfx + "layers." + std::to_string(l) + ".proj.";
    if (suffix == "qkv") {
      if (index.has(p + "qkv.weight")) return index.at(p + "qkv.weight").dtype == "I8";
      return index.at(p + "q.weight").dtype == "I8";
    }
    return index.at(p + suffix + ".weight").dtype == "I8";
  };

  std::vector<VkDeviceSize> layer_sizes(kDiTLayers, 0);
  VkDeviceSize max_block_bytes = 0;
  for (int l = 0; l < kDiTLayers; ++l) {
    const bool iqkv = linear_is_int8(l, "qkv");
    const bool io = linear_is_int8(l, "o");
    const bool iug = linear_is_int8(l, "ffn_up_gate");
    const bool idn = linear_is_int8(l, "ffn_down");
    const bool any_i8 = iqkv || io || iug || idn;
    if (any_i8) {
      quantized_ = true;
      ++int8_blocks_;
    }
    VkDeviceSize sz = align256(kDim * kBf16) * 2 + align256(kHead * kBf16) * 2;
    sz += iqkv ? (align256(std::uint64_t{kQkv} * kDim) + align256(std::uint64_t{kQkv} * 4))
               : align256(std::uint64_t{kQkv} * kDim * kBf16);
    sz += io ? (align256(std::uint64_t{kDim} * kDim) + align256(std::uint64_t{kDim} * 4))
             : align256(std::uint64_t{kDim} * kDim * kBf16);
    sz += iug ? (align256(std::uint64_t{2 * kFfn} * kDim) + align256(std::uint64_t{2 * kFfn} * 4))
              : align256(std::uint64_t{2 * kFfn} * kDim * kBf16);
    sz += idn ? (align256(std::uint64_t{kDim} * kFfn) + align256(std::uint64_t{kDim} * 4))
              : align256(std::uint64_t{kDim} * kFfn * kBf16);
    layer_sizes[static_cast<std::size_t>(l)] = sz;
    max_block_bytes = std::max(max_block_bytes, sz);
  }

  // Decide how many blocks fit resident in VRAM.
  int resident = kDiTLayers;
  if (options.device_budget > 0) {
    // Reserve ~6 MiB for coop-f16 B exponents if enabled.
    const std::uint64_t exp_reserve = exps.enabled ? (std::uint64_t{6} << 20) : 0;
    const std::uint64_t used = weight_bytes_ + exp_reserve;
    const std::uint64_t free = options.device_budget > used ? options.device_budget - used : 0;
    std::uint64_t sum_all = 0;
    for (VkDeviceSize s : layer_sizes) sum_all += s;
    if (free < sum_all) {
      resident = 0;
      std::uint64_t acc = 2 * max_block_bytes;
      for (int l = 0; l < kDiTLayers; ++l) {
        if (acc + layer_sizes[static_cast<std::size_t>(l)] <= free) {
          acc += layer_sizes[static_cast<std::size_t>(l)];
          ++resident;
        } else {
          break;
        }
      }
    }
  }

  blocks_.resize(kDiTLayers);
  host_blocks_.resize(kDiTLayers, nullptr);
  slot_of_.resize(kDiTLayers, -1);

  for (int l = 0; l < kDiTLayers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    std::vector<Blob> blobs;
    blobs.push_back(to_blob(read_as_bf16(index, pfx + p + "norm1.weight", {kD})));
    blobs.push_back(to_blob(read_as_bf16(index, pfx + p + "norm2.weight", {kD})));
    blobs.push_back(to_blob(read_as_bf16(index, pfx + p + "q_norm.weight", {kH})));
    blobs.push_back(to_blob(read_as_bf16(index, pfx + p + "k_norm.weight", {kH})));

    BlockWeights& bw = blocks_[static_cast<std::size_t>(l)];
    struct LinMeta {
      bool is_i8 = false;
      bool rot = false;
      std::size_t w_idx = 0, sc_idx = 0;
    };

    auto load_block_lin = [&](const std::string& suffix, std::int64_t n, std::int64_t k,
                              VkDeviceAddress& exp_slot) -> LinMeta {
      LinMeta m;
      const std::string mod = p + "proj." + suffix;
      const bool fused_qkv = (suffix == "qkv" && index.has(pfx + mod + ".weight"));
      const bool split_qkv = (suffix == "qkv" && !fused_qkv);
      m.is_i8 = linear_is_int8(l, suffix);

      if (m.is_i8) {
        Blob qb, sb;
        qb.bytes.resize(static_cast<std::size_t>(n * k));
        sb.bytes.resize(static_cast<std::size_t>(n) * sizeof(float));
        auto* q = reinterpret_cast<std::int8_t*>(qb.bytes.data());
        auto* sc = reinterpret_cast<float*>(sb.bytes.data());
        int grp = 0;
        if (split_qkv) {
          const char* parts[3] = {"q", "k", "v"};
          for (int j = 0; j < 3; ++j) {
            const std::string pm = p + "proj." + parts[j];
            const st::TensorInfo& wt = index.at(pfx + pm + ".weight");
            if (wt.dtype != "I8" || wt.shape != std::vector<std::int64_t>{kD, kD}) {
              fail(pm + ".weight must be I8 [3072, 3072]");
            }
            const int gj = read_convrot_group(index, pfx + pm + ".comfy_quant");
            if (j == 0) grp = gj;
            else if (gj != grp) fail(pm + " convrot_groupsize differs across q/k/v");
            std::int8_t* qp = q + static_cast<std::size_t>(j) * kD * kD;
            float* sp = sc + static_cast<std::size_t>(j) * kD;
            index.read_into(pfx + pm + ".weight", qp, static_cast<std::uint64_t>(kD) * kD);
            read_f32_scale(index, pfx + pm + ".weight_scale", sp, kD);
            if (options.merge_int8) options.merge_int8(pm, qp, sp, kD, kD, grp);
          }
        } else {
          const st::TensorInfo& wt = index.at(pfx + mod + ".weight");
          if (wt.dtype != "I8" || wt.shape != std::vector<std::int64_t>{n, k}) fail(mod + ".weight has unexpected shape");
          grp = read_convrot_group(index, pfx + mod + ".comfy_quant");
          index.read_into(pfx + mod + ".weight", q, qb.bytes.size());
          read_f32_scale(index, pfx + mod + ".weight_scale", sc, n);
          if (options.merge_int8) {
            if (fused_qkv) {
              const char* parts[3] = {"q", "k", "v"};
              for (int j = 0; j < 3; ++j) {
                options.merge_int8(p + "proj." + parts[j], q + static_cast<std::size_t>(j) * kD * kD,
                                   sc + static_cast<std::size_t>(j) * kD, kD, kD, grp);
              }
            } else {
              options.merge_int8(mod, q, sc, n, k, grp);
            }
          }
        }
        if (grp != 0 && grp != 256) fail(mod + " has unsupported convrot_groupsize " + std::to_string(grp));
        m.rot = (grp == 256);
        m.w_idx = blobs.size();
        blobs.push_back(std::move(qb));
        m.sc_idx = blobs.size();
        blobs.push_back(std::move(sb));
      } else {
        Blob wb;
        wb.bytes.resize(static_cast<std::size_t>(n * k) * 2);
        auto* wp = reinterpret_cast<std::uint16_t*>(wb.bytes.data());
        if (split_qkv) {
          const char* parts[3] = {"q", "k", "v"};
          for (int j = 0; j < 3; ++j) {
            const std::string pm = p + "proj." + parts[j];
            const std::string wkey = pfx + pm + ".weight";
            const st::TensorInfo& wt = index.at(wkey);
            std::uint16_t* dst = wp + static_cast<std::size_t>(j) * kD * kD;
            if (wt.dtype == "BF16" && wt.shape == std::vector<std::int64_t>{kD, kD}) {
              index.read_into(wkey, dst, static_cast<std::uint64_t>(kD) * kD * 2);
            } else {
              std::vector<std::uint16_t> pw = read_as_bf16(index, wkey, {kD, kD});
              std::memcpy(dst, pw.data(), pw.size() * 2);
            }
            if (options.merge_bf16) options.merge_bf16(pm, dst, kD, kD, nullptr);
          }
        } else {
          const std::string wkey = pfx + mod + ".weight";
          const st::TensorInfo& wt = index.at(wkey);
          if (wt.dtype == "BF16" && wt.shape == std::vector<std::int64_t>{n, k}) {
            index.read_into(wkey, wp, wb.bytes.size());
          } else {
            std::vector<std::uint16_t> w = read_as_bf16(index, wkey, {n, k});
            std::memcpy(wp, w.data(), wb.bytes.size());
          }
          if (options.merge_bf16) {
            if (fused_qkv) {
              const char* parts[3] = {"q", "k", "v"};
              for (int j = 0; j < 3; ++j) {
                options.merge_bf16(p + "proj." + parts[j], wp + static_cast<std::size_t>(j) * kD * kD, kD, kD, nullptr);
              }
            } else {
              options.merge_bf16(mod, wp, n, k, nullptr);
            }
          }
        }
        exps.add(wp, static_cast<std::uint32_t>(n), static_cast<std::uint32_t>(k), exp_slot);
        m.w_idx = blobs.size();
        blobs.push_back(std::move(wb));
      }
      return m;
    };

    const LinMeta mqkv = load_block_lin("qkv", 3 * kD, kD, bw.qkv_exp);
    const LinMeta mo = load_block_lin("o", kD, kD, bw.o_exp);
    const LinMeta mug = load_block_lin("ffn_up_gate", 2 * kF, kD, bw.up_gate_exp);
    const LinMeta mdn = load_block_lin("ffn_down", kD, kF, bw.down_exp);

    const bool on_device = l < resident;
    const auto o = commit_blobs(blobs, on_device ? Buffer::Kind::kDevice : Buffer::Kind::kStaging);
    VkDeviceAddress base = 0;
    if (on_device) {
      base = owned_.back()->address();
    } else {
      const int s = (l - resident) % 2;
      if (!slots_[s]) {
        slots_[s] = std::make_unique<Buffer>(device_, max_block_bytes, Buffer::Kind::kDevice, true);
        weight_bytes_ += max_block_bytes;
      }
      base = slots_[s]->address();
      host_blocks_[static_cast<std::size_t>(l)] = owned_.back().get();
      slot_of_[static_cast<std::size_t>(l)] = s;
    }

    bw.norm1 = base + o[0];
    bw.norm2 = base + o[1];
    bw.q_norm = base + o[2];
    bw.k_norm = base + o[3];
    bw.qkv = base + o[mqkv.w_idx];
    bw.o = base + o[mo.w_idx];
    bw.up_gate = base + o[mug.w_idx];
    bw.down = base + o[mdn.w_idx];
    if (mqkv.is_i8) bw.qkv_scale = base + o[mqkv.sc_idx], bw.qkv_rot = mqkv.rot;
    if (mo.is_i8) bw.o_scale = base + o[mo.sc_idx], bw.o_rot = mo.rot;
    if (mug.is_i8) bw.up_gate_scale = base + o[mug.sc_idx], bw.up_gate_rot = mug.rot;
    if (mdn.is_i8) bw.down_scale = base + o[mdn.sc_idx], bw.down_rot = mdn.rot;
  }

  resident_blocks_ = resident;
  b_exp_buf_ = exps.finish(device_, weight_bytes_);
}

Dit::~Dit() {
  for (Slot& s : slot_state_) {
    if (s.ticket == 0) continue;
    try {
      device_.host_wait(s.ticket);
    } catch (const std::exception&) {
    }
  }
}

void Dit::issue_copy(int layer) {
  if (layer < 0 || host_blocks_[static_cast<std::size_t>(layer)] == nullptr) return;
  Slot& s = slot_state_[slot_of_[static_cast<std::size_t>(layer)]];
  if (s.layer == layer) return;
  if (s.ticket != 0) {
    device_.host_wait(s.ticket);
    if (!s.gpu_waited) {
      device_.gpu_wait(s.ticket);
      device_.run([](VkCommandBuffer) {});
    }
  }
  const Buffer& host = *host_blocks_[static_cast<std::size_t>(layer)];
  s = {layer, device_.copy_async(host, 0, *slots_[slot_of_[static_cast<std::size_t>(layer)]], 0, host.bytes()), false};
}

int Dit::next_streamed(int layer) const {
  for (int k = 1; k <= kDiTLayers; ++k) {
    const int l = (layer + k) % kDiTLayers;
    if (host_blocks_[static_cast<std::size_t>(l)] != nullptr) return l;
  }
  return -1;
}

void Dit::run_block_op(int op, const BlockWeights& w, const BlockBuffers& b) {
  static constexpr double kFlopPerToken[kBlockOps] = {0, 2.0 * kDim * kQkv, 0, 0, 2.0 * kDim * kDim, 0,
                                                      2.0 * kDim * 2 * kFfn, 2.0 * kFfn * kDim};
  const double limit = max_gflop_ * 1e9;
  if (op == 3) {
    for (std::size_t s = 0; s + 1 < b.cu_seqlens.size(); ++s) {
      const auto start = static_cast<std::uint32_t>(b.cu_seqlens[s]), len = static_cast<std::uint32_t>(b.cu_seqlens[s + 1]) - start;
      const double per_query = 4.0 * len * kDim;
      std::uint32_t chunk = len;
      if (limit > 0 && per_query * len > limit) chunk = std::max<std::uint32_t>(64, static_cast<std::uint32_t>(limit / per_query) / 64 * 64);
      for (std::uint32_t q0 = 0; q0 < len; q0 += chunk) {
        const std::uint32_t n = std::min(chunk, len - q0);
        const VkDeviceAddress base = b.qkv + VkDeviceAddress{start} * kQkv * kBf16;
        const VkDeviceAddress q = base + VkDeviceAddress{q0} * kQkv * kBf16;
        const AttentionArgs args{q, base + kDim * kBf16, base + 2 * kDim * kBf16, b.attn + (VkDeviceAddress{start} + q0) * kDim * kBf16,
                                 kQkv, kQkv, kQkv, kDim, kHead, kHead, kHead, kHead, {0, static_cast<std::int32_t>(n)},
                                 {0, static_cast<std::int32_t>(len)}, kDiTHeads,
                                 static_cast<float>(1.0 / std::sqrt(static_cast<double>(kHead)))};
        device_.run([&](VkCommandBuffer cb) { kernels_.record_attention(cb, args); });
      }
    }
    return;
  }
  std::uint32_t chunk = b.tokens;
  if (limit > 0 && kFlopPerToken[op] * b.tokens > limit) {
    chunk = std::max<std::uint32_t>(128, static_cast<std::uint32_t>(limit / kFlopPerToken[op]) / 128 * 128);
  }
  for (std::uint32_t t0 = 0; t0 < b.tokens; t0 += chunk) {
    BlockBuffers part = b;
    const VkDeviceAddress t = t0;
    part.x += t * kDim * kBf16;
    part.y += t * kDim * kBf16;
    part.qkv += t * kQkv * kBf16;
    part.attn += t * kDim * kBf16;
    part.ffn += t * kFfn * kBf16;
    part.rope += t * kHead * kBf16;
    if (part.q_act != 0) part.q_act += t * (op == 7 ? kFfn : kDim);
    if (part.q_scale != 0) part.q_scale += t * 4;
    part.tokens = std::min(chunk, b.tokens - t0);
    device_.run([&](VkCommandBuffer cb) { record_block_op(kernels_, cb, op, w, part); });
  }
}

std::uint64_t Dit::minimum_weight_bytes(bool quantized) {
  const std::uint64_t blk = quantized ? block_bytes_int8() : placed_bytes(kBlockShapesBf16);
  return placed_bytes(kGlobalShapes) + 2 * placed_bytes(kTextBlockShapes) + 2 * blk;
}

std::uint64_t Dit::activation_bytes(std::uint64_t tokens, std::uint64_t hw, bool quantized) {
  const std::uint64_t per_token = (3 * kDim + kQkv + kFfn + kHead) * kBf16 + (quantized ? (kFfn + 4) : 0);
  return tokens * per_token + 2 * hw * kDiTLatentChannels * kBf16 + 2 * tokens * kFfn * kBf16 +
         tokens * kDiTTextDim * kBf16 + (8 * kDim + 2 * kDim + kDiTFreqDim) * kBf16;
}

Buffer& Dit::scratch(std::unique_ptr<Buffer>& slot, VkDeviceSize bytes) {
  if (!slot || slot->bytes() < bytes) {
    slot.reset();
    slot = std::make_unique<Buffer>(device_, bytes);
  }
  return *slot;
}

std::unique_ptr<Buffer> Dit::encode_text(const std::vector<std::uint16_t>& embeds, std::uint32_t length) {
  if (length == 0 || embeds.size() != std::size_t{length} * kDiTTextDim) fail("encode_text: embeds must be [length, 4096]");
  const VkDeviceSize s = length;
  Buffer& e = scratch(embeds_, s * kDiTTextDim * kBf16);
  e.upload(embeds.data(), embeds.size() * kBf16);
  Buffer& y = scratch(y_, s * kDim * kBf16);
  Buffer& qkv = scratch(qkv_, s * kQkv * kBf16);
  Buffer& attn = scratch(attn_, s * kDim * kBf16);
  Buffer& up = scratch(up_, s * kFfn * kBf16);
  Buffer& gate = scratch(gate_, s * kFfn * kBf16);
  Buffer& ffn = scratch(ffn_, s * kFfn * kBf16);
  Buffer& rope = scratch(rope_, s * kHead * kBf16);
  const std::vector<std::uint16_t> table = rope_table(0, 0, length);
  rope.upload(table.data(), table.size() * kBf16);
  auto out = std::make_unique<Buffer>(device_, s * kDim * kBf16);
  const VkDeviceAddress x = out->address();
  const VkDeviceAddress ya = y.address(), qa = qkv.address(), aa = attn.address(), ua = up.address(), ga = gate.address(),
                        fa = ffn.address(), ea = e.address();
  const auto rows = [&](double flop_per_token, const std::function<void(VkCommandBuffer, VkDeviceAddress, std::uint32_t)>& op) {
    const double limit = max_gflop_ * 1e9;
    std::uint32_t chunk = length;
    if (limit > 0 && flop_per_token * length > limit) {
      chunk = std::max<std::uint32_t>(128, static_cast<std::uint32_t>(limit / flop_per_token) / 128 * 128);
    }
    for (std::uint32_t t0 = 0; t0 < length; t0 += chunk) {
      device_.run([&](VkCommandBuffer cb) { op(cb, t0, std::min(chunk, length - t0)); });
    }
  };
  const auto off = [](VkDeviceAddress base, std::uint64_t t, std::uint64_t width) { return base + t * width * kBf16; };

  rows(2.0 * kDiTTextDim * kDim, [&](VkCommandBuffer cb, VkDeviceAddress t, std::uint32_t n) {
    kernels_.record_gemm_bias(cb, off(x, t, kDim), kDim, off(ea, t, kDiTTextDim), kDiTTextDim, g_.text_w, kDiTTextDim,
                              g_.text_b, n, kDim, kDiTTextDim, g_.text_exp);
  });
  for (const TextWeights& b : text_blocks_) {
    device_.run([&](VkCommandBuffer cb) { kernels_.record_norm(cb, x, kDim, b.norm1, ya, kDim, length, kDim); });
    rows(2.0 * kDim * kQkv, [&](VkCommandBuffer cb, VkDeviceAddress t, std::uint32_t n) {
      kernels_.record_gemm_bias(cb, off(qa, t, kQkv), kQkv, off(ya, t, kDim), kDim, b.qkv_w, kDim, b.qkv_b, n, kQkv,
                                kDim, b.qkv_exp);
    });
    device_.run([&](VkCommandBuffer cb) {
      kernels_.record_qk_norm_rope(cb, qa, kQkv, length, kDiTHeads, b.q_norm, b.k_norm, rope.address(), kHead);
    });
    run_block_op(3, BlockWeights{}, BlockBuffers{0, 0, qa, aa, 0, 0, 0, {0, static_cast<std::int32_t>(length)}, length});
    rows(2.0 * kDim * kDim, [&](VkCommandBuffer cb, VkDeviceAddress t, std::uint32_t n) {
      kernels_.record_gemm_bias_residual(cb, off(x, t, kDim), kDim, off(aa, t, kDim), kDim, b.proj_w, kDim, b.proj_b, n,
                                         kDim, kDim, b.proj_exp);
    });
    device_.run([&](VkCommandBuffer cb) { kernels_.record_norm(cb, x, kDim, b.norm2, ya, kDim, length, kDim); });
    rows(4.0 * kDim * kFfn, [&](VkCommandBuffer cb, VkDeviceAddress t, std::uint32_t n) {
      kernels_.record_gemm_bias(cb, off(ua, t, kFfn), kFfn, off(ya, t, kDim), kDim, b.up_w, kDim, b.up_b, n, kFfn, kDim,
                                b.up_exp);
      kernels_.record_gemm_bias(cb, off(ga, t, kFfn), kFfn, off(ya, t, kDim), kDim, b.gate_w, kDim, b.gate_b, n, kFfn,
                                kDim, b.gate_exp);
    });
    device_.run([&](VkCommandBuffer cb) { kernels_.record_situ(cb, ua, ga, fa, length * kFfn); });
    rows(2.0 * kFfn * kDim, [&](VkCommandBuffer cb, VkDeviceAddress t, std::uint32_t n) {
      kernels_.record_gemm_bias_residual(cb, off(x, t, kDim), kDim, off(fa, t, kFfn), kFfn, b.down_w, kFfn, b.down_b, n,
                                         kDim, kFfn, b.down_exp);
    });
  }
  return out;
}

void Dit::time_modulation(float timestep) {
  constexpr int kHalf = kDiTFreqDim / 2;
  std::vector<std::uint16_t> emb(kDiTFreqDim);
  for (int i = 0; i < kHalf; ++i) {
    const double freq = std::pow(10000.0, -static_cast<double>(i) / kHalf);
    const double phase = static_cast<double>(timestep) * freq;
    emb[static_cast<std::size_t>(i)] = to_bf16(static_cast<float>(std::cos(phase)));
    emb[static_cast<std::size_t>(kHalf + i)] = to_bf16(static_cast<float>(std::sin(phase)));
  }
  Buffer& t_in = scratch(t_in_, kDiTFreqDim * kBf16);
  t_in.upload(emb.data(), emb.size() * kBf16);
  Buffer& hidden = scratch(hidden_, kDim * kBf16);
  Buffer& time = scratch(time_, kDim * kBf16);
  Buffer& mod = scratch(mod_, 6 * kDim * kBf16);
  Buffer& head = scratch(head_, 2 * kDim * kBf16);
  device_.run([&](VkCommandBuffer cb) {
    kernels_.record_gemm_bias(cb, hidden.address(), kDim, t_in.address(), kDiTFreqDim, g_.time0_w, kDiTFreqDim, g_.time0_b,
                              1, kDim, kDiTFreqDim, g_.time0_exp);
    kernels_.record_silu(cb, hidden.address(), hidden.address(), kDim);
    kernels_.record_gemm_bias(cb, time.address(), kDim, hidden.address(), kDim, g_.time2_w, kDim, g_.time2_b, 1, kDim,
                              kDim, g_.time2_exp);
    kernels_.record_gemm_bias(cb, mod.address(), 6 * kDim, time.address(), kDim, g_.mod_w, kDim, g_.mod_b, 1, 6 * kDim,
                              kDim, g_.mod_exp);
    kernels_.record_gemm_bias(cb, head.address(), 2 * kDim, time.address(), kDim, g_.head_w, kDim, g_.head_b, 1, 2 * kDim,
                              kDim, g_.head_exp);
  });
}

std::vector<std::vector<float>> Dit::forward(const std::vector<float>& latents, std::uint32_t height, std::uint32_t width,
                                             float timestep, const std::vector<Row>& rows) {
  const std::uint64_t hw = std::uint64_t{height} * width;
  if (rows.empty() || hw == 0 || latents.size() != hw * kDiTLatentChannels) fail("forward: latents must be [128, h, w]");
  std::vector<std::uint64_t> off{0};
  for (const Row& r : rows) {
    if (r.text == nullptr || r.length == 0 || r.text->bytes() < std::uint64_t{r.length} * kDim * kBf16) {
      fail("forward: a row has no refined text");
    }
    off.push_back(off.back() + hw + r.length);
  }
  const std::uint64_t total = off.back();
  op_ms_.assign(kBlockOps + 1, 0.0);
  const double t_start = now_ms();
  double copy_ms = 0.0;

  Buffer& x = scratch(x_, total * kDim * kBf16);
  scratch(y_, total * kDim * kBf16);
  scratch(qkv_, total * kQkv * kBf16);
  scratch(attn_, total * kDim * kBf16);
  scratch(ffn_, total * kFfn * kBf16);
  Buffer& rope = scratch(rope_, total * kHead * kBf16);
  Buffer& tokens = scratch(tokens_, hw * kDiTLatentChannels * kBf16);
  Buffer& proj = scratch(proj_, hw * kDiTLatentChannels * kBf16);
  VkDeviceAddress q_act_addr = 0, q_scale_addr = 0;
  if (quantized_) {
    q_act_addr = scratch(q_act_, total * kFfn).address();
    q_scale_addr = scratch(q_scale_, total * 4).address();
  }

  time_modulation(timestep);

  std::vector<std::uint16_t> host_tokens(hw * kDiTLatentChannels);
  for (std::uint64_t p = 0; p < hw; ++p) {
    for (std::uint32_t c = 0; c < kDiTLatentChannels; ++c) host_tokens[p * kDiTLatentChannels + c] = to_bf16(latents[c * hw + p]);
  }
  tokens.upload(host_tokens.data(), host_tokens.size() * kBf16);
  for (std::size_t r = 0; r < rows.size(); ++r) {
    const std::vector<std::uint16_t> table = rope_table(height, width, rows[r].length);
    rope.upload(table.data(), table.size() * kBf16, off[r] * kHead * kBf16);
  }
  device_.run([&](VkCommandBuffer cb) {
    for (std::size_t r = 0; r < rows.size(); ++r) {
      kernels_.record_gemm_bias(cb, at(x, off[r] * kDim * kBf16), kDim, tokens.address(), kDiTLatentChannels, g_.video_w,
                                kDiTLatentChannels, g_.video_b, static_cast<std::uint32_t>(hw), kDim, kDiTLatentChannels,
                                g_.video_exp);
      record_copy(cb, *rows[r].text, 0, x, (off[r] + hw) * kDim * kBf16, std::uint64_t{rows[r].length} * kDim * kBf16);
    }
  });

  for (int l = 0; l < kDiTLayers; ++l) {
    Slot* slot = nullptr;
    int prefetch_after = -1;
    if (host_blocks_[static_cast<std::size_t>(l)] != nullptr) {
      const double t0 = now_ms();
      issue_copy(l);
      slot = &slot_state_[slot_of_[static_cast<std::size_t>(l)]];
      if (!slot->gpu_waited) {
        device_.gpu_wait(slot->ticket);
        slot->gpu_waited = true;
      }
      prefetch_after = next_streamed(l);
      if (prefetch_after == l) prefetch_after = -1;
      if (prefetch_after >= 0 && slot_of_[static_cast<std::size_t>(prefetch_after)] != slot_of_[static_cast<std::size_t>(l)]) {
        issue_copy(prefetch_after);
        prefetch_after = -1;
      }
      copy_ms += now_ms() - t0;
    }
    for (std::size_t r0 = 0; r0 < rows.size();) {
      if (rows[r0].skip.test(static_cast<std::size_t>(l))) {
        ++r0;
        continue;
      }
      std::size_t r1 = r0;
      std::vector<std::int32_t> cu{0};
      while (r1 < rows.size() && !rows[r1].skip.test(static_cast<std::size_t>(l))) {
        cu.push_back(static_cast<std::int32_t>(off[r1 + 1] - off[r0]));
        ++r1;
      }
      const BlockBuffers b{at(x, off[r0] * kDim * kBf16), y_->address(), qkv_->address(), attn_->address(), ffn_->address(),
                           at(rope, off[r0] * kHead * kBf16), mod_->address(), cu,
                           static_cast<std::uint32_t>(off[r1] - off[r0]), q_act_addr, q_scale_addr};
      for (int op = 0; op < kBlockOps; ++op) {
        const double t0 = now_ms();
        run_block_op(op, blocks_[static_cast<std::size_t>(l)], b);
        op_ms_[static_cast<std::size_t>(op)] += now_ms() - t0;
      }
      r0 = r1;
    }
    if (slot != nullptr && slot->ticket != 0) {
      device_.host_wait(slot->ticket);
      slot->ticket = 0;
    }
    if (prefetch_after >= 0) issue_copy(prefetch_after);
  }

  std::vector<std::vector<float>> out(rows.size(), std::vector<float>(hw * kDiTLatentChannels));
  std::vector<std::uint16_t> host_proj(hw * kDiTLatentChannels);
  for (std::size_t r = 0; r < rows.size(); ++r) {
    device_.run([&](VkCommandBuffer cb) {
      kernels_.record_norm_modulate(cb, at(x, off[r] * kDim * kBf16), kDim, g_.final_norm, at(*head_, kDim * kBf16),
                                    head_->address(), y_->address(), kDim, static_cast<std::uint32_t>(hw), kDim);
      kernels_.record_gemm(cb, proj.address(), kDiTLatentChannels, y_->address(), kDim, g_.final_w, kDim,
                           static_cast<std::uint32_t>(hw), kDiTLatentChannels, kDim, g_.final_exp);
    });
    proj.download(host_proj.data(), host_proj.size() * kBf16);
    for (std::uint64_t p = 0; p < hw; ++p) {
      for (std::uint32_t c = 0; c < kDiTLatentChannels; ++c) out[r][c * hw + p] = from_bf16(host_proj[p * kDiTLatentChannels + c]);
    }
  }
  double blocks = 0.0;
  for (int op = 0; op < kBlockOps; ++op) blocks += op_ms_[static_cast<std::size_t>(op)];
  op_ms_[kBlockOps] = now_ms() - t_start - blocks;
  last_copy_ms_ = copy_ms;
  return out;
}

}  // namespace mi::vk
