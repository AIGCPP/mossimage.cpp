#include "vae_encoder.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "encoder_kernels.h"
#include "safetensors.h"
#include "vae_kernels.h"

namespace mi::hip {
namespace {

using hip_vae::Products;

constexpr int kGroups = 32, kLatentChannels = 128, kMomentChannels = 64, kTailChannels = 512;
constexpr float kResnetEps = 1e-6f, kBnEps = 1e-4f;
constexpr int kAttnSlab = 512;  // attention score rows per slab (bounds the scores/P workspace)

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("hip vae encoder: " + what); }

struct Conv {
  std::uint64_t w = 0, b = 0;
  int k = 0, c = 0, r = 0;
};
struct Norm {
  std::uint64_t gamma = 0, beta = 0;
  int c = 0;
};
struct Resnet {
  Norm n1, n2;
  Conv c1, c2, shortcut;
  int in = 0, out = 0;
};

// A host image of the device weight buffer; tensors are placed at 256-byte offsets, convolutions in packed KRSC.
class Packer {
 public:
  Packer(const st::File& file, Products products) : file_(file), products_(products) {}

  template <class T>
  std::uint64_t add(const std::vector<T>& v) {
    const std::uint64_t at = data_.size();
    data_.resize(((at + v.size() * sizeof(T) + 255) / 256) * 256);
    std::memcpy(data_.data() + at, v.data(), v.size() * sizeof(T));
    return at;
  }
  std::vector<float> read(const std::string& name, std::initializer_list<std::int64_t> shape) const {
    const st::TensorInfo* t = file_.find(name);
    if (t == nullptr) fail("weight '" + name + "' missing from " + file_.path());
    if (t->shape != std::vector<std::int64_t>(shape)) {
      std::string got;
      for (std::int64_t d : t->shape) got += std::to_string(d) + ",";
      std::string want;
      for (std::int64_t d : shape) want += std::to_string(d) + ",";
      fail("weight '" + name + "' has shape [" + got + "], expected [" + want + "]");
    }
    return file_.read_f32(name);
  }
  Conv conv(const std::string& p, int k, int c, int r, int input_pad = 0) {
    const std::vector<float> kcrs = read(p + ".weight", {k, c - input_pad, r, r});
    std::vector<float> w(static_cast<std::size_t>(k) * r * r * c, 0.0f);
    const std::size_t taps = static_cast<std::size_t>(r) * r;
    for (int ki = 0; ki < k; ++ki)
      for (int ci = 0; ci < c - input_pad; ++ci)
        for (std::size_t t = 0; t < taps; ++t)
          w[(static_cast<std::size_t>(ki) * taps + t) * c + ci] = kcrs[(static_cast<std::size_t>(ki) * (c - input_pad) + ci) * taps + t];
    Conv cv;
    cv.k = k, cv.c = c, cv.r = r;
    cv.w = add(pack(w, k, static_cast<int>(taps) * c));
    cv.b = add(read(p + ".bias", {k}));
    return cv;
  }
  Norm norm(const std::string& p, int c) {
    Norm n;
    n.c = c;
    n.gamma = add(read(p + ".weight", {c}));
    n.beta = add(read(p + ".bias", {c}));
    return n;
  }
  // The attention linears are plain [n, k] matrices, not 4-D convolutions.
  Conv linear(const std::string& p, int n, int k) {
    Conv cv;
    cv.k = n, cv.c = k, cv.r = 1;
    std::vector<float> w = read(p + ".weight", {n, k});
    std::vector<std::uint16_t> packed(hip_vae::packed_weight_elems(n, k, Products::kFp32));
    hip_vae::pack_weight(w.data(), n, k, Products::kFp32, packed.data());
    cv.w = add(packed);
    cv.b = add(read(p + ".bias", {n}));
    return cv;
  }
  Resnet resnet(const std::string& p, int in, int out) {
    Resnet r;
    r.in = in, r.out = out;
    r.n1 = norm(p + ".norm1", in);
    r.c1 = conv(p + ".conv1", out, in, 3);
    r.n2 = norm(p + ".norm2", out);
    r.c2 = conv(p + ".conv2", out, out, 3);
    if (in != out) r.shortcut = conv(p + ".conv_shortcut", out, in, 1);
    return r;
  }
  const std::vector<char>& data() const { return data_; }

 private:
  std::vector<std::uint16_t> pack(const std::vector<float>& w, int n, int k) const {
    std::vector<std::uint16_t> out(hip_vae::packed_weight_elems(n, k, products_));
    hip_vae::pack_weight(w.data(), n, k, products_, out.data());
    return out;
  }
  const st::File& file_;
  Products products_;
  std::vector<char> data_;
};

}  // namespace

struct VaeEncoder::Weights {
  DeviceBuffer buffer;
  std::uint64_t bn_mean = 0, bn_var = 0;
  Conv conv_in, down[3], conv_out, quant_conv;
  Resnet levels[3][2], tail[4];
  Norm attn_norm, norm_out;
  Conv to_q, to_k, to_v, to_out;
  const char* base() const { return static_cast<const char*>(buffer.data()); }
  const float* f32(std::uint64_t at) const { return reinterpret_cast<const float*>(base() + at); }
  const std::uint16_t* u16(std::uint64_t at) const { return reinterpret_cast<const std::uint16_t*>(base() + at); }
};

VaeEncoder::VaeEncoder(Device& device, const std::filesystem::path& path) : device_(device), weights_(std::make_unique<Weights>()) {
  device_.make_current();
  st::File file(path);
  Packer p(file, Products::kTf32);
  Weights& w = *weights_;
  // The image is padded from 3 to 16 channels so the packed convolution's K (9 * 16) is a multiple of 16.
  w.conv_in = p.conv("encoder.conv_in", 128, 16, 3, 13);
  // Each down level starts at the previous level's output width: 128 -> 128, 128 -> 256, 256 -> 512.
  const int in_ch[3] = {128, 128, 256}, out_ch[3] = {128, 256, 512};
  for (int l = 0; l < 3; ++l) {
    const std::string pre = "encoder.down_blocks." + std::to_string(l) + ".resnets.";
    w.levels[l][0] = p.resnet(pre + "0", in_ch[l], out_ch[l]);
    w.levels[l][1] = p.resnet(pre + "1", out_ch[l], out_ch[l]);
    w.down[l] = p.conv("encoder.down_blocks." + std::to_string(l) + ".downsamplers.0.conv", out_ch[l], out_ch[l], 3);
  }
  for (int i = 0; i < 2; ++i)
    w.tail[i] = p.resnet("encoder.down_blocks.3.resnets." + std::to_string(i), 512, 512);
  for (int i = 0; i < 2; ++i)
    w.tail[2 + i] = p.resnet("encoder.mid_block.resnets." + std::to_string(i), 512, 512);
  const std::string att = "encoder.mid_block.attentions.0.";
  w.attn_norm = p.norm(att + "group_norm", kTailChannels);
  w.to_q = p.linear(att + "to_q", kTailChannels, kTailChannels);
  w.to_k = p.linear(att + "to_k", kTailChannels, kTailChannels);
  w.to_v = p.linear(att + "to_v", kTailChannels, kTailChannels);
  w.to_out = p.linear(att + "to_out.0", kTailChannels, kTailChannels);
  w.norm_out = p.norm("encoder.conv_norm_out", kTailChannels);
  w.conv_out = p.conv("encoder.conv_out", kMomentChannels, kTailChannels, 3);
  w.quant_conv = p.conv("quant_conv", kMomentChannels, kMomentChannels, 1);
  w.bn_mean = p.add(p.read("bn.running_mean", {kLatentChannels}));
  w.bn_var = p.add(p.read("bn.running_var", {kLatentChannels}));
  w.buffer = DeviceBuffer(p.data().size());
  w.buffer.upload(p.data().data(), p.data().size());
}

VaeEncoder::~VaeEncoder() = default;

std::uint64_t VaeEncoder::weight_bytes() const { return weights_->buffer.bytes(); }

std::uint64_t VaeEncoder::workspace_bytes(int height, int width) {
  // The per-level buffers live until the next level starts, so the estimate must cover the largest level's image,
  // three full-resolution activation slots, two padded scratch buffers and its output checkpoint; the tail's attention
  // scratch is slabbed and bounded. Round up generously: hipMalloc rounds allocations up to 2 MiB at worst.
  const std::uint64_t px = static_cast<std::uint64_t>(height) * width;
  const std::uint64_t l0 = (432 * px + 256ull * (height + 1) * (width + 1)) * 4;
  const std::uint64_t l1 = (128 * px + 3ull * 256 * (height / 2 + 1) * (width / 2 + 1) + 16 * px) * 4;
  const std::uint64_t l2 = (64 * px + 3ull * 512 * (height / 4 + 1) * (width / 4 + 1) + 8 * px) * 4;
  const std::uint64_t tail = (64 * px + 3ull * std::min<std::uint64_t>(kAttnSlab, px / 64) * (px / 64) * (4 + 6)) * 4;
  return l0 + l1 + l2 + tail;
}

// The device-side op runner. Activations are fp32 NHWC; the VAE kernels' TF32 pieces and the exact GroupNorm sums are
// the same ones the decoder uses.
namespace {

class Run {
 public:
  Run(const VaeEncoder::Weights& w, hipStream_t st, void* accum, float* stats)
      : w_(w), st_(st), accum_(accum), stats_(stats) {}

  void conv(const Conv& cv, const float* x, int h, int wd, float* y, const float* residual = nullptr, int stride2 = 0) {
    hip_vae::ConvArgs a;
    a.x = x;
    a.w = w_.u16(cv.w);
    a.bias = w_.f32(cv.b);
    a.residual = residual;
    a.out = y;
    a.ldo = cv.k;
    a.h = stride2 ? h * 2 + 1 : h;
    a.w_out = stride2 ? wd * 2 + 1 : wd;
    a.c = cv.c;
    a.n = cv.k;
    a.taps = cv.r * cv.r;
    a.upsample = false;
    hip_vae::conv(a, Products::kTf32, st_);
  }
  void norm(const Norm& n, const float* x, std::int64_t pixels, float* y, bool silu) {
    hip_vae::group_norm_stats(x, pixels, n.c, kResnetEps, accum_, stats_, st_);
    hip_vae::group_norm_apply(x, y, pixels, n.c, stats_, w_.f32(n.gamma), w_.f32(n.beta), silu, st_);
  }
  float* resnet(const Resnet& r, float* x, float* a, float* b, int h, int wd) {
    const std::int64_t px = static_cast<std::int64_t>(h) * wd;
    if (r.shortcut.k != 0) {
      conv(r.shortcut, x, h, wd, a);
      norm(r.n1, x, px, x, true);
      conv(r.c1, x, h, wd, b);
      norm(r.n2, b, px, b, true);
      conv(r.c2, b, h, wd, a, a);
      return a;
    }
    norm(r.n1, x, px, a, true);
    conv(r.c1, a, h, wd, b);
    norm(r.n2, b, px, b, true);
    conv(r.c2, b, h, wd, x, x);
    return x;
  }
  // A global single-head attention over [len, 512], with fp32 linears and 3-piece scores/P. It runs once per encode,
  // so the packed buffers are allocated here rather than threaded through the whole level scratch.
  void attention(float* x, int len, float* a) {
    norm(w_.attn_norm, x, len, a, false);
    constexpr int mid = kTailChannels, pieces = 3, round = 0;
    const auto bytes = [](std::size_t n) { return (n + 255) / 256 * 256; };
    DeviceBuffer q(bytes(static_cast<std::size_t>(len) * mid * sizeof(float))),
        k(bytes(static_cast<std::size_t>(len) * mid * sizeof(float))),
        v(bytes(static_cast<std::size_t>(len) * mid * sizeof(float)));
    linear(w_.to_q, a, len, q.as<float>());
    linear(w_.to_k, a, len, k.as<float>());
    linear(w_.to_v, a, len, v.as<float>());
    // The packed operands need the decoder's tile-aligned strides: Q rows to kTileM, K columns and V^T rows to
    // kTileN, and the SDPA length to 16. Using a 16-aligned stride for K reads past the buffer at the last tile.
    const int l_rows = static_cast<int>(hip_vae::round_up(len, hip_vae::kTileM));
    const int l_cols = static_cast<int>(hip_vae::round_up(len, hip_vae::kTileN));
    const int l_k = static_cast<int>(hip_vae::round_up(len, 16));
    const int mid_cols = static_cast<int>(hip_vae::round_up(mid, hip_vae::kTileN));
    const int slab = std::min(l_rows, kAttnSlab);
    DeviceBuffer qp(bytes(static_cast<std::size_t>(pieces) * l_rows * mid * sizeof(std::uint16_t))),
        kp(bytes(static_cast<std::size_t>(pieces) * l_cols * mid * sizeof(std::uint16_t)));
    DeviceBuffer vp(bytes(static_cast<std::size_t>(pieces) * mid_cols * l_k * sizeof(std::uint16_t)));
    DeviceBuffer pp(bytes(static_cast<std::size_t>(pieces) * slab * l_k * sizeof(std::uint16_t)));
    DeviceBuffer scores(bytes(static_cast<std::size_t>(slab) * l_k * sizeof(float)));
    hip_vae::split_pack(q.as<float>(), mid, false, len, mid, qp.as<std::uint16_t>(), l_rows, mid, st_, pieces, 0, round);
    hip_vae::split_pack(k.as<float>(), mid, false, len, mid, kp.as<std::uint16_t>(), l_cols, mid, st_, pieces, 0, round);
    hip_vae::split_pack(v.as<float>(), mid, true, mid, len, vp.as<std::uint16_t>(), mid_cols, l_k, st_, pieces, 0, round);
    const float scale = 1.0f / std::sqrt(static_cast<float>(mid));
    const std::int64_t q_stride = static_cast<std::int64_t>(l_rows) * mid;
    const std::int64_t k_stride = static_cast<std::int64_t>(l_cols) * mid;
    const std::int64_t v_stride = static_cast<std::int64_t>(mid_cols) * l_k;
    const std::int64_t p_stride = static_cast<std::int64_t>(slab) * l_k;
    for (int r0 = 0; r0 < len; r0 += slab) {
      const int rows = std::min(slab, len - r0);
      hip_vae::piece_gemm(qp.as<std::uint16_t>() + static_cast<std::int64_t>(r0) * mid, q_stride, kp.as<std::uint16_t>(),
                          k_stride, mid, scores.as<float>(), l_k, rows, len, st_, pieces, 0, round);
      hip_vae::softmax_pack(scores.as<float>(), l_k, rows, len, scale, pp.as<std::uint16_t>(), p_stride, l_k, st_, pieces,
                            round);
      hip_vae::piece_gemm(pp.as<std::uint16_t>(), p_stride, vp.as<std::uint16_t>(), v_stride, l_k,
                          a + static_cast<std::int64_t>(r0) * mid, mid, rows, mid, st_, pieces, 0, round);
    }
    // The reference writes the attention output (to_out + residual) back into the checkpoint, not the scratch.
    linear(w_.to_out, a, len, x, x);
  }

 private:
  void linear(const Conv& cv, const float* x, int rows, float* out, const float* residual = nullptr) {
    hip_vae::ConvArgs a;
    a.x = x, a.w = w_.u16(cv.w), a.bias = w_.f32(cv.b), a.residual = residual, a.out = out;
    a.ldo = cv.k, a.h = 1, a.w_out = rows, a.c = cv.c, a.n = cv.k, a.taps = 1;
    hip_vae::conv(a, Products::kFp32, st_);
  }
  const VaeEncoder::Weights& w_;
  hipStream_t st_;
  void* accum_;
  float* stats_;
};

// One level: run its two resnets and the stride-2 downsample, returning the output checkpoint in `out`.
void run_level(Run& run, const Resnet resnets[2], const Conv& down, float* in, float* a, float* b, float* padded,
               float* tmp, float* out, int h, int wd, int co, hipStream_t st, int level) {
  float* x = run.resnet(resnets[0], in, a, b, h, wd);
  // The second resnet is in -> out, so its norm1 must write to a different buffer than the residual `x`; `padded`
  // is large enough and is only filled after both resnets.
  x = run.resnet(resnets[1], x, padded, b, h, wd);
  encoder_kernels::pad_right_bottom(x, padded, h, wd, co, st);
  run.conv(down, padded, h / 2, wd / 2, tmp, nullptr, 1);
  encoder_kernels::gather_down(tmp, out, h / 2, wd / 2, co, st);
}

}  // namespace

std::vector<float> VaeEncoder::encode(const std::uint8_t* rgb, int height, int width) {
  if (height <= 0 || width <= 0 || height % 16 != 0 || width % 16 != 0) fail("image size must be a positive multiple of 16");
  if (rgb == nullptr) fail("null image");
  device_.make_current();
  Stream stream;
  const hipStream_t st = stream.get();
  const std::size_t need = static_cast<std::size_t>(workspace_bytes(height, width));
  // The automatic budget already lets hipMalloc use shared system memory when hipMemGetInfo reports little free;
  // an explicit --vram-budget keeps this guard as a hard limit.
  if (!ignore_free_memory_ && device_.free_memory() < need) fail("not enough device memory for the encoder workspace");

  const int lh = height / 16, lw = width / 16;
  std::vector<float> latents(static_cast<std::size_t>(kLatentChannels) * lh * lw);
  const auto aligned = [](std::size_t n) { return (n + 255) / 256 * 256; };

  // Level 0 at full resolution: image, x, a, b, padded input and the full conv output, then C1 at half resolution.
  std::vector<DeviceBuffer> l0(6);
  const std::size_t px0 = static_cast<std::size_t>(height) * width;
  for (int i = 0; i < 4; ++i)
    l0[i] = DeviceBuffer(aligned(px0 * (i == 0 ? 16 : 128) * sizeof(float)));
  l0[4] = DeviceBuffer(aligned(static_cast<std::size_t>(height + 1) * (width + 1) * 128 * sizeof(float)));
  l0[5] = DeviceBuffer(l0[4].bytes());
  DeviceBuffer c1(aligned(static_cast<std::size_t>(height / 2) * (width / 2) * 128 * sizeof(float)));

  std::vector<float> image(px0 * 16, 0.0f);
  for (std::size_t p = 0; p < px0; ++p) {
    image[16 * p] = 2.0f * (static_cast<float>(rgb[3 * p]) / 255.0f) - 1.0f;
    image[16 * p + 1] = 2.0f * (static_cast<float>(rgb[3 * p + 1]) / 255.0f) - 1.0f;
    image[16 * p + 2] = 2.0f * (static_cast<float>(rgb[3 * p + 2]) / 255.0f) - 1.0f;
  }
  l0[0].upload(image.data(), image.size() * sizeof(float));

  DeviceBuffer accum(hip_vae::gn_accum_bytes());
  DeviceBuffer stats(kGroups * 2 * sizeof(float));
  Run run(*weights_, st, accum.data(), stats.as<float>());
  run.conv(weights_->conv_in, l0[0].as<float>(), height, width, l0[1].as<float>());
  // conv_in produced 128 channels in a row stride of 128; the following resnets use x in place.
  float* x0 = l0[1].as<float>();
  x0 = run.resnet(weights_->levels[0][0], x0, l0[2].as<float>(), l0[3].as<float>(), height, width);
  x0 = run.resnet(weights_->levels[0][1], x0, l0[2].as<float>(), l0[3].as<float>(), height, width);
  encoder_kernels::pad_right_bottom(x0, l0[4].as<float>(), height, width, 128, st);
  run.conv(weights_->down[0], l0[4].as<float>(), height / 2, width / 2, l0[5].as<float>(), nullptr, 1);
  encoder_kernels::gather_down(l0[5].as<float>(), c1.as<float>(), height / 2, width / 2, 128, st);

  // Level 1: C1 [h/2, w/2, 128] -> C2 [h/4, w/4, 256].
  const int h1 = height / 2, w1 = width / 2, px1 = h1 * w1;
  std::vector<DeviceBuffer> l1(4);
  for (int i = 0; i < 2; ++i) l1[i] = DeviceBuffer(aligned(static_cast<std::size_t>(px1) * 256 * sizeof(float)));
  l1[2] = DeviceBuffer(aligned(static_cast<std::size_t>(h1 + 1) * (w1 + 1) * 256 * sizeof(float)));
  l1[3] = DeviceBuffer(l1[2].bytes());
  DeviceBuffer tmp1(l1[3].bytes());
  DeviceBuffer c2(aligned(static_cast<std::size_t>(height / 4) * (width / 4) * 256 * sizeof(float)));
  run_level(run, weights_->levels[1], weights_->down[1], c1.as<float>(), l1[0].as<float>(), l1[1].as<float>(),
            l1[2].as<float>(), tmp1.as<float>(), c2.as<float>(), h1, w1, 256, st, 1);

  // Level 2: C2 -> C3 [h/8, w/8, 512].
  const int h2 = height / 4, w2 = width / 4, px2 = h2 * w2;
  std::vector<DeviceBuffer> l2(4);
  for (int i = 0; i < 2; ++i) l2[i] = DeviceBuffer(aligned(static_cast<std::size_t>(px2) * 512 * sizeof(float)));
  l2[2] = DeviceBuffer(aligned(static_cast<std::size_t>(h2 + 1) * (w2 + 1) * 512 * sizeof(float)));
  l2[3] = DeviceBuffer(l2[2].bytes());
  DeviceBuffer tmp2(l2[3].bytes());
  DeviceBuffer c3(aligned(static_cast<std::size_t>(height / 8) * (width / 8) * 512 * sizeof(float)));
  run_level(run, weights_->levels[2], weights_->down[2], c2.as<float>(), l2[0].as<float>(), l2[1].as<float>(),
            l2[2].as<float>(), tmp2.as<float>(), c3.as<float>(), h2, w2, 512, st, 2);

  // Tail: 4 resnets and the global attention at H/8 x W/8.
  const int ht = height / 8, wt = width / 8, len = ht * wt;
  DeviceBuffer a(aligned(static_cast<std::size_t>(len) * 512 * sizeof(float)));
  DeviceBuffer b(a.bytes());
  float* x = c3.as<float>();
  for (int i = 0; i < 4; ++i) {
    if (i == 2)
      run.attention(x, len, a.as<float>());
    else
      x = run.resnet(weights_->tail[i], x, a.as<float>(), b.as<float>(), ht, wt);
  }

  // conv_norm_out + SiLU, conv_out 512 -> 64, quant_conv 64 -> 64, then the posterior mode -> normalized latents.
  run.norm(weights_->norm_out, x, len, x, true);
  DeviceBuffer co(aligned(static_cast<std::size_t>(len) * 64 * sizeof(float)));
  DeviceBuffer moments(co.bytes());
  run.conv(weights_->conv_out, x, ht, wt, co.as<float>());
  run.conv(weights_->quant_conv, co.as<float>(), ht, wt, moments.as<float>());
  DeviceBuffer lat_dev(aligned(latents.size() * sizeof(float)));
  encoder_kernels::latent_out(moments.as<float>(), weights_->f32(weights_->bn_mean), weights_->f32(weights_->bn_var), kBnEps,
                              lat_dev.as<float>(), ht, wt, st);
  check(hipMemcpyAsync(latents.data(), lat_dev.data(), latents.size() * sizeof(float), hipMemcpyDeviceToHost, st),
        "hipMemcpyAsync latents");
  stream.synchronize();
  return latents;
}

}  // namespace mi::hip
