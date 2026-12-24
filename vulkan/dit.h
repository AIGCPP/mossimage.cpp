// The MOSS-Image DiT (MOSSImageTransformer, transformer/pipeline_moss_image.py) on the Vulkan block kernels, supporting
// both BF16 diffusers/single-file checkpoints (~9.5 GiB) and INT8 ConvRot checkpoints (~4.8 GiB), with optional
// load-time host LoRA merging and cached B row-scale exponents on coop-f16:
//   - encode_text(): the text refiner (text_embedder: a linear, then 2 un-modulated blocks), once per prompt.
//   - forward(): one sampling step for several rows (cond, uncond, ...). The time embedding and the shared modulation run
//     once; the rows' joint sequences [video_r | text_r] are concatenated, so each linear runs once over all rows and
//     attention is one varlen call per run of rows. A block that some rows skip runs on the other rows' token ranges only.
// Each op follows the reference's order and bf16/fp32 rounding, as the engine's CUDA forward (src/models/moss_dit).
// Work is submitted op by op, and an op over many tokens in parts (DitOptions::submit_gflop).
#pragma once

#include <bitset>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "block.h"
#include "runtime.h"

namespace mi::vk {

inline constexpr int kDiTLayers = 42;
inline constexpr int kDiTTextDim = 4096;
inline constexpr int kDiTFreqDim = 256;
inline constexpr int kDiTLatentChannels = 128;

using SkipSet = std::bitset<kDiTLayers>;

struct DitOptions {
  // Device memory the weights may take; 0: every block resident. Blocks past the budget stay in host memory (mapped,
  // host-coherent) and are copied into one device slot right before they run, so a device with too little memory for
  // all weights still runs the DiT, at the cost of moving those blocks over the bus every step.
  std::uint64_t device_budget = 0;
  // Estimated work per submit, in GFLOP; 0 picks the path's default (200 cooperative matrix, 20 plain). A block op
  // larger than that runs in token ranges (attention in query ranges), each its own submit, so no submit runs long
  // enough to trip a display driver's watchdog (Windows' TDR, 2 s by default) on a slow device.
  double submit_gflop = 0;
  // Optional load-time host LoRA merge callbacks (invoked with canonical diffusers module names before upload/B-scale).
  std::function<void(const std::string& module, std::uint16_t* w, std::int64_t n, std::int64_t k, std::uint16_t* bias)>
      merge_bf16;
  std::function<void(const std::string& module, std::int8_t* q, float* scale, std::int64_t n, std::int64_t k, int group)>
      merge_int8;
};

class Dit {
 public:
  // transformer_path: the model's transformer/ directory (sharded BF16) or a single .safetensors file (BF16 or INT8
  // ConvRot).
  Dit(Device& device, const BlockKernels& kernels, const std::filesystem::path& transformer_path,
      const DitOptions& options = {});
  ~Dit();
  Dit(const Dit&) = delete;
  Dit& operator=(const Dit&) = delete;

  std::uint64_t weight_bytes() const { return weight_bytes_; }  // device memory, the streaming slots included
  std::uint64_t host_weight_bytes() const { return host_weight_bytes_; }
  int resident_blocks() const { return resident_blocks_; }
  bool quantized() const { return quantized_; }
  int int8_blocks() const { return int8_blocks_; }
  // Device memory of the weights with every block streamed: the global tensors, the text refiner and the two block slots.
  static std::uint64_t minimum_weight_bytes(bool quantized = false);
  // Device memory of the activations of one forward() over `tokens` joint tokens and an h x w latent grid.
  static std::uint64_t activation_bytes(std::uint64_t tokens, std::uint64_t hw, bool quantized = false);

  // The text refiner on one prompt's text-encoder output, bf16 bits [length, 4096]: device bf16 [length, 3072].
  std::unique_ptr<Buffer> encode_text(const std::vector<std::uint16_t>& embeds, std::uint32_t length);

  struct Row {
    const Buffer* text = nullptr;  // from encode_text()
    std::uint32_t length = 0;
    SkipSet skip;
  };
  // One step: latents f32 [128, height, width] (the sampler's), timestep as the scheduler passes it. Returns each row's
  // prediction, f32 [128, height, width].
  std::vector<std::vector<float>> forward(const std::vector<float>& latents, std::uint32_t height, std::uint32_t width,
                                          float timestep, const std::vector<Row>& rows);

  // Milliseconds of the last forward(), summed per op kind over its blocks (block_op_name order), then the rest (which
  // includes last_copy_ms(), the time spent issuing streamed blocks' copies; they then run alongside the compute).
  const std::vector<double>& last_op_ms() const { return op_ms_; }
  double last_copy_ms() const { return last_copy_ms_; }

 private:
  Buffer& scratch(std::unique_ptr<Buffer>& slot, VkDeviceSize bytes);
  void run_block_op(int op, const BlockWeights& w, const BlockBuffers& b);
  void time_modulation(float timestep);

  Device& device_;
  const BlockKernels& kernels_;
  std::uint64_t weight_bytes_ = 0, host_weight_bytes_ = 0;
  int resident_blocks_ = 0;
  bool quantized_ = false;
  int int8_blocks_ = 0;
  double max_gflop_ = 0;
  std::vector<const Buffer*> host_blocks_;  // per block: its host copy when streamed, else null
  // Streamed blocks alternate between two device slots: block k's copy runs on the transfer queue while block k - 1
  // computes.
  struct Slot {
    int layer = -1;            // the block the slot holds or is receiving
    std::uint64_t ticket = 0;  // its copy, until retired
    bool gpu_waited = false;   // a run has waited for that copy on the device
  };
  std::unique_ptr<Buffer> slots_[2];
  Slot slot_state_[2];
  std::vector<int> slot_of_;  // per block: its slot when streamed, else -1
  void issue_copy(int layer);
  int next_streamed(int layer) const;
  double last_copy_ms_ = 0.0;
  std::vector<std::unique_ptr<Buffer>> owned_;
  std::unique_ptr<Buffer> b_exp_buf_;  // coop-f16: precomputed per-row exponents of every BF16 weight matrix
  std::vector<BlockWeights> blocks_;
  struct Globals {
    VkDeviceAddress video_w, video_b, time0_w, time0_b, time2_w, time2_b, mod_w, mod_b, head_w, head_b, final_norm,
        final_w, text_w, text_b;
    VkDeviceAddress video_exp = 0, time0_exp = 0, time2_exp = 0, mod_exp = 0, head_exp = 0, final_exp = 0, text_exp = 0;
  } g_{};
  struct TextWeights {
    VkDeviceAddress norm1, norm2, q_norm, k_norm, qkv_w, qkv_b, proj_w, proj_b, up_w, up_b, gate_w, gate_b, down_w,
        down_b;
    VkDeviceAddress qkv_exp = 0, proj_exp = 0, up_exp = 0, gate_exp = 0, down_exp = 0;
  };
  std::vector<TextWeights> text_blocks_;

  std::unique_ptr<Buffer> x_, y_, qkv_, attn_, ffn_, rope_, tokens_, proj_, up_, gate_, embeds_;
  std::unique_ptr<Buffer> q_act_, q_scale_;  // INT8 blocks only
  std::unique_ptr<Buffer> mod_, head_, t_in_, hidden_, time_;
  std::vector<double> op_ms_;
};

// The RoPE table rows of one joint sequence (P:178-185), bf16 bits [height * width + text_length, 128]: sin of the 64
// phases, then their cos. height = width = 0 gives the text rows alone.
std::vector<std::uint16_t> rope_table(std::uint32_t height, std::uint32_t width, std::uint32_t text_length);

}  // namespace mi::vk
