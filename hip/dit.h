// The MOSS-Image DiT (MOSSImageTransformer, transformer/pipeline_moss_image.py) on the HIP kernels, weights in bf16:
//   - encode_text(): the text refiner (text_embedder: a linear, then 2 un-modulated blocks), once per prompt.
//   - forward(): one sampling step for several rows (cond, uncond, ...). The time embedding and the shared modulation run
//     once; the rows' joint sequences [video_r | text_r] are concatenated, so each linear runs once over all rows and
//     attention is one varlen call per run of rows. A block that some rows skip runs on the other rows' token ranges only.
// Each op follows the reference's order and bf16/fp32 rounding, as the engine's CUDA forward (src/models/moss_dit).
// bf16 blocks run hip_block's packed path (weights packed on the host at load into pack_fragments' layout); INT8 ConvRot
// blocks run int8_block's path instead. Blocks past the device budget are copied into one of two device slots on a copy
// stream while the block before them runs: INT8 blocks stream from the file through a small pinned ring, bf16 blocks
// stay in pinned host memory.
#pragma once

#include <bitset>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <unordered_map>
#include <vector>

#include "hip_block.h"
#include "int8_block.h"
#include "lora.h"
#include "runtime.h"
#include "safetensors.h"

namespace mi::hip {

// File-backed INT8 block streaming: eight 16 MiB pinned slots, read from the safetensors file on demand, replace a full
// pinned copy of every non-resident block (several GiB at a small device budget). Eight slots cover a block's seven
// chunks, so a slot's next use is in the following block, hiding the host wait behind that block's compute.
inline constexpr std::size_t kFileRingSlots = 8;
inline constexpr std::size_t kFileChunkBytes = 16u << 20;
inline constexpr std::uint64_t kFileRingBytes = kFileRingSlots * kFileChunkBytes;

inline constexpr int kDiTLayers = 42;
inline constexpr int kDiTDim = hip_block::kDim;
inline constexpr int kDiTHeads = hip_block::kHeads;
inline constexpr int kDiTHeadDim = hip_block::kHeadDim;
inline constexpr int kDiTFfnDim = hip_block::kFfnDim;
inline constexpr int kDiTTextDim = 4096;
inline constexpr int kDiTFreqDim = 256;
inline constexpr int kDiTLatentChannels = 128;

using SkipSet = std::bitset<kDiTLayers>;

struct TimeEmbedding;

struct DitOptions {
  // Device memory the weights may take, in bytes; 0: every block resident. Blocks past it are copied into a device slot
  // before they run (two slots, counted in the budget), every step: INT8 from the file ring, bf16 from pinned host copies.
  std::uint64_t device_budget = 0;
  // Time each op of every forward with events on the stream (last_op_ms()).
  bool time_ops = false;
  // Optional runtime LoRA stack, applied as a bf16 side branch to the block GEMMs. The object must outlive the Dit.
  const Lora* lora = nullptr;
  // First-Block Cache: skip blocks 1..N when block 0's residual barely changed. 0 disables it (the default).
  float step_cache_threshold = 0.0f;
  // Optional replacement step embedder from a distill bundle, computed in fp32. The object must outlive the Dit.
  const TimeEmbedding* time_embedding = nullptr;
};

class Dit {
 public:
  // transformer_dir: the model's transformer/ directory (the sharded safetensors and their index).
  Dit(Device& device, const std::filesystem::path& transformer_dir, const DitOptions& options = {});
  ~Dit();
  Dit(const Dit&) = delete;
  Dit& operator=(const Dit&) = delete;

  std::uint64_t weight_bytes() const { return weight_bytes_; }  // device memory, the streaming slots included
  std::uint64_t host_weight_bytes() const { return host_weight_bytes_; }
  int resident_blocks() const { return resident_blocks_; }
  // Device memory of one block's packed weights, resident or in a streaming slot (the pinned host memory of a streamed
  // one is the same).
  static std::uint64_t block_bytes();
  // Device memory of one INT8 ConvRot block's packed weights, about half a bf16 block.
  static std::uint64_t int8_block_bytes();
  // The least device memory the weights take under a budget: the globals and the text refiner, and the two slots.
  static std::uint64_t minimum_weight_bytes();
  // The blocks a DitOptions::device_budget keeps on the device, as the constructor chooses them (0: all 42).
  // Pass the file's real block size: budgeting INT8 models with the bf16 size needlessly streams most blocks.
  static int resident_blocks_for(std::uint64_t device_budget, std::uint64_t block_bytes);
  // Device memory of forward()'s activations over `tokens` joint tokens of `rows` rows on an h x w = hw latent grid.
  static std::uint64_t activation_bytes(std::uint64_t tokens, std::uint64_t rows, std::uint64_t hw,
                                        bool int8 = false, bool lora = false, int lora_rank = 0);
  // Whether any block was loaded as INT8: the caller must plan scratch from this, not from the requested tier.
  bool uses_int8() const {
    for (bool v : is_int8_)
      if (v) return true;
    return false;
  }

  // The text refiner on one prompt's text-encoder output, bf16 bits [length, 4096]: device bf16 [length, 3072].
  DeviceBuffer encode_text(const std::vector<std::uint16_t>& embeds, std::uint32_t length);

  struct Row {
    const DeviceBuffer* text = nullptr;  // from encode_text()
    std::uint32_t length = 0;
    SkipSet skip;
  };
  // One step: latents f32 [128, height, width] (the sampler's), timestep as the scheduler passes it. Returns each row's
  // prediction, f32 [128, height, width].
  std::vector<std::vector<float>> forward(const std::vector<float>& latents, std::uint32_t height, std::uint32_t width,
                                          float timestep, const std::vector<Row>& rows);
  // The same step with the sampler's latents already on the device. Returns the bf16 head projection bits
  // [rows, height * width, 128] in the DiT's scratch; the caller runs cfg_velocity_euler on it before the next step.
  const DeviceBuffer& forward(const DeviceBuffer& latents, std::uint32_t height, std::uint32_t width, float timestep,
                              const std::vector<Row>& rows);
  // CFG + Euler on the DiT's stream, immediately after forward()'s bf16 head output.
  void apply_sampler(DeviceBuffer& latents, const DeviceBuffer& pred, std::uint32_t height, std::uint32_t width,
                     float cfg, float h, bool use_cfg);

  // Prepares a resident Dit for a new, independent generation. Waits for the previous run's copies, invalidates the
  // First-Block Cache (its identity check compares text-buffer pointers, which the allocator can reuse), and resets
  // the streaming ring/slot rotation. The timestep cache and the per-shape rope tables are deterministic and stay.
  void begin_run(bool drain = true);
  // Changes the First-Block Cache threshold on a resident Dit without reloading its weights. Invalidates the cache.
  void set_step_cache_threshold(float threshold) {
    options_.step_cache_threshold = threshold;
    cache_valid_ = false;
  }

  // With DitOptions::time_ops, the last forward()'s device milliseconds per op kind summed over its blocks
  // (hip_block::block_op_name order), then the time the stream waited for streamed blocks' copies, then the rest (time
  // embedding, embedders, head). Empty otherwise.
  const std::vector<double>& last_op_ms() const { return op_ms_; }
  hipStream_t stream() const { return stream_.get(); }

 private:
  struct Globals {
    const std::uint16_t *video_w, *video_b, *time0_w, *time0_b, *time2_w, *time2_b, *mod_w, *mod_b, *head_w, *head_b,
        *final_norm, *final_w, *text_w, *text_b;
  };
  struct TextBlock {
    const std::uint16_t *norm1, *norm2, *q_norm, *k_norm, *qkv_w, *qkv_b, *proj_w, *proj_b, *up_gate_w, *up_gate_b,
        *down_w, *down_b;
  };
  struct BlockRead {
    std::string name;
    std::uint64_t rel, bytes;  // byte range of the block's packed layout filled by this tensor
  };
  void stream_block_from_file(int layer, int slot, hipStream_t copy_stream);
  DeviceBuffer& scratch(DeviceBuffer& b, std::size_t bytes);
  const DeviceBuffer& forward_impl(const float* host_latents, const DeviceBuffer* dev_latents, std::uint32_t height,
                                   std::uint32_t width, float timestep, const std::vector<Row>& rows);
  // Set at the start of an operation; scratch() then syncs at most once, just before its first reallocation.
  bool scratch_sync_pending_ = true;
  void stage_time(float timestep);  // the time sinusoid to the device, the time scratch sized
  void time_modulation();            // the time MLP and both modulations, on the stream
  // Pinned staging for the small per-step host uploads. The H2D copy runs on stream_, ahead of the kernels that read
  // it; the event guards the host write against a copy from the same slot still in flight.
  struct UploadStage {
    HostBuffer buf;
    std::unique_ptr<Event> done;
  };
  void stage_upload(DeviceBuffer& dst, UploadStage& stage, const void* src, std::size_t bytes);
  void mark(int what);  // time_ops: an event on the stream, its interval since the last one counted as `what`
  // Computes a LoRA branch's delta t = bf16(x · Aᵀ), delta = bf16(t · Bᵀ) into scratch. The caller fuses delta into the
  // base GEMM's fp32 accumulator before its bf16 rounding (as the CUDA side branch does). Returns the delta pointer.
  const bf16* compute_lora_delta(const LoraBranch& branch, const bf16* x, int k, int n, int m, hipStream_t stream);

  Device& device_;
  DitOptions options_;
  Stream stream_, copy_stream_;
  std::uint64_t weight_bytes_ = 0, host_weight_bytes_ = 0;
  int resident_blocks_ = 0;
  std::vector<DeviceBuffer> owned_;     // globals, text blocks, resident blocks
  std::vector<HostBuffer> host_blocks_;  // bf16 streamed blocks' packed weights, else empty
  std::unique_ptr<st::Index> file_index_;  // kept alive for file-backed INT8 block streaming
  std::vector<std::vector<BlockRead>> block_reads_;  // piece map of each file-backed INT8 block
  HostBuffer file_ring_[kFileRingSlots];
  std::unique_ptr<Event> ring_free_[kFileRingSlots];
  int next_ring_ = 0;
  std::vector<int> slot_of_;            // per block: its device slot when streamed, else -1
  DeviceBuffer slots_[2];
  std::unique_ptr<Event> slot_free_[2], copy_done_[2];
  std::vector<hip_block::BlockWeights> blocks_;
  std::vector<Int8BlockWeights> int8_blocks_;  // the INT8 ConvRot blocks (the high tier); parallel to blocks_
  std::vector<bool> is_int8_;                  // block l is the INT8 path when set
  Globals g_{};
  std::vector<TextBlock> text_blocks_;

  DeviceBuffer x_, y_, qkv_, attn_, ffn_, rope_, tokens_, proj_, up_gate_, embeds_, pack_, pack_attn_, cu_;
  UploadStage time_stage_, te_time_stage_, cu_stage_;
  // Timestep-invariant shape data: the varlen offsets and rope tables depend only on the latent grid and the rows'
  // lengths and skip sets, so each distinct shape is built and uploaded once and reused by later steps.
  struct ShapeData {
    std::uint32_t height = 0, width = 0;
    std::vector<std::uint32_t> length;
    std::vector<SkipSet> skip;
    DeviceBuffer cu, rope;
  };
  std::vector<ShapeData> shape_data_;
  DeviceBuffer mod_, head_, t_in_, hidden_, time_;
  DeviceBuffer te_time_, te_bias_;  // replacement embedder's fp32 time vector and the 8 kDim modulation biases
  std::unordered_map<std::uint32_t, std::vector<float>> te_cache_;  // fp32 time vectors, keyed by timestep bits
  bool te_active_ = false;
  DeviceBuffer i8_y_, i8_ffn_, i8_scale_, i8_ug_;  // the INT8 block's scratch
  DeviceBuffer i8_q_, i8_k_, i8_v_, i8_q_scale_, i8_k_scale_, i8_v_scale_, i8_part_, i8_v_fp16_;
  DeviceBuffer lora_t32_, lora_delta_;  // the LoRA side branch: x · Aᵀ and (x · Aᵀ) · Bᵀ

  // First-Block Cache (opt-in): video-token snapshots and residuals, one entry per row of the last full forward.
  DeviceBuffer cache_x0_, cache_x1_, cache_r0_, cache_r0_prev_, cache_R_, cache_diff_, cache_sums_;
  std::vector<const DeviceBuffer*> cache_text_;
  std::vector<SkipSet> cache_skip_;
  std::vector<std::uint32_t> cache_length_;
  std::uint64_t cache_hw_ = 0;  // latent grid of the forward that produced the cached tail
  bool cache_valid_ = false;

  std::vector<std::unique_ptr<Event>> events_;  // time_ops
  std::vector<int> event_what_;
  std::size_t events_used_ = 0;
  std::vector<double> op_ms_;
  bool print_ops_ = false;  // MI_HIP_OP_TIME at construction; programmatic time_ops can be quiet
};

}  // namespace mi::hip
