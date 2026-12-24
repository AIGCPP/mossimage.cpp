// Standalone host-side LoRA stack and weight merger for the Vulkan backend (zero CUDA dependencies):
// supports PEFT / diffusers / kohya low-rank LoRA, LyCORIS LoHa & LoKr, full weight/bias deltas, and fused-QKV
// adapters, merging into both BF16 weights and INT8 ConvRot weights at DiT load time.
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace mi::vk {

struct LoraSpec {
  std::filesystem::path path;
  float strength = 1.0f;
};

class LoraMerger {
 public:
  explicit LoraMerger(const std::vector<LoraSpec>& specs);
  ~LoraMerger();
  LoraMerger(const LoraMerger&) = delete;
  LoraMerger& operator=(const LoraMerger&) = delete;

  int matched_adapters() const;
  const std::vector<std::string>& warnings() const;

  // Merges any matching adapters for canonical diffusers `module` name in place.
  void merge_bf16(const std::string& module, std::uint16_t* w, std::int64_t n, std::int64_t k,
                  std::uint16_t* bias) const;
  void merge_int8(const std::string& module, std::int8_t* q, float* scale, std::int64_t n, std::int64_t k,
                  int group) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mi::vk
