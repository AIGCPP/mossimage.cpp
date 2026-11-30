// Process-local cache of text-encoder outputs, for the CLI's --then-prompt follow-ups. The CUDA backend keeps an LRU
// of bf16 embeddings keyed by the encoder's identity and the exact token ids, with optional disk spill. This is the
// in-process part: a follow-up that reuses a sequence (typically the unchanged negative prompt) skips that encode,
// and a request whose every sequence hits skips the text encoder's load as well. Cross-process reuse needs a session
// abstraction the standalone HIP CLI does not have.
#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

namespace mi::hip {

// Key of one sequence: a caller-supplied model/numerics prefix followed by the exact token ids in binary. The prefix's
// length is written first so two different prefixes can never produce the same bytes for the same ids.
inline std::string embedding_key(const std::string& prefix, const std::vector<std::int32_t>& ids) {
  std::string key = std::to_string(prefix.size()) + ":" + prefix;
  if (!ids.empty()) key.append(reinterpret_cast<const char*>(ids.data()), ids.size() * sizeof(std::int32_t));
  return key;
}

class EmbeddingCache {
 public:
  explicit EmbeddingCache(std::size_t max_bytes = std::size_t{1} << 30) : max_bytes_(max_bytes) {}

  EmbeddingCache(const EmbeddingCache&) = delete;
  EmbeddingCache& operator=(const EmbeddingCache&) = delete;

  // Copies the cached embedding into `out` on a hit; leaves it untouched on a miss. Hits become most recently used.
  bool find(const std::string& key, std::vector<std::uint16_t>& out) {
    const auto it = map_.find(key);
    if (it == map_.end()) return false;
    lru_.splice(lru_.begin(), lru_, it->second);
    out = it->second->value;
    return true;
  }

  // Stores or replaces an entry, then evicts least-recently-used entries down to the byte cap.
  void insert(const std::string& key, const std::vector<std::uint16_t>& value) {
    const std::size_t bytes = value.size() * sizeof(std::uint16_t);
    const auto it = map_.find(key);
    if (it != map_.end()) {
      bytes_ = bytes_ - it->second->bytes + bytes;
      it->second->value = value;
      it->second->bytes = bytes;
      lru_.splice(lru_.begin(), lru_, it->second);
    } else {
      lru_.push_front(Entry{key, value, bytes});
      map_[key] = lru_.begin();
      bytes_ += bytes;
    }
    while (bytes_ > max_bytes_ && !lru_.empty()) {
      const Entry& last = lru_.back();
      bytes_ -= last.bytes;
      map_.erase(last.key);
      lru_.pop_back();
    }
  }


 private:
  struct Entry {
    std::string key;
    std::vector<std::uint16_t> value;  // bf16 bits, [tokens, kDiTTextDim]
    std::size_t bytes = 0;
  };

  std::list<Entry> lru_;  // most recently used first
  std::unordered_map<std::string, std::list<Entry>::iterator> map_;
  std::size_t max_bytes_ = 0, bytes_ = 0;
};

}  // namespace mi::hip
