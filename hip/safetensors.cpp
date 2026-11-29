#include "safetensors.h"

#include <fcntl.h>

#include <cstdlib>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX  // std::numeric_limits<...>::max() below must not become a macro call
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace mi::hip::st {
namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("safetensors: " + what); }

// ComfyUI checkpoints name the DiT tensors `model.diffusion_model.<name>` (or `diffusion_model.<name>`). The engine
// looks them up by the official unprefixed names, so strip that prefix on the way into Index, as the CUDA backend's
// quantizer does. Only Index is used for DiT files; File keeps the names as stored for the other components.
std::string dit_name(std::string_view name) {
  for (std::string_view p : {"model.diffusion_model.", "diffusion_model."}) {
    if (name.starts_with(p)) return std::string(name.substr(p.size()));
  }
  return std::string(name);
}

// The JSON subset safetensors headers and index files use: objects, arrays, strings, numbers, true/false/null.
struct Json {
  enum class Kind { kNull, kBool, kNumber, kString, kArray, kObject } kind = Kind::kNull;
  double number = 0;
  std::int64_t integer = 0;  // exact for integral numbers
  std::string text;
  std::vector<Json> items;
  // An object's members in order: keys[i] names values[i]. Two vectors, as a pair holding Json needs Json complete.
  std::vector<std::string> keys;
  std::vector<Json> values;

  const Json* find(const std::string& key) const {
    for (std::size_t i = 0; i < keys.size(); ++i) {
      if (keys[i] == key) return &values[i];
    }
    return nullptr;
  }
};

class Parser {
 public:
  explicit Parser(const std::string& s) : s_(s) {}

  Json parse_document() {
    Json v = value();
    skip();
    if (i_ != s_.size()) fail("trailing bytes after the JSON value");
    return v;
  }

 private:
  void skip() {
    while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) ++i_;
  }
  char peek() {
    skip();
    if (i_ >= s_.size()) fail("unexpected end of JSON");
    return s_[i_];
  }
  void expect(char c) {
    if (peek() != c) fail(std::string("expected '") + c + "' in JSON");
    ++i_;
  }

  Json value() {
    const char c = peek();
    if (c == '{') return object();
    if (c == '[') return array();
    if (c == '"') {
      Json v;
      v.kind = Json::Kind::kString;
      v.text = string();
      return v;
    }
    if (s_.compare(i_, 4, "true") == 0 || s_.compare(i_, 5, "false") == 0) {
      Json v;
      v.kind = Json::Kind::kBool;
      v.integer = s_[i_] == 't';
      i_ += s_[i_] == 't' ? 4 : 5;
      return v;
    }
    if (s_.compare(i_, 4, "null") == 0) {
      i_ += 4;
      return {};
    }
    return number();
  }

  Json object() {
    Json v;
    v.kind = Json::Kind::kObject;
    expect('{');
    if (peek() == '}') {
      ++i_;
      return v;
    }
    for (;;) {
      std::string key = (peek(), string());
      expect(':');
      v.keys.push_back(std::move(key));
      v.values.push_back(value());
      if (peek() == ',') {
        ++i_;
        continue;
      }
      expect('}');
      return v;
    }
  }

  Json array() {
    Json v;
    v.kind = Json::Kind::kArray;
    expect('[');
    if (peek() == ']') {
      ++i_;
      return v;
    }
    for (;;) {
      v.items.push_back(value());
      if (peek() == ',') {
        ++i_;
        continue;
      }
      expect(']');
      return v;
    }
  }

  std::string string() {
    expect('"');
    std::string out;
    while (i_ < s_.size() && s_[i_] != '"') {
      char c = s_[i_++];
      if (c == '\\') {
        if (i_ >= s_.size()) break;
        const char e = s_[i_++];
        switch (e) {
          case 'n':
            c = '\n';
            break;
          case 't':
            c = '\t';
            break;
          case 'r':
            c = '\r';
            break;
          case 'b':
            c = '\b';
            break;
          case 'f':
            c = '\f';
            break;
          case 'u': {
            // Names here are ASCII; other code points are kept as UTF-8 of the BMP value.
            if (i_ + 4 > s_.size()) fail("bad \\u escape");
            const unsigned cp = static_cast<unsigned>(std::stoul(s_.substr(i_, 4), nullptr, 16));
            i_ += 4;
            if (cp < 0x80) {
              out += static_cast<char>(cp);
            } else if (cp < 0x800) {
              out += static_cast<char>(0xC0 | (cp >> 6));
              out += static_cast<char>(0x80 | (cp & 0x3F));
            } else {
              out += static_cast<char>(0xE0 | (cp >> 12));
              out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
              out += static_cast<char>(0x80 | (cp & 0x3F));
            }
            continue;
          }
          default:
            c = e;
            break;
        }
      }
      out += c;
    }
    if (i_ >= s_.size()) fail("unterminated JSON string");
    ++i_;
    return out;
  }

  Json number() {
    const std::size_t start = i_;
    bool integral = true;
    while (i_ < s_.size() && (std::strchr("+-0123456789.eE", s_[i_]) != nullptr)) {
      if (s_[i_] == '.' || s_[i_] == 'e' || s_[i_] == 'E') integral = false;
      ++i_;
    }
    if (start == i_) fail("unexpected character in JSON");
    Json v;
    v.kind = Json::Kind::kNumber;
    const std::string text = s_.substr(start, i_ - start);
    v.number = std::stod(text);
    v.integer = integral ? std::stoll(text) : static_cast<std::int64_t>(v.number);
    return v;
  }

  const std::string& s_;
  std::size_t i_ = 0;
};

std::uint64_t dtype_bytes(const std::string& dtype) {
  if (dtype == "BF16" || dtype == "F16" || dtype == "I16" || dtype == "U16") return 2;
  if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
  if (dtype == "F64" || dtype == "I64" || dtype == "U64") return 8;
  if (dtype == "I8" || dtype == "U8" || dtype == "BOOL" || dtype == "F8_E4M3" || dtype == "F8_E5M2") return 1;
  return 0;
}

std::string utf8(const std::filesystem::path& p) {
  const std::u8string u = p.u8string();
  return std::string(u.begin(), u.end());
}

#ifdef _WIN32
// CreateFileW with FILE_FLAG_OVERLAPPED: each call carries its own offset and event, so the reader threads in the text
// encoder and LoRA loader can keep several reads in flight on one handle instead of serializing on a file position.
void read_at(HANDLE h, void* dst, std::uint64_t offset, std::uint64_t bytes, const std::string& path, bool direct,
             HANDLE fallback, std::uint64_t file_size, std::uint32_t sector) {
  // One event per reader thread, not per read: the TE and LoRA readers issue many small reads and creating a kernel
  // handle for each one costs more than the overlap saves on a warm cache.
  struct ThreadEvent {
    HANDLE e = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
    ~ThreadEvent() {
      if (e != nullptr) ::CloseHandle(e);
    }
  };
  static thread_local ThreadEvent ev;
  if (ev.e == nullptr) fail("CreateEvent failed for " + path);

  const std::uint64_t first = offset / sector * sector;
  const bool partial_tail = file_size != 0 &&
                            first + (offset - first + bytes + sector - 1) / sector * sector > file_size;
  std::vector<char> scratch;
  for (int attempt = 0; attempt < 2; ++attempt) {
    // The last sector is usually partial, and a filesystem may reject unbuffered I/O at read time even though the
    // handle opened; both fall back once to the buffered handle instead of failing the load.
    const bool use_direct = direct && attempt == 0 && !partial_tail;
    HANDLE use_h = use_direct ? h : (fallback != nullptr ? fallback : h);
    std::uint64_t aligned_offset = offset, aligned_bytes = bytes, delta = 0;
    char* aligned = nullptr;
    if (use_direct) {
      aligned_offset = first;
      delta = offset - aligned_offset;
      aligned_bytes = (delta + bytes + sector - 1) / sector * sector;
      scratch.resize(static_cast<std::size_t>(aligned_bytes + sector));
      const auto addr = reinterpret_cast<std::uintptr_t>(scratch.data());
      aligned = scratch.data() + static_cast<std::size_t>((sector - addr % sector) % sector);
    }
    char* out = use_direct ? aligned : static_cast<char*>(dst);
    std::uint64_t at = aligned_offset, left = aligned_bytes;
    bool ok = true;
    while (left > 0) {
      const DWORD want = static_cast<DWORD>(left < (std::uint64_t{1} << 30) ? left : (std::uint64_t{1} << 30));
      OVERLAPPED ov{};
      ov.Offset = static_cast<DWORD>(at & 0xFFFFFFFFu);
      ov.OffsetHigh = static_cast<DWORD>(at >> 32);
      ov.hEvent = ev.e;
      ::ResetEvent(ev.e);
      // An overlapped ReadFile may complete synchronously (TRUE with the byte count in lpNumberOfBytesRead); only the
      // pending path needs GetOverlappedResult. Passing nullptr for the count used to turn that into a failure.
      DWORD got = 0;
      BOOL done = ::ReadFile(use_h, out, want, &got, &ov);
      if (!done && ::GetLastError() == ERROR_IO_PENDING) done = ::GetOverlappedResult(use_h, &ov, &got, TRUE);
      if (!done || got == 0) {
        ok = false;
        break;
      }
      out += got;
      at += got;
      left -= got;
    }
    if (ok) {
      if (use_direct) std::memcpy(dst, aligned + delta, static_cast<std::size_t>(bytes));
      return;
    }
    if (!use_direct || attempt == 1) fail("read failed or hit the end of " + path);
  }
}

void close_handle(HANDLE h) {
  if (h != nullptr && h != INVALID_HANDLE_VALUE) ::CloseHandle(h);
}
#else
void read_at(int fd, void* dst, std::uint64_t offset, std::uint64_t bytes, const std::string& path) {
  auto* out = static_cast<char*>(dst);
  while (bytes > 0) {
    const std::uint64_t want = bytes < (std::uint64_t{1} << 30) ? bytes : (std::uint64_t{1} << 30);
    const ssize_t got = ::pread(fd, out, static_cast<std::size_t>(want), static_cast<off_t>(offset));
    if (got <= 0) fail("read failed or hit the end of " + path);
    out += got;
    offset += static_cast<std::uint64_t>(got);
    bytes -= static_cast<std::uint64_t>(got);
  }
}

void close_fd(int fd) {
  if (fd >= 0) ::close(fd);
}
#endif

std::optional<double> parse_lora_alpha(const std::string& text) {
  const Json v = Parser(text).parse_document();
  if (v.kind != Json::Kind::kObject) return std::nullopt;
  const Json* a = v.find("lora_alpha");
  if (a == nullptr || a->kind != Json::Kind::kNumber || !std::isfinite(a->number)) return std::nullopt;
  if (const Json* p = v.find("alpha_pattern"); p != nullptr && p->kind == Json::Kind::kObject && !p->keys.empty())
    return std::nullopt;  // per-module alphas are a different rule; do not guess one value for every site
  return a->number;
}

}  // namespace

File::File(const std::filesystem::path& file) : path_(utf8(file)) {
  const std::string& path = path_;
#ifdef _WIN32
  const DWORD open_flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED;
  const char* direct_env = std::getenv("MI_HIP_DIRECT_IO");
  direct_ = direct_env != nullptr && *direct_env != '\0';
  handle_ = ::CreateFileW(file.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                          OPEN_EXISTING, open_flags | (direct_ ? FILE_FLAG_NO_BUFFERING : 0U), nullptr);
  if (handle_ == INVALID_HANDLE_VALUE && direct_) {  // a filesystem that refuses unbuffered I/O still works buffered
    direct_ = false;
    handle_ = ::CreateFileW(file.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                            OPEN_EXISTING, open_flags, nullptr);
  }
  if (handle_ == INVALID_HANDLE_VALUE) {
    handle_ = nullptr;
    fail("cannot open " + path);
  }
  if (direct_) {
    handle_buffered_ = ::CreateFileW(file.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                     nullptr, OPEN_EXISTING, open_flags, nullptr);
    LARGE_INTEGER size{};
    if (handle_buffered_ == INVALID_HANDLE_VALUE || !::GetFileSizeEx(static_cast<HANDLE>(handle_), &size)) {
      direct_ = false;  // no fallback handle or no size: keep the simpler, fully buffered path
      close_handle(static_cast<HANDLE>(handle_buffered_));
      handle_buffered_ = nullptr;
      close_handle(static_cast<HANDLE>(handle_));
      handle_ = ::CreateFileW(file.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                              OPEN_EXISTING, open_flags, nullptr);
      if (handle_ == INVALID_HANDLE_VALUE) {
        handle_ = nullptr;
        fail("cannot open " + path);
      }
    } else {
      file_size_ = static_cast<std::uint64_t>(size.QuadPart);
      DWORD per_cluster = 0, bytes_per_sector = 0, free_clusters = 0, total_clusters = 0;
      const std::wstring root = file.root_path().wstring();
      if (!root.empty() && ::GetDiskFreeSpaceW(root.c_str(), &per_cluster, &bytes_per_sector, &free_clusters,
                                                &total_clusters) &&
          bytes_per_sector != 0 && (bytes_per_sector & (bytes_per_sector - 1)) == 0)
        sector_ = bytes_per_sector;  // 4Kn volumes reject the 512-byte assumption
    }
  }
  const HANDLE h = static_cast<HANDLE>(handle_);
#else
  fd_ = ::open(file.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd_ < 0) fail("cannot open " + path);
  const int h = fd_;
#endif
  try {
    std::uint64_t header_bytes = 0;
    unsigned char le[8];
#ifdef _WIN32
    read_at(h, le, 0, 8, path, direct_, static_cast<HANDLE>(handle_buffered_), file_size_, sector_);
#else
    read_at(h, le, 0, 8, path);
#endif
    for (int i = 7; i >= 0; --i) header_bytes = (header_bytes << 8) | le[i];
    if (header_bytes == 0 || header_bytes > (std::uint64_t{100} << 20)) fail("implausible header size in " + path);
    std::string header(static_cast<std::size_t>(header_bytes), '\0');
#ifdef _WIN32
    read_at(h, header.data(), 8, header_bytes, path, direct_, static_cast<HANDLE>(handle_buffered_), file_size_, sector_);
#else
    read_at(h, header.data(), 8, header_bytes, path);
#endif
    const Json root = Parser(header).parse_document();
    if (root.kind != Json::Kind::kObject) fail("header of " + path + " is not an object");
    const std::uint64_t data_start = 8 + header_bytes;
    for (std::size_t m = 0; m < root.keys.size(); ++m) {
      const std::string& name = root.keys[m];
      const Json& v = root.values[m];
      if (name == "__metadata__") {
        if (v.kind == Json::Kind::kObject) {
          for (std::size_t k = 0; k < v.keys.size(); ++k) {
            const Json& mv = v.values[k];
            if (mv.kind == Json::Kind::kString)
              metadata_[v.keys[k]] = mv.text;
            else if (mv.kind == Json::Kind::kNumber)
              metadata_[v.keys[k]] = std::to_string(mv.number);
          }
        }
        continue;
      }
      const Json* dtype = v.find("dtype");
      const Json* shape = v.find("shape");
      const Json* offsets = v.find("data_offsets");
      if (dtype == nullptr || shape == nullptr || offsets == nullptr || dtype->kind != Json::Kind::kString ||
          shape->kind != Json::Kind::kArray || offsets->kind != Json::Kind::kArray || offsets->items.size() != 2) {
        fail("malformed entry " + name + " in " + path);
      }
      TensorInfo t;
      t.name = name;
      t.dtype = dtype->text;
      std::uint64_t numel = 1;
      for (const Json& d : shape->items) {
        if (d.kind != Json::Kind::kNumber || d.integer < 0) fail("bad shape of " + name);
        const std::uint64_t dim = static_cast<std::uint64_t>(d.integer);
        if (dim != 0 && numel > std::numeric_limits<std::uint64_t>::max() / dim)
          fail("shape of " + name + " overflows uint64");
        numel *= dim;
        t.shape.push_back(d.integer);
      }
      const std::int64_t begin = offsets->items[0].integer, end = offsets->items[1].integer;
      if (begin < 0 || end < begin) fail("bad data_offsets of " + name);
      t.offset = data_start + static_cast<std::uint64_t>(begin);
      t.bytes = static_cast<std::uint64_t>(end - begin);
      const std::uint64_t item = dtype_bytes(t.dtype);
      if (item != 0 && (numel > std::numeric_limits<std::uint64_t>::max() / item || numel * item != t.bytes))
        fail("size of " + name + " does not match its dtype and shape");
      by_name_[t.name] = tensors_.size();
      tensors_.push_back(std::move(t));
    }
  } catch (...) {
#ifdef _WIN32
    close_handle(static_cast<HANDLE>(handle_buffered_));  // no destructor for a constructor that throws
    close_handle(static_cast<HANDLE>(handle_));
#else
    close_fd(fd_);
#endif
    throw;
  }
}

#ifdef _WIN32
File::~File() {
  if (map_base_ != nullptr) ::UnmapViewOfFile(map_base_);
  if (map_handle_ != nullptr) ::CloseHandle(static_cast<HANDLE>(map_handle_));
  close_handle(static_cast<HANDLE>(handle_buffered_));
  close_handle(static_cast<HANDLE>(handle_));
}
#else
File::~File() {
  if (map_base_ != nullptr) ::munmap(map_base_, map_bytes_);
  close_fd(fd_);
}
#endif

const std::string* File::metadata(const std::string& key) const {
  const auto it = metadata_.find(key);
  return it == metadata_.end() ? nullptr : &it->second;
}

std::optional<double> File::lora_metadata_alpha() const {
  const auto it = metadata_.find("lora_adapter_metadata");
  return it == metadata_.end() ? std::nullopt : parse_lora_alpha(it->second);
}

const TensorInfo* File::find(const std::string& name) const {
  const auto it = by_name_.find(name);
  return it == by_name_.end() ? nullptr : &tensors_[it->second];
}

const TensorInfo& File::at(const std::string& name) const {
  const TensorInfo* t = find(name);
  if (t == nullptr) fail(path_ + " has no tensor " + name);
  return *t;
}

void File::read(const TensorInfo& t, void* dst, std::uint64_t rel, std::uint64_t bytes) const {
  if (rel > t.bytes || bytes > t.bytes - rel) fail("read past the end of tensor " + t.name);
#ifdef _WIN32
  read_at(static_cast<HANDLE>(handle_), dst, t.offset + rel, bytes, path_, direct_,
          static_cast<HANDLE>(handle_buffered_), file_size_, sector_);
#else
  read_at(fd_, dst, t.offset + rel, bytes, path_);
#endif
}

const void* File::map(const TensorInfo& t) const {
  if (map_base_ != nullptr) fail("a second map of " + path_ + " is not supported");
  // Windows views start at a 64 KiB allocation granularity, Linux at a page; both accept an unaligned tensor offset
  // when the view starts at the aligned base and the caller adds the difference.
  constexpr std::uint64_t kGran = 64 * 1024;
  const std::uint64_t aligned = t.offset / kGran * kGran, delta = t.offset - aligned;
  const std::uint64_t length = delta + t.bytes;
#ifdef _WIN32
  HANDLE mh = ::CreateFileMappingW(static_cast<HANDLE>(handle_), nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (mh == nullptr) fail("CreateFileMappingW failed for " + path_);
  void* base = ::MapViewOfFile(mh, FILE_MAP_READ, static_cast<DWORD>(aligned >> 32), static_cast<DWORD>(aligned), 0);
  if (base == nullptr) {
    ::CloseHandle(mh);
    fail("MapViewOfFile failed for " + path_);
  }
  map_handle_ = mh;
#else
  void* base = ::mmap(nullptr, static_cast<std::size_t>(length), PROT_READ, MAP_PRIVATE, fd_, static_cast<off_t>(aligned));
  if (base == MAP_FAILED) fail("mmap failed for " + path_);
#endif
  map_base_ = base;
  map_bytes_ = length;
  return static_cast<const char*>(base) + delta;
}

std::map<std::string, int> convrot_groups(const std::string& json) {
  std::map<std::string, int> out;
  if (json.empty()) return out;
  const Json root = Parser(json).parse_document();
  if (root.kind != Json::Kind::kObject) fail("_quantization_metadata is not an object");
  const Json* layers = root.find("layers");
  if (layers == nullptr) return out;
  if (layers->kind != Json::Kind::kObject) fail("_quantization_metadata has no layers object");
  for (std::size_t m = 0; m < layers->keys.size(); ++m) {
    const Json& cfg = layers->values[m];
    if (cfg.kind != Json::Kind::kObject) continue;
    const Json* fmt = cfg.find("format");
    const Json* rot = cfg.find("convrot");
    if (fmt == nullptr || fmt->kind != Json::Kind::kString || fmt->text != "int8_tensorwise" || rot == nullptr ||
        rot->kind != Json::Kind::kBool || rot->integer == 0)
      continue;
    int group = 256;  // comfy-kitchen's default when the config omits the field
    if (const Json* g = cfg.find("convrot_groupsize")) {
      if (g->kind != Json::Kind::kNumber || g->integer < 4 || g->integer > 1024) continue;
      group = static_cast<int>(g->integer);
    }
    out.emplace(dit_name(layers->keys[m]), group);
  }
  return out;
}

bool convrot_config(const std::string& json, int& group) {
  if (json.empty()) return false;
  const Json root = Parser(json).parse_document();
  if (root.kind != Json::Kind::kObject) return false;
  const Json* cfg = &root;
  if (const Json* p = root.find("params"); p != nullptr && p->kind == Json::Kind::kObject) cfg = p;
  const Json* fmt = cfg->find("format");
  const Json* rot = cfg->find("convrot");
  if (fmt == nullptr || fmt->kind != Json::Kind::kString || fmt->text != "int8_tensorwise" || rot == nullptr ||
      rot->kind != Json::Kind::kBool || rot->integer == 0)
    return false;
  group = 256;  // comfy-kitchen's default when the config omits the field
  if (const Json* g = cfg->find("convrot_groupsize")) {
    if (g->kind != Json::Kind::kNumber || g->integer < 4 || g->integer > 1024) return false;
    group = static_cast<int>(g->integer);
  }
  return true;
}

std::map<std::string, std::string> read_index(const std::filesystem::path& file) {
  const std::string path = utf8(file);
  std::ifstream in(file, std::ios::binary);
  if (!in) fail("cannot open " + path);
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string text = ss.str();
  const Json root = Parser(text).parse_document();
  const Json* map = root.find("weight_map");
  if (map == nullptr || map->kind != Json::Kind::kObject) fail(path + " has no weight_map object");
  std::map<std::string, std::string> out;
  for (std::size_t m = 0; m < map->keys.size(); ++m) {
    const Json& shard = map->values[m];
    if (shard.kind != Json::Kind::kString) fail("weight_map entry " + map->keys[m] + " is not a string");
    out[map->keys[m]] = shard.text;
  }
  return out;
}

std::map<std::string, std::filesystem::path> index_files(const std::filesystem::path& path) {
  std::map<std::string, std::filesystem::path> out;
  const auto add = [&](const std::filesystem::path& file) {
    File f(file);
    for (const TensorInfo& t : f.tensors()) out.emplace(t.name, file);
  };
  if (!std::filesystem::is_directory(path)) {
    add(path);
    return out;
  }
  std::vector<std::filesystem::path> indexes, files;
  for (const auto& entry : std::filesystem::directory_iterator(path)) {
    const std::string name = utf8(entry.path().filename());
    if (name.ends_with(".safetensors.index.json")) indexes.push_back(entry.path());
    else if (name.ends_with(".safetensors")) files.push_back(entry.path());
  }
  if (indexes.size() > 1) fail("safetensors: " + utf8(path) + " holds more than one index file");
  if (indexes.empty()) {
    if (files.size() != 1) fail("safetensors: " + utf8(path) + " holds no index file and not exactly one .safetensors file");
    add(files.front());
    return out;
  }
  for (const auto& [name, shard] : read_index(indexes.front())) out.emplace(name, path / shard);
  return out;
}

std::vector<float> File::read_f32(const std::string& name) const {
  const TensorInfo& t = at(name);
  if (t.dtype == "F32") {
    std::vector<float> out(static_cast<std::size_t>(t.bytes / 4));
    read(t, out.data());
    return out;
  }
  if (t.dtype == "BF16") {
    std::vector<std::uint16_t> raw(static_cast<std::size_t>(t.bytes / 2));
    read(t, raw.data());
    std::vector<float> out(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
      const std::uint32_t bits = static_cast<std::uint32_t>(raw[i]) << 16;
      std::memcpy(&out[i], &bits, 4);
    }
    return out;
  }
  throw std::runtime_error("safetensors " + path_ + ": tensor '" + name + "' is " + t.dtype + ", not F32 or BF16");
}

Index::Index(const std::filesystem::path& path) {
  const auto add = [&](const std::filesystem::path& file) {
    files_.push_back(std::make_unique<File>(file));
    const File& f = *files_.back();
    for (const TensorInfo& t : f.tensors()) {
      if (!tensors_.emplace(dit_name(t.name), std::make_pair(&f, &t)).second) {
        throw std::runtime_error("safetensors: " + t.name + " appears in more than one file under " + utf8(path));
      }
    }
  };
  if (!std::filesystem::is_directory(path)) {
    add(path);
    return;
  }
  std::vector<std::filesystem::path> indexes, files;
  for (const auto& entry : std::filesystem::directory_iterator(path)) {
    const std::string name = utf8(entry.path().filename());
    if (name.ends_with(".safetensors.index.json")) indexes.push_back(entry.path());
    else if (name.ends_with(".safetensors")) files.push_back(entry.path());
  }
  if (indexes.size() > 1) throw std::runtime_error("safetensors: " + utf8(path) + " holds more than one index file");
  if (indexes.empty()) {
    if (files.size() != 1) {
      throw std::runtime_error("safetensors: " + utf8(path) + " holds no index file and not exactly one .safetensors file");
    }
    add(files.front());
    return;
  }
  std::map<std::string, bool> shards;
  const std::map<std::string, std::string> weight_map = read_index(indexes.front());
  for (const auto& [name, shard] : weight_map) shards[shard] = true;
  for (const auto& [shard, unused] : shards) add(path / shard);
  for (const auto& [name, shard] : weight_map) {
    if (!has(dit_name(name))) throw std::runtime_error("safetensors: " + name + " is in the index but in no shard");
  }
}

const std::string* Index::metadata(const std::string& key) const {
  for (const auto& f : files_) {
    if (const std::string* v = f->metadata(key)) return v;
  }
  return nullptr;
}

const TensorInfo& Index::at(const std::string& name) const {
  const auto it = tensors_.find(name);
  if (it == tensors_.end()) throw std::runtime_error("safetensors: no tensor " + name);
  return *it->second.second;
}

void Index::read_into(const std::string& name, void* out, std::uint64_t bytes) const {
  const TensorInfo& t = at(name);
  if (bytes != t.bytes) {
    throw std::runtime_error("safetensors: read of " + std::to_string(bytes) + " bytes of " + name + ", which has " +
                             std::to_string(t.bytes));
  }
  tensors_.at(name).first->read(t, out);
}

void Index::read_range(const std::string& name, void* out, std::uint64_t rel, std::uint64_t bytes) const {
  const auto it = tensors_.at(name);
  it.first->read(*it.second, out, rel, bytes);
}

}  // namespace mi::hip::st
