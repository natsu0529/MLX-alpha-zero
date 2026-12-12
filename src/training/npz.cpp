#include "training/npz.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace maz {

namespace {

uint16_t u16(const unsigned char* p) { return p[0] | (p[1] << 8); }
uint32_t u32(const unsigned char* p) { return u16(p) | (uint32_t(u16(p + 2)) << 16); }
uint64_t u64(const unsigned char* p) { return u32(p) | (uint64_t(u32(p + 4)) << 32); }

mx::Dtype parse_dtype(const std::string& descr, const std::string& path) {
  // Little-endian or not applicable ('|') only.
  if (descr.size() < 3 || descr[0] == '>') throw std::runtime_error(path + ": unsupported dtype " + descr);
  std::string kind = descr.substr(1);
  if (kind == "i1") return mx::int8;
  if (kind == "u1") return mx::uint8;
  if (kind == "b1") return mx::bool_;
  if (kind == "i2") return mx::int16;
  if (kind == "u2") return mx::uint16;
  if (kind == "i4") return mx::int32;
  if (kind == "u4") return mx::uint32;
  if (kind == "i8") return mx::int64;
  if (kind == "u8") return mx::uint64;
  if (kind == "f2") return mx::float16;
  if (kind == "f4") return mx::float32;
  throw std::runtime_error(path + ": unsupported dtype " + descr);
}

// Parses an .npy header at `p` (dict with descr, fortran_order, shape).
NpyView parse_npy(const unsigned char* p, size_t available, const std::string& where) {
  if (available < 10 || std::memcmp(p, "\x93NUMPY", 6) != 0) throw std::runtime_error(where + ": not an .npy entry");
  int major = p[6];
  size_t header_len, offset;
  if (major == 1) {
    header_len = u16(p + 8);
    offset = 10;
  } else {
    header_len = u32(p + 8);
    offset = 12;
  }
  std::string header(reinterpret_cast<const char*>(p + offset), header_len);
  auto field = [&](const std::string& key) {
    auto at = header.find("'" + key + "':");
    if (at == std::string::npos) throw std::runtime_error(where + ": header without " + key);
    return header.substr(at + key.size() + 3);
  };
  std::string descr = field("descr");
  descr = descr.substr(descr.find('\'') + 1);
  descr = descr.substr(0, descr.find('\''));
  if (field("fortran_order").find("True") < 2) throw std::runtime_error(where + ": Fortran order is not supported");
  std::string shape_text = field("shape");
  shape_text = shape_text.substr(shape_text.find('(') + 1);
  shape_text = shape_text.substr(0, shape_text.find(')'));
  NpyView view;
  view.dtype = parse_dtype(descr, where);
  size_t pos = 0;
  while (pos < shape_text.size()) {
    while (pos < shape_text.size() && (shape_text[pos] == ' ' || shape_text[pos] == ',')) ++pos;
    if (pos >= shape_text.size()) break;
    size_t end = pos;
    while (end < shape_text.size() && std::isdigit(shape_text[end])) ++end;
    view.shape.push_back(std::stoi(shape_text.substr(pos, end - pos)));
    pos = end;
  }
  view.data = reinterpret_cast<const char*>(p + offset + header_len);
  size_t row = mx::size_of(view.dtype);
  for (size_t d = 1; d < view.shape.size(); ++d) row *= view.shape[d];
  view.row_bytes = row;
  return view;
}

}  // namespace

NpzFile::NpzFile(const std::string& path) : path_(path) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("cannot open " + path);
  struct stat st;
  ::fstat(fd, &st);
  size_ = st.st_size;
  map_ = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (map_ == MAP_FAILED) throw std::runtime_error("cannot map " + path);
  auto* base = static_cast<const unsigned char*>(map_);

  // End of central directory record (no archive comment expected, but search back).
  long eocd = -1;
  for (long i = static_cast<long>(size_) - 22; i >= 0 && i >= static_cast<long>(size_) - 65557; --i)
    if (u32(base + i) == 0x06054b50) {
      eocd = i;
      break;
    }
  if (eocd < 0) throw std::runtime_error(path + ": not a zip file");
  uint64_t entries = u16(base + eocd + 10);
  uint64_t directory = u32(base + eocd + 16);
  // ZIP64 end of central directory, if present.
  if (eocd >= 20 && u32(base + eocd - 20) == 0x07064b50) {
    uint64_t record = u64(base + eocd - 20 + 8);
    entries = u64(base + record + 32);
    directory = u64(base + record + 48);
  }
  const unsigned char* p = base + directory;
  for (uint64_t e = 0; e < entries; ++e) {
    if (u32(p) != 0x02014b50) throw std::runtime_error(path + ": bad central directory");
    uint16_t method = u16(p + 10);
    uint64_t compressed = u32(p + 20);
    uint64_t uncompressed = u32(p + 24);
    uint16_t name_len = u16(p + 28), extra_len = u16(p + 30), comment_len = u16(p + 32);
    uint64_t local = u32(p + 42);
    std::string name(reinterpret_cast<const char*>(p + 46), name_len);
    // ZIP64 extended information: the fields that are 0xFFFFFFFF, in order.
    const unsigned char* extra = p + 46 + name_len;
    for (const unsigned char* x = extra; x + 4 <= extra + extra_len;) {
      uint16_t id = u16(x), len = u16(x + 2);
      if (id == 0x0001) {
        const unsigned char* v = x + 4;
        if (uncompressed == 0xFFFFFFFF) uncompressed = u64(v), v += 8;
        if (compressed == 0xFFFFFFFF) compressed = u64(v), v += 8;
        if (local == 0xFFFFFFFF) local = u64(v), v += 8;
      }
      x += 4 + len;
    }
    if (method != 0) throw std::runtime_error(path + ": " + name + " is compressed; save with np.savez, not savez_compressed");
    const unsigned char* header = base + local;
    if (u32(header) != 0x04034b50) throw std::runtime_error(path + ": bad local header");
    const unsigned char* data = header + 30 + u16(header + 26) + u16(header + 28);
    if (name.size() > 4 && name.substr(name.size() - 4) == ".npy") name = name.substr(0, name.size() - 4);
    arrays_[name] = parse_npy(data, uncompressed, path + ":" + name);
    p += 46 + name_len + extra_len + comment_len;
  }
}

NpzFile::~NpzFile() {
  if (map_ && map_ != MAP_FAILED) ::munmap(map_, size_);
}

const NpyView& NpzFile::view(const std::string& name) const {
  auto it = arrays_.find(name);
  if (it == arrays_.end()) throw std::runtime_error(path_ + " has no array " + name);
  return it->second;
}

std::vector<std::string> NpzFile::names() const {
  std::vector<std::string> out;
  for (const auto& [name, view] : arrays_) out.push_back(name);
  return out;
}

namespace {

// An MLX array that owns a copy of `bytes` raw bytes (the iterator constructors would
// convert element by element instead).
mx::array from_bytes(const char* bytes, size_t count, mx::Shape shape, mx::Dtype dtype) {
  void* copy = std::malloc(count ? count : 1);
  if (!copy) throw std::bad_alloc();
  std::memcpy(copy, bytes, count);
  return mx::array(copy, std::move(shape), dtype, [](void* p) { std::free(p); });
}

}  // namespace

mx::array NpzFile::take(const std::string& name, const std::vector<long>& index) const {
  const auto& v = view(name);
  std::vector<char> buffer(index.size() * v.row_bytes);
  for (size_t i = 0; i < index.size(); ++i) {
    if (index[i] < 0 || index[i] >= v.rows()) throw std::out_of_range(path_ + ": row out of range in " + name);
    std::memcpy(buffer.data() + i * v.row_bytes, v.data + index[i] * v.row_bytes, v.row_bytes);
  }
  mx::Shape shape = v.shape;
  if (shape.empty()) shape.push_back(1);
  shape[0] = static_cast<int>(index.size());
  return from_bytes(buffer.data(), buffer.size(), shape, v.dtype);
}

void NpzFile::prefetch(const std::string& name, const std::vector<long>& index) const {
  const auto& v = view(name);
  const auto page = static_cast<uintptr_t>(::sysconf(_SC_PAGESIZE));
  for (long row : index) {
    if (row < 0 || row >= v.rows()) continue;
    auto first = reinterpret_cast<uintptr_t>(v.data + row * v.row_bytes);
    auto begin = first & ~(page - 1);
    ::madvise(reinterpret_cast<void*>(begin), first + v.row_bytes - begin, MADV_WILLNEED);
  }
}

mx::array NpzFile::all(const std::string& name) const {
  const auto& v = view(name);
  return from_bytes(v.data, v.rows() * v.row_bytes, v.shape, v.dtype);
}

}  // namespace maz
