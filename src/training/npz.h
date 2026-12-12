#pragma once

#include <map>
#include <string>
#include <vector>

#include "core/game.h"

namespace maz {

// One array stored in an .npy entry, viewed in place.
struct NpyView {
  mx::Dtype dtype = mx::float32;
  mx::Shape shape;
  const char* data = nullptr;
  size_t row_bytes = 0;  // bytes per index along the first axis
  long rows() const { return shape.empty() ? 1 : shape[0]; }
};

// Read-only, memory-mapped view of an uncompressed NumPy .npz file (`np.savez`), such as
// the research repository's `data/chessbench/*.npz`. Arrays are not loaded until rows are
// gathered, so multi-gigabyte files cost no memory up front.
class NpzFile {
 public:
  explicit NpzFile(const std::string& path);
  ~NpzFile();
  NpzFile(const NpzFile&) = delete;
  NpzFile& operator=(const NpzFile&) = delete;

  bool has(const std::string& name) const { return arrays_.count(name) > 0; }
  const NpyView& view(const std::string& name) const;
  std::vector<std::string> names() const;
  // Rows `index` of array `name`, as an MLX array (len(index), *shape[1:]).
  mx::array take(const std::string& name, const std::vector<long>& index) const;
  // Asks the system to read the pages of these rows in the background, so a later `take`
  // does not wait for the disk. Random rows of a file larger than the free memory cost
  // one page fault each; without this, reading a batch took as long as its gradient step.
  void prefetch(const std::string& name, const std::vector<long>& index) const;
  // The whole array.
  mx::array all(const std::string& name) const;

 private:
  std::string path_;
  void* map_ = nullptr;
  size_t size_ = 0;
  std::map<std::string, NpyView> arrays_;
};

}  // namespace maz
