#pragma once

#include <random>
#include <string>
#include <tuple>

#include "selfplay/selfplay.h"

namespace maz {

// Fixed-capacity ring buffer of (observation, policy target, outcome), as the research
// repository's `replay.ReplayBuffer`. With symmetries, every sampled position is
// transformed by one of them, chosen at random.
class ReplayBuffer {
 public:
  explicit ReplayBuffer(long capacity, std::optional<Symmetries> symmetries = std::nullopt);

  void add(const Samples& samples);
  // (obs (B, *obs_shape), policy (B, A), z (B,)) float32.
  std::tuple<mx::array, mx::array, mx::array> sample(int batch_size, std::mt19937_64& rng) const;

  long size() const { return size_; }
  long capacity() const { return capacity_; }

  // The stored samples, as .safetensors (next, obs, policy, z).
  void save(const std::string& path) const;
  // Replace the contents with a file written by `save`.
  void load(const std::string& path);

 private:
  long capacity_;
  std::optional<Symmetries> symmetries_;
  long size_ = 0;
  long next_ = 0;
  std::vector<int> obs_shape_;
  long obs_size_ = 0;
  long num_actions_ = 0;
  std::vector<float> obs_, policy_, z_;
};

}  // namespace maz
