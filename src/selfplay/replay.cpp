#include "selfplay/replay.h"

#include <algorithm>
#include <stdexcept>

namespace maz {

ReplayBuffer::ReplayBuffer(long capacity, std::optional<Symmetries> symmetries)
    : capacity_(capacity), symmetries_(std::move(symmetries)), z_(capacity, 0.0f) {}

void ReplayBuffer::add(const Samples& samples) {
  if (samples.count == 0) return;
  if (obs_.empty()) {
    obs_shape_ = samples.obs_shape;
    obs_size_ = 1;
    for (int d : obs_shape_) obs_size_ *= d;
    num_actions_ = samples.num_actions;
    obs_.assign(capacity_ * obs_size_, 0.0f);
    policy_.assign(capacity_ * num_actions_, 0.0f);
  }
  // Only the newest `capacity` samples can survive.
  long first = std::max<long>(0, samples.count - capacity_);
  long n = samples.count - first;
  for (long j = 0; j < n; ++j) {
    long src = first + j;
    long dst = (next_ + j) % capacity_;
    std::copy_n(samples.obs.begin() + src * obs_size_, obs_size_, obs_.begin() + dst * obs_size_);
    std::copy_n(samples.policy.begin() + src * num_actions_, num_actions_,
                policy_.begin() + dst * num_actions_);
    z_[dst] = samples.z[src];
  }
  next_ = (next_ + n) % capacity_;
  size_ = std::min(capacity_, size_ + n);
}

std::tuple<mx::array, mx::array, mx::array> ReplayBuffer::sample(int batch_size,
                                                                 std::mt19937_64& rng) const {
  if (size_ == 0) throw std::runtime_error("sampling an empty replay buffer");
  std::uniform_int_distribution<long> pick(0, size_ - 1);
  std::vector<float> obs(batch_size * obs_size_), policy(batch_size * num_actions_), z(batch_size);
  long squares = obs_shape_.size() == 3 ? long(obs_shape_[0]) * obs_shape_[1] : obs_size_;
  long planes = obs_size_ / squares;
  std::uniform_int_distribution<int> pick_symmetry(0, symmetries_ ? symmetries_->count - 1 : 0);
  for (int b = 0; b < batch_size; ++b) {
    long i = pick(rng);
    const float* src_obs = obs_.data() + i * obs_size_;
    const float* src_policy = policy_.data() + i * num_actions_;
    float* dst_obs = obs.data() + b * obs_size_;
    float* dst_policy = policy.data() + b * num_actions_;
    if (symmetries_) {
      int k = pick_symmetry(rng);
      const int32_t* sq = symmetries_->squares.data() + k * squares;
      const int32_t* act = symmetries_->actions.data() + k * num_actions_;
      for (long j = 0; j < squares; ++j)
        std::copy_n(src_obs + sq[j] * planes, planes, dst_obs + j * planes);
      for (long a = 0; a < num_actions_; ++a) dst_policy[a] = src_policy[act[a]];
    } else {
      std::copy_n(src_obs, obs_size_, dst_obs);
      std::copy_n(src_policy, num_actions_, dst_policy);
    }
    z[b] = z_[i];
  }
  mx::Shape obs_shape{batch_size};
  for (int d : obs_shape_) obs_shape.push_back(d);
  return {mx::array(obs.data(), obs_shape, mx::float32),
          mx::array(policy.data(), {batch_size, static_cast<int>(num_actions_)}, mx::float32),
          mx::array(z.data(), {batch_size}, mx::float32)};
}

void ReplayBuffer::save(const std::string& path) const {
  std::unordered_map<std::string, mx::array> arrays;
  arrays.insert_or_assign("next", mx::array(static_cast<int64_t>(next_)));
  arrays.insert_or_assign("z", mx::array(z_.data(), {static_cast<int>(size_)}, mx::float32));
  if (!obs_.empty()) {
    mx::Shape shape{static_cast<int>(size_)};
    for (int d : obs_shape_) shape.push_back(d);
    arrays.insert_or_assign("obs", mx::array(obs_.data(), shape, mx::float32));
    arrays.insert_or_assign(
        "policy", mx::array(policy_.data(), {static_cast<int>(size_), static_cast<int>(num_actions_)},
                            mx::float32));
  }
  mx::save_safetensors(path, arrays);
}

void ReplayBuffer::load(const std::string& path) {
  auto [arrays, metadata] = mx::load_safetensors(path);
  auto z = to_host(arrays.at("z"));
  long size = static_cast<long>(z.size());
  if (size > capacity_)
    throw std::runtime_error(path + " holds more samples than the buffer's capacity");
  size_ = size;
  next_ = arrays.at("next").item<int64_t>() % capacity_;
  std::copy(z.begin(), z.end(), z_.begin());
  if (arrays.count("obs")) {
    const auto& obs = arrays.at("obs");
    obs_shape_.assign(obs.shape().begin() + 1, obs.shape().end());
    obs_size_ = obs.size() / std::max<long>(size, 1);
    if (size == 0) {
      obs_size_ = 1;
      for (int d : obs_shape_) obs_size_ *= d;
    }
    num_actions_ = arrays.at("policy").shape(1);
    obs_.assign(capacity_ * obs_size_, 0.0f);
    policy_.assign(capacity_ * num_actions_, 0.0f);
    auto obs_host = to_host(obs);
    auto policy_host = to_host(arrays.at("policy"));
    std::copy(obs_host.begin(), obs_host.end(), obs_.begin());
    std::copy(policy_host.begin(), policy_host.end(), policy_.begin());
  }
}

}  // namespace maz
