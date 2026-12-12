#pragma once

#include <memory>
#include <optional>
#include <string>

#include "nn/network.h"

namespace maz {

// The loss and its gradients for an `AlphaZeroNet`, computed by Apple's MPSGraph instead
// of MLX: the same contract as `loss_and_grad` in train.h (training-mode BatchNorm, the
// running statistics of `net` updated, gradients for every trainable parameter).
//
// MLX's convolution gradients are the slowest part of training on 8x8 boards. With other
// programs running, 13 convolutions with their weight gradients on 512 positions took
// 172 ms in MLX, 88 ms here in float32 and 39 ms in float16 (64 channels, M5).
//
// In float16 the weights, statistics, loss and returned gradients stay float32; only the
// activations and their gradients are float16. The loss is scaled by the batch size for
// the backward pass so that small gradients do not underflow.
class MpsGrad {
 public:
  explicit MpsGrad(const NetConfig& config, bool half = true);
  ~MpsGrad();
  MpsGrad(const MpsGrad&) = delete;
  MpsGrad& operator=(const MpsGrad&) = delete;

  // (loss, gradients). `policy` (B, A) are target distributions, `z` (B,) target values.
  std::pair<mx::array, Params> operator()(AlphaZeroNet& net, const mx::array& obs, const mx::array& policy,
                                          const mx::array& z,
                                          const std::optional<mx::array>& policy_weight = std::nullopt,
                                          const std::optional<mx::array>& value_weight = std::nullopt);

  // Internal (public so the graph builder in mps_grad.mm can name it).
  struct Impl;

 private:
  std::unique_ptr<Impl> impl_;
};

// Loss and gradients for training: MLX's `loss_and_grad`, or an `MpsGrad`. Backends:
// "mlx", "mps32", "mps16", or "auto" ("mps16" where Metal is available, else "mlx").
class Gradients {
 public:
  Gradients(const NetConfig& config, const std::string& backend = "auto");
  ~Gradients();
  std::pair<mx::array, Params> operator()(AlphaZeroNet& net, const mx::array& obs, const mx::array& policy,
                                          const mx::array& z,
                                          const std::optional<mx::array>& policy_weight = std::nullopt,
                                          const std::optional<mx::array>& value_weight = std::nullopt);
  const std::string& backend() const { return backend_; }

 private:
  std::string backend_;
  std::unique_ptr<MpsGrad> mps_;
};

// `train_step` of train.h with the gradients from `gradients`.
float train_step(AlphaZeroNet& net, class AdamW& optimizer, Gradients& gradients, const mx::array& obs,
                 const mx::array& policy, const mx::array& z,
                 const std::optional<mx::array>& policy_weight = std::nullopt,
                 const std::optional<mx::array>& value_weight = std::nullopt);

}  // namespace maz
