#pragma once

// Port of `mac_alpha_zero/train.py` (loss and one gradient step) and of
// `mlx.optimizers.AdamW`, which MLX C++ does not have.

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "nn/network.h"

namespace maz {

// `mlx.optimizers.AdamW` with the same defaults (betas 0.9/0.999, eps 1e-8, weight decay
// 0.01, no bias correction). Per trainable parameter w with gradient g:
//   w' = w * (1 - lr * weight_decay)
//   m = b1 * m + (1 - b1) * g;  v = b2 * v + (1 - b2) * g^2
//   w'' = w' - lr * m / (sqrt(v) + eps)
// The state is flat, with the keys of `dict(tree_flatten(optimizer.state))`: "step" (uint64),
// "learning_rate" (float32) and "<param>.m" / "<param>.v", which is what the research runner
// saves as `<checkpoint>.optimizer.safetensors`.
class AdamW {
 public:
  explicit AdamW(double learning_rate, double weight_decay = 0.01, std::pair<double, double> betas = {0.9, 0.999},
                 double eps = 1e-8, bool bias_correction = false);

  // `optimizer.init(net.trainable_parameters())`: zero m and v for parameters that have none.
  void init(const Params& trainable);
  void init(const AlphaZeroNet& net);

  // `apply_gradients`: increments the step and returns the updated parameters for every
  // gradient (`params` may hold more, e.g. running statistics, which are left out).
  Params apply_gradients(const Params& gradients, const Params& params);
  // `optimizer.update(net, grads)`.
  void update(AlphaZeroNet& net, const Params& gradients);

  double learning_rate() const;
  void set_learning_rate(double learning_rate);  // stored as float32, as `mx.array(lr)`
  uint64_t step() const;

  // `mx.save_safetensors(path, dict(tree_flatten(optimizer.state)))` and its inverse
  // (`optimizer.state = tree_unflatten(...)`; missing m/v are created on the next update).
  void save(const std::string& path) const;
  void load(const std::string& path);

  Params state;
  // The state arrays, for `mx::eval`.
  std::vector<mx::array> arrays() const;

 private:
  mx::array apply_single(const mx::array& gradient, const mx::array& parameter, const std::string& name);

  std::pair<double, double> betas_;
  double eps_;
  double weight_decay_;
  bool bias_correction_;
  bool initialized_ = false;
};

// Cross-entropy of the logits to `policy` plus squared error of the value to `z`, each the
// (optionally weighted) mean over the batch: sum(x * w) / max(sum(w), 1).
mx::array loss_from_outputs(const mx::array& logits, const mx::array& value, const mx::array& policy,
                            const mx::array& z, const std::optional<mx::array>& policy_weight = std::nullopt,
                            const std::optional<mx::array>& value_weight = std::nullopt);

// `loss_fn(net, obs, policy, z, policy_weight, value_weight)`. Calls the network in its current
// mode (so in training mode it updates the BatchNorm running statistics).
mx::array loss_fn(AlphaZeroNet& net, const mx::array& obs, const mx::array& policy, const mx::array& z,
                  const std::optional<mx::array>& policy_weight = std::nullopt,
                  const std::optional<mx::array>& value_weight = std::nullopt);

// `nn.value_and_grad(net, loss_fn)(net, obs, ...)`: the loss and its gradients with respect to
// the trainable parameters. In training mode it updates the running statistics like Python.
std::pair<mx::array, Params> loss_and_grad(AlphaZeroNet& net, const mx::array& obs, const mx::array& policy,
                                           const mx::array& z,
                                           const std::optional<mx::array>& policy_weight = std::nullopt,
                                           const std::optional<mx::array>& value_weight = std::nullopt);

// `train_step`: one gradient step, then evaluates the parameters and optimizer state. The
// network must be in training mode. Returns the loss.
float train_step(AlphaZeroNet& net, AdamW& optimizer, const mx::array& obs, const mx::array& policy,
                 const mx::array& z, const std::optional<mx::array>& policy_weight = std::nullopt,
                 const std::optional<mx::array>& value_weight = std::nullopt);

}  // namespace maz
