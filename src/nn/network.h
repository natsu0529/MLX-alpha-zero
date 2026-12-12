#pragma once

// Port of `mac_alpha_zero/network.py`: the AlphaZero ResNet (channels-last NHWC), plus the
// few `mlx.nn` layers it needs (MLX C++ has no `nn`). Parameters live in one flat map whose
// names are the keys `net.save_weights(...)` writes ("stem.weight", "blocks.0.norm1.running_mean",
// ...), so either side loads the other's .safetensors files.

#include <array>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/game.h"

namespace maz {

using Params = std::map<std::string, mx::array>;

// Same defaults as `mlx.nn` (`nn.BatchNorm`: eps 1e-5, momentum 0.1).
namespace nn {

inline constexpr float kBatchNormEps = 1e-5f;
inline constexpr double kBatchNormMomentum = 0.1;

// `nn.relu`: maximum(x, 0).
mx::array relu(const mx::array& x);
// `nn.log_softmax`: x - logsumexp(x, axis, keepdims=True).
mx::array log_softmax(const mx::array& x, int axis = -1);
// `nn.Conv2d(..., bias=False)` with weight `params[name + ".weight"]` of shape
// (out, kh, kw, in), stride 1, no dilation.
mx::array conv2d(const Params& params, const std::string& name, const mx::array& x, int padding);
// `nn.Linear` with bias: addmm(bias, x, weight.T); weight (out, in).
mx::array linear(const Params& params, const std::string& name, const mx::array& x);
// `nn.BatchNorm` over the last axis (2-4 dims). In training mode it normalizes with the batch
// statistics and, if `updates` is not null, writes the new running mean/var (momentum 0.1,
// unbiased variance) to (*updates)[name + ".running_mean" / ".running_var"]. In eval mode it
// uses the running statistics.
mx::array batch_norm(const Params& params, const std::string& name, const mx::array& x,
                     bool training, Params* updates);

// True for names the optimizer trains: everything but BatchNorm running statistics (frozen in
// `nn.BatchNorm`).
bool is_trainable(const std::string& name);

// Loads/saves a flat weight map in .safetensors (as `mx.load` / `mx.save_safetensors`).
Params load_params(const std::string& path);
void save_params(const std::string& path, const Params& params);

}  // namespace nn

struct NetConfig {
  std::array<int, 3> observation_shape{};  // (height, width, planes)
  int num_actions = 0;
  int channels = 64;
  int blocks = 4;
};

// `AlphaZeroNet`: stem conv + BN, `blocks` residual blocks, a policy head and a value head.
// Like `nn.Module` it starts in training mode; call `eval()` before searching.
class AlphaZeroNet {
 public:
  // Random initialization as `mlx.nn` does it (uniform(+-1/sqrt(fan_in)) for convolutions and
  // linear layers, BN weight 1, bias 0, running mean 0, var 1), drawing from the global
  // `mx::random` key sequence in the same order as Python. So after `mx::random::seed(s)` it
  // gives the same weights as `mx.random.seed(s); AlphaZeroNet(...)`.
  explicit AlphaZeroNet(const NetConfig& config);

  // Channels, blocks and actions from a weight map, checked against the game's observation
  // shape (the weights only fix height * width).
  static NetConfig infer_config(const Params& weights, std::array<int, 3> observation_shape);
  // A network with the weights of a file saved by `net.save_weights` or `save_weights`.
  static AlphaZeroNet from_file(const std::string& path, std::array<int, 3> observation_shape);

  const NetConfig& config() const { return config_; }

  // `net.train()` / `net.eval()` / `net.training`.
  void train(bool mode = true) { training_ = mode; }
  void eval() { training_ = false; }
  bool training() const { return training_; }

  // (logits (B, num_actions), value (B,) in [-1, 1]) for a (B, H, W, planes) input. In
  // training mode it updates the BatchNorm running statistics in `params`, as Python does.
  std::pair<mx::array, mx::array> operator()(const mx::array& x);

  // The same forward pass with explicit parameters (pure: running-stat updates go to
  // `updates` when training and `updates` is not null).
  std::pair<mx::array, mx::array> forward(const Params& params, const mx::array& x,
                                          Params* updates) const;

  // `net.load_weights(path, strict)`: strict requires exactly the model's keys and shapes.
  void load_weights(const std::string& path, bool strict = true);
  void load_weights(const Params& weights, bool strict = true);
  // `net.save_weights(path)`: every parameter, running statistics included.
  void save_weights(const std::string& path) const;

  // All parameters (running statistics included), by their Python names.
  Params params;

  // Names of the trainable parameters (`net.trainable_parameters()`), sorted.
  std::vector<std::string> trainable_names() const;
  // Every parameter array, for `mx::eval`.
  std::vector<mx::array> arrays() const;

 private:
  NetConfig config_;
  bool training_ = true;
};

// `network_evaluator`: priors = softmax(logits), values from `net` on `game.observe(state)`.
// Both are kept by reference; put the network in eval mode before searching.
Evaluator network_evaluator(const BatchedGame& game, AlphaZeroNet& net);

}  // namespace maz
