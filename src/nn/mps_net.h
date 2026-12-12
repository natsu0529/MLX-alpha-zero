#pragma once

#include <memory>

#include "nn/network.h"

namespace maz {

// Inference for an `AlphaZeroNet` through Apple's MPSGraph instead of MLX.
//
// MLX's conv2d reaches about 3 TFLOPS on 8x8 boards and gains nothing from float16.
// MPSGraph runs the same convolutions about twice as fast in float16 (2.6 ms against
// 4.9 ms for the 13 convolutions of a 64x6 network on 256 positions, M5), and two to four
// times as fast at 128 and 256 channels. Training stays in MLX; this class takes a
// snapshot of the weights in eval mode, with every BatchNorm folded into the convolution
// before it. Call `update` after the weights change.
class MpsNet {
 public:
  // `half`: compute in float16 (inputs and outputs stay float32).
  explicit MpsNet(const AlphaZeroNet& net, bool half = true);
  ~MpsNet();
  MpsNet(const MpsNet&) = delete;
  MpsNet& operator=(const MpsNet&) = delete;

  // Takes a new snapshot of the network's weights.
  void update(const AlphaZeroNet& net);

  // (priors (B, A) = softmax of the policy logits, values (B,)) for observations
  // (B, H, W, C) float32. Evaluates `observations` and returns evaluated arrays.
  std::pair<mx::array, mx::array> operator()(const mx::array& observations);

  static bool is_available();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  bool half_;
};

// Search evaluator backed by an `MpsNet`. Both must outlive the evaluator.
Evaluator mps_evaluator(const BatchedGame& game, MpsNet& net);

}  // namespace maz
