#pragma once

#include <memory>
#include <string>

#include "nn/mps_net.h"
#include "nn/network.h"
#include "selfplay/arena.h"

namespace maz {

// Whether the fused Metal search kernels can run (Metal GPU as the default device).
bool use_search_kernels();

// Plays the most visited action of a PUCT search (`arena.puct_agent`).
Agent puct_agent(const BatchedGame& game, Evaluator evaluator, int num_simulations);

// Plays the Gumbel search action without noise, i.e. deterministically (`arena.gumbel_agent`).
// For up to four games it searches the considered root actions together (`root_parallel`),
// which gives the same action sooner.
Agent gumbel_agent(const BatchedGame& game, Evaluator evaluator, int num_simulations,
                   bool improved_nonroot = false);

// Plays the most likely legal move of the network, without search. Put `net` in eval mode.
Agent raw_policy_agent(const BatchedGame& game, AlphaZeroNet& net);

// Network inference for search. Backends: "mlx" (the network itself, in eval mode),
// "mps32" and "mps16" (a snapshot of its weights in MPSGraph, float32 or float16; about
// 1.8 and 3.3 times as fast as MLX for the 64x6 chess network on an M5), or "auto":
// "mps16" where Metal is available, else "mlx". The MPS backends see weight changes only
// after `refresh`. `game` and `net` must outlive this object and its evaluators.
class NetEvaluator {
 public:
  NetEvaluator(const BatchedGame& game, AlphaZeroNet& net, const std::string& backend = "auto");
  Evaluator evaluator() const;
  // Call after the network's weights changed.
  void refresh();
  const std::string& backend() const { return backend_; }

 private:
  const BatchedGame& game_;
  AlphaZeroNet& net_;
  std::string backend_;
  std::shared_ptr<MpsNet> mps_;
};

}  // namespace maz
