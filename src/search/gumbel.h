#pragma once

#include <optional>

#include "core/game.h"

// Batched Gumbel root action selection, a port of the research repository's `gumbel.py`.
// Semantics match `reference.gumbel`.
//
// The root uses Gumbel noise with Sequential Halving. Nodes below the root use PUCT, or
// the improved-policy rule with `improved_nonroot`.
namespace maz {

struct GumbelResult {
  mx::array action;           // (B,) int32 the action to play
  mx::array improved_policy;  // (B, A) policy training target
  mx::array visit_counts;     // (B, A) int32
  mx::array root_value;       // (B,) mean root value for the player to move at the root
};

struct GumbelOptions {
  int max_considered = 16;
  double c_visit = 50.0;
  double c_scale = 0.1;
  double c_puct = 1.25;
  mx::Dtype dtype = mx::float32;  // float64 only on the CPU
  bool use_kernels = false;       // fused Metal descent (PUCT only) and backup
  bool improved_nonroot = false;  // the paper's deterministic rule below the root
  // Search the considered root actions together: every root action gets a tree of its
  // own, and one step runs a simulation in each tree that is due one. The simulations and
  // the result are the same as without it (the root value can differ in its last bits),
  // in 142 steps instead of 511 for 512 simulations. Each step evaluates `max_considered`
  // positions per root, so this is faster for a few roots and slower for many. PUCT below
  // the root only.
  bool root_parallel = false;
};

// Search with `num_simulations` evaluations per tree; the first expands the root.
//
// `gumbel` (B, A) is the root noise. If omitted it is sampled with
// mx::random::gumbel({B, A}, float32, key), as Python's `mx.random.gumbel(..., key=key)`
// (the same key gives the same noise in C++ and Python).
GumbelResult gumbel_search(const BatchedGame& game, const State& root, const Evaluator& evaluator,
                           int num_simulations, const std::optional<mx::array>& gumbel = std::nullopt,
                           const std::optional<mx::array>& key = std::nullopt,
                           const GumbelOptions& options = {});

}  // namespace maz
