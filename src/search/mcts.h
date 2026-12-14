#pragma once

#include <cstdint>
#include <functional>
#include <optional>

#include "core/game.h"

// Batched AlphaZero-style PUCT search, a port of the research repository's `mcts.py`.
//
// Trees are fixed-shape arrays: node i of every tree is created by simulation i, so a
// search with `num_simulations` simulations needs at most `num_simulations` nodes.
// Semantics match `reference.mcts.run_mcts` exactly, including tie-breaking (with
// dtype float64 on the CPU, bit for bit).
namespace maz {

struct SearchResult {
  mx::array visit_counts;  // (B, A) int32 visits of the root's children
  mx::array root_value;    // (B,) mean root value for the player to move at the root
};

struct SearchOptions {
  double c_puct = 1.25;
  // Precision of the tree statistics. float64 only works on the CPU and is used to
  // compare against the reference bit for bit.
  mx::Dtype dtype = mx::float32;
  // Run tree descent and backup as fused Metal kernels. Needs the GPU as the default
  // device and float32.
  bool use_kernels = false;
};

// Runs PUCT search on a batch of root states, one tree per state. Throws
// std::invalid_argument if a root is terminal, or if use_kernels is set without float32
// and the Metal GPU.
SearchResult search(const BatchedGame& game, const State& root, const Evaluator& evaluator,
                    int num_simulations, const SearchOptions& options = {});

// Uniform priors and the result of one uniformly random playout per state. Draws use an
// MLX key split once per playout ply, as in Python, so the same seed gives the same
// playouts. `game` must outlive the evaluator.
Evaluator random_rollout_evaluator(const BatchedGame& game, uint64_t seed = 0);

// Building blocks shared with gumbel.cpp.
namespace detail {

struct Tree {
  Tree(const State& root, int batch, int nodes, int actions, mx::Dtype dtype);
  std::vector<mx::array> arrays() const;

  State states;          // each (B, N, ...)
  mx::array children;    // (B, N, A) int32, -1 where no child exists
  mx::array legal;       // (B, N, A) bool
  mx::array prior;       // (B, N, A) dtype
  mx::array parent;      // (B, N) int32, -1 for roots and unused slots
  mx::array expanded;    // (B, N) bool
  mx::array visits;      // (B, N) dtype
  mx::array value_sum;   // (B, N) dtype, for the player who chose the action leading here
  mx::array rows;        // (B,) int32, arange(B)
};

// Checks the arguments and allocates a tree with `num_nodes` nodes per root. A finished
// game as a root is an error unless `allow_terminal`: such a tree only ever has its root,
// which every simulation evaluates again.
Tree new_tree(const BatchedGame& game, const State& root, int num_nodes, mx::Dtype dtype,
              bool use_kernels, bool allow_terminal = false);

// Selects the action at `node` (B,) below the root, (B,) int32.
using InteriorAction = std::function<mx::array(const mx::array& node)>;

// Runs simulation `sim` in every tree; simulation 0 expands the root. `root_action`
// (B,) int32 overrides PUCT selection at the root where it is >= 0. Returns the value the
// leaf was evaluated to, for the player to move at the leaf.
//
// With `active` (B,) bool, only those trees change; the others are left as they were (their
// slot `sim` stays unused) and their returned value means nothing. A tree whose root has
// not been expanded yet expands it, at any `sim`.
mx::array simulate(const BatchedGame& game, Tree& tree, int sim, const Evaluator& evaluator,
                   double c_puct, mx::Dtype dtype, bool use_kernels,
                   const std::optional<mx::array>& root_action = std::nullopt,
                   const InteriorAction& interior_action = nullptr,
                   const std::optional<mx::array>& active = std::nullopt);

// Priors (B, A) renormalized over the legal actions (uniform if they sum to 0), and all
// zero where `expand` (B,) is false.
mx::array legal_priors(const mx::array& priors, const mx::array& legal, const mx::array& expand);

// (visits, q) of the given children (B, A); unvisited children have q = 0.
std::pair<mx::array, mx::array> child_stats(const Tree& tree, const mx::array& children);
std::pair<mx::array, mx::array> root_child_stats(const Tree& tree);

// x[rows, index] for x (B, N, ...) and index (B,): (B, ...).
mx::array at_node(const mx::array& x, const mx::array& rows, const mx::array& index);

// A scalar of the given dtype, like a Python float in an MLX expression.
inline mx::array scalar(double value, mx::Dtype dtype) { return mx::array(value, dtype); }

}  // namespace detail

}  // namespace maz
