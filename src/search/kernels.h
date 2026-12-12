#pragma once

#include <optional>

#include "core/game.h"

// Fused Metal kernels for the data-dependent loops of batched MCTS, as the research
// repository's `kernels.py`. One GPU thread handles one tree, so walking down a tree and
// walking back up are a single dispatch each instead of one group of MLX ops per tree
// level. float32 only.
namespace maz::kernels {

// Metal is available and the default device is the GPU.
bool is_available();

struct Descent {
  mx::array leaf;        // (B,) int32
  mx::array new_parent;  // (B,) int32
  mx::array new_action;  // (B,) int32
};

// PUCT walk from every root to where it leaves the tree.
//
// `root_action` (B,) int32 overrides selection at the root where it is >= 0.
//
// Trees that need a new node have leaf == sim and new_parent >= 0. Trees that reached a
// terminal node again have that node as the leaf and new_parent == -1.
Descent descend(const mx::array& children, const mx::array& legal, const mx::array& prior,
                const mx::array& expanded, const mx::array& visits, const mx::array& value_sum,
                int sim, float c_puct, const std::optional<mx::array>& root_action = std::nullopt);

// Adds one visit along every leaf-to-root path. Returns the new (visits, value_sum).
std::pair<mx::array, mx::array> backup(const mx::array& parent, const mx::array& visits,
                                       const mx::array& value_sum, const mx::array& leaf,
                                       const mx::array& value);

// The root action of one Gumbel simulation: the legal root action with `considered_visit`
// visits that has the highest gumbel + logits + sigma(completed Q), lowest index on ties
// (0 when there is none). The same formulas as `sigma_completed_q` and `scores` in
// gumbel.cpp, in one kernel with a threadgroup per tree. Sums run in a different order
// than MLX's, so scores can differ in the last bits. `gumbel_logits` (B, A), `raw_value`
// (B,), `considered_visit` (B,) int32; the rest are the tree's arrays.
mx::array gumbel_root_action(const mx::array& children, const mx::array& visits,
                             const mx::array& value_sum, const mx::array& prior,
                             const mx::array& legal, const mx::array& gumbel_logits,
                             const mx::array& raw_value, const mx::array& considered_visit,
                             float c_visit, float c_scale);

}  // namespace maz::kernels
