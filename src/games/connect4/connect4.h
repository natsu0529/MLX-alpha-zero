#pragma once

#include "core/game.h"

namespace maz {

// Batched Connect4, a port of the research repository's `games/connect4.py`.
//
// State keys: board (B, 6, 7) int8 with row 0 at the bottom, +1 for the first player and
// -1 for the second; player (B,) int8, the player to move; winner (B,) int8, the player
// who just completed four in a row, or 0.
class Connect4 : public BatchedGame {
 public:
  static constexpr int kRows = 6;
  static constexpr int kCols = 7;

  int num_actions() const override { return kCols; }
  std::array<int, 3> observation_shape() const override { return {kRows, kCols, 2}; }

  State init(int batch_size) const override;
  // Planes: the player to move's stones, then the opponent's.
  mx::array observe(const State& state) const override;
  // Empty for finished games.
  mx::array legal_mask(const State& state) const override;
  // A full column leaves the board unchanged.
  State step(const State& state, const mx::array& actions) const override;
  std::pair<mx::array, mx::array> terminal(const State& state) const override;
  // The identity and the left-right mirror.
  std::optional<Symmetries> symmetries() const override;
};

}  // namespace maz
