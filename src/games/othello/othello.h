#pragma once

#include "core/game.h"

namespace maz {

// Batched Othello on bitboards, a port of the research repository's `games/othello.py`,
// with the same rules as `reference.Othello`.
//
// State keys: own and opp (B,) uint64, the discs of the player to move and of the
// opponent, with bit `row * 8 + col` for each square; player (B,) int8, +1 if the first
// player (black) is to move and -1 otherwise. Action 64 is an explicit pass, so players
// always alternate.
class Othello : public BatchedGame {
 public:
  static constexpr int kSize = 8;
  static constexpr int kPass = kSize * kSize;

  int num_actions() const override { return kPass + 1; }
  std::array<int, 3> observation_shape() const override { return {kSize, kSize, 2}; }

  State init(int batch_size) const override;
  // Planes: the player to move's discs, then the opponent's.
  mx::array observe(const State& state) const override;
  // (B, 65) bool. The pass is legal only if it is the only move. Empty when done.
  mx::array legal_mask(const State& state) const override;
  // Plays `actions` (B,) in every game. An illegal action gives a meaningless state.
  State step(const State& state, const mx::array& actions) const override;
  // Value is for the player to move: the sign of the disc margin, 0 if not done.
  std::pair<mx::array, mx::array> terminal(const State& state) const override;
  // The 8 rotations and reflections of the board, numbered as `reference.Othello`
  // (np.rot90 by k for k < 4, then their transposes). The pass maps to itself.
  std::optional<Symmetries> symmetries() const override;

  // (B, 8, 8) int8 boards as in `reference.OthelloState`: +1 black, -1 white.
  mx::array boards(const State& state) const;
  // The inverse of `boards`, replacing Python's `from_reference`: (B, 8, 8) boards
  // (+1 black, -1 white, any integer dtype) and (B,) player to move (+1 or -1).
  State from_boards(const mx::array& boards, const mx::array& player) const;
};

}  // namespace maz
