#pragma once

#include <string>
#include <tuple>
#include <vector>

#include "core/game.h"

namespace maz {

// Batched chess, a port of the research repository's `games/chess.py`: the same state,
// the same Metal kernels (one GPU thread per game; they need Metal whatever the default
// device) and the same Zobrist keys.
//
// State keys, one row per game:
// - board (B, 64) int8: square `rank * 8 + file` (a1 = 0, h8 = 63); pawn, knight, bishop,
//   rook, queen, king = 1..6, positive for White, negative for Black.
// - player (B,) int8: +1 if White is to move, -1 otherwise.
// - castling (B,) uint8: bits 0-3 for White O-O, White O-O-O, Black O-O, Black O-O-O.
// - en_passant (B,) int8: the square a pawn just skipped, or -1.
// - halfmove (B,) int32: plies since the last capture or pawn move.
// - history (B, kHistory) uint64: keys of the earlier positions since then, oldest first;
//   history_length (B,) int32 of them are used.
// - key (B,) uint64: this position's key; repetitions (B,) int32: how often it occurred
//   before.
//
// Actions follow AlphaZero's 8 x 8 x 73 encoding, seen from the player to move (Black's
// ranks mirrored): action = from_square * 73 + plane. Planes 0-55 are queen-like moves
// (N, NE, E, SE, S, SW, W, NW x distance 1-7, promotion to a queen included), 56-63
// knight moves, 64-72 underpromotions (file change -1, 0, +1 x knight, bishop, rook).
//
// Draws a player could claim apply automatically: threefold repetition, 100 plies without
// a capture or pawn move, insufficient material. A finished game has no legal actions.
class Chess : public BatchedGame {
 public:
  static constexpr int kPlanes = 73;
  static constexpr int kNumActions = 64 * kPlanes;
  // Earlier positions remembered for repetitions (the 50-move rule ends a game first).
  static constexpr int kHistory = 100;
  static constexpr const char* kStartFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

  Chess();

  int num_actions() const override { return kNumActions; }
  // 6 own and 6 opponent piece planes, then: repeated position, own and opponent castling
  // rights (king side, queen side), en passant square, plies since the last capture or
  // pawn move / 100, and White to move.
  std::array<int, 3> observation_shape() const override { return {8, 8, 20}; }

  State init(int batch_size) const override;
  // (B, 8, 8, 20) float32 from the player to move's view: Black's ranks mirrored.
  mx::array observe(const State& state) const override;
  // (B, 4672) bool. Empty for finished games.
  mx::array legal_mask(const State& state) const override;
  // An illegal action gives a meaningless state (but never throws).
  State step(const State& state, const mx::array& actions) const override;
  std::pair<mx::array, mx::array> terminal(const State& state) const override;
  // One kernel call for all three.
  std::tuple<mx::array, mx::array, mx::array> legal_and_terminal(const State& state) const override {
    return analyze(state, true);
  }

  // A batched state from FEN strings (move counters optional), equal to Python's
  // `Chess().from_reference([reference.chess.from_fen(f) for f in fens])`: no earlier
  // positions. Throws std::invalid_argument on a malformed FEN.
  State from_fens(const std::vector<std::string>& fens) const;

 private:
  std::tuple<mx::array, mx::array, mx::array> analyze(const State& state, bool write_mask) const;

  mx::array zobrist_;
  State initial_;
};

namespace chess_detail {
// The Metal sources, verbatim from the research repository (checked by the tests).
const std::string& kernel_header();
const std::string& analyze_source();
const std::string& step_source();
}  // namespace chess_detail

}  // namespace maz
