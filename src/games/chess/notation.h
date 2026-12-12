#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "core/game.h"

namespace maz {

// One chess position on the CPU, with the same fields as a row of a `Chess` state
// (see chess.h) plus the full move number of a FEN.
struct ChessPosition {
  std::array<int8_t, 64> board{};
  int player = 1;        // +1 White, -1 Black
  uint8_t castling = 0;  // bits: White O-O, White O-O-O, Black O-O, Black O-O-O
  int en_passant = -1;   // square skipped by the last double pawn step, or -1
  int halfmove = 0;
  int fullmove = 1;
};

// `reference.chess.from_fen`: the move counters are optional (default 0 1). Throws
// std::invalid_argument on a malformed FEN.
ChessPosition parse_fen(const std::string& fen);
// `reference.chess.to_fen`.
std::string to_fen(const ChessPosition& position);
// The Zobrist key of `reference.chess._position_key` (pieces, player to move, castling
// rights, and the en passant square only if a capture onto it is legal), as the Metal
// kernels compute it.
uint64_t zobrist_key(const ChessPosition& position);

// Row `index` of a batched chess state (fullmove 1).
ChessPosition position_at(const State& state, int index);
// The FEN of every position of a batched chess state, with move number 1, as
// `stockfish.state_fens`.
std::vector<std::string> state_fens(const State& state);

// The action index of a UCI move such as `e2e4`, `e1g1` or `e7e8n` played by `player`,
// from its geometry alone (no legality check), as `chessbench.move_action`. Throws
// std::invalid_argument if the text is not a move the encoding can express.
int uci_to_action(const std::string& uci, int player);
// The UCI move of a legal `action` in `position`, as `reference.chess.action_to_uci`
// (a pawn reaching the last rank without an underpromotion promotes to a queen, `q`).
// Only the geometry is checked: throws std::invalid_argument if the action leaves the
// board or starts on an empty square.
std::string action_to_uci(const ChessPosition& position, int action);
std::string action_to_uci(const State& state, int index, int action);

}  // namespace maz
