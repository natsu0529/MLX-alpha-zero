#pragma once

#include <array>
#include <optional>
#include <string>

#include "selfplay/arena.h"

namespace maz {

using Board64 = std::array<int8_t, 64>;  // a1 = 0, h8 = 63; +white / -black; 1 pawn ... 6 king

// The board after a legal UCI move (castling, en passant, promotion).
Board64 apply_uci(Board64 board, const std::string& uci);

// The UCI move `player` made to turn `before` into `after`, if one move explains it.
std::optional<std::string> infer_move(const Board64& before, const Board64& after, int player);

// Agent that plays Stockfish's move, as the research repository's
// `stockfish.stockfish_agent`: each position is searched for `movetime_ms`, the batch is
// spread over `processes` single-threaded engines, and each game is sent as its first FEN
// plus the moves since (inferred from board changes), so Stockfish sees repetitions.
// Stockfish is GPL-3.0 and only ever run as a separate program.
Agent stockfish_agent(std::optional<int> elo = std::nullopt, int movetime_ms = 100,
                      int processes = 8, const std::string& program = "stockfish");

}  // namespace maz
