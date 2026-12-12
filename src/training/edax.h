#pragma once

#include <string>
#include <vector>

#include "selfplay/arena.h"

namespace maz {

// One position in Edax's OBF format. `board` is 64 squares, +1 black, -1 white.
std::string to_obf(const int8_t* board, int player);

// The move Edax chose for each of `count` positions (`edax -solve` output), as squares
// row * 8 + col.
std::vector<int> parse_edax_moves(const std::string& output, int count);

// Agent that plays Edax's move at search `level`, without its opening book, as the research
// repository's `edax.edax_agent`. Edax (GPL-3.0) is only run as a separate program: each call
// runs it once on all positions of the batch that have a real choice.
Agent edax_agent(int level, const std::string& path, int threads = 1);

// Runs `argv` in `cwd` and returns its stdout; throws if it fails.
std::string run_program(const std::vector<std::string>& argv, const std::string& cwd);

}  // namespace maz
