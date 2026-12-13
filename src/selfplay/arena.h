#pragma once

#include <memory>

#include "core/game.h"

namespace maz {

// Maps a batch of non-terminal states to actions (B,) int32.
using Agent = std::function<mx::array(const State&)>;

struct MatchResult {
  int wins = 0, draws = 0, losses = 0;
  // Mean result in [0, 1]: a win counts 1 and a draw 0.5.
  double score() const { return (wins + 0.5 * draws) / (wins + draws + losses); }
};

// Play `num_games` games in parallel. Returns +1 / 0 / -1 per game for `first`. The games
// begin at `start` (`first` to move) or at the starting position.
// `end`, if given, receives the position each game ended in.
std::vector<float> play_match(const BatchedGame& game, const Agent& first, const Agent& second,
                              int num_games, const std::optional<State>& start = std::nullopt,
                              State* end = nullptr);

// `agent` against `opponent`, half the games with each side moving first. `start` holds
// `num_games / 2` positions; each is played once with each side to move.
MatchResult evaluate(const BatchedGame& game, const Agent& agent, const Agent& opponent,
                     int num_games, const std::optional<State>& start = std::nullopt);

// Uniformly random legal moves, from mx::random keys split off `seed` as in Python.
Agent random_agent(const BatchedGame& game, uint64_t seed = 0);

// `count` positions after `plies` uniformly random moves each, to start matches from.
State random_openings(const BatchedGame& game, int count, int plies, uint64_t seed = 0);

}  // namespace maz
