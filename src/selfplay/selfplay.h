#pragma once

#include <vector>

#include "core/game.h"

namespace maz {

// Maps a batch of non-terminal states to (actions (B,), policy targets (B, A)).
using Actor = std::function<std::pair<mx::array, mx::array>(const State&)>;

// Training samples on the host: `count` rows of observations, policy targets and
// outcomes, each row flattened.
struct Samples {
  int count = 0;
  std::vector<int> obs_shape;  // one observation, e.g. {8, 8, 20}
  int num_actions = 0;
  std::vector<float> obs;      // count x prod(obs_shape)
  std::vector<float> policy;   // count x num_actions
  std::vector<float> z;        // count
};

// Plays `batch_size` games in parallel and restarts each one as it finishes, as the
// research repository's `selfplay.SelfPlay`. Positions are held back until their game
// ends, then released with the final outcome for the player to move in that position.
class SelfPlay {
 public:
  SelfPlay(const BatchedGame& game, int batch_size);

  // Play one move in every game. Returns the samples of games that just ended.
  Samples step(const Actor& actor);

  const State& state() const { return state_; }
  long games_finished() const { return games_finished_; }

 private:
  struct Position {
    std::vector<float> obs;
    std::vector<float> policy;
  };
  const BatchedGame& game_;
  int batch_size_;
  State state_;
  long games_finished_ = 0;
  std::vector<std::vector<Position>> pending_;
};

// state[key] where mask (B,) is true, else other[key], for every key.
State select_state(const mx::array& mask, const State& where_true, const State& where_false);

// Copies a float32-castable array to the host.
std::vector<float> to_host(const mx::array& a);

}  // namespace maz
