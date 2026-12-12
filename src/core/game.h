#pragma once

#include <array>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <mlx/mlx.h>

namespace maz {

namespace mx = mlx::core;

// A batched state: named arrays that all share a leading batch dimension. Same keys
// and dtypes as the research repository's `games/*.py`.
using State = std::map<std::string, mx::array>;

// The transformations that leave a game's rules unchanged, the identity first.
// Under symmetry k, square j of the transformed observation is square
// squares[k * num_squares + j] of the original (all planes alike), and action j of the
// transformed policy is action actions[k * num_actions + j] of the original.
struct Symmetries {
  int count = 0;
  std::vector<int32_t> squares;  // count x (height * width)
  std::vector<int32_t> actions;  // count x num_actions
};

// Batched rules, as `games/base.py`'s `BatchedGame`. Values are for the player to move.
// `step` may get illegal actions or finished games; callers discard those results, so
// it must not throw.
class BatchedGame {
 public:
  virtual ~BatchedGame() = default;

  virtual int num_actions() const = 0;
  // (height, width, planes) of one observation.
  virtual std::array<int, 3> observation_shape() const = 0;

  // `batch_size` games at the starting position.
  virtual State init(int batch_size) const = 0;
  // (B, height, width, planes) float32 network input, from the player to move's view.
  virtual mx::array observe(const State& state) const = 0;
  // (B, num_actions) bool.
  virtual mx::array legal_mask(const State& state) const = 0;
  virtual State step(const State& state, const mx::array& actions) const = 0;
  // (done, value): (B,) bool and (B,) float32 value for the player to move, 0 if not done.
  virtual std::pair<mx::array, mx::array> terminal(const State& state) const = 0;

  // (legal mask, done, value) in one call, for games that compute them together (chess
  // does: one kernel call instead of two per search simulation).
  virtual std::tuple<mx::array, mx::array, mx::array> legal_and_terminal(const State& state) const {
    auto [done, value] = terminal(state);
    return {legal_mask(state), done, value};
  }

  virtual std::optional<Symmetries> symmetries() const { return std::nullopt; }
};

// Maps a batch of states to (priors (B, A) float, values (B,) float) for the player to move.
using Evaluator = std::function<std::pair<mx::array, mx::array>(const State&)>;

// Evaluates every array of a state.
inline void eval_state(const State& state) {
  std::vector<mx::array> arrays;
  for (const auto& [key, array] : state) arrays.push_back(array);
  mx::eval(arrays);
}

}  // namespace maz
