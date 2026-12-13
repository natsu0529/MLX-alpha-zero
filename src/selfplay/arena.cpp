#include "selfplay/arena.h"

#include <limits>
#include <stdexcept>

#include "selfplay/selfplay.h"

namespace maz {

std::vector<float> play_match(const BatchedGame& game, const Agent& first, const Agent& second,
                              int num_games, const std::optional<State>& start, State* end) {
  State fresh = game.init(num_games);
  State state = start ? *start : fresh;
  std::vector<float> results(num_games, 0.0f);
  std::vector<bool> finished(num_games, false);
  int remaining = num_games;
  for (int ply = 0; remaining > 0; ++ply) {
    std::vector<uint8_t> finished_bytes(finished.begin(), finished.end());
    auto mask = mx::astype(mx::array(finished_bytes.data(), {num_games}, mx::uint8), mx::bool_);
    // Agents cannot act on finished games, so those slots see a fresh board instead.
    State shown = select_state(mask, fresh, state);
    auto actions = (ply % 2 == 0 ? first : second)(shown);
    State stepped = game.step(state, actions);
    state = select_state(mask, state, stepped);
    auto [done, value] = game.terminal(state);
    eval_state(state);
    // `value` is for the player to move next, i.e. the opponent of whoever just moved.
    float mover_sign = ply % 2 == 0 ? 1.0f : -1.0f;
    auto done_host = to_host(done);
    auto values = to_host(value);
    for (int i = 0; i < num_games; ++i) {
      if (done_host[i] != 0.0f && !finished[i]) {
        results[i] = -mover_sign * values[i];
        finished[i] = true;
        --remaining;
      }
    }
  }
  // A finished game's row no longer changes, so `state` holds every final position.
  if (end) *end = state;
  return results;
}

MatchResult evaluate(const BatchedGame& game, const Agent& agent, const Agent& opponent,
                     int num_games, const std::optional<State>& start) {
  int half = num_games / 2;
  auto a = play_match(game, agent, opponent, half, start);
  auto b = play_match(game, opponent, agent, half, start);
  MatchResult result;
  auto count = [&](float r) {
    if (r > 0) ++result.wins;
    else if (r == 0) ++result.draws;
    else ++result.losses;
  };
  for (float r : a) count(r);
  for (float r : b) count(-r);
  return result;
}

Agent random_agent(const BatchedGame& game, uint64_t seed) {
  auto key = std::make_shared<mx::array>(mx::random::key(seed));
  return [&game, key](const State& state) {
    auto [next, subkey] = mx::random::split(*key);
    *key = next;
    auto logits = mx::where(game.legal_mask(state), mx::array(0.0f),
                            mx::array(-std::numeric_limits<float>::infinity()));
    return mx::astype(mx::random::categorical(logits, -1, subkey), mx::int32);
  };
}

State random_openings(const BatchedGame& game, int count, int plies, uint64_t seed) {
  auto agent = random_agent(game, seed);
  State state = game.init(count);
  for (int i = 0; i < plies; ++i) state = game.step(state, agent(state));
  eval_state(state);
  if (mx::any(game.terminal(state).first).item<bool>())
    throw std::invalid_argument("an opening ended the game; use fewer opening plies");
  return state;
}

}  // namespace maz
