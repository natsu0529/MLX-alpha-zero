#include "games/connect4/connect4.h"
#include "harness.h"

using namespace maz;

namespace {

// Element t of a (T, ...) fixture array.
mx::array at(const mx::array& a, int t) {
  auto start = mx::Shape(a.ndim(), 0);
  auto stop = a.shape();
  start[0] = t;
  stop[0] = t + 1;
  return mx::squeeze(mx::slice(a, start, stop), 0);
}

State state_at(const State& stacked, int t) {
  State s;
  for (const auto& [key, value] : stacked) s.insert_or_assign(key, at(value, t));
  return s;
}

}  // namespace

// Replays the oracle's random games and compares every array after every ply.
TEST(connect4_matches_oracle_games) {
  test::Fixture f("connect4_games");
  Connect4 game;
  auto stacked = f.state("state");
  auto actions = f.array("actions");
  int plies = actions.shape(0);
  int batch = actions.shape(1);

  State state = game.init(batch);
  for (int t = 0; t <= plies; ++t) {
    auto expected = state_at(stacked, t);
    for (const auto& [key, value] : expected) CHECK_ARRAY_EQ(state.at(key), value);
    CHECK_ARRAY_EQ(game.observe(state), at(f.array("observe"), t));
    CHECK_ARRAY_EQ(mx::astype(game.legal_mask(state), mx::uint8), at(f.array("legal"), t));
    auto [done, value] = game.terminal(state);
    CHECK_ARRAY_EQ(mx::astype(done, mx::uint8), at(f.array("done"), t));
    CHECK_ARRAY_EQ(value, at(f.array("value"), t));
    if (t < plies) state = game.step(state, at(actions, t));
  }
}

TEST(connect4_symmetries_match_oracle) {
  test::Fixture f("connect4_games");
  auto s = Connect4().symmetries().value();
  CHECK_ARRAY_EQ(mx::array(s.squares.data(), {s.count, 42}, mx::int32), f.array("symmetries.squares"));
  CHECK_ARRAY_EQ(mx::array(s.actions.data(), {s.count, 7}, mx::int32), f.array("symmetries.actions"));
}
