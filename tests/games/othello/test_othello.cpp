#include "games/othello/othello.h"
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

// Runs the rules on `device`, restoring the previous default device afterwards.
struct OnDevice {
  mx::Device previous;
  explicit OnDevice(mx::Device device) : previous(mx::default_device()) {
    mx::set_default_device(device);
  }
  ~OnDevice() { mx::set_default_device(previous); }
};

// Replays the oracle's random games and compares every array after every ply. Finished
// games keep getting arbitrary actions, so the meaningless states after them must match
// too.
void check_oracle_games(mx::Device device) {
  OnDevice on(device);
  test::Fixture f("othello_games");
  Othello game;
  auto stacked = f.state("state");
  auto actions = f.array("actions");
  int plies = actions.shape(0);
  int batch = actions.shape(1);

  State state = game.init(batch);
  for (int t = 0; t <= plies; ++t) {
    auto expected = state_at(stacked, t);
    CHECK(state.size() == expected.size());
    for (const auto& [key, value] : expected) {
      CHECK(state.at(key).dtype() == value.dtype());
      CHECK_ARRAY_EQ(state.at(key), value);
    }
    CHECK_ARRAY_EQ(game.observe(state), at(f.array("observe"), t));
    auto legal = game.legal_mask(state);
    CHECK(legal.dtype() == mx::bool_);
    CHECK_ARRAY_EQ(mx::astype(legal, mx::uint8), at(f.array("legal"), t));
    auto [done, value] = game.terminal(state);
    CHECK(value.dtype() == mx::float32);
    CHECK_ARRAY_EQ(mx::astype(done, mx::uint8), at(f.array("done"), t));
    CHECK_ARRAY_EQ(value, at(f.array("value"), t));
    auto boards = game.boards(state);
    CHECK(boards.dtype() == mx::int8);
    CHECK_ARRAY_EQ(boards, at(f.array("boards"), t));
    if (t < plies) state = game.step(state, at(actions, t));
  }
}

// Number of move sequences of each length from the starting position (passes count as
// moves), as the research repository's test_batched_othello.py.
const std::vector<int> kPerft = {1, 4, 12, 56, 244, 1396, 8200, 55092};

void check_perft(mx::Device device) {
  OnDevice on(device);
  Othello game;
  State state = game.init(1);
  for (size_t depth = 0; depth < kPerft.size(); ++depth) {
    CHECK(state.at("own").shape(0) == kPerft[depth]);
    if (depth + 1 == kPerft.size()) break;
    auto legal = mx::astype(game.legal_mask(state), mx::uint8);
    mx::eval(legal);
    const uint8_t* data = legal.data<uint8_t>();
    int n = legal.shape(0), a = legal.shape(1);
    std::vector<int32_t> index, action;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < a; ++j)
        if (data[i * a + j]) {
          index.push_back(i);
          action.push_back(j);
        }
    int m = static_cast<int>(index.size());
    auto rows = mx::array(index.data(), {m}, mx::int32);
    State parents;
    for (const auto& [key, value] : state) parents.insert_or_assign(key, mx::take(value, rows, 0));
    state = game.step(parents, mx::array(action.data(), {m}, mx::int32));
    eval_state(state);
  }
}

}  // namespace

TEST(othello_matches_oracle_games_cpu) { check_oracle_games(mx::Device::cpu); }

TEST(othello_matches_oracle_games_gpu) {
  if (!test::metal_available()) SKIP("Metal is not available");
  check_oracle_games(mx::Device::gpu);
}

TEST(othello_perft_cpu) { check_perft(mx::Device::cpu); }

TEST(othello_perft_gpu) {
  if (!test::metal_available()) SKIP("Metal is not available");
  check_perft(mx::Device::gpu);
}

TEST(othello_symmetries_match_oracle) {
  test::Fixture f("othello_games");
  auto s = Othello().symmetries().value();
  CHECK(s.count == 8);
  CHECK_ARRAY_EQ(mx::array(s.squares.data(), {s.count, 64}, mx::int32), f.array("symmetries.squares"));
  CHECK_ARRAY_EQ(mx::array(s.actions.data(), {s.count, 65}, mx::int32), f.array("symmetries.actions"));
}

// from_boards inverts boards on the oracle's positions. Plies before any game ends:
// arbitrary actions after the end can put discs of both colours on one square, which a
// board cannot represent.
TEST(othello_from_boards_round_trips) {
  test::Fixture f("othello_games");
  Othello game;
  auto stacked = f.state("state");
  auto boards = f.array("boards");
  std::vector<mx::Device> devices = {mx::Device::cpu};
  if (test::metal_available()) devices.push_back(mx::Device::gpu);
  for (auto device : devices) {
    OnDevice on(device);
    for (int t : {0, 1, 20, 45, 59}) {
      auto expected = state_at(stacked, t);
      auto state = game.from_boards(at(boards, t), expected.at("player"));
      for (const auto& [key, value] : expected) {
        CHECK(state.at(key).dtype() == value.dtype());
        CHECK_ARRAY_EQ(state.at(key), value);
      }
    }
  }
}
