#include "games/connect4/connect4.h"

namespace maz {

namespace {

constexpr int R = Connect4::kRows;
constexpr int C = Connect4::kCols;

// stones[:, r0:r0+rows, c0:c0+cols]
mx::array window(const mx::array& stones, int r0, int c0, int rows, int cols) {
  int b = stones.shape(0);
  return mx::slice(stones, {0, r0, c0}, {b, r0 + rows, c0 + cols});
}

// (B, R, C) bool -> (B,) whether any four in a row exists.
mx::array has_four(const mx::array& s) {
  auto run = [&](int dr, int dc, int r0, int c0, int rows, int cols) {
    auto all = window(s, r0, c0, rows, cols);
    for (int k = 1; k < 4; ++k)
      all = mx::logical_and(all, window(s, r0 + k * dr, c0 + k * dc, rows, cols));
    return mx::any(all, std::vector<int>{1, 2});
  };
  auto horizontal = run(0, 1, 0, 0, R, C - 3);
  auto vertical = run(1, 0, 0, 0, R - 3, C);
  auto up_right = run(1, 1, 0, 0, R - 3, C - 3);
  auto up_left = run(1, -1, 0, 3, R - 3, C - 3);
  return mx::logical_or(mx::logical_or(horizontal, vertical), mx::logical_or(up_right, up_left));
}

}  // namespace

State Connect4::init(int batch_size) const {
  return {
      {"board", mx::zeros({batch_size, R, C}, mx::int8)},
      {"player", mx::ones({batch_size}, mx::int8)},
      {"winner", mx::zeros({batch_size}, mx::int8)},
  };
}

mx::array Connect4::observe(const State& state) const {
  const auto& board = state.at("board");
  int b = board.shape(0);
  auto relative = mx::multiply(board, mx::reshape(state.at("player"), {b, 1, 1}));
  return mx::astype(mx::stack({mx::equal(relative, mx::array(1)), mx::equal(relative, mx::array(-1))}, -1),
                    mx::float32);
}

mx::array Connect4::legal_mask(const State& state) const {
  const auto& board = state.at("board");
  int b = board.shape(0);
  auto top = mx::reshape(mx::slice(board, {0, R - 1, 0}, {b, R, C}), {b, C});
  auto running = mx::reshape(mx::equal(state.at("winner"), mx::array(0)), {b, 1});
  return mx::logical_and(mx::equal(top, mx::array(0)), running);
}

State Connect4::step(const State& state, const mx::array& actions) const {
  const auto& board = state.at("board");
  const auto& player = state.at("player");
  int b = board.shape(0);
  auto heights = mx::sum(mx::not_equal(board, mx::array(0)), 1);  // (B, C)
  auto row = mx::take_along_axis(heights, mx::reshape(actions, {b, 1}), 1);  // (B, 1)
  auto rows = mx::reshape(mx::arange(R), {1, R, 1});
  auto cols = mx::reshape(mx::arange(C), {1, 1, C});
  auto placed = mx::logical_and(mx::equal(rows, mx::reshape(row, {b, 1, 1})),
                                mx::equal(cols, mx::reshape(actions, {b, 1, 1})));
  auto player3 = mx::reshape(player, {b, 1, 1});
  auto next = mx::where(placed, player3, board);
  // No four existed before this move, so any four of the mover's colour is new.
  auto wins = has_four(mx::equal(next, player3));
  auto winner = mx::where(wins, player, mx::zeros_like(player));
  return {{"board", next}, {"player", mx::negative(player)}, {"winner", winner}};
}

std::pair<mx::array, mx::array> Connect4::terminal(const State& state) const {
  const auto& board = state.at("board");
  int b = board.shape(0);
  auto won = mx::not_equal(state.at("winner"), mx::array(0));
  auto top = mx::reshape(mx::slice(board, {0, R - 1, 0}, {b, R, C}), {b, C});
  auto full = mx::all(mx::not_equal(top, mx::array(0)), 1);
  auto value = mx::where(won, mx::array(-1.0f), mx::array(0.0f));
  return {mx::logical_or(won, full), value};
}

std::optional<Symmetries> Connect4::symmetries() const {
  Symmetries s;
  s.count = 2;
  for (int k = 0; k < 2; ++k)
    for (int r = 0; r < R; ++r)
      for (int c = 0; c < C; ++c) s.squares.push_back(r * C + (k == 0 ? c : C - 1 - c));
  for (int k = 0; k < 2; ++k)
    for (int c = 0; c < C; ++c) s.actions.push_back(k == 0 ? c : C - 1 - c);
  return s;
}

}  // namespace maz
