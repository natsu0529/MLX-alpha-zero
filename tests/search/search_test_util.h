#pragma once

// Helpers shared by the search tests: the deterministic evaluators of the research
// repository's tests, written with the same MLX operations so both sides compute the
// same priors and values.

#include <optional>
#include <string>

#include "games/connect4/connect4.h"
#include "harness.h"

namespace maz::test {

// Sets the default device for one test and restores it afterwards.
class DeviceScope {
 public:
  explicit DeviceScope(mx::Device device) : previous_(mx::default_device()) {
    mx::set_default_device(device);
  }
  ~DeviceScope() { mx::set_default_device(previous_); }

 private:
  mx::Device previous_;
};

inline void require_metal() {
  if (!metal_available()) SKIP("needs the Metal GPU");
}

// float64 fixture arrays are stored as their uint64 bit patterns.
inline mx::array f64(const mx::array& bits) { return mx::view(bits, mx::float64); }

// test_batched_mcts.batched_evaluator (dtype float64) and test_kernels.evaluator
// (float32): priors from the empty squares per column, values from the stones' centrality.
inline Evaluator connect4_evaluator(mx::Dtype dtype) {
  return [dtype](const State& state) -> std::pair<mx::array, mx::array> {
    auto board = mx::astype(state.at("board"), dtype);
    int b = board.shape(0);
    auto player = mx::reshape(mx::astype(state.at("player"), dtype), {b, 1, 1});
    auto empty = mx::sum(mx::equal(board, mx::array(0)), 1);
    auto raw = mx::add(mx::add(mx::array(1), empty),
                       mx::multiply(mx::array(3), mx::equal(mx::arange(7), mx::array(3))));
    auto priors = mx::divide(raw, mx::sum(raw, -1, true));
    auto centrality = mx::astype(mx::array({0, 1, 2, 3, 2, 1, 0}), dtype);
    auto value = mx::clip(
        mx::divide(mx::sum(mx::multiply(mx::multiply(board, player), centrality), {1, 2}),
                   mx::array(32)),
        mx::array(-0.9, dtype), mx::array(0.9, dtype));
    return {priors, value};
  };
}

// The float64 evaluator cast to float32 (test_float32_picks_the_reference_move).
inline Evaluator connect4_evaluator_64_as_32() {
  auto inner = connect4_evaluator(mx::float64);
  return [inner](const State& state) -> std::pair<mx::array, mx::array> {
    auto [priors, value] = inner(state);
    return {mx::astype(priors, mx::float32), mx::astype(value, mx::float32)};
  };
}

// Row i of every array.
inline State row(const State& state, int i) {
  State out;
  for (const auto& [key, value] : state) {
    mx::Shape start(value.ndim(), 0);
    mx::Shape stop = value.shape();
    start[0] = i;
    stop[0] = i + 1;
    out.insert_or_assign(key, mx::slice(value, start, stop));
  }
  return out;
}

inline mx::array row(const mx::array& a, int i) { return row(State{{"a", a}}, i).at("a"); }

// One Connect4 game after the given moves, columns '1'..'7' (reference.from_moves).
inline State from_moves(const std::string& moves) {
  Connect4 game;
  auto state = game.init(1);
  for (char c : moves) state = game.step(state, mx::array({c - '1'}, mx::int32));
  return state;
}

// Same shape and |a - b| <= atol + rtol * |b| in float64 (CHECK_CLOSE works in float32).
inline bool close64(const mx::array& a, const mx::array& b, double rtol, double atol) {
  return a.shape() == b.shape() &&
         mx::allclose(mx::astype(a, mx::float64), mx::astype(b, mx::float64), rtol, atol)
             .item<bool>();
}

}  // namespace maz::test
