#include "games/othello/othello.h"

namespace maz {

namespace {

constexpr int N = Othello::kSize;
constexpr int P = Othello::kPass;

mx::array u64(uint64_t value) { return mx::array(value, mx::uint64); }

const mx::array& zero() {
  static const mx::array a = u64(0);
  return a;
}
const mx::array& one() {
  static const mx::array a = u64(1);
  return a;
}
const mx::array& squares() {
  static const mx::array a = mx::astype(mx::arange(P), mx::uint64);
  return a;
}

constexpr uint64_t kAll = 0xFFFFFFFFFFFFFFFFull;
constexpr uint64_t kInnerColumns = 0x7E7E7E7E7E7E7E7Eull;

// (shift towards higher bits?, distance, squares a line may pass through). Lines that
// change column may not pass through the edge columns, which stops them wrapping around.
struct Direction {
  bool left;
  mx::array distance;
  mx::array passable;
};

const std::vector<Direction>& directions() {
  static const std::vector<Direction> d = [] {
    std::vector<Direction> out;
    const std::pair<uint64_t, uint64_t> lines[] = {
        {1, kInnerColumns}, {7, kInnerColumns}, {9, kInnerColumns}, {8, kAll}};
    for (const auto& [distance, passable] : lines)
      for (bool left : {true, false}) out.push_back({left, u64(distance), u64(passable)});
    return out;
  }();
  return d;
}

mx::array shift(const mx::array& bits, bool left, const mx::array& distance) {
  return left ? mx::left_shift(bits, distance) : mx::right_shift(bits, distance);
}

// Unbroken run of opponent discs next to `start` in one direction (at most 6).
mx::array line(const mx::array& start, const mx::array& opp, const Direction& d) {
  auto through = mx::bitwise_and(opp, d.passable);
  auto run = mx::bitwise_and(through, shift(start, d.left, d.distance));
  for (int i = 0; i < N - 3; ++i)
    run = mx::bitwise_or(run, mx::bitwise_and(through, shift(run, d.left, d.distance)));
  return run;
}

// (B,) uint64: empty squares where the owner of `own` would flip at least one disc.
mx::array placements(const mx::array& own, const mx::array& opp) {
  auto empty = mx::bitwise_invert(mx::bitwise_or(own, opp));
  auto result = mx::zeros_like(own);
  for (const auto& d : directions()) {
    auto run = line(own, opp, d);
    result = mx::bitwise_or(result, mx::bitwise_and(shift(run, d.left, d.distance), empty));
  }
  return result;
}

// (B,) uint64: opponent discs flipped when the owner of `own` places `disc`.
mx::array flips(const mx::array& own, const mx::array& opp, const mx::array& disc) {
  auto result = mx::zeros_like(own);
  for (const auto& d : directions()) {
    auto run = line(disc, opp, d);
    auto closed = mx::not_equal(mx::bitwise_and(shift(run, d.left, d.distance), own), zero());
    result = mx::bitwise_or(result, mx::where(closed, run, zero()));
  }
  return result;
}

// (B,) uint64 -> (B, 64) bool, one entry per square.
mx::array bits(const mx::array& bitboard) {
  auto column = mx::expand_dims(bitboard, 1);
  return mx::not_equal(mx::bitwise_and(mx::right_shift(column, squares()), one()), zero());
}

}  // namespace

State Othello::init(int batch_size) const {
  uint64_t black = (uint64_t{1} << (3 * N + 4)) | (uint64_t{1} << (4 * N + 3));
  uint64_t white = (uint64_t{1} << (3 * N + 3)) | (uint64_t{1} << (4 * N + 4));
  return {
      {"own", mx::broadcast_to(u64(black), {batch_size})},
      {"opp", mx::broadcast_to(u64(white), {batch_size})},
      {"player", mx::ones({batch_size}, mx::int8)},
  };
}

mx::array Othello::observe(const State& state) const {
  auto planes = mx::stack({bits(state.at("own")), bits(state.at("opp"))}, -1);
  return mx::astype(mx::reshape(planes, {-1, N, N, 2}), mx::float32);
}

mx::array Othello::legal_mask(const State& state) const {
  const auto& own = state.at("own");
  const auto& opp = state.at("opp");
  auto moves = placements(own, opp);
  auto can_pass =
      mx::logical_and(mx::equal(moves, zero()), mx::not_equal(placements(opp, own), zero()));
  return mx::concatenate({bits(moves), mx::expand_dims(can_pass, 1)}, 1);
}

State Othello::step(const State& state, const mx::array& actions) const {
  const auto& own = state.at("own");
  const auto& opp = state.at("opp");
  auto is_pass = mx::greater_equal(actions, mx::array(P));
  auto square = mx::astype(mx::where(is_pass, mx::array(0), actions), mx::uint64);
  auto disc = mx::where(is_pass, zero(), mx::left_shift(one(), square));
  auto flipped = flips(own, opp, disc);
  return {
      {"own", mx::bitwise_and(opp, mx::bitwise_invert(flipped))},
      {"opp", mx::bitwise_or(mx::bitwise_or(own, disc), flipped)},
      {"player", mx::negative(state.at("player"))},
  };
}

std::pair<mx::array, mx::array> Othello::terminal(const State& state) const {
  const auto& own = state.at("own");
  const auto& opp = state.at("opp");
  auto done = mx::logical_and(mx::equal(placements(own, opp), zero()),
                              mx::equal(placements(opp, own), zero()));
  auto margin = mx::subtract(mx::sum(bits(own), 1), mx::sum(bits(opp), 1));
  auto value = mx::astype(mx::where(done, mx::sign(margin), mx::array(0)), mx::float32);
  return {done, value};
}

mx::array Othello::boards(const State& state) const {
  auto relative = mx::subtract(mx::astype(bits(state.at("own")), mx::int8),
                               mx::astype(bits(state.at("opp")), mx::int8));
  const auto& player = state.at("player");
  return mx::multiply(mx::reshape(relative, {-1, N, N}),
                      mx::reshape(player, {player.shape(0), 1, 1}));
}

State Othello::from_boards(const mx::array& boards, const mx::array& player) const {
  int b = boards.shape(0);
  auto flat = mx::reshape(mx::astype(boards, mx::int8), {b, P});
  auto mover = mx::reshape(mx::astype(player, mx::int8), {b, 1});
  auto weights = mx::left_shift(one(), squares());
  auto pack = [&](const mx::array& discs) {
    return mx::sum(mx::where(discs, weights, zero()), 1);
  };
  return {
      {"own", pack(mx::equal(flat, mover))},
      {"opp", pack(mx::equal(flat, mx::negative(mover)))},
      {"player", mx::reshape(mover, {b})},
  };
}

std::optional<Symmetries> Othello::symmetries() const {
  // np.rot90(m)[i][j] == m[j][N - 1 - i].
  auto rot90 = [](const std::vector<int32_t>& m) {
    std::vector<int32_t> r(P);
    for (int i = 0; i < N; ++i)
      for (int j = 0; j < N; ++j) r[i * N + j] = m[j * N + (N - 1 - i)];
    return r;
  };
  auto transpose = [](const std::vector<int32_t>& m) {
    std::vector<int32_t> t(P);
    for (int i = 0; i < N; ++i)
      for (int j = 0; j < N; ++j) t[i * N + j] = m[j * N + i];
    return t;
  };
  std::vector<std::vector<int32_t>> boards;
  std::vector<int32_t> board(P);
  for (int i = 0; i < P; ++i) board[i] = i;
  for (int k = 0; k < 4; ++k) {
    boards.push_back(board);
    board = rot90(board);
  }
  for (int k = 0; k < 4; ++k) boards.push_back(transpose(boards[k]));

  Symmetries s;
  s.count = static_cast<int>(boards.size());
  for (const auto& m : boards) s.squares.insert(s.squares.end(), m.begin(), m.end());
  for (const auto& m : boards) {
    s.actions.insert(s.actions.end(), m.begin(), m.end());
    s.actions.push_back(P);
  }
  return s;
}

}  // namespace maz
