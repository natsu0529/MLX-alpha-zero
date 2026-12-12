#include <cstring>

#include "games/chess/chess.h"
#include "games/chess/notation.h"
#include "games/chess/zobrist_table.h"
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

// np.packbits(mask, axis=-1) (big-endian bits) back to a (..., 4672) uint8 mask.
mx::array unpack(const mx::array& bits) {
  auto shifts = mx::arange(7, -1, -1, mx::uint8);
  auto expanded = mx::bitwise_and(mx::right_shift(mx::expand_dims(bits, -1), shifts), mx::array(1, mx::uint8));
  auto shape = bits.shape();
  shape.back() *= 8;
  return mx::reshape(expanded, shape);
}

// Rows of a (N, width) zero-padded uint8 array as strings.
std::vector<std::string> strings(const mx::array& a) {
  auto c = mx::contiguous(mx::astype(a, mx::uint8));
  c.eval();
  int n = c.shape(0), width = c.shape(1);
  const uint8_t* data = c.data<uint8_t>();
  std::vector<std::string> out;
  for (int i = 0; i < n; i++) {
    const char* row = reinterpret_cast<const char*>(data + i * width);
    out.emplace_back(row, strnlen(row, width));
  }
  return out;
}

template <typename T>
std::vector<T> values(const mx::array& a) {
  auto c = mx::contiguous(a);
  c.eval();
  return std::vector<T>(c.data<T>(), c.data<T>() + c.size());
}

void require_metal() {
  if (!test::metal_available()) SKIP("chess rules run as Metal kernels");
}

void check_state(const State& state, const State& expected) {
  CHECK(state.size() == expected.size());
  for (const auto& [key, value] : expected) {
    auto actual = state.at(key);
    CHECK(actual.dtype() == value.dtype());
    CHECK_ARRAY_EQ(actual, value);
  }
}

// Rows `rows` of every array of a state.
State take_rows(const State& state, const mx::array& rows) {
  State out;
  for (const auto& [key, value] : state) out.insert_or_assign(key, mx::take(value, rows, 0));
  return out;
}

}  // namespace

TEST(chess_kernel_sources_and_zobrist_match_oracle) {
  test::Fixture f("chess_games");
  CHECK(chess_detail::kernel_header() == f.meta("kernel_header"));
  CHECK(chess_detail::analyze_source() == f.meta("analyze_source"));
  CHECK(chess_detail::step_source() == f.meta("step_source"));
  auto zobrist = mx::array(chess_detail::kZobrist, {chess_detail::kZobristSize}, mx::uint64);
  CHECK_ARRAY_EQ(zobrist, f.array("zobrist"));
}

// Replays the oracle's random games and compares every array after every ply.
TEST(chess_matches_oracle_games) {
  require_metal();
  test::Fixture f("chess_games");
  Chess game;
  auto stacked = f.state("state");
  auto actions = f.array("actions");
  auto legal = f.array("legal_bits");
  auto observe = f.array("observe");
  auto fens = f.array("fens");
  int observe_every = std::stoi(f.meta("observe_every"));
  int history_every = std::stoi(f.meta("history_every"));
  int plies = actions.shape(0);

  State state = game.from_fens(strings(f.array("start_fens")));
  for (int t = 0; t <= plies; ++t) {
    for (const auto& [key, value] : stacked) {
      if (key == "history") {
        if (t % history_every == 0) CHECK_ARRAY_EQ(state.at(key), at(value, t / history_every));
      } else {
        CHECK(state.at(key).dtype() == value.dtype());
        CHECK_ARRAY_EQ(state.at(key), at(value, t));
      }
    }
    CHECK_ARRAY_EQ(mx::astype(game.legal_mask(state), mx::uint8), unpack(at(legal, t)));
    auto [done, value] = game.terminal(state);
    CHECK_ARRAY_EQ(mx::astype(done, mx::uint8), at(f.array("done"), t));
    CHECK_ARRAY_EQ(value, at(f.array("value"), t));
    if (t % observe_every == 0) CHECK_ARRAY_EQ(game.observe(state), at(observe, t / observe_every));
    CHECK(state_fens(state) == strings(at(fens, t)));
    if (t < plies) state = game.step(state, at(actions, t));
  }
}

TEST(chess_init_is_the_starting_position) {
  Chess game;
  auto state = game.init(3);
  check_state(state, game.from_fens({Chess::kStartFen, Chess::kStartFen, Chess::kStartFen}));
  test::Fixture f("chess_positions");
  CHECK(strings(f.array("fens"))[0] == Chess::kStartFen);
  for (const auto& [key, value] : f.state("state")) CHECK_ARRAY_EQ(at(state.at(key), 0), at(value, 0));
}

// States built from FENs on the CPU equal the oracle's `from_reference`.
TEST(chess_from_fens_matches_oracle) {
  test::Fixture f("chess_positions");
  Chess game;
  auto state = game.from_fens(strings(f.array("fens")));
  check_state(state, f.state("state"));
  CHECK(state_fens(state) == strings(f.array("fens_out")));
}

TEST(chess_fen_positions_match_oracle) {
  require_metal();
  test::Fixture f("chess_positions");
  Chess game;
  auto state = game.from_fens(strings(f.array("fens")));
  CHECK_ARRAY_EQ(mx::astype(game.legal_mask(state), mx::uint8), unpack(f.array("legal_bits")));
  auto [done, value] = game.terminal(state);
  CHECK_ARRAY_EQ(mx::astype(done, mx::uint8), f.array("done"));
  CHECK_ARRAY_EQ(value, f.array("value"));
  CHECK_ARRAY_EQ(game.observe(state), f.array("observe"));
}

TEST(chess_fen_round_trip) {
  test::Fixture f("chess_positions");
  for (const auto& fen : strings(f.array("fens"))) {
    auto text = to_fen(parse_fen(fen));
    // Missing move counters default to 0 1.
    CHECK(text == fen || text == fen + " 0 1");
  }
  // FENs of positions reached in random games (move number 1) round-trip through a
  // batched state.
  Chess game;
  auto fens = strings(f.array("moves.fens"));
  CHECK(fens.size() > 300);
  auto out = state_fens(game.from_fens(fens));
  CHECK(out.size() == fens.size());
  int unchanged = 0;
  for (size_t i = 0; i < fens.size(); i++) {
    auto p = parse_fen(fens[i]);
    p.fullmove = 1;
    CHECK(out[i] == to_fen(p));
    unchanged += out[i] == fens[i];
  }
  CHECK(unchanged > 300);  // the positions from random games already have move number 1
  bool threw = false;
  try {
    parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP w KQkq - 0 1");
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
}

// Every legal move of many positions: action <-> UCI as the reference, and the batched
// legal masks hold exactly these actions.
TEST(chess_uci_round_trip) {
  test::Fixture f("chess_positions");
  auto fens = strings(f.array("moves.fens"));
  auto index = values<int32_t>(f.array("moves.index"));
  auto action = values<int32_t>(f.array("moves.action"));
  auto uci = strings(f.array("moves.uci"));
  CHECK(action.size() > 5000);
  std::vector<ChessPosition> positions;
  for (const auto& fen : fens) positions.push_back(parse_fen(fen));
  int promotions = 0, castles = 0;
  for (size_t i = 0; i < action.size(); i++) {
    const auto& p = positions[index[i]];
    if (uci_to_action(uci[i], p.player) != action[i] || action_to_uci(p, action[i]) != uci[i])
      throw test::Failure(fens[index[i]] + ": " + uci[i] + " / " + std::to_string(action[i]) + " -> " +
                          std::to_string(uci_to_action(uci[i], p.player)) + " / " + action_to_uci(p, action[i]));
    promotions += uci[i].size() == 5;
    castles += uci[i] == "e1g1" || uci[i] == "e1c1" || uci[i] == "e8g8" || uci[i] == "e8c8";
  }
  CHECK(promotions > 0 && castles > 0);

  if (!test::metal_available()) return;
  Chess game;
  auto state = game.from_fens(fens);
  auto mask = values<bool>(mx::astype(game.legal_mask(state), mx::bool_));
  std::vector<uint8_t> expected(mask.size(), 0);
  for (size_t i = 0; i < action.size(); i++) expected[static_cast<size_t>(index[i]) * Chess::kNumActions + action[i]] = 1;
  for (size_t i = 0; i < mask.size(); i++) CHECK(static_cast<uint8_t>(mask[i]) == expected[i]);
  // The batched state's view of a row gives the same UCI text.
  CHECK(action_to_uci(state, index[0], action[0]) == uci[0]);
}

TEST(chess_threefold_repetition_ends_the_game) {
  require_metal();
  Chess game;
  auto state = game.init(1);
  const char* moves[] = {"g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"};
  for (const char* move : moves) {
    int player = mx::astype(state.at("player"), mx::int32).item<int32_t>();
    state = game.step(state, mx::array({uci_to_action(move, player)}));
  }
  CHECK(state.at("repetitions").item<int32_t>() == 2);
  auto [done, value] = game.terminal(state);
  CHECK(done.item<bool>());
  CHECK(value.item<float>() == 0.0f);
  CHECK(!mx::any(game.legal_mask(state)).item<bool>());
}

// Published perft counts (chessprogramming.org/Perft_Results) with the batched rules.
TEST(chess_perft) {
  require_metal();
  Chess game;
  struct Case {
    const char* fen;
    std::vector<int64_t> counts;
  };
  std::vector<Case> cases = {
      {Chess::kStartFen, {20, 400, 8902, 197281}},
      {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", {48, 2039, 97862}},
      {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", {14, 191, 2812, 43238}},
      {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", {6, 264, 9467}},
      {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", {44, 1486, 62379}},
      {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", {46, 2079, 89890}},
  };
  for (const auto& c : cases) {
    auto state = game.from_fens({c.fen});
    for (size_t depth = 0; depth < c.counts.size(); ++depth) {
      auto mask = values<bool>(game.legal_mask(state));
      std::vector<int32_t> rows, actions;
      for (size_t i = 0; i < mask.size(); i++) {
        if (!mask[i]) continue;
        rows.push_back(static_cast<int32_t>(i / Chess::kNumActions));
        actions.push_back(static_cast<int32_t>(i % Chess::kNumActions));
      }
      if (static_cast<int64_t>(actions.size()) != c.counts[depth])
        throw test::Failure(std::string(c.fen) + " depth " + std::to_string(depth + 1) + ": " +
                            std::to_string(actions.size()) + " != " + std::to_string(c.counts[depth]));
      if (depth + 1 == c.counts.size()) break;
      int n = static_cast<int>(actions.size());
      state = game.step(take_rows(state, mx::array(rows.data(), {n}, mx::int32)),
                        mx::array(actions.data(), {n}, mx::int32));
    }
  }
}
