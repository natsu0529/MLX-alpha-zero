#include "games/chess/chess.h"
#include "games/chess/notation.h"
#include "harness.h"
#include "selfplay/arena.h"
#include "training/stockfish.h"
#include "training/uci_engine.h"

using namespace maz;

namespace {
Board64 board_of(const std::string& fen) { return parse_fen(fen).board; }
}  // namespace

TEST(stockfish_infers_special_moves) {
  struct Case {
    const char* fen;
    const char* uci;
  };
  // Castling, en passant, promotion with capture, and an underpromotion.
  Case cases[] = {
      {"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"},
      {"r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8c8"},
      {"4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"},
      {"1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8q"},
      {"4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8n"},
  };
  for (const auto& c : cases) {
    auto position = parse_fen(c.fen);
    auto after = apply_uci(position.board, c.uci);
    auto move = infer_move(position.board, after, position.player);
    CHECK(move && *move == c.uci);
  }
  CHECK(!infer_move(board_of("4k3/8/8/8/8/8/8/4K3 w - - 0 1"),
                    board_of("4k3/8/8/8/8/8/8/4K3 w - - 0 1"), 1));
}

TEST(stockfish_agent_plays_legal_games) {
  if (!find_program("stockfish")) SKIP("stockfish is not installed");
  if (!test::metal_available()) SKIP("chess rules need Metal");
  Chess game;
  auto opening = random_openings(game, 4, 4, 0);
  auto result = evaluate(game, stockfish_agent(1320, 10, 4), random_agent(game, 1), 8, opening);
  CHECK(result.wins + result.draws + result.losses == 8);
  CHECK(result.wins >= 6);
}
