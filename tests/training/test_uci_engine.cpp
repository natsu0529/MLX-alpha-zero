#include <csignal>

#include "harness.h"
#include "training/uci_engine.h"

using namespace maz;

namespace {
const char* kStart = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
}

TEST(uci_position_lists_moves) {
  CHECK(uci_position("8/8 w - - 0 1", {}) == "position fen 8/8 w - - 0 1");
  CHECK(uci_position("x", {"e2e4", "e7e5"}) == "position fen x moves e2e4 e7e5");
}

TEST(uci_engine_restarts_after_a_crash) {
  auto path = find_program("stockfish");
  if (!path) SKIP("stockfish is not installed");
  UciEngine engine(*path, 1600);
  CHECK(engine.best_move(kStart, {"e2e4", "e7e5"}, 20).size() >= 4);
  ::kill(engine.pid(), SIGKILL);
  CHECK(engine.best_move(kStart, {}, 20).size() >= 4);
}
