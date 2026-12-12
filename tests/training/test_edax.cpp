#include <filesystem>

#include "games/othello/othello.h"
#include "harness.h"
#include "selfplay/arena.h"
#include "training/edax.h"

using namespace maz;

TEST(edax_obf_and_output_parsing) {
  std::vector<int8_t> board(64, 0);
  board[27] = -1;
  board[28] = 1;
  auto obf = to_obf(board.data(), 1);
  CHECK(obf.size() == 67);
  CHECK(obf.substr(27, 2) == "OX");
  CHECK(obf.substr(64) == " X;");
  std::string output =
      "  1|   3   -04   0:00.000   14   d3 C4\n"
      "  2|   3   +02   0:00.000   11   F5\n";
  auto moves = parse_edax_moves(output, 2);
  CHECK(moves.size() == 2 && moves[0] == 2 * 8 + 3 && moves[1] == 4 * 8 + 5);
  bool threw = false;
  try {
    parse_edax_moves(output, 3);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);
}

TEST(edax_plays_legal_moves) {
  auto path = std::filesystem::path(MAZ_RESEARCH_DIR) / "third_party/edax/edax";
  if (!std::filesystem::exists(path)) SKIP("Edax is not built in the research repository");
  Othello game;
  auto result = evaluate(game, edax_agent(1, path.string()), random_agent(game, 0), 8);
  CHECK(result.wins + result.draws + result.losses == 8);
  CHECK(result.wins >= 6);
}
