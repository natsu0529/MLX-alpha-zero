#include "games/chess/chess.h"
#include "harness.h"
#include "search/gumbel.h"
#include "selfplay/arena.h"
#include "training/agents.h"

using namespace maz;

// The Metal kernels (descent with 32 lanes per tree, the Gumbel root action) against the
// pure-MLX search on a game with 4,672 actions; Connect4's 7 actions leave most lanes idle.
TEST(chess_gumbel_kernels_match_pure_mlx) {
  if (!use_search_kernels()) SKIP("needs the Metal GPU device");
  Chess game;
  mx::random::seed(0);
  AlphaZeroNet net(NetConfig{game.observation_shape(), game.num_actions(), 16, 1});
  net.eval();
  NetEvaluator inference(game, net, "mps32");
  auto evaluator = inference.evaluator();
  auto state = random_openings(game, 32, 20, 3);
  for (bool noise : {true, false}) {
    std::optional<mx::array> gumbel;
    if (!noise) gumbel = mx::zeros({32, game.num_actions()});
    auto key = mx::random::key(5);
    auto expected = gumbel_search(game, state, evaluator, 32, gumbel, key, {.use_kernels = false});
    auto result = gumbel_search(game, state, evaluator, 32, gumbel, key, {.use_kernels = true});
    CHECK_ARRAY_EQ(result.visit_counts, expected.visit_counts);
    CHECK_ARRAY_EQ(result.action, expected.action);
  }
}

// One tree per considered root action against the single tree: the same simulations, in
// fewer steps. Late positions have root actions that end the game.
TEST(chess_root_parallel_matches_the_single_tree) {
  if (!use_search_kernels()) SKIP("needs the Metal GPU device");
  Chess game;
  mx::random::seed(0);
  AlphaZeroNet net(NetConfig{game.observation_shape(), game.num_actions(), 16, 1});
  net.eval();
  NetEvaluator inference(game, net, "mps32");
  auto evaluator = inference.evaluator();
  for (int plies : {4, 40, 90}) {
    auto state = random_openings(game, 8, plies, 3);
    auto gumbel = mx::zeros({8, game.num_actions()});
    for (int sims : {16, 32, 128}) {
      auto expected = gumbel_search(game, state, evaluator, sims, gumbel, std::nullopt, {.use_kernels = true});
      auto result = gumbel_search(game, state, evaluator, sims, gumbel, std::nullopt,
                                  {.use_kernels = true, .root_parallel = true});
      CHECK_ARRAY_EQ(result.visit_counts, expected.visit_counts);
      CHECK_ARRAY_EQ(result.action, expected.action);
      CHECK_CLOSE(result.root_value, expected.root_value, 1e-4);
    }
  }
}
