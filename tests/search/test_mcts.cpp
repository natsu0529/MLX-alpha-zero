// Batched PUCT search against the research repository (tests/test_batched_mcts.py).

#include <set>
#include <stdexcept>

#include "search/mcts.h"
#include "search_test_util.h"

using namespace maz;
using test::DeviceScope;

namespace {

const mx::Device kCpu(mx::Device::cpu);

}  // namespace

TEST(evaluators_match_oracle) {
  DeviceScope cpu(kCpu);
  test::Fixture f("search_mcts");
  auto root = f.state("eval.state");
  auto [p64, v64] = test::connect4_evaluator(mx::float64)(root);
  CHECK_ARRAY_EQ(p64, f.array("eval.f64.priors"));
  CHECK(v64.dtype() == mx::float64);
  CHECK_ARRAY_EQ(v64, test::f64(f.array("eval.f64.values")));
  auto [p32, v32] = test::connect4_evaluator(mx::float32)(root);
  CHECK_ARRAY_EQ(p32, f.array("eval.f32.priors"));
  CHECK_ARRAY_EQ(v32, f.array("eval.f32.values"));
}

// The oracle checked these against reference.run_mcts bit for bit.
TEST(matches_oracle_exactly_in_float64) {
  DeviceScope cpu(kCpu);
  test::Fixture f("search_mcts");
  Connect4 game;
  for (int sims : {1, 2, 10, 64, 300}) {
    auto prefix = "f64." + std::to_string(sims);
    auto result = search(game, f.state(prefix + ".state"), test::connect4_evaluator(mx::float64),
                         sims, {.dtype = mx::float64});
    CHECK_ARRAY_EQ(result.visit_counts, f.array(prefix + ".visit_counts"));
    CHECK(result.root_value.dtype() == mx::float64);
    CHECK_ARRAY_EQ(result.root_value, test::f64(f.array(prefix + ".root_value")));
  }
}

TEST(trees_in_a_batch_are_independent) {
  DeviceScope cpu(kCpu);
  test::Fixture f("search_mcts");
  Connect4 game;
  auto root = f.state("independent.state");
  auto evaluator = test::connect4_evaluator(mx::float64);
  auto together = search(game, root, evaluator, 100, {.dtype = mx::float64});
  for (int i = 0; i < 8; ++i) {
    auto alone = search(game, test::row(root, i), evaluator, 100, {.dtype = mx::float64});
    CHECK_ARRAY_EQ(test::row(together.visit_counts, i), alone.visit_counts);
  }
}

TEST(float32_matches_oracle_and_picks_the_reference_move) {
  DeviceScope cpu(kCpu);
  test::Fixture f("search_mcts");
  Connect4 game;
  auto result = search(game, f.state("f32.state"), test::connect4_evaluator_64_as_32(), 200);
  CHECK_ARRAY_EQ(result.visit_counts, f.array("f32.visit_counts"));
  CHECK_ARRAY_EQ(result.root_value, f.array("f32.root_value"));
  CHECK_ARRAY_EQ(mx::astype(mx::argmax(result.visit_counts, -1), mx::int32),
                 f.array("f32.reference_action"));
}

TEST(visit_counts_add_up) {
  DeviceScope cpu(kCpu);
  test::Fixture f("search_mcts");
  Connect4 game;
  auto result = search(game, game.init(4), random_rollout_evaluator(game), 50);
  CHECK_ARRAY_EQ(mx::sum(result.visit_counts, 1), mx::full({4}, 49, mx::int32));
  // Same MLX keys, same playouts.
  CHECK_ARRAY_EQ(result.visit_counts, f.array("rollout_init.visit_counts"));
}

TEST(random_rollouts_find_wins_and_blocks) {
  DeviceScope cpu(kCpu);
  test::Fixture f("search_mcts");
  Connect4 game;
  // Take the win, block the loss, and two forced wins (from moves 121212, 12121, 4455,
  // 121556556; see test_reference_mcts.py).
  std::vector<std::set<int>> winning = {{0}, {0}, {2, 5}, {3}};
  auto result = search(game, f.state("rollout.state"), random_rollout_evaluator(game), 1500);
  auto best = mx::astype(mx::argmax(result.visit_counts, -1), mx::int32);
  for (int i = 0; i < 4; ++i) CHECK(winning[i].count(test::row(best, i).item<int32_t>()));
  CHECK_ARRAY_EQ(result.visit_counts, f.array("rollout.visit_counts"));
  CHECK_ARRAY_EQ(result.root_value, f.array("rollout.root_value"));
}

TEST(rejects_terminal_root) {
  Connect4 game;
  bool threw = false;
  try {
    search(game, test::from_moves("1212121"), random_rollout_evaluator(game), 10);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
}
