// Fused Metal descent and backup against the pure-MLX path (tests/test_kernels.py).

#include <stdexcept>

#include "search/kernels.h"
#include "search/mcts.h"
#include "search_test_util.h"

using namespace maz;
using test::DeviceScope;

namespace {

const mx::Device kGpu(mx::Device::gpu);

}  // namespace

TEST(kernels_match_pure_mlx) {
  test::require_metal();
  DeviceScope gpu(kGpu);
  CHECK(kernels::is_available());
  test::Fixture f("search_kernels");
  Connect4 game;
  auto evaluator = test::connect4_evaluator(mx::float32);
  for (int sims : {1, 2, 10, 64, 300}) {
    auto prefix = "pure." + std::to_string(sims);
    auto root = f.state(prefix + ".state");
    auto expected = search(game, root, evaluator, sims);
    // The pure path on the GPU also matches Python's on the GPU.
    CHECK_ARRAY_EQ(expected.visit_counts, f.array(prefix + ".visit_counts"));
    CHECK_ARRAY_EQ(expected.root_value, f.array(prefix + ".root_value"));
    auto result = search(game, root, evaluator, sims, {.use_kernels = true});
    CHECK_ARRAY_EQ(result.visit_counts, expected.visit_counts);
    CHECK_CLOSE(result.root_value, expected.root_value, 1e-5);
  }
}

TEST(kernels_reach_terminal_nodes) {
  test::require_metal();
  DeviceScope gpu(kGpu);
  test::Fixture f("search_kernels");
  Connect4 game;
  // Near the end of the game most simulations hit terminal nodes again.
  auto root = f.state("late.state");
  auto evaluator = test::connect4_evaluator(mx::float32);
  auto expected = search(game, root, evaluator, 200);
  CHECK_ARRAY_EQ(expected.visit_counts, f.array("late.visit_counts"));
  auto result = search(game, root, evaluator, 200, {.use_kernels = true});
  CHECK_ARRAY_EQ(result.visit_counts, expected.visit_counts);
}

TEST(kernels_with_random_rollouts_find_the_win) {
  test::require_metal();
  DeviceScope gpu(kGpu);
  Connect4 game;
  State roots;
  for (const auto& key : {"board", "player", "winner"})
    roots.insert_or_assign(key, mx::concatenate({test::from_moves("121212").at(key),
                                                 test::from_moves("12121").at(key)},
                                                0));
  auto result = search(game, roots, random_rollout_evaluator(game), 400, {.use_kernels = true});
  CHECK_ARRAY_EQ(mx::astype(mx::argmax(result.visit_counts, 1), mx::int32), mx::array({0, 0}));
}

TEST(kernels_reject_float64) {
  Connect4 game;
  bool threw = false;
  try {
    search(game, game.init(1), test::connect4_evaluator(mx::float32), 4,
           {.dtype = mx::float64, .use_kernels = true});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
}
