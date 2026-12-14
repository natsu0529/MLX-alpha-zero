// Gumbel search with Sequential Halving against the research repository
// (tests/test_gumbel.py).

#include "search/gumbel.h"
#include "search/kernels.h"
#include "search/sequential_halving.h"
#include "search_test_util.h"

using namespace maz;
using test::DeviceScope;

namespace {

const mx::Device kCpu(mx::Device::cpu);
const mx::Device kGpu(mx::Device::gpu);

}  // namespace

TEST(sequence_halves_the_considered_actions) {
  // 4 actions once each, then the best 2 twice each.
  CHECK((considered_visit_sequence(4, 8) == std::vector<int>{0, 0, 0, 0, 1, 1, 2, 2}));
  CHECK((considered_visit_sequence(1, 3) == std::vector<int>{0, 1, 2}));
  CHECK(considered_visit_sequence(16, 5).size() == 5);
}

TEST(sequence_matches_oracle) {
  test::Fixture f("search_gumbel");
  for (int m = 0; m <= 16; ++m)
    for (int n : {1, 3, 5, 8, 16, 31, 63, 299}) {
      auto sequence = considered_visit_sequence(m, n);
      CHECK_ARRAY_EQ(mx::array(sequence.data(), {n}, mx::int32),
                     f.array("sequence." + std::to_string(m) + "." + std::to_string(n)));
    }
}

// The oracle checked visit counts and actions against reference.run_gumbel_mcts.
TEST(matches_oracle_in_float64) {
  DeviceScope cpu(kCpu);
  test::Fixture f("search_gumbel");
  Connect4 game;
  auto evaluator = test::connect4_evaluator(mx::float64);
  for (auto [sims, max_considered] : std::vector<std::pair<int, int>>{{1, 16}, {2, 16}, {17, 4}, {64, 16}})
    for (bool nonroot : {false, true}) {
      auto prefix = "f64." + std::to_string(sims) + "." + std::to_string(max_considered) + "." +
                    std::to_string(int(nonroot));
      auto result = gumbel_search(
          game, f.state(prefix + ".state"), evaluator, sims, test::f64(f.array(prefix + ".noise")),
          std::nullopt,
          {.max_considered = max_considered, .dtype = mx::float64, .improved_nonroot = nonroot});
      CHECK_ARRAY_EQ(result.visit_counts, f.array(prefix + ".visit_counts"));
      CHECK_ARRAY_EQ(result.action, f.array(prefix + ".action"));
      // Same MLX operations as the Python search, so even exp and softmax agree exactly.
      CHECK(result.improved_policy.dtype() == mx::float64);
      CHECK_ARRAY_EQ(result.improved_policy, test::f64(f.array(prefix + ".improved_policy")));
      CHECK_ARRAY_EQ(result.root_value, test::f64(f.array(prefix + ".root_value")));
    }
}

TEST(nonroot_rule_changes_the_search_below_identical_root_allocations) {
  DeviceScope cpu(kCpu);
  test::Fixture f("search_gumbel");
  Connect4 game;
  auto evaluator = test::connect4_evaluator(mx::float64);
  auto noise = test::row(test::f64(f.array("f64.64.16.0.noise")), 0);
  auto root = Connect4().init(1);
  auto puct = gumbel_search(game, root, evaluator, 64, noise, std::nullopt, {.dtype = mx::float64});
  auto improved = gumbel_search(game, root, evaluator, 64, noise, std::nullopt,
                                {.dtype = mx::float64, .improved_nonroot = true});
  CHECK_ARRAY_EQ(puct.visit_counts, improved.visit_counts);
  CHECK(!mx::array_equal(puct.root_value, improved.root_value).item<bool>());
}

TEST(samples_noise_from_a_key) {
  DeviceScope cpu(kCpu);
  test::Fixture f("search_gumbel");
  // MLX keys give the same draws in C++ and Python.
  CHECK_ARRAY_EQ(mx::random::gumbel({8, 7}, mx::float32, mx::random::key(0)), f.array("key.noise"));
  Connect4 game;
  auto evaluator = test::connect4_evaluator(mx::float32);
  auto a = gumbel_search(game, game.init(8), evaluator, 16, std::nullopt, mx::random::key(0));
  auto b = gumbel_search(game, game.init(8), evaluator, 16, std::nullopt, mx::random::key(0));
  CHECK_ARRAY_EQ(a.action, b.action);
  CHECK_ARRAY_EQ(mx::sum(a.visit_counts, 1), mx::full({8}, 15, mx::int32));
  CHECK_ARRAY_EQ(a.action, f.array("key.action"));
  CHECK_ARRAY_EQ(a.visit_counts, f.array("key.visit_counts"));
  CHECK_ARRAY_EQ(a.improved_policy, f.array("key.improved_policy"));
}

TEST(gumbel_kernels_match_pure_mlx) {
  test::require_metal();
  DeviceScope gpu(kGpu);
  test::Fixture f("search_gumbel");
  Connect4 game;
  auto evaluator = test::connect4_evaluator(mx::float32);
  auto root = f.state("kernels.state");
  auto noise = f.array("kernels.noise");
  for (bool nonroot : {false, true}) {
    auto expected =
        gumbel_search(game, root, evaluator, 64, noise, std::nullopt, {.improved_nonroot = nonroot});
    auto result = gumbel_search(game, root, evaluator, 64, noise, std::nullopt,
                                {.use_kernels = true, .improved_nonroot = nonroot});
    CHECK_ARRAY_EQ(result.visit_counts, expected.visit_counts);
    CHECK_ARRAY_EQ(result.action, expected.action);
  }
}

// Searching the considered root actions together runs the same simulations, so it has to
// give what the oracle gives for the single tree. The root value is a sum in another order.
TEST(root_parallel_matches_oracle_in_float64) {
  DeviceScope cpu(kCpu);
  test::Fixture f("search_gumbel");
  Connect4 game;
  auto evaluator = test::connect4_evaluator(mx::float64);
  for (auto [sims, max_considered] : std::vector<std::pair<int, int>>{{1, 16}, {2, 16}, {17, 4}, {64, 16}}) {
    auto prefix = "f64." + std::to_string(sims) + "." + std::to_string(max_considered) + ".0";
    auto result = gumbel_search(
        game, f.state(prefix + ".state"), evaluator, sims, test::f64(f.array(prefix + ".noise")),
        std::nullopt, {.max_considered = max_considered, .dtype = mx::float64, .root_parallel = true});
    CHECK_ARRAY_EQ(result.visit_counts, f.array(prefix + ".visit_counts"));
    CHECK_ARRAY_EQ(result.action, f.array(prefix + ".action"));
    CHECK_ARRAY_EQ(result.improved_policy, test::f64(f.array(prefix + ".improved_policy")));
    CHECK_CLOSE(result.root_value, test::f64(f.array(prefix + ".root_value")), 1e-12);
  }
}

TEST(root_parallel_matches_the_single_tree_at_every_budget) {
  DeviceScope cpu(kCpu);
  test::Fixture f("search_gumbel");
  Connect4 game;
  auto evaluator = test::connect4_evaluator(mx::float64);
  auto root = f.state("f64.64.16.0.state");
  auto noise = test::f64(f.array("f64.64.16.0.noise"));
  // Budgets that stop in the middle of a round, and fewer considered actions than legal ones.
  for (int sims : {3, 5, 8, 13, 31, 50, 100, 200})
    for (int max_considered : {2, 3, 4, 16}) {
      GumbelOptions options{.max_considered = max_considered, .dtype = mx::float64};
      auto expected = gumbel_search(game, root, evaluator, sims, noise, std::nullopt, options);
      options.root_parallel = true;
      auto result = gumbel_search(game, root, evaluator, sims, noise, std::nullopt, options);
      CHECK_ARRAY_EQ(result.visit_counts, expected.visit_counts);
      CHECK_ARRAY_EQ(result.action, expected.action);
      CHECK_ARRAY_EQ(result.improved_policy, expected.improved_policy);
      CHECK_CLOSE(result.root_value, expected.root_value, 1e-12);
    }
}

TEST(root_parallel_matches_the_single_tree_with_kernels) {
  test::require_metal();
  DeviceScope gpu(kGpu);
  test::Fixture f("search_gumbel");
  Connect4 game;
  auto evaluator = test::connect4_evaluator(mx::float32);
  auto root = f.state("kernels.state");
  auto noise = f.array("kernels.noise");
  for (int sims : {16, 64, 200}) {
    auto expected = gumbel_search(game, root, evaluator, sims, noise, std::nullopt, {.use_kernels = true});
    auto result = gumbel_search(game, root, evaluator, sims, noise, std::nullopt,
                                {.use_kernels = true, .root_parallel = true});
    CHECK_ARRAY_EQ(result.visit_counts, expected.visit_counts);
    CHECK_ARRAY_EQ(result.action, expected.action);
  }
}
