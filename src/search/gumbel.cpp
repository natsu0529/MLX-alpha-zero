#include "search/gumbel.h"

#include "search/kernels.h"

#include <limits>

#include "search/mcts.h"
#include "search/sequential_halving.h"

namespace maz {

namespace {

using detail::at_node;
using detail::scalar;

constexpr double kTiny = 1e-30;
constexpr double kLowScore = -1e9;
constexpr double kInf = std::numeric_limits<double>::infinity();

mx::array sigma_completed_q(const mx::array& prior, const mx::array& visits, const mx::array& q,
                            const mx::array& raw_value, double c_visit, double c_scale) {
  // Same operation order as reference.gumbel.sigma_completed_q.
  auto dtype = visits.dtype();
  auto visited = mx::greater(visits, mx::array(0));
  auto sum_visits = mx::sum(visits, -1);
  auto sum_probs = mx::sum(mx::where(visited, prior, mx::array(0)), -1);
  auto weighted_q =
      mx::divide(mx::sum(mx::where(visited, mx::multiply(prior, q), mx::array(0)), -1),
                 mx::where(mx::greater(sum_probs, mx::array(0)), sum_probs, mx::array(1)));
  auto mixed_value = mx::divide(mx::add(raw_value, mx::multiply(sum_visits, weighted_q)),
                                mx::add(sum_visits, mx::array(1)));
  auto completed = mx::where(visited, q, mx::expand_dims(mixed_value, 1));
  auto low = mx::min(completed, -1, true);
  auto high = mx::max(completed, -1, true);
  auto normalized = mx::divide(mx::subtract(completed, low),
                               mx::maximum(mx::subtract(high, low), scalar(1e-8, dtype)));
  return mx::multiply(
      mx::multiply(mx::add(scalar(c_visit, dtype), mx::max(visits, -1, true)), scalar(c_scale, dtype)),
      normalized);
}

}  // namespace

GumbelResult gumbel_search(const BatchedGame& game, const State& root, const Evaluator& evaluator,
                           int num_simulations, const std::optional<mx::array>& gumbel_noise,
                           const std::optional<mx::array>& key, const GumbelOptions& options) {
  const auto dtype = options.dtype;
  auto tree = detail::new_tree(game, root, num_simulations, dtype, options.use_kernels);
  const auto rows = tree.rows;
  int batch = rows.shape(0);
  int num_actions = game.num_actions();
  auto gumbel = mx::astype(
      gumbel_noise ? *gumbel_noise : mx::random::gumbel({batch, num_actions}, mx::float32, key),
      dtype);

  std::optional<mx::array> raw_values;
  if (options.improved_nonroot) raw_values = mx::zeros_like(tree.value_sum);

  detail::InteriorAction interior_action = [&](const mx::array& node) {
    auto [visits, q] = detail::child_stats(tree, at_node(tree.children, rows, node));
    auto prior = at_node(tree.prior, rows, node);
    auto legal = at_node(tree.legal, rows, node);
    auto sigma = sigma_completed_q(prior, visits, q, at_node(*raw_values, rows, node),
                                   options.c_visit, options.c_scale);
    auto shift = mx::max(mx::where(legal, sigma, scalar(-kInf, dtype)), -1, true);
    auto weights = mx::where(
        legal, mx::multiply(mx::maximum(prior, scalar(kTiny, dtype)), mx::exp(mx::subtract(sigma, shift))),
        mx::array(0));
    auto policy =
        mx::divide(weights, mx::maximum(mx::sum(weights, -1, true), scalar(kTiny, dtype)));
    auto deficit = mx::subtract(
        policy, mx::divide(visits, mx::add(mx::array(1), mx::sum(visits, -1, true))));
    return mx::astype(mx::argmax(mx::where(legal, deficit, scalar(-kInf, dtype)), -1), mx::int32);
  };

  auto simulate = [&](int sim, const std::optional<mx::array>& root_action) {
    auto value = detail::simulate(game, tree, sim, evaluator, options.c_puct, dtype,
                                  options.use_kernels, root_action,
                                  options.improved_nonroot ? interior_action : nullptr);
    if (raw_values) {
      mx::Shape start{0, sim};
      mx::Shape stop{batch, sim + 1};
      raw_values = mx::slice_update(*raw_values, mx::expand_dims(value, 1), start, stop);
    }
    return value;
  };

  auto raw_value = simulate(0, std::nullopt);
  auto legal = at_node(tree.legal, rows, mx::zeros({batch}, mx::int32));
  auto prior = at_node(tree.prior, rows, mx::zeros({batch}, mx::int32));
  auto logits = mx::log(mx::maximum(prior, scalar(kTiny, dtype)));

  struct Scores {
    mx::array score, sigma;
  };
  auto scores = [&](const mx::array& considered_visit) -> Scores {
    auto [visits, q] = detail::root_child_stats(tree);
    auto sigma = sigma_completed_q(prior, visits, q, raw_value, options.c_visit, options.c_scale);
    auto score = mx::maximum(scalar(kLowScore, dtype), mx::add(mx::add(gumbel, logits), sigma));
    auto allowed =
        mx::logical_and(legal, mx::equal(visits, mx::expand_dims(considered_visit, 1)));
    return {mx::where(allowed, score, scalar(-kInf, dtype)), sigma};
  };

  // Row m is the schedule for trees with m considered actions.
  int m_rows = options.max_considered + 1;
  int steps = num_simulations - 1;
  std::vector<int32_t> table;
  table.reserve(static_cast<size_t>(m_rows) * steps);
  for (int m = 0; m < m_rows; ++m) {
    auto sequence = considered_visit_sequence(m, steps);
    table.insert(table.end(), sequence.begin(), sequence.end());
  }
  auto num_considered = mx::minimum(mx::array(options.max_considered), mx::sum(legal, -1));
  auto gumbel_logits = mx::add(gumbel, logits);
  for (int sim = 1; sim < num_simulations; ++sim) {
    std::vector<int32_t> column(m_rows);
    for (int m = 0; m < m_rows; ++m) column[m] = table[static_cast<size_t>(m) * steps + sim - 1];
    auto considered_visit = mx::take(mx::array(column.data(), {m_rows}, mx::int32), num_considered);
    if (options.use_kernels) {
      // One fused kernel instead of some thirty (B, A) operations, which took 15% of a
      // chess search.
      simulate(sim, kernels::gumbel_root_action(tree.children, tree.visits, tree.value_sum,
                                                tree.prior, tree.legal, gumbel_logits, raw_value,
                                                considered_visit, static_cast<float>(options.c_visit),
                                                static_cast<float>(options.c_scale)));
    } else {
      auto score = scores(considered_visit).score;
      simulate(sim, mx::astype(mx::argmax(score, -1), mx::int32));
    }
  }

  auto [visits, q] = detail::root_child_stats(tree);
  auto final_scores = scores(mx::max(visits, -1));
  auto improved_policy = mx::softmax(
      mx::where(legal, mx::add(logits, final_scores.sigma), scalar(-kInf, dtype)), -1);
  auto root_visits = mx::reshape(mx::slice(tree.visits, {0, 0}, {batch, 1}), {batch});
  auto root_sum = mx::reshape(mx::slice(tree.value_sum, {0, 0}, {batch, 1}), {batch});
  return {mx::astype(mx::argmax(final_scores.score, -1), mx::int32), improved_policy,
          mx::astype(visits, mx::int32), mx::divide(mx::negative(root_sum), root_visits)};
}

}  // namespace maz
