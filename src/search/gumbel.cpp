#include "search/gumbel.h"

#include "core/profile.h"
#include "search/kernels.h"

#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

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

struct Scores {
  mx::array score, sigma;
};

// gumbel + logits + sigma(completed Q) of the legal root actions with `considered_visit`
// (B,) visits, -inf for the others.
Scores root_scores(const mx::array& gumbel, const mx::array& logits, const mx::array& prior,
                   const mx::array& legal, const mx::array& visits, const mx::array& q,
                   const mx::array& raw_value, const mx::array& considered_visit,
                   const GumbelOptions& options) {
  auto dtype = options.dtype;
  auto sigma = sigma_completed_q(prior, visits, q, raw_value, options.c_visit, options.c_scale);
  auto score = mx::maximum(scalar(kLowScore, dtype), mx::add(mx::add(gumbel, logits), sigma));
  auto allowed = mx::logical_and(legal, mx::equal(visits, mx::expand_dims(considered_visit, 1)));
  return {mx::where(allowed, score, scalar(-kInf, dtype)), sigma};
}

// One step of a root-parallel search for one root.
struct Step {
  int considered_visit;
  // Every action with that many visits gets a simulation. Otherwise only the best one.
  bool all;
};

// The steps that run the simulations of `sequence` for `num_considered` root actions.
//
// The search visits, `sequence.size()` times, the best action among those with the
// sequence's number of visits. Where the sequence asks for as many such visits as there
// are such actions, each gets one whatever the order, so they can run together. Where it
// asks for fewer (the first round after the considered actions were halved), the scores
// change with every simulation and decide which actions those are, so they run one by one.
std::vector<Step> parallel_steps(const std::vector<int>& sequence, int num_considered) {
  std::map<int, int> actions_with{{0, num_considered}};
  std::vector<Step> steps;
  size_t i = 0;
  while (i < sequence.size()) {
    int visit = sequence[i];
    size_t run = 1;
    while (i + run < sequence.size() && sequence[i + run] == visit) ++run;
    int count = actions_with[visit];
    if (count == 0) throw std::logic_error("the visit sequence asks for an action that does not exist");
    bool all = static_cast<int>(run) == count;
    int visited = all ? count : 1;
    steps.push_back({visit, all});
    actions_with[visit] -= visited;
    actions_with[visit + 1] += visited;
    i += visited;
  }
  return steps;
}

// gumbel_search with `root_parallel`. Tree b * m + j searches below the j-th considered
// action of root b, with its child as the tree's root: what the single tree holds below
// that action, so PUCT there sees the same numbers.
GumbelResult root_parallel_search(const BatchedGame& game, const State& root,
                                  const Evaluator& evaluator, int num_simulations,
                                  const mx::array& gumbel, const GumbelOptions& options) {
  const auto dtype = options.dtype;
  if (num_simulations < 1) throw std::invalid_argument("num_simulations must be at least 1");
  if (options.improved_nonroot)
    throw std::invalid_argument("root_parallel searches with PUCT below the root");
  int batch = root.begin()->second.shape(0);
  int num_actions = game.num_actions();
  int m = std::min(options.max_considered, num_actions);

  auto [legal, done, terminal_value] = game.legal_and_terminal(root);
  if (mx::any(done).item<bool>()) throw std::invalid_argument("cannot search from a terminal state");
  auto [priors, values] = evaluator(root);
  auto raw_value = mx::astype(values, dtype);
  auto prior = detail::legal_priors(mx::astype(priors, dtype), legal, mx::ones({batch}, mx::bool_));
  auto logits = mx::log(mx::maximum(prior, scalar(kTiny, dtype)));
  auto gumbel_logits = mx::add(gumbel, logits);

  // The considered actions: unvisited actions all have the same sigma, so the search
  // takes them by gumbel + logits.
  auto order = mx::argsort(mx::negative(mx::where(legal, gumbel_logits, scalar(-kInf, dtype))), -1);
  auto action = mx::astype(mx::slice(order, {0, 0}, {batch, m}), mx::int32);  // (B, m)
  auto num_considered = mx::astype(mx::minimum(mx::array(m), mx::sum(legal, -1)), mx::int32);
  auto valid = mx::less(mx::arange(m), mx::expand_dims(num_considered, 1));  // (B, m)
  // The unused trees of a root with fewer legal actions repeat its best action and never run.
  action = mx::where(valid, action, mx::slice(action, {0, 0}, {batch, 1}));
  mx::eval({num_considered, action, valid, prior, raw_value, gumbel_logits});

  // Each root follows the schedule of its number of considered actions; a root that is
  // through its steps waits for the others.
  std::vector<int32_t> considered(num_considered.data<int32_t>(), num_considered.data<int32_t>() + batch);
  std::map<int, std::vector<Step>> schedule;
  size_t num_steps = 0;
  for (int count : considered) {
    if (!schedule.count(count))
      schedule[count] = parallel_steps(considered_visit_sequence(count, num_simulations - 1), count);
    num_steps = std::max(num_steps, schedule[count].size());
  }

  State child_state;
  {
    auto parent = mx::repeat(mx::arange(batch), m);
    State repeated;
    for (const auto& [key, value] : root) repeated.insert_or_assign(key, mx::take(value, parent, 0));
    child_state = game.step(repeated, mx::reshape(action, {batch * m}));
  }
  auto tree = detail::new_tree(game, child_state, std::max<int>(1, static_cast<int>(num_steps)), dtype,
                               options.use_kernels, true);

  // (visits, q) (B, A) of the root actions, as detail::root_child_stats gives them for one
  // tree. A tree's root has the visits and the value sum of the root's child.
  auto child_visits = [&] {
    auto visits = mx::reshape(mx::slice(tree.visits, {0, 0}, {batch * m, 1}), {batch, m});
    return mx::where(valid, visits, mx::array(0));
  };
  auto child_value_sum = [&] {
    auto sum = mx::reshape(mx::slice(tree.value_sum, {0, 0}, {batch * m, 1}), {batch, m});
    return mx::where(valid, sum, mx::array(0));
  };
  auto stats = [&]() -> std::pair<mx::array, mx::array> {
    auto visits = child_visits();
    auto q = mx::where(mx::greater(visits, mx::array(0)),
                       mx::divide(child_value_sum(), mx::maximum(visits, mx::array(1))), mx::array(0));
    auto zeros = mx::zeros({batch, num_actions}, dtype);
    return {mx::scatter_add_axis(zeros, action, visits, 1), mx::scatter_add_axis(zeros, action, q, 1)};
  };

  for (size_t t = 0; t < num_steps; ++t) {
    std::vector<int32_t> visit(batch, 0);
    std::vector<bool> all(batch, false), running(batch, false);
    bool any_single = false;
    for (int b = 0; b < batch; ++b) {
      const auto& steps = schedule[considered[b]];
      if (t >= steps.size()) continue;
      running[b] = true;
      visit[b] = steps[t].considered_visit;
      all[b] = steps[t].all;
      any_single = any_single || !all[b];
    }
    auto host_bool = [&](const std::vector<bool>& v) {
      std::vector<uint8_t> bytes(v.begin(), v.end());
      return mx::expand_dims(mx::astype(mx::array(bytes.data(), {batch}, mx::uint8), mx::bool_), 1);
    };
    auto considered_visit = mx::array(visit.data(), {batch}, mx::int32);
    auto due = mx::logical_and(
        valid, mx::equal(child_visits(), mx::expand_dims(mx::astype(considered_visit, dtype), 1)));
    if (any_single) {
      auto [visits, q] = stats();
      auto score = root_scores(gumbel, logits, prior, legal, visits, q, raw_value,
                               mx::astype(considered_visit, dtype), options).score;
      auto best = mx::astype(mx::argmax(score, -1), mx::int32);
      due = mx::logical_and(due, mx::logical_or(host_bool(all), mx::equal(action, mx::expand_dims(best, 1))));
    }
    auto active = mx::reshape(mx::logical_and(due, host_bool(running)), {batch * m});
    detail::simulate(game, tree, static_cast<int>(t), evaluator, options.c_puct, dtype,
                     options.use_kernels, std::nullopt, nullptr, active);
  }

  auto [visits, q] = stats();
  auto final_scores = root_scores(gumbel, logits, prior, legal, visits, q, raw_value,
                                  mx::max(visits, -1), options);
  auto improved_policy = mx::softmax(
      mx::where(legal, mx::add(logits, final_scores.sigma), scalar(-kInf, dtype)), -1);
  auto root_visits = mx::add(mx::array(1), mx::sum(visits, -1));
  auto root_sum = mx::add(raw_value, mx::sum(child_value_sum(), -1));
  return {mx::astype(mx::argmax(final_scores.score, -1), mx::int32), improved_policy,
          mx::astype(visits, mx::int32), mx::divide(root_sum, root_visits)};
}

}  // namespace

GumbelResult gumbel_search(const BatchedGame& game, const State& root, const Evaluator& evaluator,
                           int num_simulations, const std::optional<mx::array>& gumbel_noise,
                           const std::optional<mx::array>& key, const GumbelOptions& options) {
  const auto dtype = options.dtype;
  int batch = root.begin()->second.shape(0);
  int num_actions = game.num_actions();
  auto gumbel = mx::astype(
      gumbel_noise ? *gumbel_noise : mx::random::gumbel({batch, num_actions}, mx::float32, key),
      dtype);
  if (options.root_parallel)
    return root_parallel_search(game, root, evaluator, num_simulations, gumbel, options);
  auto tree = detail::new_tree(game, root, num_simulations, dtype, options.use_kernels);
  const auto rows = tree.rows;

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

  if (profile::enabled()) profile::mark("tree allocation", tree.arrays());
  auto raw_value = simulate(0, std::nullopt);
  auto legal = at_node(tree.legal, rows, mx::zeros({batch}, mx::int32));
  auto prior = at_node(tree.prior, rows, mx::zeros({batch}, mx::int32));
  auto logits = mx::log(mx::maximum(prior, scalar(kTiny, dtype)));

  auto scores = [&](const mx::array& considered_visit) -> Scores {
    auto [visits, q] = detail::root_child_stats(tree);
    return root_scores(gumbel, logits, prior, legal, visits, q, raw_value, considered_visit, options);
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
  profile::mark("root setup", {num_considered, gumbel_logits});
  for (int sim = 1; sim < num_simulations; ++sim) {
    std::vector<int32_t> column(m_rows);
    for (int m = 0; m < m_rows; ++m) column[m] = table[static_cast<size_t>(m) * steps + sim - 1];
    auto considered_visit = mx::take(mx::array(column.data(), {m_rows}, mx::int32), num_considered);
    if (options.use_kernels) {
      // One fused kernel instead of some thirty (B, A) operations, which took 15% of a
      // chess search.
      auto root_action = kernels::gumbel_root_action(
          tree.children, tree.visits, tree.value_sum, tree.prior, tree.legal, gumbel_logits,
          raw_value, considered_visit, static_cast<float>(options.c_visit),
          static_cast<float>(options.c_scale));
      profile::mark("root action kernel", {root_action});
      simulate(sim, root_action);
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
  GumbelResult result{mx::astype(mx::argmax(final_scores.score, -1), mx::int32), improved_policy,
                      mx::astype(visits, mx::int32),
                      mx::divide(mx::negative(root_sum), root_visits)};
  profile::mark("final action and policy",
                {result.action, result.improved_policy, result.visit_counts, result.root_value});
  return result;
}

}  // namespace maz
