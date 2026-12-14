#include "search/mcts.h"

#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>

#include "core/profile.h"
#include "search/kernels.h"

namespace maz {

namespace detail {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

// The shape of x without its first two axes.
std::vector<mx::array> values_of(const State& state) {
  std::vector<mx::array> out;
  for (const auto& [key, value] : state) out.push_back(value);
  return out;
}

mx::Shape trailing(const mx::array& x) { return mx::Shape(x.shape().begin() + 2, x.shape().end()); }

// (B, rest...) -> (B, 1, ..., 1, rest...) with `ones` unit axes after the batch axis: the
// update shape MLX scatter wants for `ones` (B,) index arrays into axes 0..ones-1.
mx::array scatter_updates(const mx::array& v, int ones, mx::Dtype dtype) {
  mx::Shape shape{v.shape(0)};
  for (int i = 0; i < ones; ++i) shape.push_back(1);
  shape.insert(shape.end(), v.shape().begin() + 1, v.shape().end());
  return mx::reshape(mx::astype(v, dtype), shape);
}

// x.at[rows, index].add(v). Adding into slots that still hold their initial value lets
// MLX update the buffer in place; assigning (x[i] = v) copies the whole array.
mx::array add_at(const mx::array& x, const mx::array& rows, const mx::array& index,
                 const mx::array& v) {
  return mx::scatter_add(x, {rows, index}, scatter_updates(v, 2, x.dtype()), {0, 1});
}

// x[rows, index] = v.
mx::array set_at(const mx::array& x, const mx::array& rows, const mx::array& index,
                 const mx::array& v) {
  return mx::scatter(x, {rows, index}, scatter_updates(v, 2, x.dtype()), {0, 1});
}

// x[:, column] = v for x (B, N, rest...) and v (B, rest...).
mx::array set_column(const mx::array& x, int column, const mx::array& v) {
  mx::Shape start(x.ndim(), 0);
  mx::Shape stop = x.shape();
  start[1] = column;
  stop[1] = column + 1;
  return mx::slice_update(x, mx::expand_dims(mx::astype(v, x.dtype()), 1), start, stop);
}

// x[:, column] for x (B, N, rest...).
mx::array column(const mx::array& x, int column) {
  mx::Shape start(x.ndim(), 0);
  mx::Shape stop = x.shape();
  start[1] = column;
  stop[1] = column + 1;
  return mx::squeeze(mx::slice(x, start, stop), 1);
}

// x[rows, node, action] for x (B, N, A): (B,).
mx::array at_action(const mx::array& x, const mx::array& rows, const mx::array& node,
                    const mx::array& action) {
  int b = rows.shape(0);
  return mx::reshape(mx::gather(x, {rows, node, action}, {0, 1, 2}, {1, 1, 1}), {b});
}

State state_at(const Tree& tree, const mx::array& index) {
  State state;
  for (const auto& [key, value] : tree.states)
    state.insert_or_assign(key, at_node(value, tree.rows, index));
  return state;
}

mx::array select(const Tree& tree, const mx::array& node, double c_puct) {
  const auto& rows = tree.rows;
  int b = rows.shape(0);
  auto dtype = tree.visits.dtype();
  auto [child_visits, q] = child_stats(tree, at_node(tree.children, rows, node));
  auto sqrt_n = mx::reshape(mx::sqrt(at_node(tree.visits, rows, node)), {b, 1});
  // Same operation order as the reference so float64 results match exactly.
  auto score = mx::add(
      q, mx::divide(mx::multiply(mx::multiply(scalar(c_puct, dtype), at_node(tree.prior, rows, node)),
                                 sqrt_n),
                    mx::add(mx::array(1), child_visits)));
  score = mx::where(at_node(tree.legal, rows, node), score, scalar(-kInf, dtype));
  // argmax returns the first maximum, matching the reference's lowest-index tie-break.
  return mx::astype(mx::argmax(score, -1), mx::int32);
}

struct Walk {
  mx::array node, new_parent, new_action;
};

// Walks down every tree until the walk leaves it or reaches a terminal node. Trees that
// need a new node have new_parent >= 0; the others stopped at the terminal node `node`.
Walk descend(const Tree& tree, double c_puct, const std::optional<mx::array>& root_action,
             const InteriorAction& interior_action) {
  const auto& rows = tree.rows;
  int b = rows.shape(0);
  auto node = mx::zeros({b}, mx::int32);
  auto active = at_node(tree.expanded, rows, node);
  auto new_parent = mx::full({b}, -1, mx::int32);
  auto new_action = mx::zeros({b}, mx::int32);
  // MLX has no while_loop inside graphs, so the depth loop runs on the host.
  bool at_root = true;
  while (true) {
    auto action = interior_action && !at_root ? interior_action(node) : select(tree, node, c_puct);
    if (at_root && root_action)
      action = mx::where(mx::greater_equal(*root_action, mx::array(0)), *root_action, action);
    at_root = false;
    auto child = at_action(tree.children, rows, node, action);
    auto leaves = mx::logical_and(active, mx::less(child, mx::array(0)));
    new_parent = mx::where(leaves, node, new_parent);
    new_action = mx::where(leaves, action, new_action);
    auto down = mx::logical_and(active, mx::greater_equal(child, mx::array(0)));
    node = mx::where(down, child, node);
    active = mx::logical_and(down, at_node(tree.expanded, rows, node));
    if (!mx::any(active).item<bool>()) break;
  }
  return {node, new_parent, new_action};
}

// Creates node `sim` in the trees that left the tree. Returns the leaf per tree.
mx::array add_node(const BatchedGame& game, Tree& tree, int sim, const mx::array& node,
                   const mx::array& new_parent, const mx::array& new_action) {
  const auto& rows = tree.rows;
  auto created = mx::greater_equal(new_parent, mx::array(0));
  auto parent = mx::maximum(new_parent, mx::array(0));
  // Trees that did not create a node leave slot `sim` unused, so writing it is harmless.
  auto child_state = game.step(state_at(tree, parent), new_action);
  for (auto& [key, value] : tree.states) value = set_column(value, sim, child_state.at(key));
  // The slot is still -1 where a node is created, so adding sim + 1 writes sim. See
  // evaluate_and_expand for why this adds instead of assigning.
  auto increment = mx::where(created, mx::array(sim + 1), mx::array(0));
  tree.children = mx::scatter_add(tree.children, {rows, parent, new_action},
                                  scatter_updates(increment, 3, mx::int32), {0, 1, 2});
  tree.parent = set_column(tree.parent, sim, mx::where(created, new_parent, mx::array(-1)));
  return mx::where(created, mx::array(sim), node);
}

// Priors renormalized over the legal actions (uniform if they sum to 0), and all zero
// where `expand` is false. Compiled so the elementwise passes over (B, A) fuse.
std::vector<mx::array> legal_priors_impl(const std::vector<mx::array>& inputs) {
  const auto& priors = inputs[0];
  const auto& legal = inputs[1];
  const auto& expand = inputs[2];
  auto masked = mx::where(legal, priors, mx::array(0));
  auto total = mx::sum(masked, -1, true);
  auto uniform = mx::divide(mx::astype(legal, priors.dtype()),
                            mx::maximum(mx::sum(legal, -1, true), mx::array(1)));
  auto positive = mx::greater(total, mx::array(0));
  auto normalized =
      mx::where(positive, mx::divide(masked, mx::where(positive, total, mx::array(1))), uniform);
  return {mx::where(mx::expand_dims(expand, 1), normalized, mx::array(0))};
}

mx::array evaluate_and_expand(const BatchedGame& game, Tree& tree, const mx::array& leaf,
                              const State& leaf_state, const Evaluator& evaluator,
                              mx::Dtype dtype, const std::optional<mx::array>& active) {
  const auto& rows = tree.rows;
  auto [legal, done, terminal_value] = game.legal_and_terminal(leaf_state);
  profile::mark("legal moves and terminal check", {legal, done, terminal_value});
  auto [priors, values] = evaluator(leaf_state);
  profile::mark("network", {priors, values});
  auto value = mx::where(done, mx::astype(terminal_value, dtype), mx::astype(values, dtype));

  auto expand = mx::logical_not(done);
  // An inactive tree's leaf can be a node that is expanded already; writing nothing
  // leaves it as it is.
  if (active) expand = mx::logical_and(expand, *active);
  auto new_prior = legal_priors(mx::astype(priors, dtype), legal, expand);

  // A leaf is either new or terminal, so an expanded leaf still has all-zero prior and
  // legal rows, and adding writes the values. Adding lets MLX update the buffer in place;
  // assigning copies the whole (B, N, A) array, which for chess's 4,672 actions took
  // most of the search time.
  tree.prior = add_at(tree.prior, rows, leaf, new_prior);
  tree.legal = add_at(tree.legal, rows, leaf, mx::logical_and(mx::expand_dims(expand, 1), legal));
  tree.expanded =
      set_at(tree.expanded, rows, leaf, mx::logical_or(at_node(tree.expanded, rows, leaf), expand));
  return value;
}

void backup(Tree& tree, const mx::array& leaf, mx::array value) {
  const auto& rows = tree.rows;
  auto node = leaf;
  while (true) {
    auto valid = mx::greater_equal(node, mx::array(0));
    auto index = mx::maximum(node, mx::array(0));
    tree.value_sum =
        add_at(tree.value_sum, rows, index, mx::where(valid, mx::negative(value), mx::array(0)));
    tree.visits = add_at(tree.visits, rows, index, mx::astype(valid, tree.visits.dtype()));
    value = mx::negative(value);
    node = mx::where(valid, at_node(tree.parent, rows, index), mx::array(-1));
    if (!mx::any(mx::greater_equal(node, mx::array(0))).item<bool>()) break;
  }
}

}  // namespace

mx::array legal_priors(const mx::array& priors, const mx::array& legal, const mx::array& expand) {
  static const auto compiled = mx::compile(legal_priors_impl);
  return compiled({priors, legal, expand})[0];
}

mx::array at_node(const mx::array& x, const mx::array& rows, const mx::array& index) {
  mx::Shape slice_sizes{1, 1};
  auto rest = trailing(x);
  slice_sizes.insert(slice_sizes.end(), rest.begin(), rest.end());
  mx::Shape out{rows.shape(0)};
  out.insert(out.end(), rest.begin(), rest.end());
  return mx::reshape(mx::gather(x, {rows, index}, {0, 1}, slice_sizes), out);
}

Tree::Tree(const State& root, int batch, int nodes, int actions, mx::Dtype dtype)
    : children(mx::full({batch, nodes, actions}, -1, mx::int32)),
      legal(mx::zeros({batch, nodes, actions}, mx::bool_)),
      prior(mx::zeros({batch, nodes, actions}, dtype)),
      parent(mx::full({batch, nodes}, -1, mx::int32)),
      expanded(mx::zeros({batch, nodes}, mx::bool_)),
      visits(mx::zeros({batch, nodes}, dtype)),
      value_sum(mx::zeros({batch, nodes}, dtype)),
      rows(mx::arange(batch)) {
  for (const auto& [key, value] : root) {
    mx::Shape shape{batch, nodes};
    shape.insert(shape.end(), value.shape().begin() + 1, value.shape().end());
    states.insert_or_assign(key, set_column(mx::zeros(shape, value.dtype()), 0, value));
  }
}

std::vector<mx::array> Tree::arrays() const {
  std::vector<mx::array> out;
  for (const auto& [key, value] : states) out.push_back(value);
  out.insert(out.end(), {children, legal, prior, parent, expanded, visits, value_sum});
  return out;
}

Tree new_tree(const BatchedGame& game, const State& root, int num_nodes, mx::Dtype dtype,
              bool use_kernels, bool allow_terminal) {
  if (use_kernels && (dtype != mx::float32 || !kernels::is_available()))
    throw std::invalid_argument("use_kernels needs float32 and the Metal GPU device");
  if (num_nodes < 1) throw std::invalid_argument("num_simulations must be at least 1");
  if (!allow_terminal) {
    auto [done, value] = game.terminal(root);
    if (mx::any(done).item<bool>()) throw std::invalid_argument("cannot search from a terminal state");
  }
  int batch = root.begin()->second.shape(0);
  return Tree(root, batch, num_nodes, game.num_actions(), dtype);
}

mx::array simulate(const BatchedGame& game, Tree& tree, int sim, const Evaluator& evaluator,
                   double c_puct, mx::Dtype dtype, bool use_kernels,
                   const std::optional<mx::array>& root_action,
                   const InteriorAction& interior_action, const std::optional<mx::array>& active) {
  const auto& rows = tree.rows;
  int b = rows.shape(0);
  // Without a new parent a tree creates no node.
  auto only_active = [&](const mx::array& new_parent) {
    return active ? mx::where(*active, new_parent, mx::array(-1)) : new_parent;
  };
  mx::array leaf = mx::zeros({b}, mx::int32);
  if (sim > 0) {
    if (use_kernels && !interior_action) {
      auto [node, new_parent, new_action] =
          kernels::descend(tree.children, tree.legal, tree.prior, tree.expanded, tree.visits,
                           tree.value_sum, sim, static_cast<float>(c_puct), root_action);
      // Running the walk on its own drops its references to the tree arrays, so the
      // writes below can update them in place instead of copying them.
      mx::eval({node, new_parent, new_action});
      profile::mark("descent kernel", {node, new_parent, new_action});
      leaf = add_node(game, tree, sim, node, only_active(new_parent), new_action);
    } else {
      auto walk = descend(tree, c_puct, root_action, interior_action);
      leaf = add_node(game, tree, sim, walk.node, only_active(walk.new_parent), walk.new_action);
    }
  }
  if (profile::enabled() && sim > 0) {
    auto written = values_of(tree.states);
    written.insert(written.end(), {tree.children, tree.parent, leaf});
    profile::mark("rules step and the new node", written);
  }
  auto leaf_state = state_at(tree, leaf);
  if (profile::enabled()) profile::mark("leaf state", values_of(leaf_state));
  auto value = evaluate_and_expand(game, tree, leaf, leaf_state, evaluator, dtype, active);
  // A walk from leaf -1 visits nothing.
  if (active) leaf = mx::where(*active, leaf, mx::array(-1));
  profile::mark("priors and legal moves into the tree",
                {tree.prior, tree.legal, tree.expanded, value});
  if (use_kernels) {
    std::tie(tree.visits, tree.value_sum) =
        kernels::backup(tree.parent, tree.visits, tree.value_sum, leaf, value);
  } else {
    backup(tree, leaf, value);
  }
  profile::mark("backup", {tree.visits, tree.value_sum});
  // Not waiting here leaves one wait per simulation (for the walk) on the kernel path.
  auto pending = tree.arrays();
  pending.push_back(value);
  mx::async_eval(pending);
  return value;
}

std::pair<mx::array, mx::array> child_stats(const Tree& tree, const mx::array& children) {
  auto exists = mx::greater_equal(children, mx::array(0));
  auto index = mx::maximum(children, mx::array(0));
  // tree.visits[rows[:, None], index]
  auto visits = mx::where(exists, mx::take_along_axis(tree.visits, index, 1), mx::array(0));
  auto value_sum = mx::where(exists, mx::take_along_axis(tree.value_sum, index, 1), mx::array(0));
  auto q = mx::where(mx::greater(visits, mx::array(0)),
                     mx::divide(value_sum, mx::maximum(visits, mx::array(1))), mx::array(0));
  return {visits, q};
}

std::pair<mx::array, mx::array> root_child_stats(const Tree& tree) {
  return child_stats(tree, column(tree.children, 0));
}

}  // namespace detail

SearchResult search(const BatchedGame& game, const State& root, const Evaluator& evaluator,
                    int num_simulations, const SearchOptions& options) {
  auto tree = detail::new_tree(game, root, num_simulations, options.dtype, options.use_kernels);
  for (int sim = 0; sim < num_simulations; ++sim)
    detail::simulate(game, tree, sim, evaluator, options.c_puct, options.dtype,
                     options.use_kernels);
  auto [visit_counts, q] = detail::root_child_stats(tree);
  int b = tree.rows.shape(0);
  auto root_visits = mx::reshape(mx::slice(tree.visits, {0, 0}, {b, 1}), {b});
  auto root_sum = mx::reshape(mx::slice(tree.value_sum, {0, 0}, {b, 1}), {b});
  auto root_value = mx::divide(mx::negative(root_sum), root_visits);
  return {mx::astype(visit_counts, mx::int32), root_value};
}

Evaluator random_rollout_evaluator(const BatchedGame& game, uint64_t seed) {
  auto key = std::make_shared<mx::array>(mx::random::key(seed));
  return [&game, key](const State& state) -> std::pair<mx::array, mx::array> {
    int b = state.begin()->second.shape(0);
    int a = game.num_actions();
    auto priors = mx::full({b, a}, mx::array(static_cast<float>(1.0 / a)));
    auto result = mx::zeros({b}, mx::float32);
    auto finished = mx::zeros({b}, mx::bool_);
    auto sign = mx::ones({b}, mx::float32);
    State current = state;
    while (true) {
      auto [done, value] = game.terminal(current);
      result = mx::where(mx::logical_and(done, mx::logical_not(finished)), mx::multiply(sign, value),
                         result);
      finished = mx::logical_or(finished, done);
      if (mx::all(finished).item<bool>()) return {priors, result};
      // Finished games sample uniformly so every row has a valid distribution.
      auto allowed = mx::logical_or(game.legal_mask(current), mx::expand_dims(done, 1));
      auto [next_key, subkey] = mx::random::split(*key);
      *key = next_key;
      auto actions = mx::random::categorical(
          mx::where(allowed, mx::array(0.0f), mx::array(-std::numeric_limits<float>::infinity())),
          -1, subkey);
      current = game.step(current, mx::astype(actions, mx::int32));
      sign = mx::negative(sign);
    }
  };
}

}  // namespace maz
