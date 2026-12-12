#include "search/kernels.h"

#include <algorithm>

namespace maz::kernels {

namespace {

// PUCT descent, one threadgroup of kLanes threads per tree. The research repository's
// kernel (kernels.py) walks each tree with one thread that scans every action; here each
// lane scans its own stripe of the actions and the lanes then agree on the best one, so
// all of them follow the same path. Scores use the same float operations, and ties still
// go to the lowest action index (each lane keeps its first maximum, and the lanes are
// compared in order), so the result is the same as the single-thread walk.
constexpr int kLanes = 32;

const char* kDescendSource = R"(
    const int LANES = 32;
    threadgroup float lane_best[LANES];
    threadgroup int lane_action[LANES];
    uint b = threadgroup_position_in_grid.x;
    int lane = thread_index_in_threadgroup;
    int num_nodes = visits_shape[1];
    int num_actions = children_shape[2];
    int row = b * num_nodes;
    float c = c_puct[0];
    int stripe = (num_actions + LANES - 1) / LANES;
    int first = lane * stripe;
    int last = min(first + stripe, num_actions);

    int node = 0;
    int parent = -1;
    int chosen = 0;
    while (expanded[row + node]) {
        int base = (row + node) * num_actions;
        int forced = node == 0 ? root_action[b] : -1;
        int best_action = 0;
        if (forced >= 0) {
            best_action = forced;
        } else {
            // precise:: is correctly rounded like mx.sqrt; the fast-math default is not,
            // and its last-bit errors flipped near-ties against the pure-MLX path.
            float sqrt_n = metal::precise::sqrt(visits[row + node]);
            float best = -INFINITY;
            int best_here = 0;
            // Strict '>' keeps the lowest action index on ties, like argmax.
            for (int a = first; a < last; a++) {
                if (!legal[base + a]) continue;
                int child = children[base + a];
                float n = 0.0f;
                float q = 0.0f;
                if (child >= 0) {
                    n = visits[row + child];
                    if (n > 0.0f) q = value_sum[row + child] / n;
                }
                float score = q + c * prior[base + a] * sqrt_n / (1.0f + n);
                if (score > best) {
                    best = score;
                    best_here = a;
                }
            }
            lane_best[lane] = best;
            lane_action[lane] = best_here;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            best = -INFINITY;
            for (int l = 0; l < LANES; l++) {
                if (lane_best[l] > best) {
                    best = lane_best[l];
                    best_action = lane_action[l];
                }
            }
            // Every lane has read the results before any lane overwrites them.
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        int next = children[base + best_action];
        if (next < 0) {
            parent = node;
            chosen = best_action;
            break;
        }
        node = next;
    }
    if (lane == 0) {
        leaf[b] = parent >= 0 ? sim[0] : node;
        new_parent[b] = parent;
        new_action[b] = chosen;
    }
)";

const char* kBackupSource = R"(
    uint b = thread_position_in_grid.x;
    int num_nodes = visits_shape[1];
    int row = b * num_nodes;
    for (int i = 0; i < num_nodes; i++) {
        visits_out[row + i] = visits[row + i];
        value_sum_out[row + i] = value_sum[row + i];
    }
    float v = value[b];
    int node = leaf[b];
    while (node >= 0) {
        value_sum_out[row + node] -= v;
        visits_out[row + node] += 1.0f;
        v = -v;
        node = parent[row + node];
    }
)";

const char* kRootActionSource = R"(
    const int LANES = 32;
    threadgroup float t_visits[LANES];
    threadgroup float t_probs[LANES];
    threadgroup float t_weighted[LANES];
    threadgroup float t_low[LANES];
    threadgroup float t_high[LANES];
    threadgroup float t_most[LANES];
    threadgroup int t_unvisited[LANES];
    threadgroup float t_best[LANES];
    threadgroup int t_action[LANES];
    uint b = threadgroup_position_in_grid.x;
    int lane = thread_index_in_threadgroup;
    int num_nodes = visits_shape[1];
    int num_actions = children_shape[2];
    int row = b * num_nodes;
    int base = row * num_actions;  // the root is node 0
    int stripe = (num_actions + LANES - 1) / LANES;
    int first = lane * stripe;
    int last = min(first + stripe, num_actions);

    // Pass 1: sums over the visited children and the range of their Q values.
    float sum_visits = 0.0f, sum_probs = 0.0f, weighted = 0.0f, most = 0.0f;
    float low = INFINITY, high = -INFINITY;
    int unvisited = 0;
    for (int a = first; a < last; a++) {
        int child = children[base + a];
        float n = child >= 0 ? visits[row + child] : 0.0f;
        if (n > 0.0f) {
            float q = value_sum[row + child] / n;
            float p = prior[base + a];
            sum_visits += n;
            sum_probs += p;
            weighted += p * q;
            most = max(most, n);
            low = min(low, q);
            high = max(high, q);
        } else {
            unvisited = 1;
        }
    }
    t_visits[lane] = sum_visits;
    t_probs[lane] = sum_probs;
    t_weighted[lane] = weighted;
    t_most[lane] = most;
    t_low[lane] = low;
    t_high[lane] = high;
    t_unvisited[lane] = unvisited;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum_visits = 0.0f; sum_probs = 0.0f; weighted = 0.0f; most = 0.0f;
    low = INFINITY; high = -INFINITY; unvisited = 0;
    for (int l = 0; l < LANES; l++) {
        sum_visits += t_visits[l];
        sum_probs += t_probs[l];
        weighted += t_weighted[l];
        most = max(most, t_most[l]);
        low = min(low, t_low[l]);
        high = max(high, t_high[l]);
        unvisited |= t_unvisited[l];
    }
    float mixed = (raw_value[b] + sum_visits * (weighted / (sum_probs > 0.0f ? sum_probs : 1.0f)))
                  / (sum_visits + 1.0f);
    // Unvisited actions count with the mixed value.
    if (unvisited) {
        low = min(low, mixed);
        high = max(high, mixed);
    }
    float scale = (params[0] + most) * params[1];
    float range = max(high - low, 1e-8f);
    int wanted = considered_visit[b];

    // Pass 2: the best allowed action. Strict '>' keeps the lowest index on ties.
    float best = -INFINITY;
    int best_action = 0;
    for (int a = first; a < last; a++) {
        if (!legal[base + a]) continue;
        int child = children[base + a];
        float n = child >= 0 ? visits[row + child] : 0.0f;
        if (n != float(wanted)) continue;
        float completed = n > 0.0f ? value_sum[row + child] / n : mixed;
        float score = max(-1e9f, gumbel_logits[b * num_actions + a] + scale * ((completed - low) / range));
        if (score > best) {
            best = score;
            best_action = a;
        }
    }
    t_best[lane] = best;
    t_action[lane] = best_action;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        best = -INFINITY;
        best_action = 0;
        for (int l = 0; l < LANES; l++) {
            if (t_best[l] > best) {
                best = t_best[l];
                best_action = t_action[l];
            }
        }
        action[b] = best_action;
    }
)";

}  // namespace

bool is_available() {
  return mx::metal::is_available() && mx::default_device() == mx::Device(mx::Device::gpu);
}

Descent descend(const mx::array& children, const mx::array& legal, const mx::array& prior,
                const mx::array& expanded, const mx::array& visits, const mx::array& value_sum,
                int sim, float c_puct, const std::optional<mx::array>& root_action) {
  static const auto kernel = mx::fast::metal_kernel(
      "mcts_descend",
      {"children", "legal", "prior", "expanded", "visits", "value_sum", "sim", "c_puct",
       "root_action"},
      {"leaf", "new_parent", "new_action"}, kDescendSource);
  int batch = visits.shape(0);
  auto forced = root_action ? *root_action : mx::full({batch}, -1, mx::int32);
  auto out = kernel({children, legal, prior, expanded, visits, value_sum,
                     mx::array({sim}, mx::int32), mx::array({c_puct}, mx::float32), forced},
                    {{batch}, {batch}, {batch}}, {mx::int32, mx::int32, mx::int32},
                    {batch * kLanes, 1, 1}, {kLanes, 1, 1}, {}, std::nullopt, false, {});
  return {out[0], out[1], out[2]};
}

std::pair<mx::array, mx::array> backup(const mx::array& parent, const mx::array& visits,
                                       const mx::array& value_sum, const mx::array& leaf,
                                       const mx::array& value) {
  static const auto kernel =
      mx::fast::metal_kernel("mcts_backup", {"parent", "visits", "value_sum", "leaf", "value"},
                             {"visits_out", "value_sum_out"}, kBackupSource);
  int batch = visits.shape(0);
  auto out = kernel({parent, visits, value_sum, leaf, value}, {visits.shape(), value_sum.shape()},
                    {mx::float32, mx::float32}, {batch, 1, 1}, {std::min(batch, 256), 1, 1}, {},
                    std::nullopt, false, {});
  return {out[0], out[1]};
}

mx::array gumbel_root_action(const mx::array& children, const mx::array& visits,
                             const mx::array& value_sum, const mx::array& prior,
                             const mx::array& legal, const mx::array& gumbel_logits,
                             const mx::array& raw_value, const mx::array& considered_visit,
                             float c_visit, float c_scale) {
  static const auto kernel = mx::fast::metal_kernel(
      "gumbel_root_action",
      {"children", "visits", "value_sum", "prior", "legal", "gumbel_logits", "raw_value",
       "considered_visit", "params"},
      {"action"}, kRootActionSource);
  int batch = visits.shape(0);
  auto out = kernel({children, visits, value_sum, prior, legal, gumbel_logits, raw_value,
                     mx::astype(considered_visit, mx::int32), mx::array({c_visit, c_scale})},
                    {{batch}}, {mx::int32}, {batch * kLanes, 1, 1}, {kLanes, 1, 1}, {}, std::nullopt,
                    false, {});
  return out[0];
}

}  // namespace maz::kernels
