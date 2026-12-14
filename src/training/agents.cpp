#include "training/agents.h"

#include <limits>
#include <stdexcept>

#include "search/gumbel.h"
#include "search/kernels.h"
#include "search/mcts.h"

namespace maz {

bool use_search_kernels() {
  return kernels::is_available() && mx::default_device() == mx::Device::gpu;
}

Agent puct_agent(const BatchedGame& game, Evaluator evaluator, int num_simulations) {
  return [&game, evaluator, num_simulations](const State& state) {
    SearchOptions options;
    options.use_kernels = use_search_kernels();
    auto result = search(game, state, evaluator, num_simulations, options);
    return mx::astype(mx::argmax(result.visit_counts, -1), mx::int32);
  };
}

Agent gumbel_agent(const BatchedGame& game, Evaluator evaluator, int num_simulations,
                   bool improved_nonroot) {
  return [&game, evaluator, num_simulations, improved_nonroot](const State& state) {
    int batch = state.begin()->second.shape(0);
    GumbelOptions options;
    options.use_kernels = use_search_kernels();
    options.improved_nonroot = improved_nonroot;
    // The same result in fewer steps when a few games use little of the GPU: 512
    // simulations of one chess position take 177 ms instead of 563 ms. From 16 games on
    // it is slower.
    options.root_parallel = batch <= 4 && !improved_nonroot;
    auto result = gumbel_search(game, state, evaluator, num_simulations,
                                mx::zeros({batch, game.num_actions()}), std::nullopt, options);
    return result.action;
  };
}

Agent raw_policy_agent(const BatchedGame& game, AlphaZeroNet& net) {
  return [&game, &net](const State& state) {
    auto [logits, value] = net(game.observe(state));
    auto masked = mx::where(game.legal_mask(state), logits,
                            mx::array(-std::numeric_limits<float>::infinity()));
    return mx::astype(mx::argmax(masked, -1), mx::int32);
  };
}

NetEvaluator::NetEvaluator(const BatchedGame& game, AlphaZeroNet& net, const std::string& backend)
    : game_(game), net_(net), backend_(backend) {
  if (backend_ == "auto")
    backend_ = mx::metal::is_available() && MpsNet::is_available() ? "mps16" : "mlx";
  if (backend_ == "mps16" || backend_ == "mps32") {
    mps_ = std::make_shared<MpsNet>(net, backend_ == "mps16");
  } else if (backend_ != "mlx") {
    throw std::invalid_argument("unknown inference backend " + backend_ + " (auto, mlx, mps32 or mps16)");
  }
}

Evaluator NetEvaluator::evaluator() const {
  if (mps_) return mps_evaluator(game_, *mps_);
  return network_evaluator(game_, net_);
}

void NetEvaluator::refresh() {
  if (mps_) mps_->update(net_);
}

}  // namespace maz
