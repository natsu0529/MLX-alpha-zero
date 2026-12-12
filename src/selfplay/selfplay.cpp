#include "selfplay/selfplay.h"

namespace maz {

std::vector<float> to_host(const mx::array& a) {
  auto f = mx::astype(a, mx::float32);
  f = mx::contiguous(f);
  f.eval();
  const float* data = f.data<float>();
  return std::vector<float>(data, data + f.size());
}

State select_state(const mx::array& mask, const State& where_true, const State& where_false) {
  State out;
  for (const auto& [key, value] : where_false) {
    mx::Shape shape(value.ndim(), 1);
    shape[0] = mask.shape(0);
    out.insert_or_assign(key, mx::where(mx::reshape(mask, shape), where_true.at(key), value));
  }
  return out;
}

SelfPlay::SelfPlay(const BatchedGame& game, int batch_size)
    : game_(game), batch_size_(batch_size), state_(game.init(batch_size)), pending_(batch_size) {}

Samples SelfPlay::step(const Actor& actor) {
  auto observations = game_.observe(state_);
  auto [actions, policies] = actor(state_);
  auto obs_host = to_host(observations);
  auto policy_host = to_host(policies);
  size_t obs_size = obs_host.size() / batch_size_;
  size_t num_actions = policy_host.size() / batch_size_;
  for (int i = 0; i < batch_size_; ++i) {
    pending_[i].push_back(
        {std::vector<float>(obs_host.begin() + i * obs_size, obs_host.begin() + (i + 1) * obs_size),
         std::vector<float>(policy_host.begin() + i * num_actions,
                            policy_host.begin() + (i + 1) * num_actions)});
  }

  auto stepped = game_.step(state_, actions);
  auto [done, value] = game_.terminal(stepped);
  state_ = select_state(done, game_.init(batch_size_), stepped);
  eval_state(state_);

  Samples out;
  auto shape = game_.observation_shape();
  out.obs_shape = {shape[0], shape[1], shape[2]};
  out.num_actions = static_cast<int>(num_actions);
  auto done_host = to_host(done);
  auto values = to_host(value);
  for (int i = 0; i < batch_size_; ++i) {
    if (done_host[i] == 0.0f) continue;
    // `values[i]` is for the player to move after the last move, so the player who made
    // the last move gets the opposite, and it alternates going backwards.
    float outcome = -values[i];
    for (auto it = pending_[i].rbegin(); it != pending_[i].rend(); ++it) {
      out.obs.insert(out.obs.end(), it->obs.begin(), it->obs.end());
      out.policy.insert(out.policy.end(), it->policy.begin(), it->policy.end());
      out.z.push_back(outcome);
      outcome = -outcome;
      ++out.count;
    }
    pending_[i].clear();
    ++games_finished_;
  }
  return out;
}

}  // namespace maz
