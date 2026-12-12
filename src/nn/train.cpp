#include "nn/train.h"

#include <stdexcept>
#include <unordered_map>

namespace maz {

namespace {

// A Python float in an expression with a float32 array becomes a float32 scalar.
mx::array scalar(double value, mx::Dtype dtype = mx::float32) {
  return mx::astype(mx::array(static_cast<float>(value)), dtype);
}

mx::array weighted_mean(const mx::array& x, const std::optional<mx::array>& weight) {
  if (!weight) return mx::mean(x);
  return mx::divide(mx::sum(mx::multiply(x, *weight)), mx::maximum(mx::sum(*weight), mx::array(1.0f)));
}

}  // namespace

AdamW::AdamW(double learning_rate, double weight_decay, std::pair<double, double> betas, double eps,
             bool bias_correction)
    : betas_(betas), eps_(eps), weight_decay_(weight_decay), bias_correction_(bias_correction) {
  if (betas.first < 0 || betas.first >= 1 || betas.second < 0 || betas.second >= 1)
    throw std::invalid_argument("Adam betas must be in [0, 1)");
  if (eps < 0) throw std::invalid_argument("Adam epsilon must be >= 0");
  state.insert_or_assign("step", mx::array(uint64_t{0}, mx::uint64));
  set_learning_rate(learning_rate);
}

void AdamW::init(const Params& trainable) {
  for (const auto& [name, value] : trainable) {
    if (!state.count(name + ".m")) state.insert_or_assign(name + ".m", mx::zeros_like(value));
    if (!state.count(name + ".v")) state.insert_or_assign(name + ".v", mx::zeros_like(value));
  }
  initialized_ = true;
}

void AdamW::init(const AlphaZeroNet& net) {
  Params trainable;
  for (const auto& name : net.trainable_names()) trainable.insert_or_assign(name, net.params.at(name));
  init(trainable);
}

mx::array AdamW::apply_single(const mx::array& gradient, const mx::array& param, const std::string& name) {
  auto dtype = gradient.dtype();
  auto lr = mx::astype(state.at("learning_rate"), dtype);
  // AdamW: decay the parameter, then the Adam update.
  auto parameter = mx::multiply(param, mx::subtract(scalar(1, dtype), mx::multiply(lr, scalar(weight_decay_, dtype))));

  auto [b1, b2] = betas_;
  auto m = mx::add(mx::multiply(scalar(b1, dtype), state.at(name + ".m")), mx::multiply(scalar(1 - b1, dtype), gradient));
  auto v = mx::add(mx::multiply(scalar(b2, dtype), state.at(name + ".v")),
                   mx::multiply(scalar(1 - b2, dtype), mx::square(gradient)));
  state.insert_or_assign(name + ".m", m);
  state.insert_or_assign(name + ".v", v);

  if (bias_correction_) {
    auto step = state.at("step");
    auto c1 = mx::astype(mx::divide(lr, mx::subtract(scalar(1), mx::power(scalar(b1), step))), dtype);
    auto c2 = mx::astype(mx::rsqrt(mx::subtract(scalar(1), mx::power(scalar(b2), step))), dtype);
    auto numerator = mx::multiply(c1, m);
    auto denominator = mx::add(mx::multiply(mx::sqrt(v), c2), scalar(eps_, dtype));
    return mx::subtract(parameter, mx::divide(numerator, denominator));
  }
  return mx::subtract(parameter, mx::divide(mx::multiply(lr, m), mx::add(mx::sqrt(v), scalar(eps_, dtype))));
}

Params AdamW::apply_gradients(const Params& gradients, const Params& params) {
  if (!initialized_) init(gradients);
  state.insert_or_assign("step", mx::add(state.at("step"), mx::array(uint64_t{1}, mx::uint64)));
  Params updated;
  for (const auto& [name, gradient] : gradients) {
    auto it = params.find(name);
    if (it == params.end()) throw std::invalid_argument("gradient for unknown parameter " + name);
    updated.insert_or_assign(name, apply_single(gradient, it->second, name));
  }
  return updated;
}

void AdamW::update(AlphaZeroNet& net, const Params& gradients) {
  for (auto& [name, value] : apply_gradients(gradients, net.params)) net.params.insert_or_assign(name, value);
}

double AdamW::learning_rate() const {
  auto lr = state.at("learning_rate");
  return lr.item<float>();
}

void AdamW::set_learning_rate(double learning_rate) {
  state.insert_or_assign("learning_rate", mx::array(static_cast<float>(learning_rate)));
}

uint64_t AdamW::step() const {
  auto step = state.at("step");
  return step.item<uint64_t>();
}

void AdamW::save(const std::string& path) const { nn::save_params(path, state); }

void AdamW::load(const std::string& path) {
  auto loaded = nn::load_params(path);
  if (!loaded.count("step") || !loaded.count("learning_rate"))
    throw std::invalid_argument(path + " has no step or learning_rate");
  state = std::move(loaded);
  initialized_ = false;
}

std::vector<mx::array> AdamW::arrays() const {
  std::vector<mx::array> out;
  for (const auto& [name, value] : state) out.push_back(value);
  return out;
}

mx::array loss_from_outputs(const mx::array& logits, const mx::array& value, const mx::array& policy,
                            const mx::array& z, const std::optional<mx::array>& policy_weight,
                            const std::optional<mx::array>& value_weight) {
  auto cross_entropy = mx::negative(mx::sum(mx::multiply(policy, nn::log_softmax(logits, -1)), -1));
  auto squared = mx::square(mx::subtract(value, z));
  return mx::add(weighted_mean(cross_entropy, policy_weight), weighted_mean(squared, value_weight));
}

mx::array loss_fn(AlphaZeroNet& net, const mx::array& obs, const mx::array& policy, const mx::array& z,
                  const std::optional<mx::array>& policy_weight, const std::optional<mx::array>& value_weight) {
  auto [logits, value] = net(obs);
  return loss_from_outputs(logits, value, policy, z, policy_weight, value_weight);
}

std::pair<mx::array, Params> loss_and_grad(AlphaZeroNet& net, const mx::array& obs, const mx::array& policy,
                                           const mx::array& z, const std::optional<mx::array>& policy_weight,
                                           const std::optional<mx::array>& value_weight) {
  auto names = net.trainable_names();
  std::vector<mx::array> inputs;
  std::vector<int> argnums;
  for (size_t i = 0; i < names.size(); ++i) {
    inputs.push_back(net.params.at(names[i]));
    argnums.push_back(static_cast<int>(i));
  }
  // The running-statistic updates come out as extra outputs (not differentiated).
  std::vector<std::string> stat_names;
  auto fn = [&](const std::vector<mx::array>& xs) {
    Params p = net.params;
    for (size_t i = 0; i < names.size(); ++i) p.insert_or_assign(names[i], xs[i]);
    Params updates;
    auto [logits, value] = net.forward(p, obs, &updates);
    std::vector<mx::array> outputs{loss_from_outputs(logits, value, policy, z, policy_weight, value_weight)};
    stat_names.clear();
    for (auto& [name, array] : updates) {
      stat_names.push_back(name);
      outputs.push_back(array);
    }
    return outputs;
  };
  auto [values, grads] = mx::value_and_grad(fn, argnums)(inputs);
  for (size_t i = 0; i < stat_names.size(); ++i) net.params.insert_or_assign(stat_names[i], values[i + 1]);
  Params gradients;
  for (size_t i = 0; i < names.size(); ++i) gradients.insert_or_assign(names[i], grads[i]);
  return {values[0], gradients};
}

float train_step(AlphaZeroNet& net, AdamW& optimizer, const mx::array& obs, const mx::array& policy,
                 const mx::array& z, const std::optional<mx::array>& policy_weight,
                 const std::optional<mx::array>& value_weight) {
  auto [loss, grads] = loss_and_grad(net, obs, policy, z, policy_weight, value_weight);
  optimizer.update(net, grads);
  auto arrays = net.arrays();
  auto state = optimizer.arrays();
  arrays.insert(arrays.end(), state.begin(), state.end());
  mx::eval(arrays);
  return loss.item<float>();
}

}  // namespace maz
