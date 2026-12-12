#include "nn/network.h"

#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace maz {

namespace nn {

namespace {

const mx::array& get(const Params& params, const std::string& name) {
  auto it = params.find(name);
  if (it == params.end()) throw std::invalid_argument("missing parameter " + name);
  return it->second;
}

bool ends_with(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

}  // namespace

mx::array relu(const mx::array& x) { return mx::maximum(x, mx::array(0, x.dtype())); }

mx::array log_softmax(const mx::array& x, int axis) {
  return mx::subtract(x, mx::logsumexp(x, axis, /*keepdims=*/true));
}

mx::array conv2d(const Params& params, const std::string& name, const mx::array& x, int padding) {
  return mx::conv2d(x, get(params, name + ".weight"), {1, 1}, {padding, padding}, {1, 1}, 1);
}

mx::array linear(const Params& params, const std::string& name, const mx::array& x) {
  return mx::addmm(get(params, name + ".bias"), x, mx::transpose(get(params, name + ".weight")));
}

mx::array batch_norm(const Params& params, const std::string& name, const mx::array& x,
                     bool training, Params* updates) {
  if (x.ndim() < 2 || x.ndim() > 4)
    throw std::invalid_argument("BatchNorm expects 2 to 4 dimensions");
  std::vector<int> axes;
  int64_t stats_size = 1;
  for (int i = 0; i + 1 < x.ndim(); ++i) {
    axes.push_back(i);
    stats_size *= x.shape(i);
  }
  if (training && stats_size == 1)
    throw std::invalid_argument("BatchNorm training requires more than one value per channel");

  mx::array mean = mx::mean(x, axes);
  mx::array var = mx::var(x, axes, false, 0);
  if (training) {
    if (updates) {
      auto mu = kBatchNormMomentum;
      auto running_var = mx::var(x, axes, false, 1);
      auto keep = mx::array(static_cast<float>(1 - mu));
      auto take = mx::array(static_cast<float>(mu));
      updates->insert_or_assign(
          name + ".running_mean",
          mx::add(mx::multiply(keep, get(params, name + ".running_mean")), mx::multiply(take, mean)));
      updates->insert_or_assign(
          name + ".running_var",
          mx::add(mx::multiply(keep, get(params, name + ".running_var")), mx::multiply(take, running_var)));
    }
  } else {
    mean = get(params, name + ".running_mean");
    var = get(params, name + ".running_var");
  }
  auto y = mx::multiply(mx::subtract(x, mean), mx::rsqrt(mx::add(var, mx::array(kBatchNormEps))));
  return mx::add(mx::multiply(get(params, name + ".weight"), y), get(params, name + ".bias"));
}

bool is_trainable(const std::string& name) {
  return !ends_with(name, ".running_mean") && !ends_with(name, ".running_var");
}

Params load_params(const std::string& path) {
  auto [arrays, metadata] = mx::load_safetensors(path);
  return Params(arrays.begin(), arrays.end());
}

void save_params(const std::string& path, const Params& params) {
  mx::save_safetensors(path, std::unordered_map<std::string, mx::array>(params.begin(), params.end()));
}

}  // namespace nn

namespace {

mx::array uniform_init(const mx::Shape& shape, int fan_in) {
  double scale = std::sqrt(1.0 / fan_in);
  return mx::random::uniform(mx::array(static_cast<float>(-scale)), mx::array(static_cast<float>(scale)),
                             shape, mx::float32);
}

void add_conv(Params& p, const std::string& name, int in, int out, int kernel) {
  p.insert_or_assign(name + ".weight", uniform_init({out, kernel, kernel, in}, in * kernel * kernel));
}

void add_norm(Params& p, const std::string& name, int features) {
  p.insert_or_assign(name + ".weight", mx::ones({features}));
  p.insert_or_assign(name + ".bias", mx::zeros({features}));
  p.insert_or_assign(name + ".running_mean", mx::zeros({features}));
  p.insert_or_assign(name + ".running_var", mx::ones({features}));
}

void add_linear(Params& p, const std::string& name, int in, int out) {
  p.insert_or_assign(name + ".weight", uniform_init({out, in}, in));
  p.insert_or_assign(name + ".bias", uniform_init({out}, in));
}

}  // namespace

AlphaZeroNet::AlphaZeroNet(const NetConfig& config) : config_(config) {
  auto [height, width, planes] = config.observation_shape;
  int c = config.channels;
  // Same construction order as Python, so the random keys are drawn in the same order.
  add_conv(params, "stem", planes, c, 3);
  add_norm(params, "stem_norm", c);
  for (int i = 0; i < config.blocks; ++i) {
    auto block = "blocks." + std::to_string(i);
    add_conv(params, block + ".conv1", c, c, 3);
    add_norm(params, block + ".norm1", c);
    add_conv(params, block + ".conv2", c, c, 3);
    add_norm(params, block + ".norm2", c);
  }
  add_conv(params, "policy_conv", c, 2, 1);
  add_norm(params, "policy_norm", 2);
  add_linear(params, "policy_out", 2 * height * width, config.num_actions);
  add_conv(params, "value_conv", c, 1, 1);
  add_norm(params, "value_norm", 1);
  add_linear(params, "value_hidden", height * width, c);
  add_linear(params, "value_out", c, 1);
}

NetConfig AlphaZeroNet::infer_config(const Params& weights, std::array<int, 3> observation_shape) {
  auto need = [&](const std::string& name) -> const mx::array& {
    auto it = weights.find(name);
    if (it == weights.end()) throw std::invalid_argument("weights have no " + name);
    return it->second;
  };
  NetConfig config;
  config.observation_shape = observation_shape;
  const auto& stem = need("stem.weight");
  config.channels = stem.shape(0);
  config.num_actions = need("policy_out.weight").shape(0);
  config.blocks = 0;
  while (weights.count("blocks." + std::to_string(config.blocks) + ".conv1.weight")) ++config.blocks;
  auto [height, width, planes] = observation_shape;
  if (stem.shape(3) != planes)
    throw std::invalid_argument("weights expect " + std::to_string(stem.shape(3)) +
                                " input planes, the game has " + std::to_string(planes));
  if (need("value_hidden.weight").shape(1) != height * width)
    throw std::invalid_argument("weights expect a different board size");
  return config;
}

AlphaZeroNet AlphaZeroNet::from_file(const std::string& path, std::array<int, 3> observation_shape) {
  auto weights = nn::load_params(path);
  AlphaZeroNet net(infer_config(weights, observation_shape));
  net.load_weights(weights);
  return net;
}

std::pair<mx::array, mx::array> AlphaZeroNet::operator()(const mx::array& x) {
  Params updates;
  auto out = forward(params, x, &updates);
  for (auto& [name, value] : updates) params.insert_or_assign(name, value);
  return out;
}

std::pair<mx::array, mx::array> AlphaZeroNet::forward(const Params& p, const mx::array& input,
                                                      Params* updates) const {
  using namespace nn;
  bool t = training_;
  auto x = relu(batch_norm(p, "stem_norm", conv2d(p, "stem", input, 1), t, updates));
  for (int i = 0; i < config_.blocks; ++i) {
    auto b = "blocks." + std::to_string(i);
    auto y = relu(batch_norm(p, b + ".norm1", conv2d(p, b + ".conv1", x, 1), t, updates));
    y = batch_norm(p, b + ".norm2", conv2d(p, b + ".conv2", y, 1), t, updates);
    x = relu(mx::add(x, y));
  }
  int batch = x.shape(0);

  auto pol = relu(batch_norm(p, "policy_norm", conv2d(p, "policy_conv", x, 0), t, updates));
  auto logits = linear(p, "policy_out", mx::reshape(pol, {batch, -1}));

  auto v = relu(batch_norm(p, "value_norm", conv2d(p, "value_conv", x, 0), t, updates));
  v = relu(linear(p, "value_hidden", mx::reshape(v, {batch, -1})));
  auto value = mx::squeeze(mx::tanh(linear(p, "value_out", v)), -1);
  return {logits, value};
}

void AlphaZeroNet::load_weights(const std::string& path, bool strict) {
  load_weights(nn::load_params(path), strict);
}

void AlphaZeroNet::load_weights(const Params& weights, bool strict) {
  if (strict) {
    for (const auto& [name, value] : weights)
      if (!params.count(name)) throw std::invalid_argument("parameter not in model: " + name);
    for (const auto& [name, value] : params) {
      auto it = weights.find(name);
      if (it == weights.end()) throw std::invalid_argument("missing parameter: " + name);
      if (it->second.shape() != value.shape())
        throw std::invalid_argument("shape mismatch for parameter " + name);
    }
  }
  for (const auto& [name, value] : weights) params.insert_or_assign(name, value);
}

void AlphaZeroNet::save_weights(const std::string& path) const { nn::save_params(path, params); }

std::vector<std::string> AlphaZeroNet::trainable_names() const {
  std::vector<std::string> names;
  for (const auto& [name, value] : params)
    if (nn::is_trainable(name)) names.push_back(name);
  return names;
}

std::vector<mx::array> AlphaZeroNet::arrays() const {
  std::vector<mx::array> out;
  for (const auto& [name, value] : params) out.push_back(value);
  return out;
}

Evaluator network_evaluator(const BatchedGame& game, AlphaZeroNet& net) {
  return [&game, &net](const State& state) {
    auto [logits, value] = net(game.observe(state));
    return std::make_pair(mx::softmax(logits, -1), value);
  };
}

}  // namespace maz
