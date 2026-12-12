#include "training/chess_training.h"

#include "nn/mps_grad.h"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>

#include "nn/network.h"
#include "nn/train.h"
#include "training/json.h"

namespace maz {

namespace fs = std::filesystem;

Anchor chessbench_anchor(const Chess& game, const std::vector<std::string>& paths, long positions) {
  auto sources = std::make_shared<std::vector<LabelledSource>>();
  for (const auto& path : paths) sources->emplace_back(path, positions);
  int num_actions = game.num_actions();
  return [&game, sources, num_actions](std::mt19937_64& rng, int n) {
    int k = static_cast<int>(sources->size());
    std::vector<std::pair<const LabelledSource*, std::vector<long>>> parts;
    for (int s = 0; s < k; ++s) {
      int size = n / k + (s < n % k ? 1 : 0);
      const auto& source = (*sources)[s];
      std::uniform_int_distribution<long> pick(0, source.size() - 1);
      std::vector<long> rows(size);
      for (auto& r : rows) r = source.index[pick(rng)];
      parts.emplace_back(&source, std::move(rows));
    }
    auto batch = gather(parts);
    auto policy = mx::astype(
        mx::equal(mx::reshape(mx::arange(num_actions), {1, num_actions}), mx::reshape(batch.action, {-1, 1})),
        mx::float32);
    return std::make_tuple(game.observe(batch.state), policy, batch.value, batch.policy_weight,
                           batch.value_weight);
  };
}

namespace {

// Cross-entropy to the target move plus squared error to the value, each a weighted mean
// (`pretrain_chess.loss_fn`), with gradients for the trainable parameters.
std::pair<mx::array, Params> pretrain_loss_and_grad(AlphaZeroNet& net, const mx::array& obs,
                                                    const LabelledBatch& b) {
  auto names = net.trainable_names();
  std::vector<mx::array> inputs;
  std::vector<int> argnums;
  for (size_t i = 0; i < names.size(); ++i) {
    inputs.push_back(net.params.at(names[i]));
    argnums.push_back(static_cast<int>(i));
  }
  std::vector<std::string> stat_names;
  auto fn = [&](const std::vector<mx::array>& xs) {
    Params p = net.params;
    for (size_t i = 0; i < names.size(); ++i) p.insert_or_assign(names[i], xs[i]);
    Params updates;
    auto [logits, predicted] = net.forward(p, obs, &updates);
    auto chosen = mx::squeeze(mx::take_along_axis(logits, mx::reshape(b.action, {-1, 1}), -1), -1);
    auto cross_entropy = mx::subtract(mx::logsumexp(logits, -1), chosen);
    auto policy_loss = mx::divide(mx::sum(mx::multiply(cross_entropy, b.policy_weight)),
                                  mx::maximum(mx::sum(b.policy_weight), mx::array(1.0f)));
    auto squared = mx::square(mx::subtract(predicted, b.value));
    auto value_loss = mx::divide(mx::sum(mx::multiply(squared, b.value_weight)),
                                 mx::maximum(mx::sum(b.value_weight), mx::array(1.0f)));
    std::vector<mx::array> outputs{mx::add(policy_loss, value_loss)};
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

double round4(double x) { return std::round(x * 1e4) / 1e4; }

Json evaluate_held_out(const Chess& game, AlphaZeroNet& net, const std::vector<LabelledSource>& sources,
                       int batch = 1024) {
  net.eval();
  double correct = 0, cross_entropy = 0, squared = 0;
  long moves = 0, values = 0;
  for (const auto& source : sources) {
    for (long start = 0; start < source.size(); start += batch) {
      std::vector<long> part(source.index.begin() + start,
                             source.index.begin() + std::min<long>(start + batch, source.size()));
      auto b = gather({{&source, part}});
      auto [logits, value] = net(game.observe(b.state));
      if (source.has_action()) {
        auto legal_logits = mx::where(game.legal_mask(b.state), logits,
                                      mx::array(-std::numeric_limits<float>::infinity()));
        correct += mx::sum(mx::equal(mx::argmax(legal_logits, -1), b.action)).item<int>();
        auto chosen = mx::squeeze(mx::take_along_axis(logits, mx::reshape(b.action, {-1, 1}), -1), -1);
        cross_entropy += mx::sum(mx::subtract(mx::logsumexp(logits, -1), chosen)).item<float>();
        moves += part.size();
      }
      if (source.has_value()) {
        squared += mx::sum(mx::square(mx::subtract(value, b.value))).item<float>();
        values += part.size();
      }
    }
  }
  net.train();
  Json result = Json::object({});
  if (moves) {
    result.set("move_accuracy", round4(correct / moves));
    result.set("policy_loss", round4(cross_entropy / moves));
  }
  if (values) result.set("value_mse", round4(squared / values));
  return result;
}

}  // namespace

void pretrain(const PretrainOptions& args) {
  Chess game;
  std::mt19937_64 rng(args.seed);
  std::vector<LabelledSource> train, held;
  if (!args.held_out.empty()) {
    for (const auto& path : args.data) train.emplace_back(path);
    for (const auto& path : args.held_out) held.emplace_back(path);
  } else {
    for (const auto& path : args.data) {
      LabelledSource all(path);
      train.push_back(all.split(args.holdout, false));
      held.push_back(all.split(args.holdout, true));
    }
  }
  for (auto& s : held) s = s.subsample(rng, args.eval_positions);
  for (const auto& [name, sources] : {std::pair<const char*, std::vector<LabelledSource>*>{"training", &train},
                                      {"held out", &held}}) {
    std::cout << name << ":";
    for (size_t i = 0; i < sources->size(); ++i) std::cout << (i ? ", " : " ") << (*sources)[i].size();
    std::cout << " positions" << std::endl;
  }

  mx::random::seed(args.seed);
  AlphaZeroNet net(NetConfig{game.observation_shape(), game.num_actions(), args.channels, args.blocks});
  if (!args.init_weights.empty()) net.load_weights(args.init_weights);
  net.train();
  AdamW optimizer(args.learning_rate, 1e-4);
  optimizer.init(net);
  fs::path weights(args.checkpoint);
  if (weights.has_parent_path()) fs::create_directories(weights.parent_path());
  auto log_path = weights.parent_path() / (weights.stem().string() + ".log.jsonl");
  std::ofstream(log_path, std::ios::trunc);

  std::vector<int> shares;
  int k = static_cast<int>(train.size());
  for (int s = 0; s < k; ++s) shares.push_back(args.batch_size / k + (s < args.batch_size % k ? 1 : 0));

  long steps = 0;
  std::vector<float> losses;
  auto report = [&](double minutes) {
    Json row = Json::object({{"minutes", std::round(minutes * 100) / 100},
                             {"steps", steps},
                             {"positions", steps * args.batch_size},
                             {"learning_rate", optimizer.learning_rate()}});
    if (losses.empty()) {
      row.set("train_loss", Json());
    } else {
      double sum = 0;
      for (float l : losses) sum += l;
      row.set("train_loss", round4(sum / losses.size()));
    }
    Json metrics = evaluate_held_out(game, net, held);  // a named value: members() refers into it
    for (const auto& [key, value] : metrics.members()) row.set(key, value);
    std::cout << row.dump() << std::endl;
    std::ofstream(log_path, std::ios::app) << row.dump() << "\n";
    net.save_weights(weights.string());
  };

  using Parts = std::vector<std::pair<const LabelledSource*, std::vector<long>>>;
  auto draw = [&] {
    Parts parts;
    for (int s = 0; s < k; ++s) {
      std::uniform_int_distribution<long> pick(0, train[s].size() - 1);
      std::vector<long> rows(shares[s]);
      for (auto& r : rows) r = train[s].index[pick(rng)];
      parts.emplace_back(&train[s], std::move(rows));
    }
    return parts;
  };
  Parts next_parts;

  Gradients gradients(net.config(), args.gradients);
  bool mps_grad = gradients.backend() != "mlx";

  double budget = args.minutes * 60;
  auto start = std::chrono::steady_clock::now();
  double next_eval = 0;
  while (true) {
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    bool by_steps = args.steps > 0;
    double progress = by_steps ? static_cast<double>(steps) / args.steps : elapsed / budget;
    bool due = by_steps ? steps % args.eval_every_steps == 0 : elapsed >= next_eval;
    if (due || progress >= 1) {
      report(elapsed / 60);
      losses.clear();
      next_eval += args.eval_every_minutes * 60;
      if (progress >= 1) break;
    }
    double cosine = 0.5 * (1 + std::cos(M_PI * progress));
    optimizer.set_learning_rate(args.learning_rate * cosine);
    // The rows of the next batch are drawn one step ahead, so the system reads their
    // pages while this step's gradient runs.
    if (next_parts.empty()) next_parts = draw();
    auto parts = std::move(next_parts);
    next_parts = draw();
    prefetch(next_parts);
    auto batch = gather(parts);
    auto obs = game.observe(batch.state);
    auto [loss, grads] =
        mps_grad ? gradients(net, obs,
                               mx::astype(mx::equal(mx::expand_dims(batch.action, 1), mx::arange(game.num_actions())),
                                          mx::float32),
                               batch.value, batch.policy_weight, batch.value_weight)
                 : pretrain_loss_and_grad(net, obs, batch);
    optimizer.update(net, grads);
    auto arrays = net.arrays();
    auto state = optimizer.arrays();
    arrays.insert(arrays.end(), state.begin(), state.end());
    arrays.push_back(loss);
    mx::eval(arrays);
    losses.push_back(loss.item<float>());
    ++steps;
  }
  std::cout << "saved " << weights.string() << "; log " << log_path.string() << std::endl;
}

}  // namespace maz
