#include "training/runner.h"

#include "nn/mps_grad.h"

#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include "nn/network.h"
#include "nn/train.h"
#include "search/gumbel.h"
#include "search/mcts.h"
#include "selfplay/replay.h"
#include "selfplay/selfplay.h"
#include "training/agents.h"
#include "training/json.h"

namespace maz {

namespace fs = std::filesystem;

namespace {

volatile std::sig_atomic_t interrupted = 0;
void on_interrupt(int) { interrupted = 1; }

// x.safetensors -> x<suffix>
fs::path sibling(const fs::path& weights, const std::string& suffix) {
  return weights.parent_path() / (weights.stem().string() + suffix);
}

double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

std::string format_score(double s) {
  char buffer[32];
  std::snprintf(buffer, sizeof buffer, "%6.2f", s);
  return buffer;
}

}  // namespace

Opponents default_opponents(const BatchedGame& game, const RunOptions& options) {
  auto rollout = puct_agent(game, random_rollout_evaluator(game, options.seed + 2),
                            options.rollout_simulations);
  return {
      {"random", {random_agent(game, options.seed + 1), std::nullopt}},
      {"rollout MCTS " + std::to_string(options.rollout_simulations), {rollout, std::nullopt}},
  };
}

void run(const BatchedGame& game, const RunOptions& args, std::optional<Opponents> opponents_in,
         Anchor anchor) {
  Opponents opponents = opponents_in ? *opponents_in : default_opponents(game, args);
  if (args.checkpoint.empty()) throw std::invalid_argument("--checkpoint is required");
  fs::path weights(args.checkpoint);
  if (weights.has_parent_path()) fs::create_directories(weights.parent_path());
  auto optimizer_path = sibling(weights, ".optimizer.safetensors");
  auto buffer_path = sibling(weights, ".buffer.safetensors");
  auto counters_path = sibling(weights, ".json");
  auto log_path = sibling(weights, ".log.jsonl");

  if (!(args.anchor_fraction >= 0 && args.anchor_fraction < 1) ||
      (args.anchor_fraction > 0 && !anchor))
    throw std::invalid_argument("--anchor-fraction must be in [0, 1) and needs anchor data");
  int anchor_size = static_cast<int>(std::lround(args.batch_size * args.anchor_fraction));
  if (args.lr_half_life_minutes &&
      !(std::isfinite(*args.lr_half_life_minutes) && *args.lr_half_life_minutes > 0))
    throw std::invalid_argument("--lr-half-life-minutes must be finite and positive");

  mx::random::seed(args.seed);
  auto shape = game.observation_shape();
  AlphaZeroNet net(NetConfig{shape, game.num_actions(), args.channels, args.blocks});
  AdamW optimizer(args.learning_rate, 1e-4);
  optimizer.init(net);
  ReplayBuffer buffer(args.buffer, args.symmetries ? game.symmetries() : std::nullopt);
  Json counters = Json::object({{"iteration", 0}, {"seconds", 0.0}, {"games", 0},
                                {"loss", std::nan("")}});
  Json schedule = Json::object({{"initial", args.learning_rate},
                                {"half_life_minutes", args.lr_half_life_minutes
                                                          ? Json(*args.lr_half_life_minutes)
                                                          : Json()}});
  if (args.resume && !args.init_weights.empty())
    throw std::invalid_argument("--init-weights starts a new run; it cannot be combined with --resume");
  if (args.resume) {
    net.load_weights(weights.string());
    optimizer.load(optimizer_path.string());
    buffer.load(buffer_path.string());
    std::ifstream in(counters_path);
    std::stringstream text;
    text << in.rdbuf();
    counters = Json::parse(text.str());
    schedule = counters.has("lr_schedule")
                   ? counters["lr_schedule"]
                   : Json::object({{"initial", optimizer.learning_rate()}, {"half_life_minutes", Json()}});
    if (args.lr_half_life_minutes &&
        (schedule["half_life_minutes"].is_null() ||
         *args.lr_half_life_minutes != schedule["half_life_minutes"].number()))
      throw std::invalid_argument("--lr-half-life-minutes differs from the saved schedule");
    std::cout << "resumed " << weights.string() << " at iteration " << counters["iteration"].integer()
              << " (step " << optimizer.step() << ")" << std::endl;
  } else if (fs::exists(counters_path)) {
    throw std::runtime_error(counters_path.string() +
                             " exists: pass --resume or choose another --checkpoint");
  } else if (!args.init_weights.empty()) {
    net.load_weights(args.init_weights);
    std::cout << "starting from " << args.init_weights << std::endl;
  }
  counters.set("lr_schedule", schedule);
  {
    auto arrays = net.arrays();
    auto state = optimizer.arrays();
    arrays.insert(arrays.end(), state.begin(), state.end());
    mx::eval(arrays);
  }

  // A resumed run must not replay the random streams of the run it continues.
  uint64_t seed = args.seed + counters["iteration"].integer();
  mx::random::seed(seed);
  std::mt19937_64 rng(seed);
  auto key = mx::random::key(seed);
  // Search reads the weights through this; it is refreshed after every training phase.
  NetEvaluator inference(game, net, args.inference);
  auto evaluator = inference.evaluator();
  bool kernels = use_search_kernels();

  Actor self_play_actor = [&](const State& state) {
    auto [next, subkey] = mx::random::split(key);
    key = next;
    GumbelOptions options;
    options.use_kernels = kernels;
    options.improved_nonroot = args.improved_nonroot;
    auto result = gumbel_search(game, state, evaluator, args.simulations, std::nullopt, subkey, options);
    return std::make_pair(result.action, result.improved_policy);
  };
  Agent policy_agent = raw_policy_agent(game, net);
  SelfPlay selfplay(game, args.games);
  double selfplay_seconds = 0.0;

  auto save = [&] {
    net.save_weights(weights.string());
    optimizer.save(optimizer_path.string());
    buffer.save(buffer_path.string());
    std::ofstream(counters_path) << counters.dump();
  };

  auto report = [&] {
    net.eval();
    Agent search_agent = gumbel_agent(game, evaluator, args.simulations, args.improved_nonroot);
    Json scores = Json::object({});
    std::string line;
    for (const auto& [name, opponent] : opponents) {
      for (const auto& [kind, agent] : {std::pair<std::string, Agent>{"policy", policy_agent},
                                        std::pair<std::string, Agent>{"search", search_agent}}) {
        auto result = evaluate(game, agent, opponent.first, args.eval_games, opponent.second);
        scores.set(kind + " vs " + name, result.score());
        line += "  " + format_score(result.score());
      }
    }
    Json record = Json::object({
        {"iteration", counters["iteration"]},
        {"minutes", counters["seconds"].number() / 60},
        {"games", counters["games"]},
        {"loss", counters["loss"]},
        {"simulations", args.simulations},
        {"improved_nonroot", args.improved_nonroot},
        {"eval_games", args.eval_games},
        {"selfplay_games_per_second",
         selfplay_seconds > 0 ? Json(selfplay.games_finished() / selfplay_seconds) : Json()},
        {"learning_rate", optimizer.learning_rate()},
        {"scores", scores},
    });
    if (args.save_eval_weights) {
      auto snapshot_dir = sibling(weights, ".snapshots");
      fs::create_directories(snapshot_dir);
      auto snapshot = snapshot_dir / (std::to_string(counters["iteration"].integer()) + ".safetensors");
      net.save_weights(snapshot.string());
      record.set("weights", fs::relative(snapshot, log_path.parent_path()).string());
      record.set("channels", args.channels);
      record.set("blocks", args.blocks);
    }
    std::ofstream(log_path, std::ios::app) << record.dump() << "\n";
    char head[96];
    std::snprintf(head, sizeof head, "%5lld %7.1f %8lld %7.3f", counters["iteration"].integer(),
                  counters["seconds"].number() / 60, counters["games"].integer(),
                  counters["loss"].number());
    std::cout << head << line << std::endl;
  };

  Gradients gradients(net.config(), args.gradients);
  std::cout << "inference=" << inference.backend() << " gradients=" << gradients.backend() << " kernels=" << (kernels ? "True" : "False") << " games=" << args.games
            << " simulations=" << args.simulations
            << " symmetries=" << (args.symmetries && game.symmetries() ? "True" : "False") << "\n";
  std::cout << "score columns (policy = no search, search = Gumbel search):\n";
  for (const auto& [name, opponent] : opponents)
    std::cout << "  policy vs " << name << ", search vs " << name << "\n";
  std::cout << " iter minutes    games    loss  scores" << std::endl;

  auto previous = std::signal(SIGINT, on_interrupt);
  if (counters["iteration"].integer() == 0) report();
  double deadline = counters["seconds"].number() + args.minutes * 60;
  long min_samples = std::max<long>(args.batch_size, args.min_buffer.value_or(0));
  while (counters["seconds"].number() < deadline) {
    auto start = std::chrono::steady_clock::now();
    long finished = selfplay.games_finished();
    net.eval();
    for (int i = 0; i < args.steps_per_iteration; ++i) buffer.add(selfplay.step(self_play_actor));
    selfplay_seconds += seconds_since(start);
    if (buffer.size() >= min_samples) {
      if (!schedule["half_life_minutes"].is_null()) {
        double elapsed_minutes = counters["seconds"].number() / 60;
        optimizer.set_learning_rate(schedule["initial"].number() *
                                    std::pow(0.5, elapsed_minutes / schedule["half_life_minutes"].number()));
      }
      net.train();
      float loss = 0;
      for (int i = 0; i < args.train_steps; ++i) {
        auto [obs, policy, z] = buffer.sample(args.batch_size - anchor_size, rng);
        if (anchor_size) {
          // Self-play samples (both heads trained) followed by weighted anchor samples.
          auto [a_obs, a_policy, a_z, a_pw, a_vw] = anchor(rng, anchor_size);
          auto ones = mx::ones({z.shape(0)});
          loss = train_step(net, optimizer, gradients, mx::concatenate({obs, mx::astype(a_obs, obs.dtype())}, 0),
                            mx::concatenate({policy, mx::astype(a_policy, policy.dtype())}, 0),
                            mx::concatenate({z, mx::astype(a_z, z.dtype())}, 0),
                            mx::concatenate({ones, a_pw}, 0), mx::concatenate({ones, a_vw}, 0));
        } else {
          loss = train_step(net, optimizer, gradients, obs, policy, z);
        }
      }
      counters.set("loss", static_cast<double>(loss));
      inference.refresh();
    }
    counters.set("seconds", counters["seconds"].number() + seconds_since(start));
    counters.set("games", counters["games"].integer() + (selfplay.games_finished() - finished));
    counters.set("iteration", counters["iteration"].integer() + 1);
    if (counters["iteration"].integer() % args.eval_every == 0) {
      report();
      save();
    }
    if (interrupted) {
      std::cout << "interrupted: saving" << std::endl;
      save();
      std::signal(SIGINT, previous);
      throw std::runtime_error("interrupted");
    }
  }
  std::signal(SIGINT, previous);
  if (counters["iteration"].integer() % args.eval_every != 0) report();
  save();
  if (selfplay_seconds > 0) {
    char rate[64];
    std::snprintf(rate, sizeof rate, "%.2f", selfplay.games_finished() / selfplay_seconds);
    std::cout << "Self-play: " << rate << " games/s this run" << std::endl;
  }
  std::cout << "saved " << weights.string() << std::endl;
}

}  // namespace maz
