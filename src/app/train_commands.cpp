// `maz train`, `maz pretrain` and `maz match`.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>

#include "app/args.h"
#include "app/commands.h"
#include "core/profile.h"
#include "games/chess/chess.h"
#include "games/connect4/connect4.h"
#include "games/othello/othello.h"
#include "nn/network.h"
#include "search/gumbel.h"
#include "training/agents.h"
#include "training/chess_training.h"
#include "training/edax.h"
#include "training/runner.h"
#include "training/stockfish.h"
#include "training/uci_engine.h"

namespace maz::app {

namespace fs = std::filesystem;

namespace {

// `runner.add_arguments`, with per-game defaults already in `o`.
void read_run_options(Args& a, RunOptions& o) {
  o.minutes = a.real("minutes", o.minutes);
  o.games = a.integer("games", o.games);
  o.simulations = a.integer("simulations", o.simulations);
  o.improved_nonroot = a.flag("improved-nonroot", o.improved_nonroot);
  o.channels = a.integer("channels", o.channels);
  o.blocks = a.integer("blocks", o.blocks);
  o.steps_per_iteration = a.integer("steps-per-iteration", o.steps_per_iteration);
  o.train_steps = a.integer("train-steps", o.train_steps);
  o.batch_size = a.integer("batch-size", o.batch_size);
  o.learning_rate = a.real("learning-rate", o.learning_rate);
  if (auto v = a.maybe_real("lr-half-life-minutes")) o.lr_half_life_minutes = *v;
  o.buffer = a.integer("buffer", o.buffer);
  o.anchor_fraction = a.real("anchor-fraction", o.anchor_fraction);
  if (auto v = a.maybe_integer("min-buffer")) o.min_buffer = *v;
  o.symmetries = a.flag("symmetries", o.symmetries);
  o.eval_every = a.integer("eval-every", o.eval_every);
  o.save_eval_weights = a.flag("save-eval-weights", o.save_eval_weights);
  o.eval_games = a.integer("eval-games", o.eval_games);
  o.rollout_simulations = a.integer("rollout-simulations", o.rollout_simulations);
  o.seed = a.integer("seed", o.seed);
  o.checkpoint = a.str("checkpoint", o.checkpoint);
  o.resume = a.flag("resume", o.resume);
  o.init_weights = a.str("init-weights", o.init_weights);
  o.inference = a.str("inference", o.inference);
  o.gradients = a.str("gradients", o.gradients);
}

std::string performance(int level, double score) {
  if (score <= 0) return "<" + std::to_string(level);
  if (score >= 1) return ">" + std::to_string(level);
  return std::to_string(std::lround(level + 400 * std::log10(score / (1 - score))));
}

}  // namespace

int train_command(int argc, char** argv) {
  if (argc < 3) throw UsageError("train connect4|othello|chess [options]");
  std::string name = argv[2];
  Args a(argc, argv, 3);
  RunOptions o;

  if (name == "connect4") {
    o.checkpoint = "checkpoints/connect4.safetensors";
    read_run_options(a, o);
    a.finish();
    Connect4 game;
    run(game, o);
    return 0;
  }

  if (name == "othello") {
    o.checkpoint = "checkpoints/othello.safetensors";
    // Random rollouts are slow in Othello, so that baseline is only used without Edax.
    o.rollout_simulations = 8;
    o.eval_games = 64;
    o.eval_every = 50;
    read_run_options(a, o);
    auto edax = a.str("edax", "third_party/edax/edax");
    auto levels = a.integers("edax-levels", {1, 2, 3});
    int opening_plies = a.integer("opening-plies", 6);
    a.finish();
    Othello game;
    std::optional<Opponents> opponents;
    if (fs::exists(edax)) {
      // Edax is deterministic, so its games start from fixed random openings.
      auto start = random_openings(game, o.eval_games / 2, opening_plies, o.seed);
      opponents = Opponents{{"random", {random_agent(game, o.seed + 1), std::nullopt}}};
      for (long level : levels)
        opponents->push_back({"Edax level " + std::to_string(level), {edax_agent(level, edax), start}});
    } else {
      std::cout << edax << " not found: evaluating against rollout MCTS instead of Edax" << std::endl;
    }
    run(game, o, opponents);
    return 0;
  }

  if (name == "chess") {
    o.checkpoint = "checkpoints/chess.safetensors";
    o.init_weights = "checkpoints/chess-chessbench.safetensors";
    o.blocks = 6;
    // One sample is about 24 KB (a 4,672-move policy target), so 100k take 2.4 GB.
    o.buffer = 100'000;
    // The first games to finish are the shortest; training on them alone hurt.
    o.min_buffer = 50'000;
    // Without ChessBench in every batch, self-play drifted away from it and got weaker.
    o.anchor_fraction = 0.5;
    o.learning_rate = 5e-4;
    o.eval_games = 64;
    o.eval_every = 200;
    read_run_options(a, o);
    auto stockfish_levels = a.integers("stockfish-levels", {1600});
    int movetime = a.integer("stockfish-movetime-ms", 100);
    int processes = a.integer("stockfish-processes", 8);
    int opening_plies = a.integer("opening-plies", 4);
    auto anchor_data = a.strings("anchor-data", {"data/chessbench/train-policy.npz",
                                                 "data/chessbench/train-value.npz"});
    long anchor_positions = a.integer("anchor-positions", 5'000'000);
    a.finish();
    std::string baseline = o.init_weights;
    if (!baseline.empty() && !fs::exists(baseline))
      throw UsageError(baseline + " not found: pretrain first or pass --init-weights ''");
    if (o.resume) o.init_weights.clear();  // The run continues from its own saved weights.

    Chess game;
    auto start = random_openings(game, o.eval_games / 2, opening_plies, o.seed);
    Opponents opponents;
    if (find_program("stockfish")) {
      for (long level : stockfish_levels)
        opponents.push_back({"Stockfish " + std::to_string(level),
                             {stockfish_agent(static_cast<int>(level), movetime, processes), start}});
    } else {
      std::cout << "stockfish not found: skipping the Stockfish opponents" << std::endl;
    }
    std::unique_ptr<AlphaZeroNet> baseline_net;
    std::unique_ptr<NetEvaluator> baseline_inference;
    if (!baseline.empty()) {
      baseline_net = std::make_unique<AlphaZeroNet>(
          NetConfig{game.observation_shape(), game.num_actions(), o.channels, o.blocks});
      baseline_net->load_weights(baseline);
      baseline_net->eval();
      baseline_inference = std::make_unique<NetEvaluator>(game, *baseline_net, o.inference);
      opponents.push_back({"start weights + search",
                           {gumbel_agent(game, baseline_inference->evaluator(), o.simulations), start}});
    }
    if (opponents.empty())
      // Rollout MCTS, the runner's other default, is too slow in chess.
      opponents.push_back({"random", {random_agent(game, o.seed + 1), std::nullopt}});
    Anchor anchor;
    if (o.anchor_fraction > 0) anchor = chessbench_anchor(game, anchor_data, anchor_positions);
    run(game, o, opponents, anchor);
    return 0;
  }
  throw UsageError("unknown game " + name + " (connect4, othello or chess)");
}

int pretrain_command(int argc, char** argv) {
  Args a(argc, argv, 2);
  PretrainOptions o;
  o.data = a.positionals();
  if (o.data.empty()) throw UsageError("pretrain DATA.npz ... [--held-out FILES ...]");
  o.held_out = a.strings("held-out", {});
  o.checkpoint = a.str("checkpoint", o.checkpoint);
  o.minutes = a.real("minutes", o.minutes);
  o.steps = a.integer("steps", o.steps);
  o.eval_every_steps = a.integer("eval-every-steps", o.eval_every_steps);
  o.channels = a.integer("channels", o.channels);
  o.blocks = a.integer("blocks", o.blocks);
  o.batch_size = a.integer("batch-size", o.batch_size);
  o.learning_rate = a.real("learning-rate", o.learning_rate);
  o.eval_every_minutes = a.real("eval-every-minutes", o.eval_every_minutes);
  o.eval_positions = a.integer("eval-positions", o.eval_positions);
  o.holdout = a.integer("holdout", o.holdout);
  o.seed = a.integer("seed", o.seed);
  o.init_weights = a.str("init-weights", "");
  o.gradients = a.str("gradients", o.gradients);
  a.finish();
  pretrain(o);
  return 0;
}

namespace {

// How the drawn games of a chess match ended, read from their final positions.
struct DrawCounts {
  int repetition = 0, fifty = 0, insufficient = 0, stalemate = 0;
  // Draws by repetition or the 50-move rule with the agent at least a minor piece up.
  int agent_ahead = 0;
};

// `agent_sign[i]` is +1 where the agent played White in game i. A draw counts under the
// first rule that holds, in the order of the fields; stalemate is what is left.
void count_draws(const State& end, const std::vector<float>& results, const std::vector<int>& agent_sign,
                 DrawCounts& counts) {
  auto board = mx::astype(end.at("board"), mx::int32);
  auto halfmove = mx::astype(end.at("halfmove"), mx::int32);
  auto repetitions = mx::astype(end.at("repetitions"), mx::int32);
  mx::eval(board, halfmove, repetitions);
  static const int kValue[7] = {0, 1, 3, 3, 5, 9, 0};
  for (size_t i = 0; i < results.size(); ++i) {
    if (results[i] != 0) continue;
    const int* squares = board.data<int32_t>() + i * 64;
    int material = 0, pieces = 0, knights = 0, light = 0, dark = 0, others = 0;
    for (int s = 0; s < 64; ++s) {
      int kind = std::abs(squares[s]);
      material += (squares[s] > 0 ? 1 : -1) * kValue[kind];
      if (kind == 0 || kind == 6) continue;
      ++pieces;
      if (kind == 3) ((((s >> 3) + (s & 7)) & 1) ? light : dark)++;
      else if (kind == 2) ++knights;
      else ++others;
    }
    bool claimed = true;
    if (repetitions.data<int32_t>()[i] >= 2) ++counts.repetition;
    else if (halfmove.data<int32_t>()[i] >= 100) ++counts.fifty;
    else claimed = false;
    if (claimed) {
      if (material * agent_sign[i] >= 3) ++counts.agent_ahead;
    } else if (pieces == 0 || (pieces == 1 && others == 0) ||
               (others == 0 && knights == 0 && (light == 0 || dark == 0))) {
      ++counts.insufficient;
    } else {
      ++counts.stalemate;
    }
  }
}

}  // namespace

int match_command(int argc, char** argv) {
  if (argc < 3) throw UsageError("match chess|othello --checkpoint W [options]");
  std::string name = argv[2];
  Args a(argc, argv, 3);
  auto checkpoint = a.maybe_str("checkpoint");
  if (!checkpoint) throw UsageError("--checkpoint is required");
  auto simulations = a.integers("simulations", {128});
  bool no_policy = a.flag("no-policy");
  int games = a.integer("games", 100);
  uint64_t seed = a.integer("seed", 0);
  std::string backend = a.str("inference", "auto");
  if (games < 2 || games % 2) throw UsageError("--games must be even and at least two for paired openings");

  std::unique_ptr<BatchedGame> game;
  std::unique_ptr<AlphaZeroNet> opponent_net;
  std::unique_ptr<NetEvaluator> opponent_inference;
  std::vector<std::pair<std::string, std::function<Agent()>>> opponents;
  int opening_plies;
  // Chess only: also print how the drawn games ended.
  bool endings = false;
  std::string header;
  if (name == "chess") {
    auto levels = a.integers("levels", {1320, 1600, 2000});
    opening_plies = a.integer("opening-plies", 4);
    endings = a.flag("endings");
    int movetime = a.integer("movetime-ms", 100);
    int processes = a.integer("processes", 8);
    game = std::make_unique<Chess>();
    if (auto other = a.maybe_str("opponent")) {
      // Another network with search instead of Stockfish, to compare two networks at
      // simulation counts that take the same time.
      int sims = a.integer("opponent-simulations", 32);
      opponent_net = std::make_unique<AlphaZeroNet>(AlphaZeroNet::from_file(*other, game->observation_shape()));
      opponent_net->eval();
      opponent_inference = std::make_unique<NetEvaluator>(*game, *opponent_net, backend);
      auto* g = game.get();
      auto ev = opponent_inference->evaluator();
      opponents.push_back({*other + " + Gumbel, " + std::to_string(sims) + " sims",
                           [=] { return gumbel_agent(*g, ev, sims); }});
      header = "network against network";
    } else {
      for (long level : levels)
        opponents.push_back({"Stockfish " + std::to_string(level),
                             [=] { return stockfish_agent(static_cast<int>(level), movetime, processes); }});
      header = "Stockfish " + std::to_string(movetime) + " ms per move";
    }
  } else if (name == "othello") {
    auto levels = a.integers("levels", {1, 2, 3});
    opening_plies = a.integer("opening-plies", 6);
    auto edax = a.str("edax", "third_party/edax/edax");
    game = std::make_unique<Othello>();
    for (long level : levels)
      opponents.push_back({"Edax level " + std::to_string(level),
                           [=] { return edax_agent(static_cast<int>(level), edax); }});
    header = "Edax without book";
  } else {
    throw UsageError("unknown game " + name + " (chess or othello)");
  }
  a.finish();

  auto start = random_openings(*game, games / 2, opening_plies, seed);
  auto net = AlphaZeroNet::from_file(*checkpoint, game->observation_shape());
  net.eval();
  std::vector<std::pair<std::string, Agent>> agents;
  if (!no_policy) agents.push_back({"network, policy only", raw_policy_agent(*game, net)});
  NetEvaluator inference(*game, net, backend);
  auto evaluator = inference.evaluator();
  for (long sims : simulations)
    agents.push_back({"network + Gumbel, " + std::to_string(sims) + " sims",
                      gumbel_agent(*game, evaluator, static_cast<int>(sims))});
  std::cout << games << " games per cell, " << opening_plies << " random opening plies, " << header
            << std::endl;
  for (const auto& [agent_name, agent] : agents) {
    for (const auto& [opponent_name, make] : opponents) {
      auto began = std::chrono::steady_clock::now();
      MatchResult result;
      DrawCounts draws;
      if (endings) {
        // `evaluate`, keeping the final positions. The agent has the colour to move at
        // the start in the first half and the other colour in the second.
        auto opponent = make();
        auto to_move = mx::astype(start.at("player"), mx::int32);
        mx::eval(to_move);
        std::vector<int> sign(to_move.data<int32_t>(), to_move.data<int32_t>() + games / 2);
        for (int half = 0; half < 2; ++half) {
          State end;
          auto scores = half == 0 ? play_match(*game, agent, opponent, games / 2, start, &end)
                                  : play_match(*game, opponent, agent, games / 2, start, &end);
          for (float& r : scores) {
            if (half == 1) r = -r;
            (r > 0 ? result.wins : r == 0 ? result.draws : result.losses)++;
          }
          count_draws(end, scores, sign, draws);
          for (int& s : sign) s = -s;
        }
      } else {
        result = evaluate(*game, agent, make(), games, start);
      }
      double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
      bool stockfish = opponent_name.rfind("Stockfish ", 0) == 0;
      int level = stockfish ? std::stoi(opponent_name.substr(opponent_name.rfind(' ') + 1)) : 0;
      char line[512];
      std::snprintf(line, sizeof line, "%-30s vs %s: score %.3f (%d-%d-%d), performance %s, %.0f s",
                    agent_name.c_str(), opponent_name.c_str(), result.score(), result.wins, result.draws,
                    result.losses, stockfish ? performance(level, result.score()).c_str() : "-",
                    seconds);
      std::cout << line << std::endl;
      if (endings)
        std::cout << "  draws: " << draws.repetition << " by repetition and " << draws.fifty
                  << " by the 50-move rule (the network was at least a piece up in "
                  << draws.agent_ahead << " of those " << draws.repetition + draws.fifty << "), "
                  << draws.insufficient << " insufficient material, " << draws.stalemate
                  << " stalemate" << std::endl;
    }
  }
  return 0;
}

// Where the time of one Gumbel search goes: `--repeats` searches without profiling for
// the time, then as many with a wait after every phase for the shares.
int profile_command(int argc, char** argv) {
  if (argc < 3 || std::string(argv[2]) != "chess") throw UsageError("profile chess --checkpoint W [options]");
  Args a(argc, argv, 3);
  auto checkpoint = a.maybe_str("checkpoint");
  if (!checkpoint) throw UsageError("--checkpoint is required");
  auto simulations = a.integers("simulations", {128});
  int batch = a.integer("batch", 256);
  int plies = a.integer("plies", 30);
  int repeats = a.integer("repeats", 3);
  uint64_t seed = a.integer("seed", 0);
  std::string backend = a.str("inference", "auto");
  bool root_parallel = a.flag("root-parallel");
  a.finish();

  Chess game;
  auto net = AlphaZeroNet::from_file(*checkpoint, game.observation_shape());
  net.eval();
  NetEvaluator inference(game, net, backend);
  auto evaluator = inference.evaluator();
  auto state = random_openings(game, batch, plies, seed);
  auto [done, value] = game.terminal(state);
  int finished = mx::sum(done).item<int>();
  if (finished) throw UsageError(std::to_string(finished) + " of the positions are finished games; use fewer --plies");
  GumbelOptions options;
  options.use_kernels = use_search_kernels();
  options.root_parallel = root_parallel;
  auto noise = mx::zeros({batch, game.num_actions()});
  auto search = [&](int sims) {
    auto result = gumbel_search(game, state, evaluator, sims, noise, std::nullopt, options);
    mx::eval({result.action, result.improved_policy, result.visit_counts, result.root_value});
  };

  std::cout << batch << " chess positions after " << plies << " random plies, kernels "
            << (options.use_kernels ? "on" : "off")
            << (root_parallel ? ", one tree per considered root action" : "") << std::endl;
  search(static_cast<int>(simulations.front()));  // compiles the kernels and the graph
  for (long sims : simulations) {
    double best = 1e30;
    for (int i = 0; i < repeats; ++i) {
      auto began = std::chrono::steady_clock::now();
      search(static_cast<int>(sims));
      best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count());
    }
    std::map<std::string, std::vector<double>> runs;
    std::vector<std::string> order;
    for (int i = 0; i < repeats; ++i) {
      profile::start(true);
      search(static_cast<int>(sims));
      for (const auto& [phase, seconds] : profile::seconds()) {
        if (!runs.count(phase)) order.push_back(phase);
        runs[phase].push_back(seconds);
      }
      profile::start(false);
    }
    double total = 0;
    for (auto& [phase, seconds] : runs) total += *std::min_element(seconds.begin(), seconds.end());
    char line[256];
    std::snprintf(line, sizeof line, "%ld simulations: %.0f ms (%.2f ms per simulation), best of %d; %.0f ms with a wait after every phase",
                  sims, best * 1e3, best * 1e3 / sims, repeats, total * 1e3);
    std::cout << line << std::endl;
    for (const auto& phase : order) {
      double seconds = *std::min_element(runs[phase].begin(), runs[phase].end());
      std::snprintf(line, sizeof line, "  %-40s %8.1f ms  %5.1f%%  %6.3f ms per simulation",
                    phase.c_str(), seconds * 1e3, 100 * seconds / total, seconds * 1e3 / sims);
      std::cout << line << std::endl;
    }
  }
  return 0;
}

}  // namespace maz::app
