#pragma once

#include <functional>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <tuple>

#include "selfplay/arena.h"

namespace maz {

// The research repository's `runner.add_arguments` options, with the same defaults.
struct RunOptions {
  double minutes = 10.0;
  int games = 256;              // parallel self-play games
  int simulations = 32;
  bool improved_nonroot = false;
  int channels = 64;
  int blocks = 4;
  int steps_per_iteration = 16;  // self-play moves per iteration
  int train_steps = 32;
  int batch_size = 512;
  double learning_rate = 2e-3;
  std::optional<double> lr_half_life_minutes;
  long buffer = 200'000;
  double anchor_fraction = 0.0;
  std::optional<long> min_buffer;
  bool symmetries = false;
  int eval_every = 10;
  bool save_eval_weights = false;
  int eval_games = 128;
  int rollout_simulations = 100;
  uint64_t seed = 0;
  std::string checkpoint;
  bool resume = false;
  std::string init_weights;
  // Network inference during search: auto, mlx, mps32 or mps16 (see `NetEvaluator`).
  std::string inference = "auto";
  // Where training gradients are computed: auto, mlx, mps32 or mps16 (see `Gradients`).
  std::string gradients = "auto";
};

// Supervised samples mixed into every training batch: given a random generator and a count,
// (observations, policy targets, values, policy weights, value weights).
using Anchor = std::function<std::tuple<mx::array, mx::array, mx::array, mx::array, mx::array>(
    std::mt19937_64&, int)>;

// Evaluation opponents by name: the agent, and optionally the positions the games start
// from (`eval_games / 2` of them, each played with both sides to move). Ordered by name.
using Opponents = std::vector<std::pair<std::string, std::pair<Agent, std::optional<State>>>>;

// A random player and plain MCTS with random rollouts (`runner.default_opponents`).
Opponents default_opponents(const BatchedGame& game, const RunOptions& options);

// Train by Gumbel self-play for `options.minutes`, as the research repository's `runner.run`:
// evaluation against `opponents` every `eval_every` iterations (raw policy and search),
// scores printed and appended to <checkpoint>.log.jsonl, training state saved next to the
// checkpoint (<x>.optimizer.safetensors, <x>.buffer.safetensors, <x>.json) and continued
// with `resume`. With `anchor`, `anchor_fraction` of every batch comes from it.
void run(const BatchedGame& game, const RunOptions& options,
         std::optional<Opponents> opponents = std::nullopt, Anchor anchor = nullptr);

}  // namespace maz
