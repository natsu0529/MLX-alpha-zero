#pragma once

#include <string>
#include <vector>

#include "games/chess/chess.h"
#include "training/labelled.h"
#include "training/runner.h"

namespace maz {

// Samples from the first `positions` records of each pretraining file, in equal shares, as
// the research repository's `train_chess.chessbench_anchor`. Move records train the policy
// only (one-hot target), value records the value only.
Anchor chessbench_anchor(const Chess& game, const std::vector<std::string>& paths, long positions);

// Options of the research repository's `examples/pretrain_chess.py`.
struct PretrainOptions {
  std::vector<std::string> data;      // .npz files of training records
  std::vector<std::string> held_out;  // .npz files to evaluate on
  std::string checkpoint = "checkpoints/chess-pretrained.safetensors";
  double minutes = 10;
  // If positive, train for this many steps instead of `minutes`: the cosine schedule and
  // the evaluations (every `eval_every_steps`) follow the step count, so a run does not
  // depend on how busy the machine is.
  long steps = 0;
  long eval_every_steps = 1000;
  int channels = 64;
  int blocks = 6;
  int batch_size = 512;
  double learning_rate = 2e-3;
  double eval_every_minutes = 2;
  long eval_positions = 16384;  // per file
  int holdout = 50;             // hold out every n-th game (without held_out files)
  uint64_t seed = 0;
  std::string init_weights;     // continue from these weights instead of random ones
  // Where the gradients are computed: auto, mlx, mps32 or mps16 (see `Gradients`).
  std::string gradients = "auto";
};

// Supervised pretraining: predict the move and the value of labelled positions. Every file
// fills an equal share of each batch; the learning rate follows a cosine to zero over
// `minutes`; held-out move accuracy, policy loss and value MSE go to <checkpoint>.log.jsonl.
void pretrain(const PretrainOptions& options);

}  // namespace maz
