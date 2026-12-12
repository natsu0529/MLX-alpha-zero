# mlx-alpha-zero

AlphaZero-style self-play training in C++ on [MLX](https://github.com/ml-explore/mlx) and Metal, for Apple Silicon. The goal: the strongest game-playing agent after one night of training on one Mac (8 hours on an M5 with 24 GB, supervised pretraining included), playable on a 16 GB Mac.

This is the C++ port of the research repository [mac-alpha-zero](../mac-alpha-zero), which stays the place for experiments and the correctness oracle. Every module here is tested against fixtures written by the research code.

## Build

```sh
cd ../mac-alpha-zero && uv sync && cd -   # MLX comes from the research repo's environment
make fixtures                             # oracle outputs for the tests
make test
```

## Use

```sh
build/maz train connect4 --minutes 10
build/maz train othello --minutes 60 --edax ../mac-alpha-zero/third_party/edax/edax
build/maz pretrain data/chessbench/train-policy.npz data/chessbench/train-value.npz \
    --held-out data/chessbench/test-policy.npz data/chessbench/test-value.npz --minutes 480
build/maz train chess --minutes 60        # self-play from the pretrained weights, ChessBench-anchored
build/maz match chess --checkpoint checkpoints/chess-chessbench.safetensors   # vs Stockfish levels
build/maz match othello --checkpoint checkpoints/othello.safetensors --edax third_party/edax/edax
build/maz play chess --checkpoint W       # or: play othello
build/maz uci --checkpoint W              # chess engine for UCI GUIs
```

Options and defaults follow the research repository's scripts. Checkpoints, logs and optimizer state are compatible with the research code; the replay buffer is saved as `.safetensors` instead of `.npz`. Pretraining reads the research repository's `.npz` data files directly.

Stockfish and Edax are GPL-3.0 programs. They are only run as separate processes and never part of this code. ChessBench (DeepMind, CC BY 4.0) must be credited wherever weights trained on it go.

## Status (December 10, 2026)

- All modules are ported and match the research code: rules (Connect4, Othello, chess with its Metal kernels), PUCT and Gumbel search with the fused kernels (bit for bit in float64), the network, AdamW and BatchNorm (to 1e-5), self-play, the replay buffer, matches, the training runner, ChessBench pretraining, and the Stockfish and Edax opponents. MLX random keys give the same draws as in Python, so random self-play and matches reproduce the research results exactly. For example, the research Othello checkpoint scores 4-0-28 and 6-1-25 against Edax level 1 here and in Python.
- Speed: the straight port is no faster. One 32-simulation Gumbel search over 256 chess games takes 622 ms in C++ and 630 ms in Python. In one 3-minute chess self-play run each (not yet repeated), C++ played 1.75 games/s and Python 2.00. The network's 33 evaluations per search take about 8 ms each, about 260 ms or 40% of the search; the rest is the tree work and the rules on the GPU. Speed has to come from changing that work, not from leaving Python.

## Where the search time goes (December 10, 2026, M5)

One 32-simulation Gumbel search over 256 chess positions, with the 64×6 ChessBench network and the Metal kernels. Each phase was timed with a GPU sync after it, so the totals (590–710 ms over three runs) are above the unsynced 622 ms. Other apps were running, and single numbers moved by up to ±30% between runs.

| Phase | Share |
|---|---:|
| Network forward (33 calls, 11–14 ms each) | 62–65% |
| Tree descent kernel (about 3 ms per simulation) | 14–15% |
| Writing priors and legal moves into the (B, N, 4,672) tree arrays | 4–5% |
| Legal mask and terminal check (two calls of the same rules kernel) | 4% |
| Observation and softmax | 4% |
| Rules step, state gathers and writes, linking, backup | 8% |

What the measurements say:

- **The network runs far below the GPU's speed.** MLX `conv2d` on 8×8 boards reached 1.1–1.8 TFLOPS at every width from 64 to 256 channels. Large float32 matmuls reached 6 TFLOPS on the same machine. Per position, batch 256 was the fastest of 64, 128, 256, 512 and 1024. Inside the search, a forward pass took 11–14 ms, against 8 ms on its own.
- **float16 is not a reliable win yet.** It was faster at batches 128 and 512 and slower at 256. The top move agreed with float32 on 99–100% of positions.
- **A transformer uses the GPU better.** Six layers of width 128 over the 64 squares ran at about 3.2 TFLOPS in float16 (13 ms for a batch of 256), against about 1.3 TFLOPS for the convolutions. Whether it is stronger per GPU-hour has to be tested in the research repository.
- **The descent kernel uses one GPU thread per tree,** and that thread scans all 4,672 actions at every level.

Correction: the 14–15% listed as "tree descent kernel" was mostly the Gumbel root action, about thirty MLX operations over (B, 4,672) arrays that were evaluated together with the kernel. The descent kernel itself took 4%.

## Speedups (December 10, 2026, M5)

Same search as above: 256 chess positions, 32 simulations, 64×6 network. Times are the best of three runs of five searches on a quiet machine.

| Change | Search time |
|---|---:|
| Start (MLX network, one GPU thread per tree) | 311 ms |
| Network through MPSGraph in float32 | 231 ms |
| Network through MPSGraph in float16 | 171 ms |
| Gumbel root action as one Metal kernel, and 32 GPU threads per tree in the descent | 120 ms |

Three minutes of chess self-play (256 games, no training) went from 1.75 to 5.91 games per second. With the MLX network and the new kernels it was 2.51. Each is one run.

- **MPSGraph for inference** (`src/nn/mps_net.mm`, `--inference auto|mlx|mps32|mps16`). A forward pass over 256 positions takes 2.2 ms in float16 and 4.0 ms in float32, against 7.2 ms in MLX. MLX's `conv2d` gains nothing from float16 for 64 channels: by its source (v0.32.4), a 64-channel 3×3 convolution takes neither the Winograd path nor the M5 matmul path. The float32 MPSGraph output matches MLX on the CPU to 1e-4; float16 picks the same top move on 99.6% of positions. Training stays in MLX, and the weights are copied after each training phase (about 50 ms).
- **Gumbel root action kernel** (`kernels::gumbel_root_action`). On 256 chess positions at plies 4, 30 and 80, with and without noise, the search gave the same visit counts with and without the kernels.
- **Descent with 32 threads per tree.** 14.6 ms to 6.9 ms per search, same result.
- **One rules kernel call** for the legal mask and the terminal check (`BatchedGame::legal_and_terminal`). No measurable change (117 ms either way, best of three on a quiet machine); kept because it is one call less.

Tried and dropped: compiling the root action with `mx::compile` made the search slower (172 ms to 223 ms).

After these changes the network is still about 60% of a search (2.2 ms of each 3.7 ms simulation). Wider networks use the GPU better in MPSGraph: 13 convolutions on 256 positions reach 5.9 TFLOPS at 64 channels, 9.4 at 128 and 11.3 at 256 (float16).

## Training speed (December 10–11, 2026, M5)

Other programs were using the machine during these measurements, so the times are only comparable within one row, and the training comparisons use the same number of steps instead of the same time (`maz pretrain --steps`).

- **Reading batches.** Random rows of the 3 GB ChessBench files cost one page fault each; reading a batch of 512 took 151 ms, as long as its gradient step. Asking the system for the next batch's pages one step ahead (`NpzFile::prefetch`) brought it to 8.5 ms. The batches are the same.
- **Gradients through MPSGraph** (`src/nn/mps_grad.mm`, `maz pretrain --gradients mlx|mps32|mps16`). Loss and gradients for 512 positions of the 64×6 network took 248 ms in MLX, 176 ms in MPSGraph float32 and 92 ms with float16 activations in one measurement, and 183, 200 and 125 ms in another. The float32 gradients match MLX's (cosine 0.999994); with float16 the cosine is 0.997. Training and pretraining use float16 activations with BatchNorm in float32 by default (`--gradients auto`).
- **Tried and dropped:** a convolution whose weight gradient is one matmul over im2col patches. Same gradients, no faster.

Held-out results after 6,000 steps of batch 512 from the same batches (64×6 unless noted):

| Run | Move accuracy | Policy loss | Value MSE |
|---|---:|---:|---:|
| MLX gradients | 0.2837 | 2.7645 | 0.0720 |
| MPSGraph float32 | 0.2809 | 2.7871 | 0.0733 |
| MPSGraph float16, BatchNorm in float16 too | 0.2757 | 2.8263 | 0.0738 |
| MPSGraph float16, BatchNorm in float32 (the default now) | 0.2893 | 2.7640 | 0.0750 |
| MLX gradients, 64×12 | 0.2873 | 2.7508 | 0.0703 |
| MLX gradients, 96×10 | 0.3016 | 2.6999 | 0.0675 |
| MPSGraph float16 gradients, 128×6 | 0.2947 | 2.7380 | 0.0685 |

At 3 million positions the four sizes are within 0.065 nats of each other; an overnight run sees a hundred times more, so this does not decide the size. What it does show: depth alone (64×12) gained 0.014 nats for 1.5 times the inference time, and the 128×6 run with MPSGraph gradients took 16.7 minutes on the busy machine, less than the 64×6 run with MLX gradients (20.2 minutes) and far less than 96×10 with MLX (63.5 minutes).

## Network size at equal time (December 11, 2026, M5, quiet machine)

`scripts/overnight_arch.sh`: 60 minutes of ChessBench pretraining per size with MPSGraph gradients, then 128 games per cell at about the same search time (64×6 gets twice the simulations of the wider networks). One run each.

| | 64×6 | 96×10 | 128×6 |
|---|---:|---:|---:|
| Training steps in 60 minutes (batch 512) | 88,674 | 29,998 | 33,842 |
| Held-out move accuracy | 0.4125 | 0.4025 | 0.3981 |
| Held-out policy loss | 1.9225 | 2.0370 | 2.0347 |
| Held-out value MSE | 0.0410 | 0.0446 | 0.0438 |
| Search vs Stockfish 1600 (64 / 32 / 32 simulations) | 0.328 | 0.207 | 0.152 |
| Against 64×6 with 64 simulations, using 32 | – | 0.285 | 0.293 |

64×6 wins at this budget: it trains three times as many steps per hour and searches twice as much per move. With 32 simulations it scored 0.234 against Stockfish 1600, still above both wider networks. The wider networks may catch up over a longer pretraining; that is not measured.

Speed on the quiet machine: 600 pretraining steps (with the evaluations before and after) took 77 s with MLX gradients and 22 s with MPSGraph float16 gradients. Chess self-play with 64×6 ran at 9.97 games per second (256 games, 32 simulations, 3 minutes), against 1.75 before the speedups and 2.00 in the research repository.

## The overnight run (December 12, 2026, M5)

`scripts/overnight.sh`: 8 hours of training for 64×6 — 6 hours of ChessBench pretraining (543,112 steps of 512 positions), then 2 hours of self-play (56,619 games at 11.7 games per second) with half of every batch from ChessBench. 128 games per cell, 128-simulation Gumbel search, Stockfish at 100 ms per move. One run.

| Weights | vs Stockfish 1320 | vs Stockfish 1600 | vs Stockfish 2000 |
|---|---:|---:|---:|
| After pretraining (6 hours) | 0.820 | 0.559 | 0.336 |
| After self-play (8 hours in all) | 0.977 | 0.801 | 0.477 |

- The number to beat was 0.550 against Stockfish 1600, from 8 hours of pretraining in the research repository. Six hours of pretraining here reach the same (0.559), and the two hours of self-play add 0.24.
- Against the pretrained weights, the self-play weights scored 0.602 (46 wins, 62 draws, 20 losses).
- Without search the network scored 0.164 against Stockfish 1600 (0.141 after pretraining).
- Pretraining ended at 0.4615 held-out move accuracy, policy loss 1.713 and value MSE 0.0308. It was still improving slowly when the cosine schedule ended.
- During self-play, the 32-simulation score against Stockfish 1600 (64 games) went 0.359, 0.453, 0.477, 0.523, 0.539, 0.477, 0.594: noisy, with no clear plateau inside two hours.

The weights are trained on ChessBench (DeepMind, CC BY 4.0).

Still open:

1. **Trees that store only the legal moves** (at most 218 in chess) instead of all 4,672. Writing priors and legal moves is now about 12% of a search when synced.
2. **Observation as a kernel**, and keeping the MPSGraph input and output on the GPU instead of copying through host memory.
3. **A wider or different network** at the same time per position. That is a research question for `../mac-alpha-zero`.
