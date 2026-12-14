# Measurements

Everything measured while porting and speeding up, oldest first, on an M5 with 24 GB. The paths are in this repository unless they name the research repository, [mac-alpha-zero](https://github.com/natsu0529/mac-alpha-zero).

## The straight port (December 10, 2026)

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

## Four hours of each (December 12–13, 2026, M5)

The same script with `PRETRAIN_MINUTES=240 SELFPLAY_MINUTES=240`: 370,331 pretraining steps, then 114,132 self-play games at 11.85 games per second. Same matches as above. One run.

| Weights | vs Stockfish 1320 | vs Stockfish 1600 | vs Stockfish 2000 |
|---|---:|---:|---:|
| After pretraining (4 hours) | 0.840 | 0.582 | 0.344 |
| After self-play (8 hours in all) | 0.977 | 0.723 | 0.418 |
| For comparison: 6 hours + 2 hours | 0.977 | 0.801 | 0.477 |

- **More self-play did not help.** 4 + 4 scored 0.078 and 0.059 below 6 + 2 against Stockfish 1600 and 2000. With 128 games per cell that is about 1.4 standard errors, so the two splits are not told apart; what the run rules out is a clear gain from doubling the self-play.
- **Self-play stops gaining within the first hour.** The 32-simulation score against Stockfish 1600 (64 games per point) went from 0.438 to 0.539 in the first 24 minutes and then stayed between 0.52 and 0.63 for the remaining 3.6 hours. Against the start weights it stayed between 0.50 and 0.67 throughout.
- **Pretraining stops paying in match score before 4 hours.** Four hours gave 0.582 against Stockfish 1600 and six gave 0.559, although held-out move accuracy still rose (0.4531 to 0.4615).
- Draws against Stockfish 1600 fell from 69 to 7 after self-play, as in the first run (81 to 3).
- Against its own pretrained weights the self-play network scored 0.586 (0.602 in the first run).

Both phases flatten inside the 8 hours for the 64×6 network, so more time in either is not what limits it. The run-to-run spread of one setting is still unmeasured.

## A larger network over the whole night (December 13, 2026, M5)

The same script with `CHANNELS=96 BLOCKS=10 SIMULATIONS="128 64"`: 6 hours of pretraining (204,424 steps, against 543,112 for 64×6), then 2 hours of self-play (25,786 games at 6.03 games per second, against 56,619 at 11.7). 128 games per cell against Stockfish. One run.

| Weights | Search | vs Stockfish 1320 | vs Stockfish 1600 | vs Stockfish 2000 |
|---|---|---:|---:|---:|
| 64×6, 6 + 2 hours (v0.1.0) | 128 simulations | 0.977 | 0.801 | 0.477 |
| 96×10, 6 + 2 hours | 128 simulations | 0.992 | 0.836 | 0.535 |
| 96×10, 6 + 2 hours | 64 simulations | 0.957 | 0.758 | 0.484 |
| 96×10, pretraining only | 128 simulations | 0.781 | 0.609 | 0.461 |
| 64×6, pretraining only | 128 simulations | 0.820 | 0.559 | 0.336 |

Against Stockfish the two sizes are within the noise of 128 games. Played against each other over 256 games, they are not:

| 96×10 against 64×6 with 128 simulations | Score of 96×10 |
|---|---:|
| 64 simulations (about the same time per move) | 0.377 (60 wins, 73 draws, 123 losses) |
| 128 simulations (about twice the time per move) | 0.572 (109 wins, 75 draws, 72 losses) |

- **The larger network is better, and not by enough.** After six hours it is ahead on held-out data (move accuracy 0.4709 against 0.4615, policy loss 1.660 against 1.713, value MSE 0.0278 against 0.0308) and without search (0.141 against 0.047 against Stockfish 2000, 0.242 against 0.164 against Stockfish 1600). With the same number of simulations it beats 64×6. With the same time per move it loses clearly, because it searches half as much.
- **Self-play did not make it stronger against itself.** The self-play weights scored 0.500 against their own pretrained weights (23 wins, 82 draws, 23 losses), while their score against Stockfish 1600 rose from 0.609 to 0.836 and the draws there fell from 78 to 6. For 64×6 the same match gave 0.602 and 0.586. So part of what self-play adds against Stockfish is a style that Stockfish at these levels handles badly, not strength.
- 64×6 stays the network to release.

## What self-play changes (December 14, 2026)

The weights of the three nights above, before and after their self-play phase, measured without Stockfish's Elo levels. No training.

Held-out ChessBench data (`maz pretrain --init-weights W --steps 1 --learning-rate 1e-12`, the row before the step):

| Run | Weights | Move accuracy | Policy loss | Value MSE |
|---|---|---:|---:|---:|
| 64×6, 6 + 2 | pretrained | 0.4615 | 1.713 | 0.0308 |
| | after self-play | 0.4412 | 1.818 | 0.0384 |
| 64×6, 4 + 4 | pretrained | 0.4531 | 1.743 | 0.0321 |
| | after self-play | 0.4296 | 1.851 | 0.0416 |
| 96×10, 6 + 2 | pretrained | 0.4709 | 1.660 | 0.0278 |
| | after self-play | 0.4504 | 1.761 | 0.0381 |

Move quality by Stockfish 16's win probabilities on 4,096 ChessBench test positions (the research repository's `benchmarks/chessbench_moves.py`): regret is the mean win probability lost against the best move, a blunder loses at least 0.2.

| Weights | Search | Accuracy | Regret | Blunders |
|---|---|---:|---:|---:|
| 64×6 pretrained | none / 32 / 128 simulations | 0.474 / 0.506 / 0.539 | 0.0319 / 0.0192 / 0.0148 | 0.034 / 0.013 / 0.006 |
| 64×6 after self-play | none / 32 / 128 | 0.458 / 0.501 / 0.521 | 0.0327 / 0.0196 / 0.0157 | 0.036 / 0.012 / 0.008 |
| 96×10 pretrained | none / 32 / 128 | 0.483 / 0.523 / 0.539 | 0.0283 / 0.0173 / 0.0141 | 0.029 / 0.010 / 0.005 |
| 96×10 after self-play | none / 32 / 128 | 0.477 / 0.505 / 0.526 | 0.0281 / 0.0188 / 0.0152 | 0.029 / 0.010 / 0.006 |

Self-play weights against their own pretrained weights, 128 simulations each:

| Run | Games | Score | Elo difference |
|---|---:|---:|---:|
| 64×6, 6 + 2 | 512 | 0.571 (150 wins, 285 draws, 77 losses) | about +50 |
| 64×6, 4 + 4 | 512 | 0.561 (156 wins, 262 draws, 94 losses) | about +43 |
| 96×10, 6 + 2 | 128 | 0.500 (23 wins, 82 draws, 23 losses) | 0 |

- **Self-play does not improve the moves on ChessBench positions.** With the anchor in every batch the network still moves away from ChessBench (0.10 nats of policy loss, a quarter more value error), and its moves on those positions are the same or slightly worse by Stockfish 16's judgement.
- **Against its own start the 64×6 network gains about 50 Elo,** five standard errors over 512 games, in both runs.
- **Against Stockfish 1600 it gains about 200 Elo** (0.559 to 0.801). Most of that gain is wins in games that the pretrained network drew (81 draws before, 3 after).
- **Those draws were won games.** `maz match chess --endings` reads how each drawn game ended from its final position. Against Stockfish 1600 over 128 games with 128 simulations:

  | Weights (64×6, 6 + 2) | Score | Draws | By repetition | By the 50-move rule | Network at least a piece up | Other |
  |---|---:|---:|---:|---:|---:|---:|
  | pretrained | 0.547 (34 wins, 22 losses) | 72 | 39 | 29 | 62 of those 68 | 4 |
  | after self-play | 0.836 (105 wins, 19 losses) | 4 | 2 | 1 | 0 of those 3 | 1 |

  The pretrained network reached a position at least a minor piece ahead in 62 of 128 games and then repeated moves or ran out the 50-move rule. Had it won those, it would have scored 0.79. Self-play taught it to finish them, and that is nearly all of the gain against Stockfish: skill, and one that a set of single positions (the move-quality table above) does not measure. ChessBench positions carry no game history, so pretraining never shows the network a repetition.
- The rematches also show the spread of the match itself: 0.547 and 0.836 here against 0.559 and 0.801 two days earlier, same weights and settings.
- For "how much stronger is one network than another" the direct match is the measure; the Stockfish levels weight the ability to convert heavily.

## Long pretraining, half an hour of self-play (December 14, 2026, M5)

`PRETRAIN_MINUTES=450 SELFPLAY_MINUTES=30 EVAL_EVERY=100 BASELINE=checkpoints/overnight/chess.safetensors`: 707,458 pretraining steps, then 14,513 self-play games at 11.9 games per second. 64×6. One run. `BASELINE` adds 256-game matches against the 6 + 2 weights (v0.1.0), 128 simulations each.

| Weights | vs Stockfish 1320 | vs Stockfish 1600 | vs Stockfish 2000 | vs the 6 + 2 weights |
|---|---:|---:|---:|---:|
| After pretraining (7.5 hours) | 0.793 | 0.551 | 0.363 | 0.459 (53 wins, 129 draws, 74 losses) |
| After self-play (8 hours in all) | 0.973 | 0.746 | 0.477 | 0.508 (88 wins, 84 draws, 84 losses) |
| For comparison: 6 + 2 | 0.977 | 0.801, 0.836 | 0.477 | – |

- **The split does not matter.** 7.5 + 0.5 is level with 6 + 2 in the direct match, and 4 + 4 was within the noise against Stockfish. Three nights of 64×6 with 0.5, 2 and 4 hours of self-play end at the same strength.
- **Half an hour of self-play is enough to learn to finish games.** Against Stockfish 1600 the pretrained weights drew 71 games, 62 of them at least a piece up; after 30 minutes of self-play, 9 draws, 2 of them a piece up. The 32-simulation score against Stockfish 1600 went from 0.305 to 0.586 in the first 5.4 minutes of self-play (2,487 games).
- **Pretraining past six hours adds little:** held-out move accuracy 0.4633 and policy loss 1.695 after 7.5 hours, against 0.4615 and 1.713 after 6.
- The pretrained weights lose to the 6 + 2 weights (0.459) for the same reason they draw Stockfish: 65 of their 112 draws by repetition or the 50-move rule came a piece up.

For 64×6 the eight hours are not what limits the result any more. From the 96×10 night: at the same number of simulations the larger network scored 0.572 against 64×6, and with half the simulations 0.377, so in that match halving the search cost about 140 Elo and the better network gained about 50.

## Simulations and strength (December 14, 2026, M5)

The v0.1.0 weights (64×6) at different simulation counts. No training. One match each.

Against itself at 128 simulations, 256 games:

| Simulations | Score | Wins, draws, losses | Elo against 128 |
|---:|---:|---|---:|
| 32 | 0.098 | 8, 34, 214 | −386 |
| 64 | 0.312 | 44, 72, 140 | −137 |
| 256 | 0.672 | 134, 76, 46 | +125 |
| 512 | 0.881 | 209, 33, 14 | +348 |

Against Stockfish, 128 games each (the 128-simulation row is from the overnight run and its repeat):

| Simulations | vs Stockfish 1600 | vs Stockfish 2000 | Time for the 2000 match |
|---:|---:|---:|---:|
| 128 | 0.801, 0.836 | 0.477 | 289 s |
| 256 | 0.855 | 0.547 | 414 s |
| 512 | 0.887 | 0.734 (84 wins, 20 draws, 24 losses) | 746 s |

- **Doubling the search is worth more than anything tried in training.** Self-play added about 50 Elo and the 96×10 network about 50; one doubling of simulations adds 125 or more against the same network, and against Stockfish 2000 four times the search moves the score from 0.477 to 0.734 (about 190 Elo).
- **No plateau up to 512.** The step from 256 to 512 is as large as the one before it.
- Matches against the same network overstate the gain: against Stockfish 2000 the first doubling gave about 50 Elo, not 125. With 128 games one score is uncertain by about 0.04.
- The Mac slept from 12:33 to 13:22 during the 512-simulation self-match and the 256-simulation match against Stockfish 1600, so their wall-clock times (1,540 s and 1,959 s) are not search times and are left out.

## Where the search time goes now (December 14, 2026, M5)

`maz profile chess --checkpoint W --simulations 32 128 512 [--batch B]`: one Gumbel search over positions after 30 random plies, v0.1.0 weights (64×6), kernels on, on AC power with nothing else busy. Times are the best of three searches. The shares come from three more searches that wait for the GPU after every phase; those take about 1.4 times as long, because without the waits the CPU prepares the next phase while the GPU works.

Time per simulation, by the number of positions searched together:

| Positions | Time per simulation | Per position | Simulations per second, all positions |
|---:|---:|---:|---:|
| 1 | 1.04 ms | 1,040 µs | 960 |
| 16 | 1.25 ms | 78 µs | 12,800 |
| 256 | 3.72 ms | 14.5 µs | 68,800 |
| 1,024 | 11.66 ms | 11.4 µs | 87,800 |

256 positions, 128 simulations (3.72 ms per simulation; 5.28 ms with the waits):

| Phase | Per simulation | Share |
|---|---:|---:|
| Network (MPSGraph float16) | 2.16 ms | 41% |
| Rules step and the new node | 0.68 ms | 13% |
| Priors and legal moves into the tree | 0.59 ms | 11% |
| Legal moves and terminal check | 0.43 ms | 8% |
| Descent kernel | 0.32 ms | 6% |
| Root action kernel | 0.31 ms | 6% |
| Observation | 0.26 ms | 5% |
| Backup | 0.24 ms | 5% |
| Leaf state | 0.20 ms | 4% |
| Tree allocation, root setup, final policy | 0.10 ms | 2% |

- **One game alone uses a seventieth of the GPU.** A simulation costs 1.04 ms for one position and 3.72 ms for 256. With one position every phase takes 0.2–0.4 ms whatever it does (the network 0.42 ms), which is the cost of one round trip to the GPU, nine times per simulation. `maz play` and `maz uci` search one game, so they get 960 simulations per second where the machine can do 68,800.
- **With 256 games the network is the largest part and already runs at the GPU's speed for 64 channels.** 2.16 ms inside the search against 2.2 ms on its own (5.9 TFLOPS). The other phases add up to 3.1 ms when each is waited for and to about 1.6 ms when they overlap with the network.
- **Writing a new node gets slower as the tree grows:** 0.37, 0.68 and 2.04 ms per simulation at 32, 128 and 512 simulations (with the waits). Without the waits the whole simulation goes from 3.64 to 3.72 to 4.03 ms.
- **1,024 positions are only 1.27 times as fast per position as 256,** and the tree arrays for 128 simulations then take 5.5 GB.

## One tree per considered root action (December 14, 2026, M5)

`GumbelOptions::root_parallel`: the subtrees below the considered root actions share no nodes, so each gets a tree of its own (the root's child as that tree's root) and one step runs a simulation in every tree that is due one. Where the schedule gives every action with some number of visits one more, they run together. In the first round after the considered actions are halved, the scores change with each simulation and decide which half goes on, so those run one at a time. For 512 simulations and 16 considered actions that is 142 steps instead of 511, and for 128 simulations 52 instead of 127.

It runs the same simulations. In float64 it gives the oracle's visit counts, actions and improved policy; the root value is a sum in another order. On chess with the kernels it gives the single tree's visit counts and actions at 16, 32 and 128 simulations after 4, 40 and 90 random plies.

One Gumbel search, v0.1.0 weights, best of three (`maz profile chess --root-parallel`):

| Positions | Simulations | Single tree | One tree per root action |
|---:|---:|---:|---:|
| 1 | 128 | 135 ms | 63 ms |
| 1 | 512 | 563 ms | 177 ms |
| 4 | 128 | 152 ms | 90 ms |
| 4 | 512 | 626 ms | 251 ms |
| 16 | 128 | 164 ms | 190 ms |
| 16 | 512 | 689 ms | 531 ms |
| 64 | 128 | 233 ms | 719 ms |
| 64 | 512 | 1,005 ms | 3,081 ms |

Every step evaluates 16 positions per root, also for the actions that were halved away, so it only pays while the GPU is mostly idle. `gumbel_agent` uses it for up to four games: `maz play`, `maz uci`. Self-play and matches (128 or 256 games) keep the single tree.

`maz play chess` and `maz uci` now search 512 simulations by default instead of 128: 177 ms a move, against 135 ms for 128 simulations before.

Still open:

1. **Trees that store only the legal moves** (at most 218 in chess) instead of all 4,672. Writing priors and legal moves is now about 12% of a search when synced.
2. **Observation as a kernel**, and keeping the MPSGraph input and output on the GPU instead of copying through host memory.
3. **A wider or different network** at the same time per position. That is a research question for the research repository.
