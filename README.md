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

Candidates, roughly in order of expected gain:

1. **Faster network.** Either a Metal convolution kernel built for 8×8 boards, or a transformer.
2. **Faster descent.** One SIMD group per tree instead of one thread.
3. **Trees that store only the legal moves** (at most 218 in chess, about 35 on average) instead of all 4,672. This shrinks the prior array from 158 MB per search and the descent scans. The replay buffer's policy targets can be compressed the same way.
4. **One rules kernel call** for the legal mask, terminal check and observation.
# MLX-alpha-zero
