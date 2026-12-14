# mlx-alpha-zero

[![CI](https://github.com/natsu0529/MLX-alpha-zero/actions/workflows/ci.yml/badge.svg)](https://github.com/natsu0529/MLX-alpha-zero/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

AlphaZero-style self-play training in C++ on [MLX](https://github.com/ml-explore/mlx) and Metal, for Apple Silicon. The goal: the strongest game-playing agent after one night of training on one Mac (8 hours on an M5 with 24 GB, supervised pretraining included).

`maz` is one command-line program that trains, measures and plays Connect4, Othello and chess. It is the C++ port of the research repository [mac-alpha-zero](https://github.com/natsu0529/mac-alpha-zero) (Python + MLX), which stays the place for experiments and is the correctness oracle: every module here is tested against outputs of the research code.

## Play it

On an Apple Silicon Mac with macOS 26.2 or later, download the [v0.1.0 release](https://github.com/natsu0529/MLX-alpha-zero/releases/tag/v0.1.0) (78 MB, MLX included) and its chess weights (4.3 MB):

```sh
curl -LO https://github.com/natsu0529/MLX-alpha-zero/releases/download/v0.1.0/mlx-alpha-zero-0.1.0-macos-arm64.tar.gz
curl -LO https://github.com/natsu0529/MLX-alpha-zero/releases/download/v0.1.0/chess.safetensors
tar -xzf mlx-alpha-zero-0.1.0-macos-arm64.tar.gz
mlx-alpha-zero-0.1.0-macos-arm64/bin/maz play chess --checkpoint chess.safetensors
```

`maz uci --checkpoint chess.safetensors` runs the same network as an engine for UCI GUIs. The weights are the ones measured below, trained on ChessBench by Google DeepMind (CC BY 4.0). The release page has the checksums.

## One night of chess training

`scripts/overnight.sh` on an M5 with 24 GB, December 12, 2026: 6 hours of supervised pretraining on [ChessBench](https://github.com/google-deepmind/searchless_chess), then 2 hours of Gumbel self-play, for a ResNet with 6 blocks of 64 channels (4.3 MB of weights). Scores are from 128 games per cell with a 128-simulation search against Stockfish limited to an Elo level at 100 ms per move. One run.

| Weights | vs Stockfish 1320 | vs Stockfish 1600 | vs Stockfish 2000 |
|---|---:|---:|---:|
| After pretraining (6 hours) | 0.820 | 0.559 | 0.336 |
| After self-play (8 hours in all) | 0.977 | 0.801 | 0.477 |

The same weights get stronger with more search (128 games per cell, December 14, 2026):

| Simulations | vs Stockfish 1600 | vs Stockfish 2000 |
|---:|---:|---:|
| 128 | 0.801 | 0.477 |
| 256 | 0.855 | 0.547 |
| 512 | 0.887 | 0.734 |

`maz play chess` and `maz uci` search 512 simulations a move, which takes 177 ms on the M5: for one game the search runs the considered root actions together, the same search in 142 steps instead of 511.

The research code scored 0.550 against Stockfish 1600 after 8 hours of pretraining on the same machine. Without search the network scores 0.164 against Stockfish 1600.

What made the difference is speed: a 32-simulation search over 256 chess positions went from 311 ms to 120 ms, and self-play from 1.75 to 11.7 games per second. [docs/measurements.md](docs/measurements.md) has every measurement, including what was tried and dropped.

## Requirements

- An Apple Silicon Mac with macOS 26.2 or later (the MLX 0.32.4 library needs it). Developed on an M5 with 24 GB; other Macs are untested.
- To build: Xcode command line tools, CMake 3.24+, Ninja and [uv](https://docs.astral.sh/uv/) (`brew install cmake ninja uv`).
- Optional: [Stockfish](https://stockfishchess.org/) for chess matches (`brew install stockfish`), [Edax](https://github.com/abulmo/edax-reversi) for Othello matches.

## Build

```sh
git clone https://github.com/natsu0529/MLX-alpha-zero.git mlx-alpha-zero
cd mlx-alpha-zero
make mlx      # MLX's C++ library and headers, from its Python wheel into .venv/
make build    # build/maz
build/maz --version
```

The tests compare each module with fixtures written by the research code, so they need that repository next to this one:

```sh
git clone https://github.com/natsu0529/mac-alpha-zero.git ../mac-alpha-zero
(cd ../mac-alpha-zero && uv sync)
make fixtures   # oracle outputs into fixtures/
make test
```

Without the fixtures the tests that need them are skipped.

## Use

```sh
build/maz train connect4 --minutes 10
build/maz train othello --minutes 60 --edax third_party/edax/edax
build/maz pretrain data/chessbench/train-policy.npz data/chessbench/train-value.npz \
    --held-out data/chessbench/test-policy.npz data/chessbench/test-value.npz --minutes 360
build/maz train chess --minutes 120 --init-weights checkpoints/chess-chessbench.safetensors
build/maz match chess --checkpoint checkpoints/chess.safetensors     # vs Stockfish Elo levels
build/maz match othello --checkpoint checkpoints/othello.safetensors --edax third_party/edax/edax
build/maz play chess --checkpoint checkpoints/chess.safetensors      # or: play othello
build/maz uci --checkpoint checkpoints/chess.safetensors             # chess engine for UCI GUIs
```

- Options and defaults follow the research repository's scripts. Checkpoints, logs and optimizer state are compatible with the research code; the replay buffer is saved as `.safetensors` instead of `.npz`.
- Chess pretraining reads the `.npz` files that the research repository's `examples/prepare_chessbench.py` writes (about 5 GB for 40 million positions). `scripts/overnight.sh` runs the whole night: pretraining, self-play and the matches against Stockfish.
- Network inference and gradients go through MPSGraph in float16 by default (`--inference`, `--gradients`). The search and the chess rules run as Metal kernels.

## Layout

One directory per module under `src/` (`games/`, `search/`, `nn/`, `selfplay/`, `training/`, `app/`), with its tests under the same path in `tests/` and its fixture exporter in `oracle/`. [CLAUDE.md](CLAUDE.md) describes the modules, the porting rules and the pitfalls found so far.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). New ideas are tried in the research repository first; this repository ports what wins there.

## License and credits

[MIT](LICENSE).

- Weights trained with `maz pretrain` on ChessBench, and anything trained from them, are derived from [ChessBench](https://github.com/google-deepmind/searchless_chess) by Google DeepMind (CC BY 4.0). Credit it wherever those weights go.
- Stockfish and Edax are GPL-3.0 programs. `maz` only runs them as separate processes; none of their code is in this repository.
- Release archives include the MLX library (MIT). See [THIRD_PARTY.md](THIRD_PARTY.md).
