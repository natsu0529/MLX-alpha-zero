# Third-party software and data

## Shipped in release archives

- **MLX** (`lib/libmlx.dylib`, `lib/libjaccl.dylib`, `lib/mlx.metallib`), copyright © 2023 Apple Inc., MIT License: <https://github.com/ml-explore/mlx/blob/main/LICENSE>. The source tree does not contain MLX; the build takes it from the `mlx` Python wheel.

## Data

- **ChessBench** by Google DeepMind, CC BY 4.0: <https://github.com/google-deepmind/searchless_chess>. Ruoss et al., "Amortized Planning with Large-Scale Transformers: A Case Study on Chess", NeurIPS 2024. Chess weights attached to releases are trained on it.
- **Lichess database**, CC0: <https://database.lichess.org/>. `maz pretrain` also reads records prepared from it.

## Run as separate programs, never included

- **Stockfish**, GPL-3.0: <https://stockfishchess.org/>. Opponent for `maz match chess` and `maz train chess`.
- **Edax**, GPL-3.0: <https://github.com/abulmo/edax-reversi>. Opponent for `maz match othello` and `maz train othello`.

## Ported from

- **mac-alpha-zero**, MIT, same author: <https://github.com/natsu0529/mac-alpha-zero>. The Metal kernel sources and the algorithms come from it.
