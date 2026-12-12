# mlx-alpha-zero

C++ port of the research repository `../mac-alpha-zero` (Python + MLX): batched MCTS and Gumbel AlphaZero-style self-play training on MLX C++ and Metal, for Apple Silicon. Target: the strongest agent after one night (8 hours, supervised pretraining included) of training on an M5 with 24 GB, playable on a 16 GB Mac. See `../mac-alpha-zero/ROADMAP.md` ("Research repository and product").

The research repository is the oracle. Ideas are tried there first; this repository ports what wins. Every port is checked against it: same inputs, same outputs.

## Commands

```sh
make fixtures      # regenerate fixtures/ with the research repo's Python (uv run --project ../mac-alpha-zero)
make build         # cmake + ninja into build/
make test          # ctest
./build/test_<module> [name-filter]
make mlx           # only without ../mac-alpha-zero/.venv: MLX wheel into .venv/
make dist          # dist/mlx-alpha-zero-<version>-macos-arm64.tar.gz (maz + the MLX library)
```

MLX comes from a Python environment (`python -m mlx --cmake-dir`): this repository's `.venv` if it exists, else the research repository's, so both sides use the same MLX version (0.32.4). CI (`.github/workflows/ci.yml`, macos-26) checks out the research repository at a pinned commit, writes the fixtures and runs the tests; update `RESEARCH_REF` there when an exporter needs newer research code. Releases: `docs/release.md`. The version is in `CMakeLists.txt`.

## Layout

- `src/core/game.h`: `State` (a `std::map<std::string, mx::array>` with the same keys and dtypes as the Python dicts), the `BatchedGame` interface, `Symmetries` and `Evaluator`.
- One directory per module under `src/` (`games/connect4`, `games/othello`, `games/chess`, `search`, `nn`, `selfplay`, `app`). `CMakeLists.txt` builds each into `maz_<module>`, and `tests/<same dir>/*.cpp` into `test_<module>`. A new `.cpp` file is picked up without editing CMake (re-run cmake).
- `tests/harness.h`: `TEST`, `CHECK`, `CHECK_ARRAY_EQ`, `CHECK_CLOSE`, `SKIP`, and `test::Fixture` (loads `fixtures/<name>.safetensors`; a missing fixture skips the test).
- `oracle/export_*.py`: write the fixtures from the research repository's code. `oracle/common.py` has `save` and `play_random`. Bool arrays are stored as uint8.
- `src/games/connect4/` with `tests/games/connect4/` and `oracle/export_connect4.py` is the reference example of a port.
- Modules: `games/{connect4,othello,chess}` (chess also has `notation.h`: FEN, UCI moves, Zobrist), `search` (PUCT, Gumbel, Metal kernels), `nn` (ResNet, BatchNorm, AdamW, loss; weights and optimizer state in the research repo's file format), `selfplay` (self-play, replay buffer, matches, random agent), `training` (search agents, runner, ChessBench pretraining and anchor, `.npz` reader, JSON, Stockfish/Edax/UCI subprocesses), `app` (the `maz` command).

## Porting pitfalls (found while porting)

- `mx::array(ptr, shape, dtype)` with a pointer of another element type converts element by element. For raw bytes use the `void*` constructor with a deleter (see `training/npz.cpp`).
- `mx::concatenate(vector)` without an axis flattens. Always pass the axis.
- MLX's safetensors writer rejects float64: `oracle/export_search.py` stores float64 as uint64 bits and the tests `mx::view` them back.
- The MLX global random state is thread-local: seed on the thread that initialises the network.
- GPU and CPU convolutions round differently (up to ~0.05 on chess logits): compare each device with fixtures from the same device.
- Never range-for over a member of a temporary (`for (x : f().members())`): the temporary dies first.

## Rules

- Port behaviour exactly: same state keys, dtypes, operation order and tie-breaks as the Python code, so results match bit for bit where the Python tests require it (see `../mac-alpha-zero/CLAUDE.md`, "Testing conventions"). Where MLX float results can differ (exp, softmax, long sums), compare with a tolerance.
- Every ported module gets a test against an oracle fixture.
- Keep the research repository read-only from here: never edit `../mac-alpha-zero`. Exporters only import from it.
- Metal kernel sources may be copied from the research repository (same author, MIT). Never copy GPL code (Stockfish, Edax); they are only run as external processes.
- Tests must pass on the MLX CPU device, except those that need Metal, which `SKIP` when `test::metal_available()` is false.
- C++20, `namespace maz`, `namespace mx = mlx::core`. No dependencies beyond MLX and the standard library.

## Inference backend

- Search reads the network through `NetEvaluator` (`src/training/agents.h`): MPSGraph in float16 by default where Metal is available, MLX otherwise. Call `refresh()` after the weights change; the runner does so after each training phase.
- `MpsNet` folds every BatchNorm into the convolution before it and is tested against MLX on the CPU (MLX's GPU convolutions differ from its CPU ones by about 2e-3 in the priors).
- Timing needs a quiet machine. Run a benchmark at least twice and check `ps -Ao %cpu,comm -r | head` first: numbers moved by 2x when another program was busy.
- An MLX array that is evaluated together with a kernel is timed as part of that kernel. Evaluate the kernel's inputs first when profiling.

## Training backend

- Gradients come from `Gradients` (`src/nn/mps_grad.h`): MPSGraph with float16 activations by default, MLX otherwise. The optimizer, the weights and the checkpoints stay in MLX.
- In the float16 graph, BatchNorm runs in float32. With BatchNorm in float16 the policy loss after 6,000 pretraining steps was 0.06 nats worse than MLX; with it in float32 it was the same.
- MPSGraph has no gradient for a maximum reduction. Use its own loss operations instead of a hand-written log-sum-exp.
- Compare training variants at the same number of steps (`maz pretrain --steps`) when the machine is busy. Step counts do not depend on the load; minutes do.
