# Contributing

On an Apple Silicon Mac with macOS 26.2 or later, with the research repository [mac-alpha-zero](https://github.com/natsu0529/mac-alpha-zero) cloned next to this one, run the same checks as CI from the repository root:

```sh
(cd ../mac-alpha-zero && uv sync)
make fixtures
make test
```

`build/test_<module> [name-filter]` runs one module's tests.

## Rules

- **The research repository is the oracle.** A new idea is tried and measured there first. This repository ports what wins, with the same state keys, dtypes, operation order and tie-breaks, so results match bit for bit where the Python tests require it.
- **Every ported module gets a test against an oracle fixture**: an exporter in `oracle/` writes the Python outputs, a test in `tests/` compares. `src/games/connect4/` with `tests/games/connect4/` and `oracle/export_connect4.py` is the example to copy.
- **A faster path gets an equivalence test** against the slower one (Metal kernels against pure MLX, MPSGraph against MLX on the CPU).
- Tests must pass on the MLX CPU device. Those that need Metal skip when it is unavailable, as on hosted CI runners.
- C++20, `namespace maz`, no dependencies beyond MLX, Apple's frameworks and the standard library.
- Stockfish and Edax are GPL-3.0. Run them as separate processes only; never copy their code or commit their binaries.

[CLAUDE.md](CLAUDE.md) has the layout and the pitfalls found while porting.

## Reporting speed

Speed is measured locally, never in CI. Plug the Mac in, close other apps and check `ps -Ao %cpu,comm -r | head` first: numbers moved by 2× when another program was busy. Run a benchmark at least twice, and report the chip, memory, macOS version, batch size and simulation count. When the machine cannot be quiet, compare at the same number of steps (`maz pretrain --steps`) instead of the same time.

## Releases

See [docs/release.md](docs/release.md).
