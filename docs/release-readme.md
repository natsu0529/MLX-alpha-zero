# mlx-alpha-zero

AlphaZero-style game agents in C++ on MLX and Metal, for Apple Silicon. Source, documentation and measurements: <https://github.com/natsu0529/MLX-alpha-zero>

This archive needs an Apple Silicon Mac with macOS 26.2 or later. Nothing else has to be installed: `lib/` holds the MLX library.

```sh
bin/maz --version
bin/maz play chess --checkpoint chess.safetensors     # play in the terminal
bin/maz uci --checkpoint chess.safetensors            # chess engine for UCI GUIs
bin/maz match chess --checkpoint chess.safetensors    # vs Stockfish levels (brew install stockfish)
bin/maz --help
```

`chess.safetensors` is attached to the same GitHub release as this archive. It was trained on ChessBench by Google DeepMind (CC BY 4.0).

If macOS refuses to open `maz` because the archive was downloaded with a browser, remove the quarantine mark: `xattr -dr com.apple.quarantine .` in this directory. The binary is ad-hoc signed, not notarized.

Keep `bin/` and `lib/` together: `maz` loads `../lib/libmlx.dylib`.

Licenses: `LICENSE` (MIT) and `THIRD_PARTY.md`.
