# Making a release

A release is a tag `vX.Y.Z`, a macOS arm64 archive of `maz` built by the release workflow, and optionally weights.

## Before tagging

1. Set the version in `CMakeLists.txt` (`project(... VERSION X.Y.Z ...)`) and merge it. `maz --version` prints it.
2. CI is green on `main`.
3. If the release ships weights, record in the README and in [measurements.md](measurements.md) the training command, the hardware, the elapsed time and the match results of exactly those weights.

## Tag

```sh
git tag vX.Y.Z && git push origin vX.Y.Z
```

The `Release` workflow checks that the tag matches `maz --version`, builds, runs `make dist`, and creates a **draft** GitHub release with `mlx-alpha-zero-X.Y.Z-macos-arm64.tar.gz` and its `.sha256`. `make dist` makes the same archive locally in `dist/`.

## Weights

Attach only the network weights (`chess.safetensors`, 4.3 MB for 64×6): never the replay buffer, the optimizer state, or any Stockfish or Edax file.

```sh
shasum -a 256 checkpoints/overnight/chess.safetensors
gh release upload vX.Y.Z checkpoints/overnight/chess.safetensors
```

The release notes must give the SHA-256, the network shape (`--channels 64 --blocks 6`), the search settings and results of the match, the hardware and training command, and the credit: "Trained on ChessBench by Google DeepMind (CC BY 4.0)".

## Check the draft, then publish

On a Mac, in an empty directory:

```sh
gh release download vX.Y.Z --repo natsu0529/MLX-alpha-zero
shasum -a 256 -c mlx-alpha-zero-X.Y.Z-macos-arm64.tar.gz.sha256
tar -xzf mlx-alpha-zero-X.Y.Z-macos-arm64.tar.gz
mlx-alpha-zero-X.Y.Z-macos-arm64/bin/maz --version
mlx-alpha-zero-X.Y.Z-macos-arm64/bin/maz match chess --checkpoint chess.safetensors --levels 1600 --games 32
```

Publish the draft once these pass, then add the download commands to the README.
