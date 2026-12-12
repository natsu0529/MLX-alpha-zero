"""A small .npz like the ChessBench files, plus the same arrays as safetensors."""

import numpy as np
from common import FIXTURES, save

rng = np.random.default_rng(0)
n = 37
arrays = {
    "board": rng.integers(-6, 7, size=(n, 64)).astype(np.int8),
    "player": rng.choice([-1, 1], size=n).astype(np.int8),
    "castling": rng.integers(0, 16, size=n).astype(np.uint8),
    "halfmove": rng.integers(0, 100, size=n).astype(np.int32),
    "value": rng.uniform(-1, 1, size=n).astype(np.float32),
}
FIXTURES.mkdir(exist_ok=True)
np.savez(FIXTURES / "sample.npz", **arrays)
save("npz", arrays)
