"""Shared helpers for the fixture exporters.

Exporters run in the research repository's environment, which is this project's oracle:

    uv run --project ../mac-alpha-zero python oracle/export_connect4.py

Each writes fixtures/<name>.safetensors (arrays, plus string metadata) for the C++ tests.
"""

from pathlib import Path

import mlx.core as mx
import numpy as np

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def save(name: str, arrays: dict, metadata: dict[str, str] | None = None) -> None:
    FIXTURES.mkdir(exist_ok=True)
    out = {}
    for key, value in arrays.items():
        value = np.asarray(value)
        if value.dtype == np.bool_:
            value = value.astype(np.uint8)  # safetensors bool round-trips poorly
        out[key] = mx.array(value)
    path = FIXTURES / f"{name}.safetensors"
    mx.save_safetensors(str(path), out, metadata or {})
    print(f"wrote {path} ({len(out)} arrays)")


def play_random(game, batch: int, plies: int, seed: int) -> dict[str, np.ndarray]:
    """Random legal games (any action once no move is legal). Records, per ply t:
    state.<key> (plies + 1, B, ...), observe, legal, done, value (plies + 1, B, ...),
    actions (plies, B)."""
    rng = np.random.default_rng(seed)
    state = game.init(batch)
    record: dict[str, list] = {"observe": [], "legal": [], "done": [], "value": [], "actions": []}

    def snapshot(state):
        for key, value in state.items():
            record.setdefault(f"state.{key}", []).append(np.array(value))
        record["observe"].append(np.array(game.observe(state)))
        legal = np.array(game.legal_mask(state))
        record["legal"].append(legal)
        done, value = game.terminal(state)
        record["done"].append(np.array(done))
        record["value"].append(np.array(value))
        return legal

    legal = snapshot(state)
    for _ in range(plies):
        actions = np.array(
            [rng.choice(np.flatnonzero(row)) if row.any() else rng.integers(len(row)) for row in legal],
            dtype=np.int32,
        )
        record["actions"].append(actions)
        state = game.step(state, mx.array(actions))
        legal = snapshot(state)
    return {key: np.stack(values) for key, values in record.items()}
