"""Batched PUCT and Gumbel search results from the research repository, on Connect4.

Mirrors tests/test_batched_mcts.py, test_kernels.py and test_gumbel.py: the same
positions, evaluators and noise, with the outputs of the batched Python search (checked
here against the reference search where the Python tests do).
"""


import mlx.core as mx
import numpy as np
from common import FIXTURES

from mac_alpha_zero import games, kernels, reference
from mac_alpha_zero.gumbel import gumbel_search
from mac_alpha_zero.mcts import random_rollout_evaluator, search
from mac_alpha_zero.sequential_halving import considered_visit_sequence

ref = reference.Connect4()
game = games.Connect4()
CENTRALITY = np.array([0, 1, 2, 3, 2, 1, 0])


def ref_evaluator(state):
    empty = (state.board == 0).sum(axis=0)
    raw = 1 + empty + 3 * (np.arange(7) == 3)
    priors = raw / raw.sum()
    value = float(np.clip((state.board * state.player * CENTRALITY).sum() / 32, -0.9, 0.9))
    return priors, value


def make_evaluator(dtype):
    """test_batched_mcts.batched_evaluator (float64) and test_kernels.evaluator (float32)."""

    def evaluate(state):
        board = state["board"].astype(dtype)
        player = state["player"].astype(dtype)[:, None, None]
        empty = (board == 0).sum(axis=1)
        raw = 1 + empty + 3 * (mx.arange(7) == 3)
        priors = raw / raw.sum(axis=-1, keepdims=True)
        centrality = mx.array(CENTRALITY, dtype=dtype)
        value = mx.clip((board * player * centrality).sum(axis=(1, 2)) / 32, -0.9, 0.9)
        return priors, value

    return evaluate


evaluator64 = make_evaluator(mx.float64)
evaluator32 = make_evaluator(mx.float32)


def evaluator64_as32(state):
    priors, value = evaluator64(state)
    return priors.astype(mx.float32), value.astype(mx.float32)


def random_positions(count, seed, min_moves=0):
    rng = np.random.default_rng(seed)
    positions = []
    while len(positions) < count:
        state = ref.initial_state()
        for _ in range(rng.integers(min_moves, max(min_moves, 20) + 1)):
            if ref.terminal_value(state) is not None:
                break
            state = ref.step(state, int(rng.choice(np.flatnonzero(ref.legal_mask(state)))))
        if ref.terminal_value(state) is None:
            positions.append(state)
    return positions


def gumbel_noise(batch, seed):
    return np.random.default_rng(seed).gumbel(size=(batch, 7))


def save(name, arrays):
    """common.save, but float64 arrays keep every bit: safetensors in MLX has no float64,
    so they are stored as their uint64 bit patterns (the C++ tests view them back)."""
    FIXTURES.mkdir(exist_ok=True)
    out = {}
    for key, value in arrays.items():
        value = np.asarray(value)
        if value.dtype == np.bool_:
            value = value.astype(np.uint8)
        out[key] = mx.array(value.view(np.uint64) if value.dtype == np.float64 else value)
    path = FIXTURES / f"{name}.safetensors"
    mx.save_safetensors(str(path), out)
    print(f"wrote {path} ({len(out)} arrays)")


def put_state(arrays, prefix, state):
    for key, value in state.items():
        arrays[f"{prefix}.state.{key}"] = np.array(value)


def export_mcts():
    arrays = {}
    mx.set_default_device(mx.cpu)

    # Evaluator outputs, so a mismatch there shows up before any search does.
    root = game.from_reference(random_positions(16, seed=3))
    put_state(arrays, "eval", root)
    for name, evaluate in [("f64", evaluator64), ("f32", evaluator32)]:
        priors, values = evaluate(root)
        arrays[f"eval.{name}.priors"] = np.array(priors)
        arrays[f"eval.{name}.values"] = np.array(values)

    for sims in [1, 2, 10, 64, 300]:
        positions = [ref.initial_state(), ref.from_moves("121212"), ref.from_moves("12121")]
        positions += random_positions(13, seed=sims)
        root = game.from_reference(positions)
        result = search(game, root, evaluator64, sims, dtype=mx.float64)
        for i, state in enumerate(positions):
            expected = reference.run_mcts(ref, state, ref_evaluator, sims)
            np.testing.assert_array_equal(np.array(result.visit_counts[i]), expected.visit_counts)
            assert float(result.root_value[i]) == expected.root_value
        put_state(arrays, f"f64.{sims}", root)
        arrays[f"f64.{sims}.visit_counts"] = np.array(result.visit_counts)
        arrays[f"f64.{sims}.root_value"] = np.array(result.root_value)

    put_state(arrays, "independent", game.from_reference(random_positions(8, seed=1)))

    positions = random_positions(16, seed=2)
    root = game.from_reference(positions)
    result = search(game, root, evaluator64_as32, 200)
    put_state(arrays, "f32", root)
    arrays["f32.visit_counts"] = np.array(result.visit_counts)
    arrays["f32.root_value"] = np.array(result.root_value)
    arrays["f32.reference_action"] = np.array(
        [reference.run_mcts(ref, s, ref_evaluator, 200).action for s in positions], dtype=np.int32
    )

    # Random rollouts: MLX keys give the same draws in C++, so the visit counts match too.
    result = search(game, game.init(4), random_rollout_evaluator(game), 50)
    arrays["rollout_init.visit_counts"] = np.array(result.visit_counts)
    root = game.from_reference([ref.from_moves(m) for m in ["121212", "12121", "4455", "121556556"]])
    result = search(game, root, random_rollout_evaluator(game), 1500)
    put_state(arrays, "rollout", root)
    arrays["rollout.visit_counts"] = np.array(result.visit_counts)
    arrays["rollout.root_value"] = np.array(result.root_value)
    save("search_mcts", arrays)


def export_gumbel():
    arrays = {}
    mx.set_default_device(mx.cpu)
    for m in range(17):
        for n in [1, 3, 5, 8, 16, 31, 63, 299]:
            arrays[f"sequence.{m}.{n}"] = np.array(considered_visit_sequence(m, n), dtype=np.int32)

    for sims, max_considered in [(1, 16), (2, 16), (17, 4), (64, 16)]:
        for nonroot in [False, True]:
            positions = [ref.initial_state(), ref.from_moves("121212"), ref.from_moves("444444")]
            positions += random_positions(13, seed=sims)
            noise = gumbel_noise(len(positions), seed=sims)
            root = game.from_reference(positions)
            result = gumbel_search(
                game,
                root,
                evaluator64,
                sims,
                gumbel=mx.array(noise, dtype=mx.float64),
                max_considered=max_considered,
                dtype=mx.float64,
                improved_nonroot=nonroot,
            )
            for i, state in enumerate(positions):
                expected = reference.run_gumbel_mcts(
                    ref,
                    state,
                    ref_evaluator,
                    sims,
                    noise[i],
                    max_considered=max_considered,
                    improved_nonroot=nonroot,
                )
                np.testing.assert_array_equal(
                    np.array(result.visit_counts[i]), expected.visit_counts
                )
                assert int(result.action[i]) == expected.action
            prefix = f"f64.{sims}.{max_considered}.{int(nonroot)}"
            put_state(arrays, prefix, root)
            arrays[f"{prefix}.noise"] = noise
            arrays[f"{prefix}.visit_counts"] = np.array(result.visit_counts)
            arrays[f"{prefix}.action"] = np.array(result.action)
            arrays[f"{prefix}.improved_policy"] = np.array(result.improved_policy)
            arrays[f"{prefix}.root_value"] = np.array(result.root_value)

    # Noise sampled from a key.
    arrays["key.noise"] = np.array(mx.random.gumbel((8, 7), key=mx.random.key(0)))
    result = gumbel_search(game, game.init(8), evaluator32, 16, key=mx.random.key(0))
    arrays["key.action"] = np.array(result.action)
    arrays["key.visit_counts"] = np.array(result.visit_counts)
    arrays["key.improved_policy"] = np.array(result.improved_policy)

    put_state(arrays, "kernels", game.from_reference(random_positions(64, seed=5)))
    arrays["kernels.noise"] = gumbel_noise(64, seed=5).astype(np.float32)
    save("search_gumbel", arrays)


def export_kernels():
    """Positions for the kernel tests, and the pure-MLX float32 results on the GPU."""
    arrays = {}
    mx.set_default_device(mx.gpu)
    assert kernels.is_available()
    for sims in [1, 2, 10, 64, 300]:
        root = game.from_reference(random_positions(128, seed=sims))
        result = search(game, root, evaluator32, sims)
        put_state(arrays, f"pure.{sims}", root)
        arrays[f"pure.{sims}.visit_counts"] = np.array(result.visit_counts)
        arrays[f"pure.{sims}.root_value"] = np.array(result.root_value)
    root = game.from_reference(random_positions(32, seed=9, min_moves=30))
    result = search(game, root, evaluator32, 200)
    put_state(arrays, "late", root)
    arrays["late.visit_counts"] = np.array(result.visit_counts)
    save("search_kernels", arrays)


export_mcts()
export_gumbel()
export_kernels()
