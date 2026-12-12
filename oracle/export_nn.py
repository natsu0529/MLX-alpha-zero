"""Network forward passes, loss gradients and AdamW train steps from the research repository.

Training steps run on the MLX CPU device; forward passes and gradients are also recorded
on the GPU when there is one (its convolutions round differently). Writes
fixtures/nn.safetensors (a small random network) and fixtures/nn_checkpoints.safetensors
(the research repository's chess and Othello checkpoints with their outputs on fixed inputs).
"""

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from common import play_random, save
from mlx.utils import tree_flatten, tree_unflatten

import mac_alpha_zero
from mac_alpha_zero.games.othello import Othello
from mac_alpha_zero.network import AlphaZeroNet, network_evaluator
from mac_alpha_zero.train import loss_fn, train_step

# The research repository this runs in (`uv run --project`): its checkpoints are local
# training results, not part of a fresh clone.
RESEARCH = Path(mac_alpha_zero.__file__).resolve().parents[2]

mx.set_default_device(mx.cpu)


def flat(tree) -> dict:
    return dict(tree_flatten(tree))


# --- A small random network: (3, 4, 5) observations, 7 actions, 8 channels, 2 blocks. ---
SHAPE, ACTIONS, CHANNELS, BLOCKS, BATCH, STEPS = (3, 4, 5), 7, 8, 2, 6, 5
arrays: dict = {}
mx.random.seed(0)
net = AlphaZeroNet(SHAPE, ACTIONS, CHANNELS, BLOCKS)
for key, value in flat(net.parameters()).items():
    arrays[f"init.{key}"] = value

# BatchNorm parameters and running statistics away from 1 / 0, so eval mode means something.
rng = np.random.default_rng(0)
weights = {}
for key, value in flat(net.parameters()).items():
    shape = value.shape
    if key.endswith("running_var") or (".norm" in key or "_norm" in key) and key.endswith("weight"):
        value = mx.array(rng.uniform(0.5, 1.5, shape).astype(np.float32))
    elif key.endswith("running_mean") or (".norm" in key or "_norm" in key) and key.endswith("bias"):
        value = mx.array((0.2 * rng.standard_normal(shape)).astype(np.float32))
    weights[key] = value
    arrays[f"weights.{key}"] = value


def reset():
    net.update(tree_unflatten(list(weights.items())))


def batch(seed: int):
    r = np.random.default_rng(seed)
    obs = r.standard_normal((BATCH, *SHAPE)).astype(np.float32)
    policy = r.uniform(0, 1, (BATCH, ACTIONS)) * (r.uniform(0, 1, (BATCH, ACTIONS)) < 0.7)
    policy[:, 0] += 0.1
    policy = (policy / policy.sum(axis=1, keepdims=True)).astype(np.float32)
    z = r.choice([-1.0, 0.0, 1.0], BATCH).astype(np.float32)
    policy_weight = np.array([1, 0, 1, 1, 0, 1], np.float32)
    value_weight = np.array([0, 1, 1, 0, 1, 1], np.float32)
    return [mx.array(x) for x in (obs, policy, z, policy_weight, value_weight)]


obs, policy, z, policy_weight, value_weight = batch(1)
arrays.update({"obs": obs, "policy": policy, "z": z, "policy_weight": policy_weight, "value_weight": value_weight})

class ObsGame:
    def observe(self, state):
        return state["obs"]


def forward_and_grads(device: str):
    """Forward passes and gradients on `device`, under "<device>." (the GPU's convolutions
    round differently from the CPU's, so each device is compared with itself)."""
    mx.set_default_device(getattr(mx, device))
    out = {}
    reset()
    net.eval()
    logits, value = net(obs)
    out["eval.logits"], out["eval.value"] = logits, value
    priors, values = network_evaluator(ObsGame(), net)({"obs": obs})
    out["eval.priors"], out["eval.values"] = priors, values
    out["eval.loss"] = loss_fn(net, obs, policy, z)

    reset()
    net.train()
    logits, value = net(obs)
    out["train.logits"], out["train.value"] = logits, value
    for key, value in flat(net.parameters()).items():
        if "running" in key:
            out[f"train.stats.{key}"] = value

    for name, weighted in (("grad", False), ("grad_weighted", True)):
        reset()
        net.train()
        args = (policy_weight, value_weight) if weighted else (None, None)
        loss, grads = nn.value_and_grad(net, loss_fn)(net, obs, policy, z, *args)
        out[f"{name}.loss"] = loss
        for key, value in flat(grads).items():
            out[f"{name}.grads.{key}"] = value
        for key, value in flat(net.parameters()).items():
            if "running" in key:
                out[f"{name}.stats.{key}"] = value
    mx.eval(out)
    mx.set_default_device(mx.cpu)
    return {f"{device}.{key}": value for key, value in out.items()}


DEVICES = ["cpu"] + (["gpu"] if mx.metal.is_available() else [])
for device in DEVICES:
    arrays.update(forward_and_grads(device))

# AdamW steps as in the runner (weight decay 1e-4), with a learning-rate change and weighted
# batches on odd steps; then a bias-corrected AdamW for comparison.
for name, kwargs in (("adamw", {}), ("adamw_bc", {"bias_correction": True, "betas": [0.8, 0.99]})):
    reset()
    net.train()
    optimizer = optim.AdamW(learning_rate=0.01, weight_decay=1e-4, **kwargs)
    optimizer.init(net.trainable_parameters())
    losses = []
    for step in range(STEPS):
        o, p, v, pw, vw = batch(100 + step)
        if step == 3:
            optimizer.learning_rate = 0.004
        weighted = step % 2 == 1
        losses.append(train_step(net, optimizer, o, p, v, *((pw, vw) if weighted else (None, None))))
        for key, x in (("obs", o), ("policy", p), ("z", v), ("policy_weight", pw), ("value_weight", vw)):
            arrays[f"{name}.batch.{step}.{key}"] = x
    arrays[f"{name}.losses"] = np.array(losses, np.float32)
    for key, value in flat(net.parameters()).items():
        arrays[f"{name}.after.{key}"] = value
    for key, value in flat(optimizer.state).items():
        arrays[f"{name}.state.{key}"] = value

save("nn", arrays, {"shape": "3,4,5", "actions": str(ACTIONS), "channels": str(CHANNELS), "blocks": str(BLOCKS)})


# --- Research checkpoints on fixed inputs (weights embedded so the fixture stands alone). ---
arrays = {}
metadata = {}
othello_obs = play_random(Othello(), batch=6, plies=12, seed=1)["observe"][-1]
chess_obs = (np.random.default_rng(2).uniform(0, 1, (4, 8, 8, 20)) < 0.1).astype(np.float32)
CHECKPOINTS = (
    ("chess", "checkpoints/chess-chessbench.safetensors", (8, 8, 20), 4672, chess_obs),
    ("othello", "checkpoints/othello.safetensors", (8, 8, 2), 65, othello_obs),
)
if missing := [file for _, file, *_ in CHECKPOINTS if not (RESEARCH / file).exists()]:
    # The C++ tests that read this fixture skip without it.
    print(f"skipping nn_checkpoints: {RESEARCH} has no {', '.join(missing)}")
    raise SystemExit(0)
for name, file, shape, actions, inputs in CHECKPOINTS:
    loaded = mx.load(str(RESEARCH / file))
    channels = loaded["stem.weight"].shape[0]
    blocks = len([k for k in loaded if k.endswith(".conv1.weight")])
    net = AlphaZeroNet(shape, actions, channels, blocks)
    net.load_weights(str(RESEARCH / file))
    net.eval()
    for device in DEVICES:
        mx.set_default_device(getattr(mx, device))
        logits, value = net(mx.array(inputs))
        mx.eval(logits, value)
        arrays[f"{device}.{name}.logits"], arrays[f"{device}.{name}.value"] = logits, value
    mx.set_default_device(mx.cpu)
    for key, value_ in loaded.items():
        arrays[f"{name}.weights.{key}"] = value_
    arrays[f"{name}.obs"] = inputs
    metadata[f"{name}.file"] = file
    metadata[f"{name}.channels"] = str(channels)
    metadata[f"{name}.blocks"] = str(blocks)

# Optimizer-state keys the runner saves for the Othello checkpoint's network.
optimizer = optim.AdamW(learning_rate=1e-3, weight_decay=1e-4)
optimizer.init(net.trainable_parameters())
metadata["othello.optimizer_keys"] = ",".join(sorted(flat(optimizer.state)))
save("nn_checkpoints", arrays, metadata)
