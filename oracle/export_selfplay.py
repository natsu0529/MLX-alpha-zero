"""Self-play samples and matches on Connect4 with random agents (same mx.random keys in C++)."""

import mlx.core as mx
import numpy as np
from common import save

from mac_alpha_zero.arena import evaluate, play_match, random_agent, random_openings
from mac_alpha_zero.games.connect4 import Connect4
from mac_alpha_zero.selfplay import SelfPlay

game = Connect4()
arrays = {}

arrays["match.results"] = play_match(game, random_agent(game, 1), random_agent(game, 2), 32).astype(
    np.float32
)
opening = random_openings(game, 16, 4, seed=3)
for key, value in opening.items():
    arrays[f"opening.{key}"] = np.array(value)
result = evaluate(game, random_agent(game, 4), random_agent(game, 5), 32, start=opening)
arrays["evaluate"] = np.array([result.wins, result.draws, result.losses], dtype=np.int32)

agent = random_agent(game, 6)


def actor(state):
    legal = game.legal_mask(state).astype(mx.float32)
    return agent(state), legal / mx.maximum(legal.sum(axis=-1, keepdims=True), 1)


selfplay = SelfPlay(game, 8)
obs, policy, z = [], [], []
for _ in range(60):
    o, p, v = selfplay.step(actor)
    obs.append(o)
    policy.append(p)
    z.append(v)
arrays["selfplay.obs"] = np.concatenate(obs)
arrays["selfplay.policy"] = np.concatenate(policy)
arrays["selfplay.z"] = np.concatenate(z)
arrays["selfplay.games_finished"] = np.array(selfplay.games_finished, dtype=np.int32)
save("selfplay_connect4", arrays)
