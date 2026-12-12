"""Random Othello games from the research repository's batched rules."""

import mlx.core as mx
import numpy as np
from common import play_random, save

from mac_alpha_zero.games.othello import Othello

game = Othello()
# 70 plies: long enough for passes and finished games (any action once no move is legal).
arrays = play_random(game, batch=64, plies=70, seed=0)
keys = [key for key in arrays if key.startswith("state.")]
arrays["boards"] = np.stack(
    [
        np.array(
            game.boards(
                {key.removeprefix("state."): mx.array(arrays[key][t]) for key in keys}
            )
        )
        for t in range(len(arrays["actions"]) + 1)
    ]
)
squares, actions = game.symmetries()
arrays["symmetries.squares"] = squares.astype(np.int32)
arrays["symmetries.actions"] = actions.astype(np.int32)
save("othello_games", arrays)
