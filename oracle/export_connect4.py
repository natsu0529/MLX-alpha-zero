"""Random Connect4 games from the research repository's batched rules."""

import numpy as np
from common import play_random, save

from mac_alpha_zero.games.connect4 import Connect4

game = Connect4()
arrays = play_random(game, batch=64, plies=42, seed=0)
squares, actions = game.symmetries()
arrays["symmetries.squares"] = squares.astype(np.int32)
arrays["symmetries.actions"] = actions.astype(np.int32)
save("connect4_games", arrays)
