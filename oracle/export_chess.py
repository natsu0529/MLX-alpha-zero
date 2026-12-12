"""Chess fixtures from the research repository's batched rules (`games/chess.py`) and
reference rules (`reference/chess.py`).

- chess_games: random games from a mix of starting positions, recorded after every ply.
- chess_positions: states built from tricky FENs, their FEN output, and every legal move
  of many positions as (action, UCI) pairs.
"""

import mlx.core as mx
import numpy as np
from common import save

from mac_alpha_zero.games import chess as batched
from mac_alpha_zero.reference import chess as reference
from mac_alpha_zero.stockfish import state_fens

if not mx.metal.is_available():
    # The batched chess rules are Metal kernels; the C++ tests that read these fixtures
    # skip without them.
    print("skipping the chess fixtures: they need Metal")
    raise SystemExit(0)

game = batched.Chess()

KIWIPETE = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
POSITION_3 = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"
POSITION_4 = "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1"
POSITION_4_MIRRORED = "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1"
POSITION_5 = "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8"
POSITION_6 = "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10"
ENDGAMES = [
    "8/8/4k3/8/8/2N5/4K3/4R3 w - - 0 1",
    "4k3/4p3/8/8/8/8/4P3/4K3 w - - 0 1",
    "r3k3/8/8/8/8/8/8/4K2R w Kq - 0 1",
    "4k3/1P6/8/8/8/8/6p1/4K3 b - - 0 1",
]

TRICKY_FENS = [
    reference.START_FEN,
    KIWIPETE,
    POSITION_3,
    POSITION_4,
    POSITION_4_MIRRORED,
    POSITION_5,
    POSITION_6,
    # En passant: capturable, not capturable, pinned, for Black.
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    "8/8/8/KPp4r/8/8/8/7k w - c6 0 1",
    "rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3",
    "4k3/8/8/2pPp3/8/8/8/4K3 w - e6 0 2",
    # Promotions, with captures, for both sides.
    "8/P6k/8/8/8/8/6Kp/8 w - - 0 1",
    "1n5k/P7/8/8/8/8/8/K7 w - - 0 1",
    "k7/8/8/8/8/8/1p6/2N4K b - - 0 1",
    # Castling rights, castling through check, missing move counters.
    "r3k2r/8/8/8/8/8/8/R3K2R w Kq - 5 20",
    "r3k2r/8/8/8/8/8/8/R3K2R b Qk - 0 1",
    "r3k2r/8/8/8/8/8/5r2/R3K2R w KQkq - 0 1",
    "4k3/8/8/8/8/8/8/4K2R w K -",
    # Terminal positions: mate, stalemate, insufficient material, 50-move rule.
    "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",
    "7k/5Q2/5K2/8/8/8/8/8 b - - 0 1",
    "8/8/4k3/8/8/2B5/4K3/4B3 w - - 0 1",
    "8/8/4k3/8/8/2B5/4K3/3B4 w - - 0 1",
    "8/8/4k3/8/8/8/4K3/4R3 w - - 100 80",
    "8/8/4k3/8/8/8/4K3/4R3 w - - 99 80",
]

FEN_BYTES = 100
OBSERVE_EVERY = 20
HISTORY_EVERY = 10


def encode_strings(strings, width):
    out = np.zeros((len(strings), width), dtype=np.uint8)
    for i, s in enumerate(strings):
        data = s.encode()
        assert len(data) < width, s
        out[i, : len(data)] = list(data)
    return out


def snapshot(state, t, record):
    for key, value in state.items():
        if key == "history" and t % HISTORY_EVERY:
            continue
        record.setdefault(f"state.{key}", []).append(np.array(value))
    legal = np.array(game.legal_mask(state))
    record.setdefault("legal_bits", []).append(np.packbits(legal, axis=-1))
    done, value = game.terminal(state)
    record.setdefault("done", []).append(np.array(done))
    record.setdefault("value", []).append(np.array(value))
    if t % OBSERVE_EVERY == 0:
        record.setdefault("observe", []).append(np.array(game.observe(state)))
    record.setdefault("fens", []).append(encode_strings(state_fens(state), FEN_BYTES))
    return legal, np.array(done), np.array(value)


def export_games(plies=300, seed=0):
    start_fens = (
        [reference.START_FEN] * 12
        # En passant captures available on the first move.
        + ["rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3"] * 2
        + ["rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3"] * 2
        + ["4k3/8/8/2pPp3/8/8/8/4K3 w - e6 0 2"] * 8
        # Few moves on either side, so positions repeat.
        + ["n6k/8/8/8/8/8/8/N6K w - - 0 1"] * 4
        + [f for f in ENDGAMES for _ in range(6)]
        + [KIWIPETE, POSITION_3, POSITION_4, POSITION_4_MIRRORED, POSITION_5, POSITION_6] * 2
    )
    assert len(start_fens) == 64
    rng = np.random.default_rng(seed)
    state = game.from_reference([reference.from_fen(f) for f in start_fens])
    record: dict = {"actions": []}
    stats = dict(mates=0, stalemates=0, insufficient=0, repetitions=0, fifty=0, castles=0, en_passant=0, promotions=0)
    legal, done, value = snapshot(state, 0, record)
    ever_done = done.copy()
    playing_fens = []
    for t in range(1, plies + 1):
        actions = np.array(
            [rng.choice(np.flatnonzero(row)) if row.any() else rng.integers(len(row)) for row in legal],
            dtype=np.int32,
        )
        record["actions"].append(actions)
        board = np.array(state["board"])
        player = np.array(state["player"])
        next_state = game.step(state, mx.array(actions))
        after = np.array(next_state["board"])
        for b in range(len(actions)):
            if ever_done[b]:
                continue
            moved = np.flatnonzero((board[b] != after[b]) & (board[b] * player[b] > 0))
            arrived = np.flatnonzero((board[b] != after[b]) & (after[b] * player[b] > 0))
            kinds = {abs(int(board[b][s])) for s in moved}
            if 6 in kinds and len(moved) == 2:
                stats["castles"] += 1
            if 1 in kinds and np.count_nonzero(board[b] != after[b]) == 3 and len(moved) == 1:
                stats["en_passant"] += 1
            if kinds == {1} and any(abs(int(after[b][s])) != 1 for s in arrived):
                stats["promotions"] += 1
        state = next_state
        legal, done_now, value = snapshot(state, t, record)
        newly = done_now & ~ever_done
        reps = np.array(state["repetitions"])
        half = np.array(state["halfmove"])
        for b in np.flatnonzero(newly):
            if value[b] == -1:
                stats["mates"] += 1
            elif reps[b] >= 2:
                stats["repetitions"] += 1
            elif half[b] >= 100:
                stats["fifty"] += 1
            elif reference._insufficient_material(np.array(state["board"])[b].reshape(8, 8)):
                stats["insufficient"] += 1
            else:
                stats["stalemates"] += 1
        done = done_now
        ever_done |= done
        if t % 25 == 0:
            fens = state_fens(state)
            playing_fens += [fens[b] for b in np.flatnonzero(~ever_done)]
    print("random games:", stats)
    for key in ("mates", "insufficient", "repetitions", "fifty", "castles", "en_passant", "promotions"):
        assert stats[key] > 0, key
    arrays = {key: np.stack(values) for key, values in record.items()}
    arrays["start_fens"] = encode_strings(start_fens, FEN_BYTES)
    metadata = {
        "observe_every": str(OBSERVE_EVERY),
        "history_every": str(HISTORY_EVERY),
        "kernel_header": batched._HEADER,
        "analyze_source": batched._ANALYZE_SOURCE,
        "step_source": batched._STEP_SOURCE,
    }
    arrays["zobrist"] = batched._ZOBRIST_NP
    save("chess_games", arrays, metadata)
    return playing_fens


def legal_moves(fen):
    s = reference.from_fen(fen)
    moves = []
    for start, end, promotion in reference._legal_moves(s):
        uci = reference._square_name(start) + reference._square_name(end)
        if promotion:
            uci += reference._PIECE_LETTERS[promotion]
        action = reference.encode_move((start, end, promotion), s.player)
        assert reference.uci_to_action(s, uci) == action or reference._drawn_by_rule(s)
        moves.append((action, uci))
    return moves


def export_positions(game_fens):
    states = [reference.from_fen(f) for f in TRICKY_FENS]
    arrays = {f"state.{k}": np.array(v) for k, v in game.from_reference(states).items()}
    arrays["fens"] = encode_strings(TRICKY_FENS, FEN_BYTES)
    arrays["fens_out"] = encode_strings(state_fens(game.from_reference(states)), FEN_BYTES)
    batch = game.from_reference(states)
    arrays["legal_bits"] = np.packbits(np.array(game.legal_mask(batch)), axis=-1)
    done, value = game.terminal(batch)
    arrays["done"] = np.array(done)
    arrays["value"] = np.array(value)
    arrays["observe"] = np.array(game.observe(batch))

    # Legal moves of the tricky positions and of positions from the random games (not
    # drawn by rule, so their legal masks are not empty).
    positions = []
    for fen in TRICKY_FENS + sorted(set(game_fens)):
        if not reference._drawn_by_rule(reference.from_fen(fen)) and fen not in positions:
            positions.append(fen)
    index, actions, ucis = [], [], []
    for i, fen in enumerate(positions):
        for action, uci in legal_moves(fen):
            index.append(i)
            actions.append(action)
            ucis.append(uci)
    print(f"{len(positions)} positions, {len(actions)} legal moves")
    arrays["moves.fens"] = encode_strings(positions, FEN_BYTES)
    arrays["moves.index"] = np.array(index, dtype=np.int32)
    arrays["moves.action"] = np.array(actions, dtype=np.int32)
    arrays["moves.uci"] = encode_strings(ucis, 8)
    save("chess_positions", arrays)


export_positions(export_games())
