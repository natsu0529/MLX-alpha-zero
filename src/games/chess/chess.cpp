#include "games/chess/chess.h"

#include <algorithm>

#include "games/chess/notation.h"
#include "games/chess/zobrist_table.h"

namespace maz {

namespace chess_detail {

// Copied verbatim from the research repository's games/chess.py (`_HEADER`,
// `_ANALYZE_SOURCE`, `_STEP_SOURCE`); tests/games/chess checks them against the oracle.
const std::string& kernel_header() {
  static const std::string source = R"MSL(
constant int Q_DIRS[8][2] = {{1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}, {0, -1}, {1, -1}};
constant int KNIGHT_STEPS[8][2] = {
    {2, 1}, {1, 2}, {-1, 2}, {-2, 1}, {-2, -1}, {-1, -2}, {1, -2}, {2, -1}};
// King from, king to, rook from, rook to: White O-O, White O-O-O, Black O-O, Black O-O-O.
constant int CASTLES[4][4] = {{4, 6, 7, 5}, {4, 2, 0, 3}, {60, 62, 63, 61}, {60, 58, 56, 59}};
constant int NUM_PLANES = 73;
constant int KEY_BLACK = 832;
constant int KEY_CASTLING = 833;
constant int KEY_EN_PASSANT = 849;

inline bool on_board(int r, int f) { return r >= 0 && r < 8 && f >= 0 && f < 8; }

// Mailbox helpers on a 64-square board, as in the reference. `step` and the en passant
// check of the repetition key use them; move generation uses the bitboards below.

// Whether any piece of player `by` attacks `square`.
bool attacked(thread const char* bd, int square, int by) {
    int r = square >> 3, f = square & 7;
    int pr = r - by;  // Pawns attack diagonally forward from one rank behind.
    if (pr >= 0 && pr < 8) {
        if (f > 0 && bd[pr * 8 + f - 1] == by) return true;
        if (f < 7 && bd[pr * 8 + f + 1] == by) return true;
    }
    for (int i = 0; i < 8; i++) {
        int nr = r + KNIGHT_STEPS[i][0], nf = f + KNIGHT_STEPS[i][1];
        if (on_board(nr, nf) && bd[nr * 8 + nf] == by * 2) return true;
        nr = r + Q_DIRS[i][0];
        nf = f + Q_DIRS[i][1];
        if (on_board(nr, nf) && bd[nr * 8 + nf] == by * 6) return true;
    }
    for (int i = 0; i < 8; i++) {
        int slider = (i & 1) ? 3 : 4;  // Diagonals: bishop, lines: rook.
        int nr = r + Q_DIRS[i][0], nf = f + Q_DIRS[i][1];
        while (on_board(nr, nf)) {
            int p = bd[nr * 8 + nf];
            if (p) {
                if (p == by * slider || p == by * 5) return true;
                break;
            }
            nr += Q_DIRS[i][0];
            nf += Q_DIRS[i][1];
        }
    }
    return false;
}

// The board after a move, without checking that it is legal.
void make_move(thread char* bd, int s, int e, int promotion, int player) {
    int piece = bd[s];
    int kind = abs(piece);
    if (kind == 1 && (e - s) % 8 != 0 && bd[e] == 0) {
        int passed = e - 8 * player;  // En passant: remove the pawn that was passed.
        if (passed >= 0 && passed < 64) bd[passed] = 0;
    }
    if (kind == 6 && abs(e - s) == 2) {
        for (int i = 0; i < 4; i++) {
            if (CASTLES[i][0] == s && CASTLES[i][1] == e) {
                bd[CASTLES[i][3]] = bd[CASTLES[i][2]];
                bd[CASTLES[i][2]] = 0;
            }
        }
    }
    bd[s] = 0;
    bd[e] = promotion ? promotion * player : piece;
}

int find_king(thread const char* bd, int player) {
    for (int i = 0; i < 64; i++) {
        if (bd[i] == player * 6) return i;
    }
    return 0;
}

bool leaves_king_safe(thread const char* bd, int s, int e, int promotion, int player) {
    char after[64];
    for (int i = 0; i < 64; i++) after[i] = bd[i];
    make_move(after, s, e, promotion, player);
    return !attacked(after, find_king(after, player), -player);
}

int encode(int s, int e, int promotion, int player) {
    int rs = player == 1 ? s : (s ^ 56);
    int re = player == 1 ? e : (e ^ 56);
    int dr = (re >> 3) - (rs >> 3), df = (re & 7) - (rs & 7);
    if (promotion >= 2 && promotion <= 4) {
        return rs * NUM_PLANES + 64 + 3 * (df + 1) + promotion - 2;
    }
    for (int i = 0; i < 8; i++) {
        if (KNIGHT_STEPS[i][0] == dr && KNIGHT_STEPS[i][1] == df) return rs * NUM_PLANES + 56 + i;
    }
    int dist = max(abs(dr), abs(df));
    for (int i = 0; i < 8; i++) {
        if (Q_DIRS[i][0] * dist == dr && Q_DIRS[i][1] * dist == df) {
            return rs * NUM_PLANES + 7 * i + dist - 1;
        }
    }
    return 0;
}

// Bitboards of one side's pieces, bit `rank * 8 + file`. Move generation works on these
// so that everything stays in registers.
struct Side {
    uint64_t p, n, b, r, q, k;
};

inline uint64_t bit(int s) { return uint64_t(1) << s; }

inline uint64_t occupied(Side side) { return side.p | side.n | side.b | side.r | side.q | side.k; }

inline int lowest(uint64_t bits) { return int(ctz(bits)); }

uint64_t step_attacks(int s, constant int (*steps)[2]) {
    uint64_t attacks = 0;
    int r = s >> 3, f = s & 7;
    for (int i = 0; i < 8; i++) {
        int nr = r + steps[i][0], nf = f + steps[i][1];
        if (on_board(nr, nf)) attacks |= bit(nr * 8 + nf);
    }
    return attacks;
}

// Squares a slider on `s` reaches along directions first, first + 2, ... (0: lines, 1:
// diagonals), up to and including the first occupied square.
uint64_t slider_attacks(int s, uint64_t occ, int first) {
    uint64_t attacks = 0;
    int r = s >> 3, f = s & 7;
    for (int i = first; i < 8; i += 2) {
        int nr = r + Q_DIRS[i][0], nf = f + Q_DIRS[i][1];
        while (on_board(nr, nf)) {
            uint64_t target = bit(nr * 8 + nf);
            attacks |= target;
            if (occ & target) break;
            nr += Q_DIRS[i][0];
            nf += Q_DIRS[i][1];
        }
    }
    return attacks;
}

// Whether `side`, whose pawns move towards rank + `by`, attacks square `s`.
bool attacked_by(int s, uint64_t occ, Side side, int by) {
    int r = s >> 3, f = s & 7;
    int pr = r - by;  // Pawns attack diagonally forward from one rank behind.
    if (pr >= 0 && pr < 8) {
        if (f > 0 && (side.p & bit(pr * 8 + f - 1))) return true;
        if (f < 7 && (side.p & bit(pr * 8 + f + 1))) return true;
    }
    if (step_attacks(s, KNIGHT_STEPS) & side.n) return true;
    if (step_attacks(s, Q_DIRS) & side.k) return true;
    if (slider_attacks(s, occ, 0) & (side.r | side.q)) return true;
    return (slider_attacks(s, occ, 1) & (side.b | side.q)) != 0;
}

// Whether the mover's king is safe after moving a piece of `kind` from `s` to `e`.
// `captured` is the square of the captured piece (or `e`), `rook` the rook's from and to
// squares when castling (or 0).
bool safe_after(Side me, Side op, uint64_t occ, int s, int e, int kind, int captured,
                uint64_t rook, int player) {
    uint64_t gone = ~bit(captured);
    op.p &= gone; op.n &= gone; op.b &= gone; op.r &= gone; op.q &= gone; op.k &= gone;
    occ = ((occ & ~bit(s) & gone) | bit(e)) ^ rook;
    int king = kind == 6 ? e : (me.k ? lowest(me.k) : 0);
    return !attacked_by(king, occ, op, -player);
}

// Counts legal moves and, if `out` is given, marks their actions. Stops at the first
// legal move when `out` is null.
int generate(Side me, Side op, int player, int rights, int ep, device bool* out) {
    uint64_t own = occupied(me);
    uint64_t occ = own | occupied(op);
    int count = 0;
    int promotions[4] = {5, 2, 3, 4};

    for (uint64_t pawns = me.p; pawns; pawns &= pawns - 1) {
        int s = lowest(pawns);
        int r = s >> 3, f = s & 7;
        int ahead = r + player;
        if (ahead < 0 || ahead > 7) continue;
        int targets[4];
        int n = 0;
        if (!(occ & bit(ahead * 8 + f))) {
            targets[n++] = ahead * 8 + f;
            int start_rank = player == 1 ? 1 : 6;
            if (r == start_rank && !(occ & bit((ahead + player) * 8 + f))) {
                targets[n++] = (ahead + player) * 8 + f;
            }
        }
        for (int side = f - 1; side <= f + 1; side += 2) {
            int t = ahead * 8 + side;
            if (side >= 0 && side < 8 && ((occupied(op) & bit(t)) || t == ep)) targets[n++] = t;
        }
        for (int i = 0; i < n; i++) {
            int t = targets[i];
            int captured = (t == ep && !(occ & bit(t))) ? t - 8 * player : t;
            if (!safe_after(me, op, occ, s, t, 1, captured, 0, player)) continue;
            bool promotes = (t >> 3) == 0 || (t >> 3) == 7;
            for (int k = 0; k < (promotes ? 4 : 1); k++) {
                count++;
                if (!out) return count;
                out[encode(s, t, promotes ? promotions[k] : 0, player)] = true;
            }
        }
    }

    for (int kind = 2; kind <= 6; kind++) {
        uint64_t pieces = kind == 2 ? me.n : kind == 3 ? me.b : kind == 4 ? me.r
                        : kind == 5 ? me.q : me.k;
        for (; pieces; pieces &= pieces - 1) {
            int s = lowest(pieces);
            uint64_t targets = kind == 2 ? step_attacks(s, KNIGHT_STEPS)
                             : kind == 6 ? step_attacks(s, Q_DIRS)
                             : kind == 3 ? slider_attacks(s, occ, 1)
                             : kind == 4 ? slider_attacks(s, occ, 0)
                             : slider_attacks(s, occ, 0) | slider_attacks(s, occ, 1);
            for (targets &= ~own; targets; targets &= targets - 1) {
                int t = lowest(targets);
                if (!safe_after(me, op, occ, s, t, kind, t, 0, player)) continue;
                count++;
                if (!out) return count;
                out[encode(s, t, 0, player)] = true;
            }
        }
    }

    for (int side = 0; side < 2; side++) {
        int c = player == 1 ? side : side + 2;
        if (!((rights >> c) & 1)) continue;
        int kf = CASTLES[c][0], kt = CASTLES[c][1], rf = CASTLES[c][2], rt = CASTLES[c][3];
        if (!(me.k & bit(kf)) || !(me.r & bit(rf))) continue;
        bool ok = true;
        for (int t = min(kf, rf) + 1; t < max(kf, rf); t++) ok = ok && !(occ & bit(t));
        int dir = kt > kf ? 1 : -1;
        for (int t = kf; ok; t += dir) {
            ok = !attacked_by(t, occ, op, -player);
            if (t == kt) break;
        }
        if (ok && safe_after(me, op, occ, kf, kt, 6, kt, bit(rf) | bit(rt), player)) {
            count++;
            if (!out) return count;
            out[encode(kf, kt, 0, player)] = true;
        }
    }
    return count;
}

uint64_t position_key(thread const char* bd, int player, int rights, int ep,
                      const device uint64_t* zobrist) {
    uint64_t key = zobrist[KEY_CASTLING + rights];
    for (int s = 0; s < 64; s++) {
        if (bd[s]) key ^= zobrist[s * 13 + bd[s] + 6];
    }
    if (player == -1) key ^= zobrist[KEY_BLACK];
    if (ep >= 0) {
        int r = ep >> 3, f = ep & 7;
        bool capturable = false;
        for (int side = f - 1; side <= f + 1; side += 2) {
            int s = (r - player) * 8 + side;
            if (side >= 0 && side < 8 && s >= 0 && s < 64 && bd[s] == player &&
                leaves_king_safe(bd, s, ep, 0, player)) {
                capturable = true;
            }
        }
        if (capturable) key ^= zobrist[KEY_EN_PASSANT + ep];
    }
    return key;
}
)MSL";
  return source;
}

const std::string& analyze_source() {
  static const std::string source = R"MSL(
    uint b = thread_position_in_grid.x;
    int p = player[b];
    Side me = {0, 0, 0, 0, 0, 0};
    Side op = {0, 0, 0, 0, 0, 0};
    int pieces = 0, others = 0, knights = 0, light = 0, dark = 0;
    for (int s = 0; s < 64; s++) {
        int v = board[b * 64 + s] * p;
        if (!v) continue;
        thread Side& side = v > 0 ? me : op;
        int kind = abs(v);
        if (kind == 1) side.p |= bit(s);
        else if (kind == 2) side.n |= bit(s);
        else if (kind == 3) side.b |= bit(s);
        else if (kind == 4) side.r |= bit(s);
        else if (kind == 5) side.q |= bit(s);
        else side.k |= bit(s);
        // Insufficient material: kings alone, a king and one minor piece against a king,
        // or kings and bishops that all stand on squares of one colour.
        if (kind == 6) continue;
        pieces++;
        if (kind == 3) {
            if (((s >> 3) + (s & 7)) & 1) light++; else dark++;
        } else if (kind == 2) {
            knights++;
        } else {
            others++;
        }
    }
    bool insufficient = pieces == 0 || (pieces == 1 && others == 0) ||
                        (others == 0 && knights == 0 && (light == 0 || dark == 0));
    bool drawn = halfmove[b] >= 100 || repetitions[b] >= 2 || insufficient;
    device bool* out = (WRITE_MASK && !drawn) ? legal + b * 4672 : nullptr;
    int count = generate(me, op, p, castling[b], en_passant[b], out);
    int king = me.k ? lowest(me.k) : 0;
    bool in_check = attacked_by(king, occupied(me) | occupied(op), op, -p);
    done[b] = count == 0 || drawn;
    value[b] = (count == 0 && in_check) ? -1.0f : 0.0f;
)MSL";
  return source;
}

const std::string& step_source() {
  static const std::string source = R"MSL(
    uint b = thread_position_in_grid.x;
    char bd[64];
    for (int i = 0; i < 64; i++) bd[i] = board[b * 64 + i];
    int p = player[b];
    int rights = castling[b];
    int a = actions[b];
    if (a < 0 || a >= 4672) a = 0;

    int rel_from = a / NUM_PLANES, plane = a % NUM_PLANES;
    int s = p == 1 ? rel_from : (rel_from ^ 56);
    int dr, df, promotion = 0;
    if (plane < 56) {
        int dist = plane % 7 + 1;
        dr = Q_DIRS[plane / 7][0] * dist;
        df = Q_DIRS[plane / 7][1] * dist;
    } else if (plane < 64) {
        dr = KNIGHT_STEPS[plane - 56][0];
        df = KNIGHT_STEPS[plane - 56][1];
    } else {
        dr = 1;
        df = (plane - 64) / 3 - 1;
        promotion = 2 + (plane - 64) % 3;
    }
    dr *= p;  // Black's actions are seen with the ranks mirrored.
    int er = (s >> 3) + dr, ef = (s & 7) + df;
    int e = on_board(er, ef) ? er * 8 + ef : s;

    int kind = abs(bd[s]);
    if (kind == 1 && ((e >> 3) == 0 || (e >> 3) == 7) && promotion == 0) promotion = 5;
    bool irreversible = kind == 1 || bd[e] != 0;
    make_move(bd, s, e, promotion, p);

    for (int i = 0; i < 4; i++) {
        int kf = CASTLES[i][0], rf = CASTLES[i][2];
        if (s == kf || s == rf || e == kf || e == rf) rights &= ~(1 << i);
    }
    int ep = (kind == 1 && abs(e - s) == 16) ? (s + e) / 2 : -1;

    int length = irreversible ? 0 : min(history_length[b] + 1, HISTORY);
    for (int i = 0; i < HISTORY; i++) {
        uint64_t k = 0;
        if (i < length) k = i < history_length[b] ? history[b * HISTORY + i] : key[b];
        history_out[b * HISTORY + i] = k;
    }
    uint64_t new_key = position_key(bd, -p, rights, ep, zobrist);
    int repeats = 0;
    for (int i = 0; i < length; i++) repeats += history_out[b * HISTORY + i] == new_key;

    for (int i = 0; i < 64; i++) board_out[b * 64 + i] = bd[i];
    player_out[b] = -p;
    castling_out[b] = rights;
    en_passant_out[b] = ep;
    halfmove_out[b] = irreversible ? 0 : halfmove[b] + 1;
    history_length_out[b] = length;
    key_out[b] = new_key;
    repetitions_out[b] = repeats;
)MSL";
  return source;
}

}  // namespace chess_detail

namespace {

using chess_detail::kZobrist;
using chess_detail::kZobristSize;

const mx::Device kGpu(mx::Device::gpu);

const mx::fast::CustomKernelFunction& analyze_kernel(bool write_mask) {
  static const auto with_mask = mx::fast::metal_kernel(
      "chess_analyze_mask", {"board", "player", "castling", "en_passant", "halfmove", "repetitions"},
      {"legal", "done", "value"}, chess_detail::analyze_source(), chess_detail::kernel_header());
  static const auto without_mask = mx::fast::metal_kernel(
      "chess_analyze", {"board", "player", "castling", "en_passant", "halfmove", "repetitions"},
      {"legal", "done", "value"}, chess_detail::analyze_source(), chess_detail::kernel_header());
  return write_mask ? with_mask : without_mask;
}

const char* const kStepInputs[] = {"board",   "player",         "castling", "en_passant", "halfmove",
                                   "history", "history_length", "key"};

const mx::fast::CustomKernelFunction& step_kernel() {
  static const auto kernel = [] {
    std::vector<std::string> inputs(std::begin(kStepInputs), std::end(kStepInputs));
    std::vector<std::string> outputs;
    for (const auto& name : inputs)
      if (name != "key") outputs.push_back(name + "_out");
    outputs.push_back("key_out");
    outputs.push_back("repetitions_out");
    inputs.push_back("actions");
    inputs.push_back("zobrist");
    return mx::fast::metal_kernel("chess_step", inputs, outputs, chess_detail::step_source(),
                                  chess_detail::kernel_header());
  }();
  return kernel;
}

}  // namespace

Chess::Chess()
    : zobrist_(mx::array(kZobrist, {kZobristSize}, mx::uint64)), initial_(from_fens({kStartFen})) {}

State Chess::init(int batch_size) const {
  State state;
  for (const auto& [key, value] : initial_) {
    auto shape = value.shape();
    shape[0] = batch_size;
    state.insert_or_assign(key, mx::broadcast_to(value, shape));
  }
  return state;
}

mx::array Chess::observe(const State& state) const {
  auto player = mx::astype(state.at("player"), mx::int32);
  int b = player.shape(0);
  auto player3 = mx::reshape(player, {b, 1, 1});
  auto black = mx::equal(player3, mx::array(-1));
  auto board = mx::multiply(mx::reshape(mx::astype(state.at("board"), mx::int32), {b, 8, 8}), player3);
  auto reversed = mx::take(board, mx::arange(7, -1, -1, mx::int32), 1);
  board = mx::where(black, reversed, board);
  auto kinds = mx::arange(1, 7, mx::int32);
  auto expanded = mx::expand_dims(board, -1);
  auto own_pieces = mx::equal(expanded, kinds);
  auto opp_pieces = mx::equal(expanded, mx::negative(kinds));

  auto rights = mx::astype(state.at("castling"), mx::int32);
  auto white = mx::equal(player, mx::array(1));
  auto low = mx::bitwise_and(rights, mx::array(3));
  auto high = mx::bitwise_and(mx::right_shift(rights, mx::array(2)), mx::array(3));
  auto own = mx::where(white, low, high);
  auto opp = mx::where(white, high, low);
  auto ep = mx::astype(state.at("en_passant"), mx::int32);
  auto relative_ep = mx::where(mx::logical_and(mx::greater_equal(ep, mx::array(0)), mx::equal(player, mx::array(-1))),
                               mx::bitwise_xor(ep, mx::array(56)), ep);
  auto ep_plane = mx::reshape(mx::equal(mx::expand_dims(mx::arange(64, mx::int32), 0), mx::expand_dims(relative_ep, 1)),
                              {b, 8, 8, 1});
  // mx.stack of bools and ints promotes to int32 before the float cast; the values are
  // all 0 or 1 either way.
  auto scalars = mx::astype(mx::stack({mx::astype(mx::greater(state.at("repetitions"), mx::array(0)), mx::int32),
                                       mx::bitwise_and(own, mx::array(1)), mx::right_shift(own, mx::array(1)),
                                       mx::bitwise_and(opp, mx::array(1)), mx::right_shift(opp, mx::array(1))},
                                      -1),
                            mx::float32);
  auto extra = mx::stack({mx::divide(mx::astype(state.at("halfmove"), mx::float32), mx::array(100.0f)),
                          mx::astype(white, mx::float32)},
                         -1);
  auto flat = mx::concatenate({scalars, extra}, -1);  // (B, 7)
  auto planes = mx::broadcast_to(mx::reshape(flat, {b, 1, 1, 7}), {b, 8, 8, 7});
  return mx::concatenate({mx::astype(own_pieces, mx::float32), mx::astype(opp_pieces, mx::float32),
                          mx::slice(planes, {0, 0, 0, 0}, {b, 8, 8, 5}), mx::astype(ep_plane, mx::float32),
                          mx::slice(planes, {0, 0, 0, 5}, {b, 8, 8, 7})},
                         -1);
}

std::tuple<mx::array, mx::array, mx::array> Chess::analyze(const State& state, bool write_mask) const {
  int batch = state.at("player").shape(0);
  std::vector<mx::array> inputs;
  for (const char* name : {"board", "player", "castling", "en_passant", "halfmove", "repetitions"})
    inputs.push_back(state.at(name));
  auto mask_shape = write_mask ? mx::Shape{batch, kNumActions} : mx::Shape{batch};
  auto out = analyze_kernel(write_mask)(inputs, {mask_shape, {batch}, {batch}}, {mx::bool_, mx::bool_, mx::float32},
                                        {batch, 1, 1}, {std::max(1, std::min(batch, 64)), 1, 1},
                                        {{"WRITE_MASK", write_mask}}, 0.0f, false, kGpu);
  return {out[0], out[1], out[2]};
}

mx::array Chess::legal_mask(const State& state) const { return std::get<0>(analyze(state, true)); }

std::pair<mx::array, mx::array> Chess::terminal(const State& state) const {
  auto [legal, done, value] = analyze(state, false);
  return {done, value};
}

State Chess::step(const State& state, const mx::array& actions) const {
  int batch = state.at("player").shape(0);
  std::vector<mx::array> inputs;
  for (const char* name : kStepInputs) inputs.push_back(state.at(name));
  inputs.push_back(mx::astype(actions, mx::int32));
  inputs.push_back(zobrist_);
  auto out = step_kernel()(
      inputs, {{batch, 64}, {batch}, {batch}, {batch}, {batch}, {batch, kHistory}, {batch}, {batch}, {batch}},
      {mx::int8, mx::int8, mx::uint8, mx::int8, mx::int32, mx::uint64, mx::int32, mx::uint64, mx::int32},
      {batch, 1, 1}, {std::max(1, std::min(batch, 64)), 1, 1}, {{"HISTORY", kHistory}}, std::nullopt, false, kGpu);
  const char* keys[] = {"board",          "player", "castling",   "en_passant", "halfmove", "history",
                        "history_length", "key",    "repetitions"};
  State next;
  for (int i = 0; i < 9; i++) next.insert_or_assign(keys[i], out[i]);
  return next;
}

State Chess::from_fens(const std::vector<std::string>& fens) const {
  int n = static_cast<int>(fens.size());
  std::vector<int8_t> board(n * 64), player(n), en_passant(n);
  std::vector<uint8_t> castling(n);
  std::vector<int32_t> halfmove(n), zeros(n, 0);
  std::vector<uint64_t> key(n), history(static_cast<size_t>(n) * kHistory, 0);
  for (int i = 0; i < n; i++) {
    auto p = parse_fen(fens[i]);
    std::copy(p.board.begin(), p.board.end(), board.begin() + i * 64);
    player[i] = static_cast<int8_t>(p.player);
    castling[i] = p.castling;
    en_passant[i] = static_cast<int8_t>(p.en_passant);
    halfmove[i] = p.halfmove;
    key[i] = zobrist_key(p);
  }
  return {
      {"board", mx::array(board.data(), {n, 64}, mx::int8)},
      {"player", mx::array(player.data(), {n}, mx::int8)},
      {"castling", mx::array(castling.data(), {n}, mx::uint8)},
      {"en_passant", mx::array(en_passant.data(), {n}, mx::int8)},
      {"halfmove", mx::array(halfmove.data(), {n}, mx::int32)},
      {"history", mx::array(history.data(), {n, kHistory}, mx::uint64)},
      {"history_length", mx::array(zeros.data(), {n}, mx::int32)},
      {"key", mx::array(key.data(), {n}, mx::uint64)},
      {"repetitions", mx::array(zeros.data(), {n}, mx::int32)},
  };
}

}  // namespace maz
