#include "games/chess/notation.h"

#include <cstdlib>
#include <sstream>
#include <stdexcept>

#include "games/chess/chess.h"
#include "games/chess/zobrist_table.h"

namespace maz {

namespace {

using chess_detail::kZobrist;

constexpr int kKeyBlack = 64 * 13;
constexpr int kKeyCastling = kKeyBlack + 1;
constexpr int kKeyEnPassant = kKeyCastling + 16;

// (rank step, file step): N, NE, E, SE, S, SW, W, NW.
constexpr int kQueenDirs[8][2] = {{1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}, {0, -1}, {1, -1}};
constexpr int kKnightSteps[8][2] = {{2, 1}, {1, 2}, {-1, 2}, {-2, 1}, {-2, -1}, {-1, -2}, {1, -2}, {2, -1}};
// King from, king to, rook from, rook to: White O-O, White O-O-O, Black O-O, Black O-O-O.
constexpr int kCastles[4][4] = {{4, 6, 7, 5}, {4, 2, 0, 3}, {60, 62, 63, 61}, {60, 58, 56, 59}};
constexpr char kLetters[] = " pnbrqk";

bool on_board(int r, int f) { return r >= 0 && r < 8 && f >= 0 && f < 8; }

// The mailbox helpers of the Metal header (and of `reference.chess`).
bool attacked(const std::array<int8_t, 64>& bd, int square, int by) {
  int r = square >> 3, f = square & 7;
  int pr = r - by;  // Pawns attack diagonally forward from one rank behind.
  if (pr >= 0 && pr < 8) {
    if (f > 0 && bd[pr * 8 + f - 1] == by) return true;
    if (f < 7 && bd[pr * 8 + f + 1] == by) return true;
  }
  for (int i = 0; i < 8; i++) {
    int nr = r + kKnightSteps[i][0], nf = f + kKnightSteps[i][1];
    if (on_board(nr, nf) && bd[nr * 8 + nf] == by * 2) return true;
    nr = r + kQueenDirs[i][0];
    nf = f + kQueenDirs[i][1];
    if (on_board(nr, nf) && bd[nr * 8 + nf] == by * 6) return true;
  }
  for (int i = 0; i < 8; i++) {
    int slider = (i & 1) ? 3 : 4;  // Diagonals: bishop, lines: rook.
    int nr = r + kQueenDirs[i][0], nf = f + kQueenDirs[i][1];
    while (on_board(nr, nf)) {
      int p = bd[nr * 8 + nf];
      if (p) {
        if (p == by * slider || p == by * 5) return true;
        break;
      }
      nr += kQueenDirs[i][0];
      nf += kQueenDirs[i][1];
    }
  }
  return false;
}

void make_move(std::array<int8_t, 64>& bd, int s, int e, int promotion, int player) {
  int piece = bd[s];
  int kind = std::abs(piece);
  if (kind == 1 && (e - s) % 8 != 0 && bd[e] == 0) {
    int passed = e - 8 * player;  // En passant: remove the pawn that was passed.
    if (passed >= 0 && passed < 64) bd[passed] = 0;
  }
  if (kind == 6 && std::abs(e - s) == 2) {
    for (const auto& c : kCastles) {
      if (c[0] == s && c[1] == e) {
        bd[c[3]] = bd[c[2]];
        bd[c[2]] = 0;
      }
    }
  }
  bd[s] = 0;
  bd[e] = static_cast<int8_t>(promotion ? promotion * player : piece);
}

int find_king(const std::array<int8_t, 64>& bd, int player) {
  for (int i = 0; i < 64; i++)
    if (bd[i] == player * 6) return i;
  return 0;
}

bool leaves_king_safe(const std::array<int8_t, 64>& bd, int s, int e, int promotion, int player) {
  auto after = bd;
  make_move(after, s, e, promotion, player);
  return !attacked(after, find_king(after, player), -player);
}

std::string square_name(int square) {
  return std::string(1, static_cast<char>('a' + square % 8)) + static_cast<char>('1' + square / 8);
}

int square_index(const std::string& name) {
  if (name.size() != 2 || name[0] < 'a' || name[0] > 'h' || name[1] < '1' || name[1] > '8')
    throw std::invalid_argument("bad square " + name);
  return (name[1] - '1') * 8 + (name[0] - 'a');
}

int piece_code(char letter) {
  switch (letter) {
    case 'p': return 1;
    case 'n': return 2;
    case 'b': return 3;
    case 'r': return 4;
    case 'q': return 5;
    case 'k': return 6;
    default: throw std::invalid_argument(std::string("bad piece letter ") + letter);
  }
}

int parse_int(const std::string& text, const std::string& fen) {
  size_t used = 0;
  int value = 0;
  try {
    value = std::stoi(text, &used);
  } catch (const std::exception&) {
    used = 0;
  }
  if (used != text.size() || text.empty()) throw std::invalid_argument("bad move counter in " + fen);
  return value;
}

int relative(int square, int player) { return player == 1 ? square : (square ^ 56); }

// `reference.chess.encode_move`.
int encode_move(int start, int end, int promotion, int player) {
  int rs = relative(start, player), re = relative(end, player);
  int dr = (re >> 3) - (rs >> 3), df = (re & 7) - (rs & 7);
  if (promotion >= 2 && promotion <= 4) {
    if (df < -1 || df > 1) throw std::invalid_argument("bad underpromotion");
    return rs * Chess::kPlanes + 64 + 3 * (df + 1) + promotion - 2;
  }
  for (int i = 0; i < 8; i++)
    if (kKnightSteps[i][0] == dr && kKnightSteps[i][1] == df) return rs * Chess::kPlanes + 56 + i;
  int dist = std::max(std::abs(dr), std::abs(df));
  for (int i = 0; i < 8; i++)
    if (dist > 0 && kQueenDirs[i][0] * dist == dr && kQueenDirs[i][1] * dist == df)
      return rs * Chess::kPlanes + 7 * i + dist - 1;
  throw std::invalid_argument("not a queen, knight or promotion move");
}

template <typename T>
std::vector<T> to_vector(const mx::array& a) {
  auto c = mx::contiguous(a);
  c.eval();
  const T* data = c.data<T>();
  return std::vector<T>(data, data + c.size());
}

}  // namespace

ChessPosition parse_fen(const std::string& fen) {
  std::istringstream in(fen);
  std::vector<std::string> fields;
  for (std::string field; in >> field;) fields.push_back(field);
  if (fields.size() < 4) throw std::invalid_argument("expected at least 4 fields in " + fen);
  ChessPosition p;
  int row = 0, file = 0;
  for (char ch : fields[0]) {
    if (ch == '/') {
      if (file != 8) throw std::invalid_argument("expected 8 files in " + fen);
      ++row;
      file = 0;
      continue;
    }
    if (row > 7) throw std::invalid_argument("expected 8 ranks in " + fen);
    if (ch >= '1' && ch <= '8') {
      file += ch - '0';
    } else {
      bool white = ch >= 'A' && ch <= 'Z';
      int piece = piece_code(static_cast<char>(white ? ch - 'A' + 'a' : ch));
      if (file > 7) throw std::invalid_argument("expected 8 files in " + fen);
      p.board[(7 - row) * 8 + file] = static_cast<int8_t>(white ? piece : -piece);
      ++file;
    }
    if (file > 8) throw std::invalid_argument("expected 8 files in " + fen);
  }
  if (row != 7 || file != 8) throw std::invalid_argument("expected 8 ranks of 8 files in " + fen);
  p.player = fields[1] == "w" ? 1 : -1;
  const char* rights = "KQkq";
  for (int i = 0; i < 4; i++)
    if (fields[2].find(rights[i]) != std::string::npos) p.castling |= static_cast<uint8_t>(1 << i);
  p.en_passant = fields[3] == "-" ? -1 : square_index(fields[3]);
  if (fields.size() >= 6) {
    p.halfmove = parse_int(fields[4], fen);
    p.fullmove = parse_int(fields[5], fen);
  }
  return p;
}

std::string to_fen(const ChessPosition& p) {
  std::string out;
  for (int rank = 7; rank >= 0; --rank) {
    int empty = 0;
    for (int file = 0; file < 8; ++file) {
      int piece = p.board[rank * 8 + file];
      if (piece == 0) {
        ++empty;
        continue;
      }
      if (empty) out += std::to_string(empty);
      empty = 0;
      char letter = kLetters[std::abs(piece)];
      out += piece > 0 ? static_cast<char>(letter - 'a' + 'A') : letter;
    }
    if (empty) out += std::to_string(empty);
    if (rank > 0) out += '/';
  }
  std::string castling;
  const char* rights = "KQkq";
  for (int i = 0; i < 4; i++)
    if ((p.castling >> i) & 1) castling += rights[i];
  if (castling.empty()) castling = "-";
  out += p.player == 1 ? " w " : " b ";
  out += castling + " " + (p.en_passant < 0 ? std::string("-") : square_name(p.en_passant));
  out += " " + std::to_string(p.halfmove) + " " + std::to_string(p.fullmove);
  return out;
}

uint64_t zobrist_key(const ChessPosition& p) {
  // As `position_key` in the Metal header.
  const auto& bd = p.board;
  uint64_t key = kZobrist[kKeyCastling + p.castling];
  for (int s = 0; s < 64; s++)
    if (bd[s]) key ^= kZobrist[s * 13 + bd[s] + 6];
  if (p.player == -1) key ^= kZobrist[kKeyBlack];
  int ep = p.en_passant;
  if (ep >= 0) {
    int r = ep >> 3, f = ep & 7;
    bool capturable = false;
    for (int side = f - 1; side <= f + 1; side += 2) {
      int s = (r - p.player) * 8 + side;
      if (side >= 0 && side < 8 && s >= 0 && s < 64 && bd[s] == p.player &&
          leaves_king_safe(bd, s, ep, 0, p.player))
        capturable = true;
    }
    if (capturable) key ^= kZobrist[kKeyEnPassant + ep];
  }
  return key;
}

ChessPosition position_at(const State& state, int index) {
  auto row = [&](const std::string& key) {
    const auto& a = state.at(key);
    return mx::take(a, mx::array(index), 0);
  };
  auto board = to_vector<int8_t>(mx::astype(row("board"), mx::int8));
  ChessPosition p;
  for (int i = 0; i < 64; i++) p.board[i] = board[i];
  p.player = mx::astype(row("player"), mx::int32).item<int32_t>();
  p.castling = static_cast<uint8_t>(mx::astype(row("castling"), mx::int32).item<int32_t>());
  p.en_passant = mx::astype(row("en_passant"), mx::int32).item<int32_t>();
  p.halfmove = mx::astype(row("halfmove"), mx::int32).item<int32_t>();
  p.fullmove = 1;
  return p;
}

std::vector<std::string> state_fens(const State& state) {
  auto board = to_vector<int8_t>(mx::astype(state.at("board"), mx::int8));
  auto player = to_vector<int32_t>(mx::astype(state.at("player"), mx::int32));
  auto castling = to_vector<int32_t>(mx::astype(state.at("castling"), mx::int32));
  auto en_passant = to_vector<int32_t>(mx::astype(state.at("en_passant"), mx::int32));
  auto halfmove = to_vector<int32_t>(mx::astype(state.at("halfmove"), mx::int32));
  std::vector<std::string> fens;
  for (size_t i = 0; i < player.size(); i++) {
    ChessPosition p;
    for (int s = 0; s < 64; s++) p.board[s] = board[i * 64 + s];
    p.player = player[i];
    p.castling = static_cast<uint8_t>(castling[i]);
    p.en_passant = en_passant[i];
    p.halfmove = halfmove[i];
    p.fullmove = 1;
    fens.push_back(to_fen(p));
  }
  return fens;
}

int uci_to_action(const std::string& uci, int player) {
  if (uci.size() != 4 && uci.size() != 5) throw std::invalid_argument("bad UCI move " + uci);
  int start = square_index(uci.substr(0, 2));
  int end = square_index(uci.substr(2, 2));
  int promotion = 0;
  if (uci.size() == 5) {
    promotion = piece_code(uci[4]);
    if (promotion < 2 || promotion > 5) throw std::invalid_argument("bad promotion in " + uci);
  }
  try {
    return encode_move(start, end, promotion, player);
  } catch (const std::invalid_argument&) {
    throw std::invalid_argument("cannot encode UCI move " + uci);
  }
}

std::string action_to_uci(const ChessPosition& p, int action) {
  // Decodes as the step kernel does.
  if (action < 0 || action >= Chess::kNumActions)
    throw std::invalid_argument("action out of range: " + std::to_string(action));
  int rel_from = action / Chess::kPlanes, plane = action % Chess::kPlanes;
  int s = relative(rel_from, p.player);
  int dr, df, promotion = 0;
  if (plane < 56) {
    int dist = plane % 7 + 1;
    dr = kQueenDirs[plane / 7][0] * dist;
    df = kQueenDirs[plane / 7][1] * dist;
  } else if (plane < 64) {
    dr = kKnightSteps[plane - 56][0];
    df = kKnightSteps[plane - 56][1];
  } else {
    dr = 1;
    df = (plane - 64) / 3 - 1;
    promotion = 2 + (plane - 64) % 3;
  }
  dr *= p.player;  // Black's actions are seen with the ranks mirrored.
  int er = (s >> 3) + dr, ef = (s & 7) + df;
  if (!on_board(er, ef)) throw std::invalid_argument("action leaves the board: " + std::to_string(action));
  int e = er * 8 + ef;
  int piece = p.board[s] * p.player;
  if (piece <= 0) throw std::invalid_argument("action starts on no own piece: " + std::to_string(action));
  if (piece == 1 && (er == 0 || er == 7) && promotion == 0) promotion = 5;
  std::string uci = square_name(s) + square_name(e);
  if (promotion) uci += kLetters[promotion];
  return uci;
}

std::string action_to_uci(const State& state, int index, int action) {
  return action_to_uci(position_at(state, index), action);
}

}  // namespace maz
