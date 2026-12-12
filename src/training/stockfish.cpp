#include "training/stockfish.h"

#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#include "games/chess/chess.h"
#include "games/chess/notation.h"
#include "training/uci_engine.h"

namespace maz {

namespace {

constexpr int kPawn = 1;
constexpr int kKing = 6;

int square(const std::string& name) { return (name[1] - '1') * 8 + (name[0] - 'a'); }
std::string square_name(int s) { return std::string{char('a' + s % 8), char('1' + s / 8)}; }

}  // namespace

Board64 apply_uci(Board64 board, const std::string& uci) {
  int start = square(uci.substr(0, 2)), end = square(uci.substr(2, 2));
  int piece = board[start];
  if (std::abs(piece) == kPawn && start % 8 != end % 8 && board[end] == 0)
    board[start / 8 * 8 + end % 8] = 0;  // En passant.
  if (std::abs(piece) == kKing && std::abs(end - start) == 2) {
    int rook_from = end > start ? start + 3 : start - 4;
    int rook_to = end > start ? start + 1 : start - 1;
    board[rook_to] = board[rook_from];
    board[rook_from] = 0;
  }
  if (uci.size() == 5) {
    int kind = uci[4] == 'n' ? 2 : uci[4] == 'b' ? 3 : uci[4] == 'r' ? 4 : 5;
    piece = piece > 0 ? kind : -kind;
  }
  board[start] = 0;
  board[end] = static_cast<int8_t>(piece);
  return board;
}

std::optional<std::string> infer_move(const Board64& before, const Board64& after, int player) {
  std::vector<int> left;
  for (int i = 0; i < 64; ++i)
    if (before[i] * player > 0 && after[i] != before[i]) left.push_back(i);
  if (left.empty()) return std::nullopt;
  int start = left[0];
  for (int i : left)
    if (std::abs(before[i]) == kKing) {
      start = i;
      break;
    }
  int piece = before[start];
  static const char promotion[] = {0, 0, 'n', 'b', 'r', 'q'};
  for (int end = 0; end < 64; ++end) {
    if (end == start || after[end] * player <= 0 || after[end] == before[end]) continue;
    if (std::abs(piece) == kKing && std::abs(after[end]) != kKing) continue;
    std::string uci = square_name(start) + square_name(end);
    int kind = std::abs(after[end]);
    if (std::abs(piece) == kPawn && (end / 8 == 0 || end / 8 == 7) && kind >= 2 && kind <= 5)
      uci += promotion[kind];
    if (apply_uci(before, uci) == after) return uci;
  }
  return std::nullopt;
}

Agent stockfish_agent(std::optional<int> elo, int movetime_ms, int processes,
                      const std::string& program) {
  auto path = find_program(program);
  if (!path) throw std::runtime_error(program + " not found; install Stockfish (brew install stockfish)");
  auto engines = std::make_shared<std::vector<std::unique_ptr<UciEngine>>>();
  for (int k = 0; k < processes; ++k) engines->push_back(std::make_unique<UciEngine>(*path, elo));
  struct Game {
    std::string start;
    std::vector<std::string> moves;
    Board64 board;
  };
  // Per batch slot: the game's first FEN, the moves since, and the board after them.
  auto games = std::make_shared<std::map<int, Game>>();
  auto chess = std::make_shared<Chess>();

  return [=](const State& state) {
    auto fens = state_fens(state);
    int batch = static_cast<int>(fens.size());
    auto boards = mx::astype(mx::reshape(state.at("board"), {batch, 64}), mx::int8);
    auto players = mx::astype(state.at("player"), mx::int8);
    mx::eval({boards, players});
    const int8_t* board_data = boards.data<int8_t>();
    const int8_t* player_data = players.data<int8_t>();
    for (int i = 0; i < batch; ++i) {
      Board64 board;
      std::copy_n(board_data + i * 64, 64, board.begin());
      auto known = games->find(i);
      std::optional<std::string> move;
      if (known != games->end()) move = infer_move(known->second.board, board, -player_data[i]);
      if (!move) {
        (*games)[i] = Game{fens[i], {}, board};
      } else {
        known->second.moves.push_back(*move);
        known->second.board = board;
      }
    }

    std::vector<std::string> chosen(batch);
    std::vector<std::exception_ptr> errors(processes);
    std::vector<std::thread> threads;
    for (int k = 0; k < processes; ++k) {
      threads.emplace_back([&, k] {
        try {
          for (int i = k; i < batch; i += processes) {
            const auto& g = games->at(i);
            chosen[i] = (*engines)[k]->best_move(g.start, g.moves, movetime_ms);
          }
        } catch (...) {
          errors[k] = std::current_exception();
        }
      });
    }
    for (auto& t : threads) t.join();
    for (auto& e : errors)
      if (e) std::rethrow_exception(e);

    std::vector<int32_t> actions(batch);
    for (int i = 0; i < batch; ++i) {
      actions[i] = uci_to_action(chosen[i], player_data[i]);
      auto& g = games->at(i);
      g.moves.push_back(chosen[i]);
      g.board = apply_uci(g.board, chosen[i]);
    }
    auto result = mx::array(actions.data(), {batch}, mx::int32);
    auto legal = mx::take_along_axis(chess->legal_mask(state), mx::reshape(result, {batch, 1}), 1);
    if (!mx::all(legal).item<bool>()) {
      auto host = mx::astype(legal, mx::uint8);
      host.eval();
      for (int i = 0; i < batch; ++i)
        if (!host.data<uint8_t>()[i])
          throw std::runtime_error("Stockfish move not legal here: " + fens[i]);
    }
    return result;
  };
}

}  // namespace maz
