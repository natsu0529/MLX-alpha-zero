// `maz play` (terminal games) and `maz uci` (chess engine for GUIs).

#include <iostream>
#include <sstream>

#include "app/args.h"
#include "app/commands.h"
#include "games/chess/chess.h"
#include "games/chess/notation.h"
#include "games/othello/othello.h"
#include "nn/network.h"
#include "selfplay/selfplay.h"
#include "training/agents.h"

namespace maz::app {

namespace {

std::string othello_square(int action) {
  return std::string{char('a' + action % 8), char('1' + action / 8)};
}

std::vector<int> legal_actions(const BatchedGame& game, const State& state) {
  auto legal = to_host(game.legal_mask(state));
  std::vector<int> out;
  for (int a = 0; a < static_cast<int>(legal.size()); ++a)
    if (legal[a] != 0) out.push_back(a);
  return out;
}

State play_one(const BatchedGame& game, const State& state, int action) {
  return game.step(state, mx::array({action}));
}

// Reads the human's choice among `choices`; nullopt to quit.
std::optional<std::string> ask(const std::string& prompt, const std::vector<std::string>& choices) {
  while (true) {
    std::cout << prompt << std::flush;
    std::string move;
    if (!std::getline(std::cin, move)) {
      std::cout << std::endl;
      return std::nullopt;
    }
    while (!move.empty() && std::isspace(static_cast<unsigned char>(move.back()))) move.pop_back();
    while (!move.empty() && std::isspace(static_cast<unsigned char>(move.front()))) move.erase(move.begin());
    for (auto& c : move) c = static_cast<char>(std::tolower(c));
    if (move == "q" || move == "quit") return std::nullopt;
    for (const auto& c : choices)
      if (c == move) return move;
    std::cout << "Choose one of the listed moves." << std::endl;
  }
}

int play_othello(const std::string& checkpoint, int simulations, int human) {
  Othello game;
  auto net = AlphaZeroNet::from_file(checkpoint, game.observation_shape());
  net.eval();
  NetEvaluator inference(game, net);
  auto agent = gumbel_agent(game, inference.evaluator(), simulations);
  State state = game.init(1);
  while (true) {
    auto boards = mx::astype(game.boards(state), mx::int8);
    boards.eval();
    const int8_t* b = boards.data<int8_t>();
    std::cout << "  a b c d e f g h\n";
    int black = 0, white = 0;
    for (int row = 0; row < 8; ++row) {
      std::cout << row + 1;
      for (int col = 0; col < 8; ++col) {
        int v = b[row * 8 + col];
        black += v == 1;
        white += v == -1;
        std::cout << ' ' << (v == 1 ? 'X' : v == -1 ? 'O' : '.');
      }
      std::cout << "\n";
    }
    int player = mx::astype(state.at("player"), mx::int32).item<int>();
    auto [done, value] = game.terminal(state);
    if (done.item<bool>()) {
      float result = value.item<float>();
      std::cout << (result == 0 ? "Draw" : result * player == human ? "You win" : "Agent wins")
                << ". Black " << black << ", white " << white << "." << std::endl;
      return 0;
    }
    auto legal = legal_actions(game, state);
    std::string side = player == 1 ? "Black" : "White";
    int action;
    if (legal[0] == Othello::kPass) {
      action = Othello::kPass;
      std::cout << side << " passes." << std::endl;
    } else if (player == human) {
      std::vector<std::string> names;
      std::string listed;
      for (int a : legal) {
        names.push_back(othello_square(a));
        listed += (listed.empty() ? "" : ", ") + names.back();
      }
      auto move = ask(side + " to play (" + listed + "), or q to quit: ", names);
      if (!move) return 0;
      action = legal[std::find(names.begin(), names.end(), *move) - names.begin()];
    } else {
      action = agent(state).item<int>();
      std::cout << side << " plays " << othello_square(action) << "." << std::endl;
    }
    state = play_one(game, state, action);
  }
}

void print_chess_board(const State& state) {
  auto position = position_at(state, 0);
  const char* pieces = ".PNBRQK";
  for (int rank = 7; rank >= 0; --rank) {
    std::cout << rank + 1;
    for (int file = 0; file < 8; ++file) {
      int v = position.board[rank * 8 + file];
      char c = pieces[std::abs(v)];
      std::cout << ' ' << (v < 0 ? static_cast<char>(std::tolower(c)) : c);
    }
    std::cout << "\n";
  }
  std::cout << "  a b c d e f g h\n";
}

int play_chess(const std::string& checkpoint, int simulations, int human, const std::string& fen) {
  Chess game;
  auto net = AlphaZeroNet::from_file(checkpoint, game.observation_shape());
  net.eval();
  NetEvaluator inference(game, net);
  auto agent = gumbel_agent(game, inference.evaluator(), simulations);
  State state = game.from_fens({fen});
  while (true) {
    print_chess_board(state);
    int player = mx::astype(state.at("player"), mx::int32).item<int>();
    auto [done, value] = game.terminal(state);
    if (done.item<bool>()) {
      float result = value.item<float>();
      std::cout << (result == 0 ? "Draw" : result * player == human ? "You win" : "Agent wins") << "."
                << std::endl;
      return 0;
    }
    std::string side = player == 1 ? "White" : "Black";
    int action;
    if (player == human) {
      auto legal = legal_actions(game, state);
      std::vector<std::string> names;
      std::string listed;
      for (int a : legal) {
        names.push_back(action_to_uci(state, 0, a));
        listed += (listed.empty() ? "" : " ") + names.back();
      }
      auto move = ask(side + " to play (" + listed + "), or q to quit: ", names);
      if (!move) return 0;
      action = legal[std::find(names.begin(), names.end(), *move) - names.begin()];
    } else {
      action = agent(state).item<int>();
      std::cout << side << " plays " << action_to_uci(state, 0, action) << "." << std::endl;
    }
    state = play_one(game, state, action);
  }
}

}  // namespace

int play_command(int argc, char** argv) {
  if (argc < 3) throw UsageError("play chess|othello --checkpoint W [--color C] [--simulations N]");
  std::string name = argv[2];
  Args a(argc, argv, 3);
  std::string checkpoint = a.str("checkpoint", a.positionals().empty() ? "" : a.positionals()[0]);
  if (checkpoint.empty()) throw UsageError("give the weights as PATH or --checkpoint");
  int simulations = a.integer("simulations", name == "chess" ? 512 : 32);
  if (simulations < 1) throw UsageError("--simulations must be positive");
  if (name == "othello") {
    std::string color = a.str("color", "black");
    a.finish();
    if (color != "black" && color != "white") throw UsageError("--color is black or white");
    return play_othello(checkpoint, simulations, color == "black" ? 1 : -1);
  }
  if (name == "chess") {
    std::string color = a.str("color", "white");
    std::string fen = a.str("fen", Chess::kStartFen);
    a.finish();
    if (color != "white" && color != "black") throw UsageError("--color is white or black");
    return play_chess(checkpoint, simulations, color == "white" ? 1 : -1, fen);
  }
  throw UsageError("unknown game " + name + " (chess or othello)");
}

// A minimal UCI engine: fixed simulations per move, whatever the clock says.
int uci_command(int argc, char** argv) {
  Args a(argc, argv, 2);
  std::string checkpoint = a.str("checkpoint", a.positionals().empty() ? "" : a.positionals()[0]);
  if (checkpoint.empty()) throw UsageError("give the weights as PATH or --checkpoint");
  int simulations = a.integer("simulations", 512);
  a.finish();
  Chess game;
  auto net = AlphaZeroNet::from_file(checkpoint, game.observation_shape());
  net.eval();
  NetEvaluator inference(game, net);
  auto evaluator = inference.evaluator();
  State state = game.from_fens({Chess::kStartFen});

  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream in(line);
    std::string command;
    in >> command;
    if (command == "uci") {
      std::cout << "id name mlx-alpha-zero\n"
                << "option name Simulations type spin default " << simulations << " min 1 max 100000\n"
                << "uciok" << std::endl;
    } else if (command == "isready") {
      std::cout << "readyok" << std::endl;
    } else if (command == "setoption") {
      std::string word, name, value;
      while (in >> word) {
        if (word == "name") in >> name;
        if (word == "value") in >> value;
      }
      if (name == "Simulations" && !value.empty()) simulations = std::max(1, std::stoi(value));
    } else if (command == "ucinewgame") {
      state = game.from_fens({Chess::kStartFen});
    } else if (command == "position") {
      std::string word, fen;
      in >> word;
      if (word == "startpos") {
        fen = Chess::kStartFen;
        in >> word;  // "moves" or nothing
      } else if (word == "fen") {
        while (in >> word && word != "moves") fen += (fen.empty() ? "" : " ") + word;
      }
      state = game.from_fens({fen});
      if (word == "moves") {
        std::string move;
        while (in >> move) {
          int player = mx::astype(state.at("player"), mx::int32).item<int>();
          state = play_one(game, state, uci_to_action(move, player));
        }
      }
      eval_state(state);
    } else if (command == "go") {
      if (game.terminal(state).first.item<bool>()) {
        std::cout << "bestmove 0000" << std::endl;
        continue;
      }
      auto agent = gumbel_agent(game, evaluator, simulations);
      int action = agent(state).item<int>();
      std::cout << "bestmove " << action_to_uci(state, 0, action) << std::endl;
    } else if (command == "quit") {
      break;
    }
  }
  return 0;
}

}  // namespace maz::app
