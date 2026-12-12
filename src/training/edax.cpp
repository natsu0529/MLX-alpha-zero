#include "training/edax.h"

#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <spawn.h>
#include <sstream>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>

#include "games/othello/othello.h"
#include "selfplay/selfplay.h"

extern char** environ;

namespace maz {

std::string to_obf(const int8_t* board, int player) {
  auto symbol = [](int v) { return v == 1 ? 'X' : v == -1 ? 'O' : '-'; };
  std::string out;
  for (int i = 0; i < 64; ++i) out += symbol(board[i]);
  out += ' ';
  out += symbol(player);
  out += ';';
  return out;
}

std::vector<int> parse_edax_moves(const std::string& output, int count) {
  // A result row of `edax -solve`: "  12|   3   -04   0:00.000   14   d3 C4 ...".
  static const std::regex row(R"(^\s*(\d+)\|(.*)$)");
  static const std::regex square(R"(\b([a-hA-H])([1-8])\b)");
  std::map<int, int> moves;
  std::istringstream lines(output);
  std::string line;
  while (std::getline(lines, line)) {
    std::smatch r, s;
    if (!std::regex_match(line, r, row)) continue;
    std::string rest = r[2];
    if (!std::regex_search(rest, s, square))
      throw std::runtime_error("no move in Edax output line: " + line);
    int column = std::tolower(s[1].str()[0]) - 'a';
    moves[std::stoi(r[1])] = (std::stoi(s[2]) - 1) * 8 + column;
  }
  if (static_cast<int>(moves.size()) != count || (count && (moves.begin()->first != 1 ||
                                                            moves.rbegin()->first != count)))
    throw std::runtime_error("expected " + std::to_string(count) + " moves from Edax, got " +
                             std::to_string(moves.size()) + ":\n" + output);
  std::vector<int> out;
  for (const auto& [index, move] : moves) out.push_back(move);
  return out;
}

std::string run_program(const std::vector<std::string>& argv, const std::string& cwd) {
  int out[2];
  if (::pipe(out) != 0) throw std::runtime_error("pipe() failed");
  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_adddup2(&actions, out[1], STDOUT_FILENO);
  posix_spawn_file_actions_addclose(&actions, out[0]);
  // Like Python's capture_output: the program's warnings are not shown.
  posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
  posix_spawn_file_actions_addchdir_np(&actions, cwd.c_str());
  std::vector<char*> args;
  for (const auto& a : argv) args.push_back(const_cast<char*>(a.c_str()));
  args.push_back(nullptr);
  pid_t pid;
  int rc = posix_spawn(&pid, argv[0].c_str(), &actions, nullptr, args.data(), environ);
  posix_spawn_file_actions_destroy(&actions);
  ::close(out[1]);
  if (rc != 0) {
    ::close(out[0]);
    throw std::runtime_error("could not start " + argv[0]);
  }
  std::string text;
  char buffer[4096];
  ssize_t n;
  while ((n = ::read(out[0], buffer, sizeof buffer)) > 0) text.append(buffer, n);
  ::close(out[0]);
  int status = 0;
  ::waitpid(pid, &status, 0);
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
    throw std::runtime_error(argv[0] + " failed");
  return text;
}

Agent edax_agent(int level, const std::string& path, int threads) {
  auto absolute = std::filesystem::absolute(path);
  if (!std::filesystem::exists(absolute))
    throw std::runtime_error(absolute.string() + " not found; build Edax (scripts/build_edax.sh in the research repository)");
  auto game = std::make_shared<Othello>();
  return [=](const State& state) {
    auto boards = mx::astype(game->boards(state), mx::int8);
    auto players = mx::astype(state.at("player"), mx::int8);
    auto legal = mx::astype(game->legal_mask(state), mx::uint8);
    mx::eval({boards, players, legal});
    int batch = players.shape(0);
    const int8_t* board_data = boards.data<int8_t>();
    const int8_t* player_data = players.data<int8_t>();
    const uint8_t* legal_data = legal.data<uint8_t>();
    int num_actions = legal.shape(1);
    std::vector<int32_t> result(batch, Othello::kPass);
    // Edax is only asked where there is a real choice to make.
    std::vector<int> asked;
    for (int i = 0; i < batch; ++i)
      if (!legal_data[i * num_actions + Othello::kPass]) asked.push_back(i);
    if (!asked.empty()) {
      char directory[] = "/tmp/maz-edax-XXXXXX";
      if (!::mkdtemp(directory)) throw std::runtime_error("mkdtemp failed");
      auto problems = std::filesystem::path(directory) / "positions.obf";
      {
        std::ofstream file(problems);
        for (int i : asked) file << to_obf(board_data + i * 64, player_data[i]) << "\n";
      }
      std::string output;
      try {
        output = run_program({absolute.string(), "-solve", problems.string(), "-l",
                              std::to_string(level), "-n", std::to_string(threads)},
                             absolute.parent_path().string());
      } catch (...) {
        std::filesystem::remove_all(directory);
        throw;
      }
      std::filesystem::remove_all(directory);
      auto moves = parse_edax_moves(output, static_cast<int>(asked.size()));
      for (size_t j = 0; j < asked.size(); ++j) {
        int i = asked[j];
        if (!legal_data[i * num_actions + moves[j]])
          throw std::runtime_error("Edax played an illegal move in " +
                                   to_obf(board_data + i * 64, player_data[i]));
        result[i] = moves[j];
      }
    }
    return mx::array(result.data(), {batch}, mx::int32);
  };
}

}  // namespace maz
