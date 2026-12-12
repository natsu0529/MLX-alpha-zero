#include "training/uci_engine.h"

#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <spawn.h>
#include <sstream>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace maz {

std::string uci_position(const std::string& fen, const std::vector<std::string>& moves) {
  std::string line = "position fen " + fen;
  if (!moves.empty()) {
    line += " moves";
    for (const auto& m : moves) line += " " + m;
  }
  return line;
}

std::optional<std::string> find_program(const std::string& program) {
  if (program.find('/') != std::string::npos)
    return std::filesystem::exists(program) ? std::optional(program) : std::nullopt;
  const char* path = std::getenv("PATH");
  if (!path) return std::nullopt;
  std::stringstream dirs(path);
  std::string dir;
  while (std::getline(dirs, dir, ':')) {
    auto candidate = std::filesystem::path(dir) / program;
    if (::access(candidate.c_str(), X_OK) == 0) return candidate.string();
  }
  return std::nullopt;
}

UciEngine::UciEngine(std::string path, std::optional<int> elo, int hash_mb)
    : path_(std::move(path)), elo_(elo), hash_mb_(hash_mb) {
  // A dead engine must surface as EngineExited, not kill us with SIGPIPE.
  std::signal(SIGPIPE, SIG_IGN);
  start();
}

UciEngine::~UciEngine() {
  try {
    close();
  } catch (...) {
  }
}

void UciEngine::start() {
  int to_engine[2], from_engine[2];
  if (::pipe(to_engine) != 0 || ::pipe(from_engine) != 0)
    throw std::runtime_error("pipe() failed");
  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_adddup2(&actions, to_engine[0], STDIN_FILENO);
  posix_spawn_file_actions_adddup2(&actions, from_engine[1], STDOUT_FILENO);
  posix_spawn_file_actions_addclose(&actions, to_engine[1]);
  posix_spawn_file_actions_addclose(&actions, from_engine[0]);
  char* argv[] = {const_cast<char*>(path_.c_str()), nullptr};
  int rc = posix_spawn(&pid_, path_.c_str(), &actions, nullptr, argv, environ);
  posix_spawn_file_actions_destroy(&actions);
  ::close(to_engine[0]);
  ::close(from_engine[1]);
  if (rc != 0) {
    ::close(to_engine[1]);
    ::close(from_engine[0]);
    throw std::runtime_error("could not start " + path_);
  }
  in_ = ::fdopen(to_engine[1], "w");
  out_ = ::fdopen(from_engine[0], "r");
  send("uci");
  wait_for("uciok");
  send("setoption name Threads value 1");
  send("setoption name Hash value " + std::to_string(hash_mb_));
  if (elo_) {
    send("setoption name UCI_LimitStrength value true");
    send("setoption name UCI_Elo value " + std::to_string(*elo_));
  }
  send("isready");
  wait_for("readyok");
}

void UciEngine::stop_pipes() {
  if (in_) std::fclose(in_);
  if (out_) std::fclose(out_);
  in_ = out_ = nullptr;
}

int UciEngine::reap() {
  int status = 0;
  if (pid_ > 0) ::waitpid(pid_, &status, 0);
  pid_ = -1;
  return WIFEXITED(status) ? WEXITSTATUS(status) : -WTERMSIG(status);
}

std::string UciEngine::best_move(const std::string& fen, const std::vector<std::string>& moves,
                                 int movetime_ms) {
  try {
    return search(fen, moves, movetime_ms);
  } catch (const EngineExited& error) {
    std::cerr << error.what() << "; restarting it. Position: " << uci_position(fen, moves)
              << std::endl;
    stop_pipes();
    start();
    return search(fen, moves, movetime_ms);
  }
}

void UciEngine::close() {
  if (pid_ <= 0) return;
  if (::kill(pid_, 0) == 0) {
    try {
      send("quit");
    } catch (const EngineExited&) {
    }
  }
  stop_pipes();
  reap();
}

std::string UciEngine::search(const std::string& fen, const std::vector<std::string>& moves,
                              int movetime_ms) {
  send(uci_position(fen, moves));
  send("go movetime " + std::to_string(movetime_ms));
  std::istringstream line(wait_for("bestmove"));
  std::string word, move;
  line >> word >> move;
  return move;
}

void UciEngine::send(const std::string& line) {
  if (std::fputs((line + "\n").c_str(), in_) < 0 || std::fflush(in_) != 0) {
    throw EngineExited(reap());
  }
}

std::string UciEngine::wait_for(const std::string& prefix) {
  char buffer[4096];
  while (std::fgets(buffer, sizeof buffer, out_)) {
    std::string line(buffer);
    if (line.rfind(prefix, 0) == 0) {
      while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
      return line;
    }
  }
  throw EngineExited(reap());
}

}  // namespace maz
