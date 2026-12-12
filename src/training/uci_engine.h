#pragma once

#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace maz {

class EngineExited : public std::runtime_error {
 public:
  explicit EngineExited(int status)
      : std::runtime_error("engine exited with status " + std::to_string(status)) {}
};

// One UCI engine process (e.g. Stockfish, GPL-3.0: only ever run as a separate program),
// as the research repository's `stockfish.Engine`. `elo` limits its strength through
// UCI_LimitStrength / UCI_Elo; none plays at full strength. If the process dies during a
// search, it is restarted once for that search and the position is reported on stderr.
class UciEngine {
 public:
  explicit UciEngine(std::string path = "stockfish", std::optional<int> elo = std::nullopt,
                     int hash_mb = 16);
  ~UciEngine();
  UciEngine(const UciEngine&) = delete;
  UciEngine& operator=(const UciEngine&) = delete;

  // Best move in UCI notation for the game that started at `fen` and continued with `moves`.
  std::string best_move(const std::string& fen, const std::vector<std::string>& moves,
                        int movetime_ms);
  void close();
  // The process id, for tests.
  int pid() const { return pid_; }

 private:
  void start();
  void stop_pipes();
  std::string search(const std::string& fen, const std::vector<std::string>& moves,
                     int movetime_ms);
  void send(const std::string& line);
  std::string wait_for(const std::string& prefix);
  int reap();

  std::string path_;
  std::optional<int> elo_;
  int hash_mb_;
  int pid_ = -1;
  FILE* in_ = nullptr;   // engine's stdin
  FILE* out_ = nullptr;  // engine's stdout
};

// "position fen <fen> [moves ...]"
std::string uci_position(const std::string& fen, const std::vector<std::string>& moves);

// Absolute path of `program` on PATH, if any.
std::optional<std::string> find_program(const std::string& program);

}  // namespace maz
