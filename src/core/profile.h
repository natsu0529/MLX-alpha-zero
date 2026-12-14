#pragma once

#include <chrono>
#include <string>
#include <utility>
#include <vector>

#include <mlx/mlx.h>

// Timing of the phases of a search, for `maz profile`. Off by default: `mark` then does
// nothing, and the search runs as usual.
//
// While on, `mark(phase, arrays)` evaluates `arrays` and adds the time since the previous
// mark to `phase`. Waiting after every phase makes a search slower than it is unprofiled,
// so compare the shares, and take the total from a run with profiling off.
namespace maz::profile {

struct State {
  bool on = false;
  std::chrono::steady_clock::time_point last;
  std::vector<std::pair<std::string, double>> seconds;  // in order of first use
};

inline State& state() {
  static State s;
  return s;
}

inline bool enabled() { return state().on; }

// Turns profiling on or off and forgets the times collected so far.
inline void start(bool on) {
  auto& s = state();
  s.on = on;
  s.seconds.clear();
  s.last = std::chrono::steady_clock::now();
}

inline void mark(const char* phase, const std::vector<mlx::core::array>& arrays) {
  auto& s = state();
  if (!s.on) return;
  mlx::core::eval(arrays);
  auto now = std::chrono::steady_clock::now();
  double elapsed = std::chrono::duration<double>(now - s.last).count();
  s.last = now;
  for (auto& [name, total] : s.seconds) {
    if (name == phase) {
      total += elapsed;
      return;
    }
  }
  s.seconds.push_back({phase, elapsed});
}

inline const std::vector<std::pair<std::string, double>>& seconds() { return state().seconds; }

}  // namespace maz::profile
