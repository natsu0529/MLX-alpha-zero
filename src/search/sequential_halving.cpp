#include "search/sequential_halving.h"

#include <algorithm>
#include <cmath>

namespace maz {

std::vector<int> considered_visit_sequence(int num_considered, int num_simulations) {
  std::vector<int> sequence;
  if (num_considered <= 1) {
    for (int i = 0; i < num_simulations; ++i) sequence.push_back(i);
    return sequence;
  }
  int log2max = static_cast<int>(std::ceil(std::log2(static_cast<double>(num_considered))));
  std::vector<int> visits(num_considered, 0);
  int remaining = num_considered;
  while (static_cast<int>(sequence.size()) < num_simulations) {
    // Python's int(a / b): float division, truncated.
    int extra_visits = std::max(
        1, static_cast<int>(static_cast<double>(num_simulations) / (log2max * remaining)));
    for (int e = 0; e < extra_visits; ++e) {
      sequence.insert(sequence.end(), visits.begin(), visits.begin() + remaining);
      for (int i = 0; i < remaining; ++i) ++visits[i];
    }
    remaining = std::max(2, remaining / 2);
  }
  sequence.resize(num_simulations);
  return sequence;
}

}  // namespace maz
