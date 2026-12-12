#pragma once

#include <vector>

namespace maz {

// Visit count the next root action must have, per simulation, for Sequential Halving,
// as the research repository's `sequential_halving.considered_visit_sequence`.
//
// Simulation t goes to the best root action among those visited exactly sequence[t]
// times. Starting from `num_considered` actions, this visits all of them equally, then
// halves the set, and so on down to two actions. Same schedule as mctx.
std::vector<int> considered_visit_sequence(int num_considered, int num_simulations);

}  // namespace maz
