#pragma once

#include <memory>
#include <random>
#include <string>
#include <vector>

#include "training/npz.h"

namespace maz {

// Labelled chess positions from one .npz file of the research repository's format
// (`chess_data` / `chessbench` records: board, player, castling, en_passant, halfmove,
// repetitions, plus `action` and/or `value` or `result`), as `pretrain_chess.Source`.
class LabelledSource {
 public:
  explicit LabelledSource(const std::string& path, long limit = -1);

  long size() const { return static_cast<long>(index.size()); }
  bool has_action() const { return has_action_; }
  bool has_value() const { return has_value_; }
  const NpzFile& file() const { return *file_; }
  // "value", or "result" (a game result used as the value), or empty.
  const std::string& value_key() const { return value_key_; }

  // The record numbers this source draws from (all, the first `limit`, or a split).
  std::vector<long> index;

  // Keeps only records whose `game` % holdout != 0 (training) or == 0 (held out).
  LabelledSource split(int holdout, bool held_out) const;
  // `n` distinct records chosen at random, sorted.
  LabelledSource subsample(std::mt19937_64& rng, long n) const;

 private:
  LabelledSource() = default;
  std::shared_ptr<NpzFile> file_;
  std::string value_key_;
  bool has_action_ = false, has_value_ = false;
};

// Network inputs and targets for some records. Missing targets are zero with zero weight.
struct LabelledBatch {
  State state;  // the chess state fields `Chess::observe` and `legal_mask` read
  mx::array action = mx::array(0), policy_weight = mx::array(0.0f);
  mx::array value = mx::array(0.0f), value_weight = mx::array(0.0f);
};

// Records `rows` (record numbers, not positions in `index`) of each source.
LabelledBatch gather(const std::vector<std::pair<const LabelledSource*, std::vector<long>>>& parts);

// Starts reading the pages `gather(parts)` will need (see `NpzFile::prefetch`). Call it for
// the next batch before the current gradient step.
void prefetch(const std::vector<std::pair<const LabelledSource*, std::vector<long>>>& parts);

}  // namespace maz
