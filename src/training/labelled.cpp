#include "training/labelled.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace maz {

namespace {
const char* kStateFields[] = {"board", "player", "castling", "en_passant", "halfmove", "repetitions"};
}

LabelledSource::LabelledSource(const std::string& path, long limit)
    : file_(std::make_shared<NpzFile>(path)) {
  has_action_ = file_->has("action");
  value_key_ = file_->has("value") ? "value" : file_->has("result") ? "result" : "";
  has_value_ = !value_key_.empty();
  if (!has_action_ && !has_value_) throw std::runtime_error(path + " has neither moves nor values");
  long rows = file_->view("player").rows();
  if (limit >= 0) rows = std::min(rows, limit);
  index.resize(rows);
  std::iota(index.begin(), index.end(), 0L);
}

LabelledSource LabelledSource::split(int holdout, bool held_out) const {
  if (!file_->has("game")) throw std::runtime_error("without held-out files, every file needs a `game` field");
  auto games = mx::astype(file_->all("game"), mx::int64);
  games.eval();
  const int64_t* g = games.data<int64_t>();
  LabelledSource out = *this;
  out.index.clear();
  for (long i : index)
    if ((g[i] % holdout == 0) == held_out) out.index.push_back(i);
  return out;
}

LabelledSource LabelledSource::subsample(std::mt19937_64& rng, long n) const {
  LabelledSource out = *this;
  out.index.clear();
  std::sample(index.begin(), index.end(), std::back_inserter(out.index), std::min(n, size()), rng);
  std::sort(out.index.begin(), out.index.end());
  return out;
}

LabelledBatch gather(const std::vector<std::pair<const LabelledSource*, std::vector<long>>>& parts) {
  LabelledBatch batch;
  for (const char* field : kStateFields) {
    std::vector<mx::array> pieces;
    for (const auto& [source, rows] : parts) pieces.push_back(source->file().take(field, rows));
    batch.state.insert_or_assign(field, mx::concatenate(pieces, 0));
  }
  std::vector<mx::array> actions, policy_weights, values, value_weights;
  for (const auto& [source, rows] : parts) {
    int n = static_cast<int>(rows.size());
    actions.push_back(source->has_action() ? mx::astype(source->file().take("action", rows), mx::int32)
                                           : mx::zeros({n}, mx::int32));
    policy_weights.push_back(mx::full({n}, source->has_action() ? 1.0f : 0.0f));
    values.push_back(source->has_value()
                         ? mx::astype(source->file().take(source->value_key(), rows), mx::float32)
                         : mx::zeros({n}, mx::float32));
    value_weights.push_back(mx::full({n}, source->has_value() ? 1.0f : 0.0f));
  }
  batch.action = mx::concatenate(actions, 0);
  batch.policy_weight = mx::concatenate(policy_weights, 0);
  batch.value = mx::concatenate(values, 0);
  batch.value_weight = mx::concatenate(value_weights, 0);
  return batch;
}

void prefetch(const std::vector<std::pair<const LabelledSource*, std::vector<long>>>& parts) {
  for (const auto& [source, rows] : parts) {
    for (const char* field : kStateFields) source->file().prefetch(field, rows);
    if (source->has_action()) source->file().prefetch("action", rows);
    if (source->has_value()) source->file().prefetch(source->value_key(), rows);
  }
}

}  // namespace maz
