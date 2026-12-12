#include <filesystem>
#include <fstream>

#include "harness.h"
#include "nn/network.h"
#include "training/chess_training.h"
#include "training/json.h"

using namespace maz;
namespace fs = std::filesystem;

namespace {
fs::path chessbench(const std::string& name) {
  return fs::path(MAZ_RESEARCH_DIR) / "data/chessbench" / name;
}
}  // namespace

TEST(chessbench_anchor_samples_equal_shares) {
  if (!test::metal_available()) SKIP("chess rules need Metal");
  auto policy = chessbench("test-policy.npz"), value = chessbench("test-value.npz");
  if (!fs::exists(policy) || !fs::exists(value)) SKIP("ChessBench test data not prepared");
  Chess game;
  auto anchor = chessbench_anchor(game, {policy.string(), value.string()}, 1000);
  std::mt19937_64 rng(0);
  auto [obs, target, z, pw, vw] = anchor(rng, 9);
  CHECK(obs.shape() == mx::Shape({9, 8, 8, 20}));
  CHECK(target.shape() == mx::Shape({9, 4672}));
  // 5 move records (one-hot, policy only) then 4 value records (value only).
  CHECK_ARRAY_EQ(pw, mx::array({1.f, 1.f, 1.f, 1.f, 1.f, 0.f, 0.f, 0.f, 0.f}));
  CHECK_ARRAY_EQ(vw, mx::array({0.f, 0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, 1.f}));
  // Value records carry action 0 with weight 0, as in Python.
  CHECK_ARRAY_EQ(mx::sum(target, -1), mx::ones({9}));
}

TEST(pretrain_runs_and_logs_held_out_metrics) {
  if (!test::metal_available()) SKIP("chess rules need Metal");
  auto policy = chessbench("test-policy.npz"), value = chessbench("test-value.npz");
  if (!fs::exists(policy) || !fs::exists(value)) SKIP("ChessBench test data not prepared");
  auto dir = fs::temp_directory_path() / "maz_pretrain";
  fs::remove_all(dir);
  PretrainOptions o;
  o.data = {policy.string(), value.string()};
  o.held_out = o.data;
  o.checkpoint = (dir / "p.safetensors").string();
  o.minutes = 0.05;
  o.channels = 8;
  o.blocks = 1;
  o.batch_size = 64;
  o.eval_every_minutes = 1;
  o.eval_positions = 256;
  pretrain(o);
  std::ifstream log(dir / "p.log.jsonl");
  std::string line, last;
  while (std::getline(log, line)) last = line;
  auto row = Json::parse(last);
  CHECK(row["steps"].integer() > 0);
  CHECK(row["move_accuracy"].number() >= 0 && row["move_accuracy"].number() <= 1);
  CHECK(row.has("value_mse"));
  AlphaZeroNet::from_file(o.checkpoint, {8, 8, 20});
  fs::remove_all(dir);
}
