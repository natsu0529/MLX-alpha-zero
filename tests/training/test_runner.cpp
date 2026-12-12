#include <filesystem>
#include <fstream>
#include <sstream>

#include "games/connect4/connect4.h"
#include "harness.h"
#include "nn/network.h"
#include "training/json.h"
#include "training/runner.h"

using namespace maz;
namespace fs = std::filesystem;

namespace {

RunOptions tiny(const fs::path& dir) {
  RunOptions o;
  o.minutes = 0.02;
  o.games = 8;
  o.simulations = 4;
  o.channels = 8;
  o.blocks = 1;
  o.steps_per_iteration = 4;
  o.train_steps = 2;
  o.batch_size = 16;
  o.buffer = 1000;
  o.eval_every = 2;
  o.eval_games = 4;
  o.rollout_simulations = 4;
  o.checkpoint = (dir / "c4.safetensors").string();
  // These runs last a fraction of a second; the MPSGraph gradient graph takes seconds to
  // compile on a busy machine, which left a run without a single iteration once.
  o.gradients = "mlx";
  return o;
}

fs::path fresh_dir(const std::string& name) {
  auto dir = fs::temp_directory_path() / ("maz_" + name);
  fs::remove_all(dir);
  fs::create_directories(dir);
  return dir;
}

std::vector<Json> log_lines(const fs::path& path) {
  std::ifstream in(path);
  std::vector<Json> lines;
  std::string line;
  while (std::getline(in, line)) lines.push_back(Json::parse(line));
  return lines;
}

}  // namespace

TEST(json_round_trips_python_style) {
  auto j = Json::object({{"a", 1}, {"b", 0.5}, {"c", 0.0}, {"d", Json()}, {"e", "x\"y"},
                         {"f", Json::object({{"g", true}})}, {"h", std::nan("")}});
  CHECK(j.dump() ==
        "{\"a\": 1, \"b\": 0.5, \"c\": 0.0, \"d\": null, \"e\": \"x\\\"y\", \"f\": {\"g\": true}, \"h\": NaN}");
  auto back = Json::parse(j.dump());
  CHECK(back.dump() == j.dump());
  CHECK(Json::parse("{\"x\": [1, 2.5, \"s\"]}")["x"].items().size() == 3);
}

TEST(runner_trains_saves_and_resumes) {
  auto dir = fresh_dir("runner");
  Connect4 game;
  auto options = tiny(dir);
  run(game, options);
  for (auto suffix : {".safetensors", ".optimizer.safetensors", ".buffer.safetensors", ".json", ".log.jsonl"})
    CHECK(fs::exists(dir / (std::string("c4") + suffix)));
  auto first = log_lines(dir / "c4.log.jsonl");
  CHECK(first.size() >= 2);
  CHECK(first[0]["scores"].members().size() == 4);  // policy/search vs random/rollout
  std::ifstream counters_file(dir / "c4.json");
  std::stringstream text;
  text << counters_file.rdbuf();
  auto counters = Json::parse(text.str());
  CHECK(counters["iteration"].integer() >= 2);
  CHECK(counters["games"].integer() > 0);

  // A new run without --resume must not overwrite the old one.
  bool refused = false;
  try {
    run(game, options);
  } catch (const std::runtime_error&) {
    refused = true;
  }
  CHECK(refused);

  options.resume = true;
  options.minutes = 0.01;
  run(game, options);
  auto second = log_lines(dir / "c4.log.jsonl");
  CHECK(second.size() > first.size());
  CHECK(second.back()["iteration"].integer() > first.back()["iteration"].integer());
  // The saved weights load into a fresh network.
  AlphaZeroNet::from_file((dir / "c4.safetensors").string(), game.observation_shape());
  fs::remove_all(dir);
}

TEST(runner_mixes_in_anchor_samples) {
  auto dir = fresh_dir("anchor");
  Connect4 game;
  auto options = tiny(dir);
  options.anchor_fraction = 0.25;
  options.gradients = "auto";  // the MPSGraph path where Metal is available
  std::vector<int> sizes;
  Anchor anchor = [&](std::mt19937_64&, int n) {
    sizes.push_back(n);
    return std::make_tuple(mx::zeros({n, 6, 7, 2}), mx::full({n, 7}, 1.0f / 7), mx::zeros({n}),
                           mx::ones({n}), mx::zeros({n}));
  };
  run(game, options, Opponents{{"random", {random_agent(game, 1), std::nullopt}}}, anchor);
  CHECK(!sizes.empty());
  for (int n : sizes) CHECK(n == 4);

  bool refused = false;
  try {
    auto again = tiny(fresh_dir("anchor2"));
    again.anchor_fraction = 0.5;
    run(game, again);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  CHECK(refused);
  fs::remove_all(dir);
}
