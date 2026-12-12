#include <filesystem>
#include <set>
#include <sstream>

#include "harness.h"
#include "nn/network.h"
#include "nn/train.h"

using namespace maz;

namespace {

struct OnDevice {
  mx::Device previous;
  explicit OnDevice(mx::Device device) : previous(mx::default_device()) { mx::set_default_device(device); }
  ~OnDevice() { mx::set_default_device(previous); }
};

// The devices to run on: the CPU, and the GPU when there is one and the fixture has its
// results (the GPU's convolutions round differently, so each device has its own expected
// outputs, under "cpu." / "gpu.").
std::vector<mx::Device> devices(const test::Fixture& f) {
  std::vector<mx::Device> out{mx::Device::cpu};
  if (test::metal_available() && (f.has("gpu.eval.logits") || f.has("gpu.chess.logits")))
    out.push_back(mx::Device::gpu);
  return out;
}

std::string prefix(mx::Device device) { return device == mx::Device::cpu ? "cpu." : "gpu."; }

const std::filesystem::path kResearch = std::filesystem::path(MAZ_FIXTURE_DIR) / ".." / ".." / "mac-alpha-zero";

NetConfig small_config() { return NetConfig{{3, 4, 5}, 7, 8, 2}; }

// The small network with the fixture's weights.
AlphaZeroNet small_net(const test::Fixture& f) {
  AlphaZeroNet net(small_config());
  net.load_weights(f.state("weights"));
  return net;
}

std::optional<mx::array> none() { return std::nullopt; }

mx::array element(const mx::array& a, int i) {
  return mx::squeeze(mx::slice(a, {i}, {i + 1}), 0);
}

template <typename Map>
std::set<std::string> keys(const Map& map) {
  std::set<std::string> out;
  for (const auto& [key, value] : map) out.insert(key);
  return out;
}

void check_params(const Params& actual, const Params& expected, float tol) {
  CHECK(keys(actual) == keys(expected));
  for (const auto& [key, value] : expected) {
    CHECK(actual.at(key).dtype() == value.dtype());
    CHECK_CLOSE(actual.at(key), value, tol);
  }
}

// Only the running statistics of `params`.
Params running_stats(const Params& params) {
  Params out;
  for (const auto& [key, value] : params)
    if (!nn::is_trainable(key)) out.insert_or_assign(key, value);
  return out;
}

class ObsGame : public BatchedGame {
 public:
  int num_actions() const override { return 7; }
  std::array<int, 3> observation_shape() const override { return {3, 4, 5}; }
  State init(int) const override { return {}; }
  mx::array observe(const State& state) const override { return state.at("obs"); }
  mx::array legal_mask(const State&) const override { return mx::array(true); }
  State step(const State& state, const mx::array&) const override { return state; }
  std::pair<mx::array, mx::array> terminal(const State&) const override { return {mx::array(false), mx::array(0.0f)}; }
};

}  // namespace

// mlx.nn initialization with the global key sequence: same weights as Python after seed(0).
TEST(nn_init_matches_python_seed) {
  test::Fixture f("nn");
  OnDevice cpu(mx::Device::cpu);
  mx::random::seed(0);
  AlphaZeroNet net(small_config());
  check_params(net.params, f.state("init"), 0);
  CHECK(net.training());
}

TEST(nn_forward_eval_matches_oracle) {
  test::Fixture f("nn");
  for (auto device : devices(f)) {
    OnDevice on(device);
    auto d = prefix(device);
    auto net = small_net(f);
    net.eval();
    auto obs = f.array("obs");
    auto [logits, value] = net(obs);
    CHECK_CLOSE(logits, f.array(d + "eval.logits"), 1e-5);
    CHECK_CLOSE(value, f.array(d + "eval.value"), 1e-5);
    check_params(net.params, f.state("weights"), 0);  // eval mode leaves the statistics alone

    ObsGame game;
    auto [priors, values] = network_evaluator(game, net)(State{{"obs", obs}});
    CHECK_CLOSE(priors, f.array(d + "eval.priors"), 1e-5);
    CHECK_CLOSE(values, f.array(d + "eval.values"), 1e-5);
    CHECK_CLOSE(loss_fn(net, obs, f.array("policy"), f.array("z")), f.array(d + "eval.loss"), 1e-5);
  }
}

TEST(nn_forward_train_updates_running_stats) {
  test::Fixture f("nn");
  for (auto device : devices(f)) {
    OnDevice on(device);
    auto d = prefix(device);
    auto net = small_net(f);
    auto [logits, value] = net(f.array("obs"));
    CHECK_CLOSE(logits, f.array(d + "train.logits"), 1e-5);
    CHECK_CLOSE(value, f.array(d + "train.value"), 1e-5);
    check_params(running_stats(net.params), f.state(d + "train.stats"), 1e-5);
  }
}

TEST(nn_loss_and_grad_match_oracle) {
  test::Fixture f("nn");
  for (auto device : devices(f)) {
    OnDevice on(device);
    auto d = prefix(device);
    for (bool weighted : {false, true}) {
      std::string name = weighted ? "grad_weighted" : "grad";
      auto net = small_net(f);
      auto pw = weighted ? std::optional(f.array("policy_weight")) : none();
      auto vw = weighted ? std::optional(f.array("value_weight")) : none();
      auto [loss, grads] = loss_and_grad(net, f.array("obs"), f.array("policy"), f.array("z"), pw, vw);
      CHECK_CLOSE(loss, f.array(d + name + ".loss"), 1e-5);
      check_params(grads, f.state(d + name + ".grads"), 1e-5);
      check_params(running_stats(net.params), f.state(d + name + ".stats"), 1e-5);
    }
  }
}

// AdamW train steps (CPU, like the fixture), with a learning-rate change and weighted batches.
TEST(nn_adamw_train_steps_match_oracle) {
  test::Fixture f("nn");
  OnDevice cpu(mx::Device::cpu);
  for (std::string name : {"adamw", "adamw_bc"}) {
    bool bc = name == "adamw_bc";
    auto net = small_net(f);
    AdamW optimizer = bc ? AdamW(0.01, 1e-4, {0.8, 0.99}, 1e-8, true) : AdamW(0.01, 1e-4);
    optimizer.init(net);
    auto losses = f.array(name + ".losses");
    for (int step = 0; step < 5; ++step) {
      auto batch = f.state(name + ".batch." + std::to_string(step));
      if (step == 3) optimizer.set_learning_rate(0.004);
      bool weighted = step % 2 == 1;
      float loss = train_step(net, optimizer, batch.at("obs"), batch.at("policy"), batch.at("z"),
                              weighted ? std::optional(batch.at("policy_weight")) : none(),
                              weighted ? std::optional(batch.at("value_weight")) : none());
      CHECK_CLOSE(mx::array(loss), element(losses, step), 1e-5);
    }
    check_params(net.params, f.state(name + ".after"), 1e-5);
    check_params(optimizer.state, f.state(name + ".state"), 1e-5);
    CHECK(optimizer.step() == 5);
  }
}

// The research repository's checkpoints (embedded in the fixture) give the same outputs.
TEST(nn_checkpoints_forward_match_oracle) {
  test::Fixture f("nn_checkpoints");
  struct Case {
    std::string name;
    std::array<int, 3> shape;
    int actions;
  };
  for (const auto& c : {Case{"chess", {8, 8, 20}, 4672}, Case{"othello", {8, 8, 2}, 65}}) {
    auto weights = f.state(c.name + ".weights");
    auto config = AlphaZeroNet::infer_config(weights, c.shape);
    CHECK(config.channels == std::stoi(f.meta(c.name + ".channels")));
    CHECK(config.blocks == std::stoi(f.meta(c.name + ".blocks")));
    CHECK(config.num_actions == c.actions);
    for (auto device : devices(f)) {
      OnDevice on(device);
      auto d = prefix(device);
      AlphaZeroNet net(config);
      net.load_weights(weights);
      net.eval();
      auto [logits, value] = net(f.array(c.name + ".obs"));
      CHECK_CLOSE(logits, f.array(d + c.name + ".logits"), 1e-5);
      CHECK_CLOSE(value, f.array(d + c.name + ".value"), 1e-5);
    }
  }
}

// Loading the checkpoint files themselves (as `net.save_weights` wrote them).
TEST(nn_loads_research_checkpoint_files) {
  test::Fixture f("nn_checkpoints");
  for (auto [name, shape] : {std::pair{std::string("chess"), std::array<int, 3>{8, 8, 20}},
                             std::pair{std::string("othello"), std::array<int, 3>{8, 8, 2}}}) {
    auto path = kResearch / f.meta(name + ".file");
    if (!std::filesystem::exists(path)) SKIP("missing " + path.string());
    auto net = AlphaZeroNet::from_file(path.string(), shape);
    check_params(net.params, f.state(name + ".weights"), 0);
  }
  auto optimizer_path = kResearch / "checkpoints/othello.optimizer.safetensors";
  if (!std::filesystem::exists(optimizer_path)) SKIP("missing " + optimizer_path.string());
  AdamW optimizer(1e-3, 1e-4);
  optimizer.load(optimizer_path.string());
  CHECK(optimizer.state.at("step").dtype() == mx::uint64);
  CHECK(optimizer.state.at("learning_rate").dtype() == mx::float32);
  CHECK(optimizer.step() > 0);
  std::set<std::string> expected;
  std::stringstream list(f.meta("othello.optimizer_keys"));
  for (std::string key; std::getline(list, key, ',');) expected.insert(key);
  CHECK(keys(optimizer.state) == expected);
}

TEST(nn_optimizer_keys_match_runner) {
  test::Fixture f("nn_checkpoints");
  auto net = AlphaZeroNet(AlphaZeroNet::infer_config(f.state("othello.weights"), {8, 8, 2}));
  AdamW optimizer(1e-3, 1e-4);
  optimizer.init(net);
  std::set<std::string> expected;
  std::stringstream list(f.meta("othello.optimizer_keys"));
  for (std::string key; std::getline(list, key, ',');) expected.insert(key);
  CHECK(keys(optimizer.state) == expected);
}

// C++-saved weights and optimizer state have Python's keys, shapes and dtypes and load back.
TEST(nn_weight_and_optimizer_files_round_trip) {
  test::Fixture f("nn");
  auto dir = std::filesystem::temp_directory_path() / "maz_test_nn";
  std::filesystem::create_directories(dir);
  auto net = small_net(f);
  AdamW optimizer(0.01, 1e-4);
  optimizer.init(net);
  train_step(net, optimizer, f.array("obs"), f.array("policy"), f.array("z"));

  auto weights_path = (dir / "net.safetensors").string();
  net.save_weights(weights_path);
  auto saved = nn::load_params(weights_path);
  auto python = f.state("weights");
  CHECK(keys(saved) == keys(python));
  for (const auto& [key, value] : python) {
    CHECK(saved.at(key).shape() == value.shape());
    CHECK(saved.at(key).dtype() == value.dtype());
  }
  auto loaded = AlphaZeroNet::from_file(weights_path, {3, 4, 5});
  CHECK(loaded.config().channels == 8 && loaded.config().blocks == 2 && loaded.config().num_actions == 7);
  check_params(loaded.params, net.params, 0);

  auto optimizer_path = (dir / "net.optimizer.safetensors").string();
  optimizer.save(optimizer_path);
  AdamW resumed(1.0, 1e-4);
  resumed.load(optimizer_path);
  CHECK(keys(resumed.state) == keys(f.state("adamw.state")));
  check_params(resumed.state, optimizer.state, 0);
  CHECK(resumed.step() == 1);
  CHECK(std::abs(resumed.learning_rate() - 0.01) < 1e-9);
  std::filesystem::remove_all(dir);
}

TEST(nn_strict_load_rejects_mismatched_weights) {
  test::Fixture f("nn");
  AlphaZeroNet net(small_config());
  auto weights = f.state("weights");
  auto missing = weights;
  missing.erase("stem.weight");
  bool threw = false;
  try {
    net.load_weights(missing);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
  net.load_weights(missing, /*strict=*/false);
  auto extra = weights;
  extra.insert_or_assign("extra.weight", mx::zeros({1}));
  threw = false;
  try {
    net.load_weights(extra);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
  threw = false;
  try {
    AlphaZeroNet::infer_config(weights, {8, 8, 5});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
}
