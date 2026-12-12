#include <filesystem>

#include "harness.h"
#include "nn/mps_net.h"

using namespace maz;

namespace {

// Largest absolute difference between two arrays.
float max_diff(const mx::array& a, const mx::array& b) {
  return mx::max(mx::abs(mx::subtract(a, b))).item<float>();
}

void check_matches_mlx(AlphaZeroNet& net, const mx::array& obs, bool half, float tolerance) {
  net.eval();
  // The reference is MLX on the CPU: MLX's GPU convolutions round differently.
  mx::array priors = obs, value = obs;
  {
    mx::StreamContext cpu(mx::Device::cpu);
    auto [logits, v] = net(obs);
    priors = mx::softmax(logits, -1);
    value = v;
    mx::eval({priors, value});
  }
  MpsNet mps(net, half);
  auto [mps_priors, mps_value] = mps(obs);
  CHECK(mps_priors.shape() == priors.shape());
  CHECK(mps_value.shape() == value.shape());
  CHECK(max_diff(mps_priors, priors) < tolerance);
  CHECK(max_diff(mps_value, value) < tolerance);
}

}  // namespace

// A random network whose BatchNorm statistics are not the identity.
TEST(mps_net_matches_mlx_eval_mode) {
  if (!test::metal_available() || !MpsNet::is_available()) SKIP("needs Metal");
  mx::random::seed(0);
  AlphaZeroNet net(NetConfig{{6, 7, 2}, 7, 16, 2});
  auto obs = mx::random::uniform({32, 6, 7, 2});
  net.train();
  for (int i = 0; i < 3; ++i) net(obs);  // moves the running statistics
  check_matches_mlx(net, obs, /*half=*/false, 1e-4f);
  check_matches_mlx(net, obs, /*half=*/true, 5e-3f);
}

TEST(mps_net_matches_mlx_on_the_chess_checkpoint) {
  if (!test::metal_available() || !MpsNet::is_available()) SKIP("needs Metal");
  auto path = std::filesystem::path(MAZ_RESEARCH_DIR) / "checkpoints/chess-chessbench.safetensors";
  if (!std::filesystem::exists(path)) SKIP("no chess checkpoint in the research repository");
  auto net = AlphaZeroNet::from_file(path.string(), {8, 8, 20});
  mx::random::seed(1);
  auto obs = mx::astype(mx::less(mx::random::uniform({64, 8, 8, 20}), mx::array(0.1f)), mx::float32);
  check_matches_mlx(net, obs, /*half=*/false, 1e-3f);
  check_matches_mlx(net, obs, /*half=*/true, 5e-2f);
}

TEST(mps_net_update_takes_new_weights) {
  if (!test::metal_available() || !MpsNet::is_available()) SKIP("needs Metal");
  mx::random::seed(0);
  AlphaZeroNet net(NetConfig{{6, 7, 2}, 7, 8, 1});
  net.eval();
  auto obs = mx::random::uniform({4, 6, 7, 2});
  MpsNet mps(net, false);
  auto before = mps(obs).second;
  net.params.insert_or_assign("value_out.bias", mx::array({2.0f}));
  mps.update(net);
  auto after = mps(obs).second;
  CHECK(max_diff(after, net(obs).second) < 1e-3f);
  CHECK(max_diff(after, before) > 0.1f);
}
