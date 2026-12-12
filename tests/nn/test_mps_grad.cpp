#include <cmath>

#include "harness.h"
#include "nn/mps_grad.h"
#include "nn/train.h"

using namespace maz;

namespace {

// Largest |a - b| over the largest |b|.
float relative_diff(const mx::array& a, const mx::array& b) {
  float scale = mx::max(mx::abs(b)).item<float>();
  return mx::max(mx::abs(mx::subtract(a, b))).item<float>() / std::max(scale, 1e-12f);
}

void check_against_mlx(bool half, float tolerance) {
  mx::random::seed(0);
  NetConfig config{{6, 7, 2}, 7, 16, 2};
  AlphaZeroNet reference(config), net(config);
  net.params = reference.params;
  reference.train();
  net.train();
  int batch = 64;
  auto obs = mx::random::uniform({batch, 6, 7, 2});
  auto policy = mx::softmax(mx::random::normal({batch, 7}), -1);
  auto z = mx::subtract(mx::multiply(mx::random::uniform({batch}), mx::array(2.0f)), mx::array(1.0f));
  auto policy_weight = mx::astype(mx::less(mx::random::uniform({batch}), mx::array(0.7f)), mx::float32);
  auto value_weight = mx::astype(mx::less(mx::random::uniform({batch}), mx::array(0.6f)), mx::float32);
  MpsGrad grad(config, half);  // built once: its first call compiles for seconds
  for (bool weighted : {false, true}) {
    std::optional<mx::array> pw, vw;
    if (weighted) {
      pw = policy_weight;
      vw = value_weight;
    }
    // The reference runs on the CPU: MLX's GPU convolutions round differently.
    mx::array expected_loss = mx::array(0.0f);
    Params expected;
    {
      mx::StreamContext cpu(mx::Device::cpu);
      std::tie(expected_loss, expected) = loss_and_grad(reference, obs, policy, z, pw, vw);
      std::vector<mx::array> all{expected_loss};
      for (auto& [k, v] : expected) all.push_back(v);
      for (auto& [k, v] : reference.params) all.push_back(v);
      mx::eval(all);
    }
    auto [loss, grads] = grad(net, obs, policy, z, pw, vw);
    CHECK_CLOSE(loss, expected_loss, tolerance);
    CHECK(grads.size() == expected.size());
    // Float16 sums lose digits where terms cancel (a bias gradient is a sum over every
    // position), so single entries can be far off; the direction of the whole gradient
    // is what training needs.
    double dot = 0, norm_a = 0, norm_b = 0;
    for (const auto& [name, value] : expected) {
      CHECK(grads.count(name) == 1);
      CHECK(grads.at(name).shape() == value.shape());
      if (!half) CHECK(relative_diff(grads.at(name), value) < tolerance);
      dot += mx::sum(mx::multiply(grads.at(name), value)).item<float>();
      norm_a += mx::sum(mx::square(grads.at(name))).item<float>();
      norm_b += mx::sum(mx::square(value)).item<float>();
    }
    CHECK(dot / std::sqrt(norm_a * norm_b) > (half ? 0.99 : 0.9999));
    for (const auto& [name, value] : reference.params)
      if (name.find("running_") != std::string::npos) CHECK(relative_diff(net.params.at(name), value) < tolerance);
  }
}

}  // namespace

TEST(mps_grad_matches_mlx_in_float32) {
  if (!test::metal_available()) SKIP("needs Metal");
  check_against_mlx(false, 2e-3f);
}

TEST(mps_grad_matches_mlx_in_float16) {
  if (!test::metal_available()) SKIP("needs Metal");
  check_against_mlx(true, 5e-2f);
}
