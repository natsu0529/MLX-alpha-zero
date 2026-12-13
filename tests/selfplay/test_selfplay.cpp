#include <cstdio>
#include <filesystem>

#include "games/connect4/connect4.h"
#include "harness.h"
#include "selfplay/arena.h"
#include "selfplay/replay.h"
#include "selfplay/selfplay.h"

using namespace maz;

namespace {

mx::array host_array(const std::vector<float>& v, mx::Shape shape) {
  return mx::array(v.data(), std::move(shape), mx::float32);
}

}  // namespace

TEST(play_match_matches_oracle) {
  test::Fixture f("selfplay_connect4");
  Connect4 game;
  auto results = play_match(game, random_agent(game, 1), random_agent(game, 2), 32);
  CHECK_ARRAY_EQ(host_array(results, {32}), f.array("match.results"));
}

TEST(play_match_returns_the_final_positions) {
  Connect4 game;
  State end;
  auto results = play_match(game, random_agent(game, 1), random_agent(game, 2), 32, std::nullopt, &end);
  auto same = play_match(game, random_agent(game, 1), random_agent(game, 2), 32);
  CHECK(results == same);
  auto [done, value] = game.terminal(end);
  CHECK(mx::all(done).item<bool>());
  // The value is for the player to move in the final position, so it is never a win.
  CHECK(mx::all(mx::less_equal(value, mx::array(0.0f))).item<bool>());
}

TEST(random_openings_and_evaluate_match_oracle) {
  test::Fixture f("selfplay_connect4");
  Connect4 game;
  auto opening = random_openings(game, 16, 4, 3);
  for (const auto& [key, value] : f.state("opening")) CHECK_ARRAY_EQ(opening.at(key), value);
  auto result = evaluate(game, random_agent(game, 4), random_agent(game, 5), 32, opening);
  std::vector<int32_t> counts{result.wins, result.draws, result.losses};
  CHECK_ARRAY_EQ(mx::array(counts.data(), {3}, mx::int32), f.array("evaluate"));
}

TEST(selfplay_samples_match_oracle) {
  test::Fixture f("selfplay_connect4");
  Connect4 game;
  auto agent = random_agent(game, 6);
  Actor actor = [&](const State& state) {
    auto legal = mx::astype(game.legal_mask(state), mx::float32);
    auto total = mx::maximum(mx::sum(legal, -1, true), mx::array(1.0f));
    return std::make_pair(agent(state), mx::divide(legal, total));
  };
  SelfPlay selfplay(game, 8);
  Samples all;
  for (int i = 0; i < 60; ++i) {
    auto s = selfplay.step(actor);
    all.count += s.count;
    all.obs.insert(all.obs.end(), s.obs.begin(), s.obs.end());
    all.policy.insert(all.policy.end(), s.policy.begin(), s.policy.end());
    all.z.insert(all.z.end(), s.z.begin(), s.z.end());
  }
  CHECK(selfplay.games_finished() == f.array("selfplay.games_finished").item<int32_t>());
  CHECK_ARRAY_EQ(host_array(all.obs, {all.count, 6, 7, 2}), f.array("selfplay.obs"));
  CHECK_ARRAY_EQ(host_array(all.policy, {all.count, 7}), f.array("selfplay.policy"));
  CHECK_ARRAY_EQ(host_array(all.z, {all.count}), f.array("selfplay.z"));
}

TEST(replay_buffer_keeps_newest_and_round_trips) {
  Samples s;
  s.obs_shape = {1, 1, 2};
  s.num_actions = 3;
  for (int i = 0; i < 5; ++i) {
    s.obs.insert(s.obs.end(), {float(i), float(-i)});
    s.policy.insert(s.policy.end(), {float(i), 0.0f, 1.0f});
    s.z.push_back(float(i));
    ++s.count;
  }
  ReplayBuffer buffer(3);
  buffer.add(s);
  CHECK(buffer.size() == 3);
  std::mt19937_64 rng(0);
  auto [obs, policy, z] = buffer.sample(64, rng);
  // Only samples 2, 3, 4 survive.
  CHECK(mx::all(mx::greater_equal(z, mx::array(2.0f))).item<bool>());
  CHECK_ARRAY_EQ(mx::reshape(mx::slice(obs, {0, 0, 0, 0}, {64, 1, 1, 1}), {64}), z);

  auto path = (std::filesystem::temp_directory_path() / "maz_replay_test.safetensors").string();
  buffer.save(path);
  ReplayBuffer loaded(3);
  loaded.load(path);
  std::filesystem::remove(path);
  CHECK(loaded.size() == 3);
  std::mt19937_64 a(1), b(1);
  auto [o1, p1, z1] = buffer.sample(16, a);
  auto [o2, p2, z2] = loaded.sample(16, b);
  CHECK_ARRAY_EQ(o1, o2);
  CHECK_ARRAY_EQ(p1, p2);
  CHECK_ARRAY_EQ(z1, z2);
}

TEST(replay_buffer_applies_symmetries) {
  Connect4 game;
  Samples s;
  s.obs_shape = {6, 7, 2};
  s.num_actions = 7;
  s.count = 1;
  s.obs.assign(84, 0.0f);
  s.obs[0] = 1.0f;  // square (0, 0), plane 0
  s.policy = {1, 0, 0, 0, 0, 0, 0};
  s.z = {1.0f};
  ReplayBuffer buffer(4, game.symmetries());
  buffer.add(s);
  std::mt19937_64 rng(0);
  auto [obs, policy, z] = buffer.sample(64, rng);
  // Mirrored copies have the stone on square (0, 6) and the policy on action 6.
  auto first = mx::slice(obs, {0, 0, 0, 0}, {64, 1, 1, 1});
  auto last = mx::slice(obs, {0, 0, 6, 0}, {64, 1, 7, 1});
  CHECK_ARRAY_EQ(mx::reshape(mx::add(first, last), {64}), mx::ones({64}));
  CHECK_ARRAY_EQ(mx::reshape(last, {64}), mx::reshape(mx::slice(policy, {0, 6}, {64, 7}), {64}));
  auto mirrored = mx::sum(last).item<float>();
  CHECK(mirrored > 10 && mirrored < 54);
}
