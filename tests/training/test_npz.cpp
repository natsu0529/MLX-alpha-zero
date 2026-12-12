#include <filesystem>

#include "harness.h"
#include "training/npz.h"

using namespace maz;

// fixtures/sample.npz is written by oracle/export_npz.py with np.savez, and the same
// arrays go into fixtures/npz.safetensors.
TEST(npz_reads_numpy_savez) {
  test::Fixture f("npz");
  auto path = std::filesystem::path(MAZ_FIXTURE_DIR) / "sample.npz";
  NpzFile npz(path.string());
  for (const auto& name : {"board", "player", "castling", "halfmove", "value"}) {
    CHECK(npz.has(name));
    auto expected = f.array(name);
    auto got = npz.all(name);
    CHECK(got.dtype() == expected.dtype());
    CHECK_ARRAY_EQ(got, expected);
  }
  auto rows = npz.take("board", {3, 0, 3});
  CHECK(rows.shape() == mx::Shape({3, 64}));
  CHECK_ARRAY_EQ(rows, mx::take(f.array("board"), mx::array({3, 0, 3}), 0));
}

TEST(npz_reads_research_chessbench) {
  auto path = std::filesystem::path(MAZ_RESEARCH_DIR) / "data/chessbench/test-value.npz";
  if (!std::filesystem::exists(path)) SKIP("ChessBench test data not prepared");
  NpzFile npz(path.string());
  CHECK(npz.view("board").shape == mx::Shape({npz.view("player").shape[0], 64}));
  CHECK(npz.view("value").dtype == mx::float32);
  auto values = npz.take("value", {0, 1, 2});
  CHECK(mx::all(mx::less_equal(mx::abs(values), mx::array(1.0f))).item<bool>());
}
