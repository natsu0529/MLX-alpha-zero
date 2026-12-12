#pragma once

// A minimal test harness, so the build needs nothing beyond MLX.
//
//   TEST(name) { CHECK(cond); CHECK_ARRAY_EQ(a, b); CHECK_CLOSE(a, b, tol); }
//   SKIP("reason") marks a test skipped (e.g. no Metal, no fixture, no engine binary).
//
// Each test executable runs every test, or those whose name contains argv[1].

#include <stdexcept>
#include <string>
#include <vector>

#include <mlx/mlx.h>

#include "core/game.h"

namespace maz::test {

struct Case {
  const char* name;
  void (*fn)();
};
std::vector<Case>& registry();
struct Register {
  Register(const char* name, void (*fn)()) { registry().push_back({name, fn}); }
};
struct Failure : std::runtime_error {
  using std::runtime_error::runtime_error;
};
struct Skip : std::runtime_error {
  using std::runtime_error::runtime_error;
};

std::string where(const char* file, int line);
std::string describe(const mx::array& a);

// A fixture written by `oracle/*.py` into fixtures/<name>.safetensors: arrays plus
// string metadata. Missing fixtures skip the test (run `make fixtures`).
class Fixture {
 public:
  explicit Fixture(const std::string& name);
  mx::array array(const std::string& key) const;
  bool has(const std::string& key) const;
  std::string meta(const std::string& key) const;
  // Arrays whose names start with `prefix + "."`, with the prefix removed.
  State state(const std::string& prefix) const;

 private:
  std::string name_;
  std::unordered_map<std::string, mx::array> arrays_;
  std::unordered_map<std::string, std::string> metadata_;
};

bool metal_available();

}  // namespace maz::test

#define MAZ_CONCAT_(a, b) a##b
#define MAZ_CONCAT(a, b) MAZ_CONCAT_(a, b)

#define TEST(name)                                                             \
  static void name();                                                          \
  static ::maz::test::Register MAZ_CONCAT(name, _registration)(#name, name);   \
  static void name()

#define CHECK(cond)                                                                   \
  do {                                                                                \
    if (!(cond))                                                                      \
      throw ::maz::test::Failure(::maz::test::where(__FILE__, __LINE__) + "CHECK(" #cond \
                                 ") failed");                                         \
  } while (0)

// Same shape and the same values (after casting b to a's dtype).
#define CHECK_ARRAY_EQ(a, b)                                                             \
  do {                                                                                   \
    auto _a = (a);                                                                       \
    auto _b = (b);                                                                       \
    if (_a.shape() != _b.shape() ||                                                      \
        !mx::array_equal(_a, mx::astype(_b, _a.dtype())).item<bool>())                   \
      throw ::maz::test::Failure(::maz::test::where(__FILE__, __LINE__) + #a " != " #b \
                                 "\n  " + ::maz::test::describe(_a) + "\n  " +            \
                                 ::maz::test::describe(_b));                             \
  } while (0)

#define CHECK_CLOSE(a, b, tol)                                                           \
  do {                                                                                   \
    auto _a = mx::astype((a), mx::float32);                                              \
    auto _b = mx::astype((b), mx::float32);                                              \
    if (_a.shape() != _b.shape() ||                                                      \
        !mx::allclose(_a, _b, /*rtol=*/(tol), /*atol=*/(tol)).item<bool>())              \
      throw ::maz::test::Failure(::maz::test::where(__FILE__, __LINE__) + #a " !~ " #b \
                                 "\n  " + ::maz::test::describe(_a) + "\n  " +            \
                                 ::maz::test::describe(_b));                             \
  } while (0)

#define SKIP(reason) throw ::maz::test::Skip(reason)
