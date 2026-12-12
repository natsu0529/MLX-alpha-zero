#include "harness.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <sstream>

namespace maz::test {

std::vector<Case>& registry() {
  static std::vector<Case> cases;
  return cases;
}

std::string where(const char* file, int line) {
  return std::filesystem::path(file).filename().string() + ":" + std::to_string(line) + ": ";
}

std::string describe(const mx::array& a) {
  std::ostringstream out;
  out << a;
  std::string text = out.str();
  if (text.size() > 600) text = text.substr(0, 600) + " ...";
  return text;
}

Fixture::Fixture(const std::string& name) : name_(name) {
  auto path = std::filesystem::path(MAZ_FIXTURE_DIR) / (name + ".safetensors");
  if (!std::filesystem::exists(path)) throw Skip("missing fixture " + path.string() + " (run make fixtures)");
  auto [arrays, metadata] = mx::load_safetensors(path.string());
  arrays_ = std::move(arrays);
  metadata_ = std::move(metadata);
}

mx::array Fixture::array(const std::string& key) const {
  auto it = arrays_.find(key);
  if (it == arrays_.end()) throw Failure("fixture " + name_ + " has no array " + key);
  return it->second;
}

bool Fixture::has(const std::string& key) const { return arrays_.count(key) > 0; }

std::string Fixture::meta(const std::string& key) const {
  auto it = metadata_.find(key);
  if (it == metadata_.end()) throw Failure("fixture " + name_ + " has no metadata " + key);
  return it->second;
}

State Fixture::state(const std::string& prefix) const {
  State state;
  std::string start = prefix + ".";
  for (const auto& [key, value] : arrays_)
    if (key.rfind(start, 0) == 0) state.insert_or_assign(key.substr(start.size()), value);
  if (state.empty()) throw Failure("fixture " + name_ + " has no state " + prefix);
  return state;
}

bool metal_available() { return mx::metal::is_available(); }

}  // namespace maz::test

int main(int argc, char** argv) {
  using namespace maz::test;
  std::string filter = argc > 1 ? argv[1] : "";
  // Hosted CI runners may have no Metal GPU: run on the CPU there.
  if (!metal_available()) maz::mx::set_default_device(maz::mx::Device::cpu);
  int passed = 0, failed = 0, skipped = 0;
  for (const auto& test : registry()) {
    if (!filter.empty() && std::string(test.name).find(filter) == std::string::npos) continue;
    auto start = std::chrono::steady_clock::now();
    try {
      test.fn();
      double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      std::printf("PASS %s (%.2fs)\n", test.name, s);
      ++passed;
    } catch (const Skip& skip) {
      std::printf("SKIP %s: %s\n", test.name, skip.what());
      ++skipped;
    } catch (const std::exception& error) {
      std::printf("FAIL %s: %s\n", test.name, error.what());
      ++failed;
    }
  }
  std::printf("%d passed, %d failed, %d skipped\n", passed, failed, skipped);
  return failed == 0 ? 0 : 1;
}
