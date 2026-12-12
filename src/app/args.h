#pragma once

#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace maz::app {

struct UsageError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Command-line options in the research scripts' style: `--name value`, `--name v1 v2 ...`
// for lists, `--flag`, `--no-flag`, and positionals. Every option must be read through a
// getter; `finish()` rejects any that were not.
class Args {
 public:
  Args(int argc, char** argv, int first) {
    for (int i = first; i < argc; ++i) {
      std::string a = argv[i];
      if (a.rfind("--", 0) == 0 && a.size() > 2) {
        std::string name = a.substr(2);
        auto eq = name.find('=');
        std::vector<std::string> values;
        if (eq != std::string::npos) {
          values.push_back(name.substr(eq + 1));
          name = name.substr(0, eq);
        } else {
          while (i + 1 < argc && !is_option(argv[i + 1])) values.push_back(argv[++i]);
        }
        options_[name] = values;
      } else {
        positionals_.push_back(a);
      }
    }
  }

  const std::vector<std::string>& positionals() const { return positionals_; }

  bool flag(const std::string& name, bool fallback = false) {
    if (take(name)) {
      if (!options_[name].empty()) throw UsageError("--" + name + " takes no value");
      return true;
    }
    if (take("no-" + name)) return false;
    return fallback;
  }
  std::string str(const std::string& name, const std::string& fallback) {
    auto v = values(name);
    return v ? one(name, *v) : fallback;
  }
  std::optional<std::string> maybe_str(const std::string& name) {
    auto v = values(name);
    return v ? std::optional(one(name, *v)) : std::nullopt;
  }
  long integer(const std::string& name, long fallback) {
    auto v = values(name);
    return v ? parse<long>(name, one(name, *v)) : fallback;
  }
  std::optional<long> maybe_integer(const std::string& name) {
    auto v = values(name);
    return v ? std::optional(parse<long>(name, one(name, *v))) : std::nullopt;
  }
  double real(const std::string& name, double fallback) {
    auto v = values(name);
    return v ? parse<double>(name, one(name, *v)) : fallback;
  }
  std::optional<double> maybe_real(const std::string& name) {
    auto v = values(name);
    return v ? std::optional(parse<double>(name, one(name, *v))) : std::nullopt;
  }
  std::vector<long> integers(const std::string& name, std::vector<long> fallback) {
    auto v = values(name);
    if (!v) return fallback;
    std::vector<long> out;
    for (const auto& s : *v) out.push_back(parse<long>(name, s));
    return out;
  }
  std::vector<std::string> strings(const std::string& name, std::vector<std::string> fallback) {
    auto v = values(name);
    return v ? *v : fallback;
  }

  void finish() const {
    for (const auto& [name, v] : options_)
      if (!used_.count(name)) throw UsageError("unknown option --" + name);
  }

 private:
  static bool is_option(const char* s) {
    // "--x" is an option; "-5" or "-0.1" is a value.
    return s[0] == '-' && s[1] == '-' && s[2] != '\0';
  }
  bool take(const std::string& name) {
    if (!options_.count(name)) return false;
    used_.insert(name);
    return true;
  }
  std::optional<std::vector<std::string>> values(const std::string& name) {
    if (!take(name)) return std::nullopt;
    return options_[name];
  }
  static std::string one(const std::string& name, const std::vector<std::string>& v) {
    if (v.size() != 1) throw UsageError("--" + name + " takes one value");
    return v[0];
  }
  template <typename T>
  static T parse(const std::string& name, const std::string& s) {
    std::istringstream in(s);
    T value;
    if (!(in >> value) || !in.eof()) throw UsageError("--" + name + ": not a number: " + s);
    return value;
  }

  std::map<std::string, std::vector<std::string>> options_;
  std::set<std::string> used_;
  std::vector<std::string> positionals_;
};

}  // namespace maz::app
