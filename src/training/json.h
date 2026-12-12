#pragma once

#include <cstdint>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace maz {

// A small JSON value for logs and counters, written the way Python's `json.dumps` writes
// them (keys in insertion order, floats as shortest round-trip, NaN as NaN).
class Json {
 public:
  enum class Kind { Null, Bool, Int, Double, String, Array, Object };

  Json() = default;
  Json(bool b) : kind_(Kind::Bool), int_(b) {}
  Json(int i) : kind_(Kind::Int), int_(i) {}
  Json(long i) : kind_(Kind::Int), int_(i) {}
  Json(long long i) : kind_(Kind::Int), int_(i) {}
  Json(unsigned long i) : kind_(Kind::Int), int_(static_cast<long long>(i)) {}
  Json(unsigned long long i) : kind_(Kind::Int), int_(static_cast<long long>(i)) {}
  Json(double d) : kind_(Kind::Double), double_(d) {}
  Json(float d) : kind_(Kind::Double), double_(d) {}
  Json(const char* s) : kind_(Kind::String), string_(s) {}
  Json(std::string s) : kind_(Kind::String), string_(std::move(s)) {}

  static Json object(std::initializer_list<std::pair<std::string, Json>> items);
  static Json array(std::vector<Json> items);
  static Json parse(const std::string& text);

  Kind kind() const { return kind_; }
  bool is_null() const { return kind_ == Kind::Null; }
  double number() const;      // Int or Double
  long long integer() const;  // Int, or a whole Double
  const std::string& string() const { return string_; }
  bool boolean() const { return int_ != 0; }
  const std::vector<Json>& items() const { return items_; }

  bool has(const std::string& key) const;
  // Copy of the value at `key`; throws if missing.
  Json operator[](const std::string& key) const;
  void set(const std::string& key, Json value);
  const std::vector<std::pair<std::string, Json>>& members() const { return members_; }

  std::string dump() const;

 private:
  Kind kind_ = Kind::Null;
  long long int_ = 0;
  double double_ = 0;
  std::string string_;
  std::vector<Json> items_;
  std::vector<std::pair<std::string, Json>> members_;
};

}  // namespace maz
