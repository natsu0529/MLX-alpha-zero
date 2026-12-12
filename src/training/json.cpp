#include "training/json.h"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace maz {

Json Json::object(std::initializer_list<std::pair<std::string, Json>> items) {
  Json j;
  j.kind_ = Kind::Object;
  for (const auto& item : items) j.set(item.first, item.second);
  return j;
}

Json Json::array(std::vector<Json> items) {
  Json j;
  j.kind_ = Kind::Array;
  j.items_ = std::move(items);
  return j;
}

double Json::number() const {
  if (kind_ == Kind::Int) return static_cast<double>(int_);
  if (kind_ == Kind::Double) return double_;
  throw std::runtime_error("JSON value is not a number");
}

long long Json::integer() const {
  if (kind_ == Kind::Int) return int_;
  if (kind_ == Kind::Double && std::floor(double_) == double_) return static_cast<long long>(double_);
  throw std::runtime_error("JSON value is not an integer");
}

bool Json::has(const std::string& key) const {
  for (const auto& [k, v] : members_)
    if (k == key) return true;
  return false;
}

Json Json::operator[](const std::string& key) const {
  for (const auto& [k, v] : members_)
    if (k == key) return v;
  throw std::runtime_error("JSON object has no key " + key);
}

void Json::set(const std::string& key, Json value) {
  if (kind_ == Kind::Null) kind_ = Kind::Object;
  for (auto& [k, v] : members_)
    if (k == key) {
      v = std::move(value);
      return;
    }
  members_.emplace_back(key, std::move(value));
}

namespace {

std::string quote(const std::string& s) {
  std::string out = "\"";
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\t': out += "\\t"; break;
      case '\r': out += "\\r"; break;
      default:
        if (c < 0x20) {
          char buffer[8];
          std::snprintf(buffer, sizeof buffer, "\\u%04x", c);
          out += buffer;
        } else {
          out += static_cast<char>(c);
        }
    }
  }
  return out + "\"";
}

std::string format_double(double d) {
  if (std::isnan(d)) return "NaN";
  if (std::isinf(d)) return d > 0 ? "Infinity" : "-Infinity";
  char buffer[64];
  auto [end, ec] = std::to_chars(buffer, buffer + sizeof buffer, d);
  std::string s(buffer, end);
  if (s.find_first_of(".en") == std::string::npos) s += ".0";
  return s;
}

struct Parser {
  const std::string& text;
  size_t pos = 0;

  void skip() {
    while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
  }
  bool consume(const char* word) {
    size_t n = std::char_traits<char>::length(word);
    if (text.compare(pos, n, word) == 0) {
      pos += n;
      return true;
    }
    return false;
  }
  [[noreturn]] void fail() { throw std::runtime_error("invalid JSON at offset " + std::to_string(pos)); }

  std::string parse_string() {
    if (text[pos] != '"') fail();
    ++pos;
    std::string out;
    while (pos < text.size() && text[pos] != '"') {
      char c = text[pos++];
      if (c != '\\') {
        out += c;
        continue;
      }
      char e = text[pos++];
      switch (e) {
        case 'n': out += '\n'; break;
        case 't': out += '\t'; break;
        case 'r': out += '\r'; break;
        case 'u': out += static_cast<char>(std::stoi(text.substr(pos, 4), nullptr, 16)); pos += 4; break;
        default: out += e;
      }
    }
    if (pos >= text.size()) fail();
    ++pos;
    return out;
  }

  Json parse_value() {
    skip();
    if (pos >= text.size()) fail();
    char c = text[pos];
    if (c == '{') {
      ++pos;
      Json obj = Json::object({});
      skip();
      if (text[pos] == '}') {
        ++pos;
        return obj;
      }
      while (true) {
        skip();
        std::string key = parse_string();
        skip();
        if (text[pos++] != ':') fail();
        obj.set(key, parse_value());
        skip();
        if (text[pos] == ',') {
          ++pos;
          continue;
        }
        if (text[pos++] != '}') fail();
        return obj;
      }
    }
    if (c == '[') {
      ++pos;
      std::vector<Json> items;
      skip();
      if (text[pos] == ']') {
        ++pos;
        return Json::array(items);
      }
      while (true) {
        items.push_back(parse_value());
        skip();
        if (text[pos] == ',') {
          ++pos;
          continue;
        }
        if (text[pos++] != ']') fail();
        return Json::array(items);
      }
    }
    if (c == '"') return Json(parse_string());
    if (consume("true")) return Json(true);
    if (consume("false")) return Json(false);
    if (consume("null")) return Json();
    if (consume("NaN")) return Json(std::nan(""));
    if (consume("Infinity")) return Json(INFINITY);
    if (consume("-Infinity")) return Json(-INFINITY);
    size_t start = pos;
    bool is_double = false;
    while (pos < text.size() && std::string("+-0123456789.eE").find(text[pos]) != std::string::npos) {
      if (text[pos] == '.' || text[pos] == 'e' || text[pos] == 'E') is_double = true;
      ++pos;
    }
    if (start == pos) fail();
    std::string number = text.substr(start, pos - start);
    if (is_double) return Json(std::stod(number));
    return Json(std::stoll(number));
  }
};

}  // namespace

Json Json::parse(const std::string& text) {
  Parser parser{text};
  Json value = parser.parse_value();
  parser.skip();
  if (parser.pos != text.size()) parser.fail();
  return value;
}

std::string Json::dump() const {
  switch (kind_) {
    case Kind::Null: return "null";
    case Kind::Bool: return int_ ? "true" : "false";
    case Kind::Int: return std::to_string(int_);
    case Kind::Double: return format_double(double_);
    case Kind::String: return quote(string_);
    case Kind::Array: {
      std::string out = "[";
      for (size_t i = 0; i < items_.size(); ++i) out += (i ? ", " : "") + items_[i].dump();
      return out + "]";
    }
    case Kind::Object: {
      std::string out = "{";
      for (size_t i = 0; i < members_.size(); ++i)
        out += (i ? ", " : "") + quote(members_[i].first) + ": " + members_[i].second.dump();
      return out + "}";
    }
  }
  return "null";
}

}  // namespace maz
