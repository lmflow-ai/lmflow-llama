#pragma once

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace lmflow_llama {
namespace json_util {

inline std::string EscapeJson(const std::string& input) {
  std::string out;
  out.reserve(input.size() + 8);
  for (unsigned char c : input) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

inline size_t SkipWs(const std::string& s, size_t pos) {
  while (pos < s.size() &&
         std::isspace(static_cast<unsigned char>(s[pos])) != 0) {
    ++pos;
  }
  return pos;
}

inline bool ParseJsonString(const std::string& s, size_t& pos,
                            std::string& out) {
  pos = SkipWs(s, pos);
  if (pos >= s.size() || s[pos] != '"') return false;
  ++pos;
  out.clear();
  while (pos < s.size()) {
    char c = s[pos++];
    if (c == '"') return true;
    if (c == '\\') {
      if (pos >= s.size()) return false;
      char esc = s[pos++];
      switch (esc) {
        case '"':
          out.push_back('"');
          break;
        case '\\':
          out.push_back('\\');
          break;
        case '/':
          out.push_back('/');
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'u': {
          if (pos + 4 > s.size()) return false;
          unsigned cp = 0;
          for (int i = 0; i < 4; ++i) {
            char h = s[pos++];
            cp <<= 4;
            if (h >= '0' && h <= '9') {
              cp |= static_cast<unsigned>(h - '0');
            } else if (h >= 'a' && h <= 'f') {
              cp |= static_cast<unsigned>(h - 'a' + 10);
            } else if (h >= 'A' && h <= 'F') {
              cp |= static_cast<unsigned>(h - 'A' + 10);
            } else {
              return false;
            }
          }
          if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
          } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
          } else {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
          }
          break;
        }
        default:
          return false;
      }
    } else {
      out.push_back(c);
    }
  }
  return false;
}

inline bool SkipJsonValue(const std::string& s, size_t& pos);

inline bool SkipJsonArray(const std::string& s, size_t& pos) {
  if (pos >= s.size() || s[pos] != '[') return false;
  ++pos;
  pos = SkipWs(s, pos);
  if (pos < s.size() && s[pos] == ']') {
    ++pos;
    return true;
  }
  while (pos < s.size()) {
    if (!SkipJsonValue(s, pos)) return false;
    pos = SkipWs(s, pos);
    if (pos < s.size() && s[pos] == ',') {
      ++pos;
      continue;
    }
    if (pos < s.size() && s[pos] == ']') {
      ++pos;
      return true;
    }
    return false;
  }
  return false;
}

inline bool SkipJsonObject(const std::string& s, size_t& pos) {
  if (pos >= s.size() || s[pos] != '{') return false;
  ++pos;
  pos = SkipWs(s, pos);
  if (pos < s.size() && s[pos] == '}') {
    ++pos;
    return true;
  }
  while (pos < s.size()) {
    std::string k;
    if (!ParseJsonString(s, pos, k)) return false;
    pos = SkipWs(s, pos);
    if (pos >= s.size() || s[pos] != ':') return false;
    ++pos;
    if (!SkipJsonValue(s, pos)) return false;
    pos = SkipWs(s, pos);
    if (pos < s.size() && s[pos] == ',') {
      ++pos;
      continue;
    }
    if (pos < s.size() && s[pos] == '}') {
      ++pos;
      return true;
    }
    return false;
  }
  return false;
}

inline bool SkipJsonValue(const std::string& s, size_t& pos) {
  pos = SkipWs(s, pos);
  if (pos >= s.size()) return false;
  char c = s[pos];
  if (c == '"') {
    std::string tmp;
    return ParseJsonString(s, pos, tmp);
  }
  if (c == '{') return SkipJsonObject(s, pos);
  if (c == '[') return SkipJsonArray(s, pos);
  if (s.compare(pos, 4, "true") == 0) {
    pos += 4;
    return true;
  }
  if (s.compare(pos, 5, "false") == 0) {
    pos += 5;
    return true;
  }
  if (s.compare(pos, 4, "null") == 0) {
    pos += 4;
    return true;
  }
  if (c == '-' || (c >= '0' && c <= '9')) {
    char* end = nullptr;
    (void)std::strtod(s.c_str() + pos, &end);
    if (end == s.c_str() + pos) return false;
    pos = static_cast<size_t>(end - s.c_str());
    return true;
  }
  return false;
}

// Locate the value start offset for a top-level object key.
inline std::optional<size_t> FindTopLevelValue(const std::string& json,
                                               const std::string& target_key) {
  size_t pos = SkipWs(json, 0);
  if (pos >= json.size() || json[pos] != '{') return std::nullopt;
  ++pos;
  pos = SkipWs(json, pos);
  if (pos < json.size() && json[pos] == '}') return std::nullopt;
  while (pos < json.size()) {
    std::string key;
    if (!ParseJsonString(json, pos, key)) return std::nullopt;
    pos = SkipWs(json, pos);
    if (pos >= json.size() || json[pos] != ':') return std::nullopt;
    ++pos;
    pos = SkipWs(json, pos);
    if (key == target_key) return pos;
    if (!SkipJsonValue(json, pos)) return std::nullopt;
    pos = SkipWs(json, pos);
    if (pos < json.size() && json[pos] == ',') {
      ++pos;
      continue;
    }
    break;
  }
  return std::nullopt;
}

inline std::optional<std::string> GetString(const std::string& json,
                                            const std::string& key) {
  auto pos = FindTopLevelValue(json, key);
  if (!pos) return std::nullopt;
  size_t p = *pos;
  std::string out;
  if (!ParseJsonString(json, p, out)) return std::nullopt;
  return out;
}

inline std::optional<int64_t> GetInt(const std::string& json,
                                     const std::string& key) {
  auto pos = FindTopLevelValue(json, key);
  if (!pos) return std::nullopt;
  size_t p = *pos;
  if (p >= json.size()) return std::nullopt;
  char* end = nullptr;
  long long v = std::strtoll(json.c_str() + p, &end, 10);
  if (end == json.c_str() + p) return std::nullopt;
  return static_cast<int64_t>(v);
}

inline std::optional<double> GetDouble(const std::string& json,
                                       const std::string& key) {
  auto pos = FindTopLevelValue(json, key);
  if (!pos) return std::nullopt;
  size_t p = *pos;
  if (p >= json.size()) return std::nullopt;
  char* end = nullptr;
  double v = std::strtod(json.c_str() + p, &end);
  if (end == json.c_str() + p) return std::nullopt;
  return v;
}

inline std::optional<bool> GetBool(const std::string& json,
                                   const std::string& key) {
  auto pos = FindTopLevelValue(json, key);
  if (!pos) return std::nullopt;
  size_t p = *pos;
  if (json.compare(p, 4, "true") == 0) return true;
  if (json.compare(p, 5, "false") == 0) return false;
  return std::nullopt;
}

inline std::optional<std::vector<std::string>> GetStringArray(
    const std::string& json, const std::string& key) {
  auto pos = FindTopLevelValue(json, key);
  if (!pos) return std::nullopt;
  size_t p = *pos;
  if (p >= json.size() || json[p] != '[') return std::nullopt;
  ++p;
  p = SkipWs(json, p);
  std::vector<std::string> out;
  if (p < json.size() && json[p] == ']') return out;
  while (p < json.size()) {
    std::string item;
    if (!ParseJsonString(json, p, item)) return std::nullopt;
    out.push_back(std::move(item));
    p = SkipWs(json, p);
    if (p < json.size() && json[p] == ',') {
      ++p;
      continue;
    }
    if (p < json.size() && json[p] == ']') return out;
    return std::nullopt;
  }
  return std::nullopt;
}

}  // namespace json_util
}  // namespace lmflow_llama
