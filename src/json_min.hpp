#pragma once

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace chonk::json {

enum class Type : uint8_t {
    Null,
    Bool,
    Int,
    Float,
    String,
    Array,
    Object
};

struct Value {
    Type type = Type::Null;
    bool b_val = false;
    int64_t i_val = 0;
    double f_val = 0.0;
    std::string s_val;
    std::vector<Value> a_val;
    std::unordered_map<std::string, Value> o_val;

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_int() const { return type == Type::Int; }
    bool is_number() const { return type == Type::Int || type == Type::Float; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    bool as_bool(bool def = false) const {
        return type == Type::Bool ? b_val : def;
    }

    int64_t as_int(int64_t def = 0) const {
        if (type == Type::Int) return i_val;
        if (type == Type::Float) return static_cast<int64_t>(f_val);
        return def;
    }

    double as_double(double def = 0.0) const {
        if (type == Type::Float) return f_val;
        if (type == Type::Int) return static_cast<double>(i_val);
        return def;
    }

    const std::string& as_string() const {
        if (type != Type::String) {
            throw std::runtime_error("json: expected string");
        }
        return s_val;
    }

    std::string as_string_or(const std::string& def) const {
        return type == Type::String ? s_val : def;
    }

    const std::vector<Value>& as_array() const {
        if (type != Type::Array) {
            throw std::runtime_error("json: expected array");
        }
        return a_val;
    }

    const std::unordered_map<std::string, Value>& as_object() const {
        if (type != Type::Object) {
            throw std::runtime_error("json: expected object");
        }
        return o_val;
    }

    bool has(const std::string& key) const {
        return type == Type::Object && o_val.find(key) != o_val.end();
    }

    const Value* get(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        auto it = o_val.find(key);
        return it == o_val.end() ? nullptr : &it->second;
    }

    const Value& at(const std::string& key) const {
        if (type != Type::Object) {
            throw std::runtime_error("json: expected object for key '" + key + "'");
        }
        auto it = o_val.find(key);
        if (it == o_val.end()) {
            throw std::runtime_error("json: missing required key '" + key + "'");
        }
        return it->second;
    }
};

class Parser {
public:
    explicit Parser(std::string_view src) : data_(src.data()), len_(src.size()), pos_(0) {}

    Value parse() {
        skip_ws();
        Value v = parse_value();
        skip_ws();
        return v;
    }

private:
    const char* data_;
    size_t len_;
    size_t pos_;

    void skip_ws() {
        while (pos_ < len_) {
            char c = data_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    char peek() const {
        if (pos_ >= len_) throw std::runtime_error("json: unexpected EOF");
        return data_[pos_];
    }

    char next() {
        if (pos_ >= len_) throw std::runtime_error("json: unexpected EOF");
        return data_[pos_++];
    }

    Value parse_value() {
        skip_ws();
        char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') {
            Value v;
            v.type = Type::String;
            v.s_val = parse_string();
            return v;
        }
        if (c == 't') return parse_literal("true", true);
        if (c == 'f') return parse_literal("false", false);
        if (c == 'n') return parse_null();
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw std::runtime_error(std::string("json: unexpected char '") + c + "' at offset " + std::to_string(pos_));
    }

    Value parse_null() {
        if (pos_ + 4 <= len_ && std::string_view(data_ + pos_, 4) == "null") {
            pos_ += 4;
            return Value{};
        }
        throw std::runtime_error("json: invalid null literal");
    }

    Value parse_literal(const char* lit, bool b) {
        size_t n = b ? 4 : 5;
        if (pos_ + n <= len_ && std::string_view(data_ + pos_, n) == lit) {
            pos_ += n;
            Value v;
            v.type = Type::Bool;
            v.b_val = b;
            return v;
        }
        throw std::runtime_error(std::string("json: invalid literal ") + lit);
    }

    std::string parse_string() {
        if (next() != '"') throw std::runtime_error("json: expected '\"'");
        // Fast path: scan for closing quote without escapes.
        size_t start = pos_;
        while (pos_ < len_) {
            unsigned char c = static_cast<unsigned char>(data_[pos_]);
            if (c == '"') {
                std::string out(data_ + start, pos_ - start);
                ++pos_;
                return out;
            }
            if (c == '\\') break;
            ++pos_;
        }
        // Slow path with escape handling.
        std::string out(data_ + start, pos_ - start);
        while (pos_ < len_) {
            char c = next();
            if (c == '"') return out;
            if (c == '\\') {
                char esc = next();
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > len_) throw std::runtime_error("json: short \\u escape");
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = next();
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(10 + h - 'a');
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(10 + h - 'A');
                            else throw std::runtime_error("json: invalid hex in \\u escape");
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
                        throw std::runtime_error("json: invalid escape sequence");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("json: unterminated string");
    }

    Value parse_number() {
        size_t start = pos_;
        bool is_float = false;
        if (data_[pos_] == '-') ++pos_;
        while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
        if (pos_ < len_ && data_[pos_] == '.') {
            is_float = true;
            ++pos_;
            while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
        }
        if (pos_ < len_ && (data_[pos_] == 'e' || data_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < len_ && (data_[pos_] == '+' || data_[pos_] == '-')) ++pos_;
            while (pos_ < len_ && data_[pos_] >= '0' && data_[pos_] <= '9') ++pos_;
        }
        std::string tmp(data_ + start, pos_ - start);
        Value v;
        if (is_float) {
            v.type = Type::Float;
            v.f_val = std::strtod(tmp.c_str(), nullptr);
        } else {
            v.type = Type::Int;
            v.i_val = std::strtoll(tmp.c_str(), nullptr, 10);
        }
        return v;
    }

    Value parse_array() {
        next(); // '['
        Value v;
        v.type = Type::Array;
        skip_ws();
        if (peek() == ']') {
            ++pos_;
            return v;
        }
        while (true) {
            v.a_val.push_back(parse_value());
            skip_ws();
            char c = next();
            if (c == ']') break;
            if (c != ',') throw std::runtime_error("json: expected ',' or ']' in array");
        }
        return v;
    }

    Value parse_object() {
        next(); // '{'
        Value v;
        v.type = Type::Object;
        skip_ws();
        if (peek() == '}') {
            ++pos_;
            return v;
        }
        while (true) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            if (next() != ':') throw std::runtime_error("json: expected ':' in object");
            v.o_val.emplace(std::move(key), parse_value());
            skip_ws();
            char c = next();
            if (c == '}') break;
            if (c != ',') throw std::runtime_error("json: expected ',' or '}' in object");
        }
        return v;
    }
};

inline Value parse(std::string_view src) {
    Parser p(src);
    return p.parse();
}

} // namespace chonk::json
