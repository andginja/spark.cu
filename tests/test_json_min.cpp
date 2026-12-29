#include "../src/json_min.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

namespace {

// Strict RFC 3629 UTF-8 validator: rejects overlong encodings, UTF-16 surrogates
// (U+D800..U+DFFF / CESU-8), truncated sequences, and codepoints > U+10FFFF.
bool is_valid_utf8(std::string_view s) {
    size_t i = 0;
    while (i < s.size()) {
        uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80u) {
            ++i;
        } else if ((b0 & 0xE0u) == 0xC0u) {
            if (i + 1 >= s.size()) return false;
            uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            if ((b1 & 0xC0u) != 0x80u) return false;
            uint32_t cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
            if (cp < 0x80u) return false;
            i += 2;
        } else if ((b0 & 0xF0u) == 0xE0u) {
            if (i + 2 >= s.size()) return false;
            uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
            uint32_t cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
            if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
            i += 3;
        } else if ((b0 & 0xF8u) == 0xF0u) {
            if (i + 3 >= s.size()) return false;
            uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
            uint8_t b3 = static_cast<uint8_t>(s[i + 3]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
                return false;
            }
            uint32_t cp = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) |
                          ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
            if (cp < 0x10000u || cp > 0x10FFFFu) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

std::string parse_str(std::string_view json_literal) {
    auto v = chonk::json::parse(json_literal);
    CHECK(v.is_string());
    const std::string& s = v.as_string();
    CHECK(is_valid_utf8(s));
    return s;
}

bool parse_throws(std::string_view json_src) {
    try {
        (void)chonk::json::parse(json_src);
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}

std::string json_escape_utf8(std::string_view s) {
    std::string out;
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    static constexpr char kHex[] = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(kHex[c >> 4]);
                    out.push_back(kHex[c & 0xFu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

std::string json_escape_ascii_utf16(std::string_view s) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    auto append_u4 = [&](std::string& out, uint32_t u16) {
        out += "\\u";
        out.push_back(kHex[(u16 >> 12) & 0xFu]);
        out.push_back(kHex[(u16 >> 8) & 0xFu]);
        out.push_back(kHex[(u16 >> 4) & 0xFu]);
        out.push_back(kHex[u16 & 0xFu]);
    };
    std::string out;
    out.push_back('"');
    size_t i = 0;
    while (i < s.size()) {
        uint8_t b0 = static_cast<uint8_t>(s[i]);
        uint32_t cp = 0;
        if (b0 < 0x80u) {
            cp = b0;
            i += 1;
        } else if ((b0 & 0xE0u) == 0xC0u) {
            cp = ((b0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3Fu);
            i += 2;
        } else if ((b0 & 0xF0u) == 0xE0u) {
            cp = ((b0 & 0x0Fu) << 12) | ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
                 (static_cast<uint8_t>(s[i + 2]) & 0x3Fu);
            i += 3;
        } else {
            cp = ((b0 & 0x07u) << 18) | ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 12) |
                 ((static_cast<uint8_t>(s[i + 2]) & 0x3Fu) << 6) |
                 (static_cast<uint8_t>(s[i + 3]) & 0x3Fu);
            i += 4;
        }
        if (cp == '"') {
            out += "\\\"";
        } else if (cp == '\\') {
            out += "\\\\";
        } else if (cp == '\n') {
            out += "\\n";
        } else if (cp >= 0x20u && cp < 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x10000u) {
            append_u4(out, cp);
        } else {
            uint32_t u = cp - 0x10000u;
            append_u4(out, 0xD800u | (u >> 10));
            append_u4(out, 0xDC00u | (u & 0x3FFu));
        }
    }
    out.push_back('"');
    return out;
}

void test_valid_surrogate_pairs() {
    // Grinning face U+1F600 (uppercase, lowercase, mixed-case hex).
    const std::string grinning = "\xF0\x9F\x98\x80";
    CHECK(parse_str("\"\\uD83D\\uDE00\"") == grinning);
    CHECK(parse_str("\"\\ud83d\\ude00\"") == grinning);
    CHECK(parse_str("\"\\uD83d\\udE00\"") == grinning);

    // Regional indicator flag CA: U+1F1E8 U+1F1E6.
    const std::string flag_ca = "\xF0\x9F\x87\xA8\xF0\x9F\x87\xA6";
    CHECK(parse_str("\"\\uD83C\\uDDE8\\uD83C\\uDDE6\"") == flag_ca);

    // Supplementary plane boundaries: U+10000 and U+10FFFF, plus G clef U+1D11E.
    CHECK(parse_str("\"\\uD800\\uDC00\"") == std::string("\xF0\x90\x80\x80", 4));
    CHECK(parse_str("\"\\uDBFF\\uDFFF\"") == std::string("\xF4\x8F\xBF\xBF", 4));
    CHECK(parse_str("\"\\uD834\\uDD1E\"") == std::string("\xF0\x9D\x84\x9E", 4));

    // Embedded in surrounding ASCII + standard escapes.
    CHECK(parse_str("\"hi \\uD83D\\uDE00\\nbye\"") == ("hi " + grinning + "\nbye"));

    // Surrogate pairs in JSON object keys and nested values.
    auto obj = chonk::json::parse("{\"\\uD83D\\uDE00\": [\"\\uD83C\\uDDE8\\uD83C\\uDDE6\"]}");
    CHECK(obj.is_object());
    CHECK(obj.has(grinning));
    CHECK(obj.at(grinning).as_array().size() == 1);
    CHECK(obj.at(grinning).as_array()[0].as_string() == flag_ca);

    std::printf("[PASS] Test 1: Valid UTF-16 surrogate pairs (emoji, flags, bounds, keys)\n");
}

void test_lone_high_surrogates() {
    const std::string fffd = "\xEF\xBF\xBD";
    const std::string grinning = "\xF0\x9F\x98\x80";

    // High surrogate followed by normal BMP \u0041 must NOT consume \u0041.
    CHECK(parse_str("\"\\uD83D\\u0041\"") == (fffd + "A"));

    // High surrogate followed by another valid surrogate pair emits U+FFFD + emoji.
    CHECK(parse_str("\"\\uD83D\\uD83D\\uDE00\"") == (fffd + grinning));

    // Consecutive lone high surrogates.
    CHECK(parse_str("\"\\uD800\\uDBFF\"") == (fffd + fffd));

    // Lone high surrogate at end of string.
    CHECK(parse_str("\"\\uD83D\"") == fffd);
    CHECK(parse_str("\"prefix\\uD800\"") == ("prefix" + fffd));

    // Lone high surrogate followed by non-\u escapes or plain text.
    CHECK(parse_str("\"\\uD83D\\n\"") == (fffd + "\n"));
    CHECK(parse_str("\"\\uD83D\\\"\"") == (fffd + "\""));
    CHECK(parse_str("\"\\uD83Dz\"") == (fffd + "z"));

    std::printf("[PASS] Test 2: Lone high surrogates emit U+FFFD without consuming next escape\n");
}

void test_lone_low_surrogates() {
    const std::string fffd = "\xEF\xBF\xBD";
    const std::string grinning = "\xF0\x9F\x98\x80";

    // Lone low surrogates at range bounds and middle.
    CHECK(parse_str("\"\\uDC00\"") == fffd);
    CHECK(parse_str("\"\\uDE00\"") == fffd);
    CHECK(parse_str("\"\\uDFFF\"") == fffd);

    // Reversed surrogate pair produces two U+FFFD replacement characters.
    CHECK(parse_str("\"\\uDE00\\uD83D\"") == (fffd + fffd));

    // Lone low surrogate followed by a valid surrogate pair.
    CHECK(parse_str("\"\\uDC00\\uD83D\\uDE00\"") == (fffd + grinning));

    std::printf("[PASS] Test 3: Lone low surrogates emit U+FFFD (never CESU-8)\n");
}

void test_bmp_boundaries_and_malformed_escapes() {
    // BMP boundaries including codepoints immediately adjacent to surrogate range.
    const std::string nul = parse_str("\"\\u0000\"");
    CHECK(nul.size() == 1 && nul[0] == '\0');
    CHECK(parse_str("\"\\u007F\"") == "\x7F");
    CHECK(parse_str("\"\\u0080\"") == "\xC2\x80");
    CHECK(parse_str("\"\\u07FF\"") == "\xDF\xBF");
    CHECK(parse_str("\"\\u0800\"") == "\xE0\xA0\x80");
    CHECK(parse_str("\"\\uD7FF\"") == "\xED\x9F\xBF");
    CHECK(parse_str("\"\\uE000\"") == "\xEE\x80\x80");
    CHECK(parse_str("\"\\uFFFF\"") == "\xEF\xBF\xBF");

    // Malformed \u escapes must still throw (including right after a lone high surrogate).
    CHECK(parse_throws("\"\\u123\""));
    CHECK(parse_throws("\"\\uZZZZ\""));
    CHECK(parse_throws("\"\\uD83D\\uZZZZ\""));
    CHECK(parse_throws("\"\\uD83D\\u12\""));

    std::printf("[PASS] Test 4: BMP boundaries and malformed \\u escape rejection\n");
}

void test_json_round_trip() {
    const std::string payload =
        "{\"model\":\"nemochonk\","
        "\"messages\":[{\"role\":\"user\","
        "\"content\":\"Bonjour \\uD83D\\uDE00 from \\uD83C\\uDDE8\\uD83C\\uDDE6! "
        "Music \\uD834\\uDD1E, caf\\u00E9, \\\"quoted\\\"\\nline2\"}]}";

    auto parsed = chonk::json::parse(payload);
    const std::string& content = parsed.at("messages").as_array()[0].at("content").as_string();
    CHECK(is_valid_utf8(content));

    const std::string expected =
        "Bonjour \xF0\x9F\x98\x80 from \xF0\x9F\x87\xA8\xF0\x9F\x87\xA6! "
        "Music \xF0\x9D\x84\x9E, caf\xC3\xA9, \"quoted\"\nline2";
    CHECK(content == expected);

    // Round-trip 1: raw UTF-8 JSON string (matches http_server.cpp append_json_escaped).
    const std::string reserialized_utf8 = "{\"content\":" + json_escape_utf8(content) + "}";
    auto rt1 = chonk::json::parse(reserialized_utf8);
    CHECK(rt1.at("content").as_string() == expected);

    // Round-trip 2: ASCII \uXXXX UTF-16 surrogate escapes (matches Python json.dumps ensure_ascii=True).
    const std::string reserialized_ascii = "{\"content\":" + json_escape_ascii_utf16(content) + "}";
    auto rt2 = chonk::json::parse(reserialized_ascii);
    CHECK(rt2.at("content").as_string() == expected);

    std::printf("[PASS] Test 5: JSON round-trip (raw UTF-8 and ensure_ascii UTF-16 escapes)\n");
}

void test_strict_grammar_and_depth() {
    // Trailing characters are rejected.
    CHECK(parse_throws("{}\n{}"));
    CHECK(parse_throws("true false"));
    CHECK(parse_throws("123abc"));

    // Malformed numbers are rejected.
    CHECK(parse_throws("-"));
    CHECK(parse_throws("1."));
    CHECK(parse_throws(".5"));
    CHECK(parse_throws("1e"));
    CHECK(parse_throws("1e+"));
    CHECK(parse_throws("01"));
    CHECK(!parse_throws("0"));
    CHECK(!parse_throws("-0"));
    CHECK(!parse_throws("1.25e-3"));

    // Unescaped control characters are rejected.
    CHECK(parse_throws(std::string("\"a\nb\"", 5)));
    CHECK(parse_throws(std::string("\"a\x01b\"")));
    CHECK(!parse_throws("\"a\\nb\""));

    // Nesting depth limit prevents stack exhaustion.
    std::string deep;
    for (int i = 0; i < 300; ++i) deep.push_back('[');
    deep.push_back('0');
    for (int i = 0; i < 300; ++i) deep.push_back(']');
    CHECK(parse_throws(deep));
    std::string ok;
    for (int i = 0; i < 200; ++i) ok.push_back('[');
    ok.push_back('0');
    for (int i = 0; i < 200; ++i) ok.push_back(']');
    CHECK(!parse_throws(ok));

    std::printf("[PASS] Test 6: strict JSON grammar, control chars, trailing data and depth limit\n");
}

void test_empty_container_depth_regression() {
    constexpr int kCount = 400; // > kMaxDepth=256 flat empty containers

    std::string arr_of_arrs = "[";
    std::string arr_of_objs = "[";
    std::string mixed;
    for (int i = 0; i < kCount; ++i) {
        if (i > 0) {
            arr_of_arrs.push_back(',');
            arr_of_objs.push_back(',');
            mixed.push_back(',');
        }
        arr_of_arrs += "[]";
        arr_of_objs += "{}";
        mixed += (i % 2 == 0) ? "[]" : "{}";
    }
    arr_of_arrs.push_back(']');
    arr_of_objs.push_back(']');

    auto a = chonk::json::parse(arr_of_arrs);
    CHECK(a.is_array() && a.as_array().size() == static_cast<size_t>(kCount));
    for (const auto& v : a.as_array()) CHECK(v.is_array());

    auto o = chonk::json::parse(arr_of_objs);
    CHECK(o.is_array() && o.as_array().size() == static_cast<size_t>(kCount));
    for (const auto& v : o.as_array()) CHECK(v.is_object());

    auto m = chonk::json::parse("{\"items\":[" + arr_of_arrs + "," + arr_of_objs + "]}");
    CHECK(m.at("items").as_array().size() == 2);

    auto mixed_arr = chonk::json::parse("[" + mixed + "]");
    CHECK(mixed_arr.as_array().size() == static_cast<size_t>(kCount));

    // Depth accounting still returns to the root level: a 300-deep value still fails.
    std::string deep = "[" + arr_of_arrs + ",";
    for (int i = 0; i < 300; ++i) deep.push_back('[');
    deep.push_back('0');
    for (int i = 0; i < 300; ++i) deep.push_back(']');
    deep.push_back(']');
    CHECK(parse_throws(deep));

    std::printf("[PASS] Test 7: flat empty containers do not leak parser depth\n");
}

void test_number_overflow_and_as_int_ranges() {
    // Non-finite / overflowing floating-point literals are rejected.
    CHECK(parse_throws("1e999"));
    CHECK(parse_throws("-1e999"));
    CHECK(parse_throws("1e309"));
    CHECK(parse_throws("-1e309"));
    CHECK(!parse_throws("1e308"));
    // Underflow below the representable double range is rejected as well.
    CHECK(parse_throws("1e-400"));
    CHECK(parse_throws("-1e-400"));
    CHECK(parse_throws("1e-999"));
    CHECK(!parse_throws("1e-300"));

    // Integer overflow is rejected instead of silently clamping.
    CHECK(parse_throws("9223372036854775808"));
    CHECK(parse_throws("-9223372036854775809"));
    CHECK(chonk::json::parse("9223372036854775807").as_int() == std::numeric_limits<int64_t>::max());
    CHECK(chonk::json::parse("-9223372036854775808").as_int() == std::numeric_limits<int64_t>::min());

    // In-range float-to-int conversions truncate toward zero.
    CHECK(chonk::json::parse("42.9").as_int() == 42);
    CHECK(chonk::json::parse("-42.9").as_int() == -42);

    // Out-of-range and non-finite floats fall back to the caller's default.
    constexpr int64_t kDef = -7;
    CHECK(chonk::json::parse("1e30").as_int(kDef) == kDef);
    CHECK(chonk::json::parse("-1e30").as_int(kDef) == kDef);
    CHECK(chonk::json::parse("9223372036854775808.0").as_int(kDef) == kDef);

    chonk::json::Value v;
    v.type = chonk::json::Type::Float;
    v.f_val = std::numeric_limits<double>::infinity();
    CHECK(v.as_int(kDef) == kDef);
    v.f_val = -std::numeric_limits<double>::infinity();
    CHECK(v.as_int(kDef) == kDef);
    v.f_val = std::numeric_limits<double>::quiet_NaN();
    CHECK(v.as_int(kDef) == kDef);
    v.f_val = 9223372036854775808.0; // 2^63, just past INT64_MAX
    CHECK(v.as_int(kDef) == kDef);
    v.f_val = -9223372036854775808.0; // -2^63 == INT64_MIN
    CHECK(v.as_int(kDef) == std::numeric_limits<int64_t>::min());
    v.f_val = 1.9;
    CHECK(v.as_int(kDef) == 1);

    std::printf("[PASS] Test 8: number overflow/inf rejection and as_int range casts\n");
}

} // namespace

int main() {
    test_valid_surrogate_pairs();
    test_lone_high_surrogates();
    test_lone_low_surrogates();
    test_bmp_boundaries_and_malformed_escapes();
    test_json_round_trip();
    test_strict_grammar_and_depth();
    test_empty_container_depth_regression();
    test_number_overflow_and_as_int_ranges();
    std::printf("ALL JSON_MIN TESTS PASSED!\n");
    return 0;
}
