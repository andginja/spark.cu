#include "../src/json_guard.hpp"

#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace chonk;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                              \
        }                                                                          \
    } while (0)

static std::shared_ptr<const JsonGrammar> G(const std::string& s) { return JsonGrammar::compile(json::parse(s)); }

// Whole value accepted, both in one piece and byte by byte.
static bool ok(const std::shared_ptr<const JsonGrammar>& g, const std::string& v) {
    JsonMatcher a, b;
    a.reset(g);
    b.reset(g);
    const bool one = a.accept(v) && a.complete();
    bool each = true;
    for (char c : v) each = each && b.accept(std::string_view(&c, 1));
    each = each && b.complete();
    if (one != each) std::fprintf(stderr, "split mismatch on %s\n", v.c_str());
    return one && each;
}

int main() {
    const std::string weather = R"({"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},
        "unit":{"enum":["C","F"]}},"required":["city"],"additionalProperties":false})";
    // 1. Objects: required, unknown and duplicate keys, value types, any key order, whitespace.
    {
        auto g = G(weather);
        CHECK(ok(g, R"({"city":"Paris"})"));
        CHECK(ok(g, "{\n  \"unit\": \"C\",\n  \"city\": \"\xC4\xB0stanbul \\\"x\\\" \\u0131\",\n  \"days\": -3\n}"));
        CHECK(!ok(g, "{}"));
        CHECK(!ok(g, R"({"days":3})"));
        CHECK(!ok(g, R"({"city":"a","city":"b"})"));
        CHECK(!ok(g, R"({"city":"a","town":"b"})"));
        CHECK(!ok(g, R"({"city":5})"));
        CHECK(!ok(g, R"({"city":"a","days":1.5})"));
        CHECK(!ok(g, R"({"city":"a","unit":"K"})"));
        CHECK(!ok(g, R"({"city":"a",})"));
        CHECK(!ok(g, R"({"city":"a"}{"city":"b"})")); // the "{}{...}" case from #83
        CHECK(!ok(g, "{\"city\":\"a\nb\"}"));
        CHECK(ok(g, std::string("{\r\n") + std::string(40, ' ') + "\"city\":\"a\"\n}"));
        CHECK(!ok(g, "{\n\n\"city\":\"a\"}"));
        CHECK(!ok(g, std::string("{") + std::string(200, ' ') + "\"city\":\"a\"}"));
        CHECK(!ok(g, "\n\n\n{\"city\":\"a\"}"));
    }
    // 2. additionalProperties defaults to allowed, and can carry a schema.
    {
        CHECK(ok(G(R"({"type":"object","properties":{"a":{"type":"string"}}})"), R"({"b":[1,{"c":null}],"a":"x"})"));
        auto g = G(R"({"type":"object","additionalProperties":{"type":"number"}})");
        CHECK(ok(g, R"({"x":1.5e-3,"y":0})"));
        CHECK(!ok(g, R"({"x":"1"})"));
        CHECK(!ok(g, R"({"x":01})"));
    }
    // 3. Arrays, unions, nullable, const, numeric enums sharing a prefix.
    {
        auto g = G(R"({"type":"array","items":{"type":["string","null"]},"minItems":1,"maxItems":2})");
        CHECK(ok(g, R"(["a",null])"));
        CHECK(!ok(g, "[]"));
        CHECK(!ok(g, R"(["a","b","c"])"));
        CHECK(!ok(g, R"(["a",])"));
        auto e = G(R"({"enum":[1,12,"on",true,null]})");
        for (const char* v : {"1", "12", "\"on\"", "true", "null"}) CHECK(ok(e, v));
        for (const char* v : {"2", "123", "\"off\"", "false"}) CHECK(!ok(e, v));
        CHECK(ok(G(R"({"type":"object","properties":{"n":{"enum":[1,12]}},"required":["n"]})"), R"({"n":1})"));
        auto u = G(R"({"anyOf":[{"type":"object","properties":{"kind":{"const":"a"},"x":{"type":"integer"}},"required":["kind","x"],"additionalProperties":false},
                               {"type":"object","properties":{"kind":{"const":"b"},"y":{"type":"string"}},"required":["kind","y"],"additionalProperties":false}]})");
        CHECK(ok(u, R"({"kind":"a","x":1})"));
        CHECK(ok(u, R"({"kind":"b","y":"s"})"));
        CHECK(!ok(u, R"({"kind":"a","y":"s"})"));
    }
    // 4. $ref with recursion; unsupported keywords never reject valid values.
    {
        auto g = G(R"({"$defs":{"n":{"type":"object","properties":{"v":{"type":"integer"},"next":{"anyOf":[{"$ref":"#/$defs/n"},{"type":"null"}]}},
                      "required":["v","next"],"additionalProperties":false}},"$ref":"#/$defs/n"})");
        CHECK(ok(g, R"({"v":1,"next":{"v":2,"next":null}})"));
        CHECK(!ok(g, R"({"v":1,"next":{"v":2}})"));
        CHECK(ok(G(R"({"allOf":[{"type":"object"},{"required":["a"]}]})"), R"({"a":1})"));
        CHECK(ok(G(R"({"type":"string","pattern":"^a+$","format":"date"})"), R"("zzz")"));
        CHECK(ok(G("{}"), R"([1,"a",{"b":false}])"));
        CHECK(ok(G(R"({"$ref":"#/nope"})"), "3"));
    }
    // 5. Random walk: whatever the matcher lets through parses and has the required keys.
    {
        auto g = G(R"({"type":"object","properties":{"id":{"type":"integer"},"tags":{"type":"array","items":{"enum":["x","yy"]},"maxItems":3},
                      "sub":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}},
                      "required":["id","sub"],"additionalProperties":false})");
        std::mt19937 rng(7);
        const std::string alphabet = "{}[]\",:0123456789-.etrufalsn idxygbok";
        int finished = 0;
        for (int it = 0; it < 400; ++it) {
            JsonMatcher m;
            m.reset(g);
            std::string s;
            while (!m.complete() && s.size() < 400) {
                std::vector<char> can;
                for (char c : alphabet) if (m.would_accept(std::string_view(&c, 1))) can.push_back(c);
                CHECK(!can.empty()); // never a dead end
                const char c = can[rng() % can.size()];
                CHECK(m.accept(std::string_view(&c, 1)));
                s += c;
            }
            if (!m.complete()) continue;
            ++finished;
            const auto v = json::parse(s);
            CHECK(v.is_object() && v.at("id").is_int() && v.at("sub").at("ok").is_bool());
        }
        CHECK(finished > 300);
    }
    // 6. Guard life cycle.
    const JsonGuardTokens T{2, 34, 35, 9, 32};
    auto feed = [&](JsonGuard& g, int32_t tok, std::string_view piece = {}) { g.observe(tok, piece, T); };
    {
        auto c = std::make_shared<JsonConstraints>();
        c->tool_args["get_weather"] = G(weather);
        JsonGuard g;
        g.start(c);
        feed(g, 500, "free text {");
        CHECK(!g.active() && g.allows(2, {}, T));
        feed(g, T.tool_calls);
        feed(g, 501, "get");
        feed(g, 502, "_weather");
        feed(g, T.args);
        CHECK(g.active() && !g.allows(2, {}, T) && !g.allows(T.tool_calls, {}, T) && !g.allows(503, "I need", T));
        feed(g, 504, "{\"city\": \"");
        CHECK(g.allows(505, "Paris", T) && !g.allows(2, {}, T));
        feed(g, 505, "Paris");
        feed(g, 506, "\"}");
        CHECK(g.active() && g.allows(2, {}, T) && g.allows(T.tool_calls, {}, T) && !g.allows(507, "{", T));
        const int32_t ids[3] = {507, 508, 2};
        const float vals[3] = {3.0f, 2.0f, 1.0f};
        CHECK(g.best(ids, vals, 3, T, [](int32_t i) { return i == 2 ? std::string_view{} : std::string_view("{"); }) == 2);
        CHECK(g.fallback_byte() == 0);
        feed(g, T.tool_calls); // parallel call to a tool without a schema
        feed(g, 509, "other");
        feed(g, T.args);
        CHECK(!g.active());
    }
    {
        auto c = std::make_shared<JsonConstraints>();
        c->response = G(weather);
        JsonGuard g;
        g.start(c);
        CHECK(g.active() && g.allows(T.think, {}, T) && !g.allows(1, "Sure", T) && !g.allows(T.tool_calls, {}, T));
        feed(g, T.think);
        CHECK(!g.active());
        feed(g, 1, "hmm");
        feed(g, T.think_end);
        CHECK(g.active() && !g.allows(1, "```json", T) && g.allows(1, "{\"", T));
        feed(g, 1, "{\"");
        CHECK(g.fallback_byte() != 0);
        c = std::make_shared<JsonConstraints>(*c);
        c->starts_in_think = true;
        c->tools_allowed = true;
        g.start(c);
        CHECK(!g.active());
        feed(g, T.think_end);
        CHECK(g.active() && g.allows(T.tool_calls, {}, T));
        c = std::make_shared<JsonConstraints>(*c);
        c->starts_in_think = false;
        c->think_allowed = false;
        g.start(c);
        CHECK(g.active() && !g.allows(T.think, {}, T));
        g.start(nullptr);
        CHECK(!g.active() && !g.enabled());
    }
    std::printf("test_json_guard: ALL PASSED\n");
    return 0;
}
