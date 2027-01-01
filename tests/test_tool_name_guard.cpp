#include "../src/tool_name_guard.hpp"

#include <cstdint>
#include <cstdio>
#include <map>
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

namespace {
constexpr int32_t kEos = 2, kToolCalls = 9, kArgs = 32;

const std::map<int32_t, std::string> kVocab = {
    {100, "function"}, {101, "get"}, {102, "_weather"}, {103, "_time"}, {104, "_call"},
    {105, "."}, {106, "g"}, {107, "et_weather"}, {108, "_v2"}, {109, " get"}, {110, "_weather_v2"}};

std::string_view piece(int32_t id) {
    auto it = kVocab.find(id);
    return it == kVocab.end() ? std::string_view{} : std::string_view(it->second);
}

ToolNameList names(std::vector<std::string> v) {
    return std::make_shared<const std::vector<std::string>>(std::move(v));
}

void feed(ToolNameGuard& g, int32_t tok, const ToolNameList& n) {
    g.observe(tok, piece(tok), n, kToolCalls, kArgs);
}

std::vector<int32_t> allowed(const ToolNameGuard& g) {
    std::vector<int32_t> out;
    if (g.allows(kArgs, piece(kArgs), kArgs)) out.push_back(kArgs);
    for (int32_t id : {kEos, kToolCalls}) if (g.allows(id, piece(id), kArgs)) out.push_back(id);
    for (const auto& kv : kVocab) if (g.allows(kv.first, kv.second, kArgs)) out.push_back(kv.first);
    return out;
}
} // namespace

int main() {
    // 1. Single tool: the #83 openings ("function", " get", EOS) are rejected, any byte-exact
    //    tokenization of the name is accepted, [ARGS] only once the name is complete.
    {
        const auto n = names({"get_weather"});
        ToolNameGuard g;
        feed(g, 101, n);
        CHECK(!g.active()); // plain content never activates the guard
        feed(g, kToolCalls, n);
        CHECK(g.active());
        CHECK((allowed(g) == std::vector<int32_t>{101, 106}));
        feed(g, 106, n);
        CHECK((allowed(g) == std::vector<int32_t>{107}));
        feed(g, 107, n);
        CHECK(g.name_complete());
        CHECK((allowed(g) == std::vector<int32_t>{kArgs}));
        feed(g, kArgs, n);
        CHECK(!g.active());
    }
    // 2. Several tools, one a prefix of another: both endings stay reachable.
    {
        const auto n = names({"get_weather", "get_weather_v2", "get_time"});
        ToolNameGuard g;
        feed(g, kToolCalls, n);
        feed(g, 101, n);
        CHECK((allowed(g) == std::vector<int32_t>{102, 103, 110}));
        feed(g, 102, n);
        CHECK((allowed(g) == std::vector<int32_t>{kArgs, 108}));
        feed(g, 108, n);
        CHECK((allowed(g) == std::vector<int32_t>{kArgs}));
    }
    // 3. Parallel calls: each [TOOL_CALLS] restarts the span.
    {
        const auto n = names({"get_time"});
        ToolNameGuard g;
        feed(g, kToolCalls, n);
        feed(g, 101, n);
        feed(g, 103, n);
        feed(g, kArgs, n);
        feed(g, kToolCalls, n);
        CHECK(g.active());
        CHECK(g.prefix().empty());
    }
    // 4. No declared names: guard stays off. reset() clears a half-finished span.
    {
        ToolNameGuard g;
        feed(g, kToolCalls, nullptr);
        CHECK(!g.active());
        feed(g, kToolCalls, names({}));
        CHECK(!g.active());
        feed(g, kToolCalls, names({"get_time"}));
        CHECK(g.active());
        g.reset();
        CHECK(!g.active());
    }
    // 5. An off-name token releases the guard instead of wedging the slot.
    {
        const auto n = names({"get_time"});
        ToolNameGuard g;
        feed(g, kToolCalls, n);
        feed(g, 100, n);
        CHECK(!g.active());
    }
    // 6. Fallback remainder is only available when one name is left.
    {
        const auto n = names({"get_weather", "get_time"});
        ToolNameGuard g;
        std::string rest;
        CHECK(!g.unique_remainder(rest));
        feed(g, kToolCalls, n);
        feed(g, 101, n);
        CHECK(!g.unique_remainder(rest));
        feed(g, 103, n);
        CHECK(g.unique_remainder(rest));
        CHECK(rest.empty());
        const auto one = names({"get_weather", "get_weather"}); // duplicate declarations are one name
        feed(g, kToolCalls, one);
        feed(g, 101, one);
        CHECK(g.unique_remainder(rest));
        CHECK(rest == "_weather");
    }
    // 7. Speculative rounds: a fitting name passes through untouched, a bad one is cut before the
    //    first off-name token and the next step resumes from the exact prefix.
    {
        const auto n = names({"get_weather", "get_time"});
        auto commit = [&](ToolNameGuard& g, std::vector<int32_t> r) {
            return g.commit_round(r.data(), static_cast<int32_t>(r.size()), n, kToolCalls, kArgs, piece);
        };
        ToolNameGuard g;
        CHECK(commit(g, {100, kToolCalls, 101, 102, kArgs, 100, kEos}) == 7); // name ok, args free
        CHECK(!g.active());
        CHECK(commit(g, {100, kToolCalls, 100, 104}) == 2); // "function_call" cut at [TOOL_CALLS]
        CHECK(g.active() && g.prefix().empty());
        CHECK(commit(g, {101}) == 1);
        CHECK(g.prefix() == "get");
        g.reset();
        CHECK(commit(g, {kToolCalls, 101, kArgs, 7}) == 2); // [ARGS] before the name is complete
        CHECK(g.prefix() == "get");
        g.reset();
        CHECK(commit(g, {kToolCalls, 101, 103, kEos}) == 3); // EOS inside the span
        CHECK(g.name_complete());
        g.reset();
        CHECK(commit(g, {kToolCalls, 101, 103, kArgs, kToolCalls, 100}) == 5); // second call is guarded too
        CHECK(g.active() && g.prefix().empty());
        ToolNameGuard off;
        const int32_t r[3] = {kToolCalls, 100, 104};
        CHECK(off.commit_round(r, 3, nullptr, kToolCalls, kArgs, piece) == 3);
    }

    // 8. best(): most likely fitting candidate, never an off-name one; -1 when nothing fits.
    {
        ToolNameGuard g;
        feed(g, kToolCalls, names({"get_weather", "function_x"}));
        const int32_t ids[4] = {109, 106, 101, 100};
        const float vals[4] = {9.0f, 1.0f, 3.0f, 2.0f};
        CHECK(g.best(ids, vals, 4, kArgs, piece) == 101);
        CHECK(g.best(ids, vals, 1, kArgs, piece) == -1);
    }

    // 9. Off-name tokens are redirected at the start or after a complete name, not halfway through
    //    a name when several tools are declared.
    {
        ToolNameGuard g;
        CHECK(!g.may_redirect());
        const auto two = names({"get_weather", "get_time"});
        feed(g, kToolCalls, two);
        CHECK(g.may_redirect());
        feed(g, 106, two);
        CHECK(g.active() && !g.may_redirect());
        feed(g, 107, two);
        CHECK(g.may_redirect());
        const auto one = names({"get_weather"});
        feed(g, kToolCalls, one);
        feed(g, 106, one);
        CHECK(g.may_redirect());
    }

    std::printf("test_tool_name_guard: ALL PASSED\n");
    return 0;
}
