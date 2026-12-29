#include "../src/content_hint.hpp"
#include "../src/env_utils.hpp"
#include "../src/prefill_chunk.hpp"
#include "../src/mxfp8_chunk.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace chonk;

int main() {
    // Issue #21-style env helpers: nullptr and empty string mean "unset -> default".
    unsetenv("SPARK_TEST_ENV_A");
    assert(!env_is_set("SPARK_TEST_ENV_A"));
    assert(env_bool("SPARK_TEST_ENV_A", true));
    assert(!env_bool("SPARK_TEST_ENV_A", false));
    assert(env_int("SPARK_TEST_ENV_A", 8) == 8);
    assert(std::fabs(env_float("SPARK_TEST_ENV_A", 0.25f) - 0.25f) < 1e-6f);

    setenv("SPARK_TEST_ENV_A", "", 1);
    assert(!env_is_set("SPARK_TEST_ENV_A"));
    assert(env_bool("SPARK_TEST_ENV_A", true));
    assert(env_int("SPARK_TEST_ENV_A", 8) == 8);
    assert(std::fabs(env_float("SPARK_TEST_ENV_A", 0.25f) - 0.25f) < 1e-6f);

    setenv("SPARK_TEST_ENV_A", "0", 1);
    assert(env_is_set("SPARK_TEST_ENV_A"));
    assert(!env_bool("SPARK_TEST_ENV_A", true));
    assert(env_int("SPARK_TEST_ENV_A", 8) == 0);
    setenv("SPARK_TEST_ENV_A", "1", 1);
    assert(env_bool("SPARK_TEST_ENV_A", false));
    const char* truthy_values[] = {"true", "TRUE", "True", "yes", "YES", "on", "ON", " 1 ", "2"};
    for (const char* v : truthy_values) {
        setenv("SPARK_TEST_ENV_A", v, 1);
        assert(env_bool("SPARK_TEST_ENV_A", false));
    }
    const char* falsy_values[] = {"false", "FALSE", "False", "no", "NO", "off", "OFF", " 0 "};
    for (const char* v : falsy_values) {
        setenv("SPARK_TEST_ENV_A", v, 1);
        assert(!env_bool("SPARK_TEST_ENV_A", true));
    }
    setenv("SPARK_TEST_ENV_A", "true", 1);
    assert(env_bool("SPARK_TEST_ENV_A", false));
    setenv("SPARK_TEST_ENV_A", "off", 1);
    assert(!env_bool("SPARK_TEST_ENV_A", true));
    setenv("SPARK_TEST_ENV_A", "12", 1);
    assert(env_bool("SPARK_TEST_ENV_A", false));
    const char* invalid_values[] = {"1junk", "12abc", "0x1", "1.5", "maybe", " "};
    for (const char* v : invalid_values) {
        setenv("SPARK_TEST_ENV_A", v, 1);
        assert(!env_bool("SPARK_TEST_ENV_A", false));
        assert(env_bool("SPARK_TEST_ENV_A", true));
    }
    setenv("SPARK_TEST_ENV_A", "1.5", 1);
    assert(std::fabs(env_float("SPARK_TEST_ENV_A", 0.25f) - 1.5f) < 1e-6f);
    unsetenv("SPARK_TEST_ENV_A");

    // SPARK_MX_CHUNK_M: aligned down to 16; <16 or empty disables.
    assert(mxfp8_chunk_align(-1) == 0);
    assert(mxfp8_chunk_align(0) == 0);
    assert(mxfp8_chunk_align(15) == 0);
    assert(mxfp8_chunk_align(16) == 16);
    assert(mxfp8_chunk_align(17) == 16);
    assert(mxfp8_chunk_align(31) == 16);
    assert(mxfp8_chunk_align(32) == 32);
    assert(mxfp8_chunk_align(4097) == 4096);
    setenv("SPARK_MX_CHUNK_M", "4097", 1);
    assert(mxfp8_chunk_m() == 4096);
    unsetenv("SPARK_MX_CHUNK_M");

    auto decode = [](int32_t tk) -> std::string {
        if (tk == 100) return "[";
        if (tk == 101) return "{";
        if (tk == 102) return "a";
        if (tk == 103) return " ";
        return "";
    };

    // Forced Think-Guard close: pre-mark lets subsequent content tokens trigger JSON hint.
    {
        ContentHintState h;
        h.mark_forced_think_close();
        const int32_t forced_end[] = {35};
        h.observe(35, forced_end, 1, decode);
        assert(h.think_ended && !h.checked && !h.json_promote_pending);
        const int32_t ws[] = {103};
        h.observe(35, ws, 1, decode);
        assert(!h.checked);
        const int32_t bracket[] = {100};
        h.observe(35, bracket, 1, decode);
        assert(h.checked && h.json_promote_pending);
    }

    // Natural [THINK] ... [/THINK] then non-JSON content.
    {
        ContentHintState h;
        const int32_t reasoning[] = {102};
        h.observe(35, reasoning, 1, decode);
        assert(!h.think_ended && !h.checked);
        const int32_t end[] = {35};
        h.observe(35, end, 1, decode);
        assert(h.think_ended && !h.checked);
        const int32_t brace[] = {101};
        h.observe(35, brace, 1, decode);
        assert(h.checked && h.json_promote_pending);
        h.reset();
        assert(!h.think_ended && !h.checked && !h.json_promote_pending && h.sniff.empty());
        const int32_t end2[] = {35};
        h.observe(35, end2, 1, decode);
        const int32_t text[] = {102};
        h.observe(35, text, 1, decode);
        assert(h.checked && !h.json_promote_pending);
    }

    // SPARK_PREFILL_CHUNK: single range [2048..32768], empty/invalid means unset.
    assert(parse_prefill_chunk_value(nullptr) == 0);
    assert(parse_prefill_chunk_value("") == 0);
    assert(parse_prefill_chunk_value("1024") == 0);
    assert(parse_prefill_chunk_value("2048") == 2048);
    assert(parse_prefill_chunk_value("16384") == 16384);
    assert(parse_prefill_chunk_value("32768") == 32768);
    assert(parse_prefill_chunk_value("65536") == 0);

    std::puts("test_v11_env_chunk: ALL PASSED");
    return 0;
}
