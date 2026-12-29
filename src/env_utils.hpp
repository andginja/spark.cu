#pragma once

#include <cerrno>
#include <cstdlib>
#include <cstring>

namespace chonk {

static inline bool env_is_set(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != '\0';
}

static inline bool env_parse_bool(const char* value, bool def) {
    if (!value) return def;
    const char* s = value;
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') ++s;
    size_t len = std::strlen(s);
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t' ||
                       s[len - 1] == '\r' || s[len - 1] == '\n')) {
        --len;
    }
    if (len == 0) return def;

    auto ieq = [s, len](const char* lit) {
        const size_t n = std::strlen(lit);
        if (n != len) return false;
        for (size_t i = 0; i < n; ++i) {
            unsigned char a = static_cast<unsigned char>(s[i]);
            unsigned char b = static_cast<unsigned char>(lit[i]);
            if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = static_cast<unsigned char>(b - 'A' + 'a');
            if (a != b) return false;
        }
        return true;
    };

    if (ieq("1") || ieq("true") || ieq("yes") || ieq("on")) return true;
    if (ieq("0") || ieq("false") || ieq("no") || ieq("off")) return false;

    errno = 0;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end != s && static_cast<size_t>(end - s) == len && errno != ERANGE) {
        return v != 0;
    }
    return def;
}

static inline bool env_bool(const char* name, bool def) {
    return env_parse_bool(std::getenv(name), def);
}

static inline int env_int(const char* name, int def) {
    const char* e = std::getenv(name);
    if (!e || !e[0]) return def;
    return std::atoi(e);
}

static inline float env_float(const char* name, float def) {
    const char* e = std::getenv(name);
    if (!e || !e[0]) return def;
    return static_cast<float>(std::atof(e));
}

}  // namespace chonk
