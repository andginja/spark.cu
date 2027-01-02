#include "http_server.hpp"
#include "cpu_affinity.hpp"
#include "json_min.hpp"
#include "stop_sequences.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iomanip>
#include <limits>
#include <random>
#include <sstream>

namespace chonk {

namespace {

struct ActiveGuard {
    std::atomic<uint64_t>& count;
    bool active = true;
    explicit ActiveGuard(std::atomic<uint64_t>& c) : count(c) { count.fetch_add(1); }
    ~ActiveGuard() { release(); }
    void release() {
        if (!active) return;
        active = false;
        count.fetch_sub(1);
    }
};

int64_t now_epoch_sec() {
    using namespace std::chrono;
    return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

int64_t now_epoch_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

int64_t now_steady_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

std::string utf8_bounded_prefix(std::string_view value, size_t max_bytes) {
    if (value.size() <= max_bytes) return std::string(value);
    size_t end = max_bytes;
    // If the byte at the boundary is a continuation byte, the code point
    // starts earlier and must be excluded as a whole.
    while (end > 0 && (static_cast<unsigned char>(value[end]) & 0xC0) == 0x80) --end;
    return std::string(value.substr(0, end));
}

bool is_loopback_peer(int fd) {
    sockaddr_storage addr{};
    socklen_t len = sizeof(addr);
    if (::getpeername(fd, reinterpret_cast<sockaddr*>(&addr), &len) != 0) return false;
    if (addr.ss_family == AF_INET) {
        const auto* peer = reinterpret_cast<const sockaddr_in*>(&addr);
        return (ntohl(peer->sin_addr.s_addr) >> 24) == 127;
    }
    if (addr.ss_family == AF_INET6) {
        const auto* peer = reinterpret_cast<const sockaddr_in6*>(&addr);
        if (IN6_IS_ADDR_LOOPBACK(&peer->sin6_addr)) return true;
        if (IN6_IS_ADDR_V4MAPPED(&peer->sin6_addr)) {
            uint32_t ipv4 = 0;
            std::memcpy(&ipv4, &peer->sin6_addr.s6_addr[12], sizeof(ipv4));
            return (ntohl(ipv4) >> 24) == 127;
        }
    }
    return false;
}

std::string new_stream_id() {
    static std::mutex mutex;
    static std::mt19937_64 rng([] {
        std::random_device rd;
        return (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()) ^
               static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    }());
    std::lock_guard<std::mutex> lk(mutex);
    const uint64_t hi = rng();
    const uint64_t lo = rng();
    char buf[33];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx",
                  static_cast<unsigned long long>(hi), static_cast<unsigned long long>(lo));
    return std::string(buf);
}

// Per-request stderr logging is opt-in only: record_metrics() runs on the
// request hot path, so the (unbuffered) fprintf must not be unconditional.
// Set SPARK_REQUEST_LOG=1 to enable one line per request.
bool request_log_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("SPARK_REQUEST_LOG");
        return v && std::string(v) == "1";
    }();
    return enabled;
}

// Number of past assistant turns whose reasoning is replayed into the prompt
// (0 = every turn); SPARK_REASONING_REPLAY_TURNS.
size_t configured_reasoning_replay_turns() {
    static const size_t turns = [] {
        const char* v = std::getenv("SPARK_REASONING_REPLAY_TURNS");
        return (v && *v) ? static_cast<size_t>(std::strtoul(v, nullptr, 10)) : 0u;
    }();
    return turns;
}

// Function names from the serialized tools array (already filtered by a named tool_choice).
ToolNameList collect_tool_names(const std::string& tools_json) {
    static const bool enabled = [] {
        const char* v = std::getenv("SPARK_TOOL_NAME_GUARD");
        return !(v && std::string(v) == "0");
    }();
    if (!enabled || tools_json.empty()) return nullptr;
    auto names = std::make_shared<std::vector<std::string>>();
    const json::Value root = json::parse(tools_json);
    if (!root.is_array()) return nullptr;
    for (const auto& tool : root.a_val) {
        const auto* fn = tool.is_object() ? tool.get("function") : nullptr;
        const auto* name = fn && fn->is_object() ? fn->get("name") : nullptr;
        // An entry we cannot name could still be called: leave the span unconstrained.
        if (!name || !name->is_string() || name->s_val.empty()) return nullptr;
        names->push_back(name->s_val);
    }
    return names;
}

bool json_guard_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("SPARK_JSON_GUARD");
        return !(v && std::string(v) == "0");
    }();
    return enabled;
}

// Grammars for the declared tools' parameters and for `response_format`.
std::shared_ptr<const JsonConstraints> collect_json_constraints(const GenerationRequest& req, const json::Value& root,
                                                               const SpecialTokenIds& sp) {
    if (!json_guard_enabled()) return nullptr;
    auto c = std::make_shared<JsonConstraints>();
    if (req.sampling.tool_names) {
        const json::Value tools = json::parse(req.format_opts.tools_json);
        for (const auto& tool : tools.a_val) {
            const auto& fn = tool.at("function");
            const auto* params = fn.get("parameters");
            auto g = params && params->is_object() && !params->o_val.empty() ? JsonGrammar::compile(*params) : JsonGrammar::any_object();
            // Arguments are an object even when the schema forgets to say so.
            if (g->root() == 0) g = JsonGrammar::any_object();
            c->tool_args.emplace(fn.at("name").s_val, std::move(g));
        }
        c->tools_allowed = true;
    }
    const auto* rf = root.get("response_format");
    if (rf && rf->is_object() && !req.format_opts.continue_final_message) {
        const auto* type = rf->get("type");
        const std::string t = type ? type->as_string_or("") : "";
        if (t == "json_object") {
            c->response = JsonGrammar::any_object();
        } else if (const auto* js = rf->get("json_schema"); js && js->is_object()) {
            if (const auto* sch = js->get("schema"); sch && sch->is_object()) c->response = JsonGrammar::compile(*sch);
        }
        const int32_t last = req.prompt_ids.empty() ? -1 : req.prompt_ids.back();
        c->starts_in_think = last == sp.think;
        c->think_allowed = last != sp.think_end;
    }
    if (c->tool_args.empty() && !c->response) return nullptr;
    return c;
}

// OpenAI `tool_choice: "required"` / Anthropic `"any"` or a named function
// cannot be expressed by the Mistral v15 chat template alone; steer the final
// turn without altering the cached system/tools prefix.
void apply_forced_tool_choice_directive(std::vector<ChatMessage>& messages,
                                        bool required, const std::string& name) {
    if (!required && name.empty()) return;
    std::string directive = !name.empty()
        ? "You must respond by calling the " + name + " tool. Do not reply with plain text."
        : "You must respond by calling one of the provided tools. Do not reply with plain text.";
    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
        if (it->role == "user" || it->role == "tool") {
            if (!it->content.empty()) it->content += "\n\n";
            it->content += directive;
            return;
        }
    }
    messages.push_back(ChatMessage{"user", directive, "", {}, ""});
}

// ---------------------------------------------------------------------------
// JSON Serialization Helpers
// ---------------------------------------------------------------------------

void append_json_escaped(std::string& out, std::string_view s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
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
}

std::string json_quote(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    append_json_escaped(out, s);
    return out;
}

// vLLM-style per-choice `stop_reason` (not part of the OpenAI spec): names the engine-side
// cause when `finish_reason: "stop"` was not a model EOS. Empty when OpenAI-compatible
// clients should see nothing (a matched stop sequence takes precedence over the guard).
std::string guard_stop_reason_json(const GenerationStats& st, bool seq_stopped) {
    if (st.cancelled || seq_stopped || st.finish_reason != "stop" || !st.rep_guard_stopped) return {};
    return ",\"stop_reason\":\"repetition_guard\"";
}

// Prometheus text exposition escapes \, " and newline inside label values.
std::string prom_escape_label(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"':  out += "\\\""; break;
            case '\n': out += "\\n"; break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

void serialize_json_value(const json::Value& v, std::string& out) {
    switch (v.type) {
        case json::Type::Null:
            out += "null";
            break;
        case json::Type::Bool:
            out += v.b_val ? "true" : "false";
            break;
        case json::Type::Int:
            out += std::to_string(v.i_val);
            break;
        case json::Type::Float: {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", v.f_val);
            out += buf;
            break;
        }
        case json::Type::String:
            append_json_escaped(out, v.s_val);
            break;
        case json::Type::Array:
            out.push_back('[');
            for (size_t i = 0; i < v.a_val.size(); ++i) {
                if (i > 0) out += ", ";
                serialize_json_value(v.a_val[i], out);
            }
            out.push_back(']');
            break;
        case json::Type::Object: {
            out.push_back('{');
            std::vector<std::string> keys;
            keys.reserve(v.o_val.size());
            for (const auto& kv : v.o_val) keys.push_back(kv.first);
            std::sort(keys.begin(), keys.end());
            for (size_t i = 0; i < keys.size(); ++i) {
                if (i > 0) out += ", ";
                append_json_escaped(out, keys[i]);
                out += ": ";
                serialize_json_value(v.o_val.at(keys[i]), out);
            }
            out.push_back('}');
            break;
        }
    }
}

std::string to_json_string(const json::Value& v) {
    std::string out;
    serialize_json_value(v, out);
    return out;
}

// ---------------------------------------------------------------------------
// Zero-KL Prompt-Stability (`--canonical-tools`) & Cache-Debug Hooks
// ---------------------------------------------------------------------------

// Runtime/env opt-in for canonical tool JSON key & array ordering.
// Wire `chonk::set_canonical_tools_enabled(cfg.canonical_tools)` from `main.cpp`
// once `bool canonical_tools = false;` is added to `HttpServerConfig` in `http_server.hpp`,
// or enable via `SPARK_CANONICAL_TOOLS=1`.
std::atomic<int> g_canonical_tools_override{-1}; // -1 = consult env, 0 = off, 1 = on

std::mutex g_prefix_probe_mu;
std::function<int32_t(const std::vector<int32_t>&)> g_prefix_probe_fn;

bool canonical_tools_enabled() {
    const int ov = g_canonical_tools_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const char* env = std::getenv("SPARK_CANONICAL_TOOLS");
    if (!env || !*env) return false;
    return std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 ||
           std::strcmp(env, "TRUE") == 0 || std::strcmp(env, "yes") == 0;
}

int32_t probe_prefix_match_tokens(const std::vector<int32_t>& prompt_ids) {
    std::function<int32_t(const std::vector<int32_t>&)> fn;
    {
        std::lock_guard<std::mutex> lk(g_prefix_probe_mu);
        fn = g_prefix_probe_fn;
    }
    if (!fn || prompt_ids.empty()) return 0;
    return std::max<int32_t>(0, fn(prompt_ids));
}

// Recursively serialize JSON with lexicographically sorted object keys, stripping
// transport-only `cache_control` metadata and sorting string-only JSON Schema
// `required` arrays for bit-exact, zero-KL prompt prefix stability.
void canonicalize_json_keys(const json::Value& v, std::string& out, bool sort_string_array = false) {
    switch (v.type) {
        case json::Type::Null:
            out += "null";
            break;
        case json::Type::Bool:
            out += v.b_val ? "true" : "false";
            break;
        case json::Type::Int:
            out += std::to_string(v.i_val);
            break;
        case json::Type::Float: {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", v.f_val);
            out += buf;
            break;
        }
        case json::Type::String:
            append_json_escaped(out, v.s_val);
            break;
        case json::Type::Array: {
            out.push_back('[');
            bool all_strings = sort_string_array && !v.a_val.empty();
            if (all_strings) {
                for (const auto& elem : v.a_val) {
                    if (!elem.is_string()) { all_strings = false; break; }
                }
            }
            if (all_strings) {
                std::vector<std::string_view> strs;
                strs.reserve(v.a_val.size());
                for (const auto& elem : v.a_val) strs.push_back(elem.s_val);
                std::sort(strs.begin(), strs.end());
                for (size_t i = 0; i < strs.size(); ++i) {
                    if (i > 0) out += ", ";
                    append_json_escaped(out, strs[i]);
                }
            } else {
                for (size_t i = 0; i < v.a_val.size(); ++i) {
                    if (i > 0) out += ", ";
                    canonicalize_json_keys(v.a_val[i], out, false);
                }
            }
            out.push_back(']');
            break;
        }
        case json::Type::Object: {
            out.push_back('{');
            std::vector<std::string> keys;
            keys.reserve(v.o_val.size());
            for (const auto& kv : v.o_val) {
                if (kv.first == "cache_control") continue; // Strip transport-only cache metadata
                keys.push_back(kv.first);
            }
            std::sort(keys.begin(), keys.end());
            for (size_t i = 0; i < keys.size(); ++i) {
                if (i > 0) out += ", ";
                append_json_escaped(out, keys[i]);
                out += ": ";
                const bool sort_req = (keys[i] == "required");
                canonicalize_json_keys(v.o_val.at(keys[i]), out, sort_req);
            }
            out.push_back('}');
            break;
        }
    }
}

std::string canonicalize_json_keys(const json::Value& v) {
    std::string out;
    canonicalize_json_keys(v, out, false);
    return out;
}

std::string extract_openai_tool_name(const json::Value& tool) {
    if (!tool.is_object()) return {};
    if (const auto* fn = tool.get("function"); fn && fn->is_object()) {
        if (const auto* nm = fn->get("name"); nm && nm->is_string()) return nm->s_val;
    }
    if (const auto* nm = tool.get("name"); nm && nm->is_string()) return nm->s_val;
    return {};
}

std::string canonicalize_openai_tools_array(const std::vector<json::Value>& tools_arr) {
    std::vector<size_t> order(tools_arr.size());
    for (size_t i = 0; i < tools_arr.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return extract_openai_tool_name(tools_arr[a]) < extract_openai_tool_name(tools_arr[b]);
    });
    std::string out = "[";
    for (size_t i = 0; i < order.size(); ++i) {
        if (i > 0) out += ", ";
        canonicalize_json_keys(tools_arr[order[i]], out, false);
    }
    out.push_back(']');
    return out;
}

// Anthropic `cache_control: {"type": "ephemeral"}` block boundary metadata (zero PII).
struct AnthropicCacheControlBreakpoint {
    enum class Scope : uint8_t { Tools, System, MessageBlock };
    Scope scope = Scope::MessageBlock;
    size_t message_index = 0;
    size_t char_offset = 0;
    std::string ttl; // optional "5m" / "1h"
};

bool parse_cache_control_ephemeral(const json::Value& obj, std::string& out_ttl) {
    out_ttl.clear();
    if (!obj.is_object()) return false;
    const auto* cc = obj.get("cache_control");
    if (!cc || !cc->is_object()) return false;
    const auto* t = cc->get("type");
    if (!t || !t->is_string() || t->s_val != "ephemeral") return false;
    if (const auto* ttl = cc->get("ttl"); ttl && ttl->is_string()) {
        out_ttl = ttl->s_val;
    }
    return true;
}

// Resolve parsed Anthropic `cache_control` breakpoints onto prompt token boundary
// positions (pure integer token offsets; zero PII).
std::vector<uint32_t> resolve_cache_control_token_boundaries(
    const std::vector<int32_t>& prompt_ids,
    const SpecialTokenIds& sp,
    const std::vector<AnthropicCacheControlBreakpoint>& breakpoints) {
    std::vector<uint32_t> out;
    if (prompt_ids.empty() || breakpoints.empty()) return out;

    uint32_t tools_end_pos = 0u;
    uint32_t sys_end_pos   = 0u;
    std::vector<uint32_t> turn_boundaries;
    for (uint32_t i = 0u; i < static_cast<uint32_t>(prompt_ids.size()); ++i) {
        const int32_t tok = prompt_ids[i];
        if (tok == sp.available_tools_end && tools_end_pos == 0u) tools_end_pos = i + 1u;
        else if (tok == sp.system_prompt_end && sys_end_pos == 0u) sys_end_pos = i + 1u;
        else if (tok == sp.inst_end || tok == sp.tool_results_end || tok == sp.eos) {
            turn_boundaries.push_back(i + 1u);
        }
    }

    for (const auto& bp : breakpoints) {
        if (bp.scope == AnthropicCacheControlBreakpoint::Scope::Tools && tools_end_pos > 0u) {
            out.push_back(tools_end_pos);
        } else if (bp.scope == AnthropicCacheControlBreakpoint::Scope::System && sys_end_pos > 0u) {
            out.push_back(sys_end_pos);
        } else if (bp.scope == AnthropicCacheControlBreakpoint::Scope::MessageBlock && !turn_boundaries.empty()) {
            const size_t idx = std::min(bp.message_index, turn_boundaries.size() - 1u);
            out.push_back(turn_boundaries[idx]);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// Format zero-PII prefix-cache debug response headers.
std::string format_spark_cache_headers(int32_t prefix_match_tokens,
                                       int32_t cached_tokens,
                                       size_t cache_control_blocks = 0) {
    const int32_t pm = std::max<int32_t>(0, prefix_match_tokens);
    const int32_t ct = std::max<int32_t>(0, cached_tokens);
    std::string h;
    h.reserve(160);
    h += "X-Spark-Prefix-Match-Tokens: " + std::to_string(pm) + "\r\n";
    h += "X-Spark-Cached-Tokens: " + std::to_string(ct) + "\r\n";
    if (cache_control_blocks > 0) {
        h += "X-Spark-Cache-Control-Blocks: " + std::to_string(cache_control_blocks) + "\r\n";
    }
    h += "Access-Control-Expose-Headers: X-Spark-Prefix-Match-Tokens, X-Spark-Cached-Tokens, X-Spark-Cache-Control-Blocks\r\n";
    return h;
}

// ---------------------------------------------------------------------------
// Low-Level Socket I/O Helpers
// ---------------------------------------------------------------------------

// Portable non-blocking TCP peer disconnect detector (Linux + macOS).
// Detects peer FIN/EOF (`POLLRDHUP` / `recv(..., MSG_PEEK | MSG_DONTWAIT) == 0`) and
// hard socket errors (`POLLHUP | POLLERR | POLLNVAL` or non-EAGAIN recv error) without
// consuming unread bytes or misclassifying pipelined HTTP data (`recv > 0`).
bool is_client_disconnected(int fd) {
    if (fd < 0) return false;
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
#ifdef POLLRDHUP
    pfd.events |= POLLRDHUP;
#endif
    int rc = ::poll(&pfd, 1, 0);
    if (rc < 0) {
        return errno != EINTR;
    }
    if (rc == 0) return false;
    short err_mask = POLLHUP | POLLERR | POLLNVAL;
#ifdef POLLRDHUP
    err_mask |= POLLRDHUP;
#endif
    if (pfd.revents & err_mask) return true;
    if (pfd.revents & POLLIN) {
        char peek_byte = 0;
        ssize_t n = ::recv(fd, &peek_byte, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true; // Peer sent FIN (EOF)
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
            return true; // Hard socket error (e.g. ECONNRESET)
        }
    }
    return false;
}

bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
#ifdef MSG_NOSIGNAL
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
#else
        ssize_t n = ::send(fd, data + sent, len - sent, 0);
#endif
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_all(int fd, std::string_view s) {
    return send_all(fd, s.data(), s.size());
}

bool send_http_response(int fd, int status_code, const char* status_text,
                        const char* content_type, std::string_view body,
                        std::string_view extra_headers = {}, bool allow_cors = true) {
    std::string hdr;
    hdr.reserve(256 + extra_headers.size() + body.size());
    hdr += "HTTP/1.1 " + std::to_string(status_code) + " " + status_text + "\r\n";
    hdr += "Content-Type: ";
    hdr += content_type;
    hdr += "\r\n";
    hdr += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    if (!extra_headers.empty()) {
        hdr.append(extra_headers.data(), extra_headers.size());
    }
    if (allow_cors) {
        hdr += "Access-Control-Allow-Origin: *\r\n";
        hdr += "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n";
        hdr += "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
    }
    hdr += "Connection: close\r\n\r\n";
    hdr.append(body.data(), body.size());
    return send_all(fd, hdr);
}

void send_json_error(int fd, int status, const char* status_text,
                     const char* err_type, std::string_view msg, const char* code = nullptr,
                     std::string_view extra_headers = {}) {
    std::string body = "{\"error\":{\"message\":";
    append_json_escaped(body, msg);
    body += ",\"type\":";
    append_json_escaped(body, err_type);
    if (code) {
        body += ",\"code\":";
        append_json_escaped(body, code);
    }
    body += "}}";
    send_http_response(fd, status, status_text, "application/json", body, extra_headers);
}

void send_anthropic_error(int fd, int status, const char* status_text,
                          const char* err_type, std::string_view msg,
                          std::string_view extra_headers = {}) {
    std::string body = "{\"type\":\"error\",\"error\":{\"type\":";
    append_json_escaped(body, err_type);
    body += ",\"message\":";
    append_json_escaped(body, msg);
    body += "}}";
    send_http_response(fd, status, status_text, "application/json", body, extra_headers);
}

// OpenAI error `type`/`code` of a failed generation, shared by the HTTP and SSE error payloads
// so streaming and non-streaming clients receive the same classification.
const char* openai_generation_error_type(const GenerationStats& stats) {
    return stats.client_error ? "invalid_request_error" : "server_error";
}

const char* openai_generation_error_code(const GenerationStats& stats) {
    return stats.client_error ? "invalid_request" : "internal_error";
}

void send_generation_json_error(int fd, const GenerationStats& stats) {
    if (stats.client_error) {
        send_json_error(fd, 400, "Bad Request", openai_generation_error_type(stats), stats.error,
                        openai_generation_error_code(stats));
    } else {
        send_json_error(fd, 500, "Internal Server Error", openai_generation_error_type(stats), stats.error,
                        openai_generation_error_code(stats));
    }
}

void send_generation_anthropic_error(int fd, const GenerationStats& stats) {
    if (stats.client_error) {
        send_anthropic_error(fd, 400, "Bad Request", "invalid_request_error", stats.error);
    } else {
        send_anthropic_error(fd, 500, "Internal Server Error", "api_error", stats.error);
    }
}

std::string openai_stream_error_payload(const GenerationStats& stats) {
    return "{\"error\":{\"message\":" + json_quote(stats.error) +
           ",\"type\":\"" + openai_generation_error_type(stats) +
           "\",\"code\":\"" + openai_generation_error_code(stats) + "\"}}";
}

std::string anthropic_stream_error_payload(const GenerationStats& stats) {
    const char* err_type = stats.client_error ? "invalid_request_error" : "api_error";
    return "{\"type\":\"error\",\"error\":{\"type\":\"" + std::string(err_type) +
           "\",\"message\":" + json_quote(stats.error) + "}}";
}

bool begin_sse_response(int fd, std::string_view extra_headers = {}) {
    if (extra_headers.empty()) {
        static constexpr const char kSseHdr[] =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "X-Accel-Buffering: no\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n"
            "Connection: close\r\n\r\n";
        return send_all(fd, kSseHdr, sizeof(kSseHdr) - 1);
    }
    std::string hdr;
    hdr.reserve(320 + extra_headers.size());
    hdr += "HTTP/1.1 200 OK\r\n";
    hdr += "Content-Type: text/event-stream; charset=utf-8\r\n";
    hdr += "Cache-Control: no-cache\r\n";
    hdr += "X-Accel-Buffering: no\r\n";
    hdr.append(extra_headers.data(), extra_headers.size());
    hdr += "Access-Control-Allow-Origin: *\r\n";
    hdr += "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n";
    hdr += "Connection: close\r\n\r\n";
    return send_all(fd, hdr);
}

bool send_sse_data(int fd, std::string_view json_payload) {
    std::string frame;
    frame.reserve(json_payload.size() + 10);
    frame += "data: ";
    frame.append(json_payload.data(), json_payload.size());
    frame += "\n\n";
    return send_all(fd, frame);
}

bool send_anthropic_sse(int fd, std::string_view event_name, std::string_view json_payload) {
    std::string frame;
    frame.reserve(event_name.size() + json_payload.size() + 20);
    frame += "event: ";
    frame.append(event_name.data(), event_name.size());
    frame += "\ndata: ";
    frame.append(json_payload.data(), json_payload.size());
    frame += "\n\n";
    return send_all(fd, frame);
}

std::string to_lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

std::string_view trim_ascii_ws(std::string_view sv) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) sv.remove_prefix(1);
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t')) sv.remove_suffix(1);
    return sv;
}

bool constant_time_equals(std::string_view a, std::string_view b) {
    const size_t max_len = std::max(a.size(), b.size());
    volatile unsigned char diff = (a.size() == b.size()) ? 0u : 1u;
    for (size_t i = 0; i < max_len; ++i) {
        const unsigned char ca = (i < a.size()) ? static_cast<unsigned char>(a[i]) : 0u;
        const unsigned char cb = (i < b.size()) ? static_cast<unsigned char>(b[i]) : 0u;
        diff = static_cast<unsigned char>(diff | static_cast<unsigned char>(ca ^ cb));
    }
    return diff == 0u;
}

enum class ChunkedStatus {
    Incomplete,
    Complete,
    Invalid,
    TooLarge,
};

bool parse_chunk_size_hex(std::string_view sv, size_t& out_len) {
    size_t semi = sv.find(';');
    if (semi != std::string_view::npos) {
        sv = sv.substr(0, semi);
        // RFC 9112 §7.1.1 allows optional BWS (SP / HTAB) before ';'.
        while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t')) {
            sv.remove_suffix(1);
        }
    }
    if (sv.empty()) return false;
    size_t val = 0;
    for (char c : sv) {
        size_t d = 0;
        if (c >= '0' && c <= '9')      d = static_cast<size_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<size_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = static_cast<size_t>(c - 'A' + 10);
        else return false;
        if (val > (std::numeric_limits<size_t>::max() - d) / 16) return false;
        val = val * 16 + d;
    }
    out_len = val;
    return true;
}

struct ChunkedBodyDecoder {
    size_t raw_pos = 0;
    size_t trailer_bytes = 0;
    bool in_trailers = false;

    static constexpr size_t kMaxSizeLineBytes = 4096;
    static constexpr size_t kMaxTrailerBytes  = 65536;

    ChunkedStatus feed(const std::string& raw, std::string& out, size_t max_body_bytes) {
        while (!in_trailers) {
            size_t crlf = raw.find("\r\n", raw_pos);
            if (crlf == std::string::npos) {
                if (raw.size() - raw_pos > kMaxSizeLineBytes) return ChunkedStatus::Invalid;
                return ChunkedStatus::Incomplete;
            }
            if (crlf - raw_pos > kMaxSizeLineBytes) return ChunkedStatus::Invalid;
            size_t chunk_len = 0;
            if (!parse_chunk_size_hex(std::string_view(raw.data() + raw_pos, crlf - raw_pos), chunk_len)) {
                return ChunkedStatus::Invalid;
            }
            const size_t data_pos = crlf + 2;
            if (chunk_len == 0) {
                raw_pos = data_pos;
                in_trailers = true;
                break;
            }
            if (chunk_len > max_body_bytes || out.size() > max_body_bytes - chunk_len) {
                return ChunkedStatus::TooLarge;
            }
            const size_t avail = raw.size() - data_pos;
            if (avail < chunk_len || (avail - chunk_len) < 2) {
                return ChunkedStatus::Incomplete;
            }
            if (raw[data_pos + chunk_len] != '\r' || raw[data_pos + chunk_len + 1] != '\n') {
                return ChunkedStatus::Invalid;
            }
            out.append(raw, data_pos, chunk_len);
            raw_pos = data_pos + chunk_len + 2;
        }

        while (in_trailers) {
            size_t crlf = raw.find("\r\n", raw_pos);
            if (crlf == std::string::npos) {
                const size_t rem = raw.size() - raw_pos;
                if (rem > kMaxTrailerBytes || trailer_bytes > kMaxTrailerBytes - rem) {
                    return ChunkedStatus::Invalid;
                }
                return ChunkedStatus::Incomplete;
            }
            const size_t line_bytes = (crlf - raw_pos) + 2;
            if (line_bytes > kMaxTrailerBytes || trailer_bytes > kMaxTrailerBytes - line_bytes) {
                return ChunkedStatus::Invalid;
            }
            trailer_bytes += line_bytes;
            if (crlf == raw_pos) {
                raw_pos = crlf + 2;
                return ChunkedStatus::Complete;
            }
            raw_pos = crlf + 2;
        }
        return ChunkedStatus::Incomplete;
    }
};

bool send_100_continue(int fd) {
    static constexpr std::string_view msg = "HTTP/1.1 100 Continue\r\n\r\n";
    return send_all(fd, msg);
}

// Returns >0 bytes read, 0 on clean EOF, -1 on error, -2 on timeout.
ssize_t recv_with_timeout(int fd, char* buf, size_t len, int timeout_ms) {
    if (timeout_ms <= 0) {
        while (true) {
            ssize_t n = ::recv(fd, buf, len, 0);
            if (n < 0 && errno == EINTR) continue;
            return n;
        }
    }
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
    while (true) {
        int rc = ::poll(&pfd, 1, timeout_ms);
        if (rc < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (rc == 0) return -2;
        if (pfd.revents & POLLIN) {
            ssize_t n = ::recv(fd, buf, len, 0);
            if (n < 0 && errno == EINTR) continue;
            return n;
        }
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return 0;
        return -1;
    }
}

// status_out: 0=EOF/unclassified, 400=bad request, 408=timeout, 413=payload too large
bool read_http_request(int fd, HttpRequest& req, size_t max_body_bytes,
                       int timeout_ms = 0, int* status_out = nullptr) {
    if (status_out) *status_out = 0;
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];

    auto read_chunk = [&]() -> ssize_t {
        return recv_with_timeout(fd, tmp, sizeof(tmp), timeout_ms);
    };

    size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        if (buf.size() > 65536) { if (status_out) *status_out = 400; return false; }
        ssize_t n = read_chunk();
        if (n == -2) { if (status_out) *status_out = 408; return false; }
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        buf.append(tmp, static_cast<size_t>(n));
        header_end = buf.find("\r\n\r\n");
    }

    // Parse request line
    size_t line_end = buf.find("\r\n");
    if (line_end == std::string::npos) return false;
    std::string req_line = buf.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = req_line.substr(0, sp1);
    std::string target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = target.find('?');
    if (qpos != std::string::npos) {
        req.path = target.substr(0, qpos);
        req.query = target.substr(qpos + 1);
    } else {
        req.path = target;
    }

    // Parse headers
    size_t p = line_end + 2;
    while (p < header_end) {
        size_t eol = buf.find("\r\n", p);
        if (eol == std::string::npos || eol > header_end) break;
        size_t colon = buf.find(':', p);
        if (colon != std::string::npos && colon < eol) {
            std::string k = to_lower_ascii(std::string_view(buf.data() + p, colon - p));
            size_t vs = colon + 1;
            while (vs < eol && (buf[vs] == ' ' || buf[vs] == '\t')) ++vs;
            size_t ve = eol;
            while (ve > vs && (buf[ve - 1] == ' ' || buf[ve - 1] == '\t')) --ve;
            req.headers[std::move(k)] = buf.substr(vs, ve - vs);
        }
        p = eol + 2;
    }

    const size_t body_start = header_end + 4;
    std::string body_raw = buf.substr(body_start);

    auto expect_it = req.headers.find("expect");
    if (expect_it != req.headers.end() &&
        to_lower_ascii(expect_it->second).find("100-continue") != std::string::npos) {
        if (!send_100_continue(fd)) return false;
    }

    auto te_it = req.headers.find("transfer-encoding");
    bool is_chunked = (te_it != req.headers.end()
                       && to_lower_ascii(te_it->second).find("chunked") != std::string::npos);

    if (is_chunked) {
        req.body.clear();
        ChunkedBodyDecoder decoder;
        size_t total_wire_bytes = body_raw.size();
        const size_t max_wire_bytes =
            (max_body_bytes <= (std::numeric_limits<size_t>::max() - 65536) / 2)
                ? (max_body_bytes * 2 + 65536)
                : std::numeric_limits<size_t>::max();
        while (true) {
            ChunkedStatus st = decoder.feed(body_raw, req.body, max_body_bytes);
            if (st == ChunkedStatus::Complete) return true;
            if (st == ChunkedStatus::TooLarge) { if (status_out) *status_out = 413; return false; }
            if (st == ChunkedStatus::Invalid)  { if (status_out) *status_out = 400; return false; }
            if (decoder.raw_pos > 0) {
                body_raw.erase(0, decoder.raw_pos);
                decoder.raw_pos = 0;
            }
            if (total_wire_bytes >= max_wire_bytes) { if (status_out) *status_out = 413; return false; }
            ssize_t n = read_chunk();
            if (n == -2) { if (status_out) *status_out = 408; return false; }
            if (n <= 0) {
                if (n < 0 && errno == EINTR) continue;
                if (status_out) *status_out = 400;
                return false;
            }
            const size_t got = static_cast<size_t>(n);
            if (got > max_wire_bytes - total_wire_bytes) { if (status_out) *status_out = 413; return false; }
            total_wire_bytes += got;
            body_raw.append(tmp, got);
        }
    }

    size_t content_length = 0;
    auto cl_it = req.headers.find("content-length");
    if (cl_it != req.headers.end()) {
        try {
            size_t consumed = 0;
            content_length = static_cast<size_t>(std::stoull(cl_it->second, &consumed));
            if (consumed != cl_it->second.size()) throw std::invalid_argument("trailing");
        } catch (...) {
            if (status_out) *status_out = 400;
            return false;
        }
    }
    if (content_length > max_body_bytes) { if (status_out) *status_out = 413; return false; }

    while (body_raw.size() < content_length) {
        ssize_t n = read_chunk();
        if (n == -2) { if (status_out) *status_out = 408; return false; }
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        body_raw.append(tmp, static_cast<size_t>(n));
    }
    if (body_raw.size() > content_length) {
        body_raw.resize(content_length);
    }
    req.body = std::move(body_raw);
    return true;
}

// Extract text (and optional Anthropic `cache_control: {"type":"ephemeral"}`
// boundaries) from a string OR OpenAI/Anthropic array of content parts.
[[maybe_unused]] std::string extract_text_content(const json::Value& v) {
    if (v.is_string()) return v.s_val;
    if (v.is_array()) {
        std::string out;
        for (const auto& part : v.a_val) {
            if (part.is_string()) {
                out += part.s_val;
            } else if (part.is_object()) {
                std::string ptype = part.has("type") ? part.at("type").as_string_or("") : "";
                if (ptype == "text" && part.has("text")) {
                    out += part.at("text").as_string_or("");
                }
            }
        }
        return out;
    }
    return {};
}

// Parse a single multimodal image block (OpenAI `image_url` or Anthropic `image`).
bool parse_image_content_part(const json::Value& part, size_t text_offset, ImageAttachment& img_out) {
    if (!part.is_object()) return false;
    std::string ptype = part.has("type") ? part.at("type").as_string_or("") : "";
    if (ptype == "image_url") {
        const auto* iu = part.get("image_url");
        if (!iu) return false;
        std::string url;
        if (iu->is_string()) {
            url = iu->s_val;
        } else if (iu->is_object() && iu->has("url")) {
            url = iu->at("url").as_string_or("");
        }
        if (url.empty()) return false;
        img_out = ImageAttachment{};
        parse_image_data_uri(url, img_out);
        img_out.text_char_offset = text_offset;
        return true;
    }
    if (ptype == "image") {
        const auto* src = part.get("source");
        if (!src || !src->is_object()) return false;
        std::string stype = src->has("type") ? src->at("type").as_string_or("") : "";
        img_out = ImageAttachment{};
        img_out.text_char_offset = text_offset;
        if (stype == "base64") {
            img_out.media_type = src->has("media_type") ? src->at("media_type").as_string_or("image/png") : "image/png";
            img_out.data_base64 = src->has("data") ? src->at("data").as_string_or("") : "";
            return !img_out.data_base64.empty();
        }
        if (stype == "url") {
            std::string url = src->has("url") ? src->at("url").as_string_or("") : "";
            if (url.empty()) return false;
            parse_image_data_uri(url, img_out);
            return true;
        }
    }
    return false;
}

// Extract interleaved text and multimodal images from string OR OpenAI/Anthropic content array.
void extract_content_and_images(const json::Value& v,
                                std::string& text_out,
                                std::vector<ImageAttachment>& images_out) {
    if (v.is_string()) {
        text_out += v.s_val;
        return;
    }
    if (!v.is_array()) return;
    for (const auto& part : v.a_val) {
        if (part.is_string()) {
            text_out += part.s_val;
        } else if (part.is_object()) {
            std::string ptype = part.has("type") ? part.at("type").as_string_or("") : "";
            if (ptype == "text" && part.has("text")) {
                text_out += part.at("text").as_string_or("");
            } else {
                ImageAttachment img;
                if (parse_image_content_part(part, text_out.size(), img)) {
                    images_out.push_back(std::move(img));
                }
            }
        }
    }
}

void collect_prompt_images(const std::vector<ChatMessage>& messages,
                           const std::vector<FormattedImageSpan>& spans,
                           std::vector<ImageAttachment>& out_images) {
    out_images.clear();
    out_images.reserve(spans.size());
    for (const auto& sp : spans) {
        if (sp.message_index < messages.size() &&
            sp.image_index < messages[sp.message_index].images.size()) {
            out_images.push_back(messages[sp.message_index].images[sp.image_index]);
        }
    }
}

// Images are never fetched over the network: only base64 data URIs and bare base64 payloads are
// decoded. A URL scheme (which cannot occur inside base64) therefore marks an unsupported image.
// Returns a rejection message for the first such image, or nullptr when every image is inlinable.
const char* remote_image_url_error(const std::vector<ImageAttachment>& images) {
    for (const auto& img : images) {
        if (img.data_base64.empty() && img.url.find("://") != std::string::npos) {
            return "remote image URLs are not supported; inline the image as a base64 data URI";
        }
    }
    return nullptr;
}

// Parse OpenAI/Anthropic reasoning effort & thinking_budget fields cleanly.
void parse_reasoning_and_budget(const json::Value& root,
                                bool is_anthropic,
                                GenerationRequest& req) {
    bool thinking_disabled = false;
    bool has_effort = false;
    std::string raw_effort;

    // 1. Check `thinking` object (Anthropic or OpenAI-compat)
    if (const auto* th = root.get("thinking"); th && th->is_object()) {
        std::string ttype = th->has("type") ? th->at("type").as_string_or("") : "";
        if (ttype == "disabled") {
            thinking_disabled = true;
            req.sampling.thinking_budget = 0;
            req.sampling.reasoning_effort = "none";
            req.format_opts.reasoning_effort = "";
        } else if (ttype == "enabled" || ttype == "adaptive") {
            if (const auto* bt = th->get("budget_tokens"); bt && bt->is_number()) {
                int32_t budget = static_cast<int32_t>(bt->as_int(4096));
                req.sampling.thinking_budget = budget;
                if (is_anthropic) {
                    if (budget <= 1024) raw_effort = "low";
                    else if (budget >= 16384) raw_effort = "max";
                    else raw_effort = "high";
                    has_effort = true;
                }
            } else if (is_anthropic) {
                raw_effort = "high";
                has_effort = true;
            }
        }
    }

    // 2. Check explicit effort fields (OpenAI `reasoning_effort`, `chat_template_kwargs.reasoning_effort`,
    //    `extra_body.reasoning_effort`, Anthropic `output_config.effort`)
    const json::Value* ctk = root.get("chat_template_kwargs");
    if (ctk && ctk->is_object()) {
        const auto* et = ctk->get("enable_thinking");
        const auto* tk = ctk->get("thinking");
        if ((et && et->is_bool() && !et->b_val) || (tk && tk->is_bool() && !tk->b_val)) {
            thinking_disabled = true;
            req.sampling.thinking_budget = 0;
            req.sampling.reasoning_effort = "none";
            req.format_opts.reasoning_effort = "";
            req.format_opts.prefill_empty_think = true;
        }
    }

    if (!thinking_disabled) {
        std::string found_effort;
        if (const auto* v = root.get("reasoning_effort"); v && v->is_string()) {
            found_effort = v->s_val;
        } else if (ctk && ctk->is_object() && ctk->has("reasoning_effort") && ctk->at("reasoning_effort").is_string()) {
            found_effort = ctk->at("reasoning_effort").s_val;
        } else if (const auto* eb = root.get("extra_body"); eb && eb->is_object() &&
                   eb->has("reasoning_effort") && eb->at("reasoning_effort").is_string()) {
            found_effort = eb->at("reasoning_effort").s_val;
        } else if (const auto* oc = root.get("output_config"); oc && oc->is_object() &&
                   oc->has("effort") && oc->at("effort").is_string()) {
            found_effort = oc->at("effort").s_val;
        }

        if (!found_effort.empty()) {
            raw_effort = found_effort;
            has_effort = true;
        }

        if (has_effort) {
            req.sampling.reasoning_effort = raw_effort;
            std::string norm = normalize_mistral_v15_effort(raw_effort);
            req.format_opts.reasoning_effort = norm;
            if (norm.empty()) {
                thinking_disabled = true;
                if (req.sampling.thinking_budget < 0) req.sampling.thinking_budget = 0;
            }
        }
    }

    // 3. Explicit `thinking_budget` overrides: top-level, `sampling_params.thinking_budget`, `extra_body.thinking_budget`
    if (const auto* v = root.get("thinking_budget"); v && v->is_number()) {
        req.sampling.thinking_budget = static_cast<int32_t>(v->as_int(-1));
    } else if (const auto* sp = root.get("sampling_params"); sp && sp->is_object()) {
        if (const auto* tb = sp->get("thinking_budget"); tb && tb->is_number()) {
            req.sampling.thinking_budget = static_cast<int32_t>(tb->as_int(-1));
        }
    } else if (const auto* eb = root.get("extra_body"); eb && eb->is_object()) {
        if (const auto* tb = eb->get("thinking_budget"); tb && tb->is_number()) {
            req.sampling.thinking_budget = static_cast<int32_t>(tb->as_int(-1));
        }
    }

    if (req.sampling.thinking_budget == 0) {
        req.format_opts.reasoning_effort = "";
        req.format_opts.prefill_empty_think = true;
        if (req.sampling.reasoning_effort.empty()) req.sampling.reasoning_effort = "none";
    }
}

// Validate JSON string for Anthropic tool_use.input (must be JSON object).
std::string ensure_json_object(std::string_view raw) {
    size_t s = 0;
    while (s < raw.size() && (raw[s] == ' ' || raw[s] == '\t' || raw[s] == '\n' || raw[s] == '\r')) ++s;
    size_t e = raw.size();
    while (e > s && (raw[e - 1] == ' ' || raw[e - 1] == '\t' || raw[e - 1] == '\n' || raw[e - 1] == '\r')) --e;
    std::string_view trimmed = raw.substr(s, e - s);
    if (trimmed.size() >= 2 && trimmed.front() == '{' && trimmed.back() == '}') {
        try {
            auto parsed = json::parse(trimmed);
            if (parsed.is_object()) return std::string(trimmed);
        } catch (...) {
        }
    }
    return "{}";
}

} // namespace

// Runtime opt-in controls for `--canonical-tools` & prefix-match header probing
// (zero-PII; wire from `main.cpp` once `HttpServerConfig::canonical_tools` is added).
void set_canonical_tools_enabled(bool enabled) {
    g_canonical_tools_override.store(enabled ? 1 : 0, std::memory_order_relaxed);
}

bool get_canonical_tools_enabled() {
    return canonical_tools_enabled();
}

void set_prefix_match_probe_fn(std::function<int32_t(const std::vector<int32_t>&)> fn) {
    std::lock_guard<std::mutex> lk(g_prefix_probe_mu);
    g_prefix_probe_fn = std::move(fn);
}

// ---------------------------------------------------------------------------
// HttpServer Lifecycle & Metrics
// ---------------------------------------------------------------------------

HttpServer::HttpServer(const HttpServerConfig& cfg,
                       const TekkenTokenizer& tokenizer,
                       GenerateFn generate_fn)
    : cfg_(cfg),
      tokenizer_(tokenizer),
      generate_fn_(std::move(generate_fn)),
      scheduler_(nullptr),
      start_time_ms_(now_steady_ms()) {
    init_histograms();
}

HttpServer::HttpServer(const HttpServerConfig& cfg,
                       const TekkenTokenizer& tokenizer,
                       IRequestScheduler& scheduler)
    : cfg_(cfg),
      tokenizer_(tokenizer),
      generate_fn_(nullptr),
      scheduler_(&scheduler),
      start_time_ms_(now_steady_ms()) {
    cfg_.serialize_generation = false;
    init_histograms();
}

HttpServer::~HttpServer() {
    stop();
}

int HttpServer::start(std::string* err) {
    if (running_.load()) return bound_port_;

    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        if (err) *err = std::string("socket() failed: ") + std::strerror(errno);
        return -1;
    }

    int opt = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg_.port));
    if (cfg_.host.empty() || cfg_.host == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
        if (err) *err = "Invalid bind host IPv4 address: " + cfg_.host;
        ::close(listen_fd_);
        listen_fd_ = -1;
        return -1;
    }

    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        if (err) *err = std::string("bind() failed: ") + std::strerror(errno);
        ::close(listen_fd_);
        listen_fd_ = -1;
        return -1;
    }

    sockaddr_in bound{};
    socklen_t blen = sizeof(bound);
    if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
        bound_port_ = static_cast<int>(ntohs(bound.sin_port));
    } else {
        bound_port_ = cfg_.port;
    }

    if (::listen(listen_fd_, 128) < 0) {
        if (err) *err = std::string("listen() failed: ") + std::strerror(errno);
        ::close(listen_fd_);
        listen_fd_ = -1;
        return -1;
    }

    start_time_ms_ = now_steady_ms();
    running_.store(true);
    accept_thread_ = std::thread(&HttpServer::accept_loop, this);
    return bound_port_;
}

void HttpServer::wait() {
    if (accept_thread_.joinable()) {
        accept_thread_.join();
    }
}

void HttpServer::stop() {
    bool was_running = running_.exchange(false);
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (was_running && accept_thread_.joinable()) {
        accept_thread_.join();
    }
    // Wake any handler blocked in recv so stop() cannot hang on idle/partial clients.
    {
        std::lock_guard<std::mutex> lk(client_fds_mutex_);
        for (int cfd : client_fds_) ::shutdown(cfd, SHUT_RDWR);
    }
    // Wait cleanly for all active client handler threads to finish before destroying HttpServer
    std::unique_lock<std::mutex> lk(inflight_mutex_);
    inflight_cv_.wait(lk, [this]() { return inflight_handlers_ == 0; });
}

void HttpServer::prune_streams_locked(bool make_room) {
    const int64_t now = now_epoch_ms();
    for (auto it = streams_.begin(); it != streams_.end();) {
        const auto& snapshot = it->second.snapshot;
        const bool expired = !snapshot.active && snapshot.finished_at_ms > 0 &&
                             cfg_.stream_retention_ms >= 0 && now >= snapshot.finished_at_ms &&
                             now - snapshot.finished_at_ms > cfg_.stream_retention_ms;
        if (!it->second.delivering && expired) {
            if (last_stream_id_ == it->first) last_stream_id_.clear();
            it = streams_.erase(it);
        } else {
            ++it;
        }
    }

    // Keep the newest completed request when capacity eviction removes the
    // previous last_stream, rather than leaving the field empty.
    while (streams_.size() > cfg_.max_stream_records ||
           (make_room && streams_.size() >= cfg_.max_stream_records)) {
        auto oldest = streams_.end();
        for (auto it = streams_.begin(); it != streams_.end(); ++it) {
            const auto& snapshot = it->second.snapshot;
            if (snapshot.active || it->second.delivering) continue;
            if (oldest == streams_.end() ||
                snapshot.finished_at_ms < oldest->second.snapshot.finished_at_ms ||
                (snapshot.finished_at_ms == oldest->second.snapshot.finished_at_ms &&
                 snapshot.id < oldest->second.snapshot.id)) {
                oldest = it;
            }
        }
        if (oldest == streams_.end()) break;
        if (last_stream_id_ == oldest->first) last_stream_id_.clear();
        streams_.erase(oldest);
    }

    auto last = streams_.find(last_stream_id_);
    if (last != streams_.end() && !last->second.snapshot.active) return;
    last_stream_id_.clear();
    int64_t newest_finished = -1;
    for (const auto& entry : streams_) {
        const auto& snapshot = entry.second.snapshot;
        if (snapshot.active || snapshot.finished_at_ms <= 0) continue;
        if (newest_finished < 0 || snapshot.finished_at_ms > newest_finished ||
            (snapshot.finished_at_ms == newest_finished && snapshot.id > last_stream_id_)) {
            newest_finished = snapshot.finished_at_ms;
            last_stream_id_ = snapshot.id;
        }
    }
}

std::string HttpServer::begin_stream(const GenerationRequest& req) {
    if (!cfg_.enable_stream_telemetry) return "";
    std::lock_guard<std::mutex> lk(streams_mutex_);
    prune_streams_locked(true);
    const size_t active_count = static_cast<size_t>(std::count_if(
        streams_.begin(), streams_.end(), [](const auto& entry) {
            return entry.second.snapshot.active || entry.second.delivering;
        }));
    if (active_count >= cfg_.max_stream_records) return "";
    const std::string id = new_stream_id();
    auto& telemetry = streams_[id];
    telemetry = StreamTelemetry{};
    telemetry.started = std::chrono::steady_clock::now();
    auto& snapshot = telemetry.snapshot;
    snapshot.id = id;
    snapshot.model = utf8_bounded_prefix(req.model, 256);
    snapshot.active = true;
    snapshot.streaming = req.stream;
    snapshot.prompt_tokens = static_cast<int32_t>(req.prompt_ids.size());
    snapshot.max_tokens = req.sampling.max_tokens;
    snapshot.started_at_ms = now_epoch_ms();
    return id;
}

bool HttpServer::record_stream_token(const std::string& id, bool only_if_empty) {
    if (id.empty()) return false;
    std::lock_guard<std::mutex> lk(streams_mutex_);
    auto it = streams_.find(id);
    if (it == streams_.end() || !it->second.snapshot.active) return false;
    auto& telemetry = it->second;
    auto& snapshot = telemetry.snapshot;
    if (only_if_empty && snapshot.generated_tokens > 0) return false;
    ++snapshot.generated_tokens;
    if (!telemetry.has_first_token) {
        const auto now = std::chrono::steady_clock::now();
        telemetry.has_first_token = true;
        telemetry.first_token = now;
        snapshot.first_token_at_ms = now_epoch_ms();
        snapshot.ttft_ms = std::chrono::duration<double, std::milli>(now - telemetry.started).count();
        snapshot.state = "decode";
    }
    return true;
}

void HttpServer::begin_stream_delivery(const std::string& id) {
    if (id.empty()) return;
    std::lock_guard<std::mutex> lk(streams_mutex_);
    auto it = streams_.find(id);
    if (it == streams_.end() || !it->second.snapshot.active) return;
    it->second.snapshot.active = false;
    it->second.delivering = true;
}

void HttpServer::finish_stream(const std::string& id, const GenerationStats& stats) {
    if (id.empty()) return;
    std::lock_guard<std::mutex> lk(streams_mutex_);
    auto it = streams_.find(id);
    if (it == streams_.end()) return;
    auto& telemetry = it->second;
    auto& snapshot = telemetry.snapshot;
    snapshot.active = false;
    telemetry.delivering = false;
    snapshot.finished_at_ms = now_epoch_ms();
    snapshot.finish_reason = utf8_bounded_prefix(stats.finish_reason, 64);
    const bool failed = !stats.error.empty() || stats.finish_reason == "error";
    snapshot.state = failed ? "error" : stats.cancelled ? "cancelled" : "complete";
    if (stats.prompt_tokens > 0) snapshot.prompt_tokens = stats.prompt_tokens;
    snapshot.cached_tokens = std::clamp(stats.cached_prefix_tokens, 0, snapshot.prompt_tokens);
    if (stats.completion_tokens > 0) snapshot.generated_tokens = stats.completion_tokens;
    snapshot.ttft_ms = stats.ttft_ms >= 0.0 ? stats.ttft_ms : snapshot.ttft_ms;
    snapshot.prefill_ms = stats.prefill_ms;
    snapshot.decode_ms = stats.decode_ms;
    snapshot.queue_ms = stats.queue_ms;
    snapshot.e2e_ms = stats.e2e_ms;
    if (snapshot.generated_tokens > 0 && snapshot.decode_ms > 0.0) {
        snapshot.decode_tok_s = snapshot.generated_tokens / (snapshot.decode_ms / 1000.0);
    } else if (telemetry.has_first_token && snapshot.generated_tokens > 1) {
        const double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - telemetry.first_token).count();
        if (elapsed > 0.001) snapshot.decode_tok_s = (snapshot.generated_tokens - 1) / elapsed;
    }
    last_stream_id_ = id;
}

HttpServer::StreamTelemetrySnapshot HttpServer::stream_snapshot() {
    std::lock_guard<std::mutex> lk(streams_mutex_);
    prune_streams_locked();
    StreamTelemetrySnapshot out;
    const auto now = std::chrono::steady_clock::now();
    for (const auto& entry : streams_) {
        const auto& telemetry = entry.second;
        if (!telemetry.snapshot.active) continue;
        StreamSnapshot snapshot = telemetry.snapshot;
        if (telemetry.has_first_token && snapshot.generated_tokens > 1) {
            const double elapsed = std::chrono::duration<double>(now - telemetry.first_token).count();
            if (elapsed > 0.001) snapshot.decode_tok_s = (snapshot.generated_tokens - 1) / elapsed;
        }
        out.streams.push_back(snapshot);
    }
    std::sort(out.streams.begin(), out.streams.end(), [](const StreamSnapshot& a, const StreamSnapshot& b) {
        if (a.started_at_ms != b.started_at_ms) return a.started_at_ms < b.started_at_ms;
        return a.id < b.id;
    });
    auto last = streams_.find(last_stream_id_);
    if (last != streams_.end() && !last->second.snapshot.active) {
        out.has_last = true;
        out.last = last->second.snapshot;
    }
    return out;
}

HttpServer::StreamFinalizer::~StreamFinalizer() {
    if (!server_ || id_.empty() || !stats_) return;
    if (std::uncaught_exceptions() > 0 && stats_->error.empty()) {
        stats_->error = "generation failed";
        stats_->finish_reason = "error";
        stats_->cancelled = false;
    }
    server_->finish_stream(id_, *stats_);
}

void HttpServer::dispatch_generation(int fd,
                                     const GenerationRequest& req,
                                     const TokenEmitFn& emit_token,
                                     GenerationStats& stats,
                                     StreamFinalizer& stream_finalizer) {
    // Measure TTFT / e2e on the handler thread. Merge after the call returns:
    // RequestHandle::stream() overwrites stats_out with scheduler state, so
    // assigning ttft/e2e inside the emit wrapper would be lost on that path.
    const auto t0 = std::chrono::steady_clock::now();
    bool first_token = true;
    double ttft_ms = -1.0;
    ClientAliveFn is_alive = [this, fd]() -> bool {
        return running_.load(std::memory_order_relaxed) && !is_client_disconnected(fd);
    };
    const std::string& stream_id = stream_finalizer.id();
    if (!is_alive()) {
        stats.finish_reason = "stop";
        stats.cancelled = true;
        stats.e2e_ms = 0.0;
        return;
    }
    TokenEmitFn timed_emit = [&](int32_t id) -> bool {
        if (!is_alive()) return false;
        record_stream_token(stream_id);
        if (first_token) {
            first_token = false;
            ttft_ms = static_cast<double>(std::chrono::duration_cast<std::chrono::microseconds>(
                                              std::chrono::steady_clock::now() - t0).count()) / 1000.0;
        }
        if (!emit_token(id)) return false;
        return is_alive();
    };
    try {
        if (scheduler_ != nullptr) {
            // Concurrent non-blocking continuous batching path (NO gen_mutex_ lock!)
            scheduler_->submit_and_stream_request(req, timed_emit, stats, is_alive);
        } else {
            std::unique_lock<std::mutex> gen_lock(gen_mutex_, std::defer_lock);
            if (cfg_.serialize_generation) gen_lock.lock();
            if (generate_fn_ && is_alive()) {
                generate_fn_(req, timed_emit, stats);
            }
        }
    } catch (...) {
        if (stats.error.empty()) {
            stats.error = "generation failed";
            stats.finish_reason = "error";
            stats.cancelled = false;
        }
        throw;
    }
    stats.e2e_ms = static_cast<double>(std::chrono::duration_cast<std::chrono::microseconds>(
                                         std::chrono::steady_clock::now() - t0).count()) / 1000.0;
    if (!first_token) stats.ttft_ms = ttft_ms;
}

bool HttpServer::dispatch_prompt_logprobs(int fd,
                                          const std::vector<int32_t>& prompt_ids,
                                          PromptLogprobsResult& out) {
    ClientAliveFn is_alive = [this, fd]() -> bool {
        return running_.load(std::memory_order_relaxed) && !is_client_disconnected(fd);
    };
    if (!is_alive()) {
        out.ok = false;
        out.error = "Client disconnected";
        return false;
    }
    if (scheduler_ != nullptr) {
        return scheduler_->compute_prompt_logprobs(prompt_ids, out, is_alive);
    }
    if (prompt_logprobs_fn_) {
        std::unique_lock<std::mutex> gen_lock(gen_mutex_, std::defer_lock);
        if (cfg_.serialize_generation) gen_lock.lock();
        if (!is_alive()) {
            out.ok = false;
            out.error = "Client disconnected";
            return false;
        }
        return prompt_logprobs_fn_(prompt_ids, out);
    }
    out.ok = false;
    out.error = "Prompt logprobs not supported by this backend";
    return false;
}

double TokenCounters::record_prefill(int32_t prompt, int32_t cached, double ms) {
    if (prompt <= 0) return 0.0;
    cached = std::clamp<int32_t>(cached, 0, prompt);
    total_prompt_tokens += prompt;
    total_cached_prefix_tokens += cached;
    if (ms <= 0.0 || !std::isfinite(ms)) return 0.0;
    ++timed_prefills;
    total_prefill_ms += ms;
    computed_prefill_tokens += prompt - cached;
    return (prompt - cached) * 1000.0 / ms;
}

void HttpServer::init_histograms() {
    const std::vector<double> lat = {0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0,
                                     5.0, 10.0, 30.0, 60.0, 120.0, 300.0};
    const std::vector<double> toks = {1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096,
                                      8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576};
    ttft_seconds_.reset(lat);
    e2e_seconds_.reset(lat);
    queue_seconds_.reset(lat);
    prefill_seconds_.reset(lat);
    decode_seconds_.reset(lat);
    request_prompt_tokens_.reset(toks);
    request_generation_tokens_.reset(toks);
}

void HttpServer::record_metrics(const GenerationStats& st, const std::string& request_id) {
    const char* finish_reason = st.finish_reason.empty() ? "stop" : st.finish_reason.c_str();
    const char* metric_finish_reason =
        (st.cancelled && std::string_view(finish_reason) == "stop") ? "cancelled" : finish_reason;
    const int32_t prompt = std::max(0, st.prompt_tokens);
    const int32_t cached = std::min(prompt, std::max(0, st.cached_prefix_tokens));
    const int32_t completion = std::max(0, st.completion_tokens);
    std::string guard_note = st.rep_guard_stopped ? " rep_guard=stop"
                           : (st.think_guard_closed ? " think_guard=closed" : "");
    if (st.tool_calls_rejected > 0) guard_note += " tool_calls_rejected=" + std::to_string(st.tool_calls_rejected);
    if (request_log_enabled()) {
        std::fprintf(stderr,
                    "[spark.cu] req %s finish=%s prompt=%d completion=%d cached=%d "
                    "prefill_ms=%.2f decode_ms=%.2f ttft_ms=%.2f e2e_ms=%.2f queue_ms=%.2f "
                    "mtp_accepted=%d/%d%s\n",
                    request_id.empty() ? "-" : request_id.c_str(),
                    metric_finish_reason, prompt, completion, cached,
                    std::max(0.0, st.prefill_ms), std::max(0.0, st.decode_ms),
                    std::max(0.0, st.ttft_ms), std::max(0.0, st.e2e_ms), std::max(0.0, st.queue_ms),
                    st.mtp_accepted, st.mtp_proposed,
                    st.error.empty() ? guard_note.c_str() : " error");
    }
    std::lock_guard<std::mutex> lk(metrics_mutex_);
    total_requests_ += 1;
    const bool ok = st.error.empty() && st.finish_reason != "error" && !st.cancelled;
    if (ok) ++request_success_total_;
    ++finish_reason_counts_[metric_finish_reason];
    const double pf_tok_s = completed_tokens_.record_prefill(st.prompt_tokens, st.cached_prefix_tokens, st.prefill_ms);
    if (st.prompt_tokens > 0 && st.prefill_ms > 0.0 && std::isfinite(st.prefill_ms)) {
        last_prefill_tok_s_ = pf_tok_s;
    }
    completed_tokens_.total_completion_tokens += static_cast<uint64_t>(std::max(0, st.completion_tokens));
    total_mtp_proposed_ += static_cast<uint64_t>(std::max(0, st.mtp_proposed));
    total_mtp_accepted_ += static_cast<uint64_t>(std::max(0, st.mtp_accepted));
    // Prefill throughput (via TokenCounters::record_prefill) uses uncached
    // tokens: prefill_ms covers only computed chunks, so prompt_tokens /
    // prefill_ms would inflate throughput on cache hits.
    const bool prefill_measured = std::isfinite(st.prefill_ms) && st.prefill_ms >= 0.0;
    const bool decode_measured = std::isfinite(st.decode_ms) && st.decode_ms >= 0.0;
    const double prefill_ms = prefill_measured ? st.prefill_ms : 0.0;
    const double decode_ms = decode_measured ? st.decode_ms : 0.0;
    // Namespaced histogram (<ns>_request_prefill_time_seconds): measured
    // requests contribute an observation, including measured 0.0. Unmeasured
    // (-1) and non-finite values are skipped. The unlabelled
    // vllm:request_prefill_time_seconds summary _count/_sum in handle_metrics
    // comes from the merged TokenCounters snapshot (timed prefills only, live).
    // Separate names keep each family a single # TYPE in the exposition.
    if (prefill_measured) prefill_seconds_.observe(prefill_ms / 1000.0);
    if (decode_measured) decode_seconds_.observe(decode_ms / 1000.0);
    if (decode_ms > 0.0 && completion > 0) {
        total_decode_ms_ += decode_ms;
        decode_completion_tokens_ += static_cast<uint64_t>(completion);
        last_decode_tok_s_ = static_cast<double>(completion) / (decode_ms / 1000.0);
    }
    // TTFT/e2e are a paired latency view: observe both only for successful
    // requests. dispatch_generation always sets e2e_ms but sets ttft_ms only
    // after the first token, so recording on errors would diverge the two
    // histogram _count values (e2e counted, TTFT not) for pre-first-token
    // failures. Error requests still count in total_requests_/finish_reason.
    if (ok && st.ttft_ms >= 0.0) ttft_seconds_.observe(st.ttft_ms / 1000.0);
    if (ok && st.e2e_ms >= 0.0) e2e_seconds_.observe(st.e2e_ms / 1000.0);
    if (st.queue_ms >= 0.0) queue_seconds_.observe(st.queue_ms / 1000.0);
    if (prompt > 0) request_prompt_tokens_.observe(static_cast<double>(prompt));
    if (completion > 0) request_generation_tokens_.observe(static_cast<double>(completion));
}

MetricsSnapshot HttpServer::metrics_snapshot() const {
    MetricsSnapshot s;
    s.active_requests = active_requests_.load();
    if (scheduler_) {
        s.scheduler = scheduler_->telemetry();
        s.waiting_requests = scheduler_->waiting_count();
    }
    {
        std::lock_guard<std::mutex> lk(metrics_mutex_);
        s.total_requests = total_requests_;
        static_cast<TokenCounters&>(s) = completed_tokens_;
        s.request_success_total = request_success_total_;
        s.finish_reason_counts = finish_reason_counts_;
        s.total_mtp_proposed = total_mtp_proposed_;
        s.total_mtp_accepted = total_mtp_accepted_;
        s.total_prefill_seconds = s.total_prefill_ms / 1000.0;
        s.total_decode_seconds = total_decode_ms_ / 1000.0;
        s.last_decode_tok_s = last_decode_tok_s_;
        s.last_prefill_tok_s = last_prefill_tok_s_;
        s.avg_decode_tok_s = (total_decode_ms_ > 0.0)
                                 ? (static_cast<double>(decode_completion_tokens_) / (total_decode_ms_ / 1000.0))
                                 : 0.0;
        s.mtp_acceptance_rate = (total_mtp_proposed_ > 0)
                                    ? (static_cast<double>(total_mtp_accepted_) / static_cast<double>(total_mtp_proposed_))
                                    : 0.0;
        s.uptime_seconds = static_cast<double>(now_steady_ms() - start_time_ms_) / 1000.0;
        s.ttft_seconds = ttft_seconds_;
        s.e2e_seconds = e2e_seconds_;
        s.queue_seconds = queue_seconds_;
        s.prefill_seconds = prefill_seconds_;
        s.decode_seconds = decode_seconds_;
        s.request_prompt_tokens = request_prompt_tokens_;
        s.request_generation_tokens = request_generation_tokens_;
    }
    // Decode averages use completed requests only. Live counters already include
    // those requests, so replace the fallback instead of adding to it.
    if (scheduler_) scheduler_->snapshot_tokens(s);
    if (s.total_prefill_ms > 0.0) {
        s.avg_prefill_tok_s = s.computed_prefill_tokens * 1000.0 / s.total_prefill_ms;
        // Recompute from the merged (live) counters, not the completed fallback.
        s.total_prefill_seconds = s.total_prefill_ms / 1000.0;
    }
    if (kv_metrics_fn_) {
        KvPoolMetrics km = kv_metrics_fn_();
        s.kv_pool_used_tokens = km.kv_pool_used_tokens;
        s.kv_pool_total_tokens = km.kv_pool_total_tokens;
        s.prefix_cache_entries = km.prefix_cache_entries;
    }
    return s;
}

// ---------------------------------------------------------------------------
// Accept Loop & Connection Dispatch
// ---------------------------------------------------------------------------

void HttpServer::accept_loop() {
    // Isolate HTTP accept + all detached client handler threads onto P-cores [1..N-1],
    // leaving P-core 0 exclusively for ContinuousBatchScheduler GPU dispatch (zero-op on macOS).
    (void)pin_thread_to_http_pcores();

    while (running_.load()) {
        int lfd = listen_fd_;
        if (lfd < 0) break;
        pollfd pfd{};
        pfd.fd = lfd;
        pfd.events = POLLIN;
        int rc = ::poll(&pfd, 1, 25);
        if (rc <= 0) continue;
        if (!(pfd.revents & POLLIN)) continue;

        // Drain all simultaneously queued connections in a tight burst without extra poll sleeps.
        while (running_.load()) {
            sockaddr_in cli{};
            socklen_t clen = sizeof(cli);
            int cfd = ::accept(lfd, reinterpret_cast<sockaddr*>(&cli), &clen);
            if (cfd < 0) break;

            int nodelay = 1;
            ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
#ifdef SO_NOSIGPIPE
            int nosig = 1;
            ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
            {
                std::lock_guard<std::mutex> lk(inflight_mutex_);
                ++inflight_handlers_;
            }
            {
                std::lock_guard<std::mutex> lk(client_fds_mutex_);
                client_fds_.insert(cfd);
            }
            std::thread([this, cfd]() {
                try {
                    handle_client(cfd);
                } catch (...) {
                    // Never allow an uncaught exception in a detached worker thread to std::terminate() the server.
                }
                {
                    std::lock_guard<std::mutex> lk(client_fds_mutex_);
                    client_fds_.erase(cfd);
                }
                ::close(cfd);
                std::lock_guard<std::mutex> lk(inflight_mutex_);
                --inflight_handlers_;
                if (inflight_handlers_ == 0) {
                    inflight_cv_.notify_all();
                }
            }).detach();

            pollfd more{};
            more.fd = lfd;
            more.events = POLLIN;
            if (::poll(&more, 1, 0) <= 0 || !(more.revents & POLLIN)) {
                break;
            }
        }
    }
}

bool HttpServer::is_authorized(const HttpRequest& req) const {
    if (cfg_.api_key.empty()) return true;

    if (auto it = req.headers.find("authorization"); it != req.headers.end()) {
        std::string_view val = trim_ascii_ws(it->second);
        constexpr size_t kBearerLen = 6; // "bearer"
        if (val.size() > kBearerLen &&
            to_lower_ascii(val.substr(0, kBearerLen)) == "bearer" &&
            (val[kBearerLen] == ' ' || val[kBearerLen] == '\t')) {
            std::string_view token = trim_ascii_ws(val.substr(kBearerLen));
            if (constant_time_equals(token, cfg_.api_key)) return true;
        }
    }

    if (auto it = req.headers.find("x-api-key"); it != req.headers.end()) {
        std::string_view token = trim_ascii_ws(it->second);
        if (constant_time_equals(token, cfg_.api_key)) return true;
    }

    return false;
}

void HttpServer::handle_client(int client_fd) {
    HttpRequest req;
    int read_status = 0;
    if (!read_http_request(client_fd, req, cfg_.max_body_bytes, cfg_.read_timeout_ms, &read_status)) {
        if (read_status == 413) {
            send_json_error(client_fd, 413, "Payload Too Large", "invalid_request_error",
                            "request body exceeds max_body_bytes");
        } else if (read_status == 408) {
            send_json_error(client_fd, 408, "Request Timeout", "invalid_request_error",
                            "timed out reading request");
        } else if (read_status == 400) {
            send_json_error(client_fd, 400, "Bad Request", "invalid_request_error",
                            "malformed HTTP request");
        }
        return;
    }

    if (req.method == "OPTIONS" && req.path == "/v1/streams") {
        send_http_response(client_fd, 404, "Not Found", "application/json",
                           "{\"error\":\"not found\"}", "", false);
        return;
    }
    if (req.method == "OPTIONS") {
        send_http_response(client_fd, 204, "No Content", "text/plain", "");
        return;
    }

    if (req.method == "GET" && req.path == "/health") {
        handle_health(client_fd);
        return;
    }
    if (req.method == "GET" && req.path == "/metrics") {
        bool want_json = (req.query.find("format=json") != std::string::npos);
        auto it = req.headers.find("accept");
        if (it != req.headers.end() && it->second.find("application/json") != std::string::npos) {
            want_json = true;
        }
        handle_metrics(client_fd, want_json);
        return;
    }

    if (!cfg_.api_key.empty()) {
        const bool protected_path =
            (req.path.rfind("/v1/", 0) == 0) || (req.path == "/tokenize");
        if (protected_path && !is_authorized(req)) {
            if (req.path == "/v1/messages") {
                send_anthropic_error(client_fd, 401, "Unauthorized", "authentication_error",
                                     "Invalid or missing API key",
                                     "WWW-Authenticate: Bearer\r\n");
            } else {
                send_json_error(client_fd, 401, "Unauthorized", "authentication_error",
                                "Invalid or missing API key", "invalid_api_key",
                                "WWW-Authenticate: Bearer\r\n");
            }
            return;
        }
    }

    if (req.method == "GET" && req.path == "/v1/models") {
        handle_models(client_fd);
        return;
    }
    if (req.method == "GET" && req.path == "/v1/streams") {
        handle_streams(client_fd, req.headers);
        return;
    }
    if (req.method == "POST" && (req.path == "/tokenize" || req.path == "/v1/tokenize")) {
        handle_tokenize(client_fd, req.body);
        return;
    }
    if (req.method == "POST" && req.path == "/v1/completions") {
        handle_completions(client_fd, req.body);
        return;
    }
    if (req.method == "POST" && req.path == "/v1/chat/completions") {
        handle_chat_completions(client_fd, req.body);
        return;
    }
    if (req.method == "POST" && req.path == "/v1/messages") {
        handle_anthropic_messages(client_fd, req.body);
        return;
    }

    send_json_error(client_fd, 404, "Not Found", "not_found_error",
                    "Unknown endpoint: " + req.method + " " + req.path);
}

// ---------------------------------------------------------------------------
// GET /health, GET /v1/models, GET /v1/streams, GET /metrics
// ---------------------------------------------------------------------------

bool HttpServer::stream_request_allowed(
    const std::unordered_map<std::string, std::string>& headers) const {
    auto trim = [](std::string value) {
        const auto first = value.find_first_not_of(" \t");
        if (first == std::string::npos) return std::string();
        const auto last = value.find_last_not_of(" \t");
        return value.substr(first, last - first + 1);
    };
    auto lower = [](std::string value) {
        std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        return value;
    };
    auto host_it = headers.find("host");
    if (host_it == headers.end()) return false;
    const std::string authority = trim(host_it->second);
    std::string hostname;
    std::string port;
    if (!authority.empty() && authority.front() == '[') {
        const auto close = authority.find(']');
        if (close == std::string::npos) return false;
        hostname = authority.substr(1, close - 1);
        if (close + 1 < authority.size()) {
            if (authority[close + 1] != ':') return false;
            port = authority.substr(close + 2);
        }
    } else {
        const auto colon = authority.rfind(':');
        if (colon != std::string::npos) {
            if (authority.find(':') != colon) return false;
            hostname = authority.substr(0, colon);
            port = authority.substr(colon + 1);
        } else {
            hostname = authority;
        }
    }
    hostname = lower(hostname);
    if (!hostname.empty() && hostname.back() == '.') hostname.pop_back();
    if (hostname != "localhost" && hostname != "127.0.0.1" && hostname != "::1") return false;
    const int expected_port = bound_port_ > 0 ? bound_port_ : cfg_.port;
    if (!port.empty() && port != std::to_string(expected_port)) return false;
    if (!port.empty() && !std::all_of(port.begin(), port.end(), [](unsigned char c) {
            return std::isdigit(c) != 0;
        })) return false;

    auto fetch_it = headers.find("sec-fetch-site");
    if (fetch_it != headers.end()) {
        const std::string fetch_site = lower(trim(fetch_it->second));
        if (fetch_site != "none" && fetch_site != "same-origin") return false;
    }
    auto origin_it = headers.find("origin");
    if (origin_it != headers.end()) {
        // Origin has no path and must exactly match the validated authority.
        if (lower(trim(origin_it->second)) != lower("http://" + authority)) return false;
    }
    return true;
}

void HttpServer::handle_streams(int fd,
                                const std::unordered_map<std::string, std::string>& headers) {
    if (!cfg_.enable_stream_telemetry || !is_loopback_peer(fd) ||
        !stream_request_allowed(headers)) {
        send_http_response(fd, 404, "Not Found", "application/json", "{\"error\":\"not found\"}",
                           "", false);
        return;
    }
    auto number = [](double value) {
        if (!std::isfinite(value) || value < 0.0) return std::string("null");
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.3f", value);
        return std::string(buf);
    };
    auto append_stream = [&](const StreamSnapshot& snapshot) {
        std::string out = "{";
        out += "\"id\":" + json_quote(snapshot.id);
        out += ",\"model\":" + json_quote(snapshot.model);
        out += ",\"state\":" + json_quote(snapshot.state);
        out += ",\"active\":" + std::string(snapshot.active ? "true" : "false");
        out += ",\"streaming\":" + std::string(snapshot.streaming ? "true" : "false");
        out += ",\"prompt_tokens\":" + std::to_string(snapshot.prompt_tokens);
        out += ",\"cached_tokens\":" + std::to_string(snapshot.cached_tokens);
        out += ",\"generated_tokens\":" + std::to_string(snapshot.generated_tokens);
        out += ",\"max_tokens\":" + std::to_string(snapshot.max_tokens);
        out += ",\"ttft_ms\":" + number(snapshot.ttft_ms);
        out += ",\"decode_tok_s\":" + number(snapshot.decode_tok_s);
        out += ",\"prefill_ms\":" + number(snapshot.prefill_ms);
        out += ",\"decode_ms\":" + number(snapshot.decode_ms);
        out += ",\"queue_ms\":" + number(snapshot.queue_ms);
        out += ",\"e2e_ms\":" + number(snapshot.e2e_ms);
        out += ",\"started_at_ms\":" + std::to_string(snapshot.started_at_ms);
        out += ",\"first_token_at_ms\":" + std::to_string(snapshot.first_token_at_ms);
        out += ",\"finished_at_ms\":" + std::to_string(snapshot.finished_at_ms);
        out += ",\"finish_reason\":" + json_quote(snapshot.finish_reason);
        out += "}";
        return out;
    };

    std::string body = "{\"streams\":[";
    const auto snapshot = stream_snapshot();
    for (size_t i = 0; i < snapshot.streams.size(); ++i) {
        if (i) body += ",";
        body += append_stream(snapshot.streams[i]);
    }
    body += "],\"last_stream\":";
    body += snapshot.has_last ? append_stream(snapshot.last) : "null";
    body += "}";
    send_http_response(fd, 200, "OK", "application/json", body, "", false);
}

void HttpServer::handle_health(int fd) {
    std::string body = "{\"status\":\"ok\",\"ready\":true,\"model\":" + json_quote(cfg_.model_id) + "}";
    send_http_response(fd, 200, "OK", "application/json", body);
}

void HttpServer::handle_models(int fd) {
    std::string body =
        "{\"object\":\"list\",\"data\":[{\"id\":" + json_quote(cfg_.model_id) +
        ",\"object\":\"model\",\"created\":" + std::to_string(now_epoch_sec()) +
        ",\"owned_by\":\"mistralai\",\"max_model_len\":" + std::to_string(cfg_.max_model_len) +
        "}]}";
    send_http_response(fd, 200, "OK", "application/json", body);
}

void HttpServer::handle_metrics(int fd, bool want_json) {
    MetricsSnapshot m = metrics_snapshot();
    if (want_json) {
        std::ostringstream js;
        js << "{\"model\":" << json_quote(cfg_.model_id)
           << ",\"active_requests\":" << m.active_requests
           << ",\"waiting_requests\":" << m.waiting_requests
           << ",\"total_requests\":" << m.total_requests
           << ",\"request_success_total\":" << m.request_success_total
           << ",\"total_prompt_tokens\":" << m.total_prompt_tokens
           << ",\"total_cached_prefix_tokens\":" << m.total_cached_prefix_tokens
           << ",\"total_completion_tokens\":" << m.total_completion_tokens
           << std::fixed << std::setprecision(3)
           << ",\"total_prefill_seconds\":" << m.total_prefill_seconds
           << ",\"total_decode_seconds\":" << m.total_decode_seconds
           << ",\"kv_pool_used_tokens\":" << m.kv_pool_used_tokens
           << ",\"kv_pool_total_tokens\":" << m.kv_pool_total_tokens
           << ",\"prefix_cache_entries\":" << m.prefix_cache_entries
           << ",\"decode_tok_s\":" << m.last_decode_tok_s
           << ",\"prefill_tok_s\":" << m.last_prefill_tok_s
           << ",\"avg_decode_tok_s\":" << m.avg_decode_tok_s
           << ",\"avg_prefill_tok_s\":" << m.avg_prefill_tok_s
           << std::setprecision(4)
           << ",\"mtp_acceptance_rate\":" << m.mtp_acceptance_rate
           << ",\"mtp_accepted_tokens\":" << m.total_mtp_accepted
           << ",\"mtp_proposed_tokens\":" << m.total_mtp_proposed
           << std::setprecision(2)
           << ",\"uptime_seconds\":" << m.uptime_seconds
           << ",\"scheduler_active_slots\":" << m.scheduler.active_slots
           << ",\"scheduler_prefilling_slots\":" << m.scheduler.prefilling_slots
           << ",\"scheduler_total_completed\":" << m.scheduler.total_completed
           << ",\"scheduler_total_failed\":" << m.scheduler.total_failed
           << ",\"scheduler_total_cancelled\":" << m.scheduler.total_cancelled
           << ",\"scheduler_total_admitted\":" << m.scheduler.total_admitted
           << ",\"scheduler_total_batch_steps\":" << m.scheduler.total_batch_steps
            << ",\"scheduler_max_concurrent_batch\":" << m.scheduler.max_concurrent_batch_observed
            << ",\"scheduler_total_think_guard_closes\":" << m.scheduler.total_think_guard_closes
            << ",\"scheduler_total_rep_guard_stops\":" << m.scheduler.total_rep_guard_stops
            << "}";
        send_http_response(fd, 200, "OK", "application/json", js.str());
        return;
    }

    // Prometheus exposition format (sparkDash + vLLM-compatible metric names)
    std::string ns;
    ns.reserve(cfg_.metrics_namespace.size());
    for (unsigned char c : cfg_.metrics_namespace) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '_' || c == ':') {
            ns.push_back(static_cast<char>(c));
        } else {
            ns.push_back('_');
        }
    }
    while (!ns.empty() && ns.back() == '_') ns.pop_back();
    if (ns.empty() || (ns[0] >= '0' && ns[0] <= '9')) ns = "spark_cu";
    const std::string model_label = prom_escape_label(cfg_.model_id);
    // Opt-in (--metrics-model-label): label the otherwise bare vllm:* series.
    // Same single series, so sum() does not double-count.
    const std::string bare = cfg_.metrics_model_label
        ? "{model_name=\"" + model_label + "\"}" : std::string();
    // When the configured namespace is itself "vllm", spark metrics carry the
    // vllm_ prefix (vllm_waiting_requests, ...). The five vllm:* aliases and
    // two legacy bare aliases report the same values under distinct names;
    // hide them so each value has one name. Histograms, request_success,
    // and kv_cache_usage_perc have no vllm_* counterpart and are always
    // emitted.
    const bool suppress_vllm_aliases = (ns == "vllm");
    std::ostringstream oss;
    // Preserve small time deltas even after days of cumulative prefill time.
    oss << std::setprecision(15)
        << "# HELP " << ns << "_active_requests Number of currently running inference requests\n"
        << "# TYPE " << ns << "_active_requests gauge\n"
        << ns << "_active_requests " << m.active_requests << "\n"
        << "# HELP " << ns << "_waiting_requests Number of queued inference requests\n"
        << "# TYPE " << ns << "_waiting_requests gauge\n"
        << ns << "_waiting_requests " << m.waiting_requests << "\n";
    if (!suppress_vllm_aliases) {
        oss << "# HELP vllm:num_requests_waiting Number of queued inference requests\n"
            << "# TYPE vllm:num_requests_waiting gauge\n"
            // Unlabelled only: emitting a labelled duplicate would double-count
            // in sum() queries. SparkDash scrapes this bare form.
            << "vllm:num_requests_waiting" << bare << " " << m.waiting_requests << "\n";
    }
    oss << "# HELP " << ns << "_requests_total Total recorded requests (including errors)\n"
        << "# TYPE " << ns << "_requests_total counter\n"
        << ns << "_requests_total " << m.total_requests << "\n"
        << "# HELP " << ns << "_prompt_tokens_total Total prompt tokens processed\n"
        << "# TYPE " << ns << "_prompt_tokens_total counter\n"
        << ns << "_prompt_tokens_total " << m.total_prompt_tokens << "\n";
    if (!suppress_vllm_aliases) {
        oss << "# HELP vllm:prompt_tokens_total Total prompt tokens processed\n"
            << "# TYPE vllm:prompt_tokens_total counter\n"
            << "vllm:prompt_tokens_total" << bare << " " << m.total_prompt_tokens << "\n";
    }
    oss << "# HELP vllm:prompt_tokens_cached_total Total prompt tokens served from prefix cache\n"
        << "# TYPE vllm:prompt_tokens_cached_total counter\n"
        << "vllm:prompt_tokens_cached_total" << bare << " " << m.total_cached_prefix_tokens << "\n"
        << "# HELP vllm:request_prefill_time_seconds Cumulative timed prefill duration in seconds\n"
        << "# TYPE vllm:request_prefill_time_seconds summary\n"
        << "vllm:request_prefill_time_seconds_count" << bare << " " << m.timed_prefills << "\n"
        << "vllm:request_prefill_time_seconds_sum" << bare << " " << m.total_prefill_ms / 1000.0 << "\n"
        << "# HELP vllm:request_prefill_kv_computed_tokens_sum Total uncached prompt tokens computed during timed prefills\n"
        << "# TYPE vllm:request_prefill_kv_computed_tokens_sum counter\n"
        << "vllm:request_prefill_kv_computed_tokens_sum" << bare << " " << m.computed_prefill_tokens << "\n"
        << "# HELP " << ns << "_completion_tokens_total Total completion tokens generated\n"
        << "# TYPE " << ns << "_completion_tokens_total counter\n"
        << ns << "_completion_tokens_total " << m.total_completion_tokens << "\n";
    if (!suppress_vllm_aliases) {
        oss << "# HELP vllm:generation_tokens_total Total generation tokens generated\n"
            << "# TYPE vllm:generation_tokens_total counter\n"
            << "vllm:generation_tokens_total" << bare << " " << m.total_completion_tokens << "\n";
    }
    oss << "# HELP " << ns << "_decode_tokens_per_second Latest request decode throughput (tok/s)\n"
        << "# TYPE " << ns << "_decode_tokens_per_second gauge\n"
        << ns << "_decode_tokens_per_second " << m.last_decode_tok_s << "\n"
        << "# HELP " << ns << "_avg_decode_tokens_per_second Average decode throughput over measured decode requests (tok/s)\n"
        << "# TYPE " << ns << "_avg_decode_tokens_per_second gauge\n"
        << ns << "_avg_decode_tokens_per_second " << m.avg_decode_tok_s << "\n"
        << "# HELP " << ns << "_prefill_tokens_per_second Latest completed request uncached prefill throughput (tok/s)\n"
        << "# TYPE " << ns << "_prefill_tokens_per_second gauge\n"
        << ns << "_prefill_tokens_per_second " << m.last_prefill_tok_s << "\n"
        << "# HELP " << ns << "_avg_prefill_tokens_per_second Average uncached prefill throughput over measured prefills (tok/s)\n"
        << "# TYPE " << ns << "_avg_prefill_tokens_per_second gauge\n"
        << ns << "_avg_prefill_tokens_per_second " << m.avg_prefill_tok_s << "\n"
        << "# HELP " << ns << "_mtp_acceptance_rate MTP speculative decoding draft acceptance rate\n"
        << "# TYPE " << ns << "_mtp_acceptance_rate gauge\n"
        << ns << "_mtp_acceptance_rate " << m.mtp_acceptance_rate << "\n";
    if (!suppress_vllm_aliases) {
        oss << "# HELP vllm:spec_decode_draft_acceptance_rate Speculative decode draft acceptance rate\n"
            << "# TYPE vllm:spec_decode_draft_acceptance_rate gauge\n"
            << "vllm:spec_decode_draft_acceptance_rate" << bare << " " << m.mtp_acceptance_rate << "\n";
    }
    oss << "# HELP " << ns << "_mtp_accepted_total Total MTP draft tokens accepted\n"
        << "# TYPE " << ns << "_mtp_accepted_total counter\n"
        << ns << "_mtp_accepted_total " << m.total_mtp_accepted << "\n"
        << "# HELP " << ns << "_mtp_proposed_total Total MTP draft tokens proposed\n"
        << "# TYPE " << ns << "_mtp_proposed_total counter\n"
        << ns << "_mtp_proposed_total " << m.total_mtp_proposed << "\n"
        << "# HELP " << ns << "_cached_prefix_tokens_total Total prompt tokens served from prefix cache\n"
        << "# TYPE " << ns << "_cached_prefix_tokens_total counter\n"
        << ns << "_cached_prefix_tokens_total " << m.total_cached_prefix_tokens << "\n"
        << "# HELP " << ns << "_kv_pool_used_tokens Current paged KV pool tokens in use (active slots + prefix snapshots)\n"
        << "# TYPE " << ns << "_kv_pool_used_tokens gauge\n"
        << ns << "_kv_pool_used_tokens " << m.kv_pool_used_tokens << "\n";
    if (!suppress_vllm_aliases) {
        // Legacy bare alias retained for existing scrapers/dashboards.
        oss << "kv_pool_used_tokens " << m.kv_pool_used_tokens << "\n";
    }
    oss << "# HELP " << ns << "_kv_pool_total_tokens Total paged KV pool capacity in tokens\n"
        << "# TYPE " << ns << "_kv_pool_total_tokens gauge\n"
        << ns << "_kv_pool_total_tokens " << m.kv_pool_total_tokens << "\n"
        << "# HELP " << ns << "_prefix_cache_entries Number of active radix/GDP prefix cache snapshots\n"
        << "# TYPE " << ns << "_prefix_cache_entries gauge\n"
        << ns << "_prefix_cache_entries " << m.prefix_cache_entries << "\n"
        << "# HELP " << ns << "_uptime_seconds Server uptime in seconds\n"
        << "# TYPE " << ns << "_uptime_seconds gauge\n"
        << ns << "_uptime_seconds " << m.uptime_seconds << "\n";
    if (!suppress_vllm_aliases) {
        // Legacy bare alias retained for existing scrapers/dashboards.
        oss << "chonk_uptime_seconds " << m.uptime_seconds << "\n";
    }
    // Seconds totals (llama.cpp-style *_seconds_total, so rate() works) and
    // derived gauges that were previously only implicit in the raw counters.
    oss << "# HELP " << ns << "_prompt_seconds_total Cumulative prefill time in seconds\n"
        << "# TYPE " << ns << "_prompt_seconds_total counter\n"
        << ns << "_prompt_seconds_total " << m.total_prefill_seconds << "\n"
        << "# HELP " << ns << "_generation_seconds_total Cumulative decode time in seconds\n"
        << "# TYPE " << ns << "_generation_seconds_total counter\n"
        << ns << "_generation_seconds_total " << m.total_decode_seconds << "\n"
        << "# HELP vllm:kv_cache_usage_perc KV cache usage fraction (0..1)\n"
        << "# TYPE vllm:kv_cache_usage_perc gauge\n"
        << "vllm:kv_cache_usage_perc{model_name=\"" << model_label << "\"} "
        << (m.kv_pool_total_tokens > 0 ? static_cast<double>(m.kv_pool_used_tokens) / m.kv_pool_total_tokens : 0.0) << "\n"
        << "# HELP " << ns << "_prefix_cache_hit_rate Fraction of prompt tokens served from prefix cache\n"
        << "# TYPE " << ns << "_prefix_cache_hit_rate gauge\n"
        << ns << "_prefix_cache_hit_rate "
        << (m.total_prompt_tokens > 0 ? static_cast<double>(m.total_cached_prefix_tokens) / m.total_prompt_tokens : 0.0) << "\n";
    // Finish-reason breakdown (vLLM request_success equivalent: success = no error).
    oss << "# HELP vllm:request_success Number of successfully processed requests\n"
        << "# TYPE vllm:request_success counter\n"
        << "vllm:request_success{model_name=\"" << model_label << "\"} " << m.request_success_total << "\n"
        << "# HELP " << ns << "_request_success_total Number of requests completed without error\n"
        << "# TYPE " << ns << "_request_success_total counter\n"
        << ns << "_request_success_total " << m.request_success_total << "\n"
        << "# HELP " << ns << "_requests_by_finish_reason Completed requests by finish_reason\n"
        << "# TYPE " << ns << "_requests_by_finish_reason counter\n";
    for (const auto& [reason, count] : m.finish_reason_counts) {
        oss << ns << "_requests_by_finish_reason{finish_reason=\""
            << prom_escape_label(reason) << "\"} " << count << "\n";
    }
    // Scheduler engine truth (active + prefilling slots, not HTTP handler count).
    const uint64_t running =
        scheduler_ ? (m.scheduler.active_slots + m.scheduler.prefilling_slots) : m.active_requests;
    oss << "# HELP " << ns << "_scheduler_active_slots Scheduler slots currently decoding\n"
        << "# TYPE " << ns << "_scheduler_active_slots gauge\n"
        << ns << "_scheduler_active_slots " << m.scheduler.active_slots << "\n"
        << "# HELP " << ns << "_scheduler_prefilling_slots Scheduler slots currently prefilling\n"
        << "# TYPE " << ns << "_scheduler_prefilling_slots gauge\n"
        << ns << "_scheduler_prefilling_slots " << m.scheduler.prefilling_slots << "\n";
    if (!suppress_vllm_aliases) {
        oss << "# HELP vllm:num_requests_running Number of currently running inference requests\n"
            << "# TYPE vllm:num_requests_running gauge\n"
            // Unlabelled only: emitting a labelled duplicate would double-count
            // in sum() queries. SparkDash scrapes this bare form; value is
            // scheduler active + prefilling, or HTTP active count.
            << "vllm:num_requests_running" << bare << " " << running << "\n";
    }
    oss << "# HELP " << ns << "_scheduler_total_completed Scheduler requests completed\n"
        << "# TYPE " << ns << "_scheduler_total_completed counter\n"
        << ns << "_scheduler_total_completed " << m.scheduler.total_completed << "\n"
        << "# HELP " << ns << "_scheduler_total_failed Scheduler requests failed\n"
        << "# TYPE " << ns << "_scheduler_total_failed counter\n"
        << ns << "_scheduler_total_failed " << m.scheduler.total_failed << "\n"
        << "# HELP " << ns << "_scheduler_total_cancelled Scheduler requests cancelled\n"
        << "# TYPE " << ns << "_scheduler_total_cancelled counter\n"
        << ns << "_scheduler_total_cancelled " << m.scheduler.total_cancelled << "\n"
        << "# HELP " << ns << "_scheduler_total_admitted Scheduler requests admitted\n"
        << "# TYPE " << ns << "_scheduler_total_admitted counter\n"
        << ns << "_scheduler_total_admitted " << m.scheduler.total_admitted << "\n"
        << "# HELP " << ns << "_scheduler_total_batch_steps Scheduler batched decode steps\n"
        << "# TYPE " << ns << "_scheduler_total_batch_steps counter\n"
        << ns << "_scheduler_total_batch_steps " << m.scheduler.total_batch_steps << "\n"
        << "# HELP " << ns << "_scheduler_max_concurrent_batch Peak concurrent batch observed\n"
        << "# TYPE " << ns << "_scheduler_max_concurrent_batch gauge\n"
        << ns << "_scheduler_max_concurrent_batch " << m.scheduler.max_concurrent_batch_observed << "\n"
        << "# HELP " << ns << "_think_guard_closes_total Requests whose thinking was force-closed by Think-Guard\n"
        << "# TYPE " << ns << "_think_guard_closes_total counter\n"
        << ns << "_think_guard_closes_total " << m.scheduler.total_think_guard_closes << "\n"
        << "# HELP " << ns << "_rep_guard_stops_total Requests stopped by the Think-Guard repetition guard\n"
        << "# TYPE " << ns << "_rep_guard_stops_total counter\n"
        << ns << "_rep_guard_stops_total " << m.scheduler.total_rep_guard_stops << "\n";
    // Labelled latency/token histograms (vLLM shape: _bucket{le=..}, _sum, _count).
    auto emit_hist = [&](const std::string& name, const char* help, const MetricHistogram& h) {
        oss << "# HELP " << name << " " << help << "\n# TYPE " << name << " histogram\n";
        char le_buf[32];
        for (size_t i = 0; i < h.buckets.size(); ++i) {
            std::snprintf(le_buf, sizeof(le_buf), "%.10g", h.buckets[i]);
            oss << name << "_bucket{le=\"" << le_buf << "\",model_name=\"" << model_label
                << "\"} " << h.counts[i] << "\n";
        }
        oss << name << "_bucket{le=\"+Inf\",model_name=\"" << model_label << "\"} " << h.total << "\n"
            << name << "_sum{model_name=\"" << model_label << "\"} " << h.sum << "\n"
            << name << "_count{model_name=\"" << model_label << "\"} " << h.total << "\n";
    };
    emit_hist("vllm:time_to_first_token_seconds", "Time to first token in seconds", m.ttft_seconds);
    emit_hist("vllm:e2e_request_latency_seconds", "End-to-end request latency in seconds", m.e2e_seconds);
    emit_hist("vllm:request_queue_time_seconds", "Time spent waiting in the scheduler queue", m.queue_seconds);
    emit_hist(ns + "_request_prefill_time_seconds", "Time spent in prefill (per completed request)", m.prefill_seconds);
    emit_hist("vllm:request_decode_time_seconds", "Time spent in decode", m.decode_seconds);
    emit_hist("vllm:request_prompt_tokens", "Number of prompt tokens per request", m.request_prompt_tokens);
    emit_hist("vllm:request_generation_tokens", "Number of generation tokens per request", m.request_generation_tokens);
    send_http_response(fd, 200, "OK", "text/plain; version=0.0.4; charset=utf-8", oss.str());
}

// ---------------------------------------------------------------------------
// POST /tokenize and POST /v1/tokenize (vLLM-compatible Tekken v15)
// Accepts either a string `prompt` or a chat `messages` array. Chat bodies use
// the same formatter as /v1/chat/completions so `count` matches generation.
// ---------------------------------------------------------------------------

void HttpServer::handle_tokenize(int fd, const std::string& body) {
    json::Value root;
    try {
        root = json::parse(body);
        if (!root.is_object()) throw std::runtime_error("root must be JSON object");
    } catch (const std::exception& e) {
        send_json_error(fd, 400, "Bad Request", "invalid_request_error", e.what());
        return;
    }

    std::vector<int32_t> tokens;
    if (const auto* msgs = root.get("messages")) {
        if (!msgs->is_array() || msgs->a_val.empty()) {
            send_json_error(fd, 400, "Bad Request", "invalid_request_error",
                            "messages must be a non-empty array");
            return;
        }
        GenerationRequest req;
        req.format_opts.reasoning_replay_turns = configured_reasoning_replay_turns();
        parse_reasoning_and_budget(root, /*is_anthropic=*/false, req);
        if (const auto* v = root.get("continue_final_message"); v && v->is_bool()) {
            req.format_opts.continue_final_message = v->b_val;
        }

        bool tool_choice_required = false;
        bool tool_choice_named = false;
        std::string tool_choice_name;
        if (const auto* tc = root.get("tool_choice")) {
            if (tc->is_string()) {
                req.format_opts.tool_choice = tc->s_val;
                if (tc->s_val == "required" || tc->s_val == "any") {
                    tool_choice_required = true;
                } else if (tc->s_val != "auto" && tc->s_val != "none" && !tc->s_val.empty()) {
                    tool_choice_named = true;
                    tool_choice_name = tc->s_val;
                }
            } else if (tc->is_object()) {
                std::string ttype = tc->has("type") ? tc->at("type").as_string_or("") : "";
                if (ttype == "function" && tc->has("function") && tc->at("function").is_object()) {
                    const auto& fn = tc->at("function");
                    req.format_opts.tool_choice = fn.has("name") ? fn.at("name").as_string_or("auto") : "auto";
                    tool_choice_named = true;
                    tool_choice_name = req.format_opts.tool_choice;
                } else if (ttype == "required" || ttype == "any") {
                    req.format_opts.tool_choice = ttype;
                    tool_choice_required = true;
                } else if (!ttype.empty()) {
                    req.format_opts.tool_choice = ttype;
                }
            }
        }

        const bool use_canonical_tools = canonical_tools_enabled();
        if (req.format_opts.tool_choice != "none") {
            if (const auto* tools = root.get("tools"); tools && tools->is_array() && !tools->a_val.empty()) {
                if (tool_choice_named) {
                    json::Value filtered;
                    filtered.type = json::Type::Array;
                    for (const auto& tool : tools->a_val) {
                        const auto* fn = tool.get("function");
                        if (fn && fn->is_object() && fn->has("name") &&
                            fn->at("name").as_string_or("") == tool_choice_name) {
                            filtered.a_val.push_back(tool);
                        }
                    }
                    if (filtered.a_val.empty()) {
                        send_json_error(fd, 400, "Bad Request", "invalid_request_error",
                                        "tool_choice names an unknown function: " + tool_choice_name);
                        return;
                    }
                    req.format_opts.tools_json = use_canonical_tools
                        ? canonicalize_openai_tools_array(filtered.a_val)
                        : to_json_string(filtered);
                } else {
                    req.format_opts.tools_json = use_canonical_tools
                        ? canonicalize_openai_tools_array(tools->a_val)
                        : to_json_string(*tools);
                }
            } else if (tool_choice_named) {
                send_json_error(fd, 400, "Bad Request", "invalid_request_error",
                                "tool_choice names an unknown function: " + tool_choice_name);
                return;
            }
        }
        if (const auto* rf = root.get("response_format"); rf && rf->is_object()) {
            if (const auto* js = rf->get("json_schema"); js && js->is_object()) {
                if (const auto* sch = js->get("schema"); sch && sch->is_object()) {
                    req.format_opts.json_schema_json = use_canonical_tools
                        ? canonicalize_json_keys(*sch)
                        : to_json_string(*sch);
                }
            }
        }

        for (const auto& m : msgs->a_val) {
            if (!m.is_object()) continue;
            ChatMessage cm;
            cm.role = m.has("role") ? m.at("role").as_string_or("user") : "user";
            if (const auto* c = m.get("content")) {
                extract_content_and_images(*c, cm.content, cm.images);
            }
            if (const auto* rc = m.get("reasoning_content"); rc && rc->is_string()) {
                cm.reasoning_content = rc->s_val;
            } else if (const auto* r = m.get("reasoning"); r && r->is_string()) {
                cm.reasoning_content = r->s_val;
            }
            if (const auto* tcid = m.get("tool_call_id"); tcid && tcid->is_string()) {
                cm.tool_call_id = tcid->s_val;
            }
            if (const auto* nm = m.get("name"); nm && nm->is_string()) {
                cm.name = nm->s_val;
            }
            if (const auto* tcs = m.get("tool_calls"); tcs && tcs->is_array()) {
                for (const auto& tc : tcs->a_val) {
                    if (!tc.is_object()) continue;
                    ToolCall call;
                    call.id = tc.has("id") ? tc.at("id").as_string_or("call00001") : "call00001";
                    if (const auto* fn = tc.get("function"); fn && fn->is_object()) {
                        call.name = fn->has("name") ? fn->at("name").as_string_or("") : "";
                        if (const auto* args = fn->get("arguments")) {
                            call.arguments_json = args->is_string() ? args->s_val : to_json_string(*args);
                        }
                    }
                    if (!call.name.empty()) cm.tool_calls.push_back(std::move(call));
                }
            }
            req.messages.push_back(std::move(cm));
        }
        apply_forced_tool_choice_directive(req.messages, tool_choice_required,
                                           tool_choice_named ? tool_choice_name : "");
        auto formatted = tokenizer_.format_chat_v15_multimodal(req.messages, req.format_opts);
        tokens = std::move(formatted.tokens);
    } else {
        const auto* pv = root.get("prompt");
        if (!pv || !pv->is_string()) {
            send_json_error(fd, 400, "Bad Request", "invalid_request_error",
                            "prompt must be a string, or messages must be a non-empty array");
            return;
        }
        bool add_special = true;
        if (const auto* as = root.get("add_special_tokens"); as && as->is_bool()) {
            add_special = as->b_val;
        }
        tokens = tokenizer_.encode(pv->s_val, /*add_bos=*/add_special, /*add_eos=*/false);
    }
    std::string resp;
    resp.reserve(tokens.size() * 8 + 64);
    resp += "{\"tokens\":[";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i > 0) resp.push_back(',');
        resp += std::to_string(tokens[i]);
    }
    resp += "],\"count\":";
    resp += std::to_string(tokens.size());
    resp += ",\"max_model_len\":";
    resp += std::to_string(cfg_.max_model_len);
    resp += "}";
    send_http_response(fd, 200, "OK", "application/json", resp);
}

// ---------------------------------------------------------------------------
// POST /v1/completions (OpenAI Completions: string/token-ID prompts, SSE,
//                       ignore_eos, and teacher-forced echo/prompt_logprobs)
// ---------------------------------------------------------------------------
void HttpServer::handle_completions(int fd, const std::string& body) {
    json::Value root;
    try {
        root = json::parse(body);
        if (!root.is_object()) throw std::runtime_error("root must be JSON object");
    } catch (const std::exception& e) {
        send_json_error(fd, 400, "Bad Request", "invalid_request_error", e.what());
        return;
    }

    GenerationRequest req;
    req.format_opts.reasoning_replay_turns = configured_reasoning_replay_turns();
    const uint64_t seq = req_seq_.fetch_add(1);
    req.request_id = "cmpl-" + std::to_string(now_epoch_sec()) + "-" + std::to_string(seq);
    req.model = root.has("model") ? root.at("model").as_string_or(cfg_.model_id) : cfg_.model_id;
    req.stream = root.has("stream") ? root.at("stream").as_bool(false) : false;
    req.enable_think_guard = false; // Raw completions never inject [/THINK] Think-Guard.

    if (const auto* so = root.get("stream_options"); so && so->is_object()) {
        if (const auto* iu = so->get("include_usage")) req.include_usage = iu->as_bool(true);
    }

    const json::Value* sp_obj = root.get("sampling_params");
    auto get_num = [&](const char* key) -> const json::Value* {
        if (const auto* v = root.get(key); v && v->is_number()) return v;
        if (sp_obj && sp_obj->is_object()) {
            if (const auto* v = sp_obj->get(key); v && v->is_number()) return v;
        }
        return nullptr;
    };

    req.sampling.temperature = 0.0f;
    req.sampling.min_p = 0.0f;
    if (const auto* v = get_num("temperature"))
        req.sampling.temperature = static_cast<float>(v->as_double(0.0));
    if (const auto* v = get_num("top_p"))
        req.sampling.top_p = static_cast<float>(v->as_double(1.0));
    if (const auto* v = get_num("min_p"))
        req.sampling.min_p = static_cast<float>(v->as_double(0.0));
    if (const auto* v = get_num("top_k"))
        req.sampling.top_k = static_cast<int32_t>(v->as_int(0));

    req.sampling.max_tokens = 16;
    bool explicit_max_tokens = false;
    if (const auto* v = root.get("max_tokens"); v && v->is_number()) {
        req.sampling.max_tokens = static_cast<int32_t>(v->as_int(16));
        explicit_max_tokens = true;
    } else if (const auto* v2 = root.get("max_completion_tokens"); v2 && v2->is_number()) {
        req.sampling.max_tokens = static_cast<int32_t>(v2->as_int(16));
        explicit_max_tokens = true;
    }
    if (const auto* v = get_num("seed"))
        req.sampling.seed = v->as_int(-1);
    if (const auto* v = root.get("ignore_eos"); v && v->is_bool()) {
        req.sampling.ignore_eos = v->b_val;
    } else if (sp_obj && sp_obj->is_object()) {
        if (const auto* v2 = sp_obj->get("ignore_eos"); v2 && v2->is_bool()) {
            req.sampling.ignore_eos = v2->b_val;
        }
    }
    auto parse_stop = [&](const char* key) {
        const json::Value* sv = root.get(key);
        if (!sv && sp_obj && sp_obj->is_object()) sv = sp_obj->get(key);
        if (!sv) return;
        if (sv->is_string()) {
            if (!sv->s_val.empty()) req.sampling.stop.push_back(sv->s_val);
        } else if (sv->is_array()) {
            for (const auto& x : sv->a_val) {
                if (x.is_string() && !x.s_val.empty()) req.sampling.stop.push_back(x.s_val);
            }
        }
    };
    parse_stop("stop");
    parse_stop("stop_sequences");

    const bool want_echo = root.has("echo") && root.at("echo").as_bool(false);
    bool want_logprobs = false;
    if (const auto* lp = root.get("logprobs")) {
        if (lp->is_bool()) want_logprobs = lp->b_val;
        else if (lp->is_number()) want_logprobs = (lp->as_int(0) > 0);
    }
    bool want_prompt_logprobs = false;
    if (const auto* plp = root.get("prompt_logprobs")) {
        if (plp->is_number() && plp->as_int(-1) >= 0) want_prompt_logprobs = true;
        else if (plp->is_bool() && plp->b_val) want_prompt_logprobs = true;
    }

    const auto* pv = root.get("prompt");
    if (!pv) {
        send_json_error(fd, 400, "Bad Request", "invalid_request_error", "prompt is required");
        return;
    }

    const bool has_add_special = (root.get("add_special_tokens") != nullptr && root.at("add_special_tokens").is_bool());
    std::string raw_prompt_text;
    if (pv->is_string()) {
        const bool add_special = has_add_special ? root.at("add_special_tokens").b_val : true;
        raw_prompt_text = pv->s_val;
        req.prompt_ids = tokenizer_.encode(pv->s_val, /*add_bos=*/add_special, /*add_eos=*/false);
    } else if (pv->is_array() && !pv->a_val.empty()) {
        if (pv->a_val[0].is_number()) {
            const bool add_special = has_add_special ? root.at("add_special_tokens").b_val : false;
            req.prompt_ids.reserve(pv->a_val.size() + (add_special ? 1u : 0u));
            if (add_special) req.prompt_ids.push_back(tokenizer_.special().bos);
            for (const auto& el : pv->a_val) {
                if (!el.is_number()) {
                    send_json_error(fd, 400, "Bad Request", "invalid_request_error", "prompt token IDs must be integers");
                    return;
                }
                const int64_t tid = el.as_int(-1);
                if (tid < 0 || tid >= tokenizer_.vocab_size()) {
                    send_json_error(fd, 400, "Bad Request", "invalid_request_error", "prompt token ID out of range");
                    return;
                }
                req.prompt_ids.push_back(static_cast<int32_t>(tid));
            }
        } else if (pv->a_val[0].is_string()) {
            const bool add_special = has_add_special ? root.at("add_special_tokens").b_val : true;
            raw_prompt_text = pv->a_val[0].s_val;
            req.prompt_ids = tokenizer_.encode(raw_prompt_text, /*add_bos=*/add_special, /*add_eos=*/false);
        } else {
            send_json_error(fd, 400, "Bad Request", "invalid_request_error", "unsupported prompt array element type");
            return;
        }
    } else {
        send_json_error(fd, 400, "Bad Request", "invalid_request_error", "prompt must be a non-empty string or token-ID array");
        return;
    }

    if (req.prompt_ids.empty()) {
        send_json_error(fd, 400, "Bad Request", "invalid_request_error", "prompt tokenized to zero tokens");
        return;
    }

    const int32_t limit = cfg_.max_model_len;
    const int32_t prompt_toks = static_cast<int32_t>(req.prompt_ids.size());
    if (!explicit_max_tokens && prompt_toks < limit &&
        static_cast<int64_t>(prompt_toks) + static_cast<int64_t>(req.sampling.max_tokens) > static_cast<int64_t>(limit)) {
        req.sampling.max_tokens = std::max<int32_t>(1, limit - prompt_toks);
    }
    if (prompt_toks >= limit ||
        static_cast<int64_t>(prompt_toks) + static_cast<int64_t>(req.sampling.max_tokens) > static_cast<int64_t>(limit)) {
        std::string msg =
            "This model's maximum context length is " + std::to_string(limit) +
            " tokens. However, your prompt resulted in " + std::to_string(prompt_toks) +
            " tokens (" + std::to_string(prompt_toks) + " + " +
            std::to_string(req.sampling.max_tokens) + " > " + std::to_string(limit) +
            " exceed context limit). Please reduce the length of the prompt or completion.";
        send_json_error(fd, 400, "Bad Request", "invalid_request_error", msg);
        return;
    }

    const int64_t created = now_epoch_sec();
    ActiveGuard active_guard(active_requests_);
    // Teacher-forced prompt logprobs path (`echo=true, logprobs=1` or `prompt_logprobs>=0`)
    if ((want_echo && want_logprobs) || want_prompt_logprobs) {
        GenerationStats st;
        st.prompt_tokens = prompt_toks;
        const std::string stream_id = begin_stream(req);
        StreamFinalizer stream_finalizer(this, stream_id, st);
        auto begin_delivery = [&] {
            begin_stream_delivery(stream_finalizer.id());
            active_guard.release();
        };
        PromptLogprobsResult lp_res;
        const bool lp_ok = dispatch_prompt_logprobs(fd, req.prompt_ids, lp_res) && lp_res.ok;
        if (!lp_ok) {
            if (is_client_disconnected(fd)) {
                st.cancelled = true;
                st.finish_reason = "stop";
                record_metrics(st, req.request_id);
                return;
            }
            st.error = "prompt logprobs failed";
            st.finish_reason = "error";
            begin_delivery();
            record_metrics(st, req.request_id);
            send_json_error(fd, 501, "Not Implemented", "server_error",
                            lp_res.error.empty() ? "prompt logprobs not supported" : lp_res.error);
            return;
        }
        record_stream_token(stream_id);
        st.completion_tokens = 1;
        st.prefill_ms = lp_res.prefill_ms;
        st.ttft_ms = lp_res.prefill_ms;
        st.e2e_ms = lp_res.prefill_ms;
        st.finish_reason = "length";

        std::vector<std::string> prompt_pieces(static_cast<size_t>(prompt_toks));
        std::string first_piece;
        {
            StreamingUtf8Decoder u;
            for (int32_t i = 0; i < prompt_toks; ++i) {
                u.push(tokenizer_.token_bytes(req.prompt_ids[static_cast<size_t>(i)], false),
                       prompt_pieces[static_cast<size_t>(i)]);
            }
            u.push(tokenizer_.token_bytes(lp_res.first_token, /*skip_special_tokens=*/false), first_piece);
            u.flush(first_piece);
        }
        std::string out_text = want_echo ? (raw_prompt_text + first_piece) : first_piece;

        std::string resp;
        resp.reserve(static_cast<size_t>(prompt_toks) * 24 + out_text.size() + 512);
        resp += "{\"id\":" + json_quote(req.request_id);
        resp += ",\"object\":\"text_completion\",\"created\":" + std::to_string(created);
        resp += ",\"model\":" + json_quote(req.model);
        resp += ",\"choices\":[{\"index\":0,\"text\":";
        append_json_escaped(resp, out_text);
        resp += ",\"logprobs\":{\"tokens\":[";
        for (int32_t i = 0; i < prompt_toks; ++i) {
            if (i > 0) resp.push_back(',');
            append_json_escaped(resp, prompt_pieces[static_cast<size_t>(i)]);
        }
        resp.push_back(',');
        append_json_escaped(resp, first_piece);
        resp += "],\"token_logprobs\":[";
        char numbuf[48];
        for (size_t i = 0; i < lp_res.prompt_logprobs.size(); ++i) {
            if (i > 0) resp.push_back(',');
            float v = lp_res.prompt_logprobs[i];
            if (!std::isfinite(v)) {
                resp += "null";
            } else {
                std::snprintf(numbuf, sizeof(numbuf), "%.7g", static_cast<double>(v));
                resp += numbuf;
            }
        }
        resp.push_back(',');
        if (!std::isfinite(lp_res.first_token_logprob)) {
            resp += "null";
        } else {
            std::snprintf(numbuf, sizeof(numbuf), "%.7g", static_cast<double>(lp_res.first_token_logprob));
            resp += numbuf;
        }
        resp += "]},\"finish_reason\":\"length\"}],\"usage\":{\"prompt_tokens\":";
        resp += std::to_string(prompt_toks);
        resp += ",\"completion_tokens\":1,\"total_tokens\":";
        resp += std::to_string(prompt_toks + 1);
        resp += ",\"prompt_tokens_details\":{\"cached_tokens\":0}}}";
        begin_delivery();
        record_metrics(st, req.request_id);
        if (!send_http_response(fd, 200, "OK", "application/json", resp)) {
            if (st.error.empty()) st.cancelled = true;
        }
        return;
    }

    GenerationStats stats;
    stats.prompt_tokens = prompt_toks;
    auto stream_finalizer = StreamFinalizer(this, begin_stream(req), stats);
    auto begin_delivery = [&] {
        begin_stream_delivery(stream_finalizer.id());
        active_guard.release();
    };
    const int32_t probed_prefix = probe_prefix_match_tokens(req.prompt_ids);

    if (!req.stream) {
        std::vector<int32_t> generated_ids;
        generated_ids.reserve(static_cast<size_t>(std::max(1, req.sampling.max_tokens)));
        StopSequenceMatcher stop_matcher(req.sampling.stop);
        StreamingUtf8Decoder utf8;
        std::string stop_piece;
        bool seq_stopped = false;
        dispatch_generation(fd, req, [&](int32_t id) -> bool {
            generated_ids.push_back(id);
            if (!stop_matcher.empty() && !seq_stopped) {
                stop_piece.clear();
                utf8.push(tokenizer_.token_bytes(id, /*skip_special_tokens=*/false), stop_piece);
                if (!stop_piece.empty()) {
                    std::string out;
                    if (stop_matcher.feed(stop_piece, out)) seq_stopped = true;
                }
            }
            if (seq_stopped) return false;
            return running_.load(std::memory_order_relaxed);
        }, stats, stream_finalizer);
        const bool client_gone = is_client_disconnected(fd);
        if (stats.prompt_tokens <= 0) stats.prompt_tokens = prompt_toks;
        std::string generated_text;
        std::string matched_stop;
        if (!client_gone && stats.error.empty()) {
            generated_text = tokenizer_.decode(generated_ids, /*skip_special_tokens=*/false);
            if (!req.sampling.stop.empty()) {
                if (truncate_at_stop(generated_text, req.sampling.stop, matched_stop) || seq_stopped) {
                    seq_stopped = true;
                    stats.finish_reason = "stop";
                    stats.cancelled = false;
                }
            }
        }
        if (!client_gone && stats.error.empty() && stats.completion_tokens == 0 && stats.finish_reason == "stop") {
            // EOS generated on step 1 still counts as 1 completion token in OpenAI /v1/completions.
            stats.completion_tokens = 1;
            record_stream_token(stream_finalizer.id(), /*only_if_empty=*/true);
        }
        if (client_gone && stats.error.empty()) stats.cancelled = true;
        if (client_gone) {
            record_metrics(stats, req.request_id);
            return;
        }

        if (!stats.error.empty()) {
            begin_delivery();
            record_metrics(stats, req.request_id);
            send_generation_json_error(fd, stats);
            return;
        }

        std::string text = std::move(generated_text);
        if (want_echo && !raw_prompt_text.empty()) text = raw_prompt_text + text;

        std::string resp;
        resp.reserve(text.size() + 384);
        resp += "{\"id\":" + json_quote(req.request_id);
        resp += ",\"object\":\"text_completion\",\"created\":" + std::to_string(created);
        resp += ",\"model\":" + json_quote(req.model);
        resp += ",\"choices\":[{\"index\":0,\"text\":";
        append_json_escaped(resp, text);
        resp += ",\"logprobs\":null,\"finish_reason\":" + json_quote(stats.finish_reason);
        resp += "}],\"usage\":{\"prompt_tokens\":" + std::to_string(stats.prompt_tokens);
        resp += ",\"completion_tokens\":" + std::to_string(stats.completion_tokens);
        resp += ",\"total_tokens\":" + std::to_string(stats.prompt_tokens + stats.completion_tokens);
        resp += ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(std::max(0, stats.cached_prefix_tokens));
        resp += "}}}";
        const int32_t cached_toks = std::max(0, stats.cached_prefix_tokens);
        const std::string cache_hdrs = format_spark_cache_headers(std::max(probed_prefix, cached_toks), cached_toks);
        begin_delivery();
        record_metrics(stats, req.request_id);
        if (!send_http_response(fd, 200, "OK", "application/json", resp, cache_hdrs)) {
            if (stats.error.empty()) stats.cancelled = true;
        }
        return;
    }

    // Streaming SSE path for /v1/completions (RigMark prefill & OpenAI completions)
    if (!begin_sse_response(fd, format_spark_cache_headers(probed_prefix, probed_prefix))) {
        stats.cancelled = true;
        record_metrics(stats, req.request_id);
        return;
    }

    const std::string chunk_hdr =
        "{\"id\":" + json_quote(req.request_id) +
        ",\"object\":\"text_completion\",\"created\":" + std::to_string(created) +
        ",\"model\":" + json_quote(req.model);

    bool client_ok = true;
    StreamingUtf8Decoder utf8;
    std::string piece;
    std::string sse_buf;
    sse_buf.reserve(chunk_hdr.size() + 256);
    StopSequenceMatcher stop_matcher(req.sampling.stop);
    bool seq_stopped = false;
    std::string matched_stop;

    auto emit_text = [&](std::string_view txt) {
        if (!client_ok || txt.empty()) return;
        sse_buf.clear();
        sse_buf += "data: ";
        sse_buf += chunk_hdr;
        sse_buf += ",\"choices\":[{\"text\":";
        append_json_escaped(sse_buf, txt);
        sse_buf += ",\"index\":0,\"logprobs\":null,\"finish_reason\":null}]}\n\n";
        client_ok = send_all(fd, sse_buf);
    };

    dispatch_generation(fd, req, [&](int32_t token_id) -> bool {
        if (!client_ok || !running_.load(std::memory_order_relaxed)) return false;
        if (token_id == tokenizer_.special().eos && !req.sampling.ignore_eos) return false;
        piece.clear();
        utf8.push(tokenizer_.token_bytes(token_id, /*skip_special_tokens=*/false), piece);
        if (!piece.empty()) {
            std::string out;
            const bool hit = stop_matcher.feed(piece, out);
            if (!out.empty()) emit_text(out);
            if (hit) {
                seq_stopped = true;
                matched_stop = stop_matcher.matched();
                return false;
            }
        }
        return client_ok;
    }, stats, stream_finalizer);

    if (is_client_disconnected(fd)) client_ok = false;
    if (stats.prompt_tokens <= 0) stats.prompt_tokens = prompt_toks;
    if(!seq_stopped && stats.error.empty()) {
        piece.clear();
        utf8.flush(piece);
        if (!piece.empty()) {
            std::string out;
            const bool hit = stop_matcher.feed(piece, out);
            if (!out.empty()) emit_text(out);
            if (hit) { seq_stopped = true; matched_stop = stop_matcher.matched(); }
        }
        if (!seq_stopped) {
            std::string tail;
            stop_matcher.flush(tail);
            if (!tail.empty()) emit_text(tail);
        }
    }
    if (seq_stopped) {
        stats.finish_reason = "stop";
        stats.cancelled = false;
    } else if (!client_ok && stats.error.empty()) {
        stats.cancelled = true;
    }
    begin_delivery();
    record_metrics(stats, req.request_id);
    if (!stats.error.empty()) {
        if (client_ok) {
            std::string err_payload = openai_stream_error_payload(stats);
            send_sse_data(fd, err_payload);
            send_sse_data(fd, "[DONE]");
        }
        return;
    }

    if (client_ok) {
        std::string finish_chunk =
            chunk_hdr + ",\"choices\":[{\"text\":\"\",\"index\":0,\"logprobs\":null,\"finish_reason\":" +
            json_quote(stats.finish_reason) + "}]}";
        client_ok = send_sse_data(fd, finish_chunk);

        if (client_ok && req.include_usage) {
            std::string usage_chunk =
                chunk_hdr + ",\"choices\":[],\"usage\":{\"prompt_tokens\":" +
                std::to_string(stats.prompt_tokens) +
                ",\"completion_tokens\":" + std::to_string(stats.completion_tokens) +
                ",\"total_tokens\":" + std::to_string(stats.prompt_tokens + stats.completion_tokens) +
                ",\"prompt_tokens_details\":{\"cached_tokens\":" +
                std::to_string(std::max(0, stats.cached_prefix_tokens)) + "}}}";
            client_ok = send_sse_data(fd, usage_chunk);
        }

        if (client_ok) {
            client_ok = send_sse_data(fd, "[DONE]");
        }
    }
    if (!client_ok && stats.error.empty()) stats.cancelled = true;
}

// ---------------------------------------------------------------------------
// POST /v1/chat/completions (OpenAI-Compatible Streaming & Non-Streaming)
// ---------------------------------------------------------------------------
void HttpServer::handle_chat_completions(int fd, const std::string& body) {
    json::Value root;
    try {
        root = json::parse(body);
        if (!root.is_object()) throw std::runtime_error("root must be JSON object");
    } catch (const std::exception& e) {
        send_json_error(fd, 400, "Bad Request", "invalid_request_error", e.what());
        return;
    }

    GenerationRequest req;
    req.format_opts.reasoning_replay_turns = configured_reasoning_replay_turns();
    const uint64_t seq = req_seq_.fetch_add(1);
    req.request_id = "chatcmpl-" + std::to_string(now_epoch_sec()) + "-" + std::to_string(seq);
    req.model = root.has("model") ? root.at("model").as_string_or(cfg_.model_id) : cfg_.model_id;
    req.stream = root.has("stream") ? root.at("stream").as_bool(false) : false;

    if (const auto* so = root.get("stream_options"); so && so->is_object()) {
        if (const auto* iu = so->get("include_usage")) req.include_usage = iu->as_bool(true);
    }

    // Sampling parameters (top-level with `sampling_params` fallback)
    const json::Value* sp_obj = root.get("sampling_params");
    auto get_num = [&](const char* key) -> const json::Value* {
        if (const auto* v = root.get(key); v && v->is_number()) return v;
        if (sp_obj && sp_obj->is_object()) {
            if (const auto* v = sp_obj->get(key); v && v->is_number()) return v;
        }
        return nullptr;
    };

    if (const auto* v = get_num("temperature"))
        req.sampling.temperature = static_cast<float>(v->as_double(1.0));
    if (const auto* v = get_num("top_p"))
        req.sampling.top_p = static_cast<float>(v->as_double(1.0));
    if (const auto* v = get_num("min_p"))
        req.sampling.min_p = static_cast<float>(v->as_double(0.005));
    if (const auto* v = get_num("top_k"))
        req.sampling.top_k = static_cast<int32_t>(v->as_int(0));

    bool explicit_max_tokens = false;
    if (const auto* v = root.get("max_completion_tokens"); v && v->is_number()) {
        req.sampling.max_tokens = static_cast<int32_t>(v->as_int(49152));
        explicit_max_tokens = true;
    } else if (const auto* v2 = root.get("max_tokens"); v2 && v2->is_number()) {
        req.sampling.max_tokens = static_cast<int32_t>(v2->as_int(49152));
        explicit_max_tokens = true;
    } else if (sp_obj && sp_obj->is_object()) {
        if (const auto* v3 = sp_obj->get("max_new_tokens"); v3 && v3->is_number()) {
            req.sampling.max_tokens = static_cast<int32_t>(v3->as_int(49152));
            explicit_max_tokens = true;
        }
    }

    if (const auto* v = get_num("seed"))
        req.sampling.seed = v->as_int(-1);
    if (const auto* v = root.get("ignore_eos"); v && v->is_bool()) {
        req.sampling.ignore_eos = v->b_val;
    } else if (sp_obj && sp_obj->is_object()) {
        if (const auto* v2 = sp_obj->get("ignore_eos"); v2 && v2->is_bool()) {
            req.sampling.ignore_eos = v2->b_val;
        }
    }
    const json::Value* stop_v = root.get("stop");
    if (!stop_v && sp_obj && sp_obj->is_object()) stop_v = sp_obj->get("stop");
    if (stop_v) {
        if (stop_v->is_string()) req.sampling.stop.push_back(stop_v->s_val);
        else if (stop_v->is_array()) {
            for (const auto& s : stop_v->a_val) if (s.is_string()) req.sampling.stop.push_back(s.s_val);
        }
    }

    // Reasoning effort & thinking budget (OpenAI / chat_template_kwargs / extra_body / output_config)
    parse_reasoning_and_budget(root, /*is_anthropic=*/false, req);

    if (const auto* v = root.get("continue_final_message"); v && v->is_bool()) {
        req.format_opts.continue_final_message = v->b_val;
    }

    // Tool choice (`auto`, `none`, `required`, or `{"type":"function","function":{"name":...}}`)
    bool tool_choice_required = false;
    bool tool_choice_named = false;
    std::string tool_choice_name;
    if (const auto* tc = root.get("tool_choice")) {
        if (tc->is_string()) {
            req.format_opts.tool_choice = tc->s_val;
            if (tc->s_val == "required" || tc->s_val == "any") {
                tool_choice_required = true;
            } else if (tc->s_val != "auto" && tc->s_val != "none" && !tc->s_val.empty()) {
                tool_choice_named = true;
                tool_choice_name = tc->s_val;
            }
        } else if (tc->is_object()) {
            std::string ttype = tc->has("type") ? tc->at("type").as_string_or("") : "";
            if (ttype == "function" && tc->has("function") && tc->at("function").is_object()) {
                const auto& fn = tc->at("function");
                req.format_opts.tool_choice = fn.has("name") ? fn.at("name").as_string_or("auto") : "auto";
                tool_choice_named = true;
                tool_choice_name = req.format_opts.tool_choice;
            } else if (ttype == "required" || ttype == "any") {
                req.format_opts.tool_choice = ttype;
                tool_choice_required = true;
            } else if (!ttype.empty()) {
                req.format_opts.tool_choice = ttype;
            }
        }
    }

    // Tools & response_format json_schema
    const bool use_canonical_tools = canonical_tools_enabled();
    if (req.format_opts.tool_choice != "none") {
        if (const auto* tools = root.get("tools"); tools && tools->is_array() && !tools->a_val.empty()) {
            if (tool_choice_named) {
                json::Value filtered;
                filtered.type = json::Type::Array;
                for (const auto& tool : tools->a_val) {
                    const auto* fn = tool.get("function");
                    if (fn && fn->is_object() && fn->has("name") &&
                        fn->at("name").as_string_or("") == tool_choice_name) {
                        filtered.a_val.push_back(tool);
                    }
                }
                if (filtered.a_val.empty()) {
                    send_json_error(fd, 400, "Bad Request", "invalid_request_error",
                                    "tool_choice names an unknown function: " + tool_choice_name);
                    return;
                }
                req.format_opts.tools_json = use_canonical_tools
                    ? canonicalize_openai_tools_array(filtered.a_val)
                    : to_json_string(filtered);
            } else {
                req.format_opts.tools_json = use_canonical_tools
                    ? canonicalize_openai_tools_array(tools->a_val)
                    : to_json_string(*tools);
            }
        } else if (tool_choice_named) {
            send_json_error(fd, 400, "Bad Request", "invalid_request_error",
                            "tool_choice names an unknown function: " + tool_choice_name);
            return;
        }
    }
    if (const auto* rf = root.get("response_format"); rf && rf->is_object()) {
        if (const auto* js = rf->get("json_schema"); js && js->is_object()) {
            if (const auto* sch = js->get("schema"); sch && sch->is_object()) {
                req.format_opts.json_schema_json = use_canonical_tools
                    ? canonicalize_json_keys(*sch)
                    : to_json_string(*sch);
            }
        } else if (const auto* ty = rf->get("type"); ty && ty->as_string_or("") == "json_object" && json_guard_enabled()) {
            // Tell the model too: a guard alone would force prose into a JSON shell.
            req.format_opts.json_schema_json = "{\"type\": \"object\"}";
        }
    }
    req.sampling.ban_tool_calls =
        (req.format_opts.tools_json.empty() && req.format_opts.tools.empty()) ||
        req.format_opts.tool_choice == "none";
    if (!req.sampling.ban_tool_calls) req.sampling.tool_names = collect_tool_names(req.format_opts.tools_json);

    // Messages (text + multimodal image_url/image + assistant tool_calls + tool name/tool_call_id)
    const auto* msgs = root.get("messages");
    if (!msgs || !msgs->is_array() || msgs->a_val.empty()) {
        send_json_error(fd, 400, "Bad Request", "invalid_request_error", "messages must be a non-empty array");
        return;
    }
    for (const auto& m : msgs->a_val) {
        if (!m.is_object()) continue;
        ChatMessage cm;
        cm.role = m.has("role") ? m.at("role").as_string_or("user") : "user";
        if (const auto* c = m.get("content")) {
            extract_content_and_images(*c, cm.content, cm.images);
        }
        if (const auto* rc = m.get("reasoning_content"); rc && rc->is_string()) {
            cm.reasoning_content = rc->s_val;
        } else if (const auto* r = m.get("reasoning"); r && r->is_string()) {
            cm.reasoning_content = r->s_val;
        }
        if (const auto* tcid = m.get("tool_call_id"); tcid && tcid->is_string()) {
            cm.tool_call_id = tcid->s_val;
        }
        if (const auto* nm = m.get("name"); nm && nm->is_string()) {
            cm.name = nm->s_val;
        }
        if (const auto* tcs = m.get("tool_calls"); tcs && tcs->is_array()) {
            for (const auto& tc : tcs->a_val) {
                if (!tc.is_object()) continue;
                ToolCall call;
                call.id = tc.has("id") ? tc.at("id").as_string_or("call00001") : "call00001";
                if (const auto* fn = tc.get("function"); fn && fn->is_object()) {
                    call.name = fn->has("name") ? fn->at("name").as_string_or("") : "";
                    if (const auto* args = fn->get("arguments")) {
                        call.arguments_json = args->is_string() ? args->s_val : to_json_string(*args);
                    }
                }
                if (!call.name.empty()) cm.tool_calls.push_back(std::move(call));
            }
        }
        req.messages.push_back(std::move(cm));
    }

    apply_forced_tool_choice_directive(req.messages, tool_choice_required,
                                       tool_choice_named ? tool_choice_name : "");

    // Pre-tokenize prompt and validate context window BEFORE queuing generation!
    auto formatted = tokenizer_.format_chat_v15_multimodal(req.messages, req.format_opts);
    req.prompt_ids = std::move(formatted.tokens);
    req.sampling.json_constraints = collect_json_constraints(req, root, tokenizer_.special());
    req.image_spans = std::move(formatted.image_spans);
    collect_prompt_images(req.messages, req.image_spans, req.images);
    if (const char* remote = remote_image_url_error(req.images)) {
        send_json_error(fd, 400, "Bad Request", "invalid_request_error", remote);
        return;
    }

    const int32_t limit = cfg_.max_model_len;
    const int32_t prompt_toks = static_cast<int32_t>(req.prompt_ids.size());
    if (!explicit_max_tokens && prompt_toks < limit &&
        static_cast<int64_t>(prompt_toks) + static_cast<int64_t>(req.sampling.max_tokens) > static_cast<int64_t>(limit)) {
        req.sampling.max_tokens = std::max<int32_t>(1, limit - prompt_toks);
    }
    if (limit > 0 &&
        (prompt_toks >= limit ||
         static_cast<int64_t>(prompt_toks) + static_cast<int64_t>(req.sampling.max_tokens) > static_cast<int64_t>(limit))) {
        std::string msg =
            "This model's maximum context length is " + std::to_string(limit) +
            " tokens. However, your messages resulted in " + std::to_string(prompt_toks) +
            " tokens (" + std::to_string(prompt_toks) + " + " + std::to_string(req.sampling.max_tokens) +
            " > " + std::to_string(limit) +
            " exceed context limit). Please reduce the length of the messages or completion.";
        send_json_error(fd, 400, "Bad Request", "invalid_request_error", msg);
        return;
    }

    ActiveGuard active_guard(active_requests_);

    const int64_t created = now_epoch_sec();
    GenerationStats stats;
    stats.prompt_tokens = prompt_toks;
    auto stream_finalizer = StreamFinalizer(this, begin_stream(req), stats);
    auto begin_delivery = [&] {
        begin_stream_delivery(stream_finalizer.id());
        active_guard.release();
    };
    const int32_t probed_prefix = probe_prefix_match_tokens(req.prompt_ids);

    if (!req.stream) {
        std::vector<int32_t> generated_ids;
        generated_ids.reserve(static_cast<size_t>(std::max(16, req.sampling.max_tokens)));
        StopSequenceMatcher stop_matcher(req.sampling.stop);
        ToolCallStreamParser stop_parser(tokenizer_, seq ^ static_cast<uint64_t>(created));
        bool seq_stopped = false;
        auto stop_on_event = [&](const StreamEvent& ev) {
            if (seq_stopped || stop_matcher.empty() || ev.kind != StreamEventKind::Content) return;
            std::string out;
            if (stop_matcher.feed(ev.text, out)) seq_stopped = true;
        };
        dispatch_generation(fd, req, [&](int32_t id) -> bool {
            generated_ids.push_back(id);
            if (!seq_stopped && !stop_matcher.empty() && id != tokenizer_.special().eos) {
                stop_parser.feed_token(id, stop_on_event);
                if (seq_stopped) return false;
            }
            return running_.load(std::memory_order_relaxed);
        }, stats, stream_finalizer);
        if (stats.prompt_tokens <= 0) stats.prompt_tokens = prompt_toks;
        const bool client_gone = is_client_disconnected(fd);
        ParsedAssistantOutput parsed;
        std::string matched_stop;
        if (stats.error.empty()) {
            ToolCallStreamParser out_parser(tokenizer_);
            if (req.sampling.tool_names) out_parser.set_declared_tool_names(*req.sampling.tool_names);
            parsed = out_parser.parse_all(generated_ids);
            stats.tool_calls_rejected = out_parser.rejected_tool_calls();
            if (!parsed.content.empty() && !req.sampling.stop.empty() &&
                truncate_at_stop(parsed.content, req.sampling.stop, matched_stop)) {
                seq_stopped = true;
            }
        }
        if (client_gone && stats.error.empty()) {
            stats.cancelled = true;
        } else if (seq_stopped) {
            stats.finish_reason = "stop";
            stats.cancelled = false;
        }
        std::string finish_reason = seq_stopped ? "stop"
                                                : (!stats.cancelled && !parsed.tool_calls.empty() ? "tool_calls" : stats.finish_reason);
        if (!seq_stopped && !stats.cancelled && !parsed.tool_calls.empty()) stats.finish_reason = finish_reason;
        if (client_gone) {
            record_metrics(stats, req.request_id);
            return;
        }

        if (!stats.error.empty()) {
            begin_delivery();
            record_metrics(stats, req.request_id);
            send_generation_json_error(fd, stats);
            return;
        }

        std::string resp;
        resp.reserve(512 + parsed.content.size() + parsed.reasoning.size());
        resp += "{\"id\":" + json_quote(req.request_id);
        resp += ",\"object\":\"chat.completion\",\"created\":" + std::to_string(created);
        resp += ",\"model\":" + json_quote(req.model);
        resp += ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
        if (parsed.content.empty() && !parsed.tool_calls.empty()) {
            resp += "null";
        } else {
            append_json_escaped(resp, parsed.content);
        }
        if (!parsed.reasoning.empty()) {
            resp += ",\"reasoning_content\":";
            append_json_escaped(resp, parsed.reasoning);
            resp += ",\"reasoning\":";
            append_json_escaped(resp, parsed.reasoning);
        }
        if (!parsed.tool_calls.empty()) {
            resp += ",\"tool_calls\":[";
            for (size_t i = 0; i < parsed.tool_calls.size(); ++i) {
                if (i > 0) resp.push_back(',');
                const auto& tc = parsed.tool_calls[i];
                resp += "{\"id\":" + json_quote(tc.id) + ",\"type\":\"function\",\"function\":{\"name\":";
                append_json_escaped(resp, tc.name);
                resp += ",\"arguments\":";
                append_json_escaped(resp, tc.arguments_json);
                resp += "}}";
            }
            resp.push_back(']');
        }
        resp += "},\"finish_reason\":" + json_quote(finish_reason) + guard_stop_reason_json(stats, seq_stopped) +
                 "}],\"usage\":{\"prompt_tokens\":";
        resp += std::to_string(stats.prompt_tokens);
        resp += ",\"completion_tokens\":" + std::to_string(stats.completion_tokens);
        resp += ",\"total_tokens\":" + std::to_string(stats.prompt_tokens + stats.completion_tokens);
        resp += ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(std::max(0, stats.cached_prefix_tokens)) + "}";
        resp += "}}";
        const int32_t cached_toks = std::max(0, stats.cached_prefix_tokens);
        const std::string cache_hdrs = format_spark_cache_headers(std::max(probed_prefix, cached_toks), cached_toks);
        begin_delivery();
        record_metrics(stats, req.request_id);
        if (!send_http_response(fd, 200, "OK", "application/json", resp, cache_hdrs)) {
            if (stats.error.empty()) stats.cancelled = true;
        }
        return;
    }

    // Streaming SSE path (OpenAI / OpenClaw / Claudio parity)
    if (!begin_sse_response(fd, format_spark_cache_headers(probed_prefix, probed_prefix))) {
        stats.cancelled = true;
        record_metrics(stats, req.request_id);
        return;
    }

    const std::string chunk_hdr =
        "{\"id\":" + json_quote(req.request_id) +
        ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
        ",\"model\":" + json_quote(req.model);
    const std::string chunk_prefix = chunk_hdr + ",\"choices\":[{\"index\":0,\"delta\":";

    bool client_ok = send_sse_data(fd, chunk_prefix + "{\"role\":\"assistant\"},\"finish_reason\":null}]}");

    ToolCallStreamParser parser(tokenizer_, seq ^ static_cast<uint64_t>(created));
    if (req.sampling.tool_names) parser.set_declared_tool_names(*req.sampling.tool_names);

    std::string sse_buf;
    sse_buf.reserve(chunk_prefix.size() + 256);

    auto emit_raw = [&](const StreamEvent& ev) {
        if (!client_ok) return;
        std::string delta_json = ToolCallStreamParser::format_openai_delta(ev);
        if (delta_json.empty()) return;
        sse_buf.clear();
        sse_buf += "data: ";
        sse_buf += chunk_prefix;
        sse_buf += delta_json;
        sse_buf += ",\"finish_reason\":null}]}\n\n";
        client_ok = send_all(fd, sse_buf);
    };
    auto emit_content = [&](std::string_view text) {
        StreamEvent cev;
        cev.kind = StreamEventKind::Content;
        cev.text = text;
        emit_raw(cev);
    };
    StopSequenceMatcher stop_matcher(req.sampling.stop);
    bool seq_stopped = false;
    std::string matched_stop;
    auto emit_event = [&](const StreamEvent& ev) {
        if (!client_ok || seq_stopped) return;
        if (ev.kind == StreamEventKind::Content) {
            std::string out;
            const bool hit = stop_matcher.feed(ev.text, out);
            if (!out.empty()) emit_content(out);
            if (hit) { seq_stopped = true; matched_stop = stop_matcher.matched(); }
            return;
        }
        std::string out;
        stop_matcher.flush(out);
        if (!out.empty()) emit_content(out);
        emit_raw(ev);
    };

    dispatch_generation(fd, req, [&](int32_t token_id) -> bool {
        if (!client_ok || !running_.load(std::memory_order_relaxed)) return false;
        if (token_id == tokenizer_.special().eos && !req.sampling.ignore_eos) return false;
        parser.feed_token(token_id, emit_event);
        return client_ok && !seq_stopped;
    }, stats, stream_finalizer);

    if (is_client_disconnected(fd)) client_ok = false;
    if (stats.prompt_tokens <= 0) stats.prompt_tokens = prompt_toks;
    if (stats.error.empty()) {
        parser.finish(emit_event);
        std::string tail;
        stop_matcher.flush(tail);
        if (!tail.empty()) emit_content(tail);
    }
    if (seq_stopped) {
        stats.finish_reason = "stop";
        stats.cancelled = false;
    } else if (!client_ok && stats.error.empty()) {
        stats.cancelled = true;
    }
    std::string finish_reason = seq_stopped ? "stop"
                                            : (!stats.cancelled && parser.has_tool_calls() ? "tool_calls" : stats.finish_reason);
    if (!seq_stopped && !stats.cancelled && parser.has_tool_calls()) stats.finish_reason = finish_reason;
    stats.tool_calls_rejected = parser.rejected_tool_calls();
    begin_delivery();
    record_metrics(stats, req.request_id);
    if (!stats.error.empty()) {
        if (client_ok) {
            std::string err_payload = openai_stream_error_payload(stats);
            send_sse_data(fd, err_payload);
            send_sse_data(fd, "[DONE]");
        }
        return;
    }

    if (client_ok) {
        // 1. Final choice chunk with finish_reason
        std::string finish_chunk = chunk_prefix + "{},\"finish_reason\":" + json_quote(finish_reason) +
                                   guard_stop_reason_json(stats, seq_stopped) + "}]}";
        client_ok = send_sse_data(fd, finish_chunk);

        // 2. Exact OpenAI/OpenClaw final usage-only SSE chunk (`choices: []`) right before `data: [DONE]`
        if (client_ok && req.include_usage) {
            std::string usage_chunk =
                chunk_hdr + ",\"choices\":[],\"usage\":{\"prompt_tokens\":" +
                std::to_string(stats.prompt_tokens) +
                ",\"completion_tokens\":" + std::to_string(stats.completion_tokens) +
                ",\"total_tokens\":" + std::to_string(stats.prompt_tokens + stats.completion_tokens) +
                ",\"prompt_tokens_details\":{\"cached_tokens\":" +
                std::to_string(std::max(0, stats.cached_prefix_tokens)) + "}}}";
            client_ok = send_sse_data(fd, usage_chunk);
        }

        // 3. Stream terminator
        if (client_ok) {
            client_ok = send_sse_data(fd, "[DONE]");
        }
    }
    if (!client_ok && stats.error.empty()) stats.cancelled = true;
}

// ---------------------------------------------------------------------------
// POST /v1/messages (Anthropic Messages API for Claude Code / OpenClaw)
// ---------------------------------------------------------------------------

void HttpServer::handle_anthropic_messages(int fd, const std::string& body) {
    json::Value root;
    try {
        root = json::parse(body);
        if (!root.is_object()) throw std::runtime_error("root must be JSON object");
    } catch (const std::exception& e) {
        send_anthropic_error(fd, 400, "Bad Request", "invalid_request_error", e.what());
        return;
    }

    GenerationRequest req;
    req.format_opts.reasoning_replay_turns = configured_reasoning_replay_turns();
    const uint64_t seq = req_seq_.fetch_add(1);
    req.request_id = "msg_" + std::to_string(now_epoch_sec()) + "_" + std::to_string(seq);
    req.model = root.has("model") ? root.at("model").as_string_or(cfg_.model_id) : cfg_.model_id;
    req.stream = root.has("stream") ? root.at("stream").as_bool(false) : false;

    // Sampling
    if (const auto* v = root.get("max_tokens"); v && v->is_number())
        req.sampling.max_tokens = static_cast<int32_t>(v->as_int(49152));
    if (const auto* v = root.get("temperature"); v && v->is_number())
        req.sampling.temperature = static_cast<float>(v->as_double(1.0));
    if (const auto* v = root.get("top_p"); v && v->is_number())
        req.sampling.top_p = static_cast<float>(v->as_double(1.0));
    if (const auto* v = root.get("top_k"); v && v->is_number())
        req.sampling.top_k = static_cast<int32_t>(v->as_int(0));
    if (const auto* v = root.get("stop_sequences"); v && v->is_array()) {
        for (const auto& s : v->a_val) if (s.is_string()) req.sampling.stop.push_back(s.s_val);
    }

    // Anthropic `thinking` + `output_config.effort` + `thinking_budget` + `chat_template_kwargs`
    parse_reasoning_and_budget(root, /*is_anthropic=*/true, req);

    // Anthropic `tool_choice` ({type: "auto"|"none"|"any"|"tool", name?})
    bool tool_choice_required = false;
    bool tool_choice_named = false;
    std::string tool_choice_name;
    if (const auto* tc = root.get("tool_choice"); tc && tc->is_object()) {
        std::string ttype = tc->has("type") ? tc->at("type").as_string_or("auto") : "auto";
        if (ttype == "tool" && tc->has("name")) {
            req.format_opts.tool_choice = tc->at("name").as_string_or("auto");
            tool_choice_named = true;
            tool_choice_name = req.format_opts.tool_choice;
        } else {
            req.format_opts.tool_choice = ttype;
            if (ttype == "any") tool_choice_required = true;
        }
    }

    // Convert Anthropic `tools` [{name, description, input_schema, cache_control?}] -> Mistral/OpenAI tools array
    const bool use_canonical_tools = canonical_tools_enabled();
    std::vector<AnthropicCacheControlBreakpoint> cache_control_bps;
    if (req.format_opts.tool_choice != "none") {
        if (const auto* tools = root.get("tools"); tools && tools->is_array() && !tools->a_val.empty()) {
            std::vector<size_t> order;
            order.reserve(tools->a_val.size());
            for (size_t i = 0; i < tools->a_val.size(); ++i) {
                const auto& t = tools->a_val[i];
                if (!t.is_object() || !t.has("name")) continue;
                if (tool_choice_named && t.at("name").as_string_or("") != tool_choice_name) continue;
                order.push_back(i);
            }
            if (use_canonical_tools) {
                std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                    return tools->a_val[a].at("name").as_string_or("") <
                           tools->a_val[b].at("name").as_string_or("");
                });
            }

            std::string tjson = "[";
            bool first = true;
            for (size_t idx : order) {
                const auto& t = tools->a_val[idx];
                std::string cc_ttl;
                if (parse_cache_control_ephemeral(t, cc_ttl)) {
                    cache_control_bps.push_back(AnthropicCacheControlBreakpoint{
                        AnthropicCacheControlBreakpoint::Scope::Tools, 0, 0, std::move(cc_ttl)});
                }
                if (!first) tjson += ", ";
                first = false;
                tjson += "{\"type\": \"function\", \"function\": {\"name\": ";
                append_json_escaped(tjson, t.at("name").as_string_or(""));
                if (const auto* desc = t.get("description"); desc && desc->is_string()) {
                    tjson += ", \"description\": ";
                    append_json_escaped(tjson, desc->s_val);
                }
                if (const auto* sch = t.get("input_schema"); sch && sch->is_object()) {
                    tjson += ", \"parameters\": ";
                    if (use_canonical_tools) {
                        canonicalize_json_keys(*sch, tjson, false);
                    } else {
                        serialize_json_value(*sch, tjson);
                    }
                }
                tjson += "}}";
            }
            tjson.push_back(']');
            if (!first) req.format_opts.tools_json = std::move(tjson);
            else if (tool_choice_named) {
                send_anthropic_error(fd, 400, "Bad Request", "invalid_request_error",
                                     "tool_choice names an unknown tool: " + tool_choice_name);
                return;
            }
        } else if (tool_choice_named) {
            send_anthropic_error(fd, 400, "Bad Request", "invalid_request_error",
                                 "tool_choice names an unknown tool: " + tool_choice_name);
            return;
        }
    }
    req.sampling.ban_tool_calls =
        (req.format_opts.tools_json.empty() && req.format_opts.tools.empty()) ||
        req.format_opts.tool_choice == "none";
    if (!req.sampling.ban_tool_calls) req.sampling.tool_names = collect_tool_names(req.format_opts.tools_json);

    // Optional top-level `system` (string OR array of {type:"text", text, cache_control?})
    if (const auto* sys = root.get("system")) {
        std::string sys_text;
        if (sys->is_string()) {
            sys_text = sys->s_val;
        } else if (sys->is_array()) {
            for (const auto& part : sys->a_val) {
                if (part.is_string()) {
                    sys_text += part.s_val;
                } else if (part.is_object()) {
                    std::string ptype = part.has("type") ? part.at("type").as_string_or("") : "";
                    if (ptype == "text" && part.has("text")) {
                        sys_text += part.at("text").as_string_or("");
                    }
                    std::string cc_ttl;
                    if (parse_cache_control_ephemeral(part, cc_ttl)) {
                        cache_control_bps.push_back(AnthropicCacheControlBreakpoint{
                            AnthropicCacheControlBreakpoint::Scope::System, 0, sys_text.size(), std::move(cc_ttl)});
                    }
                }
            }
        }
        if (!sys_text.empty()) {
            req.messages.push_back(ChatMessage{"system", std::move(sys_text), "", {}, ""});
        }
    }

    // Anthropic `messages` (handles text, image, thinking, tool_use, tool_result, and cache_control blocks)
    const auto* msgs = root.get("messages");
    if (!msgs || !msgs->is_array() || msgs->a_val.empty()) {
        send_anthropic_error(fd, 400, "Bad Request", "invalid_request_error", "messages must be a non-empty array");
        return;
    }
    for (const auto& m : msgs->a_val) {
        if (!m.is_object()) continue;
        std::string role = m.has("role") ? m.at("role").as_string_or("user") : "user";
        const auto* content = m.get("content");
        if (!content) continue;
        if (content->is_string()) {
            req.messages.push_back(ChatMessage{role, content->s_val, "", {}, ""});
            continue;
        }
        if (!content->is_array()) continue;

        if (role == "assistant") {
            ChatMessage cm;
            cm.role = "assistant";
            const size_t msg_idx = req.messages.size();
            for (const auto& blk : content->a_val) {
                if (!blk.is_object()) continue;
                std::string bt = blk.has("type") ? blk.at("type").as_string_or("") : "";
                if (bt == "text" && blk.has("text")) {
                    cm.content += blk.at("text").as_string_or("");
                } else if (bt == "thinking" && blk.has("thinking")) {
                    cm.reasoning_content += blk.at("thinking").as_string_or("");
                } else if (bt == "tool_use") {
                    ToolCall tc;
                    tc.id = blk.has("id") ? blk.at("id").as_string_or("call00001") : "call00001";
                    tc.name = blk.has("name") ? blk.at("name").as_string_or("") : "";
                    if (const auto* inp = blk.get("input")) {
                        tc.arguments_json = use_canonical_tools
                            ? canonicalize_json_keys(*inp)
                            : to_json_string(*inp);
                    } else {
                        tc.arguments_json = "{}";
                    }
                    if (!tc.name.empty()) cm.tool_calls.push_back(std::move(tc));
                }
                std::string cc_ttl;
                if (parse_cache_control_ephemeral(blk, cc_ttl)) {
                    cache_control_bps.push_back(AnthropicCacheControlBreakpoint{
                        AnthropicCacheControlBreakpoint::Scope::MessageBlock, msg_idx, cm.content.size(), std::move(cc_ttl)});
                }
            }
            req.messages.push_back(std::move(cm));
        } else {
            // User message may contain `tool_result` blocks (mapped to Mistral "tool" messages),
            // `text` blocks, `image` blocks, and `cache_control` breakpoints.
            ChatMessage user_msg;
            user_msg.role = "user";
            for (const auto& blk : content->a_val) {
                if (!blk.is_object()) continue;
                std::string bt = blk.has("type") ? blk.at("type").as_string_or("") : "";
                std::string cc_ttl;
                const bool has_cc = parse_cache_control_ephemeral(blk, cc_ttl);
                if (bt == "tool_result") {
                    if (!user_msg.content.empty() || !user_msg.images.empty()) {
                        req.messages.push_back(std::move(user_msg));
                        user_msg = ChatMessage{};
                        user_msg.role = "user";
                    }
                    ChatMessage tm;
                    tm.role = "tool";
                    tm.tool_call_id = blk.has("tool_use_id") ? blk.at("tool_use_id").as_string_or("") : "";
                    if (const auto* tc = blk.get("content")) {
                        extract_content_and_images(*tc, tm.content, tm.images);
                    }
                    const size_t tm_idx = req.messages.size();
                    const size_t tm_len = tm.content.size();
                    req.messages.push_back(std::move(tm));
                    if (has_cc) {
                        cache_control_bps.push_back(AnthropicCacheControlBreakpoint{
                            AnthropicCacheControlBreakpoint::Scope::MessageBlock, tm_idx, tm_len, std::move(cc_ttl)});
                    }
                } else if (bt == "text" && blk.has("text")) {
                    user_msg.content += blk.at("text").as_string_or("");
                    if (has_cc) {
                        cache_control_bps.push_back(AnthropicCacheControlBreakpoint{
                            AnthropicCacheControlBreakpoint::Scope::MessageBlock, req.messages.size(), user_msg.content.size(), std::move(cc_ttl)});
                    }
                } else {
                    ImageAttachment img;
                    if (parse_image_content_part(blk, user_msg.content.size(), img)) {
                        user_msg.images.push_back(std::move(img));
                    }
                    if (has_cc) {
                        cache_control_bps.push_back(AnthropicCacheControlBreakpoint{
                            AnthropicCacheControlBreakpoint::Scope::MessageBlock, req.messages.size(), user_msg.content.size(), std::move(cc_ttl)});
                    }
                }
            }
            if (!user_msg.content.empty() || !user_msg.images.empty()) {
                req.messages.push_back(std::move(user_msg));
            }
        }
    }

    apply_forced_tool_choice_directive(req.messages, tool_choice_required,
                                       tool_choice_named ? tool_choice_name : "");

    // Pre-tokenize prompt and check Anthropic context overflow BEFORE queuing!
    auto formatted = tokenizer_.format_chat_v15_multimodal(req.messages, req.format_opts);
    req.prompt_ids = std::move(formatted.tokens);
    req.sampling.json_constraints = collect_json_constraints(req, root, tokenizer_.special());
    req.image_spans = std::move(formatted.image_spans);
    collect_prompt_images(req.messages, req.image_spans, req.images);
    if (const char* remote = remote_image_url_error(req.images)) {
        send_anthropic_error(fd, 400, "Bad Request", "invalid_request_error", remote);
        return;
    }

    // Resolve Anthropic `cache_control: {"type": "ephemeral"}` block boundaries (zero PII).
    const std::vector<uint32_t> resolved_cc_toks =
        resolve_cache_control_token_boundaries(req.prompt_ids, tokenizer_.special(), cache_control_bps);
    const size_t cc_block_count = cache_control_bps.size();
    (void)resolved_cc_toks;

    const int32_t limit = cfg_.max_model_len;
    const int32_t prompt_toks = static_cast<int32_t>(req.prompt_ids.size());
    if (limit > 0 && prompt_toks >= limit) {
        std::string msg =
            "prompt is too long: " + std::to_string(prompt_toks) +
            " tokens > " + std::to_string(limit) + " maximum";
        send_anthropic_error(fd, 400, "Bad Request", "invalid_request_error", msg);
        return;
    }
    if (limit > 0 && req.sampling.max_tokens > limit - prompt_toks) {
        req.sampling.max_tokens = std::max<int32_t>(1, limit - prompt_toks);
    }

    ActiveGuard active_guard(active_requests_);

    GenerationStats stats;
    stats.prompt_tokens = prompt_toks;
    auto stream_finalizer = StreamFinalizer(this, begin_stream(req), stats);
    auto begin_delivery = [&] {
        begin_stream_delivery(stream_finalizer.id());
        active_guard.release();
    };
    const int32_t probed_prefix = probe_prefix_match_tokens(req.prompt_ids);
    auto map_stop_reason = [](const std::string& fr, bool has_tools, bool seq_stopped = false) -> const char* {
        if (seq_stopped) return "stop_sequence";
        if (has_tools) return "tool_use";
        if (fr == "length") return "max_tokens";
        return "end_turn";
    };

    if (!req.stream) {
        std::vector<int32_t> generated_ids;
        generated_ids.reserve(static_cast<size_t>(std::max(16, req.sampling.max_tokens)));
        StopSequenceMatcher stop_matcher(req.sampling.stop);
        ToolCallStreamParser stop_parser(tokenizer_, seq ^ static_cast<uint64_t>(now_epoch_sec()));
        bool seq_stopped = false;
        auto stop_on_event = [&](const StreamEvent& ev) {
            if (seq_stopped || stop_matcher.empty() || ev.kind != StreamEventKind::Content) return;
            std::string out;
            if (stop_matcher.feed(ev.text, out)) seq_stopped = true;
        };
        dispatch_generation(fd, req, [&](int32_t id) -> bool {
            generated_ids.push_back(id);
            if (!seq_stopped && !stop_matcher.empty() && id != tokenizer_.special().eos) {
                stop_parser.feed_token(id, stop_on_event);
                if (seq_stopped) return false;
            }
            return running_.load(std::memory_order_relaxed);
        }, stats, stream_finalizer);
        if (stats.prompt_tokens <= 0) stats.prompt_tokens = prompt_toks;
        const bool client_gone = is_client_disconnected(fd);
        ParsedAssistantOutput parsed;
        std::string matched_stop;
        if (stats.error.empty()) {
            ToolCallStreamParser out_parser(tokenizer_);
            if (req.sampling.tool_names) out_parser.set_declared_tool_names(*req.sampling.tool_names);
            parsed = out_parser.parse_all(generated_ids);
            stats.tool_calls_rejected = out_parser.rejected_tool_calls();
            if (!parsed.content.empty() && !req.sampling.stop.empty() &&
                truncate_at_stop(parsed.content, req.sampling.stop, matched_stop)) {
                seq_stopped = true;
            }
        }
        if (client_gone && stats.error.empty()) {
            stats.cancelled = true;
        } else if (seq_stopped) {
            stats.finish_reason = "stop";
            stats.cancelled = false;
        }
        if (!seq_stopped && !stats.cancelled && !parsed.tool_calls.empty()) stats.finish_reason = "tool_calls";
        const char* stop_reason = map_stop_reason(stats.finish_reason, !parsed.tool_calls.empty(), seq_stopped);
        if (client_gone) {
            record_metrics(stats, req.request_id);
            return;
        }

        if (!stats.error.empty()) {
            begin_delivery();
            record_metrics(stats, req.request_id);
            send_generation_anthropic_error(fd, stats);
            return;
        }

        std::string resp;
        resp.reserve(512 + parsed.content.size() + parsed.reasoning.size());
        resp += "{\"id\":" + json_quote(req.request_id) +
                ",\"type\":\"message\",\"role\":\"assistant\",\"model\":" + json_quote(req.model) +
                ",\"content\":[";
        bool first_blk = true;
        if (!parsed.reasoning.empty()) {
            resp += "{\"type\":\"thinking\",\"thinking\":";
            append_json_escaped(resp, parsed.reasoning);
            resp.push_back('}');
            first_blk = false;
        }
        if (!parsed.content.empty() || (parsed.reasoning.empty() && parsed.tool_calls.empty())) {
            if (!first_blk) resp.push_back(',');
            resp += "{\"type\":\"text\",\"text\":";
            append_json_escaped(resp, parsed.content);
            resp.push_back('}');
            first_blk = false;
        }
        for (const auto& tc : parsed.tool_calls) {
            if (!first_blk) resp.push_back(',');
            first_blk = false;
            resp += "{\"type\":\"tool_use\",\"id\":" + json_quote("toolu_" + tc.id) +
                    ",\"name\":" + json_quote(tc.name) +
                    ",\"input\":" + ensure_json_object(tc.arguments_json) + "}";
        }
        resp += "],\"stop_reason\":" + json_quote(stop_reason) +
                ",\"stop_sequence\":" + (seq_stopped ? json_quote(matched_stop) : std::string("null")) +
                ",\"usage\":{\"input_tokens\":" + std::to_string(stats.prompt_tokens) +
                ",\"cache_read_input_tokens\":" + std::to_string(std::max(0, stats.cached_prefix_tokens)) +
                ",\"output_tokens\":" + std::to_string(stats.completion_tokens) + "}}";
        const int32_t cached_toks = std::max(0, stats.cached_prefix_tokens);
        const std::string cache_hdrs = format_spark_cache_headers(
            std::max(probed_prefix, cached_toks), cached_toks, cc_block_count);
        begin_delivery();
        record_metrics(stats, req.request_id);
        if (!send_http_response(fd, 200, "OK", "application/json", resp, cache_hdrs)) {
            if (stats.error.empty()) stats.cancelled = true;
        }
        return;
    }

    // Anthropic Messages Streaming SSE
    if (!begin_sse_response(fd, format_spark_cache_headers(probed_prefix, probed_prefix, cc_block_count))) {
        stats.cancelled = true;
        record_metrics(stats, req.request_id);
        return;
    }

    const std::string msg_start =
        "{\"type\":\"message_start\",\"message\":{\"id\":" + json_quote(req.request_id) +
        ",\"type\":\"message\",\"role\":\"assistant\",\"model\":" + json_quote(req.model) +
        ",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,"
        "\"usage\":{\"input_tokens\":" + std::to_string(prompt_toks) + ",\"output_tokens\":0}}}";
    bool client_ok = send_anthropic_sse(fd, "message_start", msg_start);

    enum class ActiveBlock : uint8_t { None, Thinking, Text, ToolUse };
    ActiveBlock active_blk = ActiveBlock::None;
    int32_t blk_index = -1;

    auto close_block = [&]() {
        if (active_blk != ActiveBlock::None && client_ok) {
            client_ok = send_anthropic_sse(
                fd, "content_block_stop",
                "{\"type\":\"content_block_stop\",\"index\":" + std::to_string(blk_index) + "}");
            active_blk = ActiveBlock::None;
        }
    };

    ToolCallStreamParser parser(tokenizer_, seq ^ static_cast<uint64_t>(now_epoch_sec()));
    if (req.sampling.tool_names) parser.set_declared_tool_names(*req.sampling.tool_names);

    std::string sse_buf;
    sse_buf.reserve(512);

    auto emit_raw = [&](const StreamEvent& ev) {
        if (!client_ok) return;
        switch (ev.kind) {
            case StreamEventKind::Reasoning:
                if (active_blk != ActiveBlock::Thinking) {
                    close_block();
                    ++blk_index;
                    active_blk = ActiveBlock::Thinking;
                    client_ok = send_anthropic_sse(
                        fd, "content_block_start",
                        "{\"type\":\"content_block_start\",\"index\":" + std::to_string(blk_index) +
                        ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}");
                }
                if (client_ok) {
                    sse_buf.clear();
                    sse_buf += "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":";
                    sse_buf += std::to_string(blk_index);
                    sse_buf += ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":";
                    append_json_escaped(sse_buf, ev.text);
                    sse_buf += "}}\n\n";
                    client_ok = send_all(fd, sse_buf);
                }
                break;
            case StreamEventKind::Content:
                if (active_blk != ActiveBlock::Text) {
                    close_block();
                    ++blk_index;
                    active_blk = ActiveBlock::Text;
                    client_ok = send_anthropic_sse(
                        fd, "content_block_start",
                        "{\"type\":\"content_block_start\",\"index\":" + std::to_string(blk_index) +
                        ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}");
                }
                if (client_ok) {
                    sse_buf.clear();
                    sse_buf += "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":";
                    sse_buf += std::to_string(blk_index);
                    sse_buf += ",\"delta\":{\"type\":\"text_delta\",\"text\":";
                    append_json_escaped(sse_buf, ev.text);
                    sse_buf += "}}\n\n";
                    client_ok = send_all(fd, sse_buf);
                }
                break;
            case StreamEventKind::ToolCallStart:
                close_block();
                ++blk_index;
                active_blk = ActiveBlock::ToolUse;
                client_ok = send_anthropic_sse(
                    fd, "content_block_start",
                    ToolCallStreamParser::format_anthropic_tool_start(blk_index, ev.call_id, ev.text));
                break;
            case StreamEventKind::ToolCallArgsDelta:
                if (active_blk == ActiveBlock::ToolUse) {
                    client_ok = send_anthropic_sse(
                        fd, "content_block_delta",
                        ToolCallStreamParser::format_anthropic_tool_args_delta(blk_index, ev.text));
                }
                break;
            case StreamEventKind::ToolCallEnd:
                close_block();
                break;
        }
    };
    auto emit_content = [&](std::string_view text) {
        StreamEvent cev;
        cev.kind = StreamEventKind::Content;
        cev.text = text;
        emit_raw(cev);
    };
    StopSequenceMatcher stop_matcher(req.sampling.stop);
    bool seq_stopped = false;
    std::string matched_stop;
    auto emit_event = [&](const StreamEvent& ev) {
        if (!client_ok || seq_stopped) return;
        if (ev.kind == StreamEventKind::Content) {
            std::string out;
            const bool hit = stop_matcher.feed(ev.text, out);
            if (!out.empty()) emit_content(out);
            if (hit) { seq_stopped = true; matched_stop = stop_matcher.matched(); }
            return;
        }
        std::string out;
        stop_matcher.flush(out);
        if (!out.empty()) emit_content(out);
        emit_raw(ev);
    };

    dispatch_generation(fd, req, [&](int32_t token_id) -> bool {
        if (!client_ok || !running_.load(std::memory_order_relaxed)) return false;
        if (token_id == tokenizer_.special().eos && !req.sampling.ignore_eos) return false;
        parser.feed_token(token_id, emit_event);
        return client_ok && !seq_stopped;
    }, stats, stream_finalizer);

    if (is_client_disconnected(fd)) client_ok = false;
    if (stats.prompt_tokens <= 0) stats.prompt_tokens = prompt_toks;
    if (stats.error.empty()) {
        parser.finish(emit_event);
        std::string tail;
        stop_matcher.flush(tail);
        if (!tail.empty()) emit_content(tail);
    }
    stats.tool_calls_rejected = parser.rejected_tool_calls();
    const bool has_tools = parser.has_tool_calls();
    if (seq_stopped) {
        stats.finish_reason = "stop";
        stats.cancelled = false;
    } else if (!client_ok && stats.error.empty()) {
        stats.cancelled = true;
    }
    if (!seq_stopped && !stats.cancelled && has_tools) stats.finish_reason = "tool_calls";

    begin_delivery();
    record_metrics(stats, req.request_id);
    if (!stats.error.empty()) {
        if (client_ok) {
            std::string err_payload = anthropic_stream_error_payload(stats);
            send_anthropic_sse(fd, "error", err_payload);
        }
        return;
    }

    close_block();

    if (client_ok) {
        const char* stop_reason = map_stop_reason(stats.finish_reason, has_tools, seq_stopped);
        std::string md =
            "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":" + json_quote(stop_reason) +
            ",\"stop_sequence\":" + (seq_stopped ? json_quote(matched_stop) : std::string("null")) +
            "},\"usage\":{\"input_tokens\":" + std::to_string(stats.prompt_tokens) +
            ",\"cache_read_input_tokens\":" + std::to_string(std::max(0, stats.cached_prefix_tokens)) +
            ",\"output_tokens\":" + std::to_string(stats.completion_tokens) + "}}";
        client_ok = send_anthropic_sse(fd, "message_delta", md);
        if (client_ok) client_ok = send_anthropic_sse(fd, "message_stop", "{\"type\":\"message_stop\"}");
    }
    if (!client_ok && stats.error.empty()) stats.cancelled = true;
}

} // namespace chonk
