#include <cstdlib>
#include "../src/http_server.hpp"
#include "../src/json_min.hpp"

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace chonk;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                            \
        }                                                                        \
    } while (0)

static std::string raw_http_call(int port, const std::string& raw_req,
                                 const std::string& host = "127.0.0.1") {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return {};
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(fd);
        return {};
    }
    size_t sent = 0;
    while (sent < raw_req.size()) {
        ssize_t n = ::send(fd, raw_req.data() + sent, raw_req.size() - sent, 0);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
    std::string resp;
    char buf[4096];
    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    return resp;
}

static std::string non_loopback_ipv4() {
    ifaddrs* addrs = nullptr;
    if (::getifaddrs(&addrs) != 0) return {};
    std::string result;
    for (auto* it = addrs; it != nullptr; it = it->ifa_next) {
        if (!it->ifa_addr || it->ifa_addr->sa_family != AF_INET) continue;
        if (!(it->ifa_flags & IFF_UP) || (it->ifa_flags & IFF_LOOPBACK)) continue;
        const auto* addr = reinterpret_cast<const sockaddr_in*>(it->ifa_addr);
        char buf[INET_ADDRSTRLEN];
        if (::inet_ntop(AF_INET, &addr->sin_addr, buf, sizeof(buf))) {
            result = buf;
            break;
        }
    }
    ::freeifaddrs(addrs);
    return result;
}

static std::string http_body(const std::string& resp) {
    size_t p = resp.find("\r\n\r\n");
    return (p == std::string::npos) ? std::string{} : resp.substr(p + 4);
}

// Split an SSE body into the payload of each `data:` frame.
static std::vector<std::string> sse_data_frames(const std::string& body) {
    std::vector<std::string> frames;
    size_t pos = 0;
    while ((pos = body.find("data: ", pos)) != std::string::npos) {
        size_t eol = body.find("\n\n", pos);
        if (eol == std::string::npos) break;
        frames.push_back(body.substr(pos + 6, eol - (pos + 6)));
        pos = eol + 2;
    }
    return frames;
}

int main(int argc, char** argv) {
    // An untimed request contributes usage only. A fully cached request has zero compute.
    {
        TokenCounters counters;
        CHECK(counters.record_prefill(100, 80, 10.0) == 2000.0);
        CHECK(counters.record_prefill(100, 100, 1.0) == 0.0);
        CHECK(counters.record_prefill(100, 0, 0.0) == 0.0);
        CHECK(counters.total_prompt_tokens == 300);
        CHECK(counters.total_cached_prefix_tokens == 180);
        CHECK(counters.computed_prefill_tokens == 20);
        CHECK(counters.timed_prefills == 2);
        CHECK(counters.total_prefill_ms == 11.0);
    }

    const std::string tekken_path =
        (argc > 1) ? std::string(argv[1]) : (std::getenv("TEKKEN_JSON") ? std::string(std::getenv("TEKKEN_JSON")) : std::string("../meta/tekken.json"));

    TekkenTokenizer tok;
    std::string err;
    CHECK(tok.load(tekken_path, &err));

    HttpServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0; // Ephemeral port
    cfg.model_id = "mistralai/NemoChonk-Nano-95B-A7B-Preview";

    // Deterministic mock inference engine using real Tekken v15 encoding
    auto mock_gen = [&](const GenerationRequest& req,
                        const TokenEmitFn& emit_token,
                        GenerationStats& st) {
        auto prompt_ids = tok.format_chat_v15(req.messages, req.format_opts);
        st.prompt_tokens = static_cast<int32_t>(prompt_ids.size());
        st.prefill_ms = 5.0;
        st.decode_ms = 20.0;
        st.mtp_proposed = 12;
        st.mtp_accepted = 9; // 75% MTP acceptance

        std::vector<int32_t> out_ids;
        out_ids.push_back(tok.special().think);
        tok.encode_into("Reasoning effort=" + req.format_opts.reasoning_effort, out_ids);
        out_ids.push_back(tok.special().think_end);
        tok.encode_into("Hello from spark.cu!", out_ids);
        if (!req.format_opts.tools_json.empty()) {
            out_ids.push_back(tok.special().tool_calls);
            tok.encode_into("get_weather", out_ids);
            out_ids.push_back(tok.special().args);
            tok.encode_into("{\"city\":\"Lisbon\"}", out_ids);
        }
        out_ids.push_back(tok.special().eos);

        int emitted = 0;
        for (int32_t id : out_ids) {
            ++emitted;
            if (!emit_token(id)) break;
        }
        st.completion_tokens = emitted;
        st.finish_reason = "stop";
    };

    HttpServer srv(cfg, tok, mock_gen);
    int port = srv.start(&err);
    CHECK(port > 0);
    std::printf("[PASS] HttpServer listening on 127.0.0.1:%d\n", port);

    // Stream telemetry is opt-in, and the old unnamespaced route is not exposed.
    const std::string disabled_streams =
        raw_http_call(port, "GET /v1/streams HTTP/1.1\r\nHost: localhost\r\n\r\n");
    const std::string legacy_streams =
        raw_http_call(port, "GET /streams HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(disabled_streams.find("404 Not Found") != std::string::npos);
    CHECK(legacy_streams.find("404 Not Found") != std::string::npos);

    // 1. GET /health
    {
        auto r = raw_http_call(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r.find("200 OK") != std::string::npos);
        auto j = json::parse(http_body(r));
        CHECK(j.at("status").as_string() == "ok");
        CHECK(j.at("ready").as_bool() == true);
        std::printf("[PASS] GET /health\n");
    }

    // 2. GET /v1/models
    {
        auto r = raw_http_call(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r.find("200 OK") != std::string::npos);
        auto j = json::parse(http_body(r));
        CHECK(j.at("object").as_string() == "list");
        CHECK(j.at("data").as_array().size() == 1);
        CHECK(j.at("data").as_array()[0].at("id").as_string() == cfg.model_id);
        std::printf("[PASS] GET /v1/models\n");
    }

    // 2b. GET /metrics before any traffic: histograms must already expose all
    //     buckets at count 0 (initialized in the constructor, not lazily).
    {
        auto r = raw_http_call(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r.find("200 OK") != std::string::npos);
        CHECK(r.find("spark_cu_requests_total 0") != std::string::npos);
        CHECK(r.find("vllm:request_success{model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 0") != std::string::npos);
        CHECK(r.find("vllm:time_to_first_token_seconds_bucket{le=\"0.005\",model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 0") != std::string::npos);
        CHECK(r.find("vllm:time_to_first_token_seconds_bucket{le=\"300\",model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 0") != std::string::npos);
        CHECK(r.find("vllm:time_to_first_token_seconds_bucket{le=\"+Inf\",model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 0") != std::string::npos);
        CHECK(r.find("vllm:time_to_first_token_seconds_count{model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 0") != std::string::npos);
        CHECK(r.find("vllm:e2e_request_latency_seconds_bucket{le=\"0.005\",model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 0") != std::string::npos);
        CHECK(r.find("vllm:request_queue_time_seconds_bucket{le=\"300\",model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 0") != std::string::npos);
        CHECK(r.find("vllm:request_prompt_tokens_bucket{le=\"1\",model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 0") != std::string::npos);
        CHECK(r.find("vllm:request_prompt_tokens_bucket{le=\"1048576\",model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 0") != std::string::npos);
        CHECK(r.find("vllm:request_prompt_tokens_count{model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 0") != std::string::npos);
        CHECK(r.find("vllm:request_generation_tokens_bucket{le=\"1048576\",model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 0") != std::string::npos);
        std::printf("[PASS] GET /metrics pre-traffic: all histogram buckets exposed at count 0\n");
    }

    // 3. POST /v1/chat/completions (non-streaming + reasoning_effort + tools)
    {
        const std::string body =
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\","
            "\"reasoning_effort\":\"max\",\"temperature\":0.2,\"top_p\":0.9,\"min_p\":0.05,\"max_tokens\":128,"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\"}}}],"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}]}";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                          "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        auto r = raw_http_call(port, req);
        CHECK(r.find("200 OK") != std::string::npos);
        auto j = json::parse(http_body(r));
        const auto& c0 = j.at("choices").as_array()[0];
        const auto& msg = c0.at("message");
        CHECK(msg.at("content").as_string() == "Hello from spark.cu!");
        CHECK(msg.at("reasoning_content").as_string() == "Reasoning effort=max");
        CHECK(msg.at("reasoning").as_string() == "Reasoning effort=max");
        CHECK(msg.at("tool_calls").as_array().size() == 1);
        CHECK(msg.at("tool_calls").as_array()[0].at("function").at("name").as_string() == "get_weather");
        CHECK(c0.at("finish_reason").as_string() == "tool_calls");
        CHECK(j.at("usage").at("prompt_tokens").as_int() > 0);
        CHECK(j.at("usage").at("completion_tokens").as_int() > 0);
        std::printf("[PASS] POST /v1/chat/completions (non-streaming, reasoning + tool_calls + usage)\n");
    }

    // 4. POST /v1/chat/completions (streaming SSE)
    {
        const std::string body =
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"stream\":true,"
            "\"reasoning_effort\":\"low\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                          "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        auto r = raw_http_call(port, req);
        CHECK(r.find("text/event-stream") != std::string::npos);
        CHECK(r.find("\"reasoning_content\"") != std::string::npos);
        CHECK(r.find("\"content\"") != std::string::npos);
        CHECK(r.find("\"usage\"") != std::string::npos);
        CHECK(r.find("data: [DONE]\n\n") != std::string::npos);
        std::printf("[PASS] POST /v1/chat/completions (streaming SSE)\n");
    }

    // 5. POST /v1/messages (Anthropic Messages API non-streaming)
    {
        const std::string body =
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"max_tokens\":256,"
            "\"system\":\"Be concise.\","
            "\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":20000},"
            "\"tools\":[{\"name\":\"get_weather\",\"description\":\"Get weather\",\"input_schema\":{\"type\":\"object\"}}],"
            "\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Lisbon?\"}]}]}";
        std::string req = "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n"
                          "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        auto r = raw_http_call(port, req);
        CHECK(r.find("200 OK") != std::string::npos);
        auto j = json::parse(http_body(r));
        CHECK(j.at("type").as_string() == "message");
        CHECK(j.at("stop_reason").as_string() == "tool_use");
        const auto& blks = j.at("content").as_array();
        CHECK(blks.size() == 3);
        CHECK(blks[0].at("type").as_string() == "thinking");
        CHECK(blks[0].at("thinking").as_string() == "Reasoning effort=max");
        CHECK(blks[1].at("type").as_string() == "text");
        CHECK(blks[1].at("text").as_string() == "Hello from spark.cu!");
        CHECK(blks[2].at("type").as_string() == "tool_use");
        CHECK(blks[2].at("name").as_string() == "get_weather");
        CHECK(blks[2].at("input").at("city").as_string() == "Lisbon");
        std::printf("[PASS] POST /v1/messages (Anthropic non-streaming: thinking + text + tool_use)\n");
    }

    // 6. POST /v1/messages (Anthropic Messages API streaming SSE)
    {
        const std::string body =
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"max_tokens\":256,\"stream\":true,"
            "\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":512},"
            "\"tools\":[{\"name\":\"get_weather\",\"input_schema\":{\"type\":\"object\"}}],"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Lisbon?\"}]}";
        std::string req = "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n"
                          "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        auto r = raw_http_call(port, req);
        CHECK(r.find("event: message_start\n") != std::string::npos);
        CHECK(r.find("event: content_block_start\n") != std::string::npos);
        CHECK(r.find("\"thinking_delta\"") != std::string::npos);
        CHECK(r.find("\"text_delta\"") != std::string::npos);
        CHECK(r.find("\"input_json_delta\"") != std::string::npos);
        CHECK(r.find("event: content_block_stop\n") != std::string::npos);
        CHECK(r.find("event: message_delta\n") != std::string::npos);
        CHECK(r.find("event: message_stop\n") != std::string::npos);
        std::printf("[PASS] POST /v1/messages (Anthropic streaming SSE)\n");
    }

    // 7. GET /metrics (Prometheus + JSON)
    {
        auto r_prom = raw_http_call(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r_prom.find("200 OK") != std::string::npos);
        CHECK(r_prom.find("spark_cu_requests_total 4") != std::string::npos);
        CHECK(r_prom.find("spark_cu_mtp_acceptance_rate 0.75") != std::string::npos);
        CHECK(r_prom.find("spark_cu_rep_guard_stops_total 0\n") != std::string::npos);
        CHECK(r_prom.find("spark_cu_think_guard_closes_total 0\n") != std::string::npos);
        CHECK(r_prom.find("vllm:spec_decode_draft_acceptance_rate 0.75") != std::string::npos);
        CHECK(r_prom.find("vllm:num_requests_waiting 0") != std::string::npos);
        CHECK(r_prom.find("vllm:prompt_tokens_cached_total 0\n") != std::string::npos);
        // Namespaced histogram _count/_sum (all requests); the unlabelled
        // vllm:request_prefill_time_seconds summary _count/_sum (timed-only,
        // live) is asserted in test_scheduler. Separate names, single # TYPE.
        CHECK(r_prom.find("spark_cu_request_prefill_time_seconds_count{model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 4") != std::string::npos);
        CHECK(r_prom.find("spark_cu_request_prefill_time_seconds_sum{model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 0.02") != std::string::npos);
        CHECK(r_prom.find("vllm:num_requests_running 0") != std::string::npos);
        CHECK(r_prom.find("vllm:request_success{model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 4") != std::string::npos);
        // Handler-side tool_calls (OpenAI chat stream/non-stream and Anthropic) are mapped to "tool_calls" before record_metrics.
        CHECK(r_prom.find("spark_cu_requests_by_finish_reason{finish_reason=\"tool_calls\"} 3") != std::string::npos);
        CHECK(r_prom.find("spark_cu_requests_by_finish_reason{finish_reason=\"stop\"} 1") != std::string::npos);
        CHECK(r_prom.find("spark_cu_prompt_seconds_total 0.02") != std::string::npos);
        CHECK(r_prom.find("spark_cu_generation_seconds_total 0.08") != std::string::npos);
        CHECK(r_prom.find("vllm:time_to_first_token_seconds_bucket{le=\"+Inf\",model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 4") != std::string::npos);
        CHECK(r_prom.find("vllm:time_to_first_token_seconds_count{model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 4") != std::string::npos);
        CHECK(r_prom.find("vllm:e2e_request_latency_seconds_count{model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 4") != std::string::npos);
        CHECK(r_prom.find("spark_cu_request_prefill_time_seconds_count{model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 4") != std::string::npos);
        CHECK(r_prom.find("vllm:request_decode_time_seconds_count{model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 4") != std::string::npos);
        CHECK(r_prom.find("vllm:request_prompt_tokens_count{model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 4") != std::string::npos);
        CHECK(r_prom.find("vllm:request_generation_tokens_count{model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 4") != std::string::npos);
        CHECK(r_prom.find("spark_cu_scheduler_active_slots 0") != std::string::npos);
        // Legacy bare aliases retained alongside namespaced equivalents.
        CHECK(r_prom.find("\nkv_pool_used_tokens 0\n") != std::string::npos);
        CHECK(r_prom.find("\nchonk_uptime_seconds ") != std::string::npos);

        auto r_json = raw_http_call(port, "GET /metrics?format=json HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r_json.find("200 OK") != std::string::npos);
        auto j = json::parse(http_body(r_json));
        CHECK(j.at("total_requests").as_int() == 4);
        CHECK(r_prom.find("vllm:request_prefill_kv_computed_tokens_sum " +
                          std::to_string(j.at("total_prompt_tokens").as_int()) + "\n") != std::string::npos);
        CHECK(j.at("request_success_total").as_int() == 4);
        CHECK(j.at("total_prefill_seconds").as_double() > 0.019 && j.at("total_prefill_seconds").as_double() < 0.021);
        CHECK(j.at("total_decode_seconds").as_double() > 0.079 && j.at("total_decode_seconds").as_double() < 0.081);
        CHECK(j.at("scheduler_active_slots").as_int() == 0);
        CHECK(j.at("mtp_acceptance_rate").as_double() > 0.74 && j.at("mtp_acceptance_rate").as_double() < 0.76);
        CHECK(j.at("decode_tok_s").as_double() > 0.0);
        CHECK(j.at("prefill_tok_s").as_double() > 0.0);
        std::printf("[PASS] GET /metrics (Prometheus + JSON sparkDash format)\n");
    }

    // 8. OpenClaw stream_options.include_usage (separate final choices:[] usage chunk right before [DONE])
    {
        // include_usage: true
        const std::string body_inc =
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"stream\":true,"
            "\"stream_options\":{\"include_usage\":true},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Ping\"}]}";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                          "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(body_inc.size()) + "\r\n\r\n" + body_inc;
        auto r = raw_http_call(port, req);
        CHECK(r.find("200 OK") != std::string::npos);
        // Extract SSE data lines
        std::string sse = http_body(r);
        std::vector<std::string> frames;
        size_t pos = 0;
        while ((pos = sse.find("data: ", pos)) != std::string::npos) {
            size_t eol = sse.find("\n\n", pos);
            if (eol == std::string::npos) break;
            frames.push_back(sse.substr(pos + 6, eol - (pos + 6)));
            pos = eol + 2;
        }
        CHECK(frames.size() >= 4);
        CHECK(frames.back() == "[DONE]");
        // Every frame must stand alone as JSON: a substring search on the finish chunk
        // cannot see a missing brace (#71 dropped the choice object's closing `}`).
        for (size_t i = 0; i + 2 < frames.size(); ++i) {
            try {
                json::parse(frames[i]);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "FAIL: unparsable SSE frame %zu (%s): %s\n", i, e.what(),
                             frames[i].c_str());
                return 1;
            }
        }
        // Frame right before [DONE] MUST have choices: [] and exact usage!
        auto usage_frame = json::parse(frames[frames.size() - 2]);
        CHECK(usage_frame.at("choices").as_array().empty());
        CHECK(usage_frame.at("usage").at("prompt_tokens").as_int() > 0);
        CHECK(usage_frame.at("usage").at("completion_tokens").as_int() > 0);
        CHECK(usage_frame.at("usage").at("total_tokens").as_int() ==
              usage_frame.at("usage").at("prompt_tokens").as_int() +
              usage_frame.at("usage").at("completion_tokens").as_int());

        // include_usage: false -> must NOT emit usage chunk
        const std::string body_no =
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"stream\":true,"
            "\"stream_options\":{\"include_usage\":false},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Ping\"}]}";
        std::string req_no = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                             "Content-Type: application/json\r\nContent-Length: " +
                             std::to_string(body_no.size()) + "\r\n\r\n" + body_no;
        auto r_no = raw_http_call(port, req_no);
        CHECK(r_no.find("\"usage\"") == std::string::npos);
        CHECK(r_no.find("data: [DONE]\n\n") != std::string::npos);
        std::printf("[PASS] OpenClaw stream_options.include_usage (choices:[] usage chunk right before [DONE])\n");
    }

    srv.stop();

    // 9. OpenAI/vLLM & Anthropic HTTP 400 Context-Overflow Wording + Reasoning/Budget/Multimodal + Concurrent SSE
    {
        HttpServerConfig ccfg;
        ccfg.host = "127.0.0.1";
        ccfg.port = 0;
        ccfg.model_id = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
        ccfg.max_model_len = 64;
        ccfg.serialize_generation = false; // non-blocking concurrent handlers!

        GenerationRequest last_captured;
        std::mutex cap_mu;
        std::atomic<int> cur_in_gen{0};
        std::atomic<int> peak_in_gen{0};

        auto inspect_gen = [&](const GenerationRequest& req,
                               const TokenEmitFn& emit_token,
                               GenerationStats& st) {
            int cur = cur_in_gen.fetch_add(1) + 1;
            int prev = peak_in_gen.load();
            while (cur > prev && !peak_in_gen.compare_exchange_weak(prev, cur)) {}

            {
                std::lock_guard<std::mutex> lk(cap_mu);
                last_captured = req;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            st.prompt_tokens = static_cast<int32_t>(req.prompt_ids.size());
            auto ids = tok.encode("OK");
            for (int32_t id : ids) {
                ++st.completion_tokens;
                if (!emit_token(id)) break;
            }
            emit_token(tok.special().eos);
            st.finish_reason = "stop";
            cur_in_gen.fetch_sub(1);
        };

        HttpServer srv2(ccfg, tok, inspect_gen);
        int port2 = srv2.start(&err);
        CHECK(port2 > 0);

        // 9a. OpenAI HTTP 400 when prompt + max_tokens > max_model_len (64)
        {
            const std::string body =
                "{\"model\":\"m\",\"max_tokens\":60,"
                "\"messages\":[{\"role\":\"user\",\"content\":\"Hello world!\"}]}";
            std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
            auto r = raw_http_call(port2, req);
            CHECK(r.find("400 Bad Request") != std::string::npos);
            auto j = json::parse(http_body(r));
            std::string emsg = j.at("error").at("message").as_string();
            CHECK(emsg.find("This model's maximum context length is 64 tokens. However, your messages resulted in ") == 0);
            CHECK(emsg.find("+ 60 > 64 exceed context limit). Please reduce the length of the messages or completion.") != std::string::npos);
        }

        // 9b. Anthropic HTTP 400 when prompt >= max_model_len (64)
        {
            std::string long_msg;
            for (int i = 0; i < 40; ++i) long_msg += "overflow token sequence ";
            const std::string body =
                "{\"model\":\"m\",\"max_tokens\":16,"
                "\"messages\":[{\"role\":\"user\",\"content\":\"" + long_msg + "\"}]}";
            std::string req = "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
            auto r = raw_http_call(port2, req);
            CHECK(r.find("400 Bad Request") != std::string::npos);
            auto j = json::parse(http_body(r));
            CHECK(j.at("type").as_string() == "error");
            std::string emsg = j.at("error").at("message").as_string();
            CHECK(emsg.find("prompt is too long: ") == 0);
            CHECK(emsg.find(" tokens > 64 maximum") != std::string::npos);
            std::printf("[PASS] HTTP 400 context-overflow exact OpenAI/vLLM & Anthropic wording\n");
        }

        // 9c. Reasoning effort & thinking budgets (chat_template_kwargs, sampling_params, output_config)
        {
            const std::string body =
                "{\"model\":\"m\",\"max_tokens\":16,"
                "\"chat_template_kwargs\":{\"reasoning_effort\":\"medium\"},"
                "\"sampling_params\":{\"thinking_budget\":2500},"
                "\"tool_choice\":\"none\","
                "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"noop\",\"parameters\":{}}}],"
                "\"messages\":[{\"role\":\"user\",\"content\":["
                "{\"type\":\"text\",\"text\":\"See:\"},"
                "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AAAA\"}}"
                "]}]}";
            std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
            auto r = raw_http_call(port2, req);
            CHECK(r.find("200 OK") != std::string::npos);
            std::lock_guard<std::mutex> lk(cap_mu);
            CHECK(last_captured.sampling.reasoning_effort == "medium");
            CHECK(last_captured.format_opts.reasoning_effort == "high");
            CHECK(last_captured.sampling.thinking_budget == 2500);
            CHECK(last_captured.format_opts.tools_json.empty()); // tool_choice="none" omitted tools!
            CHECK(last_captured.images.size() == 1);
            CHECK(last_captured.images[0].media_type == "image/png");
            CHECK(last_captured.images[0].data_base64 == "AAAA");
            CHECK(last_captured.image_spans.size() == 1);
        }

        // 9d. Anthropic output_config.effort + image block + thinking.budget_tokens
        {
            const std::string body =
                "{\"model\":\"m\",\"max_tokens\":16,"
                "\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":3333},"
                "\"output_config\":{\"effort\":\"xhigh\"},"
                "\"messages\":[{\"role\":\"user\",\"content\":["
                "{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/jpeg\",\"data\":\"BBBB\"}},"
                "{\"type\":\"text\",\"text\":\"Describe\"}"
                "]}]}";
            std::string req = "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
            auto r = raw_http_call(port2, req);
            CHECK(r.find("200 OK") != std::string::npos);
            std::lock_guard<std::mutex> lk(cap_mu);
            CHECK(last_captured.sampling.reasoning_effort == "xhigh");
            CHECK(last_captured.format_opts.reasoning_effort == "max");
            CHECK(last_captured.sampling.thinking_budget == 3333);
            CHECK(last_captured.images.size() == 1);
            CHECK(last_captured.images[0].media_type == "image/jpeg");
            CHECK(last_captured.images[0].data_base64 == "BBBB");
            CHECK(last_captured.format_opts.prefill_empty_think == false);
            std::printf("[PASS] Reasoning effort, thinking_budget, tool_choice=none & multimodal OpenAI/Anthropic images\n");
        }

        // 9d2. Disabled thinking (`chat_template_kwargs.thinking=false` / `enable_thinking=false` / `reasoning_effort=none`)
        //      must set `prefill_empty_think=true` so token #1 generated is immediately visible content.
        {
            const std::string bodies[] = {
                "{\"model\":\"m\",\"max_tokens\":16,\"chat_template_kwargs\":{\"thinking\":false},"
                "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}",
                "{\"model\":\"m\",\"max_tokens\":16,\"chat_template_kwargs\":{\"enable_thinking\":false},"
                "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}",
                "{\"model\":\"m\",\"max_tokens\":16,\"reasoning_effort\":\"none\","
                "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}"
            };
            for (const auto& body : bodies) {
                std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                                  "Content-Type: application/json\r\nContent-Length: " +
                                  std::to_string(body.size()) + "\r\n\r\n" + body;
                auto r = raw_http_call(port2, req);
                CHECK(r.find("200 OK") != std::string::npos);
                std::lock_guard<std::mutex> lk(cap_mu);
                CHECK(last_captured.sampling.thinking_budget == 0);
                CHECK(last_captured.format_opts.reasoning_effort.empty());
                CHECK(last_captured.format_opts.prefill_empty_think == true);
                CHECK(last_captured.prompt_ids.size() >= 2);
                CHECK(last_captured.prompt_ids[last_captured.prompt_ids.size() - 2] == tok.special().think);
                CHECK(last_captured.prompt_ids.back() == tok.special().think_end);
            }
            std::printf("[PASS] Thinking-disabled prompt pre-closes [THINK][/THINK] for immediate visible TTFT\n");
        }

        // 9e. 4 concurrent non-blocking HTTP SSE clients overlap simultaneously
        {
            peak_in_gen.store(0);
            std::vector<std::thread> clients;
            std::atomic<int> ok_count{0};
            for (int i = 0; i < 4; ++i) {
                clients.emplace_back([&, i]() {
                    const std::string body =
                        "{\"model\":\"m\",\"stream\":true,\"max_tokens\":16,"
                        "\"messages\":[{\"role\":\"user\",\"content\":\"Req " + std::to_string(i) + "\"}]}";
                    std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                                      "Content-Type: application/json\r\nContent-Length: " +
                                      std::to_string(body.size()) + "\r\n\r\n" + body;
                    auto r = raw_http_call(port2, req);
                    if (r.find("200 OK") != std::string::npos && r.find("data: [DONE]\n\n") != std::string::npos) {
                        ok_count.fetch_add(1);
                    }
                });
            }
            for (auto& th : clients) th.join();
            CHECK(ok_count.load() == 4);
            CHECK(peak_in_gen.load() >= 2); // proves concurrent non-blocking execution!
            std::printf("[PASS] 4 concurrent non-blocking HTTP SSE clients (peak concurrency=%d)\n",
                        peak_in_gen.load());
        }

        // 9f. POST /tokenize + POST /v1/completions (token-ID SSE, ignore_eos, echo+logprobs prompt NLL)
        {
            srv2.set_prompt_logprobs_fn([](const std::vector<int32_t>& pids, PromptLogprobsResult& out) {
                out.ok = true;
                out.prompt_logprobs.assign(pids.size(), -1.25f);
                if (!out.prompt_logprobs.empty()) {
                    out.prompt_logprobs[0] = std::numeric_limits<float>::quiet_NaN();
                }
                out.first_token = 42;
                out.first_token_logprob = -0.5f;
                out.prefill_ms = 2.0;
                return true;
            });

            // /tokenize with add_special_tokens=false
            const std::string t_body = "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"prompt\":\"Hello world\",\"add_special_tokens\":false}";
            std::string t_req = "POST /tokenize HTTP/1.1\r\nHost: localhost\r\n"
                                "Content-Type: application/json\r\nContent-Length: " +
                                std::to_string(t_body.size()) + "\r\n\r\n" + t_body;
            auto tr = raw_http_call(port2, t_req);
            CHECK(tr.find("200 OK") != std::string::npos);
            auto tj = json::parse(http_body(tr));
            CHECK(tj.at("count").as_int() == static_cast<int64_t>(tj.at("tokens").as_array().size()));
            CHECK(tj.at("count").as_int() > 0);
            CHECK(tj.at("tokens").as_array()[0].as_int() != tok.special().bos);

            const std::string chat_body =
                "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello world\"}],"
                "\"add_generation_prompt\":true,\"chat_template_kwargs\":{\"enable_thinking\":true,\"reasoning_effort\":\"high\"}}";
            std::string chat_req = "POST /tokenize HTTP/1.1\r\nHost: localhost\r\n"
                                   "Content-Type: application/json\r\nContent-Length: " +
                                   std::to_string(chat_body.size()) + "\r\n\r\n" + chat_body;
            auto chat_tr = raw_http_call(port2, chat_req);
            CHECK(chat_tr.find("200 OK") != std::string::npos);
            auto chat_tj = json::parse(http_body(chat_tr));
            CHECK(chat_tj.at("count").as_int() == static_cast<int64_t>(chat_tj.at("tokens").as_array().size()));
            CHECK(chat_tj.at("count").as_int() > tj.at("count").as_int());
            CHECK(chat_tj.at("max_model_len").as_int() > 0);

            std::string v1_req = "POST /v1/tokenize HTTP/1.1\r\nHost: localhost\r\n"
                                 "Content-Type: application/json\r\nContent-Length: " +
                                 std::to_string(chat_body.size()) + "\r\n\r\n" + chat_body;
            auto v1_tr = raw_http_call(port2, v1_req);
            CHECK(v1_tr.find("200 OK") != std::string::npos);
            auto v1_tj = json::parse(http_body(v1_tr));
            CHECK(v1_tj.at("count").as_int() == chat_tj.at("count").as_int());
            CHECK(v1_tj.at("max_model_len").as_int() == chat_tj.at("max_model_len").as_int());

            const std::string empty_body = "{\"messages\":[]}";
            std::string empty_req = "POST /tokenize HTTP/1.1\r\nHost: localhost\r\n"
                                    "Content-Type: application/json\r\nContent-Length: " +
                                    std::to_string(empty_body.size()) + "\r\n\r\n" + empty_body;
            auto empty_tr = raw_http_call(port2, empty_req);
            CHECK(empty_tr.find("400 Bad Request") != std::string::npos);

            const std::string neither_body = "{\"model\":\"m\"}";
            std::string neither_req = "POST /tokenize HTTP/1.1\r\nHost: localhost\r\n"
                                      "Content-Type: application/json\r\nContent-Length: " +
                                      std::to_string(neither_body.size()) + "\r\n\r\n" + neither_body;
            auto neither_tr = raw_http_call(port2, neither_req);
            CHECK(neither_tr.find("400 Bad Request") != std::string::npos);

            // /v1/completions with token-ID array + stream + ignore_eos
            const std::string c_body =
                "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"prompt\":[42,42,42,42],\"add_special_tokens\":false,"
                "\"max_tokens\":8,\"ignore_eos\":true,\"temperature\":0.0,\"stream\":true,"
                "\"stream_options\":{\"include_usage\":true}}";
            std::string c_req = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                                "Content-Type: application/json\r\nContent-Length: " +
                                std::to_string(c_body.size()) + "\r\n\r\n" + c_body;
            auto cr = raw_http_call(port2, c_req);
            CHECK(cr.find("200 OK") != std::string::npos);
            CHECK(cr.find("\"object\":\"text_completion\"") != std::string::npos);
            CHECK(cr.find("\"prompt_tokens\":4") != std::string::npos);
            CHECK(cr.find("data: [DONE]\n\n") != std::string::npos);
            {
                std::lock_guard<std::mutex> lk(cap_mu);
                CHECK(last_captured.prompt_ids.size() == 4);
                CHECK(last_captured.sampling.ignore_eos == true);
                CHECK(last_captured.enable_think_guard == false);
            }

            // /v1/completions with echo=true, logprobs=1 (SparkModelBench fidelity lane)
            const std::string f_body =
                "{\"model\":\"m\",\"prompt\":\"Hello world test\",\"max_tokens\":1,"
                "\"temperature\":0,\"echo\":true,\"logprobs\":1}";
            std::string f_req = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                                "Content-Type: application/json\r\nContent-Length: " +
                                std::to_string(f_body.size()) + "\r\n\r\n" + f_body;
            auto fr = raw_http_call(port2, f_req);
            CHECK(fr.find("200 OK") != std::string::npos);
            auto fj = json::parse(http_body(fr));
            const auto& lps = fj.at("choices").as_array()[0].at("logprobs").at("token_logprobs").as_array();
            const int64_t ptoks = fj.at("usage").at("prompt_tokens").as_int();
            CHECK(static_cast<int64_t>(lps.size()) == ptoks + 1);
            CHECK(lps[0].type == json::Type::Null);
            CHECK(lps[1].as_double() < -1.2 && lps[1].as_double() > -1.3);
            std::printf("[PASS] POST /tokenize, POST /v1/completions (token-ID SSE, ignore_eos, echo+logprobs)\n");
        }

        srv2.stop();
    }

    // 13. Zero-duration observations are counted in histograms, and Prometheus
    //     label values (model_name) are escaped.
    {
        HttpServerConfig scfg;
        scfg.host = "127.0.0.1";
        scfg.port = 0;
        scfg.model_id = "a\"b\\c\nd";
        const std::string escaped_model = "a\\\"b\\\\c\\nd";

        auto zero_gen = [&](const GenerationRequest& req,
                            const TokenEmitFn& emit_token,
                            GenerationStats& st) {
            st.prompt_tokens = static_cast<int32_t>(req.prompt_ids.size());
            st.completion_tokens = 1;
            st.prefill_ms = 0.0;
            st.decode_ms = 0.0;
            st.finish_reason = "stop";
            emit_token(tok.special().eos);
        };
        HttpServer srv4(scfg, tok, zero_gen);
        int port4 = srv4.start(&err);
        CHECK(port4 > 0);

        {
            auto r = raw_http_call(port4, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
            CHECK(r.find("200 OK") != std::string::npos);
            CHECK(r.find("vllm:kv_cache_usage_perc{model_name=\"" + escaped_model + "\"} 0") != std::string::npos);
        }

        {
            const std::string body = "{\"max_tokens\":1,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
            std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
            auto r = raw_http_call(port4, req);
            CHECK(r.find("200 OK") != std::string::npos);
        }

        {
            auto r = raw_http_call(port4, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
            CHECK(r.find("spark_cu_request_prefill_time_seconds_count{model_name=\"" + escaped_model + "\"} 1") != std::string::npos);
            CHECK(r.find("vllm:request_decode_time_seconds_count{model_name=\"" + escaped_model + "\"} 1") != std::string::npos);
            CHECK(r.find("vllm:e2e_request_latency_seconds_count{model_name=\"" + escaped_model + "\"} 1") != std::string::npos);
            CHECK(r.find("vllm:time_to_first_token_seconds_count{model_name=\"" + escaped_model + "\"} 1") != std::string::npos);
            CHECK(r.find("vllm:request_queue_time_seconds_count{model_name=\"" + escaped_model + "\"} 0") != std::string::npos);
        }

        srv4.stop();
        std::printf("[PASS] measured-zero histogram observations & escaped Prometheus labels\n");
    }

    // 14. Configurable metrics_namespace replaces spark_cu_ prefix while keeping vllm: metrics
    {
        HttpServerConfig ncfg;
        ncfg.host = "127.0.0.1";
        ncfg.port = 0;
        ncfg.metrics_namespace = "custom_ns_";
        auto noop_gen = [&](const GenerationRequest&, const TokenEmitFn&, GenerationStats&) {};
        HttpServer srv5(ncfg, tok, noop_gen);
        int port5 = srv5.start(&err);
        CHECK(port5 > 0);
        auto r = raw_http_call(port5, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r.find("200 OK") != std::string::npos);
        CHECK(r.find("custom_ns_requests_total 0") != std::string::npos);
        CHECK(r.find("custom_ns_scheduler_active_slots 0") != std::string::npos);
        CHECK(r.find("spark_cu_requests_total") == std::string::npos);
        CHECK(r.find("vllm:request_success") != std::string::npos);
        srv5.stop();

        // Invalid characters sanitized; leading digit falls back to spark_cu
        for (const auto& [raw, expected_metric] : std::vector<std::pair<std::string, std::string>>{
                 {"my-engine.", "my_engine_requests_total 0"},
                 {"1engine", "spark_cu_requests_total 0"},
             }) {
            HttpServerConfig c;
            c.host = "127.0.0.1";
            c.port = 0;
            c.metrics_namespace = raw;
            HttpServer s(c, tok, noop_gen);
            int p = s.start(&err);
            CHECK(p > 0);
            auto resp = raw_http_call(p, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
            CHECK(resp.find(expected_metric) != std::string::npos);
            s.stop();
        }
        std::printf("[PASS] configurable metrics_namespace\n");
    }

    // 15. waiting_requests comes from pure-virtual waiting_count(), not optional
    //     telemetry() (default {} would report 0 for a custom scheduler).
    {
        struct WaitingOnlyScheduler : IRequestScheduler {
            const TekkenTokenizer* tok_;
            explicit WaitingOnlyScheduler(const TekkenTokenizer* t) : tok_(t) {}
            void submit_and_stream_request(const GenerationRequest& req,
                                           const TokenEmitFn& emit_token,
                                           GenerationStats& stats_out) override {
                stats_out.prompt_tokens = static_cast<int32_t>(req.prompt_ids.size());
                stats_out.completion_tokens = 1;
                stats_out.finish_reason = "stop";
                (void)emit_token(tok_->special().eos);
            }
            uint64_t waiting_count() const override { return 7; }
            // telemetry() intentionally left at the default (returns {}).
        };
        HttpServerConfig wcfg;
        wcfg.host = "127.0.0.1";
        wcfg.port = 0;
        auto noop_gen = [&](const GenerationRequest&, const TokenEmitFn&, GenerationStats&) {};
        WaitingOnlyScheduler sched(&tok);
        HttpServer srv6(wcfg, tok, noop_gen);
        srv6.set_scheduler(&sched);
        int port6 = srv6.start(&err);
        CHECK(port6 > 0);

        auto r_json = raw_http_call(port6, "GET /metrics?format=json HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r_json.find("200 OK") != std::string::npos);
        CHECK(json::parse(http_body(r_json)).at("waiting_requests").as_int() == 7);

        auto r_prom = raw_http_call(port6, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r_prom.find("spark_cu_waiting_requests 7") != std::string::npos);
        CHECK(r_prom.find("vllm:num_requests_waiting 7") != std::string::npos);
        srv6.stop();
        std::printf("[PASS] waiting_requests uses waiting_count() for custom schedulers\n");
    }
    // 16. Error requests increment neither TTFT nor e2e histogram counts
    //     (dispatch sets e2e_ms unconditionally but ttft_ms only after a token,
    //     so error-only recording would diverge the paired _count values).
    {
        HttpServerConfig ecfg;
        ecfg.host = "127.0.0.1";
        ecfg.port = 0;
        auto error_gen = [&](const GenerationRequest& req,
                             const TokenEmitFn&,
                             GenerationStats& st) {
            st.prompt_tokens = static_cast<int32_t>(req.prompt_ids.size());
            st.error = "boom";
            st.finish_reason = "error";
        };
        HttpServer srv7(ecfg, tok, error_gen);
        int port7 = srv7.start(&err);
        CHECK(port7 > 0);
        const std::string body =
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"max_tokens\":16,"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Ping\"}]}";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                          "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        auto r = raw_http_call(port7, req);
        CHECK(r.find("500 Internal Server Error") != std::string::npos);

        auto r_prom = raw_http_call(port7, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r_prom.find("spark_cu_requests_total 1") != std::string::npos);
        CHECK(r_prom.find("vllm:request_success{model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 0") != std::string::npos);
        CHECK(r_prom.find("spark_cu_requests_by_finish_reason{finish_reason=\"error\"} 1") != std::string::npos);
        CHECK(r_prom.find("vllm:time_to_first_token_seconds_count{model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 0") != std::string::npos);
        CHECK(r_prom.find("vllm:e2e_request_latency_seconds_count{model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 0") != std::string::npos);
        srv7.stop();
        std::printf("[PASS] error requests do not diverge TTFT/e2e histogram counts\n");
    }
    // 17. Namespace "vllm": spark metrics become vllm_* and the five
    //     vllm:* aliases + two legacy bare aliases are hidden.
    {
        HttpServerConfig vcfg;
        vcfg.host = "127.0.0.1";
        vcfg.port = 0;
        vcfg.metrics_namespace = "vllm";
        auto noop_gen = [&](const GenerationRequest&, const TokenEmitFn&, GenerationStats&) {};
        HttpServer srv8(vcfg, tok, noop_gen);
        int port8 = srv8.start(&err);
        CHECK(port8 > 0);
        auto r = raw_http_call(port8, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r.find("200 OK") != std::string::npos);
        CHECK(r.find("vllm_requests_total 0") != std::string::npos);
        CHECK(r.find("vllm_waiting_requests 0") != std::string::npos);
        CHECK(r.find("vllm_prompt_tokens_total 0") != std::string::npos);
        CHECK(r.find("vllm:num_requests_waiting") == std::string::npos);
        CHECK(r.find("vllm:prompt_tokens_total") == std::string::npos);
        CHECK(r.find("vllm:num_requests_running") == std::string::npos);
        CHECK(r.find("vllm:generation_tokens_total") == std::string::npos);
        CHECK(r.find("vllm:spec_decode_draft_acceptance_rate") == std::string::npos);
        CHECK(r.find("\nkv_pool_used_tokens ") == std::string::npos);
        CHECK(r.find("chonk_uptime_seconds") == std::string::npos);
        CHECK(r.find("vllm:time_to_first_token_seconds_count{model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 0") != std::string::npos);
        srv8.stop();
        std::printf("[PASS] vllm namespace suppresses duplicate vllm:* aliases\n");
    }
    // 18. Non-streaming TCP disconnect cancels generation & frees scheduler slot within <1.0s
    //     (prevents orphaned stream:false requests from burning GPU up to max_tokens:10000).
    {
        struct SlowCancelScheduler : IRequestScheduler {
            std::atomic<uint64_t> active{0};
            std::atomic<uint64_t> cancelled{0};
            std::atomic<int> tokens_emitted{0};
            void submit_and_stream_request(const GenerationRequest& req,
                                           const TokenEmitFn& emit_token,
                                           GenerationStats& stats_out) override {
                submit_and_stream_request(req, emit_token, stats_out, nullptr);
            }
            void submit_and_stream_request(const GenerationRequest& req,
                                           const TokenEmitFn& emit_token,
                                           GenerationStats& stats_out,
                                           const ClientAliveFn& is_client_alive) override {
                active.fetch_add(1, std::memory_order_relaxed);
                stats_out.prompt_tokens = static_cast<int32_t>(req.prompt_ids.size());
                stats_out.finish_reason = "stop";
                bool was_cancelled = false;
                for (int i = 0; i < req.sampling.max_tokens; ++i) {
                    if (is_client_alive && !is_client_alive()) {
                        was_cancelled = true;
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    tokens_emitted.fetch_add(1, std::memory_order_relaxed);
                    stats_out.completion_tokens += 1;
                    if (!emit_token(1000 + (i % 100))) {
                        was_cancelled = true;
                        break;
                    }
                }
                if (was_cancelled) {
                    cancelled.fetch_add(1, std::memory_order_relaxed);
                }
                active.fetch_sub(1, std::memory_order_relaxed);
            }
            uint64_t waiting_count() const override { return 0; }
            SchedulerTelemetry telemetry() const override {
                SchedulerTelemetry t;
                t.active_slots = active.load(std::memory_order_relaxed);
                t.total_cancelled = cancelled.load(std::memory_order_relaxed);
                return t;
            }
        };

        SlowCancelScheduler sched;
        HttpServerConfig dcfg;
        dcfg.host = "127.0.0.1";
        dcfg.port = 0;
        HttpServer srv9(dcfg, tok, sched);
        int port9 = srv9.start(&err);
        CHECK(port9 > 0);

        int cfd = ::socket(AF_INET, SOCK_STREAM, 0);
        CHECK(cfd >= 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port9));
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        CHECK(::connect(cfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);

        const std::string body =
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"stream\":false,\"max_tokens\":10000,"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Write a huge essay\"}]}";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                          "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        size_t sent = 0;
        while (sent < req.size()) {
            ssize_t n = ::send(cfd, req.data() + sent, req.size() - sent, 0);
            CHECK(n > 0);
            sent += static_cast<size_t>(n);
        }

        // Let generation start, then abruptly close TCP socket after 50 ms
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const auto t_close = std::chrono::steady_clock::now();
        ::close(cfd);

        bool freed = false;
        while (std::chrono::steady_clock::now() - t_close < std::chrono::milliseconds(1000)) {
            auto r_json = raw_http_call(port9, "GET /metrics?format=json HTTP/1.1\r\nHost: localhost\r\n\r\n");
            if (r_json.find("200 OK") != std::string::npos) {
                auto j = json::parse(http_body(r_json));
                if (j.at("active_requests").as_int() == 0 &&
                    j.at("scheduler_active_slots").as_int() == 0 &&
                    j.at("scheduler_total_cancelled").as_int() >= 1) {
                    freed = true;
                    break;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        CHECK(freed);
        CHECK(sched.tokens_emitted.load() < 500);

        auto post_and_disconnect = [&](const std::string& path,
                                       const std::string& rbody,
                                       int64_t want_cancelled) -> bool {
            int fd = ::socket(AF_INET, SOCK_STREAM, 0);
            if (fd < 0) return false;
            sockaddr_in a{};
            a.sin_family = AF_INET;
            a.sin_port = htons(static_cast<uint16_t>(port9));
            ::inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
            if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) {
                ::close(fd);
                return false;
            }
            const std::string raw = "POST " + path + " HTTP/1.1\r\nHost: localhost\r\n"
                                    "Content-Type: application/json\r\nContent-Length: " +
                                    std::to_string(rbody.size()) + "\r\n\r\n" + rbody;
            size_t sent_all = 0;
            while (sent_all < raw.size()) {
                ssize_t n = ::send(fd, raw.data() + sent_all, raw.size() - sent_all, 0);
                if (n <= 0) { ::close(fd); return false; }
                sent_all += static_cast<size_t>(n);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            ::close(fd);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
            while (std::chrono::steady_clock::now() < deadline) {
                auto r_json = raw_http_call(port9, "GET /metrics?format=json HTTP/1.1\r\nHost: localhost\r\n\r\n");
                if (r_json.find("200 OK") != std::string::npos) {
                    auto j = json::parse(http_body(r_json));
                    if (j.at("active_requests").as_int() == 0 &&
                        j.at("scheduler_active_slots").as_int() == 0 &&
                        j.at("scheduler_total_cancelled").as_int() >= want_cancelled) {
                        return true;
                    }
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
            }
            return false;
        };

        CHECK(post_and_disconnect(
            "/v1/completions",
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"stream\":false,"
            "\"max_tokens\":10000,\"prompt\":\"Write a huge essay\"}", 2));
        CHECK(post_and_disconnect(
            "/v1/messages",
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"stream\":false,"
            "\"max_tokens\":10000,\"messages\":[{\"role\":\"user\",\"content\":\"Write a huge essay\"}]}", 3));

        auto r_prom = raw_http_call(port9, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r_prom.find("spark_cu_requests_total 3") != std::string::npos);
        CHECK(r_prom.find("vllm:request_success{model_name=\"mistralai/NemoChonk-Nano-95B-A7B-Preview\"} 0") != std::string::npos);
        CHECK(r_prom.find("spark_cu_requests_by_finish_reason{finish_reason=\"cancelled\"} 3") != std::string::npos);
        srv9.stop();
        std::printf("[PASS] Non-streaming TCP disconnect cancels generation, frees slot & records cancelled metrics (<1s, emitted=%d/10000)\n",
                    sched.tokens_emitted.load());
    }

    // 19. Streaming TCP disconnect during stalled prefill cancels immediately via is_client_alive
    {
        struct StalledPrefillScheduler : IRequestScheduler {
            std::atomic<uint64_t> prefilling{0};
            std::atomic<uint64_t> cancelled{0};
            std::atomic<bool> saw_disconnect{false};
            void submit_and_stream_request(const GenerationRequest& req,
                                           const TokenEmitFn& emit_token,
                                           GenerationStats& stats_out) override {
                submit_and_stream_request(req, emit_token, stats_out, nullptr);
            }
            void submit_and_stream_request(const GenerationRequest& req,
                                           const TokenEmitFn& /*emit_token*/,
                                           GenerationStats& stats_out,
                                           const ClientAliveFn& is_client_alive) override {
                prefilling.fetch_add(1, std::memory_order_relaxed);
                stats_out.prompt_tokens = static_cast<int32_t>(req.prompt_ids.size());
                stats_out.finish_reason = "stop";
                // Simulate a 2.0s prefill stall while polling is_client_alive (as RequestHandle::stream does)
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
                while (std::chrono::steady_clock::now() < deadline) {
                    if (is_client_alive && !is_client_alive()) {
                        saw_disconnect.store(true, std::memory_order_release);
                        cancelled.fetch_add(1, std::memory_order_relaxed);
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                prefilling.fetch_sub(1, std::memory_order_relaxed);
            }
            uint64_t waiting_count() const override { return 0; }
            SchedulerTelemetry telemetry() const override {
                SchedulerTelemetry t;
                t.prefilling_slots = prefilling.load(std::memory_order_relaxed);
                t.total_cancelled = cancelled.load(std::memory_order_relaxed);
                return t;
            }
        };

        StalledPrefillScheduler sched;
        HttpServerConfig pcfg;
        pcfg.host = "127.0.0.1";
        pcfg.port = 0;
        HttpServer srv10(pcfg, tok, sched);
        int port10 = srv10.start(&err);
        CHECK(port10 > 0);

        int cfd = ::socket(AF_INET, SOCK_STREAM, 0);
        CHECK(cfd >= 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port10));
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        CHECK(::connect(cfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);

        const std::string body =
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"stream\":true,\"max_tokens\":1000,"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Long prefill stall test\"}]}";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                          "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        size_t sent = 0;
        while (sent < req.size()) {
            ssize_t n = ::send(cfd, req.data() + sent, req.size() - sent, 0);
            CHECK(n > 0);
            sent += static_cast<size_t>(n);
        }

        // Wait 50 ms so server enters stalled prefill, then close client TCP socket
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const auto t_close = std::chrono::steady_clock::now();
        ::close(cfd);

        bool freed = false;
        while (std::chrono::steady_clock::now() - t_close < std::chrono::milliseconds(1000)) {
            auto r_json = raw_http_call(port10, "GET /metrics?format=json HTTP/1.1\r\nHost: localhost\r\n\r\n");
            if (r_json.find("200 OK") != std::string::npos) {
                auto j = json::parse(http_body(r_json));
                if (j.at("active_requests").as_int() == 0 &&
                    j.at("scheduler_prefilling_slots").as_int() == 0 &&
                    j.at("scheduler_total_cancelled").as_int() >= 1) {
                    freed = true;
                    break;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t_close).count();
        CHECK(freed);
        CHECK(sched.saw_disconnect.load(std::memory_order_acquire));
        CHECK(elapsed_ms < 1000);
        srv10.stop();
        std::printf("[PASS] Streaming TCP disconnect during stalled prefill cancelled via is_client_alive (%lld ms)\n",
                    static_cast<long long>(elapsed_ms));
    }

    // 20. HTTP hardening: 413 body limit, Expect 100-continue, idle-client shutdown wakeup.
    {
        HttpServerConfig hcfg;
        hcfg.host = "127.0.0.1";
        hcfg.port = 0;
        hcfg.model_id = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
        hcfg.max_body_bytes = 128;
        hcfg.read_timeout_ms = 2000;
        HttpServer srv_h(hcfg, tok, mock_gen);
        int hport = srv_h.start(&err);
        CHECK(hport > 0);

        // 413 when Content-Length exceeds configured max_body_bytes.
        {
            std::string body(200, 'x');
            std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
            auto r = raw_http_call(hport, req);
            CHECK(r.find("413 Payload Too Large") != std::string::npos);
        }

        // Expect: 100-continue emits interim 100 before reading the body.
        {
            const std::string body =
                "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\","
                "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
            std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nExpect: 100-continue\r\n"
                              "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n";
            int fd = ::socket(AF_INET, SOCK_STREAM, 0);
            CHECK(fd >= 0);
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(static_cast<uint16_t>(hport));
            ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
            CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
            CHECK(::send(fd, req.data(), req.size(), 0) == static_cast<ssize_t>(req.size()));
            std::string interim;
            char buf[2048];
            while (interim.find("\r\n\r\n") == std::string::npos) {
                ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                CHECK(n > 0);
                interim.append(buf, static_cast<size_t>(n));
            }
            CHECK(interim.find("100 Continue") != std::string::npos);
            CHECK(::send(fd, body.data(), body.size(), 0) == static_cast<ssize_t>(body.size()));
            std::string resp;
            while (resp.find("\r\n\r\n") == std::string::npos) {
                ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) break;
                resp.append(buf, static_cast<size_t>(n));
            }
            CHECK(resp.find("200 OK") != std::string::npos);
            ::close(fd);
        }

        // An idle/partial client must not block stop() indefinitely.
        {
            int fd = ::socket(AF_INET, SOCK_STREAM, 0);
            CHECK(fd >= 0);
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(static_cast<uint16_t>(hport));
            ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
            CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
            const std::string partial = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n";
            CHECK(::send(fd, partial.data(), partial.size(), 0) == static_cast<ssize_t>(partial.size()));
            std::this_thread::sleep_for(std::chrono::milliseconds(80));
            auto t0 = std::chrono::steady_clock::now();
            srv_h.stop();
            auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now() - t0).count();
            CHECK(ms < 1500);
            ::close(fd);
        }
        std::printf("[PASS] HTTP hardening (413, Expect 100-continue, idle client stop wakeup)\n");
    }

    // 21. OpenAI / Anthropic stop sequences (non-streaming + streaming, cross-token)
    {
        HttpServer srv_stop(cfg, tok, mock_gen);
        int stop_port = srv_stop.start(&err);
        CHECK(stop_port > 0);
        auto post = [&](const std::string& path, const std::string& body) {
            std::string req = "POST " + path + " HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
            return raw_http_call(stop_port, req);
        };

        // chat non-streaming
        auto r = post("/v1/chat/completions",
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"stop\":[\"spark\"],"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}");
        CHECK(r.find("200 OK") != std::string::npos);
        auto j = json::parse(http_body(r));
        const auto& c0 = j.at("choices").as_array()[0];
        CHECK(c0.at("message").at("content").as_string() == "Hello from ");
        CHECK(c0.at("finish_reason").as_string() == "stop");

        // chat streaming: stop string arrives across token boundary; no text past stop.
        r = post("/v1/chat/completions",
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"stream\":true,"
            "\"stop\":[\"spark\"],\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}");
        CHECK(r.find("text/event-stream") != std::string::npos);
        CHECK(r.find("spark.cu!") == std::string::npos);
        CHECK(r.find("\"finish_reason\":\"stop\"") != std::string::npos);
        CHECK(r.find("data: [DONE]\n\n") != std::string::npos);

        // completions non-streaming
        r = post("/v1/completions",
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"prompt\":\"Hi\","
            "\"max_tokens\":32,\"stop\":[\"spark\"]}");
        CHECK(r.find("200 OK") != std::string::npos);
        j = json::parse(http_body(r));
        CHECK(j.at("choices").as_array()[0].at("finish_reason").as_string() == "stop");
        CHECK(j.at("choices").as_array()[0].at("text").as_string().find("spark.cu!") == std::string::npos);

        // Anthropic non-streaming
        r = post("/v1/messages",
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"max_tokens\":32,"
            "\"stop_sequences\":[\"spark\"],"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}");
        CHECK(r.find("200 OK") != std::string::npos);
        j = json::parse(http_body(r));
        CHECK(j.at("stop_reason").as_string() == "stop_sequence");
        CHECK(j.at("stop_sequence").as_string() == "spark");
        bool found_text = false;
        for (const auto& blk : j.at("content").as_array()) {
            if (blk.at("type").as_string() == "text") {
                found_text = true;
                CHECK(blk.at("text").as_string() == "Hello from ");
            }
        }
        CHECK(found_text);

        // Anthropic streaming
        r = post("/v1/messages",
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"max_tokens\":32,\"stream\":true,"
            "\"stop_sequences\":[\"spark\"],"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}");
        CHECK(r.find("text/event-stream") != std::string::npos);
        CHECK(r.find("spark.cu!") == std::string::npos);
        CHECK(r.find("\"stop_reason\":\"stop_sequence\"") != std::string::npos);
        CHECK(r.find("\"stop_sequence\":\"spark\"") != std::string::npos);

        // Stop-sequence completions must count as successful "stop" (never "cancelled").
        r = raw_http_call(stop_port, "GET /metrics?format=json HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r.find("200 OK") != std::string::npos);
        j = json::parse(http_body(r));
        CHECK(j.at("total_requests").as_int() == 5);
        CHECK(j.at("request_success_total").as_int() == 5);
        srv_stop.stop();
        std::printf("[PASS] stop sequences (chat/completions/Anthropic, streaming + non-streaming)\n");
    }

    // 22. Chunked transfer-encoding overflow/framing hardening & detached-thread exception safety
    {
        auto send_all_fd = [](int fd, const std::string& data) -> bool {
#ifdef MSG_NOSIGNAL
            const int send_flags = MSG_NOSIGNAL;
#else
            const int send_flags = 0;
#endif
            size_t sent = 0;
            while (sent < data.size()) {
                ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, send_flags);
                if (n <= 0) return false;
                sent += static_cast<size_t>(n);
            }
            return true;
        };
        auto recv_all_fd = [](int fd) -> std::string {
            std::string resp;
            char buf[4096];
            while (true) {
                ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) break;
                resp.append(buf, static_cast<size_t>(n));
            }
            return resp;
        };

        std::mutex content_mu;
        std::string last_user_content;
        auto get_last_content = [&]() {
            std::lock_guard<std::mutex> lk(content_mu);
            return last_user_content;
        };
        std::atomic<bool> throw_next{false};
        auto capture_gen = [&](const GenerationRequest& req,
                               const TokenEmitFn& emit_token,
                               GenerationStats& st) {
            if (throw_next.exchange(false)) {
                throw std::runtime_error("simulated handler exception");
            }
            {
                std::lock_guard<std::mutex> lk(content_mu);
                last_user_content.clear();
                for (const auto& m : req.messages) {
                    if (m.role == "user") last_user_content = m.content;
                }
            }
            st.prompt_tokens = 4;
            st.completion_tokens = 1;
            st.finish_reason = "stop";
            auto ids = tok.encode("OK");
            if (!ids.empty()) emit_token(ids[0]);
            emit_token(tok.special().eos);
        };

        HttpServerConfig ccfg;
        ccfg.host = "127.0.0.1";
        ccfg.port = 0;
        ccfg.model_id = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
        ccfg.read_timeout_ms = 2000;
        HttpServer srv_c(ccfg, tok, capture_gen);
        int cport = srv_c.start(&err);
        CHECK(cport > 0);

        auto send_raw_half_close = [&](const std::string& raw) -> std::string {
            int fd = ::socket(AF_INET, SOCK_STREAM, 0);
            if (fd < 0) return {};
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(static_cast<uint16_t>(cport));
            ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
            if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
                ::close(fd);
                return {};
            }
            // Server may legitimately reject oversized/malformed framing and close before all bytes are pushed.
            (void)send_all_fd(fd, raw);
            ::shutdown(fd, SHUT_WR);
            std::string resp = recv_all_fd(fd);
            ::close(fd);
            return resp;
        };

        // (a) size_t wraparound DoS payload (fffffffffffffffe\r\n) with and without SHUT_WR -> immediate 413
        {
            const std::string dos_req =
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                "Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
                "fffffffffffffffe\r\n";
            std::string r_eof = send_raw_half_close(dos_req);
            CHECK(r_eof.find("413 Payload Too Large") != std::string::npos);

            std::string r_live = raw_http_call(cport, dos_req);
            CHECK(r_live.find("413 Payload Too Large") != std::string::npos);
        }

        // (a2) Malformed chunked syntax & framing -> immediate 400 Bad Request, server stays alive
        const std::vector<std::string> bad_chunked = {
            "-1\r\n",
            "+5\r\nhello\r\n0\r\n\r\n",
            "0x10\r\n0123456789abcdef\r\n0\r\n\r\n",
            "5xyz\r\nhello\r\n0\r\n\r\n",
            "4 \r\nabcd\r\n0\r\n\r\n",
            "10000000000000000\r\n",
            "4\r\nabcdXX0\r\n\r\n",
            "0\r\nX-Big: " + std::string(70000, 'a') + "\r\n\r\n",
            "5\r\nhi",
        };
        for (const auto& body : bad_chunked) {
            std::string raw = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n" + body;
            std::string r = send_raw_half_close(raw);
            CHECK(r.find("400 Bad Request") != std::string::npos);
        }
        CHECK(raw_http_call(cport, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n").find("200 OK") != std::string::npos);

        // (b1) Valid 4096-byte (0x1000) chunked body split across TCP sends + BWS before chunk-ext + trailer
        {
            const std::string prefix = "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"messages\":[{\"role\":\"user\",\"content\":\"";
            const std::string suffix = "\"}]}";
            const size_t pad_len = 4096 - prefix.size() - suffix.size();
            const std::string json_body = prefix + std::string(pad_len, 'A') + suffix;
            CHECK(json_body.size() == 4096);

            int fd = ::socket(AF_INET, SOCK_STREAM, 0);
            CHECK(fd >= 0);
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(static_cast<uint16_t>(cport));
            ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
            CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);

            std::string part1 = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                                "Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
                                "1000\r\n" + json_body.substr(0, 64);
            std::string part2 = json_body.substr(64) + "\r\n0 ;ext=1\r\nX-Trailer: ok\r\n\r\n";
            CHECK(send_all_fd(fd, part1));
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            CHECK(send_all_fd(fd, part2));

            std::string resp = recv_all_fd(fd);
            ::close(fd);
            CHECK(resp.find("200 OK") != std::string::npos);
            CHECK(get_last_content().size() == pad_len);
        }

        // (b2) Multi-chunk body containing literal "0\r\n\r\n" inside payload + CRLF split across TCP sends
        {
            const std::string c1 = "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",";
            const std::string c2 = "\"max_tokens\":160\r\n\r\n,\"messages\":[{\"role\":\"user\",\"content\":\"split-ok\"}]}";
            char h1[32], h2[32];
            std::snprintf(h1, sizeof(h1), "%zx\r\n", c1.size());
            std::snprintf(h2, sizeof(h2), "%zx\r\n", c2.size());

            int fd = ::socket(AF_INET, SOCK_STREAM, 0);
            CHECK(fd >= 0);
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(static_cast<uint16_t>(cport));
            ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
            CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);

            std::string p1 = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                             "Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n" +
                             std::string(h1) + c1 + "\r";
            std::string p2 = "\n" + std::string(h2) + c2.substr(0, 24);
            std::string p3 = c2.substr(24) + "\r\n0\r";
            std::string p4 = "\n\r\n";
            CHECK(send_all_fd(fd, p1));
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            CHECK(send_all_fd(fd, p2));
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            CHECK(send_all_fd(fd, p3));
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            CHECK(send_all_fd(fd, p4));

            std::string resp = recv_all_fd(fd);
            ::close(fd);
            CHECK(resp.find("200 OK") != std::string::npos);
            CHECK(get_last_content() == "split-ok");
        }

        // (c) Detached-thread exception guard: throwing inside handler must not std::terminate() or hang stop()
        {
            throw_next.store(true);
            std::string body = "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\","
                               "\"messages\":[{\"role\":\"user\",\"content\":\"boom\"}]}";
            std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
            (void)raw_http_call(cport, req);
            CHECK(raw_http_call(cport, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n").find("200 OK") != std::string::npos);
        }

        srv_c.stop();

        // (d) Multi-chunk decoded body exceeding max_body_bytes -> 413 Payload Too Large
        {
            HttpServerConfig lcfg;
            lcfg.host = "127.0.0.1";
            lcfg.port = 0;
            lcfg.model_id = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
            lcfg.max_body_bytes = 128;
            lcfg.read_timeout_ms = 2000;
            HttpServer srv_l(lcfg, tok, capture_gen);
            int lport = srv_l.start(&err);
            CHECK(lport > 0);

            std::string chunk80(80, 'x');
            std::string raw = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
                              "50\r\n" + chunk80 + "\r\n50\r\n" + chunk80 + "\r\n0\r\n\r\n";
            std::string r = raw_http_call(lport, raw);
            CHECK(r.find("413 Payload Too Large") != std::string::npos);
            srv_l.stop();
        }
        std::printf("[PASS] chunked transfer-encoding overflow/framing hardening & exception safety\n");
    }

    // 23. Chat and Anthropic defaults when the request omits sampling/token limits.
    {
        HttpServerConfig defcfg;
        defcfg.host = "127.0.0.1";
        defcfg.port = 0;
        defcfg.max_model_len = 1048576;
        GenerationRequest last_default;
        std::mutex default_mu;
        auto default_gen = [&](const GenerationRequest& req,
                               const TokenEmitFn& emit_token,
                               GenerationStats& st) {
            {
                std::lock_guard<std::mutex> lk(default_mu);
                last_default = req;
            }
            st.prompt_tokens = static_cast<int32_t>(req.prompt_ids.size());
            for (int32_t id : tok.encode("OK")) {
                ++st.completion_tokens;
                if (!emit_token(id)) break;
            }
            emit_token(tok.special().eos);
            st.finish_reason = "stop";
        };
        auto check_defaults = [&]() -> int {
            CHECK(last_default.sampling.temperature > 0.999f && last_default.sampling.temperature < 1.001f);
            CHECK(last_default.sampling.top_p > 0.999f && last_default.sampling.top_p < 1.001f);
            CHECK(last_default.sampling.min_p > 0.0049f && last_default.sampling.min_p < 0.0051f);
            CHECK(last_default.sampling.max_tokens == 49152);
            return 0;
        };

        HttpServer srv_def(defcfg, tok, default_gen);
        int port_def = srv_def.start(&err);
        CHECK(port_def > 0);
        auto post_def = [&](const char* path, const std::string& body) {
            std::string req = std::string("POST ") + path + " HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
            return raw_http_call(port_def, req);
        };

        auto r_chat = post_def("/v1/chat/completions",
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}");
        CHECK(r_chat.find("200 OK") != std::string::npos);
        {
            std::lock_guard<std::mutex> lk(default_mu);
            CHECK(check_defaults() == 0);
        }

        auto r_msg = post_def("/v1/messages",
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}");
        CHECK(r_msg.find("200 OK") != std::string::npos);
        {
            std::lock_guard<std::mutex> lk(default_mu);
            CHECK(check_defaults() == 0);
        }
        srv_def.stop();
        std::printf("[PASS] Chat/Anthropic default sampling & max_tokens contract\n");
    }

    // 24. Non-streaming stop sequences cancel generation early (bounded usage/latency)
    {
        std::atomic<int> emitted{0};
        auto long_stop_gen = [&](const GenerationRequest& req,
                                 const TokenEmitFn& emit_token,
                                 GenerationStats& st) {
            st.prompt_tokens = static_cast<int32_t>(req.prompt_ids.size());
            st.prefill_ms = 2.0;
            st.decode_ms = 5.0;
            std::vector<int32_t> ids;
            const bool raw_completion = req.messages.empty();
            if (!raw_completion) {
                ids.push_back(tok.special().think);
                tok.encode_into("Thinking.", ids);
                ids.push_back(tok.special().think_end);
            }
            tok.encode_into("Hello from STOP", ids);
            for (int i = 0; i < 80; ++i) tok.encode_into(" tail", ids);
            ids.push_back(tok.special().eos);
            int n = 0;
            for (int32_t id : ids) {
                ++n;
                if (!emit_token(id)) break;
            }
            emitted.store(n);
            st.completion_tokens = n;
            st.finish_reason = "stop";
        };
        HttpServer srv_early(cfg, tok, long_stop_gen);
        int early_port = srv_early.start(&err);
        CHECK(early_port > 0);
        auto post = [&](const std::string& path, const std::string& body) {
            std::string req = "POST " + path + " HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
            return raw_http_call(early_port, req);
        };

        // /v1/completions non-streaming
        emitted.store(0);
        auto r = post("/v1/completions",
            "{\"model\":\"m\",\"prompt\":\"Hi\",\"max_tokens\":4096,\"stop\":[\"STOP\"]}");
        CHECK(r.find("200 OK") != std::string::npos);
        int n_cmpl = emitted.load();
        CHECK(n_cmpl > 0 && n_cmpl < 20);
        auto j = json::parse(http_body(r));
        const auto& c0 = j.at("choices").as_array()[0];
        CHECK(c0.at("text").as_string() == "Hello from ");
        CHECK(c0.at("finish_reason").as_string() == "stop");
        CHECK(j.at("usage").at("completion_tokens").as_int() == n_cmpl);

        // /v1/chat/completions non-streaming
        emitted.store(0);
        r = post("/v1/chat/completions",
            "{\"model\":\"m\",\"max_tokens\":4096,\"stop\":[\"STOP\"],"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}");
        CHECK(r.find("200 OK") != std::string::npos);
        int n_chat = emitted.load();
        CHECK(n_chat > 0 && n_chat < 20);
        j = json::parse(http_body(r));
        const auto& chat_c0 = j.at("choices").as_array()[0];
        CHECK(chat_c0.at("message").at("content").as_string() == "Hello from ");
        CHECK(chat_c0.at("finish_reason").as_string() == "stop");
        CHECK(j.at("usage").at("completion_tokens").as_int() == n_chat);

        // /v1/messages non-streaming
        emitted.store(0);
        r = post("/v1/messages",
            "{\"model\":\"m\",\"max_tokens\":4096,\"stop_sequences\":[\"STOP\"],"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}");
        CHECK(r.find("200 OK") != std::string::npos);
        int n_msg = emitted.load();
        CHECK(n_msg > 0 && n_msg < 20);
        j = json::parse(http_body(r));
        CHECK(j.at("stop_reason").as_string() == "stop_sequence");
        CHECK(j.at("stop_sequence").as_string() == "STOP");
        CHECK(j.at("usage").at("output_tokens").as_int() == n_msg);
        bool found_text = false;
        for (const auto& blk : j.at("content").as_array()) {
            if (blk.at("type").as_string() == "text") {
                found_text = true;
                CHECK(blk.at("text").as_string() == "Hello from ");
            }
        }
        CHECK(found_text);
        srv_early.stop();
        std::printf("[PASS] non-streaming stop sequences cancel early & bound usage (completions=%d chat=%d messages=%d tokens)\n",
                    n_cmpl, n_chat, n_msg);
    }

    // 23. Prompt logprobs use one persistent StreamingUtf8Decoder across token strings and first_piece
    {
        auto find_token_bytes = [&](std::string_view want) -> int32_t {
            for (int32_t id = 0; id < tok.vocab_size(); ++id) {
                if (tok.is_special(id)) continue;
                if (tok.token_bytes(id, false) == want) return id;
            }
            return -1;
        };
        // "é" = C3 A9, split across two single-byte Tekken tokens.
        int32_t lead = find_token_bytes("\xC3");
        int32_t cont = find_token_bytes("\xA9");
        std::string expected = "\xC3\xA9";
        if (lead < 0 || cont < 0) {
            // Fallback: any two-token split of a 2-byte UTF-8 sequence.
            for (int32_t id = 0; id < tok.vocab_size() && lead < 0; ++id) {
                if (tok.is_special(id)) continue;
                auto b = tok.token_bytes(id, false);
                if (b.size() != 1) continue;
                unsigned char c = static_cast<unsigned char>(b[0]);
                if (c < 0xC2 || c > 0xDF) continue;
                for (int32_t jd = 0; jd < tok.vocab_size(); ++jd) {
                    if (tok.is_special(jd)) continue;
                    auto cb = tok.token_bytes(jd, false);
                    if (cb.size() != 1 || (static_cast<unsigned char>(cb[0]) & 0xC0) != 0x80) continue;
                    lead = id;
                    cont = jd;
                    expected.clear();
                    expected.push_back(static_cast<char>(c));
                    expected.push_back(cb[0]);
                    break;
                }
            }
        }
        CHECK(lead >= 0 && cont >= 0);

        int32_t bang = -1;
        auto bang_ids = tok.encode("!");
        if (!bang_ids.empty()) bang = bang_ids[0];
        CHECK(bang >= 0);

        struct PromptLpFixture {
            int32_t first_token = -1;
            bool measure_prefill = true;
            bool operator()(const std::vector<int32_t>& pids, PromptLogprobsResult& out) {
                out.ok = true;
                out.prompt_logprobs.assign(pids.size(), -1.0f);
                if (!out.prompt_logprobs.empty()) out.prompt_logprobs[0] = std::numeric_limits<float>::quiet_NaN();
                out.first_token = first_token;
                out.first_token_logprob = -0.25f;
                if (measure_prefill) out.prefill_ms = 1.0;
                return true;
            }
        } lp;

        HttpServerConfig lcfg;
        lcfg.host = "127.0.0.1";
        lcfg.port = 0;
        lcfg.model_id = "m";
        lcfg.enable_stream_telemetry = true;
        auto noop_gen = [&](const GenerationRequest&, const TokenEmitFn&, GenerationStats&) {};
        HttpServer srv_lp(lcfg, tok, noop_gen);
        srv_lp.set_prompt_logprobs_fn(
            [&](const std::vector<int32_t>& pids, PromptLogprobsResult& out) { return lp(pids, out); });
        int lp_port = srv_lp.start(&err);
        CHECK(lp_port > 0);
        auto post_lp = [&](const std::string& prompt_ids_json) {
            std::string body =
                "{\"model\":\"m\",\"prompt\":[" + prompt_ids_json + "],\"add_special_tokens\":false,"
                "\"max_tokens\":1,\"echo\":true,\"logprobs\":1}";
            std::string req = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
            return raw_http_call(lp_port, req);
        };

        // Case A: split char inside prompt token strings.
        lp.first_token = bang;
        auto r = post_lp(std::to_string(lead) + "," + std::to_string(cont));
        CHECK(r.find("200 OK") != std::string::npos);
        auto j = json::parse(http_body(r));
        const auto& toks = j.at("choices").as_array()[0].at("logprobs").at("tokens").as_array();
        CHECK(toks.size() == 3);
        std::string joined;
        for (const auto& tv : toks) joined += tv.as_string();
        CHECK(joined == expected + "!");
        CHECK(joined.find("\xEF\xBF\xBD") == std::string::npos);

        // Case B: split char crosses the prompt -> first_piece boundary.
        lp.first_token = cont;
        r = post_lp(std::to_string(lead));
        CHECK(r.find("200 OK") != std::string::npos);
        j = json::parse(http_body(r));
        const auto& toks_b = j.at("choices").as_array()[0].at("logprobs").at("tokens").as_array();
        CHECK(toks_b.size() == 2);
        std::string joined_b;
        for (const auto& tv : toks_b) joined_b += tv.as_string();
        CHECK(joined_b == expected);
        CHECK(joined_b.find("\xEF\xBF\xBD") == std::string::npos);
        CHECK(j.at("choices").as_array()[0].at("text").as_string() == expected);
        auto lp_telemetry = json::parse(http_body(raw_http_call(
            lp_port, "GET /v1/streams HTTP/1.1\r\nHost: localhost\r\n\r\n")));
        CHECK(lp_telemetry.at("streams").as_array().empty());
        CHECK(lp_telemetry.at("last_stream").at("state").as_string() == "complete");
        CHECK(lp_telemetry.at("last_stream").at("finish_reason").as_string() == "length");
        CHECK(lp_telemetry.at("last_stream").at("generated_tokens").as_int() == 1);
        CHECK(lp_telemetry.at("last_stream").at("prompt_tokens").as_int() > 0);

        lp.measure_prefill = false;
        lp.first_token = bang;
        r = post_lp(std::to_string(lead) + "," + std::to_string(cont));
        CHECK(r.find("200 OK") != std::string::npos);
        auto unmeasured_lp = json::parse(http_body(raw_http_call(
            lp_port, "GET /v1/streams HTTP/1.1\r\nHost: localhost\r\n\r\n")));
        CHECK(unmeasured_lp.at("last_stream").at("prefill_ms").is_null());
        CHECK(unmeasured_lp.at("last_stream").at("e2e_ms").is_null());
        srv_lp.stop();
        std::printf("[PASS] prompt logprobs persistent UTF-8 decoder across token strings/first_piece\n");
    }

    // 24. Non-stream early stop works for multi-byte UTF-8 stop sequences split across tokens
    {
        auto find_token_bytes = [&](std::string_view want) -> int32_t {
            for (int32_t id = 0; id < tok.vocab_size(); ++id) {
                if (tok.is_special(id)) continue;
                if (tok.token_bytes(id, false) == want) return id;
            }
            return -1;
        };
        int32_t lead = find_token_bytes("\xC3");
        int32_t cont = find_token_bytes("\xA9");
        std::string expected = "\xC3\xA9";
        if (lead < 0 || cont < 0) {
            for (int32_t id = 0; id < tok.vocab_size() && lead < 0; ++id) {
                if (tok.is_special(id)) continue;
                auto b = tok.token_bytes(id, false);
                if (b.size() != 1) continue;
                unsigned char c = static_cast<unsigned char>(b[0]);
                if (c < 0xC2 || c > 0xDF) continue;
                for (int32_t jd = 0; jd < tok.vocab_size(); ++jd) {
                    if (tok.is_special(jd)) continue;
                    auto cb = tok.token_bytes(jd, false);
                    if (cb.size() != 1 || (static_cast<unsigned char>(cb[0]) & 0xC0) != 0x80) continue;
                    lead = id;
                    cont = jd;
                    expected.clear();
                    expected.push_back(static_cast<char>(c));
                    expected.push_back(cb[0]);
                    break;
                }
            }
        }
        CHECK(lead >= 0 && cont >= 0);

        std::atomic<int> emitted{0};
        std::atomic<int> stop_tokens{0};
        auto mb_gen = [&](const GenerationRequest& req,
                          const TokenEmitFn& emit_token,
                          GenerationStats& st) {
            st.prompt_tokens = static_cast<int32_t>(req.prompt_ids.size());
            st.prefill_ms = 1.0;
            st.decode_ms = 1.0;
            std::vector<int32_t> ids;
            tok.encode_into("Hello from ", ids);
            ids.push_back(lead);
            ids.push_back(cont);
            const int stop_at = static_cast<int>(ids.size());
            stop_tokens.store(stop_at);
            for (int i = 0; i < 80; ++i) tok.encode_into(" tail", ids);
            ids.push_back(tok.special().eos);
            int n = 0;
            for (int32_t id : ids) {
                ++n;
                if (!emit_token(id)) break;
            }
            emitted.store(n);
            st.completion_tokens = n;
            st.finish_reason = "stop";
        };
        HttpServerConfig mcfg;
        mcfg.host = "127.0.0.1";
        mcfg.port = 0;
        mcfg.model_id = "m";
        HttpServer srv_mb(mcfg, tok, mb_gen);
        int mb_port = srv_mb.start(&err);
        CHECK(mb_port > 0);
        auto post_mb = [&](const std::string& path, const std::string& body) {
            std::string req = "POST " + path + " HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
            return raw_http_call(mb_port, req);
        };
        const std::string stop_val = "\"" + expected + "\"";

        // chat non-streaming
        emitted.store(0);
        auto r = post_mb("/v1/chat/completions",
            "{\"model\":\"m\",\"max_tokens\":4096,\"stop\":[" + stop_val + "],"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}");
        CHECK(r.find("200 OK") != std::string::npos);
        CHECK(emitted.load() == stop_tokens.load());
        auto j = json::parse(http_body(r));
        const auto& c0 = j.at("choices").as_array()[0];
        CHECK(c0.at("message").at("content").as_string() == "Hello from ");
        CHECK(c0.at("finish_reason").as_string() == "stop");
        CHECK(j.at("usage").at("completion_tokens").as_int() == emitted.load());

        // Anthropic non-streaming
        emitted.store(0);
        r = post_mb("/v1/messages",
            "{\"model\":\"m\",\"max_tokens\":4096,\"stop_sequences\":[" + stop_val + "],"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}");
        CHECK(r.find("200 OK") != std::string::npos);
        CHECK(emitted.load() == stop_tokens.load());
        j = json::parse(http_body(r));
        CHECK(j.at("stop_reason").as_string() == "stop_sequence");
        CHECK(j.at("stop_sequence").as_string() == expected);
        CHECK(j.at("usage").at("output_tokens").as_int() == emitted.load());

        // completions non-streaming
        emitted.store(0);
        r = post_mb("/v1/completions",
            "{\"model\":\"m\",\"prompt\":\"Hi\",\"max_tokens\":4096,\"stop\":[" + stop_val + "]}");
        CHECK(r.find("200 OK") != std::string::npos);
        CHECK(emitted.load() == stop_tokens.load());
        j = json::parse(http_body(r));
        CHECK(j.at("choices").as_array()[0].at("text").as_string() == "Hello from ");
        CHECK(j.at("choices").as_array()[0].at("finish_reason").as_string() == "stop");
        CHECK(j.at("usage").at("completion_tokens").as_int() == emitted.load());
        srv_mb.stop();
        std::printf("[PASS] non-stream multi-byte UTF-8 stop sequences cancel early across tokens\n");
    }

    // 25. Cancelled tool-call responses keep cancelled metrics instead of being remapped to tool_calls
    {
        auto cancelled_tool_gen = [&](const GenerationRequest& req,
                                      const TokenEmitFn& emit_token,
                                      GenerationStats& st) {
            st.prompt_tokens = static_cast<int32_t>(req.prompt_ids.size());
            st.prefill_ms = 1.0;
            st.decode_ms = 1.0;
            std::vector<int32_t> ids;
            ids.push_back(tok.special().think);
            tok.encode_into("Thinking.", ids);
            ids.push_back(tok.special().think_end);
            tok.encode_into("Let me check.", ids);
            ids.push_back(tok.special().tool_calls);
            tok.encode_into("get_weather", ids);
            ids.push_back(tok.special().args);
            tok.encode_into("{\"city\":\"Lisbon\"}", ids);
            ids.push_back(tok.special().eos);
            int n = 0;
            for (int32_t id : ids) {
                ++n;
                if (!emit_token(id)) break;
            }
            st.completion_tokens = n;
            st.finish_reason = "stop";
            st.cancelled = true;
        };
        HttpServerConfig ccfg;
        ccfg.host = "127.0.0.1";
        ccfg.port = 0;
        ccfg.model_id = "m";
        ccfg.serialize_generation = false;
        HttpServer srv_ct(ccfg, tok, cancelled_tool_gen);
        int ct_port = srv_ct.start(&err);
        CHECK(ct_port > 0);
        auto post_ct = [&](const std::string& path, const std::string& body) {
            std::string req = "POST " + path + " HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
            return raw_http_call(ct_port, req);
        };
        const std::string chat_tools =
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\"}}}],";
        const std::string anth_tools =
            "\"tools\":[{\"name\":\"get_weather\",\"input_schema\":{\"type\":\"object\"}}],";
        const std::string user = "\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}]";

        auto r = post_ct("/v1/chat/completions",
            "{\"model\":\"m\",\"max_tokens\":64," + chat_tools + user + "}");
        CHECK(r.find("200 OK") != std::string::npos);
        r = post_ct("/v1/chat/completions",
            "{\"model\":\"m\",\"max_tokens\":64,\"stream\":true," + chat_tools + user + "}");
        CHECK(r.find("200 OK") != std::string::npos);
        r = post_ct("/v1/messages",
            "{\"model\":\"m\",\"max_tokens\":64," + anth_tools + user + "}");
        CHECK(r.find("200 OK") != std::string::npos);
        r = post_ct("/v1/messages",
            "{\"model\":\"m\",\"max_tokens\":64,\"stream\":true," + anth_tools + user + "}");
        CHECK(r.find("200 OK") != std::string::npos);

        auto r_prom = raw_http_call(ct_port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r_prom.find("200 OK") != std::string::npos);
        CHECK(r_prom.find("spark_cu_requests_by_finish_reason{finish_reason=\"cancelled\"} 4") != std::string::npos);
        CHECK(r_prom.find("finish_reason=\"tool_calls\"") == std::string::npos);
        srv_ct.stop();
        std::printf("[PASS] cancelled tool-call responses remain counted as cancelled, not tool_calls\n");
    }

    // 26. Issue #83: a tool-call name the request did not declare is repaired when it holds exactly
    //     one declared name, and otherwise returned as content instead of a broken tool call.
    {
        std::atomic<int> bad_mode{0};  // 0 = prose name then a real call, 1 = prefixed name
        auto bad_name_gen = [&](const GenerationRequest& req,
                                const TokenEmitFn& emit_token,
                                GenerationStats& st) {
            st.prompt_tokens = static_cast<int32_t>(req.prompt_ids.size());
            st.prefill_ms = 1.0;
            st.decode_ms = 1.0;
            std::vector<int32_t> ids;
            ids.push_back(tok.special().tool_calls);
            if (bad_mode.load() == 0) {
                tok.encode_into("function_call? I don't have actual tools? get_weather", ids);
                ids.push_back(tok.special().args);
                tok.encode_into("{}", ids);
                ids.push_back(tok.special().tool_calls);
                tok.encode_into("get_weather", ids);
            } else {
                tok.encode_into("function.get_weather", ids);
            }
            ids.push_back(tok.special().args);
            tok.encode_into("{\"city\":\"Lisbon\"}", ids);
            ids.push_back(tok.special().eos);
            int n = 0;
            for (int32_t id : ids) {
                ++n;
                if (!emit_token(id)) break;
            }
            st.completion_tokens = n;
            st.finish_reason = "stop";
        };
        HttpServerConfig bcfg;
        bcfg.host = "127.0.0.1";
        bcfg.port = 0;
        bcfg.model_id = "m";
        bcfg.serialize_generation = false;
        HttpServer srv_bn(bcfg, tok, bad_name_gen);
        int bn_port = srv_bn.start(&err);
        CHECK(bn_port > 0);
        auto post_bn = [&](const std::string& body) {
            std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
            return raw_http_call(bn_port, req);
        };
        const std::string bn_tools =
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\"}}}],";
        const std::string bn_user = "\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}]";

        // Prose in the name span: only the real call is reported, the prose comes back as content.
        bad_mode.store(0);
        auto r = post_bn("{\"model\":\"m\",\"max_tokens\":64," + bn_tools + bn_user + "}");
        CHECK(r.find("200 OK") != std::string::npos);
        {
            auto j = json::parse(http_body(r));
            const auto& c0 = j.at("choices").as_array()[0];
            const auto& msg = c0.at("message");
            CHECK(msg.at("tool_calls").as_array().size() == 1);
            CHECK(msg.at("tool_calls").as_array()[0].at("function").at("name").as_string() == "get_weather");
            CHECK(msg.at("tool_calls").as_array()[0].at("function").at("arguments").as_string() ==
                  "{\"city\":\"Lisbon\"}");
            CHECK(msg.at("content").as_string().find("I don't have actual tools?") != std::string::npos);
            CHECK(c0.at("finish_reason").as_string() == "tool_calls");
        }
        r = post_bn("{\"model\":\"m\",\"max_tokens\":64,\"stream\":true," + bn_tools + bn_user + "}");
        CHECK(r.find("200 OK") != std::string::npos);
        {
            int starts = 0;
            std::string streamed_content;
            for (size_t pos = r.find("\"content\":\"", 0); pos != std::string::npos;
                 pos = r.find("\"content\":\"", pos + 11)) {
                size_t begin = pos + 11;
                size_t end = r.find('"', begin);
                if (end != std::string::npos) streamed_content.append(r, begin, end - begin);
            }
            CHECK(streamed_content.find("I don't have actual tools?") != std::string::npos);
            for (size_t pos = r.find("\"name\":"); pos != std::string::npos; pos = r.find("\"name\":", pos + 7)) {
                ++starts;
                CHECK(r.compare(pos + 7, 13, "\"get_weather\"") == 0);
            }
            CHECK(starts == 1);
            CHECK(r.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);
        }

        // A declared name with a stray prefix is repaired and keeps its arguments.
        bad_mode.store(1);
        r = post_bn("{\"model\":\"m\",\"max_tokens\":64," + bn_tools + bn_user + "}");
        CHECK(r.find("200 OK") != std::string::npos);
        {
            auto j = json::parse(http_body(r));
            const auto& c0 = j.at("choices").as_array()[0];
            const auto& msg = c0.at("message");
            CHECK(msg.at("tool_calls").as_array().size() == 1);
            CHECK(msg.at("tool_calls").as_array()[0].at("function").at("name").as_string() == "get_weather");
            CHECK(msg.at("tool_calls").as_array()[0].at("function").at("arguments").as_string() ==
                  "{\"city\":\"Lisbon\"}");
            CHECK(msg.at("content").as_string_or("") == "");
            CHECK(c0.at("finish_reason").as_string() == "tool_calls");
        }
        // The Anthropic endpoint returns the same turn as a text block plus the real tool_use block.
        bad_mode.store(0);
        const std::string bn_anth_tools =
            "\"tools\":[{\"name\":\"get_weather\",\"input_schema\":{\"type\":\"object\"}}],";
        const std::string bn_anth_body = "{\"model\":\"m\",\"max_tokens\":64," + bn_anth_tools + bn_user + "}";
        r = raw_http_call(bn_port,
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
            "Content-Length: " + std::to_string(bn_anth_body.size()) + "\r\n\r\n" + bn_anth_body);
        CHECK(r.find("200 OK") != std::string::npos);
        {
            const std::string body = http_body(r);
            CHECK(body.find("\"type\":\"tool_use\"") != std::string::npos);
            CHECK(body.find("\"name\":\"get_weather\"") != std::string::npos);
            CHECK(body.find("I don't have actual tools?") != std::string::npos);
            CHECK(body.find("\"stop_reason\":\"tool_use\"") != std::string::npos);
        }
        srv_bn.stop();
        std::printf("[PASS] Issue #83: undeclared tool-call names are repaired or returned as content\n");
    }

    // 16b. Malformed image client errors map to HTTP 400 / invalid_request_error
    //      instead of 500 / server_error (non-streaming and streaming error events).
    {
        HttpServerConfig ccfg;
        ccfg.host = "127.0.0.1";
        ccfg.port = 0;
        ccfg.model_id = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
        auto client_error_gen = [&](const GenerationRequest& req,
                                    const TokenEmitFn&,
                                    GenerationStats& st) {
            st.prompt_tokens = static_cast<int32_t>(req.prompt_ids.size());
            st.error = "Vision encode failed: decode_image_rgb: stb_image failed: bad image";
            st.client_error = true;
            st.finish_reason = "error";
        };
        HttpServer srv8(ccfg, tok, client_error_gen);
        int port8 = srv8.start(&err);
        CHECK(port8 > 0);
        auto post8 = [&](const std::string& path, const std::string& body) {
            std::string req = "POST " + path + " HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
            return raw_http_call(port8, req);
        };
        const std::string msgs = "\"messages\":[{\"role\":\"user\",\"content\":\"Ping\"}]";
        const std::string chat_body =
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"max_tokens\":16," + msgs + "}";
        const std::string stream_body =
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"max_tokens\":16,\"stream\":true," + msgs + "}";

        auto r = post8("/v1/chat/completions", chat_body);
        CHECK(r.find("400 Bad Request") != std::string::npos);
        auto j = json::parse(http_body(r));
        CHECK(j.at("error").at("type").as_string() == "invalid_request_error");
        CHECK(j.at("error").at("message").as_string().find("decode_image_rgb") != std::string::npos);
        // Non-streaming and streaming error payloads carry the same code.
        CHECK(j.at("error").at("code").as_string() == "invalid_request");

        auto rc = post8("/v1/completions",
                        "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"prompt\":\"Ping\",\"max_tokens\":16}");
        CHECK(rc.find("400 Bad Request") != std::string::npos);
        CHECK(json::parse(http_body(rc)).at("error").at("type").as_string() == "invalid_request_error");

        auto ra = post8("/v1/messages", chat_body);
        CHECK(ra.find("400 Bad Request") != std::string::npos);
        auto ja = json::parse(http_body(ra));
        CHECK(ja.at("type").as_string() == "error");
        CHECK(ja.at("error").at("type").as_string() == "invalid_request_error");

        auto rs = post8("/v1/chat/completions", stream_body);
        CHECK(rs.find("200 OK") != std::string::npos);
        CHECK(rs.find("\"type\":\"invalid_request_error\"") != std::string::npos);
        CHECK(rs.find("\"code\":\"invalid_request\"") != std::string::npos);

        auto ras = post8("/v1/messages", stream_body);
        CHECK(ras.find("200 OK") != std::string::npos);
        CHECK(ras.find("\"type\":\"invalid_request_error\"") != std::string::npos);

        // A bare base64 payload (no data: prefix) is still inlinable input, not a remote URL.
        const std::string bare_b64_body =
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"max_tokens\":16,"
            "\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\","
            "\"image_url\":{\"url\":\"iVBORw0KGgo=\"}}]}]}";
        auto rb = post8("/v1/chat/completions", bare_b64_body);
        CHECK(rb.find("400 Bad Request") != std::string::npos);
        CHECK(http_body(rb).find("decode_image_rgb") != std::string::npos);

        srv8.stop();
        std::printf("[PASS] malformed image client errors map to HTTP 400 + invalid_request_error\n");
    }

    // 16c. Backend failures keep HTTP 500 / server_error (api_error) on every endpoint and mode.
    {
        HttpServerConfig ccfg;
        ccfg.host = "127.0.0.1";
        ccfg.port = 0;
        ccfg.model_id = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
        auto server_error_gen = [&](const GenerationRequest& req,
                                   const TokenEmitFn&,
                                   GenerationStats& st) {
            st.prompt_tokens = static_cast<int32_t>(req.prompt_ids.size());
            st.error = "Out of GPU memory for image embeddings";
            st.finish_reason = "error";
        };
        HttpServer srv9(ccfg, tok, server_error_gen);
        int port9 = srv9.start(&err);
        CHECK(port9 > 0);
        auto post9 = [&](const std::string& path, const std::string& body) {
            std::string req = "POST " + path + " HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
            return raw_http_call(port9, req);
        };
        const std::string msgs = "\"messages\":[{\"role\":\"user\",\"content\":\"Ping\"}]";
        const std::string chat_body =
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"max_tokens\":16," + msgs + "}";
        const std::string stream_body =
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"max_tokens\":16,\"stream\":true," + msgs + "}";

        auto r = post9("/v1/chat/completions", chat_body);
        CHECK(r.find("500 Internal Server Error") != std::string::npos);
        CHECK(json::parse(http_body(r)).at("error").at("code").as_string() == "internal_error");

        auto ra = post9("/v1/messages", chat_body);
        CHECK(ra.find("500 Internal Server Error") != std::string::npos);
        CHECK(json::parse(http_body(ra)).at("error").at("type").as_string() == "api_error");

        auto rs = post9("/v1/chat/completions", stream_body);
        CHECK(rs.find("200 OK") != std::string::npos);
        CHECK(rs.find("\"type\":\"server_error\"") != std::string::npos);
        CHECK(rs.find("\"code\":\"internal_error\"") != std::string::npos);

        auto ras = post9("/v1/messages", stream_body);
        CHECK(ras.find("200 OK") != std::string::npos);
        CHECK(ras.find("\"type\":\"api_error\"") != std::string::npos);

        srv9.stop();
        std::printf("[PASS] backend failures keep HTTP 500 + server_error/api_error\n");
    }

    // 16d. Remote image URLs are never fetched: rejected with an explicit HTTP 400 before scheduling.
    {
        HttpServerConfig ccfg;
        ccfg.host = "127.0.0.1";
        ccfg.port = 0;
        ccfg.model_id = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
        std::atomic<int> remote_gen_calls{0};
        auto remote_gen = [&](const GenerationRequest&,
                              const TokenEmitFn&,
                              GenerationStats& st) {
            remote_gen_calls.fetch_add(1);
            st.error = "unexpected: remote image reached the backend";
            st.finish_reason = "error";
        };
        HttpServer srv10(ccfg, tok, remote_gen);
        int port10 = srv10.start(&err);
        CHECK(port10 > 0);
        auto post10 = [&](const std::string& path, const std::string& body) {
            std::string req = "POST " + path + " HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
            return raw_http_call(port10, req);
        };

        auto r = post10("/v1/chat/completions",
                        "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"max_tokens\":16,"
                        "\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\","
                        "\"image_url\":{\"url\":\"https://example.com/cat.png\"}}]}]}");
        CHECK(r.find("400 Bad Request") != std::string::npos);
        CHECK(http_body(r).find("remote image URLs are not supported") != std::string::npos);

        auto ra = post10("/v1/messages",
                         "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"max_tokens\":16,"
                         "\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image\","
                         "\"source\":{\"type\":\"url\",\"url\":\"https://example.com/cat.png\"}}]}]}");
        CHECK(ra.find("400 Bad Request") != std::string::npos);
        CHECK(json::parse(http_body(ra)).at("error").at("type").as_string() == "invalid_request_error");
        CHECK(http_body(ra).find("remote image URLs are not supported") != std::string::npos);

        CHECK(remote_gen_calls.load() == 0);
        srv10.stop();
        std::printf("[PASS] remote image URLs rejected with HTTP 400 before generation\n");
    }

    // 26. Issue #71: a repetition-guard stop keeps finish_reason "stop" and is reported
    //     through the vLLM-style choice field `stop_reason` (non-streaming and streaming);
    //     an ordinary EOS response carries no stop_reason.
    {
        auto guard_gen = [&](const GenerationRequest& req,
                             const TokenEmitFn& emit_token,
                             GenerationStats& st) {
            std::vector<int32_t> out_ids;
            tok.encode_into("truncated table row", out_ids);
            int emitted = 0;
            for (int32_t id : out_ids) {
                ++emitted;
                if (!emit_token(id)) break;
            }
            st.completion_tokens = emitted;
            st.prompt_tokens = 5;
            st.finish_reason = "stop";
            st.rep_guard_stopped = req.messages.size() == 1 && req.messages[0].content == "guard";
        };
        HttpServer srv_g(cfg, tok, guard_gen);
        int gport = srv_g.start(&err);
        CHECK(gport > 0);
        auto post_g = [&](const std::string& path, const std::string& body) {
            std::string req = "POST " + path + " HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Type: application/json\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
            return raw_http_call(gport, req);
        };

        auto r = post_g("/v1/chat/completions",
                        "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"messages\":[{\"role\":\"user\",\"content\":\"guard\"}]}");
        CHECK(r.find("200 OK") != std::string::npos);
        auto j = json::parse(http_body(r));
        const auto& c0 = j.at("choices").as_array()[0];
        CHECK(c0.at("finish_reason").as_string() == "stop");
        CHECK(c0.at("stop_reason").as_string() == "repetition_guard");

        r = post_g("/v1/chat/completions",
                   "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"guard\"}]}");
        const auto gframes = sse_data_frames(http_body(r));
        const std::string* finish_frame = nullptr;
        for (const auto& frame : gframes) {
            if (frame.find("\"finish_reason\":") != std::string::npos &&
                frame.find("\"finish_reason\":null") == std::string::npos) {
                finish_frame = &frame;
            }
        }
        CHECK(finish_frame != nullptr);
        auto gf = json::parse(*finish_frame);
        const auto& gchoice = gf.at("choices").as_array()[0];
        CHECK(gchoice.at("finish_reason").as_string() == "stop");
        CHECK(gchoice.at("stop_reason").as_string() == "repetition_guard");
        CHECK(r.find("data: [DONE]") != std::string::npos);

        r = post_g("/v1/chat/completions",
                   "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"messages\":[{\"role\":\"user\",\"content\":\"plain\"}]}");
        auto j2 = json::parse(http_body(r));
        const auto& c1 = j2.at("choices").as_array()[0];
        CHECK(c1.at("finish_reason").as_string() == "stop");
        CHECK(!c1.get("stop_reason"));
        srv_g.stop();
        std::printf("[PASS] repetition-guard stop reported as choice stop_reason (stream + non-stream)\n");
    }

    // Per-request telemetry: active decode metrics become a prompt-free last request.
    {
        HttpServerConfig acfg;
        acfg.host = "127.0.0.1";
        acfg.port = 0;
        acfg.model_id = "m";
        acfg.serialize_generation = false;
        acfg.enable_stream_telemetry = true;
        std::atomic<bool> release{false};
        std::atomic<bool> emitted{false};
        auto blocking_gen = [&](const GenerationRequest& req,
                                const TokenEmitFn& emit_token,
                                GenerationStats& st) {
            st.prompt_tokens = static_cast<int32_t>(req.prompt_ids.size());
            st.prefill_ms = 5.0;
            const auto ids = tok.encode("OK");
            for (size_t i = 0; i < 3; ++i) {
                ++st.completion_tokens;
                if (!emit_token(ids[i % ids.size()])) break;
            }
            emitted.store(true);
            while (!release.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            st.decode_ms = 100.0;
            st.finish_reason = "stop";
        };
        HttpServer active_srv(acfg, tok, blocking_gen);
        const int active_port = active_srv.start(&err);
        CHECK(active_port > 0);
        std::thread client([&]() {
            const std::string body =
                "{\"model\":\"m\",\"stream\":true,\"max_tokens\":16,"
                "\"messages\":[{\"role\":\"user\",\"content\":\"block\"}]}";
            const std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                                    "Content-Type: application/json\r\nContent-Length: " +
                                    std::to_string(body.size()) + "\r\n\r\n" + body;
            raw_http_call(active_port, req);
        });
        for (int i = 0; i < 100 && !emitted.load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        std::string active_response;
        bool saw_active = false;
        auto consistent_snapshot = [](const std::string& response) {
            auto root = json::parse(http_body(response));
            std::string last_id;
            if (root.has("last_stream") && !root.at("last_stream").is_null()) {
                last_id = root.at("last_stream").at("id").as_string();
            }
            for (const auto& stream : root.at("streams").as_array()) {
                if (!stream.at("active").as_bool()) return false;
                if (!last_id.empty() && stream.at("id").as_string() == last_id) return false;
            }
            return true;
        };
        for (int i = 0; i < 100; ++i) {
            active_response = raw_http_call(active_port, "GET /v1/streams HTTP/1.1\r\nHost: localhost\r\n\r\n");
            if (active_response.find("\"active\":true") != std::string::npos) {
                saw_active = true;
                CHECK(consistent_snapshot(active_response));
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        release.store(true);
        client.join();
        const std::string final_response =
            raw_http_call(active_port, "GET /v1/streams HTTP/1.1\r\nHost: localhost\r\n\r\n");
        active_srv.stop();

        CHECK(emitted.load());
        CHECK(saw_active);
        CHECK(consistent_snapshot(final_response));
        auto active_json = json::parse(http_body(active_response));
        CHECK(active_json.at("streams").as_array().size() == 1);
        const auto& stream = active_json.at("streams").as_array()[0];
        CHECK(stream.at("state").as_string() == "decode");
        CHECK(stream.at("prompt_tokens").as_int() > 0);
        CHECK(stream.at("generated_tokens").as_int() >= 3);
        CHECK(stream.at("ttft_ms").as_double() >= 0.0);
        CHECK(stream.at("id").as_string().size() == 32);
        CHECK(!stream.has("prompt") && !stream.has("messages"));
        CHECK(!stream.has("request_id") && !stream.has("error"));

        auto final_json = json::parse(http_body(final_response));
        CHECK(final_json.at("streams").as_array().empty());
        CHECK(final_json.has("last_stream"));
        const auto& last = final_json.at("last_stream");
        CHECK(last.at("active").as_bool() == false);
        CHECK(last.at("state").as_string() == "complete");
        CHECK(last.at("generated_tokens").as_int() >= 3);
        CHECK(last.at("decode_tok_s").as_double() > 0.0);
        CHECK(last.at("id").as_string() == stream.at("id").as_string());
        CHECK(!last.has("prompt") && !last.has("messages"));
        CHECK(!last.has("request_id") && !last.has("error"));
        std::printf("[PASS] GET /v1/streams (active decode and prompt-free last request)\n");
    }

    // Tool-call finish reasons are assigned by HTTP post-processing and must
    // be reflected in the final telemetry snapshot.
    {
        HttpServerConfig tcfg;
        tcfg.host = "127.0.0.1";
        tcfg.port = 0;
        tcfg.model_id = "m";
        tcfg.enable_stream_telemetry = true;
        HttpServer srv_tool(tcfg, tok, mock_gen);
        const int tool_port = srv_tool.start(&err);
        CHECK(tool_port > 0);
        const std::string body =
            "{\"model\":\"m\",\"max_tokens\":128,"
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\"}}}],"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"}]}";
        const std::string post =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            "Content-Type: application/json\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body;
        (void)raw_http_call(tool_port, post);
        auto telemetry = json::parse(http_body(raw_http_call(
            tool_port, "GET /v1/streams HTTP/1.1\r\nHost: localhost\r\n\r\n")));
        srv_tool.stop();
        CHECK(telemetry.at("last_stream").at("state").as_string() == "complete");
        CHECK(telemetry.at("last_stream").at("finish_reason").as_string() == "tool_calls");
        std::printf("[PASS] GET /v1/streams tool-call finalization\n");
    }

    // A scheduler stop callback can temporarily mark stats cancelled; HTTP
    // post-processing must be the final authority for telemetry.
    {
        struct StopScheduler final : IRequestScheduler {
            const TekkenTokenizer& tok;
            std::atomic<bool>& saw_cancel;
            StopScheduler(const TekkenTokenizer& tokenizer, std::atomic<bool>& cancelled)
                : tok(tokenizer), saw_cancel(cancelled) {}
            void submit_and_stream_request(const GenerationRequest& req,
                                           const TokenEmitFn& emit_token,
                                           GenerationStats& stats) override {
                submit_and_stream_request(req, emit_token, stats, ClientAliveFn{});
            }
            void submit_and_stream_request(const GenerationRequest& req,
                                           const TokenEmitFn& emit_token,
                                           GenerationStats& stats,
                                           const ClientAliveFn&) override {
                stats.prompt_tokens = static_cast<int32_t>(req.prompt_ids.size());
                stats.prefill_ms = 1.0;
                stats.decode_ms = 5.0;
                const auto ids = tok.encode("Hello from STOP");
                int emitted = 0;
                for (int32_t id : ids) {
                    ++emitted;
                    if (!emit_token(id)) {
                        stats.completion_tokens = emitted;
                        stats.cancelled = true;
                        stats.finish_reason = "stop";
                        saw_cancel.store(true);
                        return;
                    }
                }
                stats.completion_tokens = emitted;
                stats.finish_reason = "stop";
            }
            uint64_t waiting_count() const override { return 0; }
        };
        std::atomic<bool> saw_cancel{false};
        StopScheduler scheduler(tok, saw_cancel);
        HttpServerConfig scfg;
        scfg.host = "127.0.0.1";
        scfg.port = 0;
        scfg.model_id = "m";
        scfg.enable_stream_telemetry = true;
        scfg.serialize_generation = false;
        HttpServer srv_stop(scfg, tok, scheduler);
        const int stop_port = srv_stop.start(&err);
        CHECK(stop_port > 0);
        const std::string body =
            "{\"model\":\"m\",\"prompt\":\"Hi\",\"stream\":true,\"max_tokens\":100,\"stop\":[\"STOP\"]}";
        const std::string post =
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
            "Content-Type: application/json\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body;
        (void)raw_http_call(stop_port, post);
        const std::string telemetry_response = raw_http_call(
            stop_port, "GET /v1/streams HTTP/1.1\r\nHost: localhost\r\n\r\n");
        srv_stop.stop();
        CHECK(saw_cancel.load());
        auto telemetry = json::parse(http_body(telemetry_response));
        CHECK(telemetry.at("last_stream").at("state").as_string() == "complete");
        CHECK(telemetry.at("last_stream").at("finish_reason").as_string() == "stop");
        std::printf("[PASS] GET /v1/streams scheduler stop finalization\n");
    }

    // Telemetry finalizes exceptions as errors, without retaining exception text.
    {
        HttpServerConfig ecfg;
        ecfg.host = "127.0.0.1";
        ecfg.port = 0;
        ecfg.model_id = "m";
        ecfg.enable_stream_telemetry = true;
        auto throwing_gen = [](const GenerationRequest&, const TokenEmitFn&, GenerationStats&) {
            throw std::runtime_error("sensitive simulated failure");
        };
        HttpServer srv_error(ecfg, tok, throwing_gen);
        const int error_port = srv_error.start(&err);
        CHECK(error_port > 0);
        const std::string body = "{\"model\":\"m\",\"prompt\":\"boom\",\"max_tokens\":4}";
        const std::string post =
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
            "Content-Type: application/json\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body;
        (void)raw_http_call(error_port, post);
        const std::string telemetry_response = raw_http_call(
            error_port, "GET /v1/streams HTTP/1.1\r\nHost: localhost\r\n\r\n");
        srv_error.stop();
        CHECK(telemetry_response.find("200 OK") != std::string::npos);
        CHECK(telemetry_response.find("sensitive simulated failure") == std::string::npos);
        auto telemetry = json::parse(http_body(telemetry_response));
        CHECK(telemetry.at("last_stream").at("state").as_string() == "error");
        CHECK(telemetry.at("last_stream").at("finish_reason").as_string() == "error");
        CHECK(!telemetry.at("last_stream").has("error"));
        CHECK(telemetry.at("last_stream").at("prefill_ms").is_null());
        CHECK(telemetry.at("last_stream").at("decode_ms").is_null());
        std::printf("[PASS] GET /v1/streams exception finalization\n");
    }

    // EOS-first scheduler completions synthesize one completion token in HTTP
    // post-processing; telemetry must record the corresponding first-token observation.
    {
        struct EosFirstScheduler final : IRequestScheduler {
            void submit_and_stream_request(const GenerationRequest& req,
                                           const TokenEmitFn& emit_token,
                                           GenerationStats& stats) override {
                submit_and_stream_request(req, emit_token, stats, ClientAliveFn{});
            }
            void submit_and_stream_request(const GenerationRequest& req,
                                           const TokenEmitFn&,
                                           GenerationStats& stats,
                                           const ClientAliveFn&) override {
                stats.prompt_tokens = static_cast<int32_t>(req.prompt_ids.size());
                stats.prefill_ms = 1.0;
                stats.decode_ms = 1.0;
                stats.completion_tokens = 0;
                stats.finish_reason = "stop";
            }
            uint64_t waiting_count() const override { return 0; }
        };
        EosFirstScheduler scheduler;
        HttpServerConfig ecfg;
        ecfg.host = "127.0.0.1";
        ecfg.port = 0;
        ecfg.model_id = "m";
        ecfg.enable_stream_telemetry = true;
        ecfg.serialize_generation = false;
        HttpServer srv_eos(ecfg, tok, scheduler);
        const int eos_port = srv_eos.start(&err);
        CHECK(eos_port > 0);
        const std::string body = "{\"model\":\"m\",\"prompt\":\"Hi\",\"max_tokens\":4}";
        const std::string post =
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
            "Content-Type: application/json\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body;
        const std::string response = raw_http_call(eos_port, post);
        auto telemetry = json::parse(http_body(raw_http_call(
            eos_port, "GET /v1/streams HTTP/1.1\r\nHost: localhost\r\n\r\n")));
        srv_eos.stop();
        CHECK(response.find("200 OK") != std::string::npos);
        CHECK(telemetry.at("last_stream").at("generated_tokens").as_int() == 1);
        CHECK(!telemetry.at("last_stream").at("ttft_ms").is_null());
        CHECK(telemetry.at("last_stream").at("first_token_at_ms").as_int() > 0);
        std::printf("[PASS] GET /v1/streams EOS-first token timestamps\n");
    }

    // Unmeasured durations are null in telemetry and skipped by latency histograms.
    {
        HttpServerConfig mcfg;
        mcfg.host = "127.0.0.1";
        mcfg.port = 0;
        mcfg.model_id = "m";
        mcfg.enable_stream_telemetry = true;
        auto failed_gen = [](const GenerationRequest&, const TokenEmitFn&, GenerationStats& st) {
            st.error = "simulated failure";
            st.finish_reason = "error";
        };
        HttpServer srv_metrics(mcfg, tok, failed_gen);
        const int metrics_port = srv_metrics.start(&err);
        CHECK(metrics_port > 0);
        const std::string body = "{\"model\":\"m\",\"prompt\":\"Hi\",\"max_tokens\":4}";
        const std::string post =
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
            "Content-Type: application/json\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body;
        (void)raw_http_call(metrics_port, post);
        const std::string metrics = raw_http_call(
            metrics_port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
        srv_metrics.stop();
        CHECK(metrics.find("spark_cu_requests_total 1") != std::string::npos);
        CHECK(metrics.find("spark_cu_request_prefill_time_seconds_count") != std::string::npos);
        CHECK(metrics.find("spark_cu_request_prefill_time_seconds_count{model_name=\"m\"} 0") != std::string::npos);
        CHECK(metrics.find("vllm:request_decode_time_seconds_count{model_name=\"m\"} 0") != std::string::npos);
        std::printf("[PASS] unmeasured durations skipped by metrics histograms\n");
    }

    // Retention is enforced on reads, and retained model metadata is bounded.
    {
        HttpServerConfig rcfg;
        rcfg.host = "127.0.0.1";
        rcfg.port = 0;
        rcfg.model_id = "m";
        rcfg.enable_stream_telemetry = true;
        rcfg.max_stream_records = 2;
        rcfg.stream_retention_ms = 10;
        auto retention_gen = [&](const GenerationRequest& req,
                                 const TokenEmitFn& emit_token,
                                 GenerationStats& st) {
            st.prompt_tokens = static_cast<int32_t>(req.prompt_ids.size());
            st.completion_tokens = 1;
            st.prefill_ms = 1.0;
            st.decode_ms = 1.0;
            st.finish_reason = "stop";
            const auto ids = tok.encode("OK");
            if (!ids.empty()) emit_token(ids[0]);
        };
        HttpServer srv_retention(rcfg, tok, retention_gen);
        const int retention_port = srv_retention.start(&err);
        CHECK(retention_port > 0);
        const std::string long_model = std::string(255, 'x') + "\xC3\xA9" + std::string(44, 'y');
        const std::string body =
            "{\"model\":\"" + long_model + "\",\"prompt\":\"Hi\",\"max_tokens\":4}";
        const std::string post =
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
            "Content-Type: application/json\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body;
        (void)raw_http_call(retention_port, post);
        auto initial = json::parse(http_body(raw_http_call(
            retention_port, "GET /v1/streams HTTP/1.1\r\nHost: localhost\r\n\r\n")));
        CHECK(initial.at("last_stream").at("model").as_string() == std::string(255, 'x'));
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        auto expired = json::parse(http_body(raw_http_call(
            retention_port, "GET /v1/streams HTTP/1.1\r\nHost: localhost\r\n\r\n")));
        srv_retention.stop();
        CHECK(expired.at("last_stream").is_null());
        std::printf("[PASS] GET /v1/streams retention and metadata bounds\n");
    }

    // A non-loopback peer cannot enumerate telemetry even when the server binds
    // to all interfaces and the feature flag is enabled.
    {
        HttpServerConfig rcfg;
        rcfg.host = "0.0.0.0";
        rcfg.port = 0;
        rcfg.model_id = "m";
        rcfg.enable_stream_telemetry = true;
        auto noop_gen = [](const GenerationRequest&, const TokenEmitFn&, GenerationStats&) {};
        HttpServer srv_remote(rcfg, tok, noop_gen);
        const int remote_port = srv_remote.start(&err);
        CHECK(remote_port > 0);
        const std::string peer = non_loopback_ipv4();
        std::string remote_response;
        if (!peer.empty()) {
            remote_response = raw_http_call(
                remote_port, "GET /v1/streams HTTP/1.1\r\nHost: localhost\r\n\r\n", peer);
        }
        srv_remote.stop();
        if (!peer.empty()) {
            CHECK(!remote_response.empty());
            CHECK(remote_response.find("404 Not Found") != std::string::npos);
        }
        std::printf("[PASS] GET /v1/streams non-loopback rejection%s\n",
                    peer.empty() ? " (skipped: no non-loopback IPv4)" : "");
    }

    // Browser-facing requests cannot use DNS rebinding, cross-site fetch, or
    // CORS to read the local telemetry endpoint.
    {
        HttpServerConfig bcfg;
        bcfg.host = "127.0.0.1";
        bcfg.port = 0;
        bcfg.model_id = "m";
        bcfg.enable_stream_telemetry = true;
        auto noop_gen = [](const GenerationRequest&, const TokenEmitFn&, GenerationStats&) {};
        HttpServer srv_browser(bcfg, tok, noop_gen);
        const int browser_port = srv_browser.start(&err);
        CHECK(browser_port > 0);
        auto get_streams = [&](const std::string& headers) {
            return raw_http_call(browser_port, "GET /v1/streams HTTP/1.1\r\n" + headers + "\r\n");
        };
        const std::string normal = get_streams("Host: localhost\r\n");
        const std::string bad_host = get_streams("Host: attacker.example\r\n");
        const std::string bad_fetch = get_streams(
            "Host: localhost\r\nSec-Fetch-Site: cross-site\r\n");
        const std::string bad_origin = get_streams(
            "Host: localhost\r\nOrigin: http://attacker.example\r\n");
        const std::string same_origin = get_streams(
            "Host: localhost\r\nOrigin: http://localhost\r\nSec-Fetch-Site: same-origin\r\n");
        const std::string preflight = raw_http_call(
            browser_port,
            "OPTIONS /v1/streams HTTP/1.1\r\nHost: localhost\r\n"
            "Origin: http://attacker.example\r\nAccess-Control-Request-Method: GET\r\n\r\n");
        srv_browser.stop();
        CHECK(normal.find("200 OK") != std::string::npos);
        CHECK(normal.find("Access-Control-Allow-Origin") == std::string::npos);
        CHECK(same_origin.find("200 OK") != std::string::npos);
        for (const auto* response : {&bad_host, &bad_fetch, &bad_origin, &preflight}) {
            CHECK(response->find("404 Not Found") != std::string::npos);
            CHECK(response->find("Access-Control-Allow-Origin") == std::string::npos);
        }
        std::printf("[PASS] GET /v1/streams browser-boundary hardening\n");
    }

    // Thinking-OFF phantom [TOOL_CALLS] fix: ban_tool_calls plumbing on OpenAI & Anthropic endpoints.
    {
        HttpServerConfig bcfg;
        bcfg.host = "127.0.0.1";
        bcfg.port = 0;
        bcfg.model_id = "m";
        std::atomic<int> last_ban_flag{-1};
        std::mutex names_mu;
        std::string last_names; // comma-joined SamplingParams::tool_names, "-" when unset
        auto capture_gen = [&](const GenerationRequest& req,
                               const TokenEmitFn& emit_token,
                               GenerationStats& st) {
            last_ban_flag.store(req.sampling.ban_tool_calls ? 1 : 0);
            {
                std::lock_guard<std::mutex> lk(names_mu);
                last_names = req.sampling.tool_names ? "" : "-";
                if (req.sampling.tool_names) {
                    for (const auto& n : *req.sampling.tool_names) last_names += n + ",";
                }
            }
            st.prompt_tokens = static_cast<int32_t>(req.prompt_ids.size());
            st.completion_tokens = 1;
            st.prefill_ms = 1.0;
            st.decode_ms = 1.0;
            st.finish_reason = "stop";
            const auto ids = tok.encode("OK");
            if (!ids.empty()) emit_token(ids[0]);
        };
        HttpServer srv_ban(bcfg, tok, capture_gen);
        const int ban_port = srv_ban.start(&err);
        CHECK(ban_port > 0);

        auto post_ban = [&](const std::string& path, const std::string& body) {
            return raw_http_call(
                ban_port,
                "POST " + path + " HTTP/1.1\r\nHost: localhost\r\n"
                "Content-Type: application/json\r\nContent-Length: " +
                std::to_string(body.size()) + "\r\n\r\n" + body);
        };

        // OpenAI /v1/chat/completions: no tools -> ban_tool_calls == true
        last_ban_flag.store(-1);
        auto r = post_ban("/v1/chat/completions",
                          "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}");
        CHECK(r.find("200 OK") != std::string::npos);
        CHECK(last_ban_flag.load() == 1);

        // OpenAI /v1/chat/completions: tools provided + tool_choice=="none" -> ban_tool_calls == true
        last_ban_flag.store(-1);
        r = post_ban("/v1/chat/completions",
                     "{\"model\":\"m\",\"tool_choice\":\"none\","
                     "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\"}}}],"
                     "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}");
        CHECK(r.find("200 OK") != std::string::npos);
        CHECK(last_ban_flag.load() == 1);

        // OpenAI /v1/chat/completions: tools provided -> ban_tool_calls == false
        last_ban_flag.store(-1);
        r = post_ban("/v1/chat/completions",
                     "{\"model\":\"m\","
                     "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\"}}}],"
                     "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}");
        CHECK(r.find("200 OK") != std::string::npos);
        CHECK(last_ban_flag.load() == 0);

        // Anthropic /v1/messages: no tools -> ban_tool_calls == true
        last_ban_flag.store(-1);
        r = post_ban("/v1/messages",
                     "{\"model\":\"m\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}");
        CHECK(r.find("200 OK") != std::string::npos);
        CHECK(last_ban_flag.load() == 1);

        // Anthropic /v1/messages: tools provided + tool_choice={"type":"none"} -> ban_tool_calls == true
        last_ban_flag.store(-1);
        r = post_ban("/v1/messages",
                     "{\"model\":\"m\",\"max_tokens\":16,\"tool_choice\":{\"type\":\"none\"},"
                     "\"tools\":[{\"name\":\"f\",\"input_schema\":{\"type\":\"object\"}}],"
                     "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}");
        CHECK(r.find("200 OK") != std::string::npos);
        CHECK(last_ban_flag.load() == 1);

        // Anthropic /v1/messages: tools provided -> ban_tool_calls == false
        last_ban_flag.store(-1);
        r = post_ban("/v1/messages",
                     "{\"model\":\"m\",\"max_tokens\":16,"
                     "\"tools\":[{\"name\":\"f\",\"input_schema\":{\"type\":\"object\"}}],"
                     "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}");
        CHECK(r.find("200 OK") != std::string::npos);
        CHECK(last_ban_flag.load() == 0);

        std::printf("[PASS] SamplingParams::ban_tool_calls plumbing (OpenAI + Anthropic)\n");

        // #83: declared tool names reach the decoder (all tools, only the named one, or none).
        auto names_for = [&](const std::string& path, const std::string& body) {
            const auto resp = post_ban(path, body);
            std::lock_guard<std::mutex> lk(names_mu);
            return resp.find("200 OK") != std::string::npos ? last_names : std::string("HTTP error");
        };
        const std::string msgs = "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
        const std::string oa_tools =
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"a\",\"parameters\":{\"type\":\"object\"}}},"
            "{\"type\":\"function\",\"function\":{\"name\":\"b\",\"parameters\":{\"type\":\"object\"}}}],";
        const std::string an_tools =
            "\"tools\":[{\"name\":\"a\",\"input_schema\":{\"type\":\"object\"}},"
            "{\"name\":\"b\",\"input_schema\":{\"type\":\"object\"}}],";
        const std::string oa = "/v1/chat/completions", an = "/v1/messages";
        CHECK(names_for(oa, "{\"model\":\"m\"," + oa_tools + msgs) == "a,b,");
        CHECK(names_for(oa, "{\"model\":\"m\",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"b\"}},"
                            + oa_tools + msgs) == "b,");
        CHECK(names_for(oa, "{\"model\":\"m\",\"tool_choice\":\"none\"," + oa_tools + msgs) == "-");
        CHECK(names_for(oa, "{\"model\":\"m\"," + msgs) == "-");
        CHECK(names_for(an, "{\"model\":\"m\",\"max_tokens\":16," + an_tools + msgs) == "a,b,");
        CHECK(names_for(an, "{\"model\":\"m\",\"max_tokens\":16,\"tool_choice\":{\"type\":\"tool\",\"name\":\"b\"},"
                            + an_tools + msgs) == "b,");

        srv_ban.stop();
        std::printf("[PASS] SamplingParams::tool_names plumbing (OpenAI + Anthropic)\n");
    }

    // Issue #67: Optional API key authentication (Authorization: Bearer & x-api-key).
    {
        auto ok_gen = [&](const GenerationRequest& req,
                          const TokenEmitFn& emit_token,
                          GenerationStats& st) {
            st.prompt_tokens = static_cast<int32_t>(req.prompt_ids.size());
            st.completion_tokens = 1;
            st.prefill_ms = 1.0;
            st.decode_ms = 1.0;
            st.finish_reason = "stop";
            const auto ids = tok.encode("OK");
            if (!ids.empty()) emit_token(ids[0]);
        };

        // 1. Auth disabled (default empty api_key): protected endpoints allow unauthenticated requests.
        {
            HttpServerConfig acfg;
            acfg.host = "127.0.0.1";
            acfg.port = 0;
            acfg.model_id = "m";
            acfg.api_key = "";
            HttpServer srv_open(acfg, tok, ok_gen);
            const int open_port = srv_open.start(&err);
            CHECK(open_port > 0);
            auto r_models = raw_http_call(open_port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
            CHECK(r_models.find("200 OK") != std::string::npos);
            const std::string tbody = "{\"prompt\":\"hello\"}";
            auto r_tok = raw_http_call(
                open_port,
                "POST /tokenize HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                "Content-Length: " + std::to_string(tbody.size()) + "\r\n\r\n" + tbody);
            CHECK(r_tok.find("200 OK") != std::string::npos);
            srv_open.stop();
        }

        // 2. Auth enabled: enforce 401 on /v1/*, /tokenize, /v1/tokenize; exempt OPTIONS, /health, /metrics.
        {
            HttpServerConfig acfg;
            acfg.host = "127.0.0.1";
            acfg.port = 0;
            acfg.model_id = "m";
            acfg.api_key = "sk-spark-secret-key-42";
            HttpServer srv_auth(acfg, tok, ok_gen);
            const int auth_port = srv_auth.start(&err);
            CHECK(auth_port > 0);

            auto send_req = [&](const std::string& method, const std::string& path,
                                const std::string& extra_hdrs, const std::string& body = "") {
                std::string raw = method + " " + path + " HTTP/1.1\r\nHost: localhost\r\n" + extra_hdrs;
                if (!body.empty()) {
                    raw += "Content-Type: application/json\r\nContent-Length: " +
                           std::to_string(body.size()) + "\r\n";
                }
                raw += "\r\n" + body;
                return raw_http_call(auth_port, raw);
            };

            // Exempt endpoints work without credentials
            CHECK(send_req("GET", "/health", "").find("200 OK") != std::string::npos);
            CHECK(send_req("GET", "/metrics", "").find("200 OK") != std::string::npos);
            CHECK(send_req("OPTIONS", "/v1/chat/completions", "").find("204 No Content") != std::string::npos);

            const std::string chat_body =
                "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
            const std::string msg_body =
                "{\"model\":\"m\",\"max_tokens\":16,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
            const std::string tok_body = "{\"prompt\":\"hello\"}";

            // Missing key -> 401 with WWW-Authenticate: Bearer + OpenAI error JSON on OpenAI/tokenize routes
            for (const auto& resp : {
                     send_req("GET", "/v1/models", ""),
                     send_req("POST", "/v1/chat/completions", "", chat_body),
                     send_req("POST", "/tokenize", "", tok_body),
                     send_req("POST", "/v1/tokenize", "", tok_body),
                 }) {
                CHECK(resp.find("401 Unauthorized") != std::string::npos);
                CHECK(resp.find("WWW-Authenticate: Bearer") != std::string::npos);
                auto j = json::parse(http_body(resp));
                CHECK(j.at("error").at("type").as_string() == "authentication_error");
                CHECK(j.at("error").at("code").as_string() == "invalid_api_key");
            }

            // Missing & invalid key on /v1/messages -> 401 with WWW-Authenticate: Bearer + Anthropic error JSON
            for (const auto& resp : {
                     send_req("POST", "/v1/messages", "", msg_body),
                     send_req("POST", "/v1/messages", "x-api-key: wrong-key\r\n", msg_body),
                     send_req("POST", "/v1/messages", "Authorization: Bearer sk-spark-secret-key-4\r\n", msg_body),
                     send_req("POST", "/v1/messages", "Authorization: Bearersk-spark-secret-key-42\r\n", msg_body),
                 }) {
                CHECK(resp.find("401 Unauthorized") != std::string::npos);
                CHECK(resp.find("WWW-Authenticate: Bearer") != std::string::npos);
                auto j = json::parse(http_body(resp));
                CHECK(j.at("type").as_string() == "error");
                CHECK(j.at("error").at("type").as_string() == "authentication_error");
            }

            // Valid Bearer (exact, lowercase, uppercase) -> 200 OK
            CHECK(send_req("GET", "/v1/models", "Authorization: Bearer sk-spark-secret-key-42\r\n").find("200 OK") != std::string::npos);
            CHECK(send_req("POST", "/v1/chat/completions", "Authorization: bearer sk-spark-secret-key-42\r\n", chat_body).find("200 OK") != std::string::npos);
            CHECK(send_req("POST", "/v1/tokenize", "Authorization: BEARER  sk-spark-secret-key-42\r\n", tok_body).find("200 OK") != std::string::npos);

            // Valid x-api-key -> 200 OK
            CHECK(send_req("POST", "/v1/messages", "x-api-key: sk-spark-secret-key-42\r\n", msg_body).find("200 OK") != std::string::npos);
            CHECK(send_req("POST", "/tokenize", "X-API-Key: sk-spark-secret-key-42\r\n", tok_body).find("200 OK") != std::string::npos);

            srv_auth.stop();
        }
        std::printf("[PASS] Issue #67: optional API key auth (disabled, Bearer, x-api-key, 401 OpenAI/Anthropic, exemptions)\n");
    }

    // 36. Every streaming SSE `data: {...}` frame on /v1/chat/completions (including final finish_reason + usage)
    //     must be strictly valid JSON!
    {
        auto sse_gen = [&](const GenerationRequest& req, const TokenEmitFn& emit_token, GenerationStats& st) {
            st.prompt_tokens = static_cast<int32_t>(req.prompt_ids.size());
            for (int32_t id : tok.encode("Hello world")) {
                ++st.completion_tokens;
                if (!emit_token(id)) break;
            }
            emit_token(tok.special().eos);
            st.finish_reason = "stop";
        };
        HttpServerConfig scfg = cfg;
        scfg.port = 0;
        HttpServer srv_sse(scfg, tok, sse_gen);
        int p_sse = srv_sse.start(&err);
        CHECK(p_sse > 0);
        const std::string body =
            "{\"model\":\"m\",\"stream\":true,\"stream_options\":{\"include_usage\":true},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
        std::string raw = raw_http_call(
            p_sse,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            "Content-Type: application/json\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body);
        CHECK(raw.find("200 OK") != std::string::npos);
        std::string sse = http_body(raw);
        int parsed_frames = 0;
        bool saw_finish = false;
        bool saw_usage = false;
        bool saw_done = false;
        size_t pos = 0;
        while (pos < sse.size()) {
            size_t nl = sse.find('\n', pos);
            std::string line = (nl == std::string::npos) ? sse.substr(pos) : sse.substr(pos, nl - pos);
            pos = (nl == std::string::npos) ? sse.size() : nl + 1;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.rfind("data: ", 0) != 0) continue;
            std::string payload = line.substr(6);
            if (payload == "[DONE]") { saw_done = true; continue; }
            auto j = json::parse(payload);
            ++parsed_frames;
            if (j.has("choices") && !j.at("choices").as_array().empty()) {
                const auto& c0 = j.at("choices").as_array()[0];
                if (c0.has("finish_reason") && !c0.at("finish_reason").is_null()) {
                    CHECK(c0.at("finish_reason").as_string() == "stop");
                    saw_finish = true;
                }
            }
            if (j.has("usage") && !j.at("usage").is_null()) saw_usage = true;
        }
        CHECK(parsed_frames >= 3 && saw_finish && saw_usage && saw_done);
        srv_sse.stop();
        std::printf("[PASS] Streaming /v1/chat/completions SSE frame JSON integrity (%d frames)\n", parsed_frames);
    }

    // Anthropic usage: input_tokens leaves out cached tokens; OpenAI's prompt_tokens keeps them.
    {
        std::atomic<int32_t> cached{0};
        std::atomic<int32_t> prompt{0};
        auto cached_gen = [&](const GenerationRequest& req,
                              const TokenEmitFn& emit_token,
                              GenerationStats& st) {
            st.prompt_tokens = static_cast<int32_t>(req.prompt_ids.size());
            st.cached_prefix_tokens = cached.load() < 0 ? st.prompt_tokens : cached.load();
            prompt.store(st.prompt_tokens);
            std::vector<int32_t> ids;
            tok.encode_into("Hi", ids);
            ids.push_back(tok.special().eos);
            for (int32_t id : ids) {
                ++st.completion_tokens;
                if (!emit_token(id)) break;
            }
            st.finish_reason = "stop";
        };
        HttpServer srv_usage(cfg, tok, cached_gen);
        const int usage_port = srv_usage.start(&err);
        CHECK(usage_port > 0);
        auto post = [&](const std::string& path, const std::string& extra) {
            const std::string body = "{\"model\":\"m\",\"max_tokens\":16," + extra +
                "\"messages\":[{\"role\":\"user\",\"content\":\"Hello there\"}]}";
            return raw_http_call(usage_port, "POST " + path + " HTTP/1.1\r\nHost: localhost\r\n"
                "Content-Type: application/json\r\nContent-Length: " +
                std::to_string(body.size()) + "\r\n\r\n" + body);
        };
        // Nothing cached, part of the prompt, all of it (-1), and more than the prompt.
        for (const int32_t reused : {0, 2, -1, 1000000}) {
            cached.store(reused);
            auto j = json::parse(http_body(post("/v1/messages", "")));
            const int64_t total = prompt.load();
            CHECK(total > 2);
            const int64_t hit = reused < 0 ? total : std::min<int64_t>(reused, total);
            CHECK(j.at("usage").at("input_tokens").as_int() == total - hit);
            CHECK(j.at("usage").at("cache_read_input_tokens").as_int() == hit);
            CHECK(j.at("usage").at("output_tokens").as_int() > 0);

            const std::string sse = post("/v1/messages", "\"stream\":true,");
            const size_t ev = sse.find("event: message_delta\n");
            CHECK(ev != std::string::npos);
            const size_t data = sse.find("data: ", ev) + 6;
            j = json::parse(sse.substr(data, sse.find('\n', data) - data));
            CHECK(j.at("usage").at("input_tokens").as_int() == total - hit);
            CHECK(j.at("usage").at("cache_read_input_tokens").as_int() == hit);
            CHECK(j.at("usage").at("output_tokens").as_int() > 0);

            j = json::parse(http_body(post("/v1/chat/completions", "")));
            CHECK(j.at("usage").at("prompt_tokens").as_int() == prompt.load());
        }
        srv_usage.stop();
        std::printf("[PASS] Anthropic usage leaves cached tokens out of input_tokens\n");
    }

    std::printf("ALL HTTP/SSE SERVER TESTS PASSED!\n");
    return 0;
}
