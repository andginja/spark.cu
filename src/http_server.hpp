#pragma once

#include "tekken.hpp"
#include "tool_name_guard.hpp"
#include "json_guard.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace chonk {

struct SamplingParams {
    // Mistral 5 Nano chat defaults; 49152 leaves headroom above the 32768 max
    // Think-Guard budget under the 0.75*max_tokens cap.
    float temperature = 1.0f;
    float top_p       = 1.0f;
    float min_p       = 0.005f;
    int32_t top_k     = 0;
    int32_t max_tokens = 49152;
    int64_t seed      = -1;
    bool ignore_eos   = false;
    std::vector<std::string> stop;
    // V2 Think-Guard controls:
    //   thinking_budget == -1 => derive from reasoning_effort (or default)
    //   thinking_budget ==  0 => disable thinking
    //   thinking_budget >   0 => explicit thinking token budget
    int32_t thinking_budget = -1;
    // Raw client reasoning effort ("minimal", "low", "medium", "high", "xhigh", "max", "none", "").
    std::string reasoning_effort;
    // Ban [TOOL_CALLS] control token when no tools are provided or tool_choice == "none".
    bool ban_tool_calls = false;
    // Declared tool names; decode keeps the [TOOL_CALLS]..[ARGS] span on one of them (null = off).
    ToolNameList tool_names;
    // JSON schemas for tool arguments and `response_format` (null = nothing to enforce).
    std::shared_ptr<const JsonConstraints> json_constraints;
};

struct GenerationRequest {
    std::string request_id;
    std::string model;
    std::vector<ChatMessage> messages;
    ChatFormatOptions format_opts;
    SamplingParams sampling;
    bool stream = false;
    bool include_usage = true;
    bool enable_think_guard = true;
    // Pre-tokenized prompt (populated by HttpServer before context-length check & dispatch).
    std::vector<int32_t> prompt_ids;
    std::vector<FormattedImageSpan> image_spans;
    std::vector<ImageAttachment> images;
};

struct GenerationStats {
    int32_t prompt_tokens        = 0;
    int32_t completion_tokens    = 0;
    int32_t mtp_proposed         = 0;
    int32_t mtp_accepted         = 0;
    // Wall-clock timings measured by HttpServer/scheduler (ms).
    // -1.0 means "not measured"; >= 0.0 is an observation (including 0.0), so
    // Prometheus histograms and telemetry can distinguish measured-zero from
    // unmeasured values. ttft_ms: dispatch start -> first emitted token
    // (queue + prefill included). e2e_ms: dispatch start -> dispatch return.
    // queue_ms: scheduler enqueue -> admission (scheduler only).
    double prefill_ms            = -1.0;
    double decode_ms             = -1.0;
    double ttft_ms              = -1.0;
    double e2e_ms               = -1.0;
    double queue_ms             = -1.0;
    std::string finish_reason    = "stop"; // "stop", "length", "tool_calls", "error"
    std::string error;                     // non-empty => generation failed before/while producing tokens
    bool client_error            = false;  // true => error is malformed client input (HTTP 400)
    int32_t cached_prefix_tokens = 0;
    bool think_guard_closed      = false;
    bool rep_guard_stopped       = false;
    bool cancelled               = false;
    // Tool calls whose name did not match a declared tool and were returned as text.
    int32_t tool_calls_rejected = 0;
};

// Callback invoked by engine for each generated token ID.
// Return false to signal early stop (e.g., client disconnected or stop sequence hit).
using TokenEmitFn = std::function<bool(int32_t token_id)>;

// Non-blocking liveness probe (returns false when the client TCP connection has closed or server is stopping).
using ClientAliveFn = std::function<bool()>;

// Inference engine generation callback.
using GenerateFn = std::function<void(const GenerationRequest& req,
                                      const TokenEmitFn& emit_token,
                                      GenerationStats& stats)>;

// Teacher-forced prompt logprob result for `/v1/completions` (`echo=true, logprobs=1` / `prompt_logprobs`).
struct PromptLogprobsResult {
    bool ok = false;
    std::string error;
    // Length == prompt_ids.size(); index 0 is NaN (no conditioning token), index i is log P(tok[i] | tok[0..i-1]).
    std::vector<float> prompt_logprobs;
    int32_t first_token = -1;
    float first_token_logprob = 0.0f;
    double prefill_ms = -1.0; // -1 means the backend did not measure prefill time
};

using PromptLogprobsFn = std::function<bool(const std::vector<int32_t>& prompt_ids,
                                            PromptLogprobsResult& out)>;

// Keep the time and computed-token sums on exactly the same set of timed prefills.
struct TokenCounters {
    uint64_t total_prompt_tokens = 0;
    uint64_t total_cached_prefix_tokens = 0;
    uint64_t total_completion_tokens = 0;
    uint64_t timed_prefills = 0;
    uint64_t computed_prefill_tokens = 0;
    double total_prefill_ms = 0.0;

    double record_prefill(int32_t prompt, int32_t cached, double ms);
};

// Scheduler engine telemetry, independent of HTTP handler counts (see /metrics).
struct SchedulerTelemetry {
    uint64_t active_slots = 0;
    uint64_t prefilling_slots = 0;
    uint64_t waiting_requests = 0;
    uint64_t total_admitted = 0;
    uint64_t total_completed = 0;
    uint64_t total_cancelled = 0;
    uint64_t total_failed = 0;
    uint64_t total_batch_steps = 0;
    uint64_t max_concurrent_batch_observed = 0;
    uint64_t total_think_guard_closes = 0;
    uint64_t total_rep_guard_stops = 0;
};

// Prometheus-style cumulative histogram (upper-inclusive buckets, plus +Inf).
struct MetricHistogram {
    std::vector<double> buckets;
    std::vector<uint64_t> counts; // counts[i] = observations <= buckets[i]
    uint64_t total = 0;
    double sum = 0.0;
    void observe(double v) {
        if (!std::isfinite(v)) return; // a NaN/Inf would permanently poison _sum
        if (v < 0.0) v = 0.0;
        for (size_t i = 0; i < buckets.size(); ++i) {
            if (v <= buckets[i]) ++counts[i];
        }
        ++total;
        sum += v;
    }
    void reset(const std::vector<double>& b) {
        buckets = b;
        counts.assign(b.size(), 0);
        total = 0;
        sum = 0.0;
    }
};

// Abstract scheduler interface implemented by ContinuousBatchScheduler (scheduler.hpp).
// Allows HttpServer to dispatch concurrently without a hard link dependency on scheduler.cpp.
class IRequestScheduler {
public:
    virtual ~IRequestScheduler() = default;
    virtual void submit_and_stream_request(const GenerationRequest& req,
                                           const TokenEmitFn& emit_token,
                                           GenerationStats& stats_out) = 0;
    virtual void submit_and_stream_request(const GenerationRequest& req,
                                           const TokenEmitFn& emit_token,
                                           GenerationStats& stats_out,
                                           const ClientAliveFn& is_client_alive) {
        (void)is_client_alive;
        submit_and_stream_request(req, emit_token, stats_out);
    }
    virtual uint64_t waiting_count() const = 0;
    // Schedulers with live counters replace the completed-request fallback.
    virtual void snapshot_tokens(TokenCounters&) const {}
    virtual SchedulerTelemetry telemetry() const { return {}; }
    virtual bool compute_prompt_logprobs(const std::vector<int32_t>& prompt_ids,
                                         PromptLogprobsResult& out) {
        (void)prompt_ids;
        out.ok = false;
        out.error = "Prompt logprobs not supported by this backend";
        return false;
    }
    virtual bool compute_prompt_logprobs(const std::vector<int32_t>& prompt_ids,
                                         PromptLogprobsResult& out,
                                         const ClientAliveFn& is_client_alive) {
        (void)is_client_alive;
        return compute_prompt_logprobs(prompt_ids, out);
    }
};

struct HttpServerConfig {
    std::string host = "0.0.0.0";
    int port = 8000;
    std::string model_id = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
    bool metrics_model_label = false; // model_name label on the bare vllm:* series
    std::string metrics_namespace = "spark_cu"; // Prometheus prefix for spark_* metrics (see /metrics)
    int32_t max_model_len = 1048576;
    // Serialize calls into GenerateFn with a mutex (safe for single-stream GPU engine).
    // Ignored (non-blocking concurrent) when a ContinuousBatchScheduler is attached.
    bool serialize_generation = true;
    // Opt-in, loopback-only per-request telemetry at GET /v1/streams.
    bool enable_stream_telemetry = false;
    size_t max_stream_records = 128;
    int64_t stream_retention_ms = 300000;
    // Max incoming HTTP request body size (default 32 MiB to accommodate 1M token-ID completion prompts).
    size_t max_body_bytes = 32u * 1024u * 1024u;
    // V12: Canonicalize tool schemas & tool-call argument JSON keys for higher prefix-cache hit rates.
    bool canonical_tools = false;
    // Per-recv socket read timeout for request headers/body (0 = no timeout).
    int read_timeout_ms = 30000;
    // Optional API key for Authorization: Bearer / x-api-key authentication (empty = disabled).
    std::string api_key;
};

struct HttpRequest {
    std::string method;
    std::string path;
    std::string query;
    std::unordered_map<std::string, std::string> headers; // lowercased keys
    std::string body;
};

// V12 runtime controls for `--canonical-tools` and `X-Spark-Prefix-Match-Tokens` probing.
void set_canonical_tools_enabled(bool enabled);
bool get_canonical_tools_enabled();
void set_prefix_match_probe_fn(std::function<int32_t(const std::vector<int32_t>&)> fn);

struct KvPoolMetrics {
    int64_t kv_pool_used_tokens = 0;
    int64_t kv_pool_total_tokens = 0;
    int64_t prefix_cache_entries = 0;
};

using KvMetricsFn = std::function<KvPoolMetrics()>;

struct MetricsSnapshot : TokenCounters {
    uint64_t active_requests = 0;
    uint64_t waiting_requests = 0;
    uint64_t total_requests = 0;
    uint64_t request_success_total = 0; // completed without error (finish_reason != "error")
    uint64_t total_mtp_proposed = 0;
    uint64_t total_mtp_accepted = 0;
    double total_prefill_seconds = 0.0;
    double total_decode_seconds = 0.0;
    double last_decode_tok_s = 0.0;
    double last_prefill_tok_s = 0.0;
    double avg_decode_tok_s = 0.0;
    double avg_prefill_tok_s = 0.0; // uncached prompt tokens / prefill time
    double mtp_acceptance_rate = 0.0;
    double uptime_seconds = 0.0;
    int64_t kv_pool_used_tokens = 0;
    int64_t kv_pool_total_tokens = 0;
    int64_t prefix_cache_entries = 0;
    // Scheduler engine truth (empty when no scheduler is attached).
    SchedulerTelemetry scheduler;
    std::map<std::string, uint64_t> finish_reason_counts;
    MetricHistogram ttft_seconds;
    MetricHistogram e2e_seconds;
    MetricHistogram queue_seconds;
    MetricHistogram prefill_seconds;
    MetricHistogram decode_seconds;
    MetricHistogram request_prompt_tokens;
    MetricHistogram request_generation_tokens;
};

// Prompt-free telemetry for one generation request. Negative durations and
// rates mean the engine has not measured them yet.
struct StreamSnapshot {
    std::string id;
    std::string model;
    std::string state = "prefill";
    std::string finish_reason;
    bool active = false;
    bool streaming = false;
    int32_t prompt_tokens = 0;
    int32_t cached_tokens = 0;
    int32_t generated_tokens = 0;
    int32_t max_tokens = 0;
    double ttft_ms = -1.0;
    double decode_tok_s = -1.0;
    double prefill_ms = -1.0;
    double decode_ms = -1.0;
    double queue_ms = -1.0;
    double e2e_ms = -1.0;
    int64_t started_at_ms = 0;
    int64_t first_token_at_ms = 0;
    int64_t finished_at_ms = 0;
};

// Zero-dependency POSIX HTTP/1.1 + SSE server for OpenAI & Anthropic APIs.
class HttpServer {
public:
    HttpServer(const HttpServerConfig& cfg,
               const TekkenTokenizer& tokenizer,
               GenerateFn generate_fn);

    // Construct an HttpServer backed directly by a ContinuousBatchScheduler (or any IRequestScheduler):
    // concurrent non-blocking HTTP/SSE clients, no single-request lock!
    HttpServer(const HttpServerConfig& cfg,
               const TekkenTokenizer& tokenizer,
               IRequestScheduler& scheduler);

    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;

    // Optionally attach/detach an IRequestScheduler (e.g. ContinuousBatchScheduler) after construction.
    void set_scheduler(IRequestScheduler* scheduler) { scheduler_ = scheduler; }

    // Optionally attach thread-safe KV pool / prefix cache telemetry for /metrics.
    void set_kv_metrics_fn(KvMetricsFn fn) { kv_metrics_fn_ = std::move(fn); }

    // Optionally attach teacher-forced prompt logprobs callback (used when no scheduler is attached).
    void set_prompt_logprobs_fn(PromptLogprobsFn fn) { prompt_logprobs_fn_ = std::move(fn); }

    // Bind & start background accept thread. Returns bound port (>0) or -1 on error.
    // Supports cfg.port == 0 for OS-assigned ephemeral port.
    int start(std::string* err = nullptr);

    // Block in current thread until stop() is called (after start()).
    void wait();

    // Stop accepting new connections and wait for in-flight handler threads.
    void stop();

    int bound_port() const { return bound_port_; }
    bool is_running() const { return running_.load(); }

    bool is_authorized(const HttpRequest& req) const;

    MetricsSnapshot metrics_snapshot() const;

private:
    void accept_loop();
    void handle_client(int client_fd);

    void handle_health(int fd);
    void handle_models(int fd);
    void handle_metrics(int fd, bool want_json);
    void handle_tokenize(int fd, const std::string& body);
    void handle_completions(int fd, const std::string& body);
    void handle_chat_completions(int fd, const std::string& body);
    void handle_anthropic_messages(int fd, const std::string& body);

    class StreamFinalizer {
    public:
        StreamFinalizer() = default;
        StreamFinalizer(HttpServer* server, std::string id, GenerationStats& stats)
            : server_(server), id_(std::move(id)), stats_(&stats) {}
        StreamFinalizer(StreamFinalizer&& other) noexcept
            : server_(other.server_), id_(std::move(other.id_)), stats_(other.stats_) {
            other.server_ = nullptr;
            other.stats_ = nullptr;
        }
        const std::string& id() const { return id_; }
        StreamFinalizer(const StreamFinalizer&) = delete;
        StreamFinalizer& operator=(const StreamFinalizer&) = delete;
        StreamFinalizer& operator=(StreamFinalizer&&) = delete;
        ~StreamFinalizer();

    private:
        HttpServer* server_ = nullptr;
        std::string id_;
        GenerationStats* stats_ = nullptr;
    };

    void dispatch_generation(int fd,
                             const GenerationRequest& req,
                             const TokenEmitFn& emit_token,
                             GenerationStats& stats,
                             StreamFinalizer& stream_finalizer);

    bool dispatch_prompt_logprobs(int fd,
                                  const std::vector<int32_t>& prompt_ids,
                                  PromptLogprobsResult& out);

    void init_histograms();
    void record_metrics(const GenerationStats& st, const std::string& request_id = "");

    // Per-request telemetry is separate from aggregate metrics and never retains
    // prompt text or message contents.
    void handle_streams(int fd, const std::unordered_map<std::string, std::string>& headers);
    bool stream_request_allowed(const std::unordered_map<std::string, std::string>& headers) const;
    std::string begin_stream(const GenerationRequest& req);
    bool record_stream_token(const std::string& id, bool only_if_empty = false);
    void finish_stream(const std::string& id, const GenerationStats& stats);
    void begin_stream_delivery(const std::string& id);
    struct StreamTelemetrySnapshot {
        std::vector<StreamSnapshot> streams;
        bool has_last = false;
        StreamSnapshot last;
    };
    StreamTelemetrySnapshot stream_snapshot();
    void prune_streams_locked(bool make_room = false);
    struct StreamTelemetry {
        StreamSnapshot snapshot;
        std::chrono::steady_clock::time_point started;
        std::chrono::steady_clock::time_point first_token;
        bool has_first_token = false;
        bool delivering = false;
    };
    std::map<std::string, StreamTelemetry> streams_;
    mutable std::mutex streams_mutex_;
    std::string last_stream_id_;

    HttpServerConfig cfg_;
    const TekkenTokenizer& tokenizer_;
    GenerateFn generate_fn_;
    IRequestScheduler* scheduler_ = nullptr;
    KvMetricsFn kv_metrics_fn_;
    PromptLogprobsFn prompt_logprobs_fn_;

    int listen_fd_ = -1;
    int bound_port_ = -1;
    std::atomic<bool> running_{false};
    std::thread accept_thread_;

    std::mutex gen_mutex_;

    // Track detached client threads for clean shutdown without use-after-free
    std::mutex inflight_mutex_;
    std::condition_variable inflight_cv_;
    int32_t inflight_handlers_ = 0;
    std::mutex client_fds_mutex_;
    std::unordered_set<int> client_fds_;

    // Metrics
    int64_t start_time_ms_ = 0;
    mutable std::mutex metrics_mutex_;
    std::atomic<uint64_t> active_requests_{0};
    uint64_t total_requests_ = 0;
    TokenCounters completed_tokens_;
    uint64_t total_mtp_proposed_ = 0;
    uint64_t total_mtp_accepted_ = 0;
    uint64_t request_success_total_ = 0;
    std::map<std::string, uint64_t> finish_reason_counts_;
    double total_decode_ms_ = 0.0;
    uint64_t decode_completion_tokens_ = 0;
    double last_prefill_tok_s_ = 0.0;
    double last_decode_tok_s_ = 0.0;
    MetricHistogram ttft_seconds_;
    MetricHistogram e2e_seconds_;
    MetricHistogram queue_seconds_;
    MetricHistogram prefill_seconds_;
    MetricHistogram decode_seconds_;
    MetricHistogram request_prompt_tokens_;
    MetricHistogram request_generation_tokens_;

    std::atomic<uint64_t> req_seq_{1};
};

} // namespace chonk
