#include <cstdlib>
#include "../src/scheduler.hpp"
#include "../src/json_min.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace chonk;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            return 1;                                                              \
        }                                                                          \
    } while (0)

// Deterministic CPU mock backend implementing IBatchBackend for continuous batching stress tests.
class MockBatchBackend : public IBatchBackend {
public:
    struct SlotPlan {
        std::vector<int32_t> tokens_to_emit; // sequence emitted starting from prefill first_token
        size_t cursor = 0;
        bool in_use = false;
        std::vector<int32_t> prompt;
    };

    explicit MockBatchBackend(int32_t max_batch = 4, int step_delay_us = 200)
        : max_batch_(max_batch), step_delay_us_(step_delay_us), slots_(static_cast<size_t>(max_batch)) {}

    void set_plan_for_seed(int64_t seed, std::vector<int32_t> seq) {
        std::lock_guard<std::mutex> lk(mu_);
        plans_by_seed_[seed] = std::move(seq);
    }

    static constexpr size_t kImageExtraTokens = 200;

    int32_t max_batch_size() const override { return max_batch_; }

    PrefillResult prefill_slot(int32_t slot_id,
                               const std::vector<int32_t>& prompt_ids,
                               const SamplingParams& sampling,
                               const std::vector<ImageAttachment>& images) override {
        std::lock_guard<std::mutex> lk(mu_);
        auto& s = slots_[static_cast<size_t>(slot_id)];
        s.in_use = true;
        s.cursor = 0;
        s.prompt = prompt_ids;

        // Simulate prefix-cache lookup against last cached prompt
        int32_t cached = 0;
        if (!last_cached_prompt_.empty()) {
            size_t lim = std::min(last_cached_prompt_.size(), prompt_ids.size());
            while (static_cast<size_t>(cached) < lim &&
                   last_cached_prompt_[static_cast<size_t>(cached)] == prompt_ids[static_cast<size_t>(cached)]) {
                ++cached;
            }
        }
        last_cached_prompt_ = prompt_ids;

        auto it = plans_by_seed_.find(sampling.seed);
        if (it != plans_by_seed_.end()) {
            s.tokens_to_emit = it->second;
        } else {
            // Default deterministic plan derived from seed: 10 unique tokens + EOS
            s.tokens_to_emit.clear();
            int32_t base = static_cast<int32_t>(10000 + (sampling.seed > 0 ? sampling.seed * 100 : 0));
            for (int i = 0; i < 10; ++i) s.tokens_to_emit.push_back(base + i);
            s.tokens_to_emit.push_back(2); // EOS
        }

        PrefillResult pr;
        pr.cached_prefix_tokens = cached;
        pr.prefill_ms = 1.0;
        pr.first_token = s.tokens_to_emit.empty() ? 2 : s.tokens_to_emit[s.cursor++];
        // Like the GPU backend: every image grows the prompt once its placeholder is expanded.
        if (!images.empty()) {
            pr.prompt_tokens = static_cast<int32_t>(prompt_ids.size() + images.size() * kImageExtraTokens);
        }
        pr.ok = true;
        ++prefill_calls_;
        return pr;
    }

    std::vector<BatchStepOutput> step_batch(const std::vector<SlotDescriptor>& active_slots) override {
        if (step_delay_us_ > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(step_delay_us_));
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (fail_at_step_ > 0 && ++step_calls_ >= fail_at_step_) {
            throw std::runtime_error("Paged KV pool exhausted (test)");
        }
        const int32_t b = static_cast<int32_t>(active_slots.size());
        if (b > peak_batch_) peak_batch_ = b;
        batch_sizes_seen_.push_back(b);

        std::vector<BatchStepOutput> outs;
        outs.reserve(active_slots.size());
        for (const auto& desc : active_slots) {
            kv_pos_seen_.push_back(desc.kv_pos);
            if (desc.think_end_logit_bias > 0.0f) {
                biases_seen_.push_back(desc.think_end_logit_bias);
            }
            if (desc.force_close_think) {
                ++force_close_seen_;
            }
            auto& s = slots_[static_cast<size_t>(desc.slot_id)];
            BatchStepOutput o;
            o.slot_id = desc.slot_id;
            if (s.cursor < s.tokens_to_emit.size()) {
                o.token_id = s.tokens_to_emit[s.cursor++];
            } else {
                o.token_id = 2; // EOS
            }
            outs.push_back(o);
        }
        return outs;
    }

    void fail_at_step(int32_t n) {
        std::lock_guard<std::mutex> lk(mu_);
        fail_at_step_ = n;
        step_calls_ = 0;
    }

    void free_slot(int32_t slot_id) override {
        std::lock_guard<std::mutex> lk(mu_);
        slots_[static_cast<size_t>(slot_id)].in_use = false;
        ++free_calls_;
    }

    int32_t peak_batch() const {
        std::lock_guard<std::mutex> lk(mu_);
        return peak_batch_;
    }
    int32_t free_calls() const {
        std::lock_guard<std::mutex> lk(mu_);
        return free_calls_;
    }
    int32_t prefill_calls() const {
        std::lock_guard<std::mutex> lk(mu_);
        return prefill_calls_;
    }
    int32_t active_in_backend() const {
        std::lock_guard<std::mutex> lk(mu_);
        int32_t n = 0;
        for (const auto& s : slots_) if (s.in_use) ++n;
        return n;
    }
    std::vector<float> biases_seen() const {
        std::lock_guard<std::mutex> lk(mu_);
        return biases_seen_;
    }
    std::vector<int32_t> kv_pos_seen() const {
        std::lock_guard<std::mutex> lk(mu_);
        return kv_pos_seen_;
    }
    int32_t force_close_seen() const {
        std::lock_guard<std::mutex> lk(mu_);
        return force_close_seen_;
    }

private:
    int32_t max_batch_;
    int step_delay_us_;
    mutable std::mutex mu_;
    std::vector<SlotPlan> slots_;
    std::unordered_map<int64_t, std::vector<int32_t>> plans_by_seed_;
    std::vector<int32_t> last_cached_prompt_;
    int32_t peak_batch_ = 0;
    int32_t prefill_calls_ = 0;
    int32_t free_calls_ = 0;
    int32_t force_close_seen_ = 0;
    int32_t fail_at_step_ = -1;
    int32_t step_calls_ = 0;
    std::vector<int32_t> batch_sizes_seen_;
    std::vector<float> biases_seen_;
    std::vector<int32_t> kv_pos_seen_;
};

// Mock backend that emits a multi-token speculative round every step and ignores
// remaining_think_tokens (tests the scheduler's defensive budget clamp + forced [/THINK]).
class MultiTokenThinkMockBackend : public IBatchBackend {
public:
    int32_t max_batch_size() const override { return 1; }

    PrefillResult prefill_slot(int32_t slot_id,
                               const std::vector<int32_t>& prompt_ids,
                               const SamplingParams& sampling,
                               const std::vector<ImageAttachment>&) override {
        (void)slot_id; (void)prompt_ids; (void)sampling;
        PrefillResult pr;
        pr.first_token = 34; // [THINK]
        pr.prompt_tokens = 4;
        pr.ok = true;
        return pr;
    }

    std::vector<BatchStepOutput> step_batch(const std::vector<SlotDescriptor>& active_slots) override {
        std::lock_guard<std::mutex> lk(mu_);
        const SlotDescriptor& d = active_slots[0];
        last_tokens_.push_back(d.last_token);
        force_flags_.push_back(d.force_close_think);
        remaining_seen_.push_back(d.remaining_think_tokens);
        BatchStepOutput o;
        o.slot_id = d.slot_id;
        o.token_id = next_base_++;
        o.num_extra_tokens = 10;
        for (int i = 0; i < 10; ++i) o.extra_tokens[i] = next_base_++;
        return {o};
    }

    void free_slot(int32_t) override {}
    std::vector<int32_t> last_tokens() const { std::lock_guard<std::mutex> lk(mu_); return last_tokens_; }
    std::vector<bool> force_flags() const { std::lock_guard<std::mutex> lk(mu_); return force_flags_; }
    std::vector<int32_t> remaining_seen() const { std::lock_guard<std::mutex> lk(mu_); return remaining_seen_; }

private:
    mutable std::mutex mu_;
    int32_t next_base_ = 5000;
    std::vector<int32_t> last_tokens_;
    std::vector<bool> force_flags_;
    std::vector<int32_t> remaining_seen_;
};

// Mock backend for ThinkRep: emits 1+4 token rounds with a repeating phrase so the
// think_rep guard can fire at any round position (primary or extra).
class ThinkRepMockBackend : public IBatchBackend {
public:
    int shift = 0;
    int n = 0;
    std::vector<int32_t> fed;
    std::mutex mu;
    int32_t next_tok() {
        int k = n++;
        return k < shift ? 6000 + k : 5000 + (k - shift) % 10;
    }
    int32_t max_batch_size() const override { return 1; }
    PrefillResult prefill_slot(int32_t, const std::vector<int32_t>&, const SamplingParams&,
                               const std::vector<ImageAttachment>&) override {
        PrefillResult p; p.first_token = 34; p.prompt_tokens = 4; p.ok = true; return p;
    }
    std::vector<BatchStepOutput> step_batch(const std::vector<SlotDescriptor>& s) override {
        std::lock_guard<std::mutex> lk(mu);
        fed.push_back(s[0].last_token);
        BatchStepOutput o; o.slot_id = s[0].slot_id; o.token_id = next_tok(); o.num_extra_tokens = 4;
        for (int i = 0; i < 4; ++i) o.extra_tokens[i] = next_tok();
        return {o};
    }
    void free_slot(int32_t) override {}
};

// Mock speculative backend that simulates GPU GDP/KV commit tracking and honors
// SlotDescriptor::think_start_token_id / think_budget_on_start via
// truncate_spec_emit_for_think_budget(). Asserts kv_pos and last_token never desync
// between committed backend state and ContinuousBatchScheduler across rounds.
class SpecThinkEntryMockBackend : public IBatchBackend {
public:
    explicit SpecThinkEntryMockBackend(std::vector<int32_t> round1_draft)
        : round1_draft_(std::move(round1_draft)) {}

    int32_t max_batch_size() const override { return 1; }

    PrefillResult prefill_slot(int32_t, const std::vector<int32_t>& prompt_ids,
                               const SamplingParams&, const std::vector<ImageAttachment>&) override {
        std::lock_guard<std::mutex> lk(mu_);
        PrefillResult pr;
        pr.first_token = 7000; // non-[THINK] token so slot starts decode with !in_thinking()
        pr.prompt_tokens = static_cast<int32_t>(prompt_ids.size());
        pr.ok = true;
        committed_kv_pos_ = pr.prompt_tokens;
        committed_last_tok_ = pr.first_token;
        return pr;
    }

    std::vector<BatchStepOutput> step_batch(const std::vector<SlotDescriptor>& active_slots) override {
        std::lock_guard<std::mutex> lk(mu_);
        const SlotDescriptor& d = active_slots[0];
        if (d.kv_pos != committed_kv_pos_ || d.last_token != committed_last_tok_) {
            desync_detected_ = true;
        }
        kv_pos_seen_.push_back(d.kv_pos);
        force_close_seen_.push_back(d.force_close_think);
        budget_on_start_seen_.push_back(d.think_budget_on_start);

        int32_t emitted[32] = {};
        int32_t n_emit = 1;
        if (d.force_close_think) {
            emitted[0] = d.think_end_token_id;
            n_emit = 1;
        } else if (step_idx_ == 0) {
            n_emit = std::min<int32_t>(32, static_cast<int32_t>(round1_draft_.size()));
            for (int32_t i = 0; i < n_emit; ++i) emitted[i] = round1_draft_[static_cast<size_t>(i)];
            int32_t max_rem = std::max<int32_t>(1, d.sampling.max_tokens - d.generated_tokens);
            if (d.remaining_think_tokens >= 0) {
                max_rem = std::min<int32_t>(max_rem, std::max<int32_t>(1, d.remaining_think_tokens));
            }
            n_emit = std::min<int32_t>(n_emit, max_rem);
            n_emit = truncate_spec_emit_for_think_budget(
                emitted, n_emit, d.think_start_token_id, d.think_budget_on_start);
            round1_committed_ = n_emit;
        } else {
            emitted[0] = 2; // EOS
            n_emit = 1;
        }
        ++step_idx_;

        // Advance backend committed GPU/GDP state by exact n_emit tokens
        committed_kv_pos_ += n_emit;
        committed_last_tok_ = emitted[n_emit - 1];

        BatchStepOutput bo;
        bo.slot_id = d.slot_id;
        bo.token_id = emitted[0];
        bo.num_extra_tokens = n_emit - 1;
        for (int32_t e = 0; e < bo.num_extra_tokens; ++e) bo.extra_tokens[e] = emitted[e + 1];
        return {bo};
    }

    void free_slot(int32_t) override {}

    bool desync_detected() const { std::lock_guard<std::mutex> lk(mu_); return desync_detected_; }
    int32_t round1_committed() const { std::lock_guard<std::mutex> lk(mu_); return round1_committed_; }
    std::vector<bool> force_close_seen() const { std::lock_guard<std::mutex> lk(mu_); return force_close_seen_; }
    std::vector<int32_t> budget_on_start_seen() const { std::lock_guard<std::mutex> lk(mu_); return budget_on_start_seen_; }

private:
    mutable std::mutex mu_;
    std::vector<int32_t> round1_draft_;
    int32_t step_idx_ = 0;
    int32_t committed_kv_pos_ = 0;
    int32_t committed_last_tok_ = -1;
    int32_t round1_committed_ = 0;
    bool desync_detected_ = false;
    std::vector<int32_t> kv_pos_seen_;
    std::vector<bool> force_close_seen_;
    std::vector<int32_t> budget_on_start_seen_;
};

// Mock backend emitting 1 primary + 4 extra accepted speculative tokens per step,
// used to verify completion-token accounting when a streaming stop callback aborts
// partway through an accepted batch.
class SpecBatchUsageBackend : public IBatchBackend {
public:
    int32_t max_batch_size() const override { return 1; }

    PrefillResult prefill_slot(int32_t,
                               const std::vector<int32_t>& prompt_ids,
                               const SamplingParams&,
                               const std::vector<ImageAttachment>&) override {
        std::lock_guard<std::mutex> lk(mu_);
        next_token_ = 8101;
        PrefillResult pr;
        pr.first_token = 8100;
        pr.prompt_tokens = static_cast<int32_t>(prompt_ids.size());
        pr.prefill_ms = 1.0;
        pr.ok = true;
        return pr;
    }

    std::vector<BatchStepOutput> step_batch(const std::vector<SlotDescriptor>& active_slots) override {
        std::lock_guard<std::mutex> lk(mu_);
        BatchStepOutput o;
        o.slot_id = active_slots[0].slot_id;
        o.token_id = next_token_++;
        o.num_extra_tokens = 4;
        for (int i = 0; i < 4; ++i) o.extra_tokens[i] = next_token_++;
        o.mtp_proposed = 4;
        o.mtp_accepted = 4;
        return {o};
    }

    void free_slot(int32_t) override {}

private:
    mutable std::mutex mu_;
    int32_t next_token_ = 8101;
};

// Backend whose prefill actually takes wall time (50 ms sleep), so a queue_ms
// recorded after prefill would be >=50 ms while admission-time queue_ms stays ~0.
class PrefillSleepBackend : public IBatchBackend {
public:
    int32_t max_batch_size() const override { return 1; }
    PrefillResult prefill_slot(int32_t, const std::vector<int32_t>&, const SamplingParams&,
                               const std::vector<ImageAttachment>&) override {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        PrefillResult pr;
        pr.first_token = 2; // EOS: request finishes on first token
        pr.prefill_ms = 50.0;
        pr.ok = true;
        return pr;
    }
    std::vector<BatchStepOutput> step_batch(const std::vector<SlotDescriptor>& s) override {
        BatchStepOutput o; o.slot_id = s[0].slot_id; o.token_id = 2; return {o};
    }
    void free_slot(int32_t) override {}
};

class PrefillRejectBackend : public IBatchBackend {
public:
    PrefillRejectBackend(bool client_error, bool chunked)
        : client_error_(client_error), chunked_(chunked) {}
    int32_t max_batch_size() const override { return 1; }
    bool supports_chunked_prefill() const override { return chunked_; }
    PrefillResult prefill_slot(int32_t, const std::vector<int32_t>&, const SamplingParams&,
                               const std::vector<ImageAttachment>&) override {
        return fail();
    }
    PrefillResult prefill_slot_chunk(int32_t, const std::vector<int32_t>&, int32_t, int32_t,
                                     bool, const SamplingParams&,
                                     const std::vector<ImageAttachment>&) override {
        return fail();
    }
    std::vector<BatchStepOutput> step_batch(const std::vector<SlotDescriptor>&) override { return {}; }
    void free_slot(int32_t) override {}

private:
    PrefillResult fail() const {
        PrefillResult pr;
        pr.ok = false;
        pr.client_error = client_error_;
        pr.error = client_error_ ? "Vision encode failed: decode_image_rgb: bad image" : "backend failure";
        return pr;
    }
    bool client_error_;
    bool chunked_;
};

static std::string raw_http_call(int port, const std::string& raw_req) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return {};
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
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

// Scrape from inside each decode step so the HTTP request cannot finish before
// the sample, even when the mock backend runs faster than the polling thread.
static int test_live_metrics(const std::string& tekken_path, bool model_label) {
    struct ScrapingBackend : MockBatchBackend {
        int port = 0;
        std::vector<std::string> samples;
        std::string scrape() const {
            return raw_http_call(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
        }
        std::vector<BatchStepOutput> step_batch(const std::vector<SlotDescriptor>& slots) override {
            samples.push_back(scrape());
            return MockBatchBackend::step_batch(slots);
        }
    } backend;
    TekkenTokenizer tok;
    std::string err;
    CHECK(tok.load(tekken_path, &err));
    ContinuousBatchScheduler sched(backend);
    HttpServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.metrics_model_label = model_label;
    cfg.model_id = "m";
    HttpServer srv(cfg, tok, sched);
    backend.port = srv.start(&err);
    CHECK(backend.port > 0);
    sched.start();

    // Warm the cache, then reuse three of four prompt tokens. Each prefill takes 1 ms.
    auto generate = [&](int last, int count) {
        const std::string body = "{\"prompt\":[42,43,44," + std::to_string(last) +
            "],\"add_special_tokens\":false,\"max_tokens\":" + std::to_string(count) + ",\"stream\":true}";
        return raw_http_call(backend.port, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
            "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
    };
    CHECK(generate(45, 1).find("[DONE]") != std::string::npos);
    CHECK(generate(46, 3).find("[DONE]") != std::string::npos);
    const auto done = backend.scrape();
    srv.stop();
    sched.stop();

    CHECK(backend.samples.size() == 2);
    const std::string bare = model_label ? "{model_name=\"m\"}" : "";
    const auto& first = backend.samples[0];
    CHECK(first.find("vllm:num_requests_running" + bare + " 1\n") != std::string::npos);
    CHECK(first.find("spark_cu_requests_total 1\n") != std::string::npos);
    CHECK(first.find("vllm:prompt_tokens_total" + bare + " 8\n") != std::string::npos);
    CHECK(first.find("vllm:prompt_tokens_cached_total" + bare + " 3\n") != std::string::npos);
    CHECK(first.find("vllm:request_prefill_time_seconds_count" + bare + " 2\n") != std::string::npos);
    CHECK(first.find("vllm:request_prefill_time_seconds_sum" + bare + " 0.002\n") != std::string::npos);
    CHECK(first.find("vllm:request_prefill_kv_computed_tokens_sum" + bare + " 5\n") != std::string::npos);
    CHECK(first.find("vllm:generation_tokens_total" + bare + " 2\n") != std::string::npos);
    CHECK(backend.samples[1].find("vllm:generation_tokens_total" + bare + " 3\n") != std::string::npos);
    CHECK(done.find("spark_cu_requests_total 2\n") != std::string::npos);
    CHECK(done.find("vllm:generation_tokens_total" + bare + " 4\n") != std::string::npos);
    CHECK(done.find("vllm:prompt_tokens_total" + bare + " 8\n") != std::string::npos);
    CHECK(done.find("spark_cu_prefill_tokens_per_second 1000\n") != std::string::npos);
    CHECK(done.find("spark_cu_avg_prefill_tokens_per_second 2500\n") != std::string::npos);
    std::printf("[PASS] Live decode, cache-aware prefill and no double counting at completion\n");
    return 0;
}

int main(int argc, char** argv) {
    const std::string tekken_path =
        (argc > 1) ? std::string(argv[1]) : (std::getenv("TEKKEN_JSON") ? std::string(std::getenv("TEKKEN_JSON")) : std::string("../meta/tekken.json"));
    CHECK(test_live_metrics(tekken_path, false) == 0);
    CHECK(test_live_metrics(tekken_path, true) == 0);
    if (argc > 2 && std::string(argv[2]) == "--metrics-only") return 0;
    // 1. 4 concurrent streaming requests (MAX_BATCH = 4) + prefix cache reuse
    {
        MockBatchBackend backend(4, 1500); // 1.5 ms/step so all 4 overlap cleanly in step_batch!
        SchedulerConfig cfg;
        cfg.max_batch = 4;
        ContinuousBatchScheduler sched(backend, cfg);
        sched.start();

        constexpr int kNumReqs = 4;
        std::vector<std::vector<int32_t>> expected(kNumReqs);
        std::vector<std::vector<int32_t>> received(kNumReqs);
        std::vector<GenerationStats> stats(kNumReqs);

        for (int i = 0; i < kNumReqs; ++i) {
            std::vector<int32_t> plan;
            for (int t = 0; t < 15; ++t) plan.push_back(2000 + i * 100 + t);
            expected[i] = plan;
            plan.push_back(2); // EOS
            backend.set_plan_for_seed(100 + i, plan);
        }

        std::vector<std::thread> clients;
        for (int i = 0; i < kNumReqs; ++i) {
            clients.emplace_back([&, i]() {
                ScheduledRequest req;
                req.request_id = "req-" + std::to_string(i);
                // Shared 8-token prefix so requests 1..3 exercise prefix cache!
                req.prompt_ids = {1, 17, 1001, 1002, 1003, 1004, 18, 3, 1100 + i, 4};
                req.sampling.seed = 100 + i;
                req.sampling.max_tokens = 64;
                sched.submit_and_stream(std::move(req), [&](int32_t tok) {
                    received[i].push_back(tok);
                    return true;
                }, stats[i]);
            });
        }
        for (auto& th : clients) th.join();

        auto sst = sched.stats();
        CHECK(backend.peak_batch() == 4);
        CHECK(sst.max_concurrent_batch_observed == 4);
        CHECK(sst.total_completed == 4);
        CHECK(sst.total_completion_tokens == 60);
        CHECK(sst.timed_prefills == 4);
        CHECK(sst.computed_prefill_tokens == 16);
        CHECK(sst.total_cached_prefix_tokens >= 24); // at least 3 * 8 shared prefix tokens!
        CHECK(backend.active_in_backend() == 0);
        CHECK(backend.prefill_calls() == backend.free_calls());
        for (int i = 0; i < kNumReqs; ++i) {
            CHECK(received[i] == expected[i]);
            CHECK(stats[i].completion_tokens == 15);
            CHECK(stats[i].finish_reason == "stop");
        }
        sched.stop();
        std::printf("[PASS] 4 concurrent streaming requests (peak batch=4, exact token fidelity, prefix cache=%llu)\n",
                    static_cast<unsigned long long>(sst.total_cached_prefix_tokens));
    }

    // 1b. Image prompts: decode starts at the expanded prompt length, text prompts at prompt_ids.size()
    for (const size_t n_img : {size_t{0}, size_t{1}, size_t{2}}) {
        MockBatchBackend backend(1, 0);
        SchedulerConfig cfg;
        cfg.max_batch = 1;
        ContinuousBatchScheduler sched(backend, cfg);
        sched.start();
        backend.set_plan_for_seed(7, {2000, 2001, 2002, 2});
        ScheduledRequest req;
        req.request_id = "req-img";
        req.prompt_ids = {1, 3, 10, 13, 1001, 4};
        req.images.resize(n_img);
        req.sampling.seed = 7;
        req.sampling.max_tokens = 16;
        GenerationStats st;
        sched.submit_and_stream(std::move(req), [](int32_t) { return true; }, st);
        sched.stop();
        const int32_t want = static_cast<int32_t>(6 + n_img * MockBatchBackend::kImageExtraTokens);
        const auto pos = backend.kv_pos_seen();
        CHECK(pos.size() == 3);
        for (size_t i = 0; i < pos.size(); ++i) CHECK(pos[i] == want + static_cast<int32_t>(i));
        CHECK(st.prompt_tokens == want);
    }
    std::printf("[PASS] Decode position follows the expanded length of image prompts\n");

    // 2. Interleaved admission & completion: 8 queued requests (mix of short & long) on MAX_BATCH=4
    {
        MockBatchBackend backend(4, 300);
        SchedulerConfig cfg;
        cfg.max_batch = 4;
        ContinuousBatchScheduler sched(backend, cfg);
        sched.start();

        constexpr int kTotal = 8;
        const int lengths[kTotal] = {4, 24, 5, 22, 6, 18, 3, 12};
        std::vector<std::vector<int32_t>> expected(kTotal);
        std::vector<std::vector<int32_t>> received(kTotal);
        std::vector<GenerationStats> stats(kTotal);

        for (int i = 0; i < kTotal; ++i) {
            std::vector<int32_t> plan;
            for (int t = 0; t < lengths[i]; ++t) plan.push_back(3000 + i * 100 + t);
            expected[i] = plan;
            plan.push_back(2);
            backend.set_plan_for_seed(200 + i, plan);
        }

        // Submit all 8 concurrently
        std::vector<std::thread> clients;
        for (int i = 0; i < kTotal; ++i) {
            clients.emplace_back([&, i]() {
                ScheduledRequest req;
                req.request_id = "interleaved-" + std::to_string(i);
                req.prompt_ids = {1, 3, 1500 + i, 4};
                req.sampling.seed = 200 + i;
                req.sampling.max_tokens = 64;
                sched.submit_and_stream(std::move(req), [&](int32_t tok) {
                    received[i].push_back(tok);
                    return true;
                }, stats[i]);
            });
        }
        for (auto& th : clients) th.join();

        auto sst = sched.stats();
        CHECK(sst.total_admitted == kTotal);
        CHECK(sst.total_completed == kTotal);
        CHECK(sst.max_concurrent_batch_observed == 4);
        CHECK(backend.active_in_backend() == 0);
        for (int i = 0; i < kTotal; ++i) {
            CHECK(received[i] == expected[i]);
            CHECK(stats[i].completion_tokens == lengths[i]);
        }
        sched.stop();
        std::printf("[PASS] Interleaved admission & completion (8 mixed short/long requests on MAX_BATCH=4)\n");
    }

    // 3. Mid-stream cancellation frees slot cleanly without disrupting peer slots
    {
        MockBatchBackend backend(4, 1000);
        SchedulerConfig cfg;
        cfg.max_batch = 4;
        ContinuousBatchScheduler sched(backend, cfg);
        sched.start();

        // Request 0: long 100-token stream that client cancels after 3 tokens
        {
            std::vector<int32_t> plan;
            for (int t = 0; t < 100; ++t) plan.push_back(4000 + t);
            plan.push_back(2);
            backend.set_plan_for_seed(300, plan);
        }
        // Requests 1..3: normal 12-token streams that run to completion
        for (int i = 1; i <= 3; ++i) {
            std::vector<int32_t> plan;
            for (int t = 0; t < 12; ++t) plan.push_back(4000 + i * 200 + t);
            plan.push_back(2);
            backend.set_plan_for_seed(300 + i, plan);
        }

        std::atomic<int> r0_got{0};
        std::vector<int> peer_counts(4, 0);
        std::vector<std::thread> clients;

        clients.emplace_back([&]() {
            ScheduledRequest req;
            req.request_id = "cancel-me";
            req.prompt_ids = {1, 3, 1200, 4};
            req.sampling.seed = 300;
            req.sampling.max_tokens = 128;
            GenerationStats st;
            sched.submit_and_stream(std::move(req), [&](int32_t /*tok*/) {
                int c = r0_got.fetch_add(1) + 1;
                return c < 3; // disconnect immediately after 3rd token!
            }, st);
        });

        for (int i = 1; i <= 3; ++i) {
            clients.emplace_back([&, i]() {
                ScheduledRequest req;
                req.request_id = "peer-" + std::to_string(i);
                req.prompt_ids = {1, 3, 1200 + i, 4};
                req.sampling.seed = 300 + i;
                req.sampling.max_tokens = 64;
                GenerationStats st;
                sched.submit_and_stream(std::move(req), [&](int32_t /*tok*/) {
                    peer_counts[i] += 1;
                    return true;
                }, st);
            });
        }
        for (auto& th : clients) th.join();

        // Wait briefly for scheduler to reap cancelled slot if still finishing step
        for (int wait = 0; wait < 100 && backend.active_in_backend() > 0; ++wait) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }

        auto sst = sched.stats();
        CHECK(r0_got.load() == 3);
        CHECK(sst.total_cancelled == 1);
        CHECK(sst.total_completed == 3);
        CHECK(backend.active_in_backend() == 0);
        for (int i = 1; i <= 3; ++i) CHECK(peer_counts[i] == 12);
        sched.stop();
        std::printf("[PASS] Mid-stream client cancellation freed slot immediately; 3 peer streams finished 100%%\n");
    }

    // 4. Think-Guard soft-landing bias + hard close + visible repetition stop inside scheduler
    {
        MockBatchBackend backend(4, 100);
        SchedulerConfig cfg;
        cfg.max_batch = 4;
        cfg.enable_think_guard = true;
        ContinuousBatchScheduler sched(backend, cfg);
        sched.start();

        // Request A: enters [THINK], never emits [/THINK] on its own; budget=20 ->
        // should see soft bias (+2/+6/+14) then forced [/THINK] (35), then emits visible text + EOS!
        {
            std::vector<int32_t> plan;
            plan.push_back(34); // [THINK]
            for (int t = 0; t < 25; ++t) plan.push_back(5000 + t);
            plan.push_back(2);  // EOS
            backend.set_plan_for_seed(401, plan);
        }

        ScheduledRequest reqA;
        reqA.request_id = "tg-budget";
        reqA.prompt_ids = {1, 3, 1300, 4};
        reqA.sampling.seed = 401;
        reqA.sampling.max_tokens = 100;
        reqA.sampling.thinking_budget = 20;

        std::vector<int32_t> outA;
        GenerationStats stA;
        sched.submit_and_stream(std::move(reqA), [&](int32_t tok) {
            outA.push_back(tok);
            return true;
        }, stA);

        CHECK(stA.think_guard_closed);
        CHECK(backend.force_close_seen() >= 1);
        bool saw_forced_think_end = false;
        for (int32_t t : outA) {
            if (t == 35) saw_forced_think_end = true;
        }
        CHECK(saw_forced_think_end);
        auto biases = backend.biases_seen();
        bool saw2 = false, saw6 = false, saw14 = false;
        for (float b : biases) {
            if (b > 1.9f && b < 2.1f) saw2 = true;
            if (b > 5.9f && b < 6.1f) saw6 = true;
            if (b > 13.9f && b < 14.1f) saw14 = true;
        }
        CHECK(saw2 && saw6 && saw14);

        // Request B: infinite visible repetition loop (5-token cycle x 20) -> stopped by ThinkGuard!
        {
            std::vector<int32_t> plan;
            for (int rep = 0; rep < 20; ++rep) {
                for (int t = 0; t < 5; ++t) plan.push_back(6000 + t);
            }
            plan.push_back(2);
            backend.set_plan_for_seed(402, plan);
        }

        ScheduledRequest reqB;
        reqB.request_id = "tg-rep";
        reqB.prompt_ids = {1, 3, 1301, 4};
        reqB.sampling.seed = 402;
        reqB.sampling.max_tokens = 200;
        reqB.sampling.thinking_budget = 4096;

        std::vector<int32_t> outB;
        GenerationStats stB;
        sched.submit_and_stream(std::move(reqB), [&](int32_t tok) {
            outB.push_back(tok);
            return true;
        }, stB);

        CHECK(stB.rep_guard_stopped);
        CHECK(outB.size() == 35); // stopped at exact K=7 * 5 = 35 tokens!

        // Request C (issue #71): table-like rows sharing an 8-token cell label but with unique
        // row tokens must run to EOS; the shared label alone is not a repetition loop.
        {
            std::vector<int32_t> plan;
            for (int row = 0; row < 16; ++row) {
                for (int u = 0; u < 4; ++u) plan.push_back(70000 + row * 4 + u);
                for (int l = 0; l < 8; ++l) plan.push_back(80000 + l);
            }
            plan.push_back(2); // EOS
            backend.set_plan_for_seed(403, plan);
        }

        ScheduledRequest reqC;
        reqC.request_id = "tg-structured-table";
        reqC.prompt_ids = {1, 3, 1302, 4};
        reqC.sampling.seed = 403;
        reqC.sampling.max_tokens = 1024;

        std::vector<int32_t> outC;
        GenerationStats stC;
        sched.submit_and_stream(std::move(reqC), [&](int32_t tok) {
            outC.push_back(tok);
            return true;
        }, stC);

        CHECK(outC.size() == 16 * 12); // every row token emitted, EOS ends the request
        CHECK(stC.finish_reason == "stop");
        CHECK(!stC.rep_guard_stopped);

        auto sst = sched.stats();
        CHECK(sst.total_think_guard_closes >= 1);
        CHECK(sst.total_rep_guard_stops >= 1);

        // Both counters reach /metrics through the scheduler telemetry (A closed by budget, B stopped).
        {
            TekkenTokenizer tok;
            std::string err;
            CHECK(tok.load(tekken_path, &err));
            HttpServerConfig hcfg;
            hcfg.host = "127.0.0.1";
            hcfg.port = 0;
            HttpServer srv(hcfg, tok, sched);
            const int mport = srv.start(&err);
            CHECK(mport > 0);
            auto mget = [&](const std::string& path) {
                const std::string r = raw_http_call(mport, "GET " + path + " HTTP/1.1\r\nHost: localhost\r\n\r\n");
                const size_t p = r.find("\r\n\r\n");
                return p == std::string::npos ? std::string{} : r.substr(p + 4);
            };
            const std::string prom = mget("/metrics");
            CHECK(prom.find("spark_cu_rep_guard_stops_total 1\n") != std::string::npos);
            CHECK(prom.find("spark_cu_think_guard_closes_total 1\n") != std::string::npos);
            const json::Value js = json::parse(mget("/metrics?format=json"));
            CHECK(js.at("scheduler_total_rep_guard_stops").as_int() == 1);
            CHECK(js.at("scheduler_total_think_guard_closes").as_int() == 1);
            srv.stop();
        }
        sched.stop();
        std::printf("[PASS] Scheduler Think-Guard integration (soft bias +2/+6/+14, forced [/THINK], visible_rep stop)\n");
    }

    // 4b. Issue #10 regression: a multi-token round must not cross the thinking budget.
    //     With budget=5, the round emits primary + 10 extras; scheduler must stop at 5
    //     thinking tokens, then force [/THINK] in its own step, then feed [/THINK] back.
    {
        MultiTokenThinkMockBackend backend;
        SchedulerConfig cfg;
        cfg.max_batch = 1;
        cfg.enable_think_guard = true;
        ContinuousBatchScheduler sched(backend, cfg);
        sched.start();

        ScheduledRequest req;
        req.request_id = "tg-multitoken-budget";
        req.prompt_ids = {1, 3, 1300, 4};
        req.sampling.seed = 501;
        req.sampling.max_tokens = 100;
        req.sampling.thinking_budget = 5;

        std::vector<int32_t> out;
        GenerationStats st;
        sched.submit_and_stream(std::move(req), [&](int32_t tok) {
            out.push_back(tok);
            if (tok == 35) return false; // stop right after forced [/THINK]
            return true;
        }, st);
        sched.stop();

        CHECK(st.think_guard_closed);
        // [THINK] + 5 reasoning tokens + forced [/THINK], no leaked reasoning after it.
        CHECK(out.size() == 7);
        CHECK(out[0] == 34);
        for (int i = 1; i <= 5; ++i) CHECK(out[i] == 4999 + i);
        CHECK(out[6] == 35);
        auto ff = backend.force_flags();
        bool saw_force = false;
        for (bool f : ff) saw_force = saw_force || f;
        CHECK(saw_force);
        // After [/THINK] is emitted, it is the next token fed to the backend.
        auto lt = backend.last_tokens();
        bool fed_think_end = false;
        for (int32_t t : lt) if (t == 35) { fed_think_end = true; break; }
        CHECK(fed_think_end);

        // Tight budget=1: primary token itself reaches the budget; all extras must be
        // discarded and the following round must be the forced [/THINK].
        {
            MultiTokenThinkMockBackend backend1;
            ContinuousBatchScheduler sched1(backend1, cfg);
            sched1.start();
            ScheduledRequest req1;
            req1.request_id = "tg-multitoken-budget-1";
            req1.prompt_ids = {1, 3, 1300, 4};
            req1.sampling.seed = 502;
            req1.sampling.max_tokens = 100;
            req1.sampling.thinking_budget = 1;
            std::vector<int32_t> out1;
            GenerationStats st1;
            sched1.submit_and_stream(std::move(req1), [&](int32_t tok) {
                out1.push_back(tok);
                if (tok == 35) return false;
                return true;
            }, st1);
            sched1.stop();
            CHECK(out1.size() == 3);
            CHECK(out1[0] == 34);
            CHECK(out1[1] == 5000);
            CHECK(out1[2] == 35);
        }
        std::printf("[PASS] Issue #10: multi-token round capped at thinking budget, [/THINK] in own round\n");
    }

    // 4c. Think-repetition guard fires on primary or any extra of a multi-token round:
    //     committed extras stay in reasoning and [/THINK] is fed to the backend.
    {
        int bad = 0;
        for (int shift = 0; shift < 5; ++shift) {
            ThinkRepMockBackend b; b.shift = shift;
            SchedulerConfig cfg; cfg.max_batch = 1; cfg.enable_think_guard = true;
            ContinuousBatchScheduler sched(b, cfg);
            sched.start();
            ScheduledRequest r; r.request_id = "rep"; r.prompt_ids = {1, 3, 1300, 4};
            r.sampling.seed = 1; r.sampling.max_tokens = 4000; r.sampling.thinking_budget = 1000;
            std::vector<int32_t> out; GenerationStats st;
            int close = -1;
            sched.submit_and_stream(std::move(r), [&](int32_t t) {
                out.push_back(t);
                if (t == 35 && close < 0) close = int(out.size()) - 1;
                return !(close >= 0 && int(out.size()) > close + 8);
            }, st);
            sched.stop();
            bool fed = false;
            for (int32_t t : b.fed) fed = fed || t == 35;
            if (close < 0 || !fed) ++bad;
            std::printf("  think_rep shift=%d: close_at=%d, fed_think_end=%s\n",
                        shift, close, fed ? "yes" : "NO");
        }
        CHECK(bad == 0);
        std::printf("[PASS] Think-repetition guard round feeds [/THINK] from primary and every extra position\n");
    }

    // 4d. Speculative round entering [THINK] under thinking_budget == 0 or small budget:
    //     backend truncates via SlotDescriptor::think_start_token_id/think_budget_on_start
    //     before committing GDP/KV state so kv_pos and last_token stay 100% synced.
    {
        auto run_case = [](const std::vector<int32_t>& draft,
                           int32_t thinking_budget,
                           bool custom_unlimited,
                           int32_t expected_round1_commit,
                           const std::vector<int32_t>& expected_out,
                           bool expect_force_close) {
            SpecThinkEntryMockBackend backend(draft);
            SchedulerConfig cfg;
            cfg.max_batch = 1;
            cfg.enable_think_guard = true;
            ContinuousBatchScheduler sched(backend, cfg);
            sched.start();

            ScheduledRequest req;
            req.request_id = "tg-spec-entry";
            req.prompt_ids = {1, 3, 1300, 4};
            req.sampling.seed = 600;
            req.sampling.max_tokens = 64;
            req.sampling.thinking_budget = thinking_budget;
            if (thinking_budget == 0) req.sampling.reasoning_effort = "none";
            if (custom_unlimited) {
                req.has_custom_think_guard = true;
                req.think_guard_cfg.thinking_budget = -1;
                req.think_guard_cfg.enforce_zero_budget = false;
            }

            std::vector<int32_t> out;
            GenerationStats st;
            sched.submit_and_stream(std::move(req), [&](int32_t tok) {
                out.push_back(tok);
                return true;
            }, st);
            sched.stop();

            if (backend.desync_detected()) return false;
            if (backend.round1_committed() != expected_round1_commit) return false;
            if (out != expected_out) return false;
            auto fc = backend.force_close_seen();
            bool saw_fc = false;
            for (bool f : fc) saw_fc = saw_fc || f;
            if (saw_fc != expect_force_close) return false;
            return true;
        };

        // (a) [THINK, t1, t2] with thinking_budget == 0 -> truncates to [THINK] (len 1), then forced [/THINK]
        CHECK(run_case({34, 8001, 8002}, 0, false, 1, {7000, 34, 35}, true));
        // (b) [t0, THINK, t1, t2] with thinking_budget == 0 -> truncates to [t0, THINK] (len 2), then forced [/THINK]
        CHECK(run_case({8000, 34, 8001, 8002}, 0, false, 2, {7000, 8000, 34, 35}, true));
        // (c) [THINK, t1, t2, t3] with thinking_budget == 1 -> truncates to [THINK, t1] (len 2), then forced [/THINK]
        CHECK(run_case({34, 8001, 8002, 8003}, 1, false, 2, {7000, 34, 8001, 35}, true));
        // (c2) Same-burst [THINK, t1, [/THINK], t2] with thinking_budget == 2 -> truncates to [THINK, t1, [/THINK]] (len 3), synced with scheduler clamp
        CHECK(run_case({34, 8001, 35, 8002}, 2, false, 3, {7000, 34, 8001, 35}, false));
        // (d1) Unlimited budget (< 0) with [THINK, t1, t2] -> no truncation (len 3)
        CHECK(run_case({34, 8001, 8002}, -1, true, 3, {7000, 34, 8001, 8002}, false));
        // (d2) [THINK] absent under thinking_budget == 0 -> no truncation (len 3)
        CHECK(run_case({8000, 8001, 8002}, 0, false, 3, {7000, 8000, 8001, 8002}, false));
        std::printf("[PASS] Speculative [THINK] entry under zero/small budget keeps GPU commit & kv_pos synced\n");
    }

    // 5. End-to-end HttpServer + ContinuousBatchScheduler: 4 concurrent HTTP/SSE clients batched at B=4!
    {
        TekkenTokenizer tok;
        std::string err;
        CHECK(tok.load(tekken_path, &err));

        MockBatchBackend backend(4, 2000); // 2 ms/step so all 4 HTTP clients overlap in step_batch!
        for (int i = 0; i < 4; ++i) {
            std::vector<int32_t> plan;
            plan.push_back(tok.special().think);
            tok.encode_into("Plan " + std::to_string(i), plan);
            plan.push_back(tok.special().think_end);
            tok.encode_into("Reply " + std::to_string(i), plan);
            plan.push_back(tok.special().tool_calls);
            tok.encode_into("ping", plan);
            plan.push_back(tok.special().args);
            tok.encode_into("{\"id\":" + std::to_string(i) + "}", plan);
            plan.push_back(tok.special().eos);
            backend.set_plan_for_seed(500 + i, plan);
        }

        SchedulerConfig scfg;
        scfg.max_batch = 4;
        ContinuousBatchScheduler sched(backend, scfg);
        sched.start();

        HttpServerConfig hcfg;
        hcfg.host = "127.0.0.1";
        hcfg.port = 0;
        hcfg.model_id = "m"; // clients below request model "m"
        HttpServer srv(hcfg, tok, sched);
        int port = srv.start(&err);
        CHECK(port > 0);

        std::atomic<int> ok_clients{0};
        std::vector<std::thread> clients;
        for (int i = 0; i < 4; ++i) {
            clients.emplace_back([&, i]() {
                const std::string body =
                    "{\"model\":\"m\",\"stream\":true,\"seed\":" + std::to_string(500 + i) +
                    ",\"stream_options\":{\"include_usage\":true},"
                    "\"messages\":[{\"role\":\"user\",\"content\":\"Hello " + std::to_string(i) + "\"}]}";
                std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                                  "Content-Type: application/json\r\nContent-Length: " +
                                  std::to_string(body.size()) + "\r\n\r\n" + body;
                auto r = raw_http_call(port, req);
                if (r.find("200 OK") != std::string::npos &&
                    r.find("\"reasoning_content\"") != std::string::npos &&
                    r.find("\"tool_calls\"") != std::string::npos &&
                    r.find("\"finish_reason\":\"tool_calls\"") != std::string::npos &&
                    r.find("\"choices\":[],\"usage\":") != std::string::npos &&
                    r.find("data: [DONE]\n\n") != std::string::npos) {
                    ok_clients.fetch_add(1);
                }
            });
        }
        for (auto& th : clients) th.join();

        CHECK(ok_clients.load() == 4);
        CHECK(backend.peak_batch() == 4);
        CHECK(sched.stats().max_concurrent_batch_observed == 4);
        CHECK(backend.active_in_backend() == 0);
        srv.stop();
        sched.stop();
        std::printf("[PASS] End-to-end HttpServer + ContinuousBatchScheduler (4 concurrent HTTP/SSE clients -> peak B=4!)\n");
    }

    // 9. A KV/GPU exception inside step_batch must fail the request, not abort the process (#3).
    {
        MockBatchBackend backend(2, 0);
        SchedulerConfig cfg;
        cfg.max_batch = 2;
        ContinuousBatchScheduler sched(backend, cfg);
        sched.start();

        backend.set_plan_for_seed(900, std::vector<int32_t>(200, 42));
        backend.fail_at_step(2);

        ScheduledRequest req;
        req.request_id = "kv-abort";
        req.prompt_ids = {1, 2, 3};
        req.sampling.seed = 900;
        req.sampling.max_tokens = 100;
        GenerationStats st;
        sched.submit_and_stream(std::move(req), [](int32_t) { return true; }, st);
        CHECK(!st.error.empty());
        CHECK(st.finish_reason == "error");

        // The scheduler thread survived: a fresh request still completes.
        backend.fail_at_step(-1);
        backend.set_plan_for_seed(901, std::vector<int32_t>{5, 6, 7, 2});
        ScheduledRequest req2;
        req2.request_id = "after-kv-error";
        req2.prompt_ids = {1, 2, 3};
        req2.sampling.seed = 901;
        req2.sampling.max_tokens = 10;
        GenerationStats st2;
        sched.submit_and_stream(std::move(req2), [](int32_t) { return true; }, st2);
        CHECK(st2.error.empty());
        CHECK(st2.completion_tokens > 0);
        sched.stop();
        std::printf("[PASS] step_batch exception fails the request and keeps the scheduler alive (#3)\n");
    }

    // 10. queue_ms is enqueue->admission only: with a 50 ms prefill, queue_ms
    //     must stay well below the prefill duration (old code recorded it after
    //     prefill and inflated queue time by the full prefill).
    {
        PrefillSleepBackend backend;
        SchedulerConfig cfg;
        cfg.max_batch = 1;
        ContinuousBatchScheduler sched(backend, cfg);
        sched.start();
        ScheduledRequest req;
        req.request_id = "queue-timing";
        req.prompt_ids = {1, 2, 3};
        req.sampling.max_tokens = 10;
        GenerationStats st;
        sched.submit_and_stream(std::move(req), [](int32_t) { return true; }, st);
        sched.stop();
        CHECK(st.prefill_ms >= 49.0);
        CHECK(st.queue_ms >= 0.0 && st.queue_ms < 25.0);
        std::printf("[PASS] queue_ms excludes prefill time (queue_ms=%.2f < prefill_ms=%.2f)\n",
                    st.queue_ms, st.prefill_ms);
    }

    // 11. RequestHandle::stream() with is_client_alive returning false during wait/prefill
    //     immediately cancels, aborts remaining prefill chunks, frees slot, and leaves 0 active/prefilling.
    {
        class StallingChunkedBackend : public IBatchBackend {
        public:
            int32_t max_batch_size() const override { return 2; }
            bool supports_chunked_prefill() const override { return true; }
            PrefillResult prefill_slot(int32_t slot_id,
                                       const std::vector<int32_t>& prompt_ids,
                                       const SamplingParams&,
                                       const std::vector<ImageAttachment>&) override {
                std::lock_guard<std::mutex> lk(mu_);
                in_use_[slot_id] = true;
                PrefillResult pr;
                pr.first_token = 5000;
                pr.prompt_tokens = static_cast<int32_t>(prompt_ids.size());
                pr.ok = true;
                return pr;
            }
            PrefillResult prefill_slot_chunk(int32_t slot_id,
                                             const std::vector<int32_t>& prompt_ids,
                                             int32_t chunk_offset,
                                             int32_t chunk_len,
                                             bool is_final_chunk,
                                             const SamplingParams&,
                                             const std::vector<ImageAttachment>&) override {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    in_use_[slot_id] = true;
                }
                chunks_run_.fetch_add(1, std::memory_order_relaxed);
                std::this_thread::sleep_for(std::chrono::milliseconds(80));
                PrefillResult pr;
                pr.ok = true;
                pr.prompt_tokens = static_cast<int32_t>(prompt_ids.size());
                pr.next_chunk_offset = std::min<int32_t>(pr.prompt_tokens, chunk_offset + chunk_len);
                pr.prefill_ms = 80.0;
                if (is_final_chunk || pr.next_chunk_offset >= pr.prompt_tokens) {
                    pr.first_token = 5000;
                }
                return pr;
            }
            std::vector<BatchStepOutput> step_batch(const std::vector<SlotDescriptor>& active_slots) override {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                std::vector<BatchStepOutput> outs;
                for (const auto& d : active_slots) {
                    BatchStepOutput o;
                    o.slot_id = d.slot_id;
                    o.token_id = 5001;
                    outs.push_back(o);
                }
                return outs;
            }
            void free_slot(int32_t slot_id) override {
                std::lock_guard<std::mutex> lk(mu_);
                in_use_[slot_id] = false;
                free_calls_.fetch_add(1, std::memory_order_relaxed);
            }
            int active_in_backend() const {
                std::lock_guard<std::mutex> lk(mu_);
                int n = 0;
                for (bool u : in_use_) if (u) ++n;
                return n;
            }
            int chunks_run() const { return chunks_run_.load(std::memory_order_relaxed); }
            int free_calls() const { return free_calls_.load(std::memory_order_relaxed); }

        private:
            mutable std::mutex mu_;
            bool in_use_[2] = {false, false};
            std::atomic<int> chunks_run_{0};
            std::atomic<int> free_calls_{0};
        };

        StallingChunkedBackend backend;
        SchedulerConfig cfg;
        cfg.max_batch = 2;
        cfg.prefill_chunk_tokens = 256;
        cfg.prefill_token_budget_per_tick = 256;
        ContinuousBatchScheduler sched(backend, cfg);
        sched.start();

        // Prompt of 327680 tokens -> 10 solo chunks of 32768 (800 ms total if uncancelled).
        ScheduledRequest req;
        req.request_id = "cancel-during-chunked-prefill";
        req.prompt_ids.assign(327680, 42);
        req.sampling.max_tokens = 1000;

        std::atomic<bool> client_alive{true};
        std::thread killer([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            client_alive.store(false, std::memory_order_release);
        });

        const auto t0 = std::chrono::steady_clock::now();
        GenerationStats st;
        sched.submit_and_stream(
            std::move(req),
            [](int32_t) { return true; },
            st,
            [&]() { return client_alive.load(std::memory_order_acquire); });
        const auto stream_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        killer.join();

        // Wait briefly for scheduler thread to finish the in-flight 80 ms chunk and reap slot
        for (int w = 0; w < 100 && (backend.active_in_backend() > 0 || sched.stats().prefilling_slots > 0 || sched.stats().active_slots > 0); ++w) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }

        auto sst = sched.stats();
        CHECK(stream_ms < 800);
        CHECK(sst.total_cancelled == 1);
        CHECK(sst.active_slots == 0);
        CHECK(sst.prefilling_slots == 0);
        CHECK(backend.active_in_backend() == 0);
        CHECK(backend.free_calls() == 1);
        CHECK(backend.chunks_run() <= 3); // Aborted mid-prefill (<=3 of 10 chunks)!
        sched.stop();
        std::printf("[PASS] is_client_alive=false during chunked prefill cancels & frees slot (%lld ms, chunks=%d/10)\n",
                    static_cast<long long>(stream_ms), backend.chunks_run());
    }

    // 12. End-to-end HttpServer + ContinuousBatchScheduler real TCP disconnect cancellation
    //     for non-streaming (stream:false, max_tokens:10000) requests -> 0 active slots & GPU idle!
    {
        TekkenTokenizer tok;
        std::string err;
        CHECK(tok.load(tekken_path, &err));

        // 5 ms per decode step; 10000 tokens would take 50 seconds if not cancelled!
        MockBatchBackend backend(4, 5000);
        {
            std::vector<int32_t> long_plan(10000, 1042);
            long_plan.push_back(2);
            backend.set_plan_for_seed(1200, std::move(long_plan));
        }

        SchedulerConfig scfg;
        scfg.max_batch = 4;
        ContinuousBatchScheduler sched(backend, scfg);
        sched.start();

        HttpServerConfig hcfg;
        hcfg.host = "127.0.0.1";
        hcfg.port = 0;
        HttpServer srv(hcfg, tok, sched);
        int port = srv.start(&err);
        CHECK(port > 0);

        int cfd = ::socket(AF_INET, SOCK_STREAM, 0);
        CHECK(cfd >= 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        CHECK(::connect(cfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);

        const std::string body =
            "{\"model\":\"mistralai/NemoChonk-Nano-95B-A7B-Preview\",\"stream\":false,\"seed\":1200,"
            "\"max_tokens\":10000,\"messages\":[{\"role\":\"user\",\"content\":\"Generate forever\"}]}";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                          "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        size_t sent = 0;
        while (sent < req.size()) {
            ssize_t n = ::send(cfd, req.data() + sent, req.size() - sent, 0);
            CHECK(n > 0);
            sent += static_cast<size_t>(n);
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const auto t_close = std::chrono::steady_clock::now();
        ::close(cfd);

        bool idle_again = false;
        while (std::chrono::steady_clock::now() - t_close < std::chrono::milliseconds(1000)) {
            auto r_json = raw_http_call(port, "GET /metrics?format=json HTTP/1.1\r\nHost: localhost\r\n\r\n");
            size_t p = r_json.find("\r\n\r\n");
            if (r_json.find("200 OK") != std::string::npos && p != std::string::npos) {
                auto j = json::parse(r_json.substr(p + 4));
                if (j.at("active_requests").as_int() == 0 &&
                    j.at("scheduler_active_slots").as_int() == 0 &&
                    j.at("scheduler_prefilling_slots").as_int() == 0 &&
                    j.at("scheduler_total_cancelled").as_int() >= 1 &&
                    backend.active_in_backend() == 0) {
                    idle_again = true;
                    break;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t_close).count();
        CHECK(idle_again);
        CHECK(elapsed_ms < 1000);
        CHECK(sched.stats().total_cancelled == 1);
        CHECK(sched.stats().active_slots == 0);
        CHECK(backend.active_in_backend() == 0);
        srv.stop();
        sched.stop();
        std::printf("[PASS] End-to-end HttpServer + Scheduler non-streaming TCP disconnect freed GPU slot (%lld ms)\n",
                    static_cast<long long>(elapsed_ms));
    }

    // 13. Speculative accepted-batch accounting: a streaming stop callback that
    //     aborts mid-batch reports only delivered tokens in final stats/usage and
    //     synchronizes finish metadata (cancelled/finish_reason) after stop().
    {
        SpecBatchUsageBackend backend;
        SchedulerConfig cfg;
        cfg.max_batch = 1;
        cfg.pin_pcore = false;
        cfg.burst_coalesce_max_us = 0;
        ContinuousBatchScheduler sched(backend, cfg);
        sched.start();

        ScheduledRequest req;
        req.request_id = "spec-stop-usage";
        req.prompt_ids = {1, 3, 4};
        req.sampling.max_tokens = 64;
        std::vector<int32_t> delivered;
        GenerationStats st;
        sched.submit_and_stream(std::move(req), [&](int32_t tok) {
            delivered.push_back(tok);
            return delivered.size() < 4u; // abort partway through first accepted batch
        }, st);
        sched.stop();

        CHECK(delivered.size() == 4);
        CHECK(delivered[0] == 8100);
        CHECK(delivered[1] == 8101);
        CHECK(delivered[2] == 8102);
        CHECK(delivered[3] == 8103);
        CHECK(st.completion_tokens == 4); // excludes accepted-but-unemitted 8104/8105
        CHECK(st.finish_reason == "stop");
        CHECK(st.cancelled == true);
        CHECK(st.decode_ms >= 0.0);

        // Normal speculative streaming without early stop still reports full usage.
        SpecBatchUsageBackend backend2;
        ContinuousBatchScheduler sched2(backend2, cfg);
        sched2.start();
        ScheduledRequest req2;
        req2.request_id = "spec-normal-usage";
        req2.prompt_ids = {1, 3, 4};
        req2.sampling.max_tokens = 10;
        std::vector<int32_t> delivered2;
        GenerationStats st2;
        sched2.submit_and_stream(std::move(req2), [&](int32_t tok) {
            delivered2.push_back(tok);
            return true;
        }, st2);
        sched2.stop();
        CHECK(delivered2.size() == 10);
        CHECK(st2.completion_tokens == 10);
        CHECK(st2.finish_reason == "length");
        CHECK(st2.cancelled == false);
        std::printf("[PASS] Speculative batch stop accounting excludes un-emitted tokens; normal usage intact\n");
    }

    // 14. Scheduler stop() vs concurrent submit()/compute_prompt_logprobs() enqueue race:
    //     requests must either run or fail visibly, never hang waiting on a drained queue.
    {
        SchedulerConfig cfg;
        cfg.max_batch = 1;
        cfg.pin_pcore = false;
        cfg.burst_coalesce_max_us = 0;
        constexpr int kIterations = 120;
        for (int iter = 0; iter < kIterations; ++iter) {
            auto backend = std::make_shared<MockBatchBackend>(1, 0);
            auto sched = std::make_shared<ContinuousBatchScheduler>(*backend, cfg);
            sched->start();
            auto done = std::make_shared<std::atomic<bool>>(false);
            std::thread submitter([sched, done, iter]() {
                ScheduledRequest req;
                req.request_id = "stop-race-" + std::to_string(iter);
                req.prompt_ids = {1, 3, 4};
                req.sampling.max_tokens = 4;
                auto handle = sched->submit(std::move(req));
                (void)handle->wait();
                done->store(true, std::memory_order_release);
            });
            std::this_thread::yield();
            sched->stop();
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!done->load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            const bool completed = done->load(std::memory_order_acquire);
            if (completed) {
                submitter.join();
            } else {
                submitter.detach();
            }
            CHECK(completed);
        }

        for (int iter = 0; iter < kIterations; ++iter) {
            auto backend = std::make_shared<MockBatchBackend>(1, 0);
            auto sched = std::make_shared<ContinuousBatchScheduler>(*backend, cfg);
            sched->start();
            auto done = std::make_shared<std::atomic<bool>>(false);
            std::thread prober([sched, done]() {
                PromptLogprobsResult out;
                (void)sched->compute_prompt_logprobs({1, 3, 4}, out);
                done->store(true, std::memory_order_release);
            });
            std::this_thread::yield();
            sched->stop();
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!done->load(std::memory_order_acquire) && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            const bool completed = done->load(std::memory_order_acquire);
            if (completed) {
                prober.join();
            } else {
                prober.detach();
            }
            CHECK(completed);
        }

        // After stop(), both entry points fail immediately (never enqueue into a dead scheduler).
        auto backend = std::make_shared<MockBatchBackend>(1, 0);
        auto sched = std::make_shared<ContinuousBatchScheduler>(*backend, cfg);
        sched->start();
        sched->stop();
        ScheduledRequest req;
        req.request_id = "after-stop";
        req.prompt_ids = {1, 2, 3};
        req.sampling.max_tokens = 4;
        auto h = sched->submit(std::move(req));
        GenerationStats st = h->wait();
        CHECK(st.finish_reason == "error");
        CHECK(!st.error.empty());
        PromptLogprobsResult out;
        CHECK(!sched->compute_prompt_logprobs({1, 2, 3}, out));
        CHECK(!out.ok);
        std::printf("[PASS] stop()/submit() and stop()/prompt-logprobs enqueue races never hang\n");
    }

    // 15. submit_and_stream() racing stop() and client cancellation must return promptly
    //     with finalized stats (RequestHandle::stream waits for scheduler finish_slot()).
    {
        SchedulerConfig cfg;
        cfg.max_batch = 1;
        cfg.pin_pcore = false;
        cfg.burst_coalesce_max_us = 0;

        // (a) Active streaming request when stop() is called.
        {
            MockBatchBackend backend(1, 2000);
            std::vector<int32_t> plan;
            for (int t = 0; t < 128; ++t) plan.push_back(9100 + t);
            plan.push_back(2);
            backend.set_plan_for_seed(1500, std::move(plan));
            ContinuousBatchScheduler sched(backend, cfg);
            sched.start();

            std::vector<int32_t> received;
            GenerationStats st;
            std::atomic<bool> got_token{false};
            std::atomic<bool> done{false};
            std::thread client([&]() {
                ScheduledRequest req;
                req.request_id = "stream-stop-race";
                req.prompt_ids = {1, 3, 4};
                req.sampling.seed = 1500;
                req.sampling.max_tokens = 256;
                sched.submit_and_stream(std::move(req), [&](int32_t tok) {
                    received.push_back(tok);
                    got_token.store(true, std::memory_order_release);
                    return true;
                }, st);
                done.store(true, std::memory_order_release);
            });
            const auto token_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!got_token.load(std::memory_order_acquire) &&
                   std::chrono::steady_clock::now() < token_deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            CHECK(got_token.load(std::memory_order_acquire));
            sched.stop();
            const auto done_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!done.load(std::memory_order_acquire) &&
                   std::chrono::steady_clock::now() < done_deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            const bool returned = done.load(std::memory_order_acquire);
            if (returned) client.join(); else client.detach();
            CHECK(returned);
            CHECK(st.finish_reason == "error");
            CHECK(!st.error.empty());
        }

        // (b) Client cancellation mid-stream via is_client_alive().
        {
            MockBatchBackend backend(1, 2000);
            std::vector<int32_t> plan;
            for (int t = 0; t < 128; ++t) plan.push_back(9200 + t);
            plan.push_back(2);
            backend.set_plan_for_seed(1501, std::move(plan));
            ContinuousBatchScheduler sched(backend, cfg);
            sched.start();

            std::vector<int32_t> received;
            GenerationStats st;
            std::atomic<bool> alive{true};
            std::atomic<bool> got_token{false};
            std::atomic<bool> done{false};
            std::thread client([&]() {
                ScheduledRequest req;
                req.request_id = "stream-cancel-stats";
                req.prompt_ids = {1, 3, 4};
                req.sampling.seed = 1501;
                req.sampling.max_tokens = 256;
                sched.submit_and_stream(std::move(req), [&](int32_t tok) {
                    received.push_back(tok);
                    got_token.store(true, std::memory_order_release);
                    return true;
                }, st, [&]() { return alive.load(std::memory_order_acquire); });
                done.store(true, std::memory_order_release);
            });
            const auto token_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!got_token.load(std::memory_order_acquire) &&
                   std::chrono::steady_clock::now() < token_deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            CHECK(got_token.load(std::memory_order_acquire));
            alive.store(false, std::memory_order_release);
            const auto done_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!done.load(std::memory_order_acquire) &&
                   std::chrono::steady_clock::now() < done_deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            const bool returned = done.load(std::memory_order_acquire);
            if (returned) client.join(); else client.detach();
            CHECK(returned);
            sched.stop();
            CHECK(st.cancelled == true);
            CHECK(st.finish_reason == "stop");
            CHECK(st.error.empty());
            CHECK(received.size() >= 1);
            CHECK(st.completion_tokens == static_cast<int32_t>(received.size()));
        }
        std::printf("[PASS] submit_and_stream() stop/cancel races return finalized stats promptly\n");
    }

    // 16. Prefill failure classification propagates client_error through direct and chunked paths.
    {
        SchedulerConfig cfg;
        cfg.max_batch = 1;
        cfg.pin_pcore = false;
        cfg.burst_coalesce_max_us = 0;

        // Direct prefill failure: client-error flag survives to GenerationStats.
        {
            PrefillRejectBackend backend(/*client_error=*/true, /*chunked=*/false);
            ContinuousBatchScheduler sched(backend, cfg);
            sched.start();
            ScheduledRequest req;
            req.request_id = "direct-client-error";
            req.prompt_ids = {1, 2, 3};
            req.sampling.max_tokens = 4;
            GenerationStats st;
            sched.submit_and_stream(std::move(req), [](int32_t) { return true; }, st);
            CHECK(st.finish_reason == "error");
            CHECK(!st.error.empty());
            CHECK(st.client_error);
            sched.stop();
        }
        // Backend/server prefill failure remains a non-client error.
        {
            PrefillRejectBackend backend(/*client_error=*/false, /*chunked=*/false);
            ContinuousBatchScheduler sched(backend, cfg);
            sched.start();
            ScheduledRequest req;
            req.request_id = "direct-server-error";
            req.prompt_ids = {1, 2, 3};
            req.sampling.max_tokens = 4;
            GenerationStats st;
            sched.submit_and_stream(std::move(req), [](int32_t) { return true; }, st);
            CHECK(st.finish_reason == "error");
            CHECK(!st.error.empty());
            CHECK(!st.client_error);
            sched.stop();
        }
        // Chunked prefill failure (>32K solo threshold): flag propagates via cancel_prefilling_slot.
        {
            PrefillRejectBackend backend(/*client_error=*/true, /*chunked=*/true);
            ContinuousBatchScheduler sched(backend, cfg);
            sched.start();
            ScheduledRequest req;
            req.request_id = "chunked-client-error";
            req.prompt_ids.assign(33000, 1);
            req.sampling.max_tokens = 4;
            GenerationStats st;
            sched.submit_and_stream(std::move(req), [](int32_t) { return true; }, st);
            CHECK(st.finish_reason == "error");
            CHECK(!st.error.empty());
            CHECK(st.client_error);
            sched.stop();
        }
        std::printf("[PASS] prefill client_error classification propagates through scheduler\n");
    }

    // 17. Issue #67: Per-chunk prefill yielding (SRPT aging-inversion fix, waiting chunk-size cap,
    //     and SlotDescriptor::ban_tool_calls propagation).
    {
        class PreemptChunkedBackend : public IBatchBackend {
        public:
            explicit PreemptChunkedBackend(int32_t max_b = 4, int chunk_sleep_ms = 15)
                : max_b_(max_b), chunk_sleep_ms_(chunk_sleep_ms) {}

            int32_t max_batch_size() const override { return max_b_; }
            bool supports_chunked_prefill() const override { return true; }

            std::function<void(int32_t chunk_idx, int32_t chunk_offset, int32_t chunk_len)> on_chunk;

            PrefillResult prefill_slot(int32_t,
                                       const std::vector<int32_t>& prompt_ids,
                                       const SamplingParams& sampling,
                                       const std::vector<ImageAttachment>&) override {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    short_prefill_chunk_idx_[sampling.seed] = long_chunks_completed_;
                }
                PrefillResult pr;
                pr.ok = true;
                pr.prompt_tokens = static_cast<int32_t>(prompt_ids.size());
                pr.first_token = 5000 + static_cast<int32_t>(sampling.seed);
                pr.prefill_ms = 0.5;
                return pr;
            }

            PrefillResult prefill_slot_chunk(int32_t,
                                             const std::vector<int32_t>& prompt_ids,
                                             int32_t chunk_offset,
                                             int32_t chunk_len,
                                             bool is_final_chunk,
                                             const SamplingParams&,
                                             const std::vector<ImageAttachment>&) override {
                int32_t my_idx = 0;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    my_idx = long_chunks_started_++;
                    chunk_lens_.push_back(chunk_len);
                }
                if (on_chunk) on_chunk(my_idx, chunk_offset, chunk_len);
                if (chunk_sleep_ms_ > 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(chunk_sleep_ms_));
                }
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    ++long_chunks_completed_;
                }
                PrefillResult pr;
                pr.ok = true;
                pr.prompt_tokens = static_cast<int32_t>(prompt_ids.size());
                pr.next_chunk_offset = std::min<int32_t>(pr.prompt_tokens, chunk_offset + chunk_len);
                pr.prefill_ms = static_cast<double>(chunk_sleep_ms_);
                if (is_final_chunk || pr.next_chunk_offset >= pr.prompt_tokens) {
                    pr.first_token = 2; // EOS so long finishes right after final chunk
                }
                return pr;
            }

            std::vector<BatchStepOutput> step_batch(const std::vector<SlotDescriptor>& active_slots) override {
                std::lock_guard<std::mutex> lk(mu_);
                std::vector<BatchStepOutput> outs;
                outs.reserve(active_slots.size());
                for (const auto& d : active_slots) {
                    ban_tool_calls_seen_[d.sampling.seed] = d.ban_tool_calls;
                    BatchStepOutput o;
                    o.slot_id = d.slot_id;
                    o.token_id = 2; // EOS on step 1
                    outs.push_back(o);
                }
                return outs;
            }

            void free_slot(int32_t) override {}

            int32_t short_prefill_chunk_idx(int64_t seed) const {
                std::lock_guard<std::mutex> lk(mu_);
                auto it = short_prefill_chunk_idx_.find(seed);
                return (it != short_prefill_chunk_idx_.end()) ? it->second : -1;
            }
            int32_t long_chunks_completed() const {
                std::lock_guard<std::mutex> lk(mu_);
                return long_chunks_completed_;
            }
            std::vector<int32_t> chunk_lens() const {
                std::lock_guard<std::mutex> lk(mu_);
                return chunk_lens_;
            }
            bool ban_tool_calls_seen(int64_t seed) const {
                std::lock_guard<std::mutex> lk(mu_);
                auto it = ban_tool_calls_seen_.find(seed);
                return (it != ban_tool_calls_seen_.end()) ? it->second : false;
            }

        private:
            int32_t max_b_;
            int chunk_sleep_ms_;
            mutable std::mutex mu_;
            int32_t long_chunks_started_ = 0;
            int32_t long_chunks_completed_ = 0;
            std::vector<int32_t> chunk_lens_;
            std::unordered_map<int64_t, int32_t> short_prefill_chunk_idx_;
            std::unordered_map<int64_t, bool> ban_tool_calls_seen_;
        };

        // 17a. After advancing >50% of a long chunked prompt under heavy SRPT aging,
        //      late-arriving 1st, 2nd, and 3rd short requests must still preempt within 1 chunk!
        {
            PreemptChunkedBackend backend(/*max_b=*/4, /*chunk_sleep_ms=*/15);
            SchedulerConfig cfg;
            cfg.max_batch = 4;
            cfg.enable_srpt = true;
            cfg.prefill_chunk_tokens = 8192;
            cfg.prefill_token_budget_per_tick = 8192;
            // Aggressive aging: 5M tok/s so 60ms of elapsed wall time from enqueued_us
            // would yield 300k tokens of phantom aging (> entire 262k prompt!) if not reset
            // per chunk via last_progress_us.
            cfg.srpt_aging_tokens_per_sec = 5000000.0;
            cfg.burst_coalesce_max_us = 0;
            cfg.pin_pcore = false;
            ContinuousBatchScheduler sched(backend, cfg);

            std::shared_ptr<RequestHandle> h_s1, h_s2, h_s3;
            std::atomic<bool> s1_submitted{false};
            std::atomic<bool> s23_submitted{false};
            std::atomic<int32_t> s1_trigger_chunk{-1};
            std::atomic<int32_t> s23_trigger_chunk{-1};

            backend.on_chunk = [&](int32_t chunk_idx, int32_t chunk_offset, int32_t /*chunk_len*/) {
                // Once >50% of the 262144-token prompt is already prefilled (>= 131072),
                // submit short #1 during that chunk, and short #2 + #3 during the next chunk.
                if (chunk_offset >= 131072 && !s1_submitted.exchange(true)) {
                    s1_trigger_chunk.store(chunk_idx);
                    ScheduledRequest s1;
                    s1.request_id = "short-1";
                    s1.prompt_ids.assign(32, 7);
                    s1.sampling.seed = 101;
                    s1.sampling.max_tokens = 8;
                    s1.sampling.ban_tool_calls = true;
                    h_s1 = sched.submit(std::move(s1));
                } else if (s1_submitted.load() && chunk_idx > s1_trigger_chunk.load() &&
                           !s23_submitted.exchange(true)) {
                    s23_trigger_chunk.store(chunk_idx);
                    ScheduledRequest s2;
                    s2.request_id = "short-2";
                    s2.prompt_ids.assign(32, 8);
                    s2.sampling.seed = 102;
                    s2.sampling.max_tokens = 8;
                    s2.sampling.ban_tool_calls = false;
                    h_s2 = sched.submit(std::move(s2));

                    ScheduledRequest s3;
                    s3.request_id = "short-3";
                    s3.prompt_ids.assign(48, 9);
                    s3.sampling.seed = 103;
                    s3.sampling.max_tokens = 8;
                    s3.sampling.ban_tool_calls = true;
                    h_s3 = sched.submit(std::move(s3));
                }
            };

            sched.start();
            ScheduledRequest long_req;
            long_req.request_id = "long-chunked";
            long_req.prompt_ids.assign(262144, 42);
            long_req.sampling.seed = 100;
            long_req.sampling.max_tokens = 4;
            auto h_long = sched.submit(std::move(long_req));

            GenerationStats st_long = h_long->wait();
            CHECK(s1_submitted.load() && s23_submitted.load());
            GenerationStats st_s1 = h_s1->wait();
            GenerationStats st_s2 = h_s2->wait();
            GenerationStats st_s3 = h_s3->wait();
            sched.stop();

            CHECK(st_long.error.empty() && st_s1.error.empty() && st_s2.error.empty() && st_s3.error.empty());
            const int32_t total_long_chunks = backend.long_chunks_completed();
            // Short #1 arrived during chunk `s1_trigger_chunk` (completed count = s1_trigger_chunk + 1)
            // and must preempt immediately after that 1 chunk!
            CHECK(backend.short_prefill_chunk_idx(101) == s1_trigger_chunk.load() + 1);
            CHECK(backend.short_prefill_chunk_idx(101) < total_long_chunks);
            // Short #2 and #3 arrived during `s23_trigger_chunk` and must ALSO preempt within 1 chunk!
            CHECK(backend.short_prefill_chunk_idx(102) == s23_trigger_chunk.load() + 1);
            CHECK(backend.short_prefill_chunk_idx(103) == s23_trigger_chunk.load() + 1);
            CHECK(backend.short_prefill_chunk_idx(102) < total_long_chunks);
            CHECK(backend.short_prefill_chunk_idx(103) < total_long_chunks);
            // Verify SlotDescriptor::ban_tool_calls propagated faithfully per request.
            CHECK(backend.ban_tool_calls_seen(101) == true);
            CHECK(backend.ban_tool_calls_seen(102) == false);
            CHECK(backend.ban_tool_calls_seen(103) == true);
        }

        // 17b. When waiting_count_ > 0, step_one_prefill_chunk uses `chunk_sz` instead of `solo_chunk=32768`.
        {
            PreemptChunkedBackend backend(/*max_b=*/1, /*chunk_sleep_ms=*/5);
            SchedulerConfig cfg;
            cfg.max_batch = 1;
            cfg.enable_srpt = true;
            cfg.prefill_chunk_tokens = 8192;
            cfg.prefill_token_budget_per_tick = 8192;
            cfg.burst_coalesce_max_us = 0;
            cfg.pin_pcore = false;
            ContinuousBatchScheduler sched(backend, cfg);

            std::shared_ptr<RequestHandle> h_wait;
            std::atomic<bool> waiter_submitted{false};
            backend.on_chunk = [&](int32_t chunk_idx, int32_t, int32_t) {
                if (chunk_idx == 0 && !waiter_submitted.exchange(true)) {
                    ScheduledRequest w;
                    w.request_id = "waiting-peer";
                    w.prompt_ids.assign(64, 5);
                    w.sampling.seed = 201;
                    w.sampling.max_tokens = 4;
                    h_wait = sched.submit(std::move(w));
                }
            };

            sched.start();
            ScheduledRequest long_req;
            long_req.request_id = "long-with-waiter";
            long_req.prompt_ids.assign(65536, 42);
            long_req.sampling.seed = 200;
            long_req.sampling.max_tokens = 4;
            auto h_long = sched.submit(std::move(long_req));

            (void)h_long->wait();
            CHECK(waiter_submitted.load());
            (void)h_wait->wait();
            sched.stop();

            const auto lens = backend.chunk_lens();
            CHECK(lens.size() >= 2);
            CHECK(lens[0] == 32768); // Chunk 0 ran solo before peer arrived
            CHECK(lens[1] == 8192);  // Chunk 1 dropped to chunk_sz while peer was waiting!
        }

        // 17c. Staggered 15.5K prompts under default SchedulerConfig (kDefaultPrefillChunkTokens=16384):
        //      req 0 must yield to decode right after its solo prefill instead of stacking req 1 back-to-back,
        //      and req 1 must complete single-shot (zero chunk split overhead) then immediately decode together!
        {
            CHECK(kDefaultPrefillChunkTokens == 16384);
            class StaggeredYieldBackend : public IBatchBackend {
            public:
                int32_t max_batch_size() const override { return 4; }
                bool supports_chunked_prefill() const override { return true; }

                std::function<void()> on_req0_prefill_start;

                PrefillResult prefill_slot(int32_t slot_id,
                                           const std::vector<int32_t>& prompt_ids,
                                           const SamplingParams& sampling,
                                           const std::vector<ImageAttachment>&) override {
                    if (sampling.seed == 300 && on_req0_prefill_start) on_req0_prefill_start();
                    std::lock_guard<std::mutex> lk(mu_);
                    slot_seed_[slot_id] = sampling.seed;
                    events_.push_back("pf:" + std::to_string(sampling.seed) + ":" + std::to_string(prompt_ids.size()));
                    PrefillResult r;
                    r.ok = true;
                    r.first_token = 100;
                    return r;
                }

                PrefillResult prefill_slot_chunk(int32_t slot_id,
                                                 const std::vector<int32_t>&,
                                                 int32_t chunk_offset,
                                                 int32_t chunk_len,
                                                 bool is_final,
                                                 const SamplingParams& sampling,
                                                 const std::vector<ImageAttachment>&) override {
                    std::lock_guard<std::mutex> lk(mu_);
                    slot_seed_[slot_id] = sampling.seed;
                    events_.push_back("chunk:" + std::to_string(sampling.seed) + ":" +
                                      std::to_string(chunk_offset) + "+" + std::to_string(chunk_len));
                    PrefillResult r;
                    r.ok = true;
                    r.next_chunk_offset = chunk_offset + chunk_len;
                    if (is_final) r.first_token = 100;
                    return r;
                }

                std::vector<BatchStepOutput> step_batch(const std::vector<SlotDescriptor>& active) override {
                    std::lock_guard<std::mutex> lk(mu_);
                    std::string tag = "dec:";
                    std::vector<BatchStepOutput> out;
                    for (const auto& d : active) {
                        tag += std::to_string(slot_seed_[d.slot_id]) + ",";
                        BatchStepOutput o;
                        o.slot_id = d.slot_id;
                        o.token_id = 101 + d.generated_tokens;
                        out.push_back(o);
                    }
                    events_.push_back(tag);
                    return out;
                }

                void free_slot(int32_t) override {}

                std::vector<std::string> events() const {
                    std::lock_guard<std::mutex> lk(mu_);
                    return events_;
                }

            private:
                mutable std::mutex mu_;
                std::unordered_map<int32_t, int64_t> slot_seed_;
                std::vector<std::string> events_;
            };

            StaggeredYieldBackend backend;
            SchedulerConfig cfg;
            cfg.max_batch = 4;
            cfg.burst_coalesce_max_us = 0;
            cfg.pin_pcore = false;
            ContinuousBatchScheduler sched(backend, cfg);

            std::shared_ptr<RequestHandle> h1;
            std::atomic<bool> r1_sent{false};
            backend.on_req0_prefill_start = [&]() {
                if (!r1_sent.exchange(true)) {
                    ScheduledRequest r1;
                    r1.request_id = "stagger-1";
                    r1.prompt_ids.assign(15461, 2);
                    r1.sampling.seed = 301;
                    r1.sampling.max_tokens = 4;
                    h1 = sched.submit(std::move(r1));
                }
            };

            sched.start();
            ScheduledRequest r0;
            r0.request_id = "stagger-0";
            r0.prompt_ids.assign(15458, 1);
            r0.sampling.seed = 300;
            r0.sampling.max_tokens = 8;
            auto h0 = sched.submit(std::move(r0));

            (void)h0->wait();
            CHECK(r1_sent.load());
            (void)h1->wait();
            sched.stop();

            const auto ev = backend.events();
            // Expected sequence prefix:
            //   [0] pf:300:15458  (req 0 solo prefill)
            //   [1] dec:300,      (req 0 yields to decode BEFORE req 1 starts!)
            //   [2] pf:301:15461  (req 1 single-shot prefill without chunk split overhead)
            //   [3] dec:300,301,  (both decode together immediately!)
            CHECK(ev.size() >= 4);
            CHECK(ev[0] == "pf:300:15458");
            CHECK(ev[1] == "dec:300,");
            CHECK(ev[2] == "pf:301:15461");
            CHECK(ev[3] == "dec:300,301,");
        }
        std::printf("[PASS] Issue #67 + staggered C4: per-chunk prefill yielding (SRPT aging reset + waiting chunk_sz + immediate post-prefill decode yield + ban_tool_calls)\n");
    }

    std::printf("ALL CONTINUOUS BATCHING SCHEDULER TESTS PASSED!\n");
    return 0;
}
