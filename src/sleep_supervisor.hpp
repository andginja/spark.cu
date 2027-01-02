#pragma once
// --sleep-idle-seconds N: give the unified memory back while nobody uses the model.
//
// The process that owns the public port loads no model. It runs the engine as a child process on a loopback port and
// forwards connections to it. After N seconds without an inference request the child is stopped, so the driver returns
// every byte, and the next inference request starts it again. Health, model list and metrics are answered while the
// engine is down and do not wake it. HttpServer closes each connection after one response, so one proxied connection
// is one request.
//
// Host-only (POSIX sockets, no CUDA): a parent that had touched CUDA would keep a context, and its memory, alive.

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

extern char** environ;

namespace chonk {

struct SleepSupervisorOptions {
    std::string host = "0.0.0.0";
    int port = 8091;
    int idle_ms = 900000;
    int stop_timeout_ms = 30000;       // SIGTERM to SIGKILL
    int read_timeout_ms = 30000;       // request head from the client
    std::string exe = "/proc/self/exe";
    std::vector<std::string> engine_args; // without --host, --port and --sleep-idle-seconds
    std::string api_key;
};

class SleepSupervisor {
public:
    enum class State { Asleep, Loading, Awake, Stopping };

    explicit SleepSupervisor(SleepSupervisorOptions opts) : opts_(std::move(opts)) {}
    SleepSupervisor(const SleepSupervisor&) = delete;
    SleepSupervisor& operator=(const SleepSupervisor&) = delete;

    // Serves until stop becomes true. Returns 0, or 1 when the port cannot be bound or the first load fails.
    int run(const std::atomic<bool>& stop) {
        std::string err;
        if (!listen_public(&err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        std::thread acceptor(&SleepSupervisor::accept_loop, this);
        int rc = 0;
        bool first_load = true;
        {
            std::lock_guard<std::mutex> lk(mu_);
            wake_wanted_ = true;
        }
        // Only this thread spawns: PR_SET_PDEATHSIG in the child follows the thread that created it.
        while (!stop.load(std::memory_order_relaxed)) {
            step();
            if (first_load && state() == State::Awake) first_load = false;
            if (first_load && load_failures() > 0) {
                rc = 1;
                break;
            }
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait_for(lk, std::chrono::milliseconds(20));
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            closing_ = true;
        }
        cv_.notify_all();
        ::shutdown(listen_fd_, SHUT_RDWR);
        acceptor.join();
        ::close(listen_fd_);
        stop_engine();
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this]() { return connections_ == 0; });
        return rc;
    }

    State state() const {
        std::lock_guard<std::mutex> lk(mu_);
        return state_;
    }
    int bound_port() const { return bound_port_.load(); }
    int starts() const { return starts_.load(); }
    pid_t engine_pid() const { return pid_.load(); }

private:
    using Clock = std::chrono::steady_clock;

    struct Head {
        std::string raw; // everything read so far: the head and possibly the start of the body
        std::string method;
        std::string path;
        std::string query;
        std::string authorization;
        std::string x_api_key;
        bool accepts_json = false;
    };

    uint64_t load_failures() const {
        std::lock_guard<std::mutex> lk(mu_);
        return load_failures_;
    }

    bool is_closing() const {
        std::lock_guard<std::mutex> lk(mu_);
        return closing_;
    }

    // ---- engine process (owner thread only) ------------------------------------------------------------------

    void step() {
        switch (state()) {
            case State::Asleep: {
                bool wake = false;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    wake = wake_wanted_;
                    wake_wanted_ = false;
                }
                if (wake) start_engine();
                break;
            }
            case State::Loading:
                if (engine_exited()) {
                    std::fprintf(stderr, "[spark.cu] The engine ended while loading the model.\n");
                    std::lock_guard<std::mutex> lk(mu_);
                    ++load_failures_;
                    state_ = State::Asleep;
                    cv_.notify_all();
                } else if (http_get("/health").find(" 200 ") != std::string::npos) {
                    std::printf("[spark.cu] Awake after %.1f s.\n", ms_since(load_started_) / 1000.0);
                    std::fflush(stdout);
                    std::lock_guard<std::mutex> lk(mu_);
                    last_used_ = Clock::now();
                    state_ = State::Awake;
                    cv_.notify_all();
                }
                break;
            case State::Awake: {
                if (engine_exited()) {
                    std::fprintf(stderr, "[spark.cu] The engine ended; the next request starts it again.\n");
                    set_state(State::Asleep);
                    break;
                }
                if (!idle()) break;
                std::string models = http_get("/v1/models");
                std::string metrics = http_get("/metrics");
                std::string metrics_json = http_get("/metrics?format=json");
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (active_ > 0 || ms_since(last_used_) < opts_.idle_ms) break; // a request came in meanwhile
                    models_ = std::move(models);
                    metrics_ = std::move(metrics);
                    metrics_json_ = std::move(metrics_json);
                    state_ = State::Stopping;
                }
                stop_engine();
                std::printf("[spark.cu] Asleep after %d s without a request.\n", opts_.idle_ms / 1000);
                std::fflush(stdout);
                set_state(State::Asleep);
                break;
            }
            case State::Stopping: break; // stop_engine() blocks the owner thread, so it never sees this
        }
    }

    bool idle() const {
        std::lock_guard<std::mutex> lk(mu_);
        return active_ == 0 && ms_since(last_used_) >= opts_.idle_ms;
    }

    void set_state(State s) {
        std::lock_guard<std::mutex> lk(mu_);
        state_ = s;
        cv_.notify_all();
    }

    void start_engine() {
        // Another process can take the port before the engine binds it. That counts as a failed load; the next request retries.
        engine_port_ = free_loopback_port();
        std::vector<std::string> args = opts_.engine_args;
        for (const std::string& a : {std::string("--host"), std::string("127.0.0.1"), std::string("--port"),
                                     std::to_string(engine_port_), std::string("--sleep-child")}) {
            args.push_back(a);
        }
        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (std::string& a : args) argv.push_back(a.data());
        argv.push_back(nullptr);

        pid_t pid = -1;
        const int rc = engine_port_ > 0 ? ::posix_spawn(&pid, opts_.exe.c_str(), nullptr, nullptr, argv.data(), environ)
                                        : EADDRNOTAVAIL;
        std::lock_guard<std::mutex> lk(mu_);
        if (rc != 0) {
            std::fprintf(stderr, "[spark.cu] Cannot start the engine: %s\n", std::strerror(rc));
            ++load_failures_;
        } else {
            pid_.store(pid);
            ++starts_;
            load_started_ = Clock::now();
            state_ = State::Loading;
        }
        cv_.notify_all();
    }

    bool engine_exited() {
        const pid_t pid = pid_.load();
        if (pid <= 0) return true;
        if (::waitpid(pid, nullptr, WNOHANG) == 0) return false;
        pid_.store(-1);
        return true;
    }

    void stop_engine() {
        const pid_t pid = pid_.load();
        if (pid <= 0) return;
        ::kill(pid, SIGTERM);
        const auto t0 = Clock::now();
        while (!engine_exited()) {
            if (ms_since(t0) >= opts_.stop_timeout_ms) {
                ::kill(pid, SIGKILL);
                ::waitpid(pid, nullptr, 0);
                pid_.store(-1);
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }

    // ---- connections -----------------------------------------------------------------------------------------

    void accept_loop() {
        for (;;) {
            const int fd = ::accept(listen_fd_, nullptr, nullptr);
            if (fd < 0) {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (closing_) return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10)); // no busy loop on a lasting error
                continue;
            }
            tune(fd);
            {
                std::lock_guard<std::mutex> lk(mu_);
                ++connections_;
            }
            const auto done = [this, fd]() {
                ::close(fd);
                std::lock_guard<std::mutex> lk(mu_);
                --connections_;
                cv_.notify_all();
            };
            try {
                std::thread([this, fd, done]() {
                    try {
                        handle(fd);
                    } catch (...) {
                        // A failed allocation in one connection must not end the supervisor.
                    }
                    done();
                }).detach();
            } catch (const std::system_error&) {
                done(); // no thread to be had: this client is dropped, the server stays
            }
        }
    }

    void handle(int fd) {
        Head head;
        if (!read_head(fd, head)) {
            reply(fd, "400 Bad Request", error_json("malformed HTTP request", "invalid_request_error"));
            return;
        }
        if (!needs_engine(head)) {
            // Forwarded while the engine is up, without counting as use; answered here otherwise.
            if (state() == State::Awake && forward(fd, head)) return;
            answer_without_engine(fd, head);
            return;
        }
        if (!authorized(head)) {
            reply(fd, "401 Unauthorized",
                  error_json("Invalid or missing API key", "authentication_error"), "WWW-Authenticate: Bearer\r\n");
            return;
        }
        if (!begin_use()) {
            reply(fd, "503 Service Unavailable", error_json("the model could not be loaded", "server_error"),
                  "Retry-After: 5\r\n");
            return;
        }
        const bool sent = forward(fd, head);
        {
            std::lock_guard<std::mutex> lk(mu_);
            --active_;
            last_used_ = Clock::now();
        }
        if (!sent) reply(fd, "502 Bad Gateway", error_json("the engine did not answer", "server_error"));
    }

    // Every POST, also one this file does not know: the engine must not be stopped in the middle of a new endpoint.
    static bool needs_engine(const Head& h) { return h.method == "POST"; }

    // Waits until the engine is up and counts the request as use; false when a load failed or the server is closing.
    bool begin_use() {
        std::unique_lock<std::mutex> lk(mu_);
        const uint64_t failures = load_failures_;
        while (state_ != State::Awake) {
            if (closing_ || load_failures_ != failures) return false;
            if (state_ != State::Loading) wake_wanted_ = true;
            cv_.notify_all();
            cv_.wait_for(lk, std::chrono::milliseconds(100));
        }
        if (closing_) return false;
        ++active_;
        return true;
    }

    void answer_without_engine(int fd, const Head& h) {
        if (h.method == "OPTIONS") {
            reply(fd, "204 No Content", "", "", "text/plain");
            return;
        }
        if (h.method == "GET" && h.path == "/health") {
            if (state() == State::Loading) {
                reply(fd, "503 Service Unavailable", "{\"status\":\"loading\",\"ready\":false}");
            } else {
                reply(fd, "200 OK", "{\"status\":\"asleep\",\"ready\":true}");
            }
            return;
        }
        std::string saved;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (h.method == "GET" && h.path == "/v1/models") saved = models_;
            if (h.method == "GET" && h.path == "/metrics") {
                saved = h.accepts_json || h.query.find("format=json") != std::string::npos ? metrics_json_ : metrics_;
            }
        }
        if (h.path == "/v1/models" && !authorized(h)) {
            reply(fd, "401 Unauthorized",
                  error_json("Invalid or missing API key", "authentication_error"), "WWW-Authenticate: Bearer\r\n");
        } else if (!saved.empty()) {
            send_all(fd, saved);
        } else if (h.method == "GET" && (h.path == "/v1/models" || h.path == "/metrics")) {
            reply(fd, "503 Service Unavailable", error_json("the model is loading", "server_error"),
                  "Retry-After: 5\r\n");
        } else {
            reply(fd, "404 Not Found", error_json("Unknown endpoint", "not_found_error"));
        }
    }

    // False when nothing reached the client yet, so the caller can still answer.
    bool forward(int client, const Head& head) {
        const int up = connect_loopback(engine_port_.load());
        if (up < 0) return false;
        tune(up);
        bool answered = false;
        if (send_all(up, head.raw)) {
            std::vector<char> buf(64 * 1024);
            for (;;) {
                pollfd p[2] = {{client, POLLIN, 0}, {up, POLLIN, 0}};
                if (::poll(p, 2, -1) < 0) {
                    if (errno == EINTR) continue;
                    break;
                }
                if (p[1].revents != 0) {
                    const ssize_t n = ::recv(up, buf.data(), buf.size(), 0);
                    if (n <= 0) break;
                    answered = true;
                    if (!send_all(client, std::string_view(buf.data(), static_cast<size_t>(n)))) break;
                }
                if (p[0].revents != 0) {
                    // End of stream is a client that left: closing our side lets the engine cancel the request.
                    const ssize_t n = ::recv(client, buf.data(), buf.size(), 0);
                    if (n <= 0) {
                        answered = true;
                        break;
                    }
                    if (!send_all(up, std::string_view(buf.data(), static_cast<size_t>(n)))) break;
                }
            }
        }
        ::close(up);
        return answered;
    }

    bool authorized(const Head& h) const {
        if (opts_.api_key.empty()) return true;
        std::string_view v = h.authorization;
        if (v.size() > 7 && lower(v.substr(0, 6)) == "bearer" && (v[6] == ' ' || v[6] == '\t')) {
            if (same(trim(v.substr(7)), opts_.api_key)) return true;
        }
        return same(h.x_api_key, opts_.api_key);
    }

    // ---- small HTTP and socket helpers -----------------------------------------------------------------------

    bool read_head(int fd, Head& h) const {
        const auto t0 = Clock::now();
        char buf[8192];
        size_t end = std::string::npos;
        while ((end = h.raw.find("\r\n\r\n")) == std::string::npos) {
            if (h.raw.size() > 64 * 1024 || ms_since(t0) >= opts_.read_timeout_ms || is_closing()) return false;
            pollfd p{fd, POLLIN, 0};
            if (::poll(&p, 1, 100) <= 0) continue;
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) return false;
            h.raw.append(buf, static_cast<size_t>(n));
        }
        const std::string_view text(h.raw.data(), end);
        size_t eol = std::min(text.find("\r\n"), text.size());
        const std::string_view line = text.substr(0, eol);
        const size_t a = line.find(' ');
        const size_t b = a == std::string_view::npos ? a : line.find(' ', a + 1);
        if (b == std::string_view::npos) return false;
        h.method = std::string(line.substr(0, a));
        const std::string_view target = line.substr(a + 1, b - a - 1);
        const size_t q = target.find('?');
        h.path = std::string(target.substr(0, q));
        if (q != std::string_view::npos) h.query = std::string(target.substr(q + 1));
        while (eol < text.size()) {
            const size_t start = eol + 2;
            eol = std::min(text.find("\r\n", start), text.size());
            const std::string_view field = text.substr(start, eol - start);
            const size_t colon = field.find(':');
            if (colon == std::string_view::npos) continue;
            const std::string name = lower(field.substr(0, colon));
            const std::string value(trim(field.substr(colon + 1)));
            if (name == "authorization") h.authorization = value;
            else if (name == "x-api-key") h.x_api_key = value;
            else if (name == "accept") h.accepts_json = value.find("application/json") != std::string::npos;
        }
        return true;
    }

    static void reply(int fd, const char* status, const std::string& body, const std::string& extra = "",
                      const char* type = "application/json") {
        send_all(fd, std::string("HTTP/1.1 ") + status + "\r\nContent-Type: " + type +
                         "\r\nContent-Length: " + std::to_string(body.size()) + "\r\n" + extra +
                         "Access-Control-Allow-Origin: *\r\n"
                         "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, "
                         "anthropic-beta\r\n"
                         "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                         "Connection: close\r\n\r\n" + body);
    }

    static std::string error_json(const char* message, const char* type) {
        return std::string("{\"error\":{\"message\":\"") + message + "\",\"type\":\"" + type + "\"}}";
    }

    // The whole raw response of the engine, or "" when it does not answer.
    std::string http_get(const std::string& target) const {
        const int fd = connect_loopback(engine_port_.load());
        if (fd < 0) return "";
        std::string out;
        std::string auth = opts_.api_key.empty() ? "" : "Authorization: Bearer " + opts_.api_key + "\r\n";
        if (send_all(fd, "GET " + target + " HTTP/1.1\r\nHost: 127.0.0.1\r\n" + auth + "\r\n")) {
            char buf[8192];
            for (;;) {
                pollfd p{fd, POLLIN, 0};
                if (::poll(&p, 1, 2000) <= 0) {
                    out.clear();
                    break;
                }
                const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) break;
                out.append(buf, static_cast<size_t>(n));
            }
        }
        ::close(fd);
        return out;
    }

    bool listen_public(std::string* err) {
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(opts_.port));
        const std::string host = opts_.host.empty() ? "0.0.0.0" : opts_.host;
        const int on = 1;
        if (listen_fd_ >= 0) {
            ::fcntl(listen_fd_, F_SETFD, FD_CLOEXEC);
            ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
        }
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            *err = "Invalid bind host IPv4 address: " + host;
        } else if (listen_fd_ < 0 || ::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 ||
                   ::listen(listen_fd_, 128) < 0) {
            *err = "Cannot listen on " + host + ":" + std::to_string(opts_.port) + ": " + std::strerror(errno);
        } else {
            bound_port_.store(port_of(listen_fd_));
            return true;
        }
        if (listen_fd_ >= 0) ::close(listen_fd_);
        return false;
    }

    static int port_of(int fd) {
        sockaddr_in a{};
        socklen_t len = sizeof(a);
        return ::getsockname(fd, reinterpret_cast<sockaddr*>(&a), &len) == 0 ? ntohs(a.sin_port) : -1;
    }

    static int free_loopback_port() {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        int port = -1;
        if (fd >= 0 && ::bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0) port = port_of(fd);
        if (fd >= 0) ::close(fd);
        return port;
    }

    static int connect_loopback(int port) {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return -1;
        ::fcntl(fd, F_SETFD, FD_CLOEXEC);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons(static_cast<uint16_t>(port));
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0) return fd;
        ::close(fd);
        return -1;
    }

    static void tune(int fd) {
        const int on = 1;
        ::fcntl(fd, F_SETFD, FD_CLOEXEC);
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on));
#ifdef SO_NOSIGPIPE
        ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on));
#endif
    }

    static bool send_all(int fd, std::string_view data) {
#ifdef MSG_NOSIGNAL
        constexpr int kFlags = MSG_NOSIGNAL;
#else
        constexpr int kFlags = 0;
#endif
        while (!data.empty()) {
            const ssize_t n = ::send(fd, data.data(), data.size(), kFlags);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            data.remove_prefix(static_cast<size_t>(n));
        }
        return true;
    }

    static std::string lower(std::string_view s) {
        std::string out(s);
        for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return out;
    }

    static std::string_view trim(std::string_view s) {
        while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
        while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
        return s;
    }

    static bool same(std::string_view a, std::string_view b) {
        if (a.size() != b.size()) return false;
        unsigned char diff = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            diff = static_cast<unsigned char>(diff | (static_cast<unsigned char>(a[i]) ^ static_cast<unsigned char>(b[i])));
        }
        return diff == 0;
    }

    static double ms_since(Clock::time_point t) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
    }

    SleepSupervisorOptions opts_;
    int listen_fd_ = -1;
    std::atomic<int> bound_port_{-1};
    std::atomic<int> engine_port_{-1};
    std::atomic<int> starts_{0};
    std::atomic<pid_t> pid_{-1};

    mutable std::mutex mu_;
    std::condition_variable cv_;
    State state_ = State::Asleep;
    bool wake_wanted_ = false;
    bool closing_ = false;
    int active_ = 0;      // inference requests running in the engine
    int connections_ = 0; // client connections of any kind
    uint64_t load_failures_ = 0;
    Clock::time_point last_used_ = Clock::now();
    Clock::time_point load_started_ = Clock::now();
    std::string models_, metrics_, metrics_json_; // raw responses kept from just before the last sleep
};

} // namespace chonk
