#include "../src/sleep_supervisor.hpp"

#include <cstdlib>

using namespace chonk;
using namespace std::chrono_literals;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

// This binary is its own engine: the supervisor starts it again with --fake-engine.
static int dial(int port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<uint16_t>(port));
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0) return fd;
    ::close(fd);
    return -1;
}

static std::string read_all(int fd) {
    std::string out;
    char buf[4096];
    for (ssize_t n; (n = ::recv(fd, buf, sizeof(buf), 0)) > 0;) out.append(buf, static_cast<size_t>(n));
    return out;
}

static std::string ask(int port, const std::string& head, const std::string& body = "") {
    const int fd = dial(port);
    CHECK(fd >= 0);
    const std::string msg = head + " HTTP/1.1\r\nHost: x\r\nContent-Length: " + std::to_string(body.size()) +
                            (body.size() ? "\r\nAuthorization: Bearer key" : "") + "\r\n\r\n" + body;
    CHECK(::send(fd, msg.data(), msg.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(msg.size()));
    std::string out = read_all(fd);
    ::close(fd);
    return out;
}

static void fake_client(int fd, pid_t self) {
    std::string raw;
    char buf[4096];
    size_t end = std::string::npos;
    size_t need = 0;
    while (end == std::string::npos || raw.size() < end + 4 + need) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) { ::close(fd); return; }
        raw.append(buf, static_cast<size_t>(n));
        if (end == std::string::npos && (end = raw.find("\r\n\r\n")) != std::string::npos) {
            const size_t at = raw.find("Content-Length: ");
            need = at < end ? static_cast<size_t>(std::atoi(raw.c_str() + at + 16)) : 0;
        }
    }
    const std::string body = raw.substr(end + 4);
    if (body == "crash") ::_exit(3);
    std::string out = "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n";
    if (raw.rfind("GET", 0) == 0) out += "engine " + raw.substr(4, raw.find(' ', 4) - 4);
    else out += "pid " + std::to_string(self) + " bytes " + std::to_string(body.size());
    ::send(fd, out.data(), out.size(), MSG_NOSIGNAL);
    if (body == "slow") {
        for (int i = 0; i < 12; ++i) {
            std::this_thread::sleep_for(100ms);
            ::send(fd, " tick", 5, MSG_NOSIGNAL);
        }
    }
    ::close(fd);
}

static int fake_engine(int port) {
    if (std::getenv("FAKE_ENGINE_FAILS")) return 7;
    std::this_thread::sleep_for(150ms); // loading
    const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    const int on = 1;
    ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<uint16_t>(port));
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    CHECK(::bind(lfd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0 && ::listen(lfd, 16) == 0);
    for (;;) {
        const int fd = ::accept(lfd, nullptr, nullptr);
        if (fd >= 0) std::thread(fake_client, fd, ::getpid()).detach();
    }
}

template <class F>
static bool eventually(F f, int ms = 5000) {
    for (int t = 0; t < ms; t += 10) {
        if (f()) return true;
        std::this_thread::sleep_for(10ms);
    }
    return false;
}

static bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) != "--fake-engine") continue;
        for (int k = 1; k + 1 < argc; ++k) {
            if (std::string_view(argv[k]) == "--port") return fake_engine(std::atoi(argv[k + 1]));
        }
    }
    using State = SleepSupervisor::State;
    const std::string chat = "POST /v1/chat/completions";
    SleepSupervisorOptions o;
    o.host = "127.0.0.1";
    o.port = 0;
    o.idle_ms = 500;
    o.exe = argv[0];
    o.engine_args = {argv[0], "--fake-engine"};
    o.api_key = "key";

    {
        SleepSupervisor s(o);
        std::atomic<bool> stop{false};
        int rc = -1;
        std::thread t([&]() { rc = s.run(stop); });
        CHECK(eventually([&]() { return s.bound_port() > 0; }));
        const int port = s.bound_port();

        // The model is loaded at startup; until then health says so, and an early request waits for it.
        CHECK(has(ask(port, "GET /health"), " 503 "));
        CHECK(has(ask(port, chat, "hello"), "bytes 5"));
        CHECK(s.starts() == 1);
        CHECK(has(ask(port, "GET /health"), "engine /health"));

        // A body larger than the first read arrives whole.
        CHECK(has(ask(port, chat, std::string(3000000, 'x')), "bytes 3000000"));

        // Polling does not keep the model awake.
        const pid_t first = s.engine_pid();
        CHECK(eventually([&]() {
            ask(port, "GET /health");
            ask(port, "GET /metrics");
            return s.state() == State::Asleep;
        }));
        CHECK(::kill(first, 0) != 0 && errno == ESRCH);

        // Asleep: answered without waking. An unauthorized request or an unknown path does not wake either.
        CHECK(has(ask(port, "GET /health"), "asleep"));
        CHECK(has(ask(port, "GET /metrics"), "engine /metrics"));
        CHECK(has(ask(port, "GET /metrics?format=json"), "engine /metrics?format=json"));
        CHECK(has(ask(port, "GET /v1/models"), " 401 "));
        CHECK(has(ask(port, "GET /v1/models", " "), "engine /v1/models"));
        CHECK(has(ask(port, "POST /v1/chat/completions"), " 401 "));
        CHECK(has(ask(port, "GET /nothing"), " 404 "));
        CHECK(has(ask(port, "OPTIONS /v1/chat/completions"), " 204 "));
        std::this_thread::sleep_for(100ms);
        CHECK(s.state() == State::Asleep && s.starts() == 1);

        // Requests that arrive together wake it once.
        std::vector<std::thread> many;
        std::atomic<int> good{0};
        for (int i = 0; i < 8; ++i) many.emplace_back([&]() { good += has(ask(port, chat, "hi"), "bytes 2"); });
        for (auto& m : many) m.join();
        CHECK(good == 8 && s.starts() == 2);

        // A request longer than the idle time is not cut.
        CHECK(has(ask(port, chat, "slow"), "tick tick tick tick tick tick tick tick tick tick tick tick"));

        // An endpoint the supervisor does not know counts as use too, and wakes the model.
        CHECK(has(ask(port, "POST /v1/new", "slow"), "tick tick tick tick tick tick tick tick tick tick tick tick"));
        CHECK(eventually([&]() { return s.state() == State::Asleep; }));
        CHECK(has(ask(port, "POST /v1/new", "hi"), "bytes 2"));
        CHECK(s.starts() == 3);

        // An engine that dies is started again by the next request.
        ask(port, chat, "crash");
        CHECK(eventually([&]() { return s.state() == State::Asleep; }));
        CHECK(has(ask(port, chat, "back"), "bytes 4"));
        CHECK(s.starts() == 4);

        // Stopping the server stops the engine, also with a silent client connected.
        const pid_t last = s.engine_pid();
        const int silent = dial(port);
        stop = true;
        t.join();
        ::close(silent);
        CHECK(rc == 0);
        CHECK(::kill(last, 0) != 0 && errno == ESRCH);
    }

    // A model that cannot be loaded at startup ends the server, as it does without the option.
    {
        ::setenv("FAKE_ENGINE_FAILS", "1", 1);
        SleepSupervisor s(o);
        std::atomic<bool> stop{false};
        CHECK(s.run(stop) == 1);
    }
    std::printf("test_sleep_supervisor: ALL PASSED\n");
    return 0;
}
