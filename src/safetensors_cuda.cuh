#pragma once

#include "env_utils.hpp"
#include "safetensors.hpp"

#include <cuda_runtime.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>
#include <string>

namespace chonk {
namespace load_io {

struct PinnedStage {
    uint8_t* ptr = nullptr;
    size_t cap = 0;
    std::mutex mu;
    uint8_t* get(size_t n) {
        std::lock_guard<std::mutex> lk(mu);
        if (cap < n) {
            if (ptr) cudaFreeHost(ptr);
            ptr = nullptr;
            cap = 0;
            if (cudaHostAlloc(&ptr, n, cudaHostAllocDefault) == cudaSuccess) cap = n;
            else ptr = nullptr;
        }
        return ptr;
    }
    void release() {
        std::lock_guard<std::mutex> lk(mu);
        if (ptr) { cudaFreeHost(ptr); ptr = nullptr; }
        cap = 0;
    }
    ~PinnedStage() { if (ptr) cudaFreeHost(ptr); }
};

inline PinnedStage& pinned_stage() {
    // One staging buffer per host thread: the background vision loader reads
    // concurrently with the main engine loader and must not share the buffer.
    static thread_local PinnedStage s;
    return s;
}

// Persistent worker pool for parallel pread of non-MoE tensors (avoids per-tensor thread spawn overhead).
struct PreadPool {
    std::mutex mu;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    std::vector<std::thread> threads;
    uint64_t gen = 1;
    bool stop = false;
    int n_workers = 0;
    int job_fd = -1;
    uint64_t job_off = 0;
    uint8_t* job_dst = nullptr;
    size_t job_len = 0;
    size_t chunk_size = 0;
    std::atomic<size_t> next_chunk{0};
    std::atomic<bool> job_failed{false};
    int done_count = 0;

    explicit PreadPool(int n) : n_workers(std::max(1, n)) {
        spawn_locked();
    }
    void spawn_locked() {
        if (!threads.empty()) return;
        stop = false;
        const uint64_t start_gen = gen;
        threads.reserve(static_cast<size_t>(n_workers));
        for (int i = 0; i < n_workers; ++i) {
            threads.emplace_back([this, start_gen]() { worker(start_gen); });
        }
    }
    void release() {
        std::vector<std::thread> to_join;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (threads.empty()) return;
            stop = true;
            ++gen;
            to_join.swap(threads);
        }
        cv_start.notify_all();
        for (auto& t : to_join) {
            if (t.joinable()) t.join();
        }
    }
    ~PreadPool() { release(); }
    void worker(uint64_t seen) {
        for (;;) {
            int fd = -1;
            uint64_t off = 0;
            uint8_t* dst = nullptr;
            size_t len = 0, cs = 0;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_start.wait(lk, [&]() { return stop || gen != seen; });
                if (stop) return;
                seen = gen;
                fd = job_fd; off = job_off; dst = job_dst; len = job_len; cs = chunk_size;
            }
            const size_t n_chunks = (len + cs - 1) / cs;
            for (;;) {
                const size_t ci = next_chunk.fetch_add(1, std::memory_order_relaxed);
                if (ci >= n_chunks) break;
                if (job_failed.load(std::memory_order_relaxed)) break;
                const size_t c_off = ci * cs;
                const size_t c_len = std::min(cs, len - c_off);
                size_t done = 0;
                while (done < c_len) {
                    const ssize_t r = ::pread(fd, dst + c_off + done, c_len - done,
                                              static_cast<off_t>(off + c_off + done));
                    if (r <= 0) { job_failed.store(true, std::memory_order_relaxed); break; }
                    done += static_cast<size_t>(r);
                }
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                if (++done_count == n_workers) cv_done.notify_one();
            }
        }
    }
    bool read_all(int fd, uint64_t off, uint8_t* dst, size_t len, size_t max_chunk) {
        std::unique_lock<std::mutex> lk(mu);
        if (threads.empty()) spawn_locked();
        job_fd = fd; job_off = off; job_dst = dst; job_len = len;
        size_t cs = (len + static_cast<size_t>(n_workers) - 1) / static_cast<size_t>(n_workers);
        const size_t min_chunk = 64ULL << 10;
        if (cs < min_chunk) cs = min_chunk;
        if (cs > max_chunk) cs = max_chunk;
        if (cs == 0) cs = 1;
        chunk_size = cs;
        next_chunk.store(0, std::memory_order_relaxed);
        job_failed.store(false, std::memory_order_relaxed);
        done_count = 0;
        ++gen;
        cv_start.notify_all();
        cv_done.wait(lk, [&]() { return done_count == n_workers; });
        return !job_failed.load(std::memory_order_relaxed);
    }
};

inline uint64_t loader_thread_hash() {
    return static_cast<uint64_t>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
}
inline const uint64_t kMainLoaderThread = loader_thread_hash();
inline bool is_main_loader_thread() {
    return loader_thread_hash() == kMainLoaderThread;
}

// Double-buffered fixed-size pinned chunks for giant tensors (tok_embeddings / lm_head).
// Allocating a 1.6 GiB PinnedStage via cudaHostAlloc costs ~0.5 s on GB10; chunking avoids it.
struct BigCopyBufs {
    uint8_t* buf[2] = {nullptr, nullptr};
    size_t cap = 0;
    cudaEvent_t ev[2] = {nullptr, nullptr};
    bool pending[2] = {false, false};
    ~BigCopyBufs() { release(); }
    void release() {
        for (int i = 0; i < 2; ++i) {
            if (pending[i] && ev[i]) { cudaEventSynchronize(ev[i]); pending[i] = false; }
            if (ev[i]) { cudaEventDestroy(ev[i]); ev[i] = nullptr; }
            if (buf[i]) { cudaFreeHost(buf[i]); buf[i] = nullptr; }
        }
        cap = 0;
    }
    bool ensure(size_t n) {
        if (cap >= n) return true;
        for (int i = 0; i < 2; ++i) {
            if (pending[i] && ev[i]) { cudaEventSynchronize(ev[i]); pending[i] = false; }
            if (buf[i]) { cudaFreeHost(buf[i]); buf[i] = nullptr; }
            if (cudaHostAlloc(&buf[i], n, cudaHostAllocDefault) != cudaSuccess) {
                buf[i] = nullptr;
                return false;
            }
            if (!ev[i] && cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming) != cudaSuccess) {
                ev[i] = nullptr;
                return false;
            }
        }
        cap = n;
        return true;
    }
};

inline BigCopyBufs& big_copy_bufs() {
    static thread_local BigCopyBufs s;
    return s;
}

inline PreadPool& pread_pool() {
    // Per-thread pool so the background vision loader never queues behind the
    // main loader's tensor jobs. Background threads use a smaller pool.
    const int n = std::max(1, env_int("CHONK_PREAD_THREADS", 128));
    const int n_bg = std::max(1, std::min(n, env_int("CHONK_PREAD_THREADS_BG", 16)));
    static thread_local PreadPool p(is_main_loader_thread() ? n : n_bg);
    return p;
}

inline bool pread_exact(int fd, uint64_t off, uint8_t* dst, size_t len) {
    size_t done = 0;
    while (done < len) {
        const ssize_t r = ::pread(fd, dst + done, len - done, static_cast<off_t>(off + done));
        if (r <= 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

// Small reads stay on the calling thread; larger ones are chunked across the PreadPool.
inline bool pread_into(int fd, uint64_t off, uint8_t* dst, size_t len) {
    static const size_t max_chunk =
        static_cast<size_t>(std::max(64, env_int("CHONK_PREAD_CHUNK_KB", 512))) << 10;
    if (len <= (256ULL << 10)) return pread_exact(fd, off, dst, len);
    return pread_pool().read_all(fd, off, dst, len, max_chunk);
}

// Reclaim per-thread pinned staging buffers (~256 MiB) and idle pread worker threads
// right after model loading completes so they do not linger during long-running serving.
inline void release_loader_resources() {
    pinned_stage().release();
    big_copy_bufs().release();
    pread_pool().release();
}

}  // namespace load_io

namespace detail {

inline bool safetensor_prefault_enabled() {
    static const bool enabled = [] {
        bool driver_mode = false;
#if defined(__linux__) && defined(__aarch64__)
        std::ifstream params("/proc/driver/nvidia/params");
        std::string line;
        while (std::getline(params, line)) {
            if (line == "CoherentGPUMemoryMode: \"driver\"") {
                driver_mode = true;
                break;
            }
        }
#endif
        return env_bool("CHONK_SAFETENSORS_PREFAULT", driver_mode);
    }();
    return enabled;
}

}  // namespace detail

inline cudaError_t prefault_safetensor_region(const void* data, size_t nbytes, const char* label) {
    if (nbytes == 0 || !detail::safetensor_prefault_enabled()) return cudaSuccess;
    // The file can be in the page cache before this process has CPU PTEs.
    // Populate them before the GPU touches the mapping in driver mode.
    int error = ENOSYS;
#ifdef MADV_POPULATE_READ
    static const auto page_size = static_cast<uintptr_t>(getpagesize());
    const auto address = reinterpret_cast<uintptr_t>(data);
    const auto page_offset = address % page_size;
    if (madvise(reinterpret_cast<void*>(address - page_offset),
                nbytes + page_offset, MADV_POPULATE_READ) == 0)
        error = 0;
    else
        error = errno;
#endif
    if (error != 0) {
        std::fprintf(stderr, "MADV_POPULATE_READ failed for safetensor '%s': %s\n",
                     label ? label : "", std::strerror(error));
        return cudaErrorOperatingSystem;
    }
    return cudaSuccess;
}

inline cudaError_t copy_safetensor_to_device(void* dst, const TensorView& tensor,
                                             std::optional<cudaStream_t> stream = std::nullopt) {
    // Giant tensors (e.g. tok_embeddings.weight, output.weight ~1.6 GB): stream through two
    // fixed 32 MiB pinned chunks instead of growing PinnedStage to 1.6 GB (cudaHostAlloc slow).
    static const size_t big_thresh =
        static_cast<size_t>(std::max(0, env_int("CHONK_BIG_COPY_MB", 192))) << 20;
    static const size_t big_chunk =
        static_cast<size_t>(std::max(1, env_int("CHONK_BIG_COPY_CHUNK_MB", 32))) << 20;
    if (tensor.shard_fd >= 0 && !stream.has_value() && tensor.nbytes > big_thresh) {
        auto& bb = load_io::big_copy_bufs();
        if (bb.ensure(big_chunk)) {
            for (size_t off = 0, bi = 0; off < tensor.nbytes; off += big_chunk, bi ^= 1) {
                const size_t len = std::min(big_chunk, tensor.nbytes - off);
                if (bb.pending[bi]) {
                    if (cudaEventSynchronize(bb.ev[bi]) != cudaSuccess) return cudaErrorUnknown;
                    bb.pending[bi] = false;
                }
                if (!load_io::pread_into(tensor.shard_fd, tensor.file_offset + off, bb.buf[bi], len)) {
                    return cudaErrorUnknown;
                }
                if (cudaMemcpyAsync(static_cast<uint8_t*>(dst) + off, bb.buf[bi], len,
                                    cudaMemcpyHostToDevice, 0) != cudaSuccess) {
                    return cudaErrorUnknown;
                }
                if (cudaEventRecord(bb.ev[bi], 0) != cudaSuccess) return cudaErrorUnknown;
                bb.pending[bi] = true;
            }
            for (int i = 0; i < 2; ++i) {
                if (!bb.pending[i]) continue;
                const cudaError_t we = cudaEventSynchronize(bb.ev[i]);
                bb.pending[i] = false;
                if (we != cudaSuccess) return we;
            }
            return cudaSuccess;
        }
    }
    uint8_t* h = nullptr;
    if (tensor.shard_fd >= 0) {
        h = load_io::pinned_stage().get(tensor.nbytes);
        if (h != nullptr && !load_io::pread_into(tensor.shard_fd, tensor.file_offset, h, tensor.nbytes)) {
            return cudaErrorUnknown;
        }
    }
    if (h == nullptr) {
        if (tensor.nbytes != 0 && tensor.shard_idx >= 0) {
            const cudaError_t ce =
                prefault_safetensor_region(tensor.data, tensor.nbytes, tensor.name.c_str());
            if (ce != cudaSuccess) return ce;
        }
        h = const_cast<uint8_t*>(tensor.data);
    }
    return stream
        ? cudaMemcpyAsync(dst, h, tensor.nbytes, cudaMemcpyHostToDevice, *stream)
        : cudaMemcpy(dst, h, tensor.nbytes, cudaMemcpyHostToDevice);
}

}  // namespace chonk
