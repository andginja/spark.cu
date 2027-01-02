#pragma once

// Remembers which cuBLASLt algorithm the startup autotuner picked per GEMM shape, so that the next start does not time
// every candidate again. Host-only: an algorithm is its 64 opaque bytes, which cublasLt.h allows to store and restore
// with the same cuBLAS version. The fingerprint (library, driver, GPU) guards that.

#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>

#include <unistd.h>

namespace chonk {

struct TuneKey {
    std::string kind; // one word, e.g. "nvfp4"
    int M = 0, N = 0, K = 0, ldc = 0;
    int out_f32 = 0;
    uint64_t workspace = 0;

    bool operator<(const TuneKey& o) const {
        return std::tie(kind, M, N, K, ldc, out_f32, workspace) <
               std::tie(o.kind, o.M, o.N, o.K, o.ldc, o.out_f32, o.workspace);
    }
};

class TuneCache {
public:
    using Algo = std::array<uint64_t, 8>;

    // A missing file, another fingerprint or a damaged line only means that those shapes are timed again.
    TuneCache(std::string path, const std::string& fingerprint)
        : path_(std::move(path)), header_("spark-cu-tune-v1 " + fingerprint) {
        std::ifstream in(path_);
        std::string line;
        if (!std::getline(in, line) || line != header_) return;
        while (std::getline(in, line)) {
            std::istringstream ls(line);
            TuneKey key;
            Algo algo{};
            std::string end;
            ls >> key.kind >> key.M >> key.N >> key.K >> key.ldc >> key.out_f32 >> key.workspace >> std::hex;
            for (auto& word : algo) ls >> word;
            if (ls >> end && end == ";") entries_[key] = algo;
        }
    }

    bool find(const TuneKey& key, Algo& out) const {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = entries_.find(key);
        if (it == entries_.end()) return false;
        out = it->second;
        return true;
    }

    void put(const TuneKey& key, const Algo& algo) {
        std::lock_guard<std::mutex> lock(mu_);
        entries_[key] = algo;
        dirty_ = true;
    }

    // Writes beside the file and renames, so a start that is killed here leaves the old file intact.
    bool save() {
        std::lock_guard<std::mutex> lock(mu_);
        if (!dirty_) return true;
        const std::string tmp = path_ + ".tmp." + std::to_string(::getpid());
        {
            std::ofstream out(tmp, std::ios::trunc);
            out << header_ << '\n';
            for (const auto& [key, algo] : entries_) {
                out << std::dec << key.kind << ' ' << key.M << ' ' << key.N << ' ' << key.K << ' ' << key.ldc << ' '
                    << key.out_f32 << ' ' << key.workspace << std::hex;
                for (const uint64_t word : algo) out << ' ' << word;
                out << " ;\n";
            }
            out.close();
            if (!out) {
                std::remove(tmp.c_str());
                return false;
            }
        }
        if (std::rename(tmp.c_str(), path_.c_str()) != 0) {
            std::remove(tmp.c_str());
            return false;
        }
        dirty_ = false;
        return true;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lock(mu_);
        return entries_.size();
    }

private:
    std::string path_;
    std::string header_;
    std::map<TuneKey, Algo> entries_;
    mutable std::mutex mu_;
    bool dirty_ = false;
};

} // namespace chonk
