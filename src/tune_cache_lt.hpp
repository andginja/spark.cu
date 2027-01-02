#pragma once

// cuBLASLt side of tune_cache.hpp, shared by the NVFP4 and MXFP8 prefill contexts. Off unless SPARK_TUNE_CACHE names a file.

#include "tune_cache.hpp"

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>
#include <memory>

namespace chonk {

static_assert(sizeof(cublasLtMatmulAlgo_t) == sizeof(TuneCache::Algo), "cuBLASLt changed its algorithm descriptor");

inline TuneCache* lt_tune_cache() {
    static const std::unique_ptr<TuneCache> cache = []() -> std::unique_ptr<TuneCache> {
        const char* path = std::getenv("SPARK_TUNE_CACHE");
        if (path == nullptr || *path == '\0') return nullptr;
        int device = 0;
        int driver = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&device) != cudaSuccess || cudaDriverGetVersion(&driver) != cudaSuccess ||
            cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
            return nullptr;
        }
        return std::make_unique<TuneCache>(path, "cublasLt=" + std::to_string(cublasLtGetVersion()) +
                                                     " cuda=" + std::to_string(driver) + " gpu=" + prop.name);
    }();
    return cache.get();
}

// Index of the remembered algorithm among the candidates cuBLASLt offers now, or -1. Only an algorithm that is still
// offered is taken, so a stale file can cost time but never run something the library did not propose.
inline int lt_remembered_candidate(const TuneKey& key, const cublasLtMatmulHeuristicResult_t* heurs, int returned) {
    TuneCache* cache = lt_tune_cache();
    TuneCache::Algo algo{};
    if (cache == nullptr || !cache->find(key, algo)) return -1;
    for (int i = 0; i < returned; ++i) {
        if (heurs[i].state == CUBLAS_STATUS_SUCCESS && heurs[i].workspaceSize <= key.workspace &&
            std::memcmp(&heurs[i].algo, algo.data(), sizeof(algo)) == 0) {
            return i;
        }
    }
    return -1;
}

inline void lt_remember(const TuneKey& key, const cublasLtMatmulAlgo_t& chosen) {
    TuneCache* cache = lt_tune_cache();
    if (cache == nullptr) return;
    TuneCache::Algo algo{};
    std::memcpy(algo.data(), &chosen, sizeof(algo));
    cache->put(key, algo);
}

inline void lt_save_tune_cache() {
    TuneCache* cache = lt_tune_cache();
    if (cache != nullptr && !cache->save()) {
        std::fprintf(stderr, "[spark.cu] SPARK_TUNE_CACHE: cannot write the file, the next start tunes again\n");
    }
}

} // namespace chonk
