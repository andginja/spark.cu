#pragma once

#include "env_utils.hpp"
#include "safetensors.hpp"

#include <cuda_runtime.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <optional>
#include <string>

namespace chonk {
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
    if (tensor.nbytes != 0 && tensor.shard_idx >= 0) {
        cudaError_t ce = prefault_safetensor_region(tensor.data, tensor.nbytes, tensor.name.c_str());
        if (ce != cudaSuccess) return ce;
    }

    if (stream) return cudaMemcpyAsync(dst, tensor.data, tensor.nbytes, cudaMemcpyHostToDevice, *stream);
    return cudaMemcpy(dst, tensor.data, tensor.nbytes, cudaMemcpyHostToDevice);
}

}  // namespace chonk
