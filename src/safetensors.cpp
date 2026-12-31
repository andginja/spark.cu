#include "safetensors.hpp"
#include "json_min.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace chonk {

const char* dtype_name(DType dt) {
    switch (dt) {
        case DType::BOOL:    return "BOOL";
        case DType::U8:      return "U8";
        case DType::I8:      return "I8";
        case DType::F8_E4M3: return "F8_E4M3";
        case DType::F8_E5M2: return "F8_E5M2";
        case DType::I16:     return "I16";
        case DType::U16:     return "U16";
        case DType::FP16:    return "F16";
        case DType::BF16:    return "BF16";
        case DType::I32:     return "I32";
        case DType::U32:     return "U32";
        case DType::FP32:    return "F32";
        case DType::I64:     return "I64";
        case DType::U64:     return "U64";
        case DType::F64:     return "F64";
        case DType::UNKNOWN: return "UNKNOWN";
    }
    return "UNKNOWN";
}

size_t dtype_size(DType dt) {
    switch (dt) {
        case DType::BOOL:
        case DType::U8:
        case DType::I8:
        case DType::F8_E4M3:
        case DType::F8_E5M2:
            return 1;
        case DType::I16:
        case DType::U16:
        case DType::FP16:
        case DType::BF16:
            return 2;
        case DType::I32:
        case DType::U32:
        case DType::FP32:
            return 4;
        case DType::I64:
        case DType::U64:
        case DType::F64:
            return 8;
        case DType::UNKNOWN:
            return 0;
    }
    return 0;
}

DType parse_dtype(const std::string& s) {
    if (s == "BF16")    return DType::BF16;
    if (s == "F16")     return DType::FP16;
    if (s == "F32")     return DType::FP32;
    if (s == "F64")     return DType::F64;
    if (s == "F8_E4M3") return DType::F8_E4M3;
    if (s == "F8_E5M2") return DType::F8_E5M2;
    if (s == "U8")      return DType::U8;
    if (s == "I8")      return DType::I8;
    if (s == "I16")     return DType::I16;
    if (s == "U16")     return DType::U16;
    if (s == "I32")     return DType::I32;
    if (s == "U32")     return DType::U32;
    if (s == "I64")     return DType::I64;
    if (s == "U64")     return DType::U64;
    if (s == "BOOL")    return DType::BOOL;
    return DType::UNKNOWN;
}

static bool file_exists(const std::string& path) {
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

static bool is_directory(const std::string& path) {
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

static std::string join_path(const std::string& dir, const std::string& name) {
    if (dir.empty()) return name;
    if (dir.back() == '/') return dir + name;
    return dir + "/" + name;
}

static bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

SafetensorsIndex SafetensorsIndex::load_from_file(const std::string& index_json_path) {
    std::ifstream ifs(index_json_path);
    if (!ifs) {
        throw std::runtime_error("safetensors: failed to open index file " + index_json_path);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    json::Value root = json::parse(oss.str());

    SafetensorsIndex idx;
    if (auto* meta = root.get("metadata"); meta && meta->is_object()) {
        if (auto* ts = meta->get("total_size"); ts && ts->is_number()) {
            idx.total_size = static_cast<uint64_t>(ts->as_int(0));
        }
    }
    const auto& wm = root.at("weight_map").as_object();
    idx.weight_map.reserve(wm.size());
    std::set<std::string> unique_shards;
    for (const auto& kv : wm) {
        const std::string& shard = kv.second.as_string();
        idx.weight_map.emplace(kv.first, shard);
        unique_shards.insert(shard);
    }
    idx.shard_files.assign(unique_shards.begin(), unique_shards.end());
    return idx;
}

SafetensorsLoader::~SafetensorsLoader() {
    close();
}

SafetensorsLoader::SafetensorsLoader(SafetensorsLoader&& other) noexcept
    : shards_(std::move(other.shards_)),
      tensors_(std::move(other.tensors_)),
      total_tensor_bytes_(other.total_tensor_bytes_) {
    other.shards_.clear();
    other.tensors_.clear();
    other.total_tensor_bytes_ = 0;
}

SafetensorsLoader& SafetensorsLoader::operator=(SafetensorsLoader&& other) noexcept {
    if (this != &other) {
        close();
        shards_ = std::move(other.shards_);
        tensors_ = std::move(other.tensors_);
        total_tensor_bytes_ = other.total_tensor_bytes_;
        other.shards_.clear();
        other.tensors_.clear();
        other.total_tensor_bytes_ = 0;
    }
    return *this;
}

void SafetensorsLoader::close() {
    tensors_.clear();
    total_tensor_bytes_ = 0;
    for (auto& s : shards_) {
        if (s.mapped != nullptr && s.mapped != MAP_FAILED) {
            ::munmap(s.mapped, s.file_size);
            s.mapped = nullptr;
        }
        if (s.fd >= 0) {
            ::close(s.fd);
            s.fd = -1;
        }
    }
    shards_.clear();
}

void SafetensorsLoader::open(const std::string& model_dir_or_file) {
    close();
    if (file_exists(model_dir_or_file)) {
        if (ends_with(model_dir_or_file, ".json")) {
            auto idx = SafetensorsIndex::load_from_file(model_dir_or_file);
            std::string dir = ".";
            size_t slash = model_dir_or_file.find_last_of('/');
            if (slash != std::string::npos) dir = model_dir_or_file.substr(0, slash);
            std::vector<std::string> paths;
            paths.reserve(idx.shard_files.size());
            for (const auto& f : idx.shard_files) {
                paths.push_back(join_path(dir, f));
            }
            open_shards(paths);
            return;
        }
        open_shards({model_dir_or_file});
        return;
    }

    if (!is_directory(model_dir_or_file)) {
        throw std::runtime_error("safetensors: path does not exist: " + model_dir_or_file);
    }

    // Prefer Mistral consolidated index, then HF model index, then directory scan.
    const std::string consolidated_idx = join_path(model_dir_or_file, "consolidated.safetensors.index.json");
    const std::string model_idx = join_path(model_dir_or_file, "model.safetensors.index.json");
    if (file_exists(consolidated_idx)) {
        auto idx = SafetensorsIndex::load_from_file(consolidated_idx);
        std::vector<std::string> paths;
        paths.reserve(idx.shard_files.size());
        for (const auto& f : idx.shard_files) {
            paths.push_back(join_path(model_dir_or_file, f));
        }
        open_shards(paths);
        return;
    }
    if (file_exists(model_idx)) {
        auto idx = SafetensorsIndex::load_from_file(model_idx);
        std::vector<std::string> paths;
        paths.reserve(idx.shard_files.size());
        for (const auto& f : idx.shard_files) {
            paths.push_back(join_path(model_dir_or_file, f));
        }
        open_shards(paths);
        return;
    }

    DIR* d = ::opendir(model_dir_or_file.c_str());
    if (!d) {
        throw std::runtime_error("safetensors: opendir failed on " + model_dir_or_file);
    }
    std::vector<std::string> paths;
    while (struct dirent* ent = ::readdir(d)) {
        std::string name(ent->d_name);
        if (ends_with(name, ".safetensors")) {
            paths.push_back(join_path(model_dir_or_file, name));
        }
    }
    ::closedir(d);
    std::sort(paths.begin(), paths.end());
    if (paths.empty()) {
        throw std::runtime_error("safetensors: no .safetensors files found in " + model_dir_or_file);
    }
    open_shards(paths);
}

void SafetensorsLoader::open_shards(const std::vector<std::string>& shard_paths) {
    close();
    shards_.resize(shard_paths.size());
    tensors_.reserve(65536);
    for (size_t i = 0; i < shard_paths.size(); ++i) {
        map_and_parse_shard(shard_paths[i], static_cast<int>(i));
    }
}

void SafetensorsLoader::map_and_parse_shard(const std::string& path, int shard_idx) {
    Shard& s = shards_[static_cast<size_t>(shard_idx)];
    s.path = path;
    s.fd = ::open(path.c_str(), O_RDONLY);
    if (s.fd < 0) {
        throw std::runtime_error("safetensors: open failed for " + path + ": " + std::strerror(errno));
    }

    struct stat st {};
    if (::fstat(s.fd, &st) != 0) {
        throw std::runtime_error("safetensors: fstat failed for " + path + ": " + std::strerror(errno));
    }
    s.file_size = static_cast<size_t>(st.st_size);
    if (s.file_size < 8) {
        throw std::runtime_error("safetensors: file too small (<8B): " + path);
    }

    void* ptr = ::mmap(nullptr, s.file_size, PROT_READ, MAP_PRIVATE, s.fd, 0);
    if (ptr == MAP_FAILED) {
        throw std::runtime_error("safetensors: mmap failed for " + path + ": " + std::strerror(errno));
    }
    s.mapped = static_cast<uint8_t*>(ptr);

    // 8-byte little-endian unsigned header length.
    uint64_t header_len = 0;
    std::memcpy(&header_len, s.mapped, sizeof(uint64_t));
    if (header_len == 0 || 8ULL + header_len > s.file_size) {
        throw std::runtime_error("safetensors: corrupt header_len in " + path);
    }
    s.data_base_offset = 8ULL + header_len;

    std::string_view header_view(reinterpret_cast<const char*>(s.mapped + 8), static_cast<size_t>(header_len));
    json::Value header = json::parse(header_view);
    const auto& obj = header.as_object();

    size_t count = 0;
    for (const auto& kv : obj) {
        if (kv.first == "__metadata__") continue;
        const auto& meta = kv.second;

        TensorView tv;
        tv.name = kv.first;
        tv.dtype = parse_dtype(meta.at("dtype").as_string());
        if (tv.dtype == DType::UNKNOWN) {
            throw std::runtime_error("safetensors: unknown dtype '" + meta.at("dtype").as_string() +
                                     "' for tensor " + tv.name);
        }

        const auto& shape_arr = meta.at("shape").as_array();
        tv.shape.reserve(shape_arr.size());
        size_t numel = 1;
        for (const auto& dim_val : shape_arr) {
            int64_t d = dim_val.as_int();
            tv.shape.push_back(d);
            numel *= static_cast<size_t>(d);
        }
        tv.numel = numel;

        const auto& offs = meta.at("data_offsets").as_array();
        if (offs.size() != 2) {
            throw std::runtime_error("safetensors: invalid data_offsets for " + tv.name);
        }
        uint64_t begin_off = static_cast<uint64_t>(offs[0].as_int());
        uint64_t end_off = static_cast<uint64_t>(offs[1].as_int());
        if (end_off < begin_off || s.data_base_offset + end_off > s.file_size) {
            throw std::runtime_error("safetensors: out-of-bounds data_offsets for " + tv.name);
        }

        tv.nbytes = static_cast<size_t>(end_off - begin_off);
        size_t expected_bytes = numel * dtype_size(tv.dtype);
        if (tv.nbytes != expected_bytes) {
            throw std::runtime_error("safetensors: byte size mismatch for " + tv.name +
                                     " (header=" + std::to_string(tv.nbytes) +
                                     ", expected=" + std::to_string(expected_bytes) + ")");
        }

        tv.shard_idx = shard_idx;
        tv.file_offset = s.data_base_offset + begin_off;
        tv.shard_fd = s.fd;
        tv.data = s.mapped + tv.file_offset;

        total_tensor_bytes_ += tv.nbytes;
        tensors_.emplace(tv.name, std::move(tv));
        ++count;
    }
    s.tensor_count = count;
}

bool SafetensorsLoader::has(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const TensorView* SafetensorsLoader::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const TensorView& SafetensorsLoader::require(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("safetensors: missing required tensor '" + name + "'");
    }
    return it->second;
}

void SafetensorsLoader::advise_dontneed_range(int shard_idx, uint64_t file_offset, size_t nbytes) const {
    if (shard_idx < 0 || static_cast<size_t>(shard_idx) >= shards_.size() || nbytes == 0) return;
    const Shard& s = shards_[static_cast<size_t>(shard_idx)];
    if (file_offset >= s.file_size) return;
    if (file_offset + nbytes > s.file_size) {
        nbytes = s.file_size - static_cast<size_t>(file_offset);
    }

    const size_t page_sz = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    // Round inward to page boundaries so we never evict partially-shared neighbor tensors.
    uint64_t aligned_start = (file_offset + page_sz - 1) & ~static_cast<uint64_t>(page_sz - 1);
    uint64_t aligned_end = (file_offset + nbytes) & ~static_cast<uint64_t>(page_sz - 1);
    if (aligned_end <= aligned_start) return;
    size_t aligned_len = static_cast<size_t>(aligned_end - aligned_start);

    if (s.mapped != nullptr) {
        ::madvise(s.mapped + aligned_start, aligned_len, MADV_DONTNEED);
    }
#if defined(__linux__)
    if (s.fd >= 0) {
        ::posix_fadvise(s.fd, static_cast<off_t>(aligned_start), static_cast<off_t>(aligned_len),
                        POSIX_FADV_DONTNEED);
    }
#endif
}

void SafetensorsLoader::advise_dontneed_shard(int shard_idx) const {
    if (shard_idx < 0 || static_cast<size_t>(shard_idx) >= shards_.size()) return;
    const Shard& s = shards_[static_cast<size_t>(shard_idx)];
    if (s.mapped != nullptr && s.file_size > 0) {
        ::madvise(s.mapped, s.file_size, MADV_DONTNEED);
    }
#if defined(__linux__)
    if (s.fd >= 0 && s.file_size > 0) {
        ::posix_fadvise(s.fd, 0, static_cast<off_t>(s.file_size), POSIX_FADV_DONTNEED);
    }
#endif
}

void SafetensorsLoader::advise_dontneed_tensor(const TensorView& tv) const {
    advise_dontneed_range(tv.shard_idx, tv.file_offset, tv.nbytes);
}

void SafetensorsLoader::advise_sequential_shard(int shard_idx) const {
    if (shard_idx < 0 || static_cast<size_t>(shard_idx) >= shards_.size()) return;
    const Shard& s = shards_[static_cast<size_t>(shard_idx)];
    if (s.mapped != nullptr && s.file_size > 0) {
        ::madvise(s.mapped, s.file_size, MADV_SEQUENTIAL);
    }
#if defined(__linux__)
    if (s.fd >= 0 && s.file_size > 0) {
        ::posix_fadvise(s.fd, 0, static_cast<off_t>(s.file_size), POSIX_FADV_SEQUENTIAL);
    }
#endif
}

void SafetensorsLoader::print_summary() const {
    std::array<size_t, 16> counts{};
    std::array<uint64_t, 16> bytes{};
    for (const auto& kv : tensors_) {
        size_t idx = static_cast<size_t>(kv.second.dtype);
        if (idx < counts.size()) {
            counts[idx]++;
            bytes[idx] += kv.second.nbytes;
        }
    }
    std::printf("[SafetensorsLoader] %zu shards, %zu tensors, %.3f GiB (%.3f GB)\n",
                shards_.size(), tensors_.size(),
                static_cast<double>(total_tensor_bytes_) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(total_tensor_bytes_) / 1e9);
    for (size_t i = 1; i < counts.size(); ++i) {
        if (counts[i] > 0) {
            std::printf("  %-8s: %6zu tensors | %8.3f GiB\n",
                        dtype_name(static_cast<DType>(i)), counts[i],
                        static_cast<double>(bytes[i]) / (1024.0 * 1024.0 * 1024.0));
        }
    }
}

} // namespace chonk
