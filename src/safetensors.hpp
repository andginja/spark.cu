#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace chonk {

enum class DType : uint8_t {
    UNKNOWN = 0,
    BOOL,
    U8,
    I8,
    F8_E4M3,
    F8_E5M2,
    I16,
    U16,
    FP16,
    BF16,
    I32,
    U32,
    FP32,
    I64,
    U64,
    F64
};

const char* dtype_name(DType dt);
size_t dtype_size(DType dt);
DType parse_dtype(const std::string& s);

struct TensorView {
    std::string name;
    DType dtype = DType::UNKNOWN;
    std::vector<int64_t> shape;
    size_t numel = 0;
    size_t nbytes = 0;
    const uint8_t* data = nullptr; // Zero-copy pointer into mmap'd shard
    int shard_idx = -1;
    uint64_t file_offset = 0;      // Absolute byte offset inside shard file
    int shard_fd = -1;             // Open fd of owning shard for parallel pread

    int ndim() const { return static_cast<int>(shape.size()); }
    int64_t dim(int i) const { return shape.at(static_cast<size_t>(i)); }
};

struct SafetensorsIndex {
    uint64_t total_size = 0;
    std::vector<std::string> shard_files; // Deduplicated, sorted filenames
    std::unordered_map<std::string, std::string> weight_map; // tensor -> shard filename

    static SafetensorsIndex load_from_file(const std::string& index_json_path);
};

class SafetensorsLoader {
public:
    struct Shard {
        std::string path;
        int fd = -1;
        uint8_t* mapped = nullptr;
        size_t file_size = 0;
        uint64_t data_base_offset = 0; // 8 + header_len
        size_t tensor_count = 0;
    };

    SafetensorsLoader() = default;
    ~SafetensorsLoader();

    SafetensorsLoader(const SafetensorsLoader&) = delete;
    SafetensorsLoader& operator=(const SafetensorsLoader&) = delete;
    SafetensorsLoader(SafetensorsLoader&& other) noexcept;
    SafetensorsLoader& operator=(SafetensorsLoader&& other) noexcept;

    // Open a checkpoint directory containing consolidated.safetensors.index.json
    // (or model.safetensors.index.json), or a single .safetensors file.
    void open(const std::string& model_dir_or_file);

    // Open an explicit list of .safetensors shard paths.
    void open_shards(const std::vector<std::string>& shard_paths);

    // Release all mmap regions and file descriptors.
    void close();

    // Lookup API
    bool has(const std::string& name) const;
    const TensorView* find(const std::string& name) const;
    const TensorView& require(const std::string& name) const;

    size_t num_shards() const { return shards_.size(); }
    size_t num_tensors() const { return tensors_.size(); }
    uint64_t total_tensor_bytes() const { return total_tensor_bytes_; }
    const Shard& shard(int idx) const { return shards_.at(static_cast<size_t>(idx)); }
    const std::unordered_map<std::string, TensorView>& tensors() const { return tensors_; }

    // Page-cache management for GB10 128 GB unified memory (prevents 2x RAM bloat).
    // Evicts OS page-cache pages for the specified shard or byte range via
    // posix_fadvise(POSIX_FADV_DONTNEED) + madvise(MADV_DONTNEED).
    void advise_dontneed_shard(int shard_idx) const;
    void advise_dontneed_range(int shard_idx, uint64_t file_offset, size_t nbytes) const;
    void advise_dontneed_tensor(const TensorView& tv) const;
    void advise_sequential_shard(int shard_idx) const;

    void print_summary() const;

private:
    std::vector<Shard> shards_;
    std::unordered_map<std::string, TensorView> tensors_;
    uint64_t total_tensor_bytes_ = 0;

    void map_and_parse_shard(const std::string& path, int shard_idx);
};

} // namespace chonk
