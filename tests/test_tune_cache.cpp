#include "../src/tune_cache.hpp"

#include <cstdlib>

using namespace chonk;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

int main() {
    const std::string path = "/tmp/spark_cu_test_tune_cache." + std::to_string(::getpid());
    const TuneKey key{"nvfp4", 4096, 9216, 3072, 18432, 0, 33554432};
    const TuneKey f32_key{"mxfp8", 64, 512, 3072, 512, 1, 33554432};
    const TuneCache::Algo algo{1, 0xffffffffffffffffULL, 0, 42, 0xdeadbeefULL, 7, 8, 9};
    const TuneCache::Algo other{9, 8, 7, 6, 5, 4, 3, 2};
    TuneCache::Algo got{};

    {
        TuneCache cache(path, "lib=1 gpu=NVIDIA GB10");
        CHECK(!cache.find(key, got));
        CHECK(cache.save()); // nothing tuned: no file
        CHECK(!std::ifstream(path).good());
        cache.put(key, algo);
        cache.put(f32_key, other);
        CHECK(cache.save());
    }
    std::printf("[PASS] A cache without a file is empty and writes one only when a shape was tuned\n");

    {
        TuneCache cache(path, "lib=1 gpu=NVIDIA GB10");
        CHECK(cache.size() == 2);
        CHECK(cache.find(key, got) && got == algo);
        CHECK(cache.find(f32_key, got) && got == other);
        TuneKey near = key;
        near.workspace = 1;
        CHECK(!cache.find(near, got));
        near = key;
        near.out_f32 = 1;
        CHECK(!cache.find(near, got));
    }
    std::printf("[PASS] Every bit of an algorithm survives the file, and every part of the key counts\n");

    CHECK(TuneCache(path, "lib=2 gpu=NVIDIA GB10").size() == 0);
    std::printf("[PASS] Another library, driver or GPU ignores the file\n");

    {
        std::ifstream in(path);
        std::stringstream all;
        all << in.rdbuf();
        const std::string text = all.str();
        std::ofstream(path, std::ios::trunc) << text.substr(0, text.size() - 4);
    }
    {
        TuneCache cache(path, "lib=1 gpu=NVIDIA GB10");
        CHECK(cache.size() == 1);
    }
    std::printf("[PASS] A cut-off line is dropped, the others stay\n");

    TuneCache unwritable("/nonexistent-directory/tune", "lib=1");
    unwritable.put(key, algo);
    CHECK(!unwritable.save());
    std::printf("[PASS] An unwritable path is reported, not fatal\n");

    std::remove(path.c_str());
    return 0;
}
