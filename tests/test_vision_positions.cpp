#include "../src/vision_positions_policy.hpp"

#include <cstdint>
#include <limits>
#include <cstdio>
#include <cstdlib>

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

namespace {

// Mirrors the engine's allocate-new-then-sync/free-old lifecycle without requiring CUDA.
struct SimulatedPositionsBuffer {
    int32_t* ptr = nullptr;
    size_t cap = 0;
    int allocs = 0;
    int frees = 0;
    int syncs = 0;
    int32_t next_id = 1;

    void ensure(int n_img_tokens) {
        const chonk::VisionPositionsPlan plan =
            chonk::plan_vision_positions_capacity(n_img_tokens, cap);
        if (!plan.need_realloc) return;
        CHECK(plan.new_cap >= static_cast<size_t>(n_img_tokens));
        CHECK(plan.new_cap >= chonk::kVisionPositionsMinCap);
        CHECK(plan.bytes == plan.new_cap * sizeof(int32_t));
        CHECK(plan.sync_before_free == (cap > 0));
        if (plan.sync_before_free) {
            CHECK(ptr != nullptr);
            ++syncs;
        }
        if (ptr != nullptr) {
            ++frees;
            ptr = nullptr;
        }
        cap = 0;
        int32_t* next = reinterpret_cast<int32_t*>(static_cast<uintptr_t>(next_id++ * 0x10000u));
        ++allocs;
        ptr = next;
        cap = plan.new_cap;
    }

    void cleanup() {
        if (ptr != nullptr) {
            ++frees;
            ptr = nullptr;
        }
        cap = 0;
    }
};

void test_legacy_cap_and_repeated_requests() {
    SimulatedPositionsBuffer buf;
    buf.ensure(64);
    CHECK(buf.cap == chonk::kVisionPositionsMinCap);
    CHECK(buf.allocs == 1 && buf.frees == 0 && buf.syncs == 0);
    const int32_t* stable_ptr = buf.ptr;

    // Repeated requests at or below the historical 8192-token cap keep the same allocation.
    for (int n : {1, 96, 1024, 4096, 8192, 8192, 32, 4096}) {
        buf.ensure(n);
        CHECK(buf.ptr == stable_ptr);
        CHECK(buf.cap == chonk::kVisionPositionsMinCap);
        CHECK(buf.allocs == 1 && buf.frees == 0 && buf.syncs == 0);
    }
    std::printf("[PASS] legacy 8192 cap and repeated requests reuse the initial buffer\n");
}

void test_over_8192_and_multiple_growth_steps() {
    SimulatedPositionsBuffer buf;
    buf.ensure(8192);
    const int32_t* old_ptr = buf.ptr;

    // First growth past the old cap allocates exactly what is needed and syncs before freeing.
    buf.ensure(8193);
    CHECK(buf.cap == 8193);
    CHECK(buf.ptr != old_ptr);
    CHECK(buf.allocs == 2 && buf.frees == 1 && buf.syncs == 1);
    const int32_t* cap8193_ptr = buf.ptr;

    for (int n : {1, 8192, 8193}) {
        buf.ensure(n);
        CHECK(buf.cap == 8193 && buf.ptr == cap8193_ptr);
        CHECK(buf.allocs == 2 && buf.frees == 1);
    }

    // Each new high-water request grows to its exact size (no geometric over-allocation).
    const int growth[] = {9000, 12000, 16385, 50000, 70000, 1048576};
    int expected_allocs = 2;
    for (int n : growth) {
        buf.ensure(n);
        ++expected_allocs;
        CHECK(buf.cap == static_cast<size_t>(n));
        CHECK(buf.allocs == expected_allocs);
        CHECK(buf.frees == expected_allocs - 1);
        CHECK(buf.syncs == expected_allocs - 1);
    }
    CHECK(buf.cap == 1048576);

    // Re-requesting smaller/equal counts after growth reuses the buffer without reallocating.
    for (int n : {1, 8192, 8193, 70000, 1048576}) {
        buf.ensure(n);
        CHECK(buf.cap == 1048576);
        CHECK(buf.allocs == expected_allocs);
        CHECK(buf.frees == expected_allocs - 1);
        CHECK(buf.syncs == expected_allocs - 1);
    }
    std::printf("[PASS] >8192 vision tokens with exact-size growth steps\n");
}

void test_multi_slot_interleaving() {
    SimulatedPositionsBuffer buf;
    for (int slot = 0; slot < 64; ++slot) {
        const int n = (slot % 4 == 0) ? 384 : (slot % 4 == 1 ? 2048 : (slot % 4 == 2 ? 8192 : 128));
        buf.ensure(n);
        CHECK(buf.cap == 8192);
    }
    CHECK(buf.allocs == 1 && buf.frees == 0);

    // A long-history slot grows capacity to its exact count; other slots then reuse it.
    buf.ensure(9001);
    CHECK(buf.cap == 9001);
    CHECK(buf.allocs == 2 && buf.frees == 1 && buf.syncs == 1);
    for (int slot = 0; slot < 64; ++slot) {
        buf.ensure((slot % 2 == 0) ? 9001 : 5000);
        CHECK(buf.cap == 9001);
    }
    CHECK(buf.allocs == 2 && buf.frees == 1);

    // Another slot with an even larger history grows once more.
    buf.ensure(20000);
    CHECK(buf.cap == 20000);
    CHECK(buf.allocs == 3 && buf.frees == 2 && buf.syncs == 2);
    std::printf("[PASS] multi-slot interleaving reuses grown capacity safely\n");
}

void test_cleanup_and_reuse_after_free() {
    SimulatedPositionsBuffer buf;
    buf.ensure(4096);
    buf.ensure(20000);
    CHECK(buf.cap == 20000);
    CHECK(buf.allocs == 2 && buf.frees == 1 && buf.syncs == 1);

    buf.cleanup();
    CHECK(buf.ptr == nullptr && buf.cap == 0);
    CHECK(buf.frees == buf.allocs);

    // After cleanup/free, the next request allocates fresh with no stale capacity or pointer.
    buf.ensure(128);
    CHECK(buf.ptr != nullptr && buf.cap == 8192);
    CHECK(buf.allocs == 3 && buf.frees == 2 && buf.syncs == 1);
    buf.ensure(8193);
    CHECK(buf.cap == 8193);
    CHECK(buf.syncs == 2);

    buf.cleanup();
    CHECK(buf.ptr == nullptr && buf.cap == 0);
    CHECK(buf.frees == buf.allocs);
    std::printf("[PASS] cleanup resets pointer/capacity and re-allocation works\n");
}

void test_bounds_and_max_capacity() {
    CHECK(chonk::vision_positions_max_cap() >= chonk::kVisionPositionsMinCap);

    auto noop = chonk::plan_vision_positions_capacity(0, 0);
    CHECK(!noop.need_realloc && noop.new_cap == 0 && noop.bytes == 0);
    auto neg = chonk::plan_vision_positions_capacity(-7, 8192);
    CHECK(!neg.need_realloc && !neg.sync_before_free);

    const auto exact = chonk::plan_vision_positions_capacity(chonk::kVisionPositionsMinCap + 1, 0);
    CHECK(exact.need_realloc && !exact.sync_before_free);
    CHECK(exact.new_cap == chonk::kVisionPositionsMinCap + 1);
    CHECK(exact.bytes == exact.new_cap * sizeof(int32_t));

    const auto exact_growth = chonk::plan_vision_positions_capacity(20000, 9001);
    CHECK(exact_growth.need_realloc && exact_growth.sync_before_free);
    CHECK(exact_growth.new_cap == 20000);
    CHECK(exact_growth.bytes == 20000u * sizeof(int32_t));

    const int max_tokens = std::numeric_limits<int>::max();
    const auto mx = chonk::plan_vision_positions_capacity(max_tokens, 0);
    CHECK(mx.need_realloc && !mx.sync_before_free);
    CHECK(mx.new_cap == chonk::vision_positions_max_cap());
    CHECK(mx.bytes == mx.new_cap * sizeof(int32_t));

    const auto mx_fit = chonk::plan_vision_positions_capacity(max_tokens, mx.new_cap);
    CHECK(!mx_fit.need_realloc);
    std::printf("[PASS] bounds, zero/negative requests, and max-capacity plan\n");
}

} // namespace

int main() {
    test_legacy_cap_and_repeated_requests();
    test_over_8192_and_multiple_growth_steps();
    test_multi_slot_interleaving();
    test_cleanup_and_reuse_after_free();
    test_bounds_and_max_capacity();
    std::printf("ALL VISION POSITIONS TESTS PASSED!\n");
    return 0;
}
