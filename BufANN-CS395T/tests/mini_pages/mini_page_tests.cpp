#include "bufann/mini_page_buffer_pool.h"
#include "bufann/circular_mini_page_arena.h" // legacy allocator regression only

#include <limits>
#include <future>
#include <functional>
#include <chrono>

#include <atomic>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <thread>
#include <unistd.h>

using namespace diskann::inplace;
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    std::string(__func__) + ":" + std::to_string(__LINE__) + ": " #expr); } while (false)

template<class F> void must_throw(F f) {
    bool threw = false;
    try { f(); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
}

class MemoryIO final : public HeapPageIO {
 public:
    explicit MemoryIO(HeapPageLayout l, uint32_t count) : layout(l) { grow(count); }
    void read(uint32_t page, char* destination) override {
        std::lock_guard<std::mutex> lock(mutex);
        if (fail_read) throw std::runtime_error("injected read failure");
        std::memcpy(destination, pages.at(page).data(), layout.page_size);
        ++reads;
    }
    void read_batch(const std::vector<HeapReadRequest>& requests) override {
        ++batches;
        HeapPageIO::read_batch(requests);
    }
    void write(uint32_t page, const char* source) override {
        if (before_write) before_write();
        std::lock_guard<std::mutex> lock(mutex);
        if (fail_write) throw std::runtime_error("injected write failure");
        std::memcpy(pages.at(page).data(), source, layout.page_size);
        ++writes;
    }
    uint32_t grow(uint32_t count) override {
        std::lock_guard<std::mutex> lock(mutex);
        const uint32_t base = static_cast<uint32_t>(pages.size());
        pages.resize(base + count, std::vector<char>(layout.page_size));
        return base;
    }
    uint32_t total_pages() const override {
        std::lock_guard<std::mutex> lock(mutex);
        return static_cast<uint32_t>(pages.size());
    }
    void set_total_pages(uint32_t count) override {
        CHECK(count == total_pages());
    }
    uint64_t value(uint32_t p, uint16_t s) const {
        uint64_t n;
        std::memcpy(&n, pages.at(p).data() + layout.slot_offset(s), sizeof(n));
        return n;
    }
    HeapPageLayout layout;
    std::vector<std::vector<char>> pages;
    mutable std::mutex mutex;
    std::atomic<uint64_t> reads{0}, writes{0}, batches{0};
    std::atomic<bool> fail_read{false}, fail_write{false};
    std::function<void()> before_write; // installed before starting a worker
};

struct Fixture {
    InPlaceIOStats stats;
    HeapPageLayout layout;
    MemoryIO* file;
    std::unique_ptr<MiniPageBufferPool> pool;
    Fixture(HeapPageLayout l = {4096, 64, 8}, size_t capacity = 16384,
            double admission = 1, uint32_t pages = 128, uint32_t clock_budget = 64) : layout(l) {
        auto io = std::make_unique<MemoryIO>(l, pages);
        file = io.get();
        for (uint32_t p = 0; p < pages; ++p) {
            for (uint16_t s = 0; s < l.slots_per_page; ++s) {
                l.set_occupied(file->pages[p].data(), s, true);
                char* value = file->pages[p].data() + l.slot_offset(s);
                std::memset(value, static_cast<unsigned char>(s + 1), l.slot_size);
                const uint64_t n = 1000 * p + s;
                std::memcpy(value, &n, sizeof(n));
            }
        }
        MiniPagePoolConfig config;
        config.capacity_bytes = capacity;
        config.read_admission_probability = admission;
        config.flush_wakeup_ms = 1;
        config.clock_scan_budget = clock_budget;
        pool = std::make_unique<MiniPageBufferPool>(l, config, std::move(io), &stats);
    }
    uint64_t read(uint32_t page, uint16_t slot) {
        MiniPageBufferPool::ReadAccess access(*pool, page);
        const char* bytes = access.read(slot);
        CHECK(bytes);
        uint64_t n;
        std::memcpy(&n, bytes, sizeof(n));
        return n;
    }
    void write(uint32_t page, uint16_t slot, uint64_t value) {
        MiniPageBufferPool::WriteAccess access(*pool, page);
        char* bytes = access.write(slot);
        CHECK(bytes);
        std::memcpy(bytes, &value, sizeof(value));
        access.commit();
    }
};

void arena_wrap_and_holes() {
    CircularMiniPageArena arena(1024, .10);
    const auto a = arena.allocate(64, 1);
    const auto b = arena.allocate(64, 2);
    const auto c = arena.allocate(64, 3);
    arena.release(b);
    CHECK(arena.allocate(64, 4) == b); // exact-size hole reuse
    arena.release(a);
    arena.release(c);
    arena.release(b);
    CHECK(arena.live_bytes() == 0);
    for (unsigned i = 0; i < 1000; ++i) {
        auto address = arena.allocate(80 + (i % 4) * 64, i);
        CHECK(address != CircularMiniPageArena::invalid_address);
        CHECK(arena.allocation_size(address) >= 80 + (i % 4) * 64);
        std::memset(arena.data(address), 0x5a, 80 + (i % 4) * 64);
        arena.release(address);
        CHECK(arena.head() == arena.tail());
    }
    CHECK(arena.tail() > arena.capacity() * 100);
    CircularMiniPageArena clock(1024, .10);
    const auto first = clock.allocate(64, 0);
    for (unsigned i = 1; i < 7; ++i) CHECK(clock.allocate(64, i) != UINT64_MAX);
    CHECK(!clock.second_chance(first));
    CHECK(clock.allocate(64, 7) != UINT64_MAX);
    CHECK(clock.second_chance(first));
    CHECK(clock.allocate(64, 8) == UINT64_MAX);
    must_throw([] { CircularMiniPageArena bad(1024, 1); });
}

void grouping_and_generic_slots() {
    // Node header + aligned vector coordinates + reserved neighbor IDs.
    for (uint32_t element_bytes : {1u, 4u}) {
        const uint32_t slot = 8 + 128 * element_bytes + 64 * 4;
        const uint16_t count = element_bytes == 1 ? 10 : 5;
        Fixture f({4096, slot, count});
        CHECK(f.read(0, 0) == 0);
        CHECK(f.pool->snapshot().cached_nodes == 1);
        CHECK(f.read(0, 1) == 1);
        const auto snap = f.pool->snapshot();
        CHECK(snap.mini_pages == 1);
        CHECK(snap.cached_nodes == 2);
        CHECK(snap.allocated_bytes < 4096);
        const auto reads = f.file->reads.load();
        CHECK(f.read(0, 0) == 0);
        CHECK(f.read(0, 1) == 1);
        CHECK(f.file->reads == reads);
        for (uint16_t s = 2; s < count; ++s) CHECK(f.read(0, s) == s);
        CHECK(f.pool->snapshot().mini_pages == 1);
        CHECK(f.pool->snapshot().cached_nodes == count);
        CHECK(f.stats.mini_page_grows == 0);
        CHECK(f.stats.mini_page_promotions == 0);
    }
    // No dependency on a power-of-two slot size or SIMD element alignment.
    Fixture odd({4096, 77, 11});
    odd.write(0, 7, 123);
    odd.pool->flush_all_dirty();
    CHECK(odd.file->value(0, 7) == 123);
}

void admission_and_miss_sharing() {
    CHECK(MiniPagePoolConfig{}.read_admission_probability == 1.0);
    CHECK(MiniPagePoolConfig{}.second_chance_ratio == .10);
    Fixture bypass({4096, 64, 8}, 16384, 0);
    {
        MiniPageBufferPool::ReadAccess access(*bypass.pool, 0);
        for (uint16_t s = 0; s < 8; ++s) CHECK(access.read(s));
    }
    CHECK(bypass.file->reads == 1); // reuse the temporary page inside one guard
    CHECK(bypass.pool->snapshot().cached_nodes == 0);
    bypass.write(0, 2, 777);
    CHECK(bypass.pool->cached(0, 2)); // writes never use sampling
    CHECK(bypass.read(0, 2) == 777);
    bypass.pool->warm_node(0, 1);
    CHECK(bypass.pool->cached(0, 1)); // explicit warmup overrides sampling

    Fixture sampled({4096, 64, 8}, 1024 * 1024, .20, 2000);
    for (uint32_t p = 0; p < 2000; ++p) sampled.read(p, 0);
    const size_t count = sampled.pool->snapshot().cached_nodes;
    CHECK(count > 280 && count < 520); // wide bound around the configured rate
}

void writeback_preserves_siblings_and_reuse() {
    Fixture f;
    const auto original = f.file->pages[0];
    f.write(0, 2, 12345);
    f.write(0, 4, 54321);
    CHECK(f.file->writes == 0);
    CHECK(f.pool->snapshot().dirty_pages == 1);
    CHECK(f.read(0, 2) == 12345);
    CHECK(f.read(0, 7) == 7); // reading a sibling must overlay dirty records
    f.pool->flush_all_dirty();
    CHECK(f.file->writes == 1);
    CHECK(f.pool->snapshot().dirty_pages == 0);
    CHECK(f.file->value(0, 2) == 12345 && f.file->value(0, 4) == 54321);
    for (uint16_t s : {0, 1, 3, 5, 6, 7})
        CHECK(std::memcmp(f.file->pages[0].data() + f.layout.slot_offset(s),
                          original.data() + f.layout.slot_offset(s), f.layout.slot_size) == 0);
    {
        MiniPageBufferPool::WriteAccess access(*f.pool, 0);
        f.layout.set_occupied(access.page_data(), 2, false);
        access.commit();
    }
    { MiniPageBufferPool::ReadAccess access(*f.pool, 0); CHECK(!access.read(2)); }
    {
        MiniPageBufferPool::WriteAccess access(*f.pool, 0);
        char* page = access.page_data();
        f.layout.set_occupied(page, 2, true);
        const uint64_t replacement = 999;
        std::memcpy(page + f.layout.slot_offset(2), &replacement, sizeof(replacement));
        access.commit();
    }
    CHECK(f.read(0, 2) == 999);
    f.pool->flush_all_dirty();
    CHECK(f.file->value(0, 2) == 999);
}

void clock_reclaims_individual_slots() {
    Fixture f({4096, 64, 8}, 512);
    CHECK(f.pool->snapshot().frame_capacity == 3);
    f.read(0, 0);
    f.read(0, 1);
    f.read(1, 0);
    f.read(2, 0); // clear references, wrap, and reclaim only frame zero
    CHECK(!f.pool->cached(0, 0));
    CHECK(f.pool->cached(0, 1));
    CHECK(f.pool->snapshot().mini_pages == 3);
    CHECK(f.stats.clock_candidates == 4);
    CHECK(f.stats.evictions == 1);
    const auto scans = f.stats.clock_candidates.load();
    const auto reads = f.file->reads.load();
    CHECK(f.read(1, 0) == 1000);
    CHECK(f.stats.clock_candidates == scans); // hits never advance CLOCK
    CHECK(f.file->reads == reads);
    f.read(3, 0); // remove the last slot of page zero
    CHECK(!f.pool->cached(0, 1));
    CHECK(f.pool->snapshot().mini_pages == 3);
    CHECK(f.read(0, 1) == 1); // reused descriptor has no stale slots
    CHECK(f.stats.mini_page_promotions == 0 && f.stats.mini_page_grows == 0);

    Fixture sibling({4096, 64, 8}, 256);
    sibling.read(0, 0);
    sibling.read(0, 1); // a clean sibling can be replaced even with just one frame
    CHECK(sibling.pool->cached(0, 1) && !sibling.pool->cached(0, 0));
    CHECK(sibling.pool->snapshot().mini_pages == 1);
}

void bounded_clock_and_dirty_pressure() {
    Fixture f({4096, 64, 8}, 512, 1, 128, 1);
    f.read(0, 0); f.read(1, 0); f.read(2, 0);
    for (unsigned i = 0; i < 3; ++i) {
        const auto scans = f.stats.clock_candidates.load();
        CHECK(f.read(3, 0) == 3000);
        CHECK(!f.pool->cached(3, 0));
        CHECK(f.stats.clock_candidates == scans + 1);
    }
    CHECK(f.read(3, 0) == 3000);
    CHECK(f.pool->cached(3, 0));
    CHECK(f.stats.frame_capacity_bypasses == 3);

    Fixture dirty({4096, 64, 8}, 512);
    dirty.write(0, 0, 11); dirty.write(1, 0, 22); dirty.write(2, 0, 33);
    CHECK(dirty.pool->dirty_ratio() == 1.0);
    const auto scans = dirty.stats.clock_candidates.load();
    CHECK(dirty.read(3, 0) == 3000);
    CHECK(dirty.stats.clock_candidates == scans + 6); // at most two revolutions
    CHECK(dirty.file->writes == 0); // demand read cannot trigger writeback
    CHECK(!dirty.pool->cached(3, 0));
    CHECK(dirty.pool->dirty_page_count() == 3);
    CHECK(dirty.pool->flush_dirty_budget(1) == 1);
    CHECK(dirty.pool->dirty_page_count() == 2);
    dirty.pool->flush_all_dirty();
    CHECK(dirty.file->value(0, 0) == 11 && dirty.file->value(1, 0) == 22);
    CHECK(dirty.file->value(2, 0) == 33);
}

void failed_multislot_commit_is_atomic() {
    Fixture f({4096, 64, 8}, 400); // two frames
    CHECK(f.pool->snapshot().frame_capacity == 2);
    f.write(0, 0, 55);
    f.read(1, 0);
    {
        MiniPageBufferPool::WriteAccess access(*f.pool, 0);
        char* image = access.page_data();
        for (uint16_t s = 0; s < 3; ++s) {
            const uint64_t n = 777 + s;
            std::memcpy(image + f.layout.slot_offset(s), &n, sizeof(n));
        }
        // Reservation evicts one unrelated clean frame, then cannot reserve a second.
        f.file->fail_write = true;
        must_throw([&] { access.commit(); });
        f.file->fail_write = false;
    }
    CHECK(f.read(0, 0) == 55);
    CHECK(!f.pool->cached(0, 1) && !f.pool->cached(0, 2));
    CHECK(f.pool->snapshot().cached_nodes == 1); // failed reservations were returned
    CHECK(f.pool->dirty_page_count() == 1);
    CHECK(f.file->value(0, 0) == 0);
    {
        MiniPageBufferPool::WriteAccess access(*f.pool, 0);
        char* image = access.page_data();
        for (uint16_t s = 0; s < 3; ++s) {
            const uint64_t n = 777 + s;
            std::memcpy(image + f.layout.slot_offset(s), &n, sizeof(n));
        }
        access.commit();
    }
    CHECK(f.pool->dirty_page_count() == 0);
    for (uint16_t s = 0; s < 3; ++s) CHECK(f.read(0, s) == 777u + s);
    CHECK(f.file->value(0, 3) == 3);
}

void configuration_and_fixed_metadata() {
    must_throw([] { Fixture f({4096, 64, 8}, 0); });
    must_throw([] { Fixture f({4096, 64, 8}, 16384, -1); });
    must_throw([] { Fixture f({4096, 64, 8}, 16384, 1.01); });
    must_throw([] { Fixture f({4096, 64, 8}, 16384,
                            std::numeric_limits<double>::quiet_NaN()); });
    must_throw([] { Fixture f({4096, 64, 8}, 16384, 1, 128, 0); });
    Fixture f;
    const auto before = f.pool->snapshot();
    CHECK(before.payload_capacity_bytes + before.fixed_metadata_bytes <= before.capacity_bytes);
    for (uint32_t p = 0; p < 128; ++p) f.read(p, 0);
    const auto after = f.pool->snapshot();
    CHECK(after.hash_buckets == before.hash_buckets);
    CHECK(after.fixed_metadata_bytes == before.fixed_metadata_bytes);
    CHECK(after.cached_nodes <= after.frame_capacity);
    CHECK(after.mini_pages == after.cached_nodes);
    CHECK(after.allocated_bytes <= after.payload_capacity_bytes);
    must_throw([&] { f.pool->prefetch({{0, 8}}, true); });
    auto all = f.pool->prefetch({{0, MiniPageBufferPool::all_slots}}, true);
    CHECK(all[0]);
    f.stats.reset();
    CHECK(f.stats.clock_candidates == 0 && f.stats.frame_capacity_bypasses == 0);
}

void last_deleted_slot_releases_descriptor() {
    Fixture f({4096, 64, 8}, 256);
    {
        MiniPageBufferPool::WriteAccess access(*f.pool, 0);
        f.layout.set_occupied(access.page_data(), 0, false);
        access.commit();
    }
    CHECK(f.pool->cached(0, 0)); // dirty deletion must shadow the old disk record
    { MiniPageBufferPool::ReadAccess access(*f.pool, 0); CHECK(!access.read(0)); }
    f.pool->flush_all_dirty();
    CHECK(f.pool->snapshot().mini_pages == 0);
    CHECK(f.pool->snapshot().cached_nodes == 0);
    CHECK(f.pool->dirty_page_count() == 0);
    CHECK(f.read(1, 0) == 1000); // reuse the freed descriptor and frame
    { MiniPageBufferPool::ReadAccess access(*f.pool, 0); CHECK(!access.read(0)); }
    CHECK(!f.pool->cached(0, 0));
}

void small_cache_write_through() {
    Fixture f({4096, 64, 8}, 256);
    f.write(0, 0, 111); // a single slot fits
    f.write(0, 1, 222); // two slots do not; merge instead of exceeding the budget
    f.write(1, 0, 333);
    f.pool->flush_all_dirty();
    CHECK(f.file->value(0, 0) == 111);
    CHECK(f.file->value(0, 1) == 222);
    CHECK(f.file->value(0, 2) == 2);
    CHECK(f.file->value(1, 0) == 333);
    CHECK(f.stats.mini_page_write_throughs > 0);
    CHECK(f.pool->snapshot().allocated_bytes <= 256);
}

void prefetch_dedup_and_versions() {
    Fixture f({4096, 64, 8}, 16384, 0);
    auto pages = f.pool->prefetch({{0, 0}, {0, 1}, {1, 0}}, true);
    CHECK(f.file->reads == 2);
    CHECK(pages[0] == pages[1]);
    for (uint16_t s : {0, 1}) {
        MiniPageBufferPool::ReadAccess a(*f.pool, 0, false, true, false, pages[s]);
        CHECK(a.read(s));
    }
    CHECK(f.file->reads == 2);
    f.write(0, 0, 789);
    f.pool->flush_all_dirty();
    {
        MiniPageBufferPool::ReadAccess a(*f.pool, 0, false, true, false, pages[0]);
        CHECK(a.read(1)); // a missing slot from a stale prefetch must reread
        uint64_t value;
        std::memcpy(&value, a.read(0), sizeof(value));
        CHECK(value == 789);
    }
    CHECK(f.file->reads >= 4);
    Fixture hits;
    hits.read(0, 0);
    const auto before = hits.file->reads.load();
    auto cached = hits.pool->prefetch({{0, 0}}, true);
    CHECK(!cached[0]);
    CHECK(hits.file->reads == before);
}

void failure_retains_dirty_data() {
    Fixture f;
    f.write(0, 0, 55);
    f.file->fail_write = true;
    must_throw([&] { f.pool->flush_all_dirty(); });
    CHECK(f.pool->dirty_page_count() == 1);
    CHECK(f.read(0, 0) == 55);
    f.file->fail_write = false;
    f.pool->flush_all_dirty();
    CHECK(f.file->value(0, 0) == 55);
    f.file->fail_read = true;
    must_throw([&] { f.read(1, 0); });
    CHECK(!f.pool->cached(1, 0));
    f.file->fail_read = false;
    CHECK(f.read(1, 0) == 1000);
}

void randomized_read_write_delete() {
    Fixture f({4096, 392, 10}, 8192, .20, 32);
    std::vector<std::vector<uint64_t>> expected(32, std::vector<uint64_t>(10));
    std::vector<std::vector<bool>> present(32, std::vector<bool>(10, true));
    for (uint32_t p = 0; p < 32; ++p)
        for (uint16_t s = 0; s < 10; ++s) expected[p][s] = p * 1000 + s;
    std::mt19937 rng(391);
    for (unsigned i = 0; i < 20000; ++i) {
        uint32_t p = rng() % 32;
        uint16_t s = rng() % 10;
        switch (rng() % 4) {
        case 0: {
            MiniPageBufferPool::WriteAccess access(*f.pool, p);
            char* page = access.page_data();
            present[p][s] = !present[p][s];
            f.layout.set_occupied(page, s, present[p][s]);
            if (present[p][s]) {
                expected[p][s] = rng();
                std::memcpy(page + f.layout.slot_offset(s), &expected[p][s], sizeof(uint64_t));
            }
            access.commit();
            break;
        }
        case 1:
            if (present[p][s]) { expected[p][s] = rng(); f.write(p, s, expected[p][s]); }
            break;
        default: {
            MiniPageBufferPool::ReadAccess access(*f.pool, p);
            const char* value = access.read(s);
            CHECK((value != nullptr) == present[p][s]);
            if (value) {
                uint64_t n;
                std::memcpy(&n, value, sizeof(n));
                CHECK(n == expected[p][s]);
            }
        }
        }
        CHECK(f.pool->snapshot().allocated_bytes <= 8192);
    }
    f.pool->flush_all_dirty();
    for (uint32_t p = 0; p < 32; ++p) {
        for (uint16_t s = 0; s < 10; ++s) {
            CHECK(f.layout.occupied(f.file->pages[p].data(), s) == present[p][s]);
            if (present[p][s]) CHECK(f.file->value(p, s) == expected[p][s]);
        }
    }
    CHECK(f.stats.mini_page_write_throughs > 0);
    CHECK(f.stats.pages_flushed > 0);
}

void concurrent_updates_and_flush() {
    Fixture f({4096, 64, 8}, 4096);
    f.pool->start_bg_flush(.20f, .10f);
    std::vector<std::thread> workers;
    for (unsigned t = 0; t < 6; ++t) workers.emplace_back([&, t] {
        for (unsigned i = 0; i < 300; ++i) {
            {
                MiniPageBufferPool::WriteAccess access(*f.pool, 0);
                char* value = access.write(0);
                uint64_t n;
                std::memcpy(&n, value, sizeof(n));
                ++n;
                std::memcpy(value, &n, sizeof(n));
                access.commit();
            }
            f.read(1 + (i + t) % 100, 0);
            if (i % 17 == 0) f.pool->flush_dirty_budget(1);
        }
    });
    for (auto& worker : workers) worker.join();
    f.pool->stop_bg_flush();
    CHECK(f.read(0, 0) == 1800);
    f.pool->flush_all_dirty();
    CHECK(f.file->value(0, 0) == 1800);
    CHECK(f.pool->snapshot().allocated_bytes <= 4096);
}

void hits_during_writeback_and_background_errors() {
    using namespace std::chrono_literals;
    Fixture f({4096, 64, 8}, 512);
    f.write(0, 0, 55);
    f.read(0, 1);
    f.read(1, 0);
    std::promise<void> entered, release;
    auto entered_future = entered.get_future();
    auto release_future = release.get_future().share();
    f.file->before_write = [&] { entered.set_value(); release_future.wait(); };
    auto flushing = std::async(std::launch::async, [&] { f.pool->flush_all_dirty(); });
    const bool started = entered_future.wait_for(5s) == std::future_status::ready;
    if (!started) { release.set_value(); flushing.get(); CHECK(started); }
    // The flush owns page zero's I/O lock. A resident hit must still complete;
    // another page's miss may evict its clean sibling while writeback is blocked.
    auto reading = std::async(std::launch::async, [&] {
        CHECK(f.read(0, 0) == 55);
        CHECK(f.read(2, 0) == 2000);
        CHECK(!f.pool->cached(0, 1));
    });
    const bool independent = reading.wait_for(5s) == std::future_status::ready;
    release.set_value();
    reading.get();
    flushing.get();
    f.file->before_write = {};
    CHECK(independent);
    CHECK(f.read(0, 0) == 55);
    CHECK(f.pool->dirty_page_count() == 0);

    // The worker's exception is sticky and becomes visible on the normal read path.
    Fixture failure;
    failure.write(0, 0, 99);
    std::promise<void> attempted;
    auto attempted_future = attempted.get_future();
    failure.file->before_write = [&] { attempted.set_value(); };
    failure.file->fail_write = true;
    failure.pool->start_bg_flush(0, 0);
    const bool tried = attempted_future.wait_for(5s) == std::future_status::ready;
    failure.pool->stop_bg_flush();
    CHECK(tried);
    CHECK(failure.pool->dirty_page_count() == 1);
    must_throw([&] { failure.read(0, 0); });
}

void posix_heap_roundtrip() {
    char path[] = "/tmp/bufann-mini-page-test-XXXXXX";
    const int descriptor = mkstemp(path);
    CHECK(descriptor >= 0);
    close(descriptor);
    try {
        {
            PosixHeapPageIO file(path, 4096, true, false);
            CHECK(file.grow(2) == 0);
            AlignedHeapPage page(4096);
            std::memset(page.data(), 0x6a, 4096);
            file.write(1, page.data());
            must_throw([&] { file.read(2, page.data()); });
        }
        PosixHeapPageIO file(path, 4096, false, false);
        CHECK(file.total_pages() == 2);
        AlignedHeapPage page(4096);
        file.read(1, page.data());
        for (size_t i = 0; i < 4096; ++i) CHECK(page.data()[i] == 0x6a);
    } catch (...) { unlink(path); throw; }
    unlink(path);
}

int main() {
    try {
        using Test = void(*)();
        for (const auto& test : std::vector<std::pair<const char*, Test>>{
            {"arena wrap and free lists", arena_wrap_and_holes},
            {"grouping and generic slot sizes", grouping_and_generic_slots},
            {"admission and temporary page sharing", admission_and_miss_sharing},
            {"dirty merge and deleted slot reuse", writeback_preserves_siblings_and_reuse},
            {"CLOCK individual-slot eviction", clock_reclaims_individual_slots},
            {"bounded CLOCK and dirty pressure", bounded_clock_and_dirty_pressure},
            {"failed multi-slot commit atomicity", failed_multislot_commit_is_atomic},
            {"configuration and fixed metadata", configuration_and_fixed_metadata},
            {"last-slot deletion and descriptor reuse", last_deleted_slot_releases_descriptor},
            {"small-cache write-through", small_cache_write_through},
            {"prefetch deduplication and versions", prefetch_dedup_and_versions},
            {"I/O failure preservation", failure_retains_dirty_data},
            {"randomized reference model", randomized_read_write_delete},
            {"concurrent updates, eviction and flush", concurrent_updates_and_flush},
            {"hits during writeback and background errors", hits_during_writeback_and_background_errors},
            {"POSIX file roundtrip", posix_heap_roundtrip}}) {
            test.second();
            std::cout << "PASS: " << test.first << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << std::endl;
        return 1;
    }
}
