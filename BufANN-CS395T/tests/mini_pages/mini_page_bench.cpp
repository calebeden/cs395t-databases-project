// Storage-free cache microbenchmark; this is not an ANN QPS benchmark.
// Uses the public interface shared with the circular implementation for comparison.
#include "bufann/mini_page_buffer_pool.h"

#include <chrono>
#include <cstring>
#include <iostream>
#include <stdexcept>

using namespace diskann::inplace;

class MemoryHeap final : public HeapPageIO {
 public:
    explicit MemoryHeap(HeapPageLayout layout) : _image(layout.page_size) {
        for (uint16_t slot = 0; slot < layout.slots_per_page; ++slot) {
            layout.set_occupied(_image.data(), slot, true);
            std::memset(_image.data() + layout.slot_offset(slot), slot + 1, layout.slot_size);
        }
    }
    void read(uint32_t, char* out) override { std::memcpy(out, _image.data(), _image.size()); }
    void write(uint32_t, const char*) override { throw std::logic_error("read-only benchmark"); }
    uint32_t grow(uint32_t) override { throw std::logic_error("fixed benchmark heap"); }
    uint32_t total_pages() const override { return 8192; }
    void set_total_pages(uint32_t) override { throw std::logic_error("fixed benchmark heap"); }
 private:
    std::vector<char> _image;
};

int main() {
    const HeapPageLayout layout{4096, 392, 10};
    constexpr size_t operations = 1000000;
    std::cout << "workload,ns_per_access,hits,misses,resident_nodes,checksum\n";
    for (int workload = 0; workload < 3; ++workload) {
        InPlaceIOStats stats;
        MiniPagePoolConfig config;
        config.capacity_bytes = 1024 * 1024;
        config.read_admission_probability = 1.0; // equal policy in both implementations
        MiniPageBufferPool pool(layout, config, std::make_unique<MemoryHeap>(layout), &stats);
        for (uint32_t page = 0; page < 128; ++page) pool.warm_page(page);
        stats.reset();
        uint64_t checksum = 0;
        uint64_t rng = 123456789;
        const auto start = std::chrono::steady_clock::now();
        for (size_t i = 0; i < operations; ++i) {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            const uint16_t slot = static_cast<uint16_t>((rng >> 32) % 10);
            // All hits; uniform churn; 90% requests to a small hot set.
            const uint32_t page = workload == 0 || (workload == 2 && rng % 10 != 0)
                ? (rng >> 16) % 128 : (rng >> 16) % 8192;
            MiniPageBufferPool::ReadAccess access(pool, page);
            checksum += static_cast<unsigned char>(*access.read(slot));
        }
        const double ns = std::chrono::duration<double, std::nano>(
            std::chrono::steady_clock::now() - start).count();
        const char* names[] = {"resident_hits", "uniform_churn", "skewed_90_percent"};
        std::cout << names[workload] << ',' << ns / operations << ',' << stats.cache_hits.load()
                  << ',' << stats.cache_misses.load() << ',' << pool.snapshot().cached_nodes
                  << ',' << checksum << '\n';
    }
}
