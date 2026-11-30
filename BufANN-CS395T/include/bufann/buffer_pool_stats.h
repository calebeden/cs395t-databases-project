#pragma once

#include <atomic>
#include <cstdint>
#include <string>

namespace diskann { namespace inplace {

struct InPlaceIOStats {
    std::atomic<uint64_t> sequential_read_ios{0};
    std::atomic<uint64_t> sequential_read_bytes{0};
    std::atomic<uint64_t> buffer_pool_write_ios{0};

    std::atomic<uint64_t> cache_hits{0};
    std::atomic<uint64_t> cache_misses{0};
    std::atomic<uint64_t> evictions{0};
    std::atomic<uint64_t> dirty_evictions{0};
    std::atomic<uint64_t> page_fault_total{0};
    std::atomic<uint64_t> page_fault_with_evict{0};
    std::atomic<uint64_t> page_fault_no_evict{0};
    std::atomic<uint64_t> page_fault_total_ns{0};
    std::atomic<uint64_t> page_in_ns{0};
    std::atomic<uint64_t> eviction_total_ns{0};
    std::atomic<uint64_t> eviction_scan_ns{0};
    std::atomic<uint64_t> eviction_wait_pins_ns{0};
    std::atomic<uint64_t> eviction_flush_ns{0};
    std::atomic<uint64_t> page_fault_page_table_ns{0};
    std::atomic<uint64_t> page_fault_frame_setup_ns{0};

    // Batched pin via libaio. Tracked separately to keep batch I/O distinguishable
    // in-process; the driver folds these into the simple page_fault_* / page_in_ns
    // counters before emitting JSON.
    std::atomic<uint64_t> batch_pin_calls{0};
    std::atomic<uint64_t> batch_misses_total{0};
    std::atomic<uint64_t> batch_with_evict{0};
    std::atomic<uint64_t> batch_no_evict{0};
    std::atomic<uint64_t> batch_io_ns_total{0};

    std::atomic<uint64_t> pages_flushed{0};
    std::atomic<uint64_t> dirty_page_bytes_flushed{0};

    std::atomic<uint64_t> total_inserts{0};
    std::atomic<uint64_t> total_deletes{0};

    std::atomic<uint64_t> repair_queue_length{0};

    std::atomic<uint64_t> query_comparable_cpu_ns{0};
    std::atomic<uint64_t> query_comparable_cmps{0};
    std::atomic<uint64_t> query_io_ns{0};
    std::atomic<uint64_t> update_io_ns{0};
    std::atomic<uint64_t> total_io_ns{0};

    std::atomic<uint64_t> clock_candidates{0};
    std::atomic<uint64_t> frame_capacity_bypasses{0};

    // Mini-page counters: node admissions and frame reclamation. Legacy
    // promotion/growth counters remain zero for the fixed-frame backend.
    std::atomic<uint64_t> mini_page_admissions{0};
    std::atomic<uint64_t> mini_page_admission_skips{0};
    std::atomic<uint64_t> mini_page_promotions{0};
    std::atomic<uint64_t> mini_page_grows{0};
    std::atomic<uint64_t> mini_page_cold_records{0};
    std::atomic<uint64_t> mini_page_write_throughs{0};

    void   reset();
    std::string to_json() const;
    void record_io_ns(bool is_query, uint64_t ns) {
        total_io_ns.fetch_add(ns, std::memory_order_relaxed);
        if (is_query) {
            query_io_ns.fetch_add(ns, std::memory_order_relaxed);
        } else {
            update_io_ns.fetch_add(ns, std::memory_order_relaxed);
        }
    }
};

}}
