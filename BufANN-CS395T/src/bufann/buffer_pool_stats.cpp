#include "bufann/buffer_pool_stats.h"
#include <sstream>

namespace diskann { namespace inplace {

void InPlaceIOStats::reset() {
    clock_candidates.store(0);
    frame_capacity_bypasses.store(0);
    sequential_read_ios.store(0);
    sequential_read_bytes.store(0);
    buffer_pool_write_ios.store(0);
    cache_hits.store(0);
    cache_misses.store(0);
    evictions.store(0);
    dirty_evictions.store(0);
    page_fault_total.store(0);
    page_fault_with_evict.store(0);
    page_fault_no_evict.store(0);
    page_fault_total_ns.store(0);
    page_in_ns.store(0);
    eviction_total_ns.store(0);
    eviction_scan_ns.store(0);
    eviction_wait_pins_ns.store(0);
    eviction_flush_ns.store(0);
    page_fault_page_table_ns.store(0);
    page_fault_frame_setup_ns.store(0);
    batch_pin_calls.store(0);
    batch_misses_total.store(0);
    batch_with_evict.store(0);
    batch_no_evict.store(0);
    batch_io_ns_total.store(0);
    pages_flushed.store(0);
    dirty_page_bytes_flushed.store(0);
    total_inserts.store(0);
    total_deletes.store(0);
    repair_queue_length.store(0);
    query_comparable_cpu_ns.store(0);
    query_comparable_cmps.store(0);
    query_io_ns.store(0);
    update_io_ns.store(0);
    mini_page_admissions.store(0);
    mini_page_admission_skips.store(0);
    mini_page_promotions.store(0);
    mini_page_grows.store(0);
    mini_page_cold_records.store(0);
    mini_page_write_throughs.store(0);
    total_io_ns.store(0);
}

std::string InPlaceIOStats::to_json() const {
    std::ostringstream ss;
    ss << "{\"mini_page_backend\":\"fixed_frames_clock\","
       << "\"clock_candidates\":" << clock_candidates.load() << ","
       << "\"frame_capacity_bypasses\":" << frame_capacity_bypasses.load() << ","
       << "\"sequential_read_ios\":" << sequential_read_ios.load() << ","
       << "\"sequential_read_bytes\":" << sequential_read_bytes.load() << ","
       << "\"buffer_pool_write_ios\":" << buffer_pool_write_ios.load() << ","
       << "\"cache_hits\":" << cache_hits.load() << ","
       << "\"cache_misses\":" << cache_misses.load() << ","
       << "\"evictions\":" << evictions.load() << ","
       << "\"dirty_evictions\":" << dirty_evictions.load() << ","
       << "\"page_fault_total\":" << page_fault_total.load() << ","
       << "\"page_fault_with_evict\":" << page_fault_with_evict.load() << ","
       << "\"page_fault_no_evict\":" << page_fault_no_evict.load() << ","
       << "\"page_fault_total_ns\":" << page_fault_total_ns.load() << ","
       << "\"page_in_ns\":" << page_in_ns.load() << ","
       << "\"eviction_total_ns\":" << eviction_total_ns.load() << ","
       << "\"eviction_scan_ns\":" << eviction_scan_ns.load() << ","
       << "\"eviction_wait_pins_ns\":" << eviction_wait_pins_ns.load() << ","
       << "\"eviction_flush_ns\":" << eviction_flush_ns.load() << ","
       << "\"page_fault_page_table_ns\":" << page_fault_page_table_ns.load() << ","
       << "\"page_fault_frame_setup_ns\":" << page_fault_frame_setup_ns.load() << ","
       << "\"pages_flushed\":" << pages_flushed.load() << ","
       << "\"dirty_page_bytes_flushed\":" << dirty_page_bytes_flushed.load()
       << ","
       << "\"total_inserts\":" << total_inserts.load() << ","
       << "\"total_deletes\":" << total_deletes.load() << ","
       << "\"query_comparable_cpu_ns\":" << query_comparable_cpu_ns.load() << ","
       << "\"query_comparable_cmps\":" << query_comparable_cmps.load() << ","
       << "\"query_io_ns\":" << query_io_ns.load() << ","
       << "\"update_io_ns\":" << update_io_ns.load() << ","
       << "\"mini_page_admissions\":" << mini_page_admissions.load() << ","
       << "\"mini_page_admission_skips\":" << mini_page_admission_skips.load() << ","
       << "\"mini_page_promotions\":" << mini_page_promotions.load() << ","
       << "\"mini_page_grows\":" << mini_page_grows.load() << ","
       << "\"mini_page_cold_records\":" << mini_page_cold_records.load() << ","
       << "\"mini_page_write_throughs\":" << mini_page_write_throughs.load() << ","
       << "\"total_io_ns\":" << total_io_ns.load()
       << "}";
    return ss.str();
}


}}
