#pragma once

#include "bufann/buffer_pool_stats.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace diskann { namespace inplace {

struct HeapPageLayout {
    uint32_t page_size;
    uint32_t slot_size;
    uint16_t slots_per_page;
    size_t header_bytes() const { return 8 + (slots_per_page + 7) / 8; }
    size_t slot_offset(uint16_t slot) const {
        return header_bytes() + static_cast<size_t>(slot) * slot_size;
    }
    bool occupied(const char* page, uint16_t slot) const;
    void set_occupied(char* page, uint16_t slot, bool present) const;
    void validate() const;
};

class AlignedHeapPage {
 public:
    explicit AlignedHeapPage(size_t size);
    ~AlignedHeapPage();
    AlignedHeapPage(const AlignedHeapPage&) = delete;
    AlignedHeapPage& operator=(const AlignedHeapPage&) = delete;
    char* data() { return _data; }
    const char* data() const { return _data; }
 private:
    char* _data = nullptr;
};

struct HeapReadRequest { uint32_t page_id; char* destination; };

// The cache is independent of the storage API. Production uses POSIX direct
// I/O plus a Linux AIO subclass; tests can supply a deterministic memory file.
class HeapPageIO {
 public:
    virtual ~HeapPageIO() = default;
    virtual void read(uint32_t page_id, char* destination) = 0;
    virtual void read_batch(const std::vector<HeapReadRequest>& requests);
    virtual void write(uint32_t page_id, const char* source) = 0;
    virtual uint32_t grow(uint32_t count) = 0;
    virtual uint32_t total_pages() const = 0;
    virtual void set_total_pages(uint32_t count) = 0;
};

class PosixHeapPageIO : public HeapPageIO {
 public:
    PosixHeapPageIO(const std::string& path, uint32_t page_size, bool truncate,
                    bool direct_io = true);
    ~PosixHeapPageIO() override;
    void read(uint32_t page_id, char* destination) override;
    void write(uint32_t page_id, const char* source) override;
    uint32_t grow(uint32_t count) override;
    uint32_t total_pages() const override { return _total_pages.load(); }
    void set_total_pages(uint32_t count) override;
 protected:
    int fd() const { return _fd; }
    uint32_t page_size() const { return _page_size; }
 private:
    int _fd = -1;
    uint32_t _page_size;
    std::atomic<uint32_t> _total_pages{0};
    std::mutex _grow_mutex;
};

struct MiniPagePoolConfig {
    size_t capacity_bytes = 64 * 1024 * 1024;
    double read_admission_probability = 1.0;
    double second_chance_ratio = 0.10; // deprecated, ignored
    uint32_t clock_scan_budget = 64;
    uint32_t flush_budget_pages = 32;
    uint32_t flush_wakeup_ms = 100;
};

// Byte-oriented: slot size is supplied by InPlaceGraphStore for float/int8/uint8
// or any future vector representation. No vector-specific code lives here.
class MiniPageBufferPool {
 public:
    static constexpr uint32_t kPinBatchMax = 256;
    static constexpr uint16_t all_slots = UINT16_MAX;
    struct NodeRequest { uint32_t page_id; uint16_t slot; };
    struct PrefetchedPage {
        uint32_t page_id;
        uint64_t version;
        std::shared_ptr<AlignedHeapPage> bytes;
    };
    struct Snapshot {
        size_t capacity_bytes, allocated_bytes, mini_pages, cached_nodes, dirty_pages;
        size_t frame_capacity, payload_capacity_bytes, fixed_metadata_bytes;
        size_t hash_buckets; // Bucket/node allocator overhead is implementation-dependent.
    };

    MiniPageBufferPool(HeapPageLayout layout, MiniPagePoolConfig config,
                      std::unique_ptr<HeapPageIO> file, InPlaceIOStats* stats);
    ~MiniPageBufferPool();
    MiniPageBufferPool(const MiniPageBufferPool&) = delete;
    MiniPageBufferPool& operator=(const MiniPageBufferPool&) = delete;

    // Guards own record copies. Cache eviction never invalidates
    // a pointer returned by a guard. Only one write guard per page is active.
    class PageAccess {
     public:
        const char* read(uint16_t slot);
        virtual ~PageAccess() = default;
        PageAccess(const PageAccess&) = delete;
        PageAccess& operator=(const PageAccess&) = delete;
     protected:
        friend class MiniPageBufferPool;
        PageAccess(MiniPageBufferPool& pool, uint32_t page, bool write,
                   bool full_page, bool admit, bool sequential,
                   std::shared_ptr<PrefetchedPage> prefetched);
        struct SlotCopy {
            std::vector<char> bytes;
            bool present;
            bool dirty = false;
            std::vector<char> before; // allocated only when a node is made writable
        };
        MiniPageBufferPool& _pool;
        uint32_t _page;
        bool _write, _admit, _sequential;
        std::shared_lock<std::shared_mutex> _read_lock;
        std::unique_lock<std::shared_mutex> _write_lock;
        std::shared_ptr<PrefetchedPage> _prefetched;
        std::shared_ptr<AlignedHeapPage> _full;
        std::unique_ptr<AlignedHeapPage> _original;
        std::map<uint16_t, SlotCopy> _slots;
    };
    class ReadAccess final : public PageAccess {
     public:
        ReadAccess(MiniPageBufferPool& pool, uint32_t page, bool full_page = false,
                   bool admit = true, bool sequential = false,
                   std::shared_ptr<PrefetchedPage> prefetched = {});
    };
    class WriteAccess final : public PageAccess {
     public:
        WriteAccess(MiniPageBufferPool& pool, uint32_t page, bool full_page = false,
                    bool sequential = false,
                    std::shared_ptr<PrefetchedPage> prefetched = {});
        char* write(uint16_t slot);
        void mark_dirty(uint16_t slot);
        char* page_data(); // allocation/reclamation only; creates a temporary full image
        void commit();    // explicit: I/O failure propagates and must be handled
     private:
        bool _committed = false;
    };

    std::vector<std::shared_ptr<PrefetchedPage>> prefetch(
        const std::vector<NodeRequest>& requests, bool query, bool sequential = false);
    void warm_page(uint32_t page);
    void warm_node(uint32_t page, uint16_t slot);
    uint32_t flush_dirty_budget(uint32_t max_pages);
    void flush_all_dirty() { (void)flush_dirty_budget(0); }
    void start_bg_flush(float high = 0.70f, float low = 0.30f);
    void stop_bg_flush();
    void set_flush_budget_pages_per_cycle(uint32_t pages);
    uint32_t dirty_page_count() const;
    double dirty_ratio() const;
    Snapshot snapshot() const;
    bool cached(uint32_t page, uint16_t slot) const;
    uint32_t grow_heap(uint32_t count) { return _file->grow(count); }
    uint32_t total_pages() const { return _file->total_pages(); }
    void set_total_pages(uint32_t pages) { _file->set_total_pages(pages); }
    size_t capacity_bytes() const { return _config.capacity_bytes; }
    const HeapPageLayout& layout() const { return _layout; }

 private:
    struct Record {
        uint16_t slot;
        bool present;
        std::vector<char> bytes;
    };
    static constexpr uint32_t invalid = UINT32_MAX;
    struct Slot {
        uint32_t frame = invalid;
        bool present = false, dirty = false, referenced = false;
    };
    struct Descriptor {
        uint32_t page = invalid, count = 0, dirty = 0;
        uint32_t prev = invalid, next = invalid;
    };
    struct Frame { uint32_t owner = invalid; uint16_t slot = 0; };
    Slot& slot_entry(uint32_t id, uint16_t slot) const {
        return _slots[static_cast<size_t>(id) * _layout.slots_per_page + slot];
    }
    char* value(uint32_t frame) const {
        return reinterpret_cast<char*>(_payload.get()) + static_cast<size_t>(frame) * _stride;
    }
    void queue_dirty(uint32_t id);
    void unqueue_dirty(uint32_t id);
    void release_slot(uint32_t id, uint16_t slot);
    uint32_t take_frame(uint32_t excluded, size_t& budget);
    uint32_t create_descriptor(uint32_t page);
    bool admit_slot(uint32_t page, uint16_t slot, const char* bytes);
    bool install(uint32_t page, const std::vector<Record>& records);

    struct PageLatch {
        std::shared_mutex data;
        std::mutex io;
        uint64_t version = 0; // protected by data
    };
    static constexpr size_t latch_count = 4096;
    PageLatch& latch(uint32_t page) { return _latches[page % latch_count]; }
    bool should_admit() const;
    void check_background_error() const;
    bool read_slot(uint32_t page, uint16_t slot, char* out, bool admit,
                   bool query, bool sequential, const PrefetchedPage* prefetched,
                   bool force_admit = false,
                   std::shared_ptr<PrefetchedPage>* retain_miss = nullptr);
    std::shared_ptr<AlignedHeapPage> read_page(uint32_t page, bool query, bool sequential);
    void physical_read(uint32_t page, char* out, bool query, bool sequential);
    void overlay(uint32_t page, char* out) const; // cache mutex held
    void apply_records(char* page, const std::vector<Record>& records) const;
    void write_records(uint32_t page, const std::vector<Record>& records);
    void flush_page(uint32_t page, std::unique_lock<std::mutex>& lock,
                    const std::vector<Record>* extra = nullptr);

    HeapPageLayout _layout;
    MiniPagePoolConfig _config;
    std::unique_ptr<HeapPageIO> _file;
    InPlaceIOStats* _stats;
    mutable std::mutex _mutex;
    size_t _stride = 0, _frame_count = 0, _hand = 0;
    std::unique_ptr<uint64_t[]> _payload;
    std::unique_ptr<Slot[]> _slots;
    std::vector<Frame> _frames;
    std::vector<Descriptor> _descriptors;
    std::vector<uint32_t> _free_frames, _free_descriptors;
    std::unordered_map<uint32_t, uint32_t> _pages;
    uint32_t _dirty_head = invalid, _dirty_tail = invalid;
    std::atomic<bool> _pressure{false};
    size_t _dirty_pages = 0;
    size_t _dirty_bytes = 0;
    std::array<PageLatch, latch_count> _latches;
    std::atomic<bool> _flush_running{false};
    std::atomic<uint32_t> _flush_budget;
    std::thread _flush_thread;
    mutable std::mutex _flush_mutex;
    std::condition_variable _flush_cv;
    std::atomic<bool> _background_failed{false};
    std::exception_ptr _background_error;
};

uint64_t thread_page_access_count();
uint64_t thread_physical_reads_count();

}} // namespace diskann::inplace
