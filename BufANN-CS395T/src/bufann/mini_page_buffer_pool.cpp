#include "bufann/mini_page_buffer_pool.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <set>
#include <stdexcept>

namespace diskann { namespace inplace {
namespace {
thread_local uint64_t page_accesses = 0;
thread_local uint64_t physical_reads = 0;
using Clock = std::chrono::steady_clock;
uint64_t elapsed(Clock::time_point start) {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now() - start).count());
}
}
uint64_t thread_page_access_count() { return page_accesses; }
uint64_t thread_physical_reads_count() { return physical_reads; }

MiniPageBufferPool::MiniPageBufferPool(HeapPageLayout layout, MiniPagePoolConfig config,
                                     std::unique_ptr<HeapPageIO> file, InPlaceIOStats* stats)
    : _layout(layout), _config(config), _file(std::move(file)), _stats(stats),
      _flush_budget(config.flush_budget_pages) {
    _layout.validate();
    if (!_file || !_stats || !std::isfinite(config.read_admission_probability) ||
        config.read_admission_probability < 0 || config.read_admission_probability > 1 ||
        !config.flush_budget_pages || !config.flush_wakeup_ms || !config.clock_scan_budget)
        throw std::invalid_argument("invalid mini-page pool configuration");
    _stride = (static_cast<size_t>(layout.slot_size) + 7) / 8 * 8;
    const size_t per_frame = _stride + sizeof(Frame) + sizeof(Descriptor) +
        static_cast<size_t>(layout.slots_per_page) * sizeof(Slot) + 2 * sizeof(uint32_t);
    _frame_count = config.capacity_bytes / per_frame;
    if (!_frame_count || _frame_count >= invalid)
        throw std::invalid_argument("mini-page budget cannot represent its node frames");
    _payload.reset(new uint64_t[_frame_count * (_stride / 8)]);
    _slots.reset(new Slot[_frame_count * layout.slots_per_page]);
    _frames.resize(_frame_count);
    _descriptors.resize(_frame_count);
    _free_frames.reserve(_frame_count);
    _free_descriptors.reserve(_frame_count);
    _pages.reserve(_frame_count); // No rehash while live descriptors <= frame count.
    for (size_t i = _frame_count; i-- > 0;) {
        _free_frames.push_back(static_cast<uint32_t>(i));
        _free_descriptors.push_back(static_cast<uint32_t>(i));
    }
}

MiniPageBufferPool::~MiniPageBufferPool() { stop_bg_flush(); }

void MiniPageBufferPool::queue_dirty(uint32_t id) {
    auto& d = _descriptors[id];
    d.prev = _dirty_tail;
    d.next = invalid;
    if (_dirty_tail != invalid) _descriptors[_dirty_tail].next = id;
    else _dirty_head = id;
    _dirty_tail = id;
    ++_dirty_pages;
}
void MiniPageBufferPool::unqueue_dirty(uint32_t id) {
    auto& d = _descriptors[id];
    if (d.prev != invalid) _descriptors[d.prev].next = d.next;
    else _dirty_head = d.next;
    if (d.next != invalid) _descriptors[d.next].prev = d.prev;
    else _dirty_tail = d.prev;
    d.prev = d.next = invalid;
    --_dirty_pages;
}
void MiniPageBufferPool::release_slot(uint32_t id, uint16_t slot) {
    auto& d = _descriptors[id];
    auto& e = slot_entry(id, slot);
    assert(e.frame != invalid && !e.dirty && d.count != 0);
    _frames[e.frame].owner = invalid;
    _free_frames.push_back(e.frame);
    e = Slot{};
    if (--d.count == 0) {
        _pages.erase(d.page);
        d = Descriptor{};
        _free_descriptors.push_back(id);
    }
}
uint32_t MiniPageBufferPool::take_frame(uint32_t excluded, size_t& budget) {
    size_t scanned = 0;
    while (_free_frames.empty() && budget) {
        --budget;
        ++scanned;
        const auto f = _frames[_hand];
        _hand = (_hand + 1 == _frame_count) ? 0 : _hand + 1;
        if (f.owner == invalid || _descriptors[f.owner].page == excluded) continue;
        auto& e = slot_entry(f.owner, f.slot);
        if (e.referenced) { e.referenced = false; continue; }
        if (e.dirty) continue;
        release_slot(f.owner, f.slot);
        _stats->evictions.fetch_add(1, std::memory_order_relaxed);
        _stats->mini_page_cold_records.fetch_add(1, std::memory_order_relaxed);
    }
    if (scanned) _stats->clock_candidates.fetch_add(scanned, std::memory_order_relaxed);
    if (_free_frames.empty()) {
        // Coalesce notifications. The timed wakeup also bounds a missed notification.
        if (_dirty_pages && !_pressure.exchange(true, std::memory_order_relaxed))
            _flush_cv.notify_one();
        return invalid;
    }
    const auto f = _free_frames.back();
    _free_frames.pop_back();
    return f;
}

uint32_t MiniPageBufferPool::create_descriptor(uint32_t page) {
    assert(!_free_descriptors.empty());
    const auto id = _free_descriptors.back();
    _pages.emplace(page, id); // May throw; nothing is published before this succeeds.
    _free_descriptors.pop_back();
    _descriptors[id].page = page;
    return id;
}

// The common read-admission path uses no temporary records or reservation vector.
// Unlike a multi-slot commit, it may evict a clean sibling on the same page.
bool MiniPageBufferPool::admit_slot(uint32_t page, uint16_t slot, const char* bytes) {
    size_t budget = std::min<size_t>(_config.clock_scan_budget, 2 * _frame_count);
    const auto frame = take_frame(invalid, budget);
    if (frame == invalid) {
        _stats->frame_capacity_bypasses.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    // CLOCK may have removed this page's last slot, so look it up after scanning.
    const auto it = _pages.find(page);
    uint32_t id;
    try { id = it == _pages.end() ? create_descriptor(page) : it->second; }
    catch (...) { _free_frames.push_back(frame); throw; }
    auto& e = slot_entry(id, slot);
    assert(e.frame == invalid);
    e = Slot{frame, true, false, true};
    _frames[frame] = Frame{id, slot};
    ++_descriptors[id].count;
    std::memcpy(value(frame), bytes, _layout.slot_size);
    return true;
}

// Caller holds the page I/O lock and cache mutex. Reserve before publishing.
bool MiniPageBufferPool::install(uint32_t page, const std::vector<Record>& records) {
    auto it = _pages.find(page);
    uint32_t id = it == _pages.end() ? invalid : it->second;
    size_t missing = 0;
    for (const auto& r : records)
        if (id == invalid || slot_entry(id, r.slot).frame == invalid) ++missing;
    std::vector<uint32_t> reserved;
    reserved.reserve(missing);
    size_t budget = std::min<size_t>(_config.clock_scan_budget, 2 * _frame_count);
    for (size_t i = 0; i < missing; ++i) {
        const auto frame = take_frame(page, budget);
        if (frame == invalid) {
            for (auto f : reserved) _free_frames.push_back(f);
            _stats->frame_capacity_bypasses.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        reserved.push_back(frame);
    }
    if (id == invalid) {
        try { id = create_descriptor(page); }
        catch (...) { for (auto f : reserved) _free_frames.push_back(f); throw; }
    }
    auto& d = _descriptors[id];
    size_t next = 0;
    for (const auto& r : records) {
        auto& e = slot_entry(id, r.slot);
        if (e.frame == invalid) {
            e.frame = reserved[next++];
            _frames[e.frame] = Frame{id, r.slot};
            ++d.count;
        }
        if (r.present) std::memcpy(value(e.frame), r.bytes.data(), _layout.slot_size);
        e.present = r.present;
        e.referenced = true;
        if (!e.dirty) {
            if (d.dirty++ == 0) queue_dirty(id);
            e.dirty = true;
            _dirty_bytes += _stride;
        }
    }
    return true;
}

bool MiniPageBufferPool::should_admit() const {
    if (_config.read_admission_probability == 0) return false;
    if (_config.read_admission_probability == 1) return true;
    static std::atomic<uint64_t> seed{1};
    thread_local std::mt19937_64 rng(seed.fetch_add(1) * 0x9e3779b97f4a7c15ULL);
    return std::generate_canonical<double, 53>(rng) < _config.read_admission_probability;
}
void MiniPageBufferPool::check_background_error() const {
    // Errors are sticky. The ordinary hit path needs no flush-state mutex.
    if (!_background_failed.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lock(_flush_mutex);
    if (_background_error) std::rethrow_exception(_background_error);
}

void MiniPageBufferPool::physical_read(uint32_t page, char* out, bool query, bool sequential) {
    const auto begin = Clock::now();
    _file->read(page, out);
    const uint64_t ns = elapsed(begin);
    ++physical_reads;
    _stats->page_fault_total.fetch_add(1);
    _stats->page_fault_no_evict.fetch_add(1);
    _stats->page_fault_total_ns.fetch_add(ns);
    _stats->page_in_ns.fetch_add(ns);
    _stats->record_io_ns(query, ns);
    if (sequential) {
        _stats->sequential_read_ios.fetch_add(1);
        _stats->sequential_read_bytes.fetch_add(_layout.page_size);
    }
}

void MiniPageBufferPool::apply_records(char* page, const std::vector<Record>& records) const {
    for (const auto& r : records) {
        _layout.set_occupied(page, r.slot, r.present);
        if (r.present)
            std::memcpy(page + _layout.slot_offset(r.slot), r.bytes.data(), _layout.slot_size);
    }
}

void MiniPageBufferPool::overlay(uint32_t page, char* out) const {
    auto it = _pages.find(page);
    if (it == _pages.end()) return;
    for (uint16_t s = 0; s < _layout.slots_per_page; ++s) {
        const auto& e = slot_entry(it->second, s);
        if (e.frame == invalid || !e.dirty) continue;
        _layout.set_occupied(out, s, e.present);
        if (e.present) std::memcpy(out + _layout.slot_offset(s), value(e.frame), _layout.slot_size);
    }
}

std::shared_ptr<AlignedHeapPage> MiniPageBufferPool::read_page(
    uint32_t page, bool query, bool sequential) {
    check_background_error();
    std::lock_guard<std::mutex> io(latch(page).io);
    auto image = std::make_shared<AlignedHeapPage>(_layout.page_size);
    physical_read(page, image->data(), query, sequential);
    std::lock_guard<std::mutex> lock(_mutex);
    overlay(page, image->data());
    return image;
}

// The page I/O lock serializes dirty snapshots, commits, and writeback.
void MiniPageBufferPool::flush_page(uint32_t page, std::unique_lock<std::mutex>& lock,
                                   const std::vector<Record>* extra) {
    auto it = _pages.find(page);
    std::vector<Record> records;
    if (it != _pages.end()) {
        records.reserve(_descriptors[it->second].dirty);
        for (uint16_t s = 0; s < _layout.slots_per_page; ++s) {
            const auto& e = slot_entry(it->second, s);
            if (e.frame == invalid || !e.dirty) continue;
            records.push_back({s, e.present,
                e.present ? std::vector<char>(value(e.frame), value(e.frame) + _layout.slot_size)
                          : std::vector<char>{}});
        }
    }
    if (records.empty() && (!extra || extra->empty())) return;
    lock.unlock();
    try {
        AlignedHeapPage image(_layout.page_size);
        physical_read(page, image.data(), false, false);
        apply_records(image.data(), records);
        if (extra) apply_records(image.data(), *extra);
        const auto begin = Clock::now();
        _file->write(page, image.data());
        _stats->record_io_ns(false, elapsed(begin));
        _stats->pages_flushed.fetch_add(1);
        _stats->dirty_page_bytes_flushed.fetch_add(_layout.page_size);
    } catch (...) { lock.lock(); throw; }
    lock.lock();
    it = _pages.find(page);
    if (it == _pages.end()) return;
    const auto id = it->second;
    auto& d = _descriptors[id];
    if (extra) {
        for (const auto& r : *extra) {
            auto& e = slot_entry(id, r.slot);
            if (e.frame == invalid) continue;
            e.present = r.present;
            e.referenced = true;
            if (r.present) std::memcpy(value(e.frame), r.bytes.data(), _layout.slot_size);
        }
    }
    if (d.dirty) {
        unqueue_dirty(id);
        _dirty_bytes -= d.dirty * _stride;
        d.dirty = 0;
    }
    for (uint16_t s = 0; s < _layout.slots_per_page; ++s) {
        auto& e = slot_entry(id, s);
        if (e.frame == invalid) continue;
        e.dirty = false;
        if (!e.present) release_slot(id, s);
    }
}

bool MiniPageBufferPool::read_slot(uint32_t page, uint16_t slot, char* out, bool admit,
                                  bool query, bool sequential, const PrefetchedPage* prefetched,
                                  bool force_admit, std::shared_ptr<PrefetchedPage>* retain_miss) {
    if (slot >= _layout.slots_per_page) throw std::out_of_range("node slot");
    check_background_error();
    ++page_accesses;
    std::unique_lock<std::mutex> lock(_mutex);
    auto hit = [&]() -> int {
        auto it = _pages.find(page);
        if (it == _pages.end()) return -1;
        auto& entry = slot_entry(it->second, slot);
        if (entry.frame == invalid) return -1;
        const bool present = entry.present;
        if (present) std::memcpy(out, value(entry.frame), _layout.slot_size);
        entry.referenced = true;
        _stats->cache_hits.fetch_add(1);
        return present ? 1 : 0;
    };
    int result = hit();
    if (result >= 0) {
        return result != 0;
    }
    lock.unlock();
    std::unique_lock<std::mutex> io(latch(page).io);
    lock.lock();
    result = hit();
    if (result >= 0) return result != 0;
    _stats->cache_misses.fetch_add(1);
    lock.unlock();
    std::shared_ptr<AlignedHeapPage> disk;
    const char* source;
    if (prefetched) {
        source = prefetched->bytes->data();
    } else {
        disk = std::make_shared<AlignedHeapPage>(_layout.page_size);
        physical_read(page, disk->data(), query, sequential);
        lock.lock();
        overlay(page, disk->data());
        lock.unlock();
        if (retain_miss) {
            *retain_miss = std::make_shared<PrefetchedPage>(
                PrefetchedPage{page, latch(page).version, disk});
        }
        source = disk->data();
    }
    const bool present = _layout.occupied(source, slot);
    std::memcpy(out, source + _layout.slot_offset(slot), _layout.slot_size);
    lock.lock();
    if (present && admit && (force_admit || should_admit())) {
        if (admit_slot(page, slot, out)) _stats->mini_page_admissions.fetch_add(1);
        else _stats->mini_page_admission_skips.fetch_add(1);
    } else {
        _stats->mini_page_admission_skips.fetch_add(1);
    }
    return present;
}

void MiniPageBufferPool::write_records(uint32_t page, const std::vector<Record>& changes) {
    if (changes.empty()) return;
    check_background_error();
    std::lock_guard<std::mutex> io(latch(page).io);
    std::unique_lock<std::mutex> lock(_mutex);
    if (!install(page, changes)) {
        flush_page(page, lock, &changes);
        _stats->mini_page_write_throughs.fetch_add(1);
    }
    _stats->buffer_pool_write_ios.fetch_add(1);
}

MiniPageBufferPool::PageAccess::PageAccess(
    MiniPageBufferPool& pool, uint32_t page, bool write, bool full_page,
    bool admit, bool sequential, std::shared_ptr<PrefetchedPage> prefetched)
    : _pool(pool), _page(page), _write(write), _admit(admit), _sequential(sequential),
      _read_lock(pool.latch(page).data, std::defer_lock),
      _write_lock(pool.latch(page).data, std::defer_lock), _prefetched(std::move(prefetched)) {
    if (page >= pool.total_pages()) throw std::out_of_range("page access outside heap");
    if (write) _write_lock.lock(); else _read_lock.lock();
    if (_prefetched && (_prefetched->page_id != page ||
                       _prefetched->version != pool.latch(page).version))
        _prefetched.reset();
    if (full_page) {
        _full = _prefetched ? _prefetched->bytes : pool.read_page(page, !write, sequential);
        if (write) {
            _original = std::make_unique<AlignedHeapPage>(pool._layout.page_size);
            std::memcpy(_original->data(), _full->data(), pool._layout.page_size);
            // A shared batch prefetch must never be modified by a writer.
            auto copy = std::make_shared<AlignedHeapPage>(pool._layout.page_size);
            std::memcpy(copy->data(), _full->data(), pool._layout.page_size);
            _full = std::move(copy);
        }
    }
}
MiniPageBufferPool::ReadAccess::ReadAccess(
    MiniPageBufferPool& pool, uint32_t page, bool full, bool admit, bool sequential,
    std::shared_ptr<PrefetchedPage> prefetch)
    : PageAccess(pool, page, false, full, admit, sequential, std::move(prefetch)) {}
MiniPageBufferPool::WriteAccess::WriteAccess(
    MiniPageBufferPool& pool, uint32_t page, bool full, bool sequential,
    std::shared_ptr<PrefetchedPage> prefetch)
    : PageAccess(pool, page, true, full, false, sequential, std::move(prefetch)) {}

const char* MiniPageBufferPool::PageAccess::read(uint16_t slot) {
    if (slot >= _pool._layout.slots_per_page) return nullptr;
    auto it = _slots.find(slot);
    if (it == _slots.end()) {
        SlotCopy copy{std::vector<char>(_pool._layout.slot_size), false, false, {}};
        if (_full) {
            copy.present = _pool._layout.occupied(_full->data(), slot);
            // Heap slots need not be aligned. Node references always use these
            // aligned copies, including during full-page maintenance scans.
            std::memcpy(copy.bytes.data(), _full->data() + _pool._layout.slot_offset(slot),
                        _pool._layout.slot_size);
        } else {
            copy.present = _pool.read_slot(_page, slot, copy.bytes.data(), _admit,
                                          !_write, _sequential, _prefetched.get(), false,
                                          &_prefetched);
        }
        it = _slots.emplace(slot, std::move(copy)).first;
    }
    return it->second.present ? it->second.bytes.data() : nullptr;
}
char* MiniPageBufferPool::WriteAccess::write(uint16_t slot) {
    if (_committed) throw std::logic_error("write after guard commit");
    char* value = const_cast<char*>(read(slot));
    if (value) mark_dirty(slot);
    return value;
}
void MiniPageBufferPool::WriteAccess::mark_dirty(uint16_t slot) {
    if (_committed) throw std::logic_error("write after guard commit");
    auto& copy = _slots.at(slot);
    if (!copy.dirty && !_full) copy.before = copy.bytes;
    copy.dirty = true;
}
char* MiniPageBufferPool::WriteAccess::page_data() {
    if (_committed) throw std::logic_error("write after guard commit");
    if (!_full) {
        if (!_slots.empty()) throw std::logic_error("full page requested after node access");
        _full = _pool.read_page(_page, false, _sequential);
        _original = std::make_unique<AlignedHeapPage>(_pool._layout.page_size);
        std::memcpy(_original->data(), _full->data(), _pool._layout.page_size);
    }
    return _full->data();
}
void MiniPageBufferPool::WriteAccess::commit() {
    if (_committed) return;
    std::vector<Record> changes;
    const auto& layout = _pool._layout;
    if (_full) {
        for (const auto& item : _slots) {
            if (item.second.dirty && layout.occupied(_full->data(), item.first))
                std::memcpy(_full->data() + layout.slot_offset(item.first),
                            item.second.bytes.data(), layout.slot_size);
        }
        for (uint16_t slot = 0; slot < layout.slots_per_page; ++slot) {
            const bool present = layout.occupied(_full->data(), slot);
            const char* value = _full->data() + layout.slot_offset(slot);
            const char* before = _original->data() + layout.slot_offset(slot);
            if (present != layout.occupied(_original->data(), slot) ||
                (present && std::memcmp(value, before, layout.slot_size) != 0))
                changes.push_back({slot, present,
                                   std::vector<char>(value, value + layout.slot_size)});
        }
    } else {
        for (const auto& item : _slots) {
            const auto& copy = item.second;
            if (copy.dirty && copy.bytes != copy.before)
                changes.push_back({item.first, copy.present, copy.bytes});
        }
    }
    _pool.write_records(_page, changes);
    if (!changes.empty()) ++_pool.latch(_page).version;
    _committed = true;
}

std::vector<std::shared_ptr<MiniPageBufferPool::PrefetchedPage>>
MiniPageBufferPool::prefetch(const std::vector<NodeRequest>& requests, bool query, bool sequential) {
    if (requests.size() > kPinBatchMax) throw std::invalid_argument("prefetch batch too large");
    check_background_error();
    _stats->batch_pin_calls.fetch_add(1);
    std::map<uint32_t, std::vector<uint16_t>> groups;
    std::set<size_t> stripes;
    for (const auto& request : requests) {
        if (request.page_id >= total_pages()) throw std::out_of_range("prefetch page");
        if (request.slot != all_slots && request.slot >= _layout.slots_per_page)
            throw std::out_of_range("prefetch slot");
        groups[request.page_id].push_back(request.slot);
        stripes.insert(request.page_id % latch_count);
    }
    // Deterministic lock order, and no graph guard is held by callers here.
    std::vector<std::shared_lock<std::shared_mutex>> reads;
    std::vector<std::unique_lock<std::mutex>> ios;
    for (size_t stripe : stripes) reads.emplace_back(_latches[stripe].data);
    for (size_t stripe : stripes) ios.emplace_back(_latches[stripe].io);
    std::map<uint32_t, std::shared_ptr<PrefetchedPage>> pages;
    std::vector<HeapReadRequest> disk_requests;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        for (const auto& group : groups) {
            auto it = _pages.find(group.first);
            bool complete = it != _pages.end();
            if (complete) {
                for (uint16_t slot : group.second) {
                    if (slot == all_slots || slot_entry(it->second, slot).frame == invalid) {
                        complete = false;
                        break;
                    }
                }
            }
            if (complete) continue;
            auto image = std::make_shared<PrefetchedPage>();
            image->page_id = group.first;
            image->version = latch(group.first).version;
            image->bytes = std::make_shared<AlignedHeapPage>(_layout.page_size);
            disk_requests.push_back({group.first, image->bytes->data()});
            pages.emplace(group.first, std::move(image));
        }
    }
    if (!disk_requests.empty()) {
        const auto begin = Clock::now();
        _file->read_batch(disk_requests);
        const uint64_t ns = elapsed(begin);
        physical_reads += disk_requests.size();
        _stats->page_fault_total.fetch_add(disk_requests.size());
        _stats->page_fault_no_evict.fetch_add(disk_requests.size());
        _stats->page_fault_total_ns.fetch_add(ns);
        _stats->page_in_ns.fetch_add(ns);
        _stats->record_io_ns(query, ns);
        if (sequential) {
            _stats->sequential_read_ios.fetch_add(disk_requests.size());
            _stats->sequential_read_bytes.fetch_add(disk_requests.size() * _layout.page_size);
        }
        std::lock_guard<std::mutex> lock(_mutex);
        for (auto& page : pages) overlay(page.first, page.second->bytes->data());
    }
    std::vector<std::shared_ptr<PrefetchedPage>> result;
    result.reserve(requests.size());
    for (const auto& request : requests) {
        auto it = pages.find(request.page_id);
        result.push_back(it == pages.end() ? nullptr : it->second);
    }
    return result;
}

void MiniPageBufferPool::warm_node(uint32_t page, uint16_t slot) {
    std::shared_lock<std::shared_mutex> guard(latch(page).data);
    std::vector<char> bytes(_layout.slot_size);
    (void)read_slot(page, slot, bytes.data(), true, true, false, nullptr, true);
}
void MiniPageBufferPool::warm_page(uint32_t page) {
    auto images = prefetch({{page, all_slots}}, true);
    std::shared_lock<std::shared_mutex> guard(latch(page).data);
    auto image = images.front();
    if (image && image->version != latch(page).version) image.reset();
    std::vector<char> bytes(_layout.slot_size);
    for (uint16_t slot = 0; slot < _layout.slots_per_page; ++slot)
        (void)read_slot(page, slot, bytes.data(), true, true, false, image.get(), true);
}
uint32_t MiniPageBufferPool::flush_dirty_budget(uint32_t max_pages) {
    check_background_error();
    uint32_t flushed = 0;
    size_t visits;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        visits = max_pages ? std::min<size_t>(_dirty_pages, size_t(max_pages) * 2) : _dirty_pages;
    }
    while (visits--) {
        uint32_t page;
        {
            std::lock_guard<std::mutex> lock(_mutex);
            if (_dirty_head == invalid) break;
            const auto id = _dirty_head;
            page = _descriptors[id].page;
            // Rotate before trying I/O so a busy stripe cannot starve other pages.
            unqueue_dirty(id);
            queue_dirty(id);
        }
        std::unique_lock<std::mutex> io(latch(page).io, std::defer_lock);
        if (max_pages) {
            if (!io.try_lock()) continue;
        } else {
            io.lock();
        }
        std::unique_lock<std::mutex> lock(_mutex);
        auto it = _pages.find(page);
        if (it == _pages.end() || !_descriptors[it->second].dirty) continue;
        flush_page(page, lock);
        if (++flushed == max_pages) break;
    }
    return flushed;
}
uint32_t MiniPageBufferPool::dirty_page_count() const {
    std::lock_guard<std::mutex> lock(_mutex);
    return static_cast<uint32_t>(_dirty_pages);
}
double MiniPageBufferPool::dirty_ratio() const {
    std::lock_guard<std::mutex> lock(_mutex);
    return static_cast<double>(_dirty_bytes) / (_frame_count * _stride);
}
MiniPageBufferPool::Snapshot MiniPageBufferPool::snapshot() const {
    std::lock_guard<std::mutex> lock(_mutex);
    const size_t nodes = _frame_count - _free_frames.size();
    const size_t metadata = _frames.capacity() * sizeof(Frame) +
        _descriptors.capacity() * sizeof(Descriptor) +
        _frame_count * _layout.slots_per_page * sizeof(Slot) +
        (_free_frames.capacity() + _free_descriptors.capacity()) * sizeof(uint32_t);
    return {_config.capacity_bytes, nodes * _stride, _pages.size(), nodes, _dirty_pages,
            _frame_count, _frame_count * _stride, metadata, _pages.bucket_count()};
}
bool MiniPageBufferPool::cached(uint32_t page, uint16_t slot) const {
    if (slot >= _layout.slots_per_page) return false;
    std::lock_guard<std::mutex> lock(_mutex);
    auto it = _pages.find(page);
    return it != _pages.end() && slot_entry(it->second, slot).frame != invalid;
}
void MiniPageBufferPool::set_flush_budget_pages_per_cycle(uint32_t pages) {
    _flush_budget.store(std::max(1u, pages));
}
void MiniPageBufferPool::start_bg_flush(float high, float low) {
    if (!std::isfinite(high) || !std::isfinite(low) || low < 0 || high > 1 || low > high)
        throw std::invalid_argument("invalid mini-page flush watermarks");
    check_background_error();
    if (_flush_running.exchange(true)) return;
    _flush_thread = std::thread([this, high, low] {
        try {
            while (_flush_running.load()) {
                std::unique_lock<std::mutex> wait(_flush_mutex);
                _flush_cv.wait_for(wait, std::chrono::milliseconds(_config.flush_wakeup_ms),
                                  [this] { return !_flush_running.load() || _pressure.load(); });
                wait.unlock();
                if (!_flush_running.load()) break;
                if (_pressure.exchange(false)) flush_dirty_budget(_flush_budget.load());
                if (dirty_ratio() <= high) continue;
                while (_flush_running.load() && dirty_ratio() > low)
                    if (flush_dirty_budget(_flush_budget.load()) == 0) break;
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(_flush_mutex);
            _background_error = std::current_exception();
            _background_failed.store(true, std::memory_order_release);
            _flush_running.store(false);
        }
    });
}
void MiniPageBufferPool::stop_bg_flush() {
    _flush_running.store(false);
    _flush_cv.notify_all();
    if (_flush_thread.joinable()) _flush_thread.join();
}

}} // namespace diskann::inplace
