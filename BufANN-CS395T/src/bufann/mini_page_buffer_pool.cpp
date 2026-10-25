#include "bufann/mini_page_buffer_pool.h"

#include <algorithm>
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

// Compact byte layout inside the arena. No vector or per-record allocation is
// retained outside the arena. Slot images below are temporary operation copies.
class MiniPageBufferPool::MiniPage {
    struct Header { uint32_t count, reserved; };
    struct Meta { uint16_t slot; uint8_t present, dirty, referenced; uint8_t pad[3]; };
    static_assert(sizeof(Meta) == 8, "slot data stays aligned");
 public:
    MiniPage(char* data, size_t slot_size) : _data(data), _slot_size(slot_size) {}
    static size_t bytes(size_t count, size_t slot_size) {
        return sizeof(Header) + count * ((sizeof(Meta) + slot_size + 7) / 8 * 8);
    }
    size_t count() const { return reinterpret_cast<Header*>(_data)->count; }
    Meta& meta(size_t i) const {
        return *reinterpret_cast<Meta*>(_data + sizeof(Header) +
            i * ((sizeof(Meta) + _slot_size + 7) / 8 * 8));
    }
    char* value(size_t i) const { return reinterpret_cast<char*>(&meta(i)) + sizeof(Meta); }
    size_t find(uint16_t slot) const {
        for (size_t i = 0; i < count(); ++i) if (meta(i).slot == slot) return i;
        return count();
    }
    bool dirty() const {
        for (size_t i = 0; i < count(); ++i) if (meta(i).dirty) return true;
        return false;
    }
    std::vector<Record> records() const {
        std::vector<Record> out;
        out.reserve(count());
        for (size_t i = 0; i < count(); ++i) {
            auto& m = meta(i);
            out.push_back({m.slot, m.present != 0, m.dirty != 0, m.referenced != 0,
                           std::vector<char>(value(i), value(i) + _slot_size)});
        }
        return out;
    }
    void initialize(const std::vector<Record>& records) {
        new (_data) Header{static_cast<uint32_t>(records.size()), 0};
        for (size_t i = 0; i < records.size(); ++i) {
            const auto& r = records[i];
            new (&meta(i)) Meta{r.slot, static_cast<uint8_t>(r.present),
                static_cast<uint8_t>(r.dirty), static_cast<uint8_t>(r.referenced), {0, 0, 0}};
            std::memcpy(value(i), r.bytes.data(), _slot_size);
        }
    }
 private:
    char* _data;
    size_t _slot_size;
};

MiniPageBufferPool::MiniPageBufferPool(HeapPageLayout layout, MiniPagePoolConfig config,
                                     std::unique_ptr<HeapPageIO> file, InPlaceIOStats* stats)
    : _layout(layout), _config(config), _file(std::move(file)), _stats(stats),
      _arena(config.capacity_bytes, config.second_chance_ratio),
      _flush_budget(config.flush_budget_pages) {
    _layout.validate();
    if (!_file || !_stats || !std::isfinite(config.read_admission_probability) ||
        config.read_admission_probability < 0 || config.read_admission_probability > 1 ||
        config.flush_budget_pages == 0 || config.flush_wakeup_ms == 0)
        throw std::invalid_argument("invalid mini-page pool configuration");
    if (size_class(1) + CircularMiniPageArena::alignment > _arena.capacity())
        throw std::invalid_argument("mini-page cache cannot hold one node");
}

MiniPageBufferPool::~MiniPageBufferPool() { stop_bg_flush(); }

MiniPageBufferPool::MiniPage MiniPageBufferPool::mini(uint64_t address) const {
    return MiniPage(_arena.data(address), _layout.slot_size);
}
size_t MiniPageBufferPool::size_class(size_t count) const {
    const size_t needed = MiniPage::bytes(count, _layout.slot_size);
    const size_t largest = (MiniPage::bytes(_layout.slots_per_page, _layout.slot_size) + 63) / 64 * 64;
    size_t bytes = 64;
    while (bytes < needed && bytes < largest) bytes *= 2;
    return std::min(bytes, largest);
}
bool MiniPageBufferPool::should_admit() const {
    if (_config.read_admission_probability == 0) return false;
    if (_config.read_admission_probability == 1) return true;
    static std::atomic<uint64_t> seed{1};
    thread_local std::mt19937_64 rng(seed.fetch_add(1) * 0x9e3779b97f4a7c15ULL);
    return std::generate_canonical<double, 53>(rng) < _config.read_admission_probability;
}
void MiniPageBufferPool::check_background_error() const {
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
    auto view = mini(it->second);
    for (size_t i = 0; i < view.count(); ++i) {
        auto& m = view.meta(i);
        _layout.set_occupied(out, m.slot, m.present);
        if (m.present)
            std::memcpy(out + _layout.slot_offset(m.slot), view.value(i), _layout.slot_size);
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

// Caller holds this page's I/O lock. It remains held while the arena mutex is
// released, so no writer/evictor can change this page during read/merge/write.
void MiniPageBufferPool::flush_page(uint32_t page, std::unique_lock<std::mutex>& lock,
                                   const std::vector<Record>* extra) {
    auto it = _pages.find(page);
    std::vector<Record> records;
    if (it != _pages.end()) records = mini(it->second).records();
    const bool dirty = std::any_of(records.begin(), records.end(),
                                  [](const Record& r) { return r.dirty; });
    if (!dirty && (!extra || extra->empty())) return;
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
    } catch (...) {
        lock.lock();
        throw; // dirty state is deliberately unchanged on I/O failure
    }
    lock.lock();
    it = _pages.find(page);
    if (it == _pages.end()) return;
    auto view = mini(it->second);
    if (view.dirty()) {
        --_dirty_pages;
        _dirty_bytes -= _arena.allocation_size(it->second) + CircularMiniPageArena::alignment;
    }
    for (size_t i = 0; i < view.count(); ++i) view.meta(i).dirty = 0;
    if (extra) {
        for (const auto& r : *extra) {
            const size_t i = view.find(r.slot);
            if (i == view.count()) continue;
            view.meta(i).present = r.present;
            view.meta(i).referenced = 1;
            std::memcpy(view.value(i), r.bytes.data(), _layout.slot_size);
        }
    }
}

void MiniPageBufferPool::erase(uint32_t page) {
    auto it = _pages.find(page);
    if (it == _pages.end()) return;
    if (mini(it->second).dirty()) {
        --_dirty_pages;
        _dirty_bytes -= _arena.allocation_size(it->second) + CircularMiniPageArena::alignment;
    }
    _arena.release(it->second);
    _pages.erase(it);
}

bool MiniPageBufferPool::evict_head(uint32_t excluded, std::unique_lock<std::mutex>& lock) {
    const uint32_t victim = _arena.head_owner();
    if (victim == CircularMiniPageArena::no_owner || victim == excluded) return false;
    // Never wait for another I/O lock while holding our own page's I/O lock.
    std::unique_lock<std::mutex> io(latch(victim).io, std::try_to_lock);
    if (!io.owns_lock()) return false;
    const auto begin = Clock::now();
    const bool dirty = mini(_pages.at(victim)).dirty();
    flush_page(victim, lock);
    erase(victim);
    _stats->evictions.fetch_add(1);
    if (dirty) _stats->dirty_evictions.fetch_add(1);
    _stats->eviction_total_ns.fetch_add(elapsed(begin));
    return true;
}

uint64_t MiniPageBufferPool::allocate(size_t bytes, uint32_t page, bool tail_only,
                                     std::unique_lock<std::mutex>& lock) {
    if (bytes + CircularMiniPageArena::alignment > _arena.capacity())
        return CircularMiniPageArena::invalid_address;
    for (;;) {
        const uint64_t address = _arena.allocate(bytes, page, tail_only);
        if (address != CircularMiniPageArena::invalid_address) return address;
        if (!evict_head(page, lock)) return CircularMiniPageArena::invalid_address;
    }
}

bool MiniPageBufferPool::install(uint32_t page, const std::vector<Record>& records,
                                std::unique_lock<std::mutex>& lock, bool tail_only) {
    if (records.empty()) { erase(page); return true; }
    const size_t bytes = size_class(records.size());
    auto it = _pages.find(page);
    const bool existing = it != _pages.end();
    if (existing && !tail_only && _arena.allocation_size(it->second) >= bytes) {
        auto view = mini(it->second);
        if (view.dirty()) {
            --_dirty_pages;
            _dirty_bytes -= _arena.allocation_size(it->second) + CircularMiniPageArena::alignment;
        }
        view.initialize(records);
        if (view.dirty()) {
            ++_dirty_pages;
            _dirty_bytes += _arena.allocation_size(it->second) + CircularMiniPageArena::alignment;
        }
        return true;
    }
    uint64_t address = allocate(bytes, page, tail_only, lock);
    if (address == CircularMiniPageArena::invalid_address && existing &&
        _arena.head_owner() == page) {
        // The source may itself block the tail. Make it safe to discard before
        // reclaiming it; requested changes remain in the caller's record copies.
        // This also lets a hot head mini-page survive a completely full ring.
        flush_page(page, lock);
        erase(page);
        address = allocate(bytes, page, tail_only, lock);
    }
    if (address == CircularMiniPageArena::invalid_address) return false;
    // allocate may unlock during another page's eviction; never keep iterators
    // or pointers into the directory/arena across that call.
    erase(page);
    mini(address).initialize(records);
    _pages.emplace(page, address);
    if (mini(address).dirty()) {
        ++_dirty_pages;
        _dirty_bytes += _arena.allocation_size(address) + CircularMiniPageArena::alignment;
    }
    if (existing && !tail_only) _stats->mini_page_grows.fetch_add(1);
    return true;
}

void MiniPageBufferPool::promote(uint32_t page, std::unique_lock<std::mutex>& lock) {
    auto it = _pages.find(page);
    if (it == _pages.end() || !_arena.second_chance(it->second)) return;
    std::unique_lock<std::mutex> io(latch(page).io, std::try_to_lock);
    if (!io.owns_lock()) return;
    auto records = mini(it->second).records();
    if (std::any_of(records.begin(), records.end(),
                    [](const Record& r) { return !r.referenced && r.dirty; })) {
        flush_page(page, lock);
        records = mini(_pages.at(page)).records();
    }
    const size_t before = records.size();
    records.erase(std::remove_if(records.begin(), records.end(),
                  [](const Record& r) { return !r.referenced; }), records.end());
    for (auto& r : records) r.referenced = false;
    if (install(page, records, lock, true)) {
        _stats->mini_page_promotions.fetch_add(1);
        _stats->mini_page_cold_records.fetch_add(before - records.size());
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
        auto view = mini(it->second);
        const size_t i = view.find(slot);
        if (i == view.count()) return -1;
        const bool present = view.meta(i).present != 0;
        std::memcpy(out, view.value(i), _layout.slot_size);
        view.meta(i).referenced = 1;
        _stats->cache_hits.fetch_add(1);
        return present ? 1 : 0;
    };
    int result = hit();
    if (result >= 0) {
        promote(page, lock);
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
        std::vector<Record> records;
        auto it = _pages.find(page);
        if (it != _pages.end()) records = mini(it->second).records();
        records.push_back({slot, true, false, true, std::vector<char>(out, out + _layout.slot_size)});
        if (install(page, records, lock)) _stats->mini_page_admissions.fetch_add(1);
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
    std::vector<Record> records;
    auto it = _pages.find(page);
    if (it != _pages.end()) records = mini(it->second).records();
    for (const auto& change : changes) {
        auto old = std::find_if(records.begin(), records.end(),
                              [&](const Record& r) { return r.slot == change.slot; });
        if (old == records.end()) records.push_back(change);
        else *old = change;
    }
    // Cache admission is never sampled for writes. If contention/capacity
    // prevents allocation, merge through to the backing page synchronously.
    if (!install(page, records, lock)) {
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
                changes.push_back({slot, present, true, true,
                                   std::vector<char>(value, value + layout.slot_size)});
        }
    } else {
        for (const auto& item : _slots) {
            const auto& copy = item.second;
            if (copy.dirty && copy.bytes != copy.before)
                changes.push_back({item.first, copy.present, true, true, copy.bytes});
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
                auto view = mini(it->second);
                for (uint16_t slot : group.second) {
                    if (slot == all_slots || view.find(slot) == view.count()) {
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
    std::vector<uint32_t> pages;
    {
        std::lock_guard<std::mutex> lock(_mutex);
        for (const auto& p : _pages) if (mini(p.second).dirty()) pages.push_back(p.first);
    }
    std::sort(pages.begin(), pages.end());
    uint32_t flushed = 0;
    for (uint32_t page : pages) {
        std::lock_guard<std::mutex> io(latch(page).io);
        std::unique_lock<std::mutex> lock(_mutex);
        auto it = _pages.find(page);
        if (it == _pages.end() || !mini(it->second).dirty()) continue;
        flush_page(page, lock);
        ++flushed;
        if (max_pages && flushed >= max_pages) break;
    }
    return flushed;
}
uint32_t MiniPageBufferPool::dirty_page_count() const {
    std::lock_guard<std::mutex> lock(_mutex);
    return static_cast<uint32_t>(_dirty_pages);
}
double MiniPageBufferPool::dirty_ratio() const {
    std::lock_guard<std::mutex> lock(_mutex);
    return static_cast<double>(_dirty_bytes) / _arena.capacity();
}
MiniPageBufferPool::Snapshot MiniPageBufferPool::snapshot() const {
    std::lock_guard<std::mutex> lock(_mutex);
    size_t nodes = 0;
    for (const auto& p : _pages) nodes += mini(p.second).count();
    return {_arena.capacity(), _arena.live_bytes(), _pages.size(), nodes, _dirty_pages};
}
bool MiniPageBufferPool::cached(uint32_t page, uint16_t slot) const {
    std::lock_guard<std::mutex> lock(_mutex);
    auto it = _pages.find(page);
    if (it == _pages.end()) return false;
    auto view = mini(it->second);
    return view.find(slot) != view.count();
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
                                  [this] { return !_flush_running.load(); });
                wait.unlock();
                if (!_flush_running.load() || dirty_ratio() <= high) continue;
                while (_flush_running.load() && dirty_ratio() > low)
                    if (flush_dirty_budget(_flush_budget.load()) == 0) break;
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(_flush_mutex);
            _background_error = std::current_exception();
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
