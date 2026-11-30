// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include "bufann/inplace_backend.h"
#include "index.h"
#include "linux_aligned_file_reader.h"
#include "logger.h"

#include <cerrno>
#include <fcntl.h>
#include <omp.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>

namespace diskann {
namespace inplace {

namespace {

// Keep Linux's batched AIO path behind the storage interface; the cache itself
// only knows full, aligned heap-page operations.
class LinuxHeapPageIO final : public PosixHeapPageIO {
 public:
    LinuxHeapPageIO(const std::string& path, uint32_t page_size, bool truncate)
        : PosixHeapPageIO(path, page_size, truncate) {
        _reader.use_external_fd(fd());
    }
    ~LinuxHeapPageIO() override { _reader.deregister_all_threads(); }
    void read_batch(const std::vector<HeapReadRequest>& requests) override {
        if (requests.empty()) return;
        if (_reader.get_ctx() == (io_context_t)-1) _reader.register_thread();
        auto& ctx = _reader.get_ctx();
        if (ctx == (io_context_t)-1)
            throw std::runtime_error("unable to create heap AIO context");
        std::vector<AlignedRead> reads;
        reads.reserve(requests.size());
        for (const auto& request : requests) {
            if (request.page_id >= total_pages()) throw std::out_of_range("heap batch read");
            reads.emplace_back(static_cast<uint64_t>(request.page_id) * page_size(),
                               page_size(), request.destination);
        }
        _reader.read(reads, ctx);
    }
 private:
    LinuxAlignedFileReader _reader;
};

void* checked_aligned_alloc(size_t alignment, size_t size, const char* what) {
    void* ptr = nullptr;
    int rc = posix_memalign(&ptr, alignment, size);
    if (rc != 0) {
        throw std::runtime_error(std::string("posix_memalign failed for ") + what +
                                 " rc=" + std::to_string(rc));
    }
    return ptr;
}

#if defined(__GNUC__) || defined(__clang__)
struct PackedSlotHeaderView {
    uint16_t degree;
    uint8_t flags;
    uint8_t _pad;
    uint32_t node_id;
} __attribute__((packed, may_alias));
static_assert(sizeof(PackedSlotHeaderView) == sizeof(PackedSlotHeader),
              "packed slot view must match header size");

inline PackedSlotHeader load_slot_header(const char* slot_ptr) {
    const auto* view = reinterpret_cast<const PackedSlotHeaderView*>(slot_ptr);
    PackedSlotHeader hdr;
    hdr.degree = view->degree;
    hdr.flags = view->flags;
    hdr._pad = view->_pad;
    hdr.node_id = view->node_id;
    return hdr;
}
#else
inline PackedSlotHeader load_slot_header(const char* slot_ptr) {
    PackedSlotHeader hdr;
    std::memcpy(&hdr, slot_ptr, sizeof(hdr));
    return hdr;
}
#endif

}  // namespace

// ===========================================================================
// InPlaceSearchScratch
// ===========================================================================
void InPlaceSearchScratch::init(uint32_t aligned_dim, uint32_t n_chunks,
                                uint32_t elem_size,
                                uint32_t search_list_size,
                                uint32_t max_degree,
                                uint32_t beamwidth) {
    (void)aligned_dim;
    (void)elem_size;

    size_t dist_bytes = (size_t)MAX_SCRATCH_NODES * sizeof(float);
    dist_scratch = static_cast<float*>(checked_aligned_alloc(32, dist_bytes, "dist_scratch"));
    memset(dist_scratch, 0, dist_bytes);

    if (n_chunks > 0) {
        size_t pq_dist_bytes = (size_t)n_chunks * 256 * sizeof(float);
        pq_dists = static_cast<float*>(checked_aligned_alloc(32, pq_dist_bytes, "pq_dists"));
        memset(pq_dists, 0, pq_dist_bytes);

        size_t pq_coord_bytes = (size_t)n_chunks * MAX_SCRATCH_NODES;
        pq_coord_scratch = static_cast<uint8_t*>(
            checked_aligned_alloc(32, pq_coord_bytes, "pq_coord_scratch"));
        memset(pq_coord_scratch, 0, pq_coord_bytes);
    }

    const size_t l_cap = std::max<size_t>(1, search_list_size);
    const size_t degree_cap = std::max<size_t>(1, max_degree);
    const size_t beam_cap = std::max<size_t>(1, beamwidth);
    const size_t frontier_cap = std::max<size_t>(degree_cap * 2, l_cap * 2);
    const size_t visited_cap = std::min<size_t>(
        MAX_SCRATCH_NODES, std::max<size_t>(10 * l_cap, l_cap * degree_cap));

    traversal_results.reserve(10 * l_cap);
    traversal_retset.reserve(l_cap + 1);
    frontier_nodes.reserve(beam_cap);
    frontier_ids.reserve(beam_cap);
    visited.reserve(visited_cap);
    frontier_neighbor_ids.reserve(frontier_cap);
    frontier_candidate_ids.reserve(frontier_cap);
    frontier_candidate_dists.reserve(frontier_cap);
    frontier_batch_items.reserve(frontier_cap);
    frontier_found.reserve(frontier_cap);
}

InPlaceSearchScratch::~InPlaceSearchScratch() {
    if (pq_dists)              free(pq_dists);
    if (dist_scratch)          free(dist_scratch);
    if (pq_coord_scratch)      free(pq_coord_scratch);
}

void InPlaceSearchScratch::flush_distance_stats(InPlaceIOStats& stats) {
    if (local_query_comparable_cpu_ns || local_query_comparable_cmps) {
        stats.query_comparable_cpu_ns.fetch_add(local_query_comparable_cpu_ns,
                                                std::memory_order_relaxed);
        stats.query_comparable_cmps.fetch_add(local_query_comparable_cmps,
                                              std::memory_order_relaxed);
    }
    local_query_comparable_cpu_ns = 0;
    local_query_comparable_cmps = 0;
}

// ===========================================================================
// Standalone PQ helpers (copied from pq_flash_index.cpp anonymous namespace)
// ===========================================================================
static void pq_dist_lookup(const _u8* pq_ids, const _u64 n_pts,
                            const _u64 pq_nchunks, const float* pq_dists,
                            float* dists_out) {
    _mm_prefetch((char*)dists_out, _MM_HINT_T0);
    _mm_prefetch((char*)pq_ids, _MM_HINT_T0);
    memset(dists_out, 0, n_pts * sizeof(float));
    for (_u64 chunk = 0; chunk < pq_nchunks; chunk++) {
        const float* chunk_dists = pq_dists + 256 * chunk;
        if (chunk < pq_nchunks - 1) {
            _mm_prefetch((char*)(chunk_dists + 256), _MM_HINT_T0);
        }
        for (_u64 idx = 0; idx < n_pts; idx++) {
            _u8 pq_centerid = pq_ids[pq_nchunks * idx + chunk];
            dists_out[idx] += chunk_dists[pq_centerid];
        }
    }
}

// ===========================================================================
// InPlaceGraphStore
// ===========================================================================
InPlaceGraphStore::~InPlaceGraphStore() {
    stop_bg_flush();
    clear_pending_pq_codes();
    _node_rids.reset();
    _node_tags.reset();
    _node_states.reset();
    _pq_codes.reset();
}


void InPlaceGraphStore::ensure_node_id_in_capacity(uint32_t node_id,
                                                   const char* caller) const {
    if (node_id < _max_nodes) return;
    throw ANNException(std::string(caller) + ": internal node_id " +
                           std::to_string(node_id) +
                           " exceeds max_dataset_size " +
                           std::to_string(_max_nodes),
                       -1, __FUNCSIG__, __FILE__, __LINE__);
}

void InPlaceGraphStore::ensure_pq_storage() {
    if (_n_chunks == 0 || _pq_codes != nullptr) return;
    if (_max_nodes == 0) {
        throw ANNException("ensure_pq_storage: metadata arrays are not initialized",
                           -1, __FUNCSIG__, __FILE__, __LINE__);
    }
    if (_max_nodes > std::numeric_limits<size_t>::max() /
                         static_cast<size_t>(_n_chunks)) {
        throw ANNException("ensure_pq_storage: PQ code array too large", -1,
                           __FUNCSIG__, __FILE__, __LINE__);
    }
    const size_t bytes = _max_nodes * static_cast<size_t>(_n_chunks);
    _pq_codes.reset(new uint8_t[bytes]());
}

const uint8_t* InPlaceGraphStore::pending_pq_codes(uint32_t node_id) const {
    if (_pending_pq_codes == nullptr || _n_chunks == 0 ||
        node_id >= _pending_pq_code_count) {
        return nullptr;
    }
    return _pending_pq_codes + static_cast<size_t>(node_id) * _n_chunks;
}

void InPlaceGraphStore::clear_pending_pq_codes() {
    if (_pending_pq_mmap_base != nullptr) {
        munmap(_pending_pq_mmap_base, _pending_pq_mmap_bytes);
    }
    _pending_pq_codes = nullptr;
    _pending_pq_code_count = 0;
    _pending_pq_mmap_base = nullptr;
    _pending_pq_mmap_bytes = 0;
}

uint32_t InPlaceGraphStore::reserve_internal_id() {
    {
        std::lock_guard<std::mutex> lk(_freelist_mtx);
        while (!_freelist.empty()) {
            const uint32_t node_id = _freelist.back();
            _freelist.pop_back();
            if (node_id >= _max_nodes ||
                _node_states[node_id].load(std::memory_order_acquire) ==
                    NodeState::Free) {
                ensure_node_id_in_capacity(node_id, "reserve_internal_id");
                return node_id;
            }
        }
    }
    const uint32_t node_id =
        _next_internal_id.fetch_add(1, std::memory_order_relaxed);
    ensure_node_id_in_capacity(node_id, "reserve_internal_id");
    return node_id;
}

void InPlaceGraphStore::reserve_meta_capacity(size_t needed) {
    if (needed <= _max_nodes) return;
    throw ANNException("reserve_meta_capacity: requested " +
                           std::to_string(needed) +
                           " slots but max_dataset_size is " +
                           std::to_string(_max_nodes),
                       -1, __FUNCSIG__, __FILE__, __LINE__);
}

void InPlaceGraphStore::reset_metadata(size_t expected_entries) {
    {
        std::lock_guard<std::mutex> lk(_delete_pending_since_maintenance_mtx);
        _delete_pending_since_maintenance.clear();
    }
    {
        std::unique_lock<std::shared_mutex> lk(_deleted_tags_swap_mtx);
        _deleted_tags_current.clear();
        _deleted_tags_draining.clear();
    }
    {
        std::lock_guard<std::mutex> lk(_freelist_mtx);
        _freelist.clear();
    }
    _num_active.store(0, std::memory_order_relaxed);
    _next_internal_id.store(0, std::memory_order_relaxed);
    reserve_meta_capacity(expected_entries);
    for (size_t i = 0; i < _max_nodes; ++i) {
        reset_node_slot(static_cast<uint32_t>(i));
    }
}

void InPlaceGraphStore::reset_node_slot(uint32_t node_id) {
    if (node_id >= _max_nodes) return;
    _node_rids[node_id] = RID{INVALID_PAGE, 0};
    _node_tags[node_id] = INVALID_TAG;
    _node_states[node_id].store(NodeState::Free, std::memory_order_relaxed);
    if (_n_chunks > 0 && _pq_codes != nullptr) {
        memset(_pq_codes.get() + static_cast<size_t>(node_id) * _n_chunks, 0,
               _n_chunks);
    }
}

bool InPlaceGraphStore::node_present(uint32_t node_id) const {
    return node_id < _max_nodes && _node_rids[node_id].page_id != INVALID_PAGE;
}

bool InPlaceGraphStore::lookup_node_rid(uint32_t node_id, RID& rid) const {
    if (!node_present(node_id)) return false;
    rid = _node_rids[node_id];
    return rid.page_id != INVALID_PAGE;
}

bool InPlaceGraphStore::invalidate_node_rid_if_page(uint32_t node_id, uint32_t page_id) {
    if (!node_present(node_id) || _node_rids[node_id].page_id != page_id) return false;
    _node_rids[node_id].page_id = INVALID_PAGE;
    return true;
}

void InPlaceGraphStore::materialize_node(uint32_t node_id, const RID& rid) {
    ensure_node_id_in_capacity(node_id, "materialize_node");
    _node_rids[node_id] = rid;
    _node_tags[node_id] = static_cast<TagType>(node_id);
    _node_states[node_id].store(NodeState::Allocating, std::memory_order_relaxed);
    _node_rids[node_id].active.store(0, std::memory_order_relaxed);
    _node_rids[node_id].pq_ready.store(0, std::memory_order_relaxed);
    if (_n_chunks > 0) {
        ensure_pq_storage();
        uint8_t* dst = _pq_codes.get() + static_cast<size_t>(node_id) * _n_chunks;
        memset(dst, 0, _n_chunks);
        const uint8_t* src = pending_pq_codes(node_id);
        if (src != nullptr) {
            memcpy(dst, src, _n_chunks);
            _node_rids[node_id].pq_ready.store(1, std::memory_order_release);
        }
    }
    uint32_t observed = _next_internal_id.load(std::memory_order_relaxed);
    while (observed <= node_id &&
           !_next_internal_id.compare_exchange_weak(
               observed, node_id + 1, std::memory_order_relaxed,
               std::memory_order_relaxed)) {
    }
}

ConstNodeRef::ConstNodeRef(const InPlaceGraphStore* store, const char* slot_ptr)
    : _store(store), _slot_ptr(slot_ptr) {}

uint16_t ConstNodeRef::degree() const {
    if (!valid()) return 0;
    PackedSlotHeader hdr = load_slot_header(_slot_ptr);
    return hdr.degree;
}

uint32_t ConstNodeRef::node_id() const {
    if (!valid()) return INVALID_NODE;
    PackedSlotHeader hdr = load_slot_header(_slot_ptr);
    return hdr.node_id;
}

const uint32_t* ConstNodeRef::neighbors() const {
    if (!valid()) return nullptr;
    return reinterpret_cast<const uint32_t*>(
        _slot_ptr + sizeof(PackedSlotHeader) +
        static_cast<size_t>(_store->_aligned_dim) * _store->_elem_size);
}

const char* ConstNodeRef::coords_bytes() const {
    if (!valid()) return nullptr;
    return _slot_ptr + sizeof(PackedSlotHeader);
}

MutableNodeRef::MutableNodeRef(InPlaceGraphStore* store, char* slot_ptr,
                               uint16_t slot_idx, FrameWriteGuard* guard)
    : _store(store), _slot_ptr(slot_ptr), _guard(guard), _slot_idx(slot_idx) {}

void MutableNodeRef::mark_dirty() {
    if (_guard != nullptr) _guard->mark_dirty(_slot_idx);
}

uint16_t MutableNodeRef::degree() const {
    if (!valid()) return 0;
    PackedSlotHeader hdr = load_slot_header(_slot_ptr);
    return hdr.degree;
}

uint32_t MutableNodeRef::node_id() const {
    if (!valid()) return INVALID_NODE;
    PackedSlotHeader hdr = load_slot_header(_slot_ptr);
    return hdr.node_id;
}

uint32_t* MutableNodeRef::neighbors() {
    if (!valid()) return nullptr;
    return reinterpret_cast<uint32_t*>(
        _slot_ptr + sizeof(PackedSlotHeader) +
        static_cast<size_t>(_store->_aligned_dim) * _store->_elem_size);
}

const uint32_t* MutableNodeRef::neighbors() const {
    if (!valid()) return nullptr;
    return reinterpret_cast<const uint32_t*>(
        _slot_ptr + sizeof(PackedSlotHeader) +
        static_cast<size_t>(_store->_aligned_dim) * _store->_elem_size);
}

char* MutableNodeRef::coords_bytes() {
    if (!valid()) return nullptr;
    return _slot_ptr + sizeof(PackedSlotHeader);
}

const char* MutableNodeRef::coords_bytes() const {
    if (!valid()) return nullptr;
    return _slot_ptr + sizeof(PackedSlotHeader);
}

void MutableNodeRef::set_degree(uint16_t degree_value) {
    if (!valid()) return;
    PackedSlotHeader hdr = load_slot_header(_slot_ptr);
    hdr.degree = static_cast<uint16_t>(
        std::min<size_t>(degree_value, _store->_Mmax));
    std::memcpy(_slot_ptr, &hdr, sizeof(hdr));
    mark_dirty();
}

void MutableNodeRef::set_node_id(uint32_t node_id_value) {
    if (!valid()) return;
    PackedSlotHeader hdr = load_slot_header(_slot_ptr);
    hdr.node_id = node_id_value;
    std::memcpy(_slot_ptr, &hdr, sizeof(hdr));
    mark_dirty();
}

void MutableNodeRef::set_neighbors(const uint32_t* neighbors_src, size_t count) {
    if (!valid() || (count != 0 && neighbors_src == nullptr)) return;
    const size_t n = std::min<size_t>(count, _store->_Mmax);
    if (n != 0) {
        std::memcpy(neighbors(), neighbors_src, n * sizeof(uint32_t));
    }
    PackedSlotHeader hdr = load_slot_header(_slot_ptr);
    hdr.degree = static_cast<uint16_t>(n);
    std::memcpy(_slot_ptr, &hdr, sizeof(hdr));
    mark_dirty();
}

PinnedFrame::PinnedFrame(InPlaceGraphStore* store, uint32_t page, AccessMode mode,
                         bool transient, bool sequential,
                         std::shared_ptr<MiniPageBufferPool::PrefetchedPage> prefetch)
    : _store(store), _page_id(page), _mode(mode), _transient(transient),
      _sequential(sequential), _prefetched(std::move(prefetch)) {}

PinnedFrame::PinnedFrame(PinnedFrame&& other) noexcept { *this = std::move(other); }
PinnedFrame& PinnedFrame::operator=(PinnedFrame&& other) noexcept {
    if (this == &other) return *this;
    _store = other._store;
    _page_id = other._page_id;
    _mode = other._mode;
    _transient = other._transient;
    _sequential = other._sequential;
    _prefetched = std::move(other._prefetched);
    other.release();
    return *this;
}
void PinnedFrame::release() {
    _store = nullptr;
    _page_id = INVALID_PAGE;
    _prefetched.reset();
}
uint16_t PinnedFrame::slots_per_page() const {
    return _store ? static_cast<uint16_t>(_store->_slots_per_page) : 0;
}
FrameReadGuard PinnedFrame::read_guard() { return FrameReadGuard(this); }
FrameWriteGuard PinnedFrame::write_guard() { return FrameWriteGuard(this); }

FrameReadGuard::FrameReadGuard(PinnedFrame* frame) {
    if (!frame || !frame->valid()) return;
    _store = frame->_store;
    _page_id = frame->_page_id;
    _access = std::make_unique<MiniPageBufferPool::ReadAccess>(
        *_store->_bp, _page_id, false, !frame->_transient,
        frame->_sequential, frame->_prefetched);
}
ConstNodeRef FrameReadGuard::read_node(uint16_t slot) const {
    if (!_access) return {};
    const char* data = _access->read(slot);
    return data ? ConstNodeRef(_store, data) : ConstNodeRef();
}
ConstNodeRef FrameReadGuard::read_node(const NodeRID& rid) const {
    return rid.page_id == _page_id ? read_node(rid.slot_idx) : ConstNodeRef();
}
FrameWriteGuard::FrameWriteGuard(PinnedFrame* frame)
    : _uncaught_on_entry(std::uncaught_exceptions()) {
    if (!frame || !frame->valid()) return;
    if (frame->_mode != WRITE) throw std::logic_error("write guard on read handle");
    _store = frame->_store;
    _page_id = frame->_page_id;
    _access = std::make_unique<MiniPageBufferPool::WriteAccess>(
        *_store->_bp, _page_id, frame->_transient, frame->_sequential, frame->_prefetched);
}
FrameWriteGuard& FrameWriteGuard::operator=(FrameWriteGuard&& other) {
    if (this == &other) return *this;
    commit();
    _store = other._store;
    _page_id = other._page_id;
    _uncaught_on_entry = other._uncaught_on_entry;
    _access = std::move(other._access);
    return *this;
}
FrameWriteGuard::~FrameWriteGuard() noexcept(false) {
    if (std::uncaught_exceptions() == _uncaught_on_entry) commit();
}
void FrameWriteGuard::mark_dirty(uint16_t slot) { if (_access) _access->mark_dirty(slot); }
ConstNodeRef FrameWriteGuard::read_node(uint16_t slot) const {
    if (!_access) return {};
    const char* data = _access->read(slot);
    return data ? ConstNodeRef(_store, data) : ConstNodeRef();
}
ConstNodeRef FrameWriteGuard::read_node(const NodeRID& rid) const {
    return rid.page_id == _page_id ? read_node(rid.slot_idx) : ConstNodeRef();
}
MutableNodeRef FrameWriteGuard::write_node(uint16_t slot) {
    if (!_access) return {};
    char* data = _access->write(slot);
    return data ? MutableNodeRef(_store, data, slot, this) : MutableNodeRef();
}
MutableNodeRef FrameWriteGuard::write_node(const NodeRID& rid) {
    return rid.page_id == _page_id ? write_node(rid.slot_idx) : MutableNodeRef();
}
char* FrameWriteGuard::page_data() {
    return _access ? _access->page_data() : nullptr;
}
void FrameWriteGuard::commit() { if (_access) _access->commit(); }

PinnedFrame InPlaceGraphStore::pin_page(uint32_t page, AccessMode mode) {
    return PinnedFrame(this, page, mode);
}
PinnedFrame InPlaceGraphStore::pin_page_transient(uint32_t page, AccessMode mode) {
    return PinnedFrame(this, page, mode, true);
}
PinnedFrame InPlaceGraphStore::pin_page_for_node(uint32_t id, AccessMode mode, NodeRID* out) {
    RID rid;
    if (!lookup_node_rid(id, rid) || rid.page_id == INVALID_PAGE) return {};
    if (out) *out = rid;
    return pin_page(rid.page_id, mode);
}
void InPlaceGraphStore::pin_pages_batch(const uint32_t* pages, size_t n,
                                        AccessMode mode, PinnedFrame* out, bool sequential) {
    std::vector<MiniPageBufferPool::NodeRequest> requests;
    for (size_t i = 0; i < n; ++i) requests.push_back({pages[i], MiniPageBufferPool::all_slots});
    auto images = _bp->prefetch(requests, mode == READ, sequential);
    for (size_t i = 0; i < n; ++i)
        out[i] = PinnedFrame(this, pages[i], mode, false, sequential, std::move(images[i]));
}
void InPlaceGraphStore::pin_pages_batch_transient(const uint32_t* pages, size_t n,
                                                  AccessMode mode, PinnedFrame* out,
                                                  bool sequential) {
    pin_pages_batch(pages, n, mode, out, sequential);
    for (size_t i = 0; i < n; ++i) out[i]._transient = true;
}
void InPlaceGraphStore::pin_pages_for_nodes_batch(const uint32_t* ids, size_t n,
                                                  AccessMode mode, PinnedFrame* out,
                                                  NodeRID* rids) {
    std::vector<MiniPageBufferPool::NodeRequest> requests;
    std::vector<size_t> positions;
    for (size_t i = 0; i < n; ++i) {
        if (!lookup_node_rid(ids[i], rids[i]) || rids[i].page_id == INVALID_PAGE) {
            out[i] = PinnedFrame();
            rids[i] = NodeRID();
            continue;
        }
        requests.push_back({rids[i].page_id, rids[i].slot_idx});
        positions.push_back(i);
    }
    auto images = _bp->prefetch(requests, mode == READ);
    for (size_t j = 0; j < positions.size(); ++j) {
        const size_t i = positions[j];
        out[i] = PinnedFrame(this, rids[i].page_id, mode, false, false, std::move(images[j]));
    }
}

void InPlaceGraphStore::init(uint32_t dim, uint32_t Mmax,
                             uint32_t elem_size_bytes, uint32_t page_size,
                             uint32_t buffer_pool_frames,
                             const std::string& heap_path,
                             uint32_t flush_budget_pages_per_cycle,
                             uint32_t flush_wakeup_ms,
                             bool truncate_heap,
                             uint32_t max_nodes,
                             double read_admission_probability,
                             double second_chance_ratio,
                             uint32_t clock_scan_budget) {
    _dim       = dim;
    _aligned_dim = (uint32_t)ROUND_UP(dim, 8);
    _Mmax      = Mmax;
    _elem_size = elem_size_bytes;
    _page_size = page_size;

    _slot_size = sizeof(PackedSlotHeader) +
                 _aligned_dim * _elem_size +
                 Mmax * sizeof(uint32_t);

    // Compute slots per page iteratively (page header + bitmap + slots)
    uint32_t avail = page_size - 8;  // page header is 8 bytes
    _slots_per_page = 0;
    for (uint32_t s = 1; s <= avail / _slot_size; s++) {
        uint32_t bmap = (s + 7) / 8;
        if (8 + bmap + s * _slot_size <= page_size) {
            _slots_per_page = s;
        }
    }
    if (_slots_per_page == 0) {
        throw ANNException("Slot size exceeds page size", -1,
                           __FUNCSIG__, __FILE__, __LINE__);
    }

    if (_slots_per_page >= MiniPageBufferPool::all_slots)
        throw std::invalid_argument("too many slots per heap page");
    MiniPagePoolConfig cache;
    cache.capacity_bytes = static_cast<size_t>(page_size) * buffer_pool_frames;
    cache.read_admission_probability = read_admission_probability;
    cache.second_chance_ratio = second_chance_ratio;
    cache.clock_scan_budget = clock_scan_budget;
    cache.flush_budget_pages = flush_budget_pages_per_cycle;
    cache.flush_wakeup_ms = flush_wakeup_ms;
    _bp = std::make_unique<MiniPageBufferPool>(
        HeapPageLayout{page_size, _slot_size, static_cast<uint16_t>(_slots_per_page)},
        cache, std::make_unique<LinuxHeapPageIO>(heap_path, page_size, truncate_heap), &_stats);
    clear_pending_pq_codes();
    _n_chunks = 0;
    _max_nodes = max_nodes == 0 ? kDefaultNodeCapacity : max_nodes;
    _node_rids.reset(new RID[_max_nodes]);
    _node_tags.reset(new TagType[_max_nodes]);
    _node_states.reset(new std::atomic<NodeState>[_max_nodes]);
    _pq_codes.reset();
    reset_metadata();
    {
        std::lock_guard<std::mutex> lk(_entry_mtx);
        _entry_pool.fill(INVALID_NODE);
        _node_reservoir.fill(INVALID_NODE);
        _reservoir_cursor = 0;
    }
}

static inline uint32_t page_bitmap_bytes(uint32_t slots_per_page) {
    return (slots_per_page + 7) / 8;
}

static inline uint32_t page_header_bytes(uint32_t slots_per_page) {
    return 8 + page_bitmap_bytes(slots_per_page);
}

static inline void set_page_bitmap(char* page_data, uint16_t slot_idx) {
    uint8_t* bmap = reinterpret_cast<uint8_t*>(page_data + 8);
    bmap[slot_idx / 8] |= (1u << (slot_idx % 8));
}

static inline void clear_page_bitmap(char* page_data, uint16_t slot_idx) {
    uint8_t* bmap = reinterpret_cast<uint8_t*>(page_data + 8);
    bmap[slot_idx / 8] &= static_cast<uint8_t>(~(1u << (slot_idx % 8)));
}

static inline bool test_page_bitmap(const char* page_data, uint16_t slot_idx) {
    const uint8_t* bmap = reinterpret_cast<const uint8_t*>(page_data + 8);
    return ((bmap[slot_idx / 8] >> (slot_idx % 8)) & 1u) != 0;
}

// Find the first free slot in the page bitmap using CTZ (count-trailing-zeros).
// The bitmap is a uint8_t array at page offset +8, LSB = slot 0.
// Returns slots_per_page if no free slot found (invariant violation — caller crashes).
static uint16_t find_free_slot(const char* page_data, uint16_t slots_per_page) {
    const uint8_t* bmap = reinterpret_cast<const uint8_t*>(page_data + 8);
    uint16_t n_bytes = static_cast<uint16_t>((slots_per_page + 7) / 8);
    for (uint16_t b = 0; b < n_bytes; ++b) {
        uint8_t byte = bmap[b];
        if (byte != 0xFFu) {
            unsigned free_bits = static_cast<unsigned>(~byte) & 0xFFu;
            unsigned bit = static_cast<unsigned>(__builtin_ctz(free_bits));
            uint16_t slot = static_cast<uint16_t>(b * 8u + bit);
            if (slot < slots_per_page) return slot;
        }
    }
    return slots_per_page;
}

// Phase 1: claim a slot reservation on some page (round-robin across pages with space).
// Pre-increments _page_dir[pid].num_occupied to guarantee Phase 2 finds a free bitmap slot.
// Caller must hold _pages_mtx.
uint32_t InPlaceGraphStore::claim_page() {
    for (;;) {
        if (!_pages_with_space.empty()) {
            auto it = _pages_with_space.lower_bound(_alloc_page_rr_cursor);
            if (it == _pages_with_space.end()) it = _pages_with_space.begin();
            uint32_t pid = *it;
            PageDir& dir = _page_dir[pid];
            dir.num_occupied++;
            if (dir.num_occupied >= dir.slots_per_page) {
                _pages_with_space.erase(it);
            }
            _alloc_page_rr_cursor = pid + 1;
            return pid;
        }
        // Batch grow: _page_dir updated before _pages_with_space.
        uint32_t base = _bp->grow_heap(kPageAllocBatchSize);
        _page_dir.resize(base + kPageAllocBatchSize,
                         PageDir{static_cast<uint16_t>(_slots_per_page), 0});
        for (uint32_t i = base; i < base + kPageAllocBatchSize; ++i) {
            _pages_with_space.insert(_pages_with_space.end(), i);
        }
    }
}

// Phase 2: write the bitmap + slot header under the frame write lock.
// The slot is guaranteed to exist because Phase 1 pre-incremented num_occupied.
InPlaceGraphStore::RID InPlaceGraphStore::allocate_slot_on_page(uint32_t pid) {
    PinnedFrame frame = pin_page(pid, WRITE);
    auto guard = frame.write_guard();
    char* page_data = guard.page_data();

    uint16_t slot = find_free_slot(page_data, static_cast<uint16_t>(_slots_per_page));
    if (slot >= static_cast<uint16_t>(_slots_per_page)) {
        throw ANNException("allocate_slot_on_page: bitmap invariant violated — no free slot on claimed page " +
                               std::to_string(pid),
                           -1, __FUNCSIG__, __FILE__, __LINE__);
    }
    set_page_bitmap(page_data, slot);
    // Write slots_per_page to page header (idempotent; new pages are zero-filled by OS).
    uint16_t spp = static_cast<uint16_t>(_slots_per_page);
    memcpy(page_data, &spp, 2);
    return RID{pid, slot};
}

uint32_t InPlaceGraphStore::allocate_node() {
    const uint32_t node_id = reserve_internal_id();
    allocate_node(node_id);
    return node_id;
}

void InPlaceGraphStore::allocate_node(uint32_t node_id) {
    uint32_t pid;
    {
        std::lock_guard<std::mutex> lk(_pages_mtx);
        pid = claim_page();
    }
    RID rid = allocate_slot_on_page(pid);
    materialize_node(node_id, rid);

    PinnedFrame frame = pin_page(rid.page_id, WRITE);
    auto guard = frame.write_guard();
    char* slot_ptr = guard.page_data() + page_header_bytes(_slots_per_page) +
                     rid.slot_idx * _slot_size;
    PackedSlotHeader hdr;
    hdr.degree  = 0;
    hdr.flags   = 0;
    hdr._pad    = 0;
    hdr.node_id = node_id;
    memcpy(slot_ptr, &hdr, sizeof(hdr));
}

void InPlaceGraphStore::allocate_nodes_batch(const uint32_t* node_ids, size_t count) {
    if (node_ids == nullptr || count == 0) return;
    struct AllocatedItem {
        uint32_t page_id;
        uint16_t slot_idx;
        uint32_t node_id;
    };
    // Phase 1: claim pages for all nodes under _pages_mtx.
    std::vector<std::pair<uint32_t, uint32_t>> page_claims(count); // {page_id, node_id}
    {
        std::lock_guard<std::mutex> lk(_pages_mtx);
        for (size_t i = 0; i < count; ++i) {
            page_claims[i] = {claim_page(), node_ids[i]};
        }
    }
    // Phase 2: for each claim, find a free slot under the frame lock, then write metadata.
    std::vector<AllocatedItem> items;
    items.reserve(count);
    std::sort(page_claims.begin(), page_claims.end());
    size_t cursor = 0;
    while (cursor < page_claims.size()) {
        uint32_t page_id = page_claims[cursor].first;
        PinnedFrame frame = pin_page(page_id, WRITE);
        auto guard = frame.write_guard();
        char* page_data = guard.page_data();
        while (cursor < page_claims.size() && page_claims[cursor].first == page_id) {
            uint32_t nid = page_claims[cursor].second;
            uint16_t slot = find_free_slot(page_data, static_cast<uint16_t>(_slots_per_page));
            if (slot >= static_cast<uint16_t>(_slots_per_page)) {
                throw ANNException("allocate_nodes_batch: bitmap invariant violated on page " +
                                       std::to_string(page_id),
                                   -1, __FUNCSIG__, __FILE__, __LINE__);
            }
            set_page_bitmap(page_data, slot);
            uint16_t spp = static_cast<uint16_t>(_slots_per_page);
            memcpy(page_data, &spp, 2);
            items.push_back(AllocatedItem{page_id, slot, nid});
            ++cursor;
        }
    }
    // Register metadata (phmap handles concurrent inserts internally).
    for (const auto& item : items) {
        materialize_node(item.node_id, RID{item.page_id, item.slot_idx});
    }
    // Write slot headers sorted by page to batch I/O.
    cursor = 0;
    while (cursor < items.size()) {
        uint32_t page_id = items[cursor].page_id;
        PinnedFrame frame = pin_page(page_id, WRITE);
        auto guard = frame.write_guard();
        while (cursor < items.size() && items[cursor].page_id == page_id) {
            const auto& item = items[cursor];
            char* slot_ptr = guard.page_data() + page_header_bytes(_slots_per_page) +
                             item.slot_idx * _slot_size;
            PackedSlotHeader hdr;
            hdr.degree  = 0;
            hdr.flags   = 0;
            hdr._pad    = 0;
            hdr.node_id = item.node_id;
            memcpy(slot_ptr, &hdr, sizeof(hdr));
            ++cursor;
        }
    }
}

void InPlaceGraphStore::publish_node(uint32_t node_id) {
    if (node_present(node_id)) {
        NodeState prev =
            _node_states[node_id].exchange(NodeState::Active,
                                           std::memory_order_release);
        _node_rids[node_id].active.store(1, std::memory_order_release);
        if (prev != NodeState::Active) {
            _num_active.fetch_add(1, std::memory_order_relaxed);
        }
    }
    std::lock_guard<std::mutex> lk(_entry_mtx);
    _node_reservoir[_reservoir_cursor] = node_id;
    _reservoir_cursor = (_reservoir_cursor + 1) % kReservoirSize;
}

void InPlaceGraphStore::publish_nodes_batch(const uint32_t* node_ids, size_t count) {
    if (node_ids == nullptr || count == 0) return;
    for (size_t i = 0; i < count; ++i) {
        uint32_t node_id = node_ids[i];
        if (node_present(node_id)) {
            NodeState prev =
                _node_states[node_id].exchange(NodeState::Active,
                                               std::memory_order_release);
            _node_rids[node_id].active.store(1, std::memory_order_release);
            if (prev != NodeState::Active) {
                _num_active.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    std::lock_guard<std::mutex> lk(_entry_mtx);
    for (size_t i = 0; i < count; ++i) {
        _node_reservoir[_reservoir_cursor] = node_ids[i];
        _reservoir_cursor = (_reservoir_cursor + 1) % kReservoirSize;
    }
}

void InPlaceGraphStore::protect_seed_pages(const std::vector<uint32_t>& node_ids, uint8_t credit) {
    if (credit == 0) return;
    for (uint32_t node_id : node_ids) {
        RID rid;
        if (!lookup_node_rid(node_id, rid) || rid.page_id == INVALID_PAGE) continue;
        _bp->warm_node(rid.page_id, rid.slot_idx);
    }
}

void InPlaceGraphStore::batch_fetch_coords(const std::vector<uint32_t>& ids,
                                           char* out_coords,
                                           std::vector<uint8_t>& found,
                                           bool transient) {
    found.assign(ids.size(), 0);
    if (ids.empty() || out_coords == nullptr) return;

    struct BatchItem {
        uint32_t page_id;
        uint16_t slot_idx;
        uint32_t node_id;
        size_t out_idx;
    };

    std::vector<BatchItem> items;
    items.reserve(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        uint32_t node_id = ids[i];
        RID rid;
        if (!lookup_node_rid(node_id, rid) || rid.page_id == INVALID_PAGE) continue;
        items.push_back(BatchItem{rid.page_id, rid.slot_idx, node_id, i});
    }
    std::sort(items.begin(), items.end(), [](const BatchItem& a, const BatchItem& b) {
        if (a.page_id != b.page_id) return a.page_id < b.page_id;
        return a.slot_idx < b.slot_idx;
    });

    size_t cursor = 0;
    while (cursor < items.size()) {
        uint32_t page_id = items[cursor].page_id;
        PinnedFrame frame = transient ? pin_page_transient(page_id, READ)
                                      : pin_page(page_id, READ);
        if (!frame.valid()) {
            while (cursor < items.size() && items[cursor].page_id == page_id) {
                ++cursor;
            }
            continue;
        }
        auto guard = frame.read_guard();

        while (cursor < items.size() && items[cursor].page_id == page_id) {
            const auto& item = items[cursor];
            ConstNodeRef node = guard.read_node(item.slot_idx);
            if (node.valid() &&
                node.node_id() == item.node_id &&
                is_active(item.node_id)) {
                const char* coords_ptr = node.coords_bytes();
                std::memcpy(
                    out_coords + item.out_idx * static_cast<size_t>(_aligned_dim) * _elem_size,
                    coords_ptr, static_cast<size_t>(_aligned_dim) * _elem_size);
                found[item.out_idx] = 1;
            }
            ++cursor;
        }
    }
}

bool InPlaceGraphStore::transition_active_to_delete_pending(uint32_t node_id) {
    if (!node_present(node_id)) return false;
    NodeState expected = NodeState::Active;
    if (!_node_states[node_id].compare_exchange_strong(
            expected, NodeState::DeletePending,
            std::memory_order_acq_rel, std::memory_order_acquire)) {
        return false;
    }
    _node_rids[node_id].active.store(0, std::memory_order_release);
    _num_active.fetch_sub(1, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(_delete_pending_since_maintenance_mtx);
        _delete_pending_since_maintenance.push_back(node_id);
    }
    _stats.total_deletes.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void InPlaceGraphStore::get_entry_points(std::vector<uint32_t>& out) {
    out.clear();
    std::lock_guard<std::mutex> lk(_entry_mtx);
    for (size_t i = 0; i < kEntryPoolSize; ++i) {
        uint32_t node = _entry_pool[i];
        if (node == INVALID_NODE) continue;
        if (is_active(node)) {
            out.push_back(node);
        } else {
            // Lazy repair: find a live replacement from the reservoir.
            uint32_t replacement = INVALID_NODE;
            for (size_t step = 0; step < kReservoirSize; ++step) {
                size_t idx = (_reservoir_cursor + step) % kReservoirSize;
                uint32_t cand = _node_reservoir[idx];
                if (cand != INVALID_NODE && is_active(cand)) {
                    replacement = cand;
                    _reservoir_cursor = (idx + 1) % kReservoirSize;
                    break;
                }
            }
            _entry_pool[i] = replacement;
            if (replacement != INVALID_NODE) out.push_back(replacement);
        }
    }
}

void InPlaceGraphStore::seed_entry_pool_from_reservoir() {
    std::lock_guard<std::mutex> lk(_entry_mtx);
    // Fill slots 1..kEntryPoolSize-1 with random samples from the reservoir.
    // Slot 0 is reserved for the medoid (set via set_entry_point).
    size_t stride = std::max<size_t>(1, kReservoirSize / kEntryPoolSize);
    for (size_t i = 1; i < kEntryPoolSize; ++i) {
        size_t idx = ((i - 1) * stride) % kReservoirSize;
        uint32_t cand = _node_reservoir[idx];
        if (cand != INVALID_NODE && is_active(cand)) {
            _entry_pool[i] = cand;
        }
    }
}

bool InPlaceGraphStore::is_active(uint32_t node_id) const {
    return node_present(node_id) &&
           _node_states[node_id].load(std::memory_order_acquire) ==
               NodeState::Active;
}

bool InPlaceGraphStore::is_delete_pending(uint32_t node_id) const {
    return node_present(node_id) &&
           _node_states[node_id].load(std::memory_order_acquire) ==
               NodeState::DeletePending;
}

bool InPlaceGraphStore::set_node_tag(uint32_t node_id, TagType tag) {
    if (!node_present(node_id) || tag == INVALID_TAG) return false;
    if (is_tag_deleted(tag)) return false;
    _node_tags[node_id] = tag;
    return true;
}

TagType InPlaceGraphStore::node_tag(uint32_t node_id) const {
    return node_present(node_id) ? _node_tags[node_id] : INVALID_TAG;
}

bool InPlaceGraphStore::mark_tag_deleted(TagType tag) {
    if (tag == INVALID_TAG) return false;
    std::shared_lock<std::shared_mutex> lk(_deleted_tags_swap_mtx);
    return _deleted_tags_current.emplace(tag).second;
}

bool InPlaceGraphStore::is_tag_deleted(TagType tag) const {
    if (tag == INVALID_TAG) return false;
    std::shared_lock<std::shared_mutex> lk(_deleted_tags_swap_mtx);
    return _deleted_tags_current.contains(tag) ||
           _deleted_tags_draining.contains(tag);
}

size_t InPlaceGraphStore::deleted_tag_count() const {
    std::shared_lock<std::shared_mutex> lk(_deleted_tags_swap_mtx);
    return _deleted_tags_current.size() + _deleted_tags_draining.size();
}

std::vector<uint32_t> InPlaceGraphStore::drain_deleted_tags_to_delete_pending() {
    auto elapsed_s = [](const std::chrono::steady_clock::time_point& begin) {
        return std::chrono::duration<double>(
                   std::chrono::steady_clock::now() - begin).count();
    };

    size_t drained_tag_count = 0;
    {
        std::unique_lock<std::shared_mutex> lk(_deleted_tags_swap_mtx);
        if (!_deleted_tags_current.empty()) {
            _deleted_tags_draining.clear();
            _deleted_tags_current.swap(_deleted_tags_draining);
            drained_tag_count = _deleted_tags_draining.size();
        }
    }

    const auto resolution_begin = std::chrono::steady_clock::now();
    std::cout << "[BufANN] cleanup_deleted_edges(): started tag resolution"
              << " deleted_tags=" << drained_tag_count
              << " max_nodes=" << _max_nodes << std::endl;

    std::vector<uint32_t> resolved_ids;
    resolved_ids.reserve(drained_tag_count);
    if (drained_tag_count != 0) {
        for (size_t nid = 0; nid < _max_nodes; ++nid) {
            const uint32_t node_id = static_cast<uint32_t>(nid);
            if (!node_present(node_id)) continue;
            if (_node_states[node_id].load(std::memory_order_acquire) !=
                NodeState::Active) {
                continue;
            }
            if (!_deleted_tags_draining.contains(_node_tags[node_id])) continue;
            resolved_ids.push_back(node_id);
        }
    }

    std::cout << "[BufANN] cleanup_deleted_edges(): finished tag resolution"
              << " elapsed_s=" << elapsed_s(resolution_begin)
              << " resolved_ids=" << resolved_ids.size() << std::endl;

    const auto tombstone_begin = std::chrono::steady_clock::now();
    std::cout << "[BufANN] cleanup_deleted_edges(): started tombstone marking"
              << " resolved_ids=" << resolved_ids.size() << std::endl;

    std::vector<uint32_t> delete_pending_ids;
    delete_pending_ids.reserve(resolved_ids.size());
    for (uint32_t node_id : resolved_ids) {
        if (transition_active_to_delete_pending(node_id)) {
            delete_pending_ids.push_back(node_id);
        }
    }

    std::cout << "[BufANN] cleanup_deleted_edges(): finished tombstone marking"
              << " elapsed_s=" << elapsed_s(tombstone_begin)
              << " marked_ids=" << delete_pending_ids.size() << std::endl;

    if (drained_tag_count != 0) {
        std::unique_lock<std::shared_mutex> lk(_deleted_tags_swap_mtx);
        _deleted_tags_draining.clear();
    }
    return delete_pending_ids;
}

uint32_t InPlaceGraphStore::get_page_id(uint32_t node_id) const {
    RID rid;
    if (!lookup_node_rid(node_id, rid)) return INVALID_PAGE;
    return rid.page_id;
}

uint32_t InPlaceGraphStore::num_active() const {
    return _num_active.load(std::memory_order_relaxed);
}

// PQ support
void InPlaceGraphStore::load_pq_codes_from_disk_index(const std::string& pq_prefix,
                                                       uint32_t num_chunks) {
    std::string codes_path  = pq_prefix + "_pq_compressed.bin";

    // PQ files are generated by bufann_build after init_store is called, so
    // they may not exist yet during the build phase.  Skip silently; they will
    // be present when the index is loaded for search via bufann_load.
    if (access(codes_path.c_str(), F_OK) != 0) {
        diskann::cout << "InPlace: PQ code file not found at prefix " << pq_prefix
                      << ", skipping PQ code load." << std::endl;
        return;
    }

    if (_n_chunks != 0 && _n_chunks != num_chunks) {
        throw ANNException("PQ chunk mismatch while reloading: requested " +
                               std::to_string(num_chunks) + ", existing " +
                               std::to_string(_n_chunks),
                           -1, __FUNCSIG__, __FILE__, __LINE__);
    }

    _n_chunks = num_chunks;
    ensure_pq_storage();
    clear_pending_pq_codes();

    int fd = open(codes_path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw ANNException("Unable to open PQ code file: " + codes_path, -1,
                           __FUNCSIG__, __FILE__, __LINE__);
    }

    struct stat st {};
    if (fstat(fd, &st) != 0) {
        close(fd);
        throw ANNException("Unable to stat PQ code file: " + codes_path, -1,
                           __FUNCSIG__, __FILE__, __LINE__);
    }
    if (st.st_size < static_cast<off_t>(2 * sizeof(int32_t))) {
        close(fd);
        throw ANNException("Invalid PQ code file header: " + codes_path, -1,
                           __FUNCSIG__, __FILE__, __LINE__);
    }

    void* mapping = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ,
                         MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapping == MAP_FAILED) {
        throw ANNException("Unable to mmap PQ code file: " + codes_path, -1,
                           __FUNCSIG__, __FILE__, __LINE__);
    }

    const uint8_t* mapped_bytes = static_cast<const uint8_t*>(mapping);
    int32_t nr_i32 = 0, nc_i32 = 0;
    memcpy(&nr_i32, mapped_bytes, sizeof(int32_t));
    memcpy(&nc_i32, mapped_bytes + sizeof(int32_t), sizeof(int32_t));
    if (nr_i32 < 0 || nc_i32 < 0) {
        munmap(mapping, static_cast<size_t>(st.st_size));
        throw ANNException("Invalid PQ code file header: " + codes_path, -1,
                           __FUNCSIG__, __FILE__, __LINE__);
    }
    const size_t nr = static_cast<size_t>(nr_i32);
    const size_t nc = static_cast<size_t>(nc_i32);
    diskann::cout << "Reading PQ codes " << codes_path << " ..." << std::endl
                  << "Metadata: #pts = " << nr << ", #dims = " << nc
                  << "..." << std::endl;
    if (nc != num_chunks) {
        munmap(mapping, static_cast<size_t>(st.st_size));
        throw ANNException("PQ code chunk mismatch while loading " + codes_path,
                           -1, __FUNCSIG__, __FILE__, __LINE__);
    }
    if (nr > 0 &&
        static_cast<size_t>(nr) >
            std::numeric_limits<size_t>::max() / static_cast<size_t>(_n_chunks)) {
        munmap(mapping, static_cast<size_t>(st.st_size));
        throw ANNException("PQ code table too large to stage in memory", -1,
                           __FUNCSIG__, __FILE__, __LINE__);
    }
    const size_t payload_bytes = nr * static_cast<size_t>(_n_chunks);
    const size_t payload_offset = 2 * sizeof(int32_t);
    if (payload_bytes >
        std::numeric_limits<size_t>::max() - payload_offset) {
        munmap(mapping, static_cast<size_t>(st.st_size));
        throw ANNException("PQ code table too large to map", -1,
                           __FUNCSIG__, __FILE__, __LINE__);
    }
    if (static_cast<uint64_t>(st.st_size) <
        static_cast<uint64_t>(payload_offset + payload_bytes)) {
        munmap(mapping, static_cast<size_t>(st.st_size));
        throw ANNException("PQ code file is truncated: " + codes_path, -1,
                           __FUNCSIG__, __FILE__, __LINE__);
    }

    _pending_pq_code_count = static_cast<size_t>(nr);
    _pending_pq_mmap_base = mapping;
    _pending_pq_mmap_bytes = static_cast<size_t>(st.st_size);
    _pending_pq_codes = mapped_bytes + payload_offset;

    diskann::cout << "InPlace: loaded PQ codes, n=" << nr
                  << ", n_chunks=" << _n_chunks << std::endl;
}

void InPlaceGraphStore::compute_pq_dists_query(const unsigned* ids,
                                                uint64_t n_ids,
                                                const float* pq_dists_in,
                                                float* dists_out) {
    if (_n_chunks == 0) return;
    std::vector<uint8_t> scratch((size_t)n_ids * _n_chunks, 0);
    for (uint64_t i = 0; i < n_ids; ++i) {
        const uint8_t* code = pq_codes_for_node(ids[i]);
        if (code != nullptr) {
            memcpy(scratch.data() + i * _n_chunks, code, _n_chunks);
        }
    }
    pq_dist_lookup(scratch.data(), n_ids, _n_chunks, pq_dists_in, dists_out);
}

template<typename T>
void InPlaceGraphStore::compute_pq_dists_src(uint32_t src,
                                             const unsigned* ids,
                                             float* dists_out,
                                             uint32_t count,
                                             uint8_t* scratch,
                                             FixedChunkPQTable<T>& pq_table) {
    if (_n_chunks == 0) return;
    const uint8_t* src_ptr = pq_codes_for_node(src);
    if (src_ptr == nullptr) return;
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t* code = pq_codes_for_node(ids[i]);
        if (code != nullptr) {
            memcpy(scratch + i * _n_chunks, code, _n_chunks);
        } else {
            memset(scratch + i * _n_chunks, 0, _n_chunks);
        }
    }
    pq_table.compute_distances(src_ptr, scratch, dists_out, count);
}

template<typename T>
void InPlaceGraphStore::encode_pq(uint32_t node_id, const T* coords,
                                  FixedChunkPQTable<T>& pq_table) {
    if (_n_chunks == 0) return;
    if (!node_present(node_id)) return;
    ensure_pq_storage();
    uint8_t* codes = _pq_codes.get() + static_cast<size_t>(node_id) * _n_chunks;
    pq_table.deflate_vec(coords, codes);
    _node_rids[node_id].pq_ready.store(1, std::memory_order_release);
}

void InPlaceGraphStore::gather_pq_codes(const unsigned* ids, uint64_t n, uint8_t* out) const {
    if (_n_chunks == 0) return;
    for (uint64_t i = 0; i < n; ++i) {
        const uint8_t* code = pq_codes_for_node(ids[i]);
        if (code != nullptr) {
            memcpy(out + i * _n_chunks, code, _n_chunks);
        } else {
            memset(out + i * _n_chunks, 0, _n_chunks);
        }
    }
}

const uint8_t* InPlaceGraphStore::pq_codes_for_node(uint32_t node_id) const {
    if (node_present(node_id) && _pq_codes != nullptr &&
        _node_rids[node_id].pq_ready.load(std::memory_order_acquire) != 0) {
        return _pq_codes.get() + static_cast<size_t>(node_id) * _n_chunks;
    }
    return pending_pq_codes(node_id);
}

uint32_t InPlaceGraphStore::dirty_page_count() const {
    return _bp->dirty_page_count();
}

template<typename T, typename TagT>
void InPlaceGraphStore::bulk_load_from_index(diskann::Index<T, TagT>& mem_index,
                                              uint32_t n) {
    const auto* graph = mem_index.get_graph();
    T*          data  = mem_index.get_data();

    for (uint32_t i = 0; i < n; i++) {
        allocate_node(i);
        NodeRID rid;
        PinnedFrame frame = pin_page_for_node(i, WRITE, &rid);
        if (!frame.valid()) continue;
        auto guard = frame.write_guard();
        MutableNodeRef node = guard.write_node(rid);
        if (!node.valid()) continue;
        node.set_coords<T>(data + static_cast<size_t>(_aligned_dim) * i);
        const auto& nbrs = (*graph)[i];
        node.set_neighbors(nbrs.data(), nbrs.size());
        publish_node(i);
    }
    diskann::cout << "InPlace: bulk loaded " << n << " nodes" << std::endl;
}

// explicit instantiations
template void InPlaceGraphStore::bulk_load_from_index<float, uint32_t>(
    diskann::Index<float, uint32_t>&, uint32_t);
template void InPlaceGraphStore::bulk_load_from_index<uint8_t, uint32_t>(
    diskann::Index<uint8_t, uint32_t>&, uint32_t);
template void InPlaceGraphStore::bulk_load_from_index<int8_t, uint32_t>(
    diskann::Index<int8_t, uint32_t>&, uint32_t);

void InPlaceGraphStore::warmup_bfs(uint32_t entry_point, uint32_t num_nodes) {
    if (num_nodes == 0) return;
    tsl::robin_set<uint32_t> visited;
    std::queue<uint32_t> q;
    q.push(entry_point);
    visited.insert(entry_point);
    uint32_t count = 0;
    while (!q.empty() && count < num_nodes) {
        uint32_t cur = q.front();
        q.pop();
        NodeRID rid;
        PinnedFrame frame = pin_page_for_node(cur, READ, &rid);
        if (!frame.valid()) continue;
        _bp->warm_node(rid.page_id, rid.slot_idx);
        auto guard = frame.read_guard();
        ConstNodeRef node = guard.read_node(rid);
        if (!node.valid()) continue;
        const uint32_t* nbrs = node.neighbors();
        for (uint16_t i = 0; i < node.degree(); i++) {
            uint32_t nbr = nbrs[i];
            if (visited.find(nbr) == visited.end()) {
                visited.insert(nbr);
                q.push(nbr);
            }
        }
        count++;
    }
    diskann::cout << "InPlace: warmed up " << count << " nodes" << std::endl;
}

void InPlaceGraphStore::warmup_bfs_pages(uint32_t entry_point, uint32_t num_pages,
                                         uint32_t num_threads) {
    if (num_pages == 0) return;
    NodeRID seed_rid;
    if (!lookup_node_rid(entry_point, seed_rid) || seed_rid.page_id == INVALID_PAGE) {
        return;
    }
    const int threads = static_cast<int>(std::max<uint32_t>(1, num_threads));

    // True node-based BFS from the entry point: the frontier holds graph
    // node IDs. Explicit warm_node calls admit those slots into mini-pages.
    // visited_nodes dedups expansion; visited_pages supplies the page budget.
    tsl::robin_set<uint32_t> visited_nodes;
    tsl::robin_set<uint32_t> visited_pages;
    visited_nodes.insert(entry_point);
    std::vector<uint32_t> current_frontier{entry_point};
    std::mt19937 urng{std::random_device{}()};
    uint32_t hop = 0;

    while (!current_frontier.empty() && visited_pages.size() < num_pages) {
        std::shuffle(current_frontier.begin(), current_frontier.end(), urng);

        const uint32_t remaining =
            static_cast<uint32_t>(num_pages - visited_pages.size());
        // When the frontier is larger than the remaining page budget, this is
        // the last hop: parallel-pin only the first `remaining` nodes (since
        // node->page is many-to-one, this pins <= remaining novel pages —
        // typically an undershoot), then sequentially tail-pin the rest of
        // the frontier until the budget is hit. We don't build a next
        // frontier in this case.
        const bool last_hop = (current_frontier.size() > remaining);
        const size_t parallel_count =
            last_hop ? remaining : current_frontier.size();

        // Per-thread accumulators; merged sequentially after the parallel
        // section to avoid locks in the hot loop.
        std::vector<std::vector<uint32_t>> tls_pages(threads);
        std::vector<std::vector<uint32_t>> tls_nbrs(threads);
        const int64_t n = static_cast<int64_t>(parallel_count);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 8)
        for (int64_t i = 0; i < n; ++i) {
            const uint32_t node_id = current_frontier[i];
            NodeRID rid;
            PinnedFrame frame = pin_page_for_node(node_id, READ, &rid);
            if (!frame.valid()) continue;
            _bp->warm_node(rid.page_id, rid.slot_idx);
            const int tid = omp_get_thread_num();
            tls_pages[tid].push_back(rid.page_id);
            if (last_hop) continue;  // skip neighbor scan on last hop
            auto guard = frame.read_guard();
            ConstNodeRef node = guard.read_node(rid);
            if (!node.valid()) continue;
            const uint32_t* nbrs = node.neighbors();
            const uint16_t deg = node.degree();
            auto& local = tls_nbrs[tid];
            for (uint16_t k = 0; k < deg; ++k) {
                local.push_back(nbrs[k]);
            }
        }

        // Merge pinned pages from the parallel section.
        for (auto& local : tls_pages) {
            for (uint32_t pid : local) {
                visited_pages.insert(pid);
            }
        }

        // Last-hop tail pin: parallel top-up to the page budget. Atomic
        // flag for early exit once full; mutex on the shared visited_pages.
        uint32_t tail_pinned = 0;
        if (last_hop && visited_pages.size() < num_pages) {
            std::mutex pages_mtx;
            std::atomic<bool> budget_full{false};
            std::atomic<uint32_t> tail_pinned_atomic{0};
            const int64_t tail_start = static_cast<int64_t>(parallel_count);
            const int64_t tail_end = static_cast<int64_t>(current_frontier.size());
#pragma omp parallel for num_threads(threads) schedule(dynamic, 8)
            for (int64_t i = tail_start; i < tail_end; ++i) {
                if (budget_full.load(std::memory_order_relaxed)) continue;
                NodeRID rid;
                PinnedFrame frame =
                    pin_page_for_node(current_frontier[i], READ, &rid);
                if (!frame.valid()) continue;
                _bp->warm_node(rid.page_id, rid.slot_idx);
                std::lock_guard<std::mutex> lk(pages_mtx);
                if (visited_pages.size() >= num_pages) {
                    budget_full.store(true, std::memory_order_relaxed);
                    continue;
                }
                if (visited_pages.insert(rid.page_id).second) {
                    tail_pinned_atomic.fetch_add(1, std::memory_order_relaxed);
                    if (visited_pages.size() >= num_pages) {
                        budget_full.store(true, std::memory_order_relaxed);
                    }
                }
            }
            tail_pinned = tail_pinned_atomic.load(std::memory_order_relaxed);
        }

        // Build the next frontier by deduping collected neighbors against
        // visited_nodes. Skipped on last hop.
        std::vector<uint32_t> next_frontier;
        if (!last_hop) {
            for (auto& local : tls_nbrs) {
                for (uint32_t nbr : local) {
                    if (visited_nodes.insert(nbr).second) {
                        next_frontier.push_back(nbr);
                    }
                }
            }
        }

        diskann::cout << "InPlace BFS warmup: hop=" << hop
                      << " nodes=" << current_frontier.size()
                      << " parallel=" << parallel_count
                      << " tail=" << tail_pinned
                      << " pages=" << visited_pages.size()
                      << " next_frontier=" << next_frontier.size() << std::endl;
        ++hop;
        current_frontier.swap(next_frontier);
    }
    diskann::cout << "InPlace: BFS warmed up " << visited_pages.size()
                  << " pages over " << hop << " hops" << std::endl;
}

void InPlaceGraphStore::reset_stats() {
    _stats.reset();
}

InPlaceIOStats& InPlaceGraphStore::stats() {
    return _stats;
}

void InPlaceGraphStore::preload_query_hot_pages(const std::vector<uint32_t>& seed_nodes,
                                                uint32_t page_budget,
                                                uint32_t node_budget,
                                                uint8_t /*protect_credit*/) {
    if (seed_nodes.empty() || page_budget == 0 || node_budget == 0) return;

    tsl::robin_set<uint32_t> visited_nodes;
    tsl::robin_set<uint32_t> warmed_pages;
    std::queue<uint32_t> q;
    visited_nodes.reserve(node_budget * 2);
    warmed_pages.reserve(page_budget * 2);

    for (uint32_t seed : seed_nodes) {
        if (!is_active(seed)) continue;
        if (visited_nodes.insert(seed).second) {
            q.push(seed);
        }
    }

    uint32_t visited_count = 0;
    while (!q.empty() && visited_count < node_budget && warmed_pages.size() < page_budget) {
        uint32_t cur = q.front();
        q.pop();
        NodeRID rid;
        PinnedFrame frame = pin_page_for_node(cur, READ, &rid);
        if (!frame.valid()) continue;
        _bp->warm_node(rid.page_id, rid.slot_idx);
        auto guard = frame.read_guard();
        ConstNodeRef node = guard.read_node(rid);
        if (!node.valid()) continue;
        warmed_pages.insert(frame.page_id());
        ++visited_count;
        const uint32_t* nbrs = node.neighbors();
        for (uint16_t i = 0; i < node.degree() && visited_nodes.size() < node_budget; ++i) {
            uint32_t nbr = nbrs[i];
            if (!is_active(nbr)) continue;
            if (visited_nodes.insert(nbr).second) {
                q.push(nbr);
            }
        }
    }

    diskann::cout << "InPlace: preloaded " << warmed_pages.size()
                  << " hot query pages from " << seed_nodes.size()
                  << " seed nodes" << std::endl;
}

void InPlaceGraphStore::preload_pages(uint32_t max_pages,
                                      uint32_t num_threads) {
    const uint32_t total = total_pages();
    const uint32_t limit = max_pages == 0 ? total : std::min(total, max_pages);
    if (limit == 0) return;

    const int threads = static_cast<int>(std::max<uint32_t>(1, num_threads));
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t page_id = 0; page_id < static_cast<int64_t>(limit); ++page_id) {
        _bp->warm_page(static_cast<uint32_t>(page_id));
    }
}

void InPlaceGraphStore::start_bg_flush(float high_wm, float low_wm) { _bp->start_bg_flush(high_wm, low_wm); }
void InPlaceGraphStore::stop_bg_flush()  { if (_bp) _bp->stop_bg_flush(); }
void InPlaceGraphStore::flush()          { _bp->flush_all_dirty(); }
uint32_t InPlaceGraphStore::flush_dirty_budget(uint32_t max_pages) {
    return _bp->flush_dirty_budget(max_pages);
}
double InPlaceGraphStore::dirty_ratio() const { return _bp->dirty_ratio(); }
void InPlaceGraphStore::set_bg_flush_budget_pages_per_cycle(uint32_t flush_budget_pages_per_cycle) {
    _bp->set_flush_budget_pages_per_cycle(flush_budget_pages_per_cycle);
}
void InPlaceGraphStore::set_entry_point(uint32_t entry_point) {
    if (!is_active(entry_point)) return;
    std::lock_guard<std::mutex> lk(_entry_mtx);
    _entry_pool[0] = entry_point;
}

void InPlaceGraphStore::save_snapshot(const std::string& meta_path) {
    struct SnapshotHeader {
        char magic[8];
        uint32_t version;
        uint32_t dim;
        uint32_t aligned_dim;
        uint32_t Mmax;
        uint32_t elem_size;
        uint32_t page_size;
        uint32_t slot_size;
        uint32_t slots_per_page;
        uint32_t _reserved;     // unused, was entry_point
        uint32_t max_nodes;     // unused
        uint32_t n_chunks;
        uint32_t num_active;
        uint32_t total_pages;
        uint64_t rid_size;
        uint64_t active_cap;
        uint64_t page_dir_size;
        uint64_t pages_with_space_size;
        uint64_t reservoir_cursor;
        uint64_t _reserved2;    // unused, was entry_rr_cursor
    } hdr{};

    if (deleted_tag_count() != 0) {
        throw ANNException("save_snapshot: pending deleted tags exist; run maintenance before saving",
                           -1, __FUNCSIG__, __FILE__, __LINE__);
    }

    memcpy(hdr.magic, "IPGSNP4", 8);
    hdr.version = 4;
    hdr.dim = _dim;
    hdr.aligned_dim = _aligned_dim;
    hdr.Mmax = _Mmax;
    hdr.elem_size = _elem_size;
    hdr.page_size = _page_size;
    hdr.slot_size = _slot_size;
    hdr.slots_per_page = _slots_per_page;
    hdr.n_chunks = _n_chunks;
    hdr.num_active = _num_active.load(std::memory_order_relaxed);
    hdr.total_pages = _bp->total_pages();
    hdr.rid_size = 0;
    hdr.active_cap = 0;
    // save_snapshot is called at quiesce, so no synchronization is needed.
    {
        for (size_t nid = 0; nid < _max_nodes; ++nid) {
            if (!node_present(static_cast<uint32_t>(nid)) ||
                nid == INVALID_NODE) continue;
            hdr.active_cap = std::max<uint64_t>(
                hdr.active_cap, static_cast<uint64_t>(nid) + 1);
            ++hdr.rid_size;
        }
    }
    hdr.page_dir_size = _page_dir.size();
    hdr.pages_with_space_size = _pages_with_space.size();
    {
        std::lock_guard<std::mutex> lk(_entry_mtx);
        hdr.reservoir_cursor = static_cast<uint64_t>(_reservoir_cursor);
    }

    std::ofstream out(meta_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw ANNException("Failed to open snapshot file: " + meta_path, -1,
                           __FUNCSIG__, __FILE__, __LINE__);
    }
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    // Serialize RID map as a sequence of (node_id, RID) pairs.
    {
        for (size_t nid = 0; nid < _max_nodes; ++nid) {
            if (!node_present(static_cast<uint32_t>(nid)) ||
                nid == INVALID_NODE) continue;
            const uint32_t id = static_cast<uint32_t>(nid);
            out.write(reinterpret_cast<const char*>(&id), sizeof(uint32_t));
            out.write(reinterpret_cast<const char*>(&_node_rids[nid]), sizeof(RID));
        }
    }
    std::vector<uint8_t> active_flags(static_cast<size_t>(hdr.active_cap), 0);
    {
        for (size_t nid = 0; nid < _max_nodes && nid < active_flags.size(); ++nid) {
            if (!node_present(static_cast<uint32_t>(nid)) ||
                nid == INVALID_NODE) continue;
            active_flags[nid] =
                _node_states[nid].load(std::memory_order_relaxed) ==
                    NodeState::Active ? 1 : 0;
        }
    }
    out.write(reinterpret_cast<const char*>(active_flags.data()),
              static_cast<std::streamsize>(active_flags.size()));
    std::vector<TagType> tags(static_cast<size_t>(hdr.active_cap), INVALID_TAG);
    {
        for (size_t nid = 0; nid < _max_nodes && nid < tags.size(); ++nid) {
            if (!node_present(static_cast<uint32_t>(nid)) ||
                nid == INVALID_NODE) continue;
            tags[nid] = _node_tags[nid];
        }
    }
    out.write(reinterpret_cast<const char*>(tags.data()),
              static_cast<std::streamsize>(tags.size() * sizeof(TagType)));
    out.write(reinterpret_cast<const char*>(_page_dir.data()),
              static_cast<std::streamsize>(_page_dir.size() * sizeof(PageDir)));
    for (uint32_t pid : _pages_with_space) {
        out.write(reinterpret_cast<const char*>(&pid), sizeof(pid));
    }
    // Entry pool and reservoir (fixed-size arrays).
    {
        std::lock_guard<std::mutex> lk(_entry_mtx);
        out.write(reinterpret_cast<const char*>(_entry_pool.data()),
                  static_cast<std::streamsize>(kEntryPoolSize * sizeof(uint32_t)));
        out.write(reinterpret_cast<const char*>(_node_reservoir.data()),
                  static_cast<std::streamsize>(kReservoirSize * sizeof(uint32_t)));
    }
    // Staged PQ table is redundant once snapshot is written; drop to cut RSS.
    clear_pending_pq_codes();
}

void InPlaceGraphStore::load_snapshot(const std::string& meta_path) {
    struct SnapshotHeader {
        char magic[8];
        uint32_t version;
        uint32_t dim;
        uint32_t aligned_dim;
        uint32_t Mmax;
        uint32_t elem_size;
        uint32_t page_size;
        uint32_t slot_size;
        uint32_t slots_per_page;
        uint32_t _reserved;
        uint32_t max_nodes;
        uint32_t n_chunks;
        uint32_t num_active;
        uint32_t total_pages;
        uint64_t rid_size;
        uint64_t active_cap;
        uint64_t page_dir_size;
        uint64_t pages_with_space_size;
        uint64_t reservoir_cursor;
        uint64_t _reserved2;
    } hdr{};

    std::ifstream in(meta_path, std::ios::binary);
    if (!in) {
        throw ANNException("Failed to open snapshot file: " + meta_path, -1,
                           __FUNCSIG__, __FILE__, __LINE__);
    }
    in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    const bool is_v2 = in && memcmp(hdr.magic, "IPGSNP2", 8) == 0 && hdr.version == 2;
    const bool is_v3 = in && memcmp(hdr.magic, "IPGSNP3", 8) == 0 && hdr.version == 3;
    const bool is_v4 = in && memcmp(hdr.magic, "IPGSNP4", 8) == 0 && hdr.version == 4;
    if (!in || (!is_v2 && !is_v3 && !is_v4)) {
        throw ANNException("Invalid snapshot header (expected IPGSNP4 v4, IPGSNP3 v3, or IPGSNP2 v2): " + meta_path, -1,
                           __FUNCSIG__, __FILE__, __LINE__);
    }
    if (hdr.dim != _dim || hdr.page_size != _page_size || hdr.Mmax != _Mmax ||
        hdr.elem_size != _elem_size || hdr.slot_size != _slot_size ||
        hdr.slots_per_page != _slots_per_page) {
        std::ostringstream oss;
        oss << "Snapshot layout mismatch: " << meta_path
            << " [snapshot vs runtime]"
            << " dim=" << hdr.dim << "/" << _dim
            << " page_size=" << hdr.page_size << "/" << _page_size
            << " Mmax=" << hdr.Mmax << "/" << _Mmax
            << " elem_size=" << hdr.elem_size << "/" << _elem_size
            << " slot_size=" << hdr.slot_size << "/" << _slot_size
            << " slots_per_page=" << hdr.slots_per_page << "/" << _slots_per_page;
        throw ANNException(oss.str(), -1, __FUNCSIG__, __FILE__, __LINE__);
    }
    // Keep runtime PQ mode from current configuration/load path.  We do not
    // auto-enable PQ from snapshot metadata so NoPQ stays zero-overhead.
    // NOTE: _num_active is restored *after* reset_metadata() below, because
    // reset_metadata() zeros it and the materialize_node loop does not
    // increment it back. Setting it here gets silently clobbered.
    _bp->set_total_pages(hdr.total_pages);
    std::vector<std::pair<uint32_t, RID>> rid_entries;
    rid_entries.reserve(static_cast<size_t>(hdr.rid_size));
    for (uint64_t i = 0; i < hdr.rid_size; ++i) {
        uint32_t node_id = 0;
        RID rid{INVALID_PAGE, 0};
        in.read(reinterpret_cast<char*>(&node_id), sizeof(node_id));
        in.read(reinterpret_cast<char*>(&rid), sizeof(rid));
        if (rid.page_id != INVALID_PAGE) {
            rid_entries.emplace_back(node_id, rid);
        }
    }

    std::vector<uint8_t> active_flags(static_cast<size_t>(hdr.active_cap), 0);
    if (!active_flags.empty()) {
        in.read(reinterpret_cast<char*>(active_flags.data()),
                static_cast<std::streamsize>(active_flags.size()));
    }
    std::vector<TagType> tags(static_cast<size_t>(hdr.active_cap), INVALID_TAG);
    if (is_v4 && !tags.empty()) {
        in.read(reinterpret_cast<char*>(tags.data()),
                static_cast<std::streamsize>(tags.size() * sizeof(TagType)));
    } else {
        for (size_t nid = 0; nid < tags.size(); ++nid) {
            tags[nid] = static_cast<TagType>(nid);
        }
    }
    {
        size_t inactive_count = 0;
        uint32_t first_inactive = INVALID_NODE;
        const size_t af_size = active_flags.size();
        for (const auto& kv : rid_entries) {
            const bool active = kv.first < af_size && active_flags[kv.first] != 0;
            if (active) continue;
            if (first_inactive == INVALID_NODE) {
                first_inactive = kv.first;
            }
            ++inactive_count;
        }
        if (inactive_count != 0) {
            std::ostringstream oss;
            oss << "Snapshot contains " << inactive_count
                << " inactive/delete-pending node entries; first node_id="
                << first_inactive
                << ". Loading snapshots with pending deletes is unsupported; "
                << "run maintenance before saving.";
            throw ANNException(oss.str(), -1, __FUNCSIG__, __FILE__, __LINE__);
        }
    }
    diskann::cout << "InPlace: start metadata array reserve: active_cap = " << hdr.active_cap << std::endl;
    reset_metadata(static_cast<size_t>(hdr.active_cap));
    diskann::cout << "InPlace: done metadata array reserve" << std::endl;
    const size_t n_rid = rid_entries.size();
    const size_t af_size = active_flags.size();
    diskann::cout << "InPlace: start of metadata insertion (" << n_rid
                  << " entries, " << omp_get_max_threads() << " threads)"
                  << std::endl;
    auto t_start = std::chrono::steady_clock::now();
    std::atomic<size_t> progress_counter{0};
    const size_t one_percent = std::max<size_t>(1, n_rid / 100);
    auto t_last_pct = t_start;
#pragma omp parallel for schedule(static, 65536)
    for (size_t idx = 0; idx < n_rid; ++idx) {
        const auto& kv = rid_entries[idx];
        materialize_node(kv.first, kv.second);
        uint8_t active = kv.first < af_size ? active_flags[kv.first] : 0;
        _node_rids[kv.first].active.store(active, std::memory_order_relaxed);
        _node_states[kv.first].store(active != 0 ? NodeState::Active
                                                 : NodeState::DeletePending,
                                     std::memory_order_relaxed);
        const TagType tag = kv.first < tags.size()
                                ? tags[kv.first]
                                : static_cast<TagType>(kv.first);
        _node_tags[kv.first] = tag;
        size_t done = progress_counter.fetch_add(1, std::memory_order_relaxed) + 1;
        if (done % one_percent == 0) {
            auto now = std::chrono::steady_clock::now();
            double dt = std::chrono::duration<double>(now - t_last_pct).count();
            t_last_pct = now;
            double mops = (dt > 0) ? (one_percent / dt / 1e6) : 0;
            fprintf(stderr, "\rInPlace: metadata insert %zu%% (%.1f Mop/s)        ",
                    done / one_percent, mops);
        }
    }
    fprintf(stderr, "\n");
    auto t_end = std::chrono::steady_clock::now();
    double total_s = std::chrono::duration<double>(t_end - t_start).count();
    diskann::cout << "InPlace: end of metadata insertion; inserted " << n_rid
                  << " elements in " << total_s << "s" << std::endl;
    // Restore num_active now that reset_metadata-induced zeroing is past.
    _num_active.store(hdr.num_active, std::memory_order_relaxed);
    if (_n_chunks > 0) {
        diskann::cout << "InPlace: PQ codes materialized per-node, freeing flat buffer ("
                      << _pending_pq_code_count << " entries, "
                      << (_pending_pq_code_count * _n_chunks / (1024*1024)) << " MB)"
                      << std::endl;
        clear_pending_pq_codes();
    }
    _page_dir.assign(static_cast<size_t>(hdr.page_dir_size), PageDir{0, 0});
    if (!_page_dir.empty()) {
        in.read(reinterpret_cast<char*>(_page_dir.data()),
                static_cast<std::streamsize>(_page_dir.size() * sizeof(PageDir)));
    }
    _pages_with_space.clear();
    for (uint64_t i = 0; i < hdr.pages_with_space_size; ++i) {
        uint32_t pid = 0;
        in.read(reinterpret_cast<char*>(&pid), sizeof(pid));
        _pages_with_space.insert(pid);
    }
    _alloc_page_rr_cursor = 0;

    {
        std::lock_guard<std::mutex> lk(_entry_mtx);
        if (is_v2) {
            // v2 stored: single entry_point in hdr._reserved, then a variable-length
            // _entry_candidates array (count in hdr.reservoir_cursor, which was
            // entry_candidates_count in v2).  Reconstruct the pool and reservoir.
            _entry_pool.fill(INVALID_NODE);
            _node_reservoir.fill(INVALID_NODE);
            _reservoir_cursor = 0;
            _entry_pool[0] = hdr._reserved;  // was entry_point
            uint64_t cand_count = hdr.reservoir_cursor;  // was entry_candidates_count
            for (uint64_t i = 0; i < cand_count; ++i) {
                uint32_t cand = INVALID_NODE;
                in.read(reinterpret_cast<char*>(&cand), sizeof(cand));
                if (i < kReservoirSize) _node_reservoir[i] = cand;
            }
            _reservoir_cursor = std::min<size_t>(static_cast<size_t>(cand_count), kReservoirSize);
        } else {
            _reservoir_cursor = static_cast<size_t>(hdr.reservoir_cursor);
            in.read(reinterpret_cast<char*>(_entry_pool.data()),
                    static_cast<std::streamsize>(kEntryPoolSize * sizeof(uint32_t)));
            in.read(reinterpret_cast<char*>(_node_reservoir.data()),
                    static_cast<std::streamsize>(kReservoirSize * sizeof(uint32_t)));
        }
    }
    if (is_v2) seed_entry_pool_from_reservoir();
}

size_t InPlaceGraphStore::memory_usage_bytes() const {
    size_t rss = 0;
    std::ifstream f("/proc/self/statm");
    if (f.is_open()) {
        size_t dummy;
        f >> dummy >> rss;
        rss *= sysconf(_SC_PAGESIZE);
    }
    return rss;
}

size_t InPlaceGraphStore::buffer_pool_bytes() const {
    return _bp ? _bp->capacity_bytes() : 0;
}

size_t InPlaceGraphStore::locator_bytes() const {
    return _max_nodes * (sizeof(RID) + sizeof(TagType) +
                         sizeof(std::atomic<NodeState>));
}

size_t InPlaceGraphStore::pq_data_bytes() const {
    if (_n_chunks == 0) return 0;

    const size_t attached =
        _pq_codes == nullptr ? 0 : _max_nodes * static_cast<size_t>(_n_chunks);
    size_t staged = (_pending_pq_codes == nullptr) ? 0 :
                    _pending_pq_code_count * static_cast<size_t>(_n_chunks);
    return attached + staged;
}

template void InPlaceGraphStore::encode_pq<float>(
    uint32_t, const float*, FixedChunkPQTable<float>&);
template void InPlaceGraphStore::encode_pq<uint8_t>(
    uint32_t, const uint8_t*, FixedChunkPQTable<uint8_t>&);
template void InPlaceGraphStore::encode_pq<int8_t>(
    uint32_t, const int8_t*, FixedChunkPQTable<int8_t>&);
template void InPlaceGraphStore::compute_pq_dists_src<float>(
    uint32_t, const unsigned*, float*, uint32_t, uint8_t*,
    FixedChunkPQTable<float>&);
template void InPlaceGraphStore::compute_pq_dists_src<uint8_t>(
    uint32_t, const unsigned*, float*, uint32_t, uint8_t*,
    FixedChunkPQTable<uint8_t>&);
template void InPlaceGraphStore::compute_pq_dists_src<int8_t>(
    uint32_t, const unsigned*, float*, uint32_t, uint8_t*,
    FixedChunkPQTable<int8_t>&);

}
}
