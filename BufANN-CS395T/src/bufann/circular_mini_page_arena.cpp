#include "bufann/circular_mini_page_arena.h"

#include <cmath>
#include <cstdlib>
#include <limits>
#include <new>
#include <stdexcept>

namespace diskann { namespace inplace {

size_t CircularMiniPageArena::align(size_t bytes) {
    if (bytes > std::numeric_limits<size_t>::max() - alignment)
        throw std::overflow_error("mini-page allocation size overflow");
    return (bytes + alignment - 1) / alignment * alignment;
}

CircularMiniPageArena::CircularMiniPageArena(size_t capacity, double ratio)
    : _capacity(capacity / alignment * alignment),
      _second_chance_distance(0) {
    if (_capacity < 4 * alignment || !std::isfinite(ratio) || ratio <= 0 || ratio >= 1)
        throw std::invalid_argument("invalid circular arena capacity or second-chance ratio");
    _second_chance_distance = static_cast<size_t>(_capacity * (1.0 - ratio));
    void* memory = nullptr;
    if (posix_memalign(&memory, alignment, _capacity) != 0) throw std::bad_alloc();
    _memory = static_cast<char*>(memory);
}

CircularMiniPageArena::~CircularMiniPageArena() { std::free(_memory); }

CircularMiniPageArena::Block& CircularMiniPageArena::block(uint64_t address) const {
    return *reinterpret_cast<Block*>(_memory + address % _capacity);
}

void CircularMiniPageArena::remove_free(const Block& b) {
    auto it = _free.find(b.span);
    if (it == _free.end()) return;
    it->second.erase(b.address);
    if (it->second.empty()) _free.erase(it);
}

void CircularMiniPageArena::trim_head() {
    while (_head < _tail) {
        auto& b = block(_head);
        if (b.live) break;
        remove_free(b);
        _head += b.span;
    }
}

uint64_t CircularMiniPageArena::allocate(size_t bytes, uint32_t owner, bool tail_only) {
    const size_t span = align(bytes) + sizeof(Block);
    if (span > _capacity || owner == no_owner) return invalid_address;
    trim_head();

    if (!tail_only) {
        auto it = _free.find(span);
        while (it != _free.end() && !it->second.empty()) {
            const uint64_t address = *it->second.begin();
            it->second.erase(it->second.begin());
            if (second_chance(address)) continue; // let the head reclaim this hole
            if (it->second.empty()) _free.erase(it);
            auto& b = block(address);
            b.live = true;
            b.owner = owner;
            _live_bytes += b.span;
            return address;
        }
        if (it != _free.end() && it->second.empty()) _free.erase(it);
    }

    size_t physical_remaining = _capacity - _tail % _capacity;
    size_t padding = physical_remaining < span ? physical_remaining : 0;
    // An empty ring may advance over its end without consuming capacity.
    if (_head == _tail && padding) {
        _head += padding;
        _tail += padding;
        padding = 0;
    }
    if (_capacity - (_tail - _head) < span + padding) return invalid_address;
    if (padding) {
        new (_memory + _tail % _capacity) Block{_tail, padding, no_owner, false};
        _tail += padding;
    }
    const uint64_t address = _tail;
    new (_memory + address % _capacity) Block{address, span, owner, true};
    _tail += span;
    _live_bytes += span;
    return address;
}

void CircularMiniPageArena::release(uint64_t address) {
    auto& b = block(address);
    if (address < _head || address >= _tail || b.address != address || !b.live)
        throw std::logic_error("invalid mini-page arena release");
    b.live = false;
    b.owner = no_owner;
    _live_bytes -= b.span;
    if (!second_chance(address)) _free[b.span].insert(address);
    trim_head();
}

char* CircularMiniPageArena::data(uint64_t address) const {
    return reinterpret_cast<char*>(&block(address)) + sizeof(Block);
}

size_t CircularMiniPageArena::allocation_size(uint64_t address) const {
    return block(address).span - sizeof(Block);
}

bool CircularMiniPageArena::second_chance(uint64_t address) const {
    return _tail - address >= _second_chance_distance;
}

uint32_t CircularMiniPageArena::head_owner() {
    trim_head();
    return _head == _tail ? no_owner : block(_head).owner;
}

}} // namespace diskann::inplace
