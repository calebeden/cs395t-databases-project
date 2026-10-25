#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <set>

namespace diskann { namespace inplace {

// A variable-size FIFO arena. All addresses are logical (monotonically
// increasing); modulo capacity maps them onto the allocated memory. The caller
// serializes access and flushes an owner before releasing a live head block.
class CircularMiniPageArena {
 public:
    static constexpr uint64_t invalid_address = UINT64_MAX;
    static constexpr uint32_t no_owner = UINT32_MAX;
    static constexpr size_t alignment = 64;

    CircularMiniPageArena(size_t capacity, double second_chance_ratio);
    ~CircularMiniPageArena();
    CircularMiniPageArena(const CircularMiniPageArena&) = delete;
    CircularMiniPageArena& operator=(const CircularMiniPageArena&) = delete;

    uint64_t allocate(size_t bytes, uint32_t owner, bool tail_only = false);
    void release(uint64_t address);
    char* data(uint64_t address) const;
    size_t allocation_size(uint64_t address) const;
    bool second_chance(uint64_t address) const;
    uint32_t head_owner();
    size_t capacity() const { return _capacity; }
    size_t live_bytes() const { return _live_bytes; }
    uint64_t head() const { return _head; }
    uint64_t tail() const { return _tail; }

 private:
    struct alignas(alignment) Block {
        uint64_t address;
        size_t span;             // includes this header
        uint32_t owner;
        bool live;
    };
    static_assert(sizeof(Block) == alignment, "arena header occupies one cache line");
    Block& block(uint64_t address) const;
    void trim_head();
    void remove_free(const Block& block);
    static size_t align(size_t bytes);

    char* _memory = nullptr;
    size_t _capacity;
    size_t _second_chance_distance;
    size_t _live_bytes = 0;
    uint64_t _head = 0;
    uint64_t _tail = 0;
    std::map<size_t, std::set<uint64_t>> _free;
};

}} // namespace diskann::inplace
