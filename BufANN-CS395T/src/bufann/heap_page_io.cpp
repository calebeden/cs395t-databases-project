#include "bufann/mini_page_buffer_pool.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <sys/stat.h>
#include <unistd.h>

namespace diskann { namespace inplace {

bool HeapPageLayout::occupied(const char* page, uint16_t slot) const {
    return (static_cast<uint8_t>(page[8 + slot / 8]) & (1u << (slot % 8))) != 0;
}
void HeapPageLayout::set_occupied(char* page, uint16_t slot, bool present) const {
    auto& byte = reinterpret_cast<uint8_t*>(page)[8 + slot / 8];
    const uint8_t bit = static_cast<uint8_t>(1u << (slot % 8));
    byte = present ? static_cast<uint8_t>(byte | bit) : static_cast<uint8_t>(byte & ~bit);
    std::memcpy(page, &slots_per_page, sizeof(slots_per_page));
}
void HeapPageLayout::validate() const {
    if (!page_size || page_size % 4096 || !slot_size || !slots_per_page ||
        slots_per_page == MiniPageBufferPool::all_slots ||
        slot_offset(slots_per_page) > page_size)
        throw std::invalid_argument("invalid heap page/slot layout");
}
AlignedHeapPage::AlignedHeapPage(size_t size) {
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 4096, size) != 0) throw std::bad_alloc();
    _data = static_cast<char*>(ptr);
    std::memset(_data, 0, size);
}
AlignedHeapPage::~AlignedHeapPage() { std::free(_data); }

void HeapPageIO::read_batch(const std::vector<HeapReadRequest>& requests) {
    for (const auto& request : requests) read(request.page_id, request.destination);
}

PosixHeapPageIO::PosixHeapPageIO(const std::string& path, uint32_t page_size,
                               bool truncate, bool direct_io) : _page_size(page_size) {
    if (!page_size || page_size % 4096)
        throw std::invalid_argument("heap page size must be a multiple of 4096");
    int flags = O_RDWR | O_CREAT;
    if (truncate) flags |= O_TRUNC;
#ifdef __linux__
    if (direct_io) flags |= O_DIRECT;
#else
    (void)direct_io;
#endif
    _fd = ::open(path.c_str(), flags, 0644);
    if (_fd < 0) throw std::system_error(errno, std::generic_category(), "open heap " + path);
    struct stat st{};
    if (::fstat(_fd, &st) != 0 || st.st_size < 0 ||
        static_cast<uint64_t>(st.st_size) % page_size ||
        static_cast<uint64_t>(st.st_size) / page_size > UINT32_MAX) {
        ::close(_fd);
        _fd = -1;
        throw std::runtime_error("invalid heap file size: " + path);
    }
    _total_pages.store(static_cast<uint32_t>(st.st_size / page_size));
}
PosixHeapPageIO::~PosixHeapPageIO() { if (_fd >= 0) ::close(_fd); }

void PosixHeapPageIO::read(uint32_t page, char* out) {
    if (page >= total_pages()) throw std::out_of_range("heap read outside file");
    ssize_t n;
    do { n = ::pread(_fd, out, _page_size, static_cast<off_t>(page) * _page_size); }
    while (n < 0 && errno == EINTR);
    if (n < 0) throw std::system_error(errno, std::generic_category(), "heap pread");
    if (static_cast<size_t>(n) != _page_size) throw std::runtime_error("short heap read");
}
void PosixHeapPageIO::write(uint32_t page, const char* data) {
    if (page >= total_pages()) throw std::out_of_range("heap write outside file");
    ssize_t n;
    do { n = ::pwrite(_fd, data, _page_size, static_cast<off_t>(page) * _page_size); }
    while (n < 0 && errno == EINTR);
    if (n < 0) throw std::system_error(errno, std::generic_category(), "heap pwrite");
    if (static_cast<size_t>(n) != _page_size) throw std::runtime_error("short heap write");
}
uint32_t PosixHeapPageIO::grow(uint32_t count) {
    std::lock_guard<std::mutex> lock(_grow_mutex);
    const uint32_t base = total_pages();
    const uint64_t next = static_cast<uint64_t>(base) + count;
    if (next > UINT32_MAX ||
        next > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) / _page_size)
        throw std::overflow_error("heap size limit exceeded");
    if (::ftruncate(_fd, static_cast<off_t>(next * _page_size)) != 0)
        throw std::system_error(errno, std::generic_category(), "grow heap");
    _total_pages.store(static_cast<uint32_t>(next));
    return base;
}
void PosixHeapPageIO::set_total_pages(uint32_t count) {
    if (count > total_pages()) throw std::out_of_range("snapshot exceeds heap size");
    _total_pages.store(count);
}

}} // namespace diskann::inplace
