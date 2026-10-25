# Mini-page buffer pool

## Design agreed before implementation

The reference is Bf-Tree sections 3–5
([paper](https://badrish.net/papers/bftree-vldb2024.pdf)), together with
`../bf-tree/src/circular_buffer/mod.rs`, `mini_page_op.rs`, and `tree.rs`.
Heap files and node IDs keep their existing format. Cache granularity changes
from a complete heap page to complete node slots. Slot bytes include the node
header, vector, and reserved neighbor-ID array; the cache does not interpret
the vector type.

One mini-page belongs to one heap page. It packs the selected slot numbers and
their bytes, with per-record presence, dirty, and reference flags. Multiple
cached slots from that heap page share the same mini-page. Read admission is
configurable (default 20%); updates always take effect, independently of read
admission. Missing slots still require an aligned whole-page disk read.

The cache arena is a fixed byte budget, retaining the existing
`buffer_pool_frames * page_size` configuration. Variable-sized allocations
append at a logical tail and wrap around the arena. Freed allocations can be
reused through size-class free lists. The oldest 10% of the address window is
the second-chance region, not a separate cache: accessing a mini-page there
copies its referenced records to the tail and clears their reference bits.
Cold clean records are discarded; cold dirty records trigger a page merge
before removal. Untouched mini-pages are evicted at the head. Growth uses the
same allocate/copy/free mechanism.

## Components and concurrency

- `HeapPageIO` owns aligned page reads, writes, and heap growth. Its POSIX
  implementation checks I/O errors; the Linux subclass preserves batched AIO.
- `CircularMiniPageArena` owns allocation, wraparound, holes, and the
  second-chance address calculation. It has no graph or I/O dependencies.
- `MiniPageBufferPool` owns the page-to-mini-page directory, admission,
  growth, promotion, merge/writeback, statistics, and flush scheduling.
- Scoped read/write access objects own copies of the requested records.
  BufANN's existing node references point into those copies and remain valid
  for the guard's lifetime, even if the arena relocates the mini-page.

Page access uses bounded striped read/write latches. Updates commit before
releasing the exclusive latch. Separate striped I/O locks serialize merges
for a backing page. The arena/directory mutex is never held across disk I/O.
Eviction only *tries* another page's I/O lock, avoiding cycles when an
allocation already holds a lock for its own page. If admission cannot make
space, clean reads bypass admission; writes merge through to disk. This keeps
the arena bounded even under contention or very small cache budgets.

Full-page scratch buffers are temporary and are used for misses, maintenance
scans, and merges. Batch prefetches are shared by requests for the same page
and validated against page-latch generations before use. They are not a
second persistent page cache. A failed write must leave dirty cache records
intact and report the error.

Logical insert visibility and the existing tombstone/repair/reclamation
sequence remain graph-level responsibilities. Reclaimed slots must invalidate
cached records; reusing a slot must never expose its previous node.

## Implementation and validation sequence

1. Implement and exercise the standalone circular allocator and heap I/O.
2. Implement mini-page admission, grouping, promotion/shrink, eviction, and
   merge/writeback with deterministic memory-backed I/O tests.
3. Replace BufANN's pool and guard internals, update allocation/reclamation
   paths, and preserve batch I/O, warmup, statistics, and configuration.
4. Test admission boundaries and the 20% default, multiple vector slot sizes,
   dirty merge preservation, wraparound/free-list reuse, cold-record removal,
   failure handling, slot deletion/reuse, and concurrent accesses.
5. Build the available targets and review the final diff. The current host is
   macOS/arm64; the full ANN build additionally requires Linux, OpenMP, MKL,
   and libaio. Keep the core tests independent of those dependencies.
