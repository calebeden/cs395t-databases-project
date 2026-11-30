# BufANN fixed-frame mini-page buffer pool

## Human-readable summary

Replace the circular payload allocator with a fixed-size node-frame arena and
CLOCK. Keep one mini-page per physical heap page. A mini-page owns an indexed
slot map; siblings need not occupy adjacent frames. Each node stays contiguous.
Use a hash table from physical page ID to descriptor ID, not a dataset-sized
translation array. Reserve hash buckets before serving requests. Default clean
read admission is 100%. Hits never promote, allocate cache space, or flush pages.

This supersedes the earlier segmented-directory proposal. The heap format,
node IDs, graph algorithms, prefetch interface, and guard-owned copies stay intact.
The initial implementation keeps existing explicit background-flush lifecycle
controls rather than introducing an additional automatic cleaner in the driver.

## Data structures and memory

Allocate one node payload arena at construction, with an eight-byte-aligned stride.
A preallocated stack of frame indices supports constant-time allocation/release.
Preallocate frame ownership metadata, mini-page descriptors, descriptor slot maps,
and a free-descriptor stack. There are as many descriptor slots as node frames,
so sparse residency cannot exhaust descriptors before payload frames.

A slot entry stores its frame index and present/dirty/referenced flags together.
CLOCK uses reverse ownership in the frame metadata to find that entry. A descriptor
stores physical page ID, resident and dirty counts, and intrusive dirty-queue links.
All arrays are fixed after construction. No payload moves for growth or aging.
On the hit path the descriptor ID directly indexes the flattened slot-map array;
reading the descriptor object itself is unnecessary. The dependent loads are hash
bucket/node -> slot entry -> payload, without separately allocated slot objects.
The hash table has average constant-time lookup; it does not promise a hard bound
on collision-chain length. CLOCK bounds eviction work, not OS scheduling or I/O.

For N frames, P slots/page, and aligned node size S, the fixed-storage budget is
N * (S + sizeof(Frame) + sizeof(Descriptor) + P*sizeof(Slot) + 2*sizeof(uint32_t)).
Typical 64-bit builds use 8-byte Frame/Slot and 20-byte Descriptor structures.
Preallocating the sparse-residency worst case sacrifices some payload capacity
when many siblings share a page; report that tradeoff rather than comparing only
nominal frame counts. Small synthetic node slots exaggerate this metadata cost.

The resident budget remains buffer_pool_frames * page_size. It covers payload,
frame metadata, descriptors, slot maps, and both index stacks. Hash buckets/nodes,
fixed mutex/control storage, and transient guard/I/O copies are additional memory;
report/measure these when comparing total memory. Hash buckets are reserved for
the maximum possible live descriptors; insertions therefore do not rehash even if
the heap grows. The standard hash table may allocate a small node when a new
mini-page is created; it never allocates per sibling or per hit. Allocation failure
before publication leaves existing dirty data intact.

## Invariants

- A physical page has zero or one mini-page, owning all of its resident slots.
- A resident slot has exactly one frame; each allocated frame has one owner.
- Dirty deletions are resident entries with present=false until persisted.
- Removing the last resident slot clears the hash entry and recycles the descriptor.
- Cache data and metadata are accessed under the cache mutex; pointers never escape it.
- Guards own copies, so eviction cannot invalidate graph node references.
- Multi-slot commits reserve all required space before publishing any changes.
- Dirty records cannot be discarded on an I/O failure.

## Exact cache-hit steps

1. Existing graph metadata resolves node ID to physical page ID and slot number.
2. The read guard obtains the existing shared page-data latch.
3. Under the cache mutex, hash the physical page ID to find its mini-page.
4. Index the mini-page's slot entry directly; no sibling search is required.
5. Calculate frame_base + frame_id * stride and copy this node into the guard.
6. Mark the slot referenced and update hit statistics. A deletion marker returns absent.
7. Release the cache mutex. The page-data latch stays held for the guard lifetime.

No page I/O lock, disk access, CLOCK scan, sibling copying, or cache-space
allocation occurs on a resident hit. Existing guard-copy allocations remain. Background-error checking uses an atomic
flag on the normal path, taking the flush-state mutex only to propagate a failure.

## Exact cache-miss steps

1. Resolve the RID and perform the same first cache check. Either the page or
   just the requested slot may be missing.
2. Release the cache mutex before taking the page I/O lock; recheck cache state.
   Another thread may have admitted the node while this thread waited. Checking
   before taking the I/O lock keeps hits independent of slow disk operations.
3. Reuse a version-valid prefetched image or read one complete aligned disk page.
4. Overlay dirty cached siblings and occupancy changes on a fresh private image.
   Never mutate a shared prefetched image after publication.
5. Copy the requested slot into the guard and retain the temporary page for
   subsequent sibling reads through that guard.
6. If present and eligible, sample admission (default 1.0 bypasses the RNG).
7. Pop a free frame, or perform a bounded CLOCK scan. If no clean victim is
   available, return the data without admitting it; never flush unrelated dirty
   pages just to admit a read.
8. Reuse the page's mini-page, or create one descriptor and hash entry. Copy only
   the requested node into its frame, publish the slot entry, and mark referenced.

Unrequested siblings are not admitted. Explicit warmup overrides probability,
but not capacity. Transient reads bypass clean admission. Writes are never sampled.
Probability zero still permits existing hits, dirty writes, and forced warmup.
Read admission uses the source node directly; it allocates no temporary record
vector or reservation list. Multi-slot writes use a temporary reservation list.

## CLOCK and admission

Use a single hand over frame metadata. Referenced candidates have their bit
cleared; unreferenced clean candidates are detached and recycled. Dirty and
reserved frames are skipped. Scan at most min(clock_scan_budget, 2*frame_count)
candidates per install operation (default budget 64), sharing that budget across
all new slots in a commit. Exclude the source page during multi-slot write
reservation so existing source slots cannot disappear. Single-slot read admission
may replace a clean sibling and relooks up the descriptor after CLOCK. No physical head can prevent reclaiming another
clean slot. A full referenced cache may require subsequent attempts to finish aging.

On pressure, notify the existing background worker if it is running. The worker
flushes dirty pages when its normal high watermark is crossed or admission signals
pressure. It does not proactively evict hot clean frames to maintain a reserve.
With the worker disabled, all-dirty pressure causes clean-admission bypass and
source-page write-through. This is bounded and correct, though it can cost throughput.

## Writes and writeback

Exclusive page-data guards retain local modifications. Commit acquires the page
I/O lock then the cache mutex, reserves all missing frames, and obtains a descriptor
and hash entry before changing cached payloads. Publish using nonthrowing copies
and metadata updates. Only changed slots are copied; siblings stay untouched.

If reservations fail, merge all existing dirty slots and requested changes into
one aligned disk-page image and write through. After success, refresh still-cached
changed slots and clear persisted dirty flags. Never publish only part of a failed
commit. OS partial-write/crash atomicity is not provided by this buffer pool.

Dirty pages have one intrusive queue entry each, independent of dirty slot count.
Flushing snapshots dirty records under the cache mutex, releases it for read/merge/
write while keeping the page I/O lock, then relooks up the descriptor. Dirty frames
cannot be evicted during the operation; clean siblings may disappear. Successful
writeback clears dirty flags and releases persisted deletion markers. Failure keeps
all dirty records queued. Reference bits set by readers during I/O are preserved.

Budgeted flush visits a bounded initial queue prefix and uses try-lock for busy
I/O stripes; full flush may wait and requires quiescent writers to fully drain.
Never scan/sort the entire cache to select a small dirty-write budget.

## Concurrency and prefetch

Retain striped shared/exclusive data latches, striped I/O mutexes, and one cache
mutex. Normal lock order is data -> I/O -> cache; hits use data -> cache. Never
wait for an I/O lock with the cache mutex held. Cleaner work takes I/O -> cache
and never a data latch. Clean eviction requires only the cache mutex.

Keep batched prefetch's sorted unique stripe locking, 256-request limit, physical
page deduplication, shared images, and logical-version checks. all_slots requests
still obtain a complete page image. Prefetch probes do not admit or reference
nodes. A node evicted between prefetch and demand access is rechecked normally.
Full-page write guards clone shared images before editing. Commits increment the
logical latch version, invalidating old images. Physical slot deletion/reuse and
graph visibility/repair ordering remain unchanged.

## Configuration, statistics, and compatibility

Set read_admission_probability=1.0 in pool, public API, graph-store defaults,
builder/driver parsing, and help. Forward benchmark admission and CLOCK settings through
BUFANN_READ_ADMISSION_PROBABILITY and BUFANN_CLOCK_SCAN_BUDGET in common.sh;
explicit driver flags take precedence over wrapper defaults.
Keep second_chance_ratio accepted for source/CLI compatibility but explicitly
mark it ignored; no second-chance region exists. Preserve existing flush start/
stop methods, timing, watermark defaults, and explicit flush-before-snapshot.

Keep old promotion/growth counters at zero. Admissions count node slots, evictions
count slot frames, and dirty_pages counts physical-page groups. Add CLOCK candidate
and capacity-bypass counters. dirty_ratio measures dirty payload-frame bytes over
payload capacity. Snapshot allocated_bytes reports occupied frame strides, while
reserved payload capacity, frame count, fixed resident metadata bytes, and hash
bucket count are reported separately by Snapshot. Hash node/bucket allocation
overhead and fixed latch storage require allocator/RSS measurement; they are not
included in allocated_bytes. Old dirty-eviction expectations
must be replaced with write-through/flush and clean-eviction assertions.

## Platform scope

The new allocator uses standard C++ storage and synchronization, without mmap,
hole punching, OS-specific aligned allocation, or new platform dependencies.
Preserve existing I/O backends and Windows branches. This checkout's standalone
POSIX I/O tests can run on macOS; production Linux AIO and Windows-specific builds
must be validated on their actual platforms. Do not claim cross-platform full-build
support solely from compiling the portable allocator on macOS.

## Implementation and validation

Replace packed MiniPage and circular arena usage inside MiniPageBufferPool; keep
the old standalone circular allocator as a reference, not the production cache.
Update defaults, stats, build sources, wrapper forwarding, and implementation docs.

Use fast memory-backed tests for grouping, sibling admission without relocation,
CLOCK bounds, dirty merges, failed commits, deletion/reuse, stale prefetch, tiny
budgets, invalid configuration, and concurrent readers/writers/flushers. Preserve
randomized reference-model and POSIX tests. Run sanitizers where supported.

Compare original and fixed-frame caches at equal admission probabilities and
measured total memory, with sparse/dense sibling residency and thread/cache-size
sweeps. Measure hit cost, copy bytes, physical reads, throughput, and tail latency.
Separate hash lookup improvements from allocator improvements. Do not claim measured
QPS improvement without real ANN workloads; the new design removes growth/promotion
copies by construction but may trade sibling locality for independent reclamation.

## Implementation results on this machine

Implemented and validated on macOS/arm64 with Apple Clang 21. The standalone
suite has 16 passing groups, including a 20,000-operation reference-model test,
concurrent update/eviction/flush, failed multi-slot commit, last-slot deletion,
and a blocked-writeback test proving that resident hits do not wait on page I/O.
The full suite also passes AddressSanitizer + UndefinedBehaviorSanitizer and,
separately, ThreadSanitizer. Shell syntax and diff whitespace checks pass.
CMake is not installed on this host; the complete ANN binaries and Windows build
were not built or exercised here. Existing platform-specific storage code was
preserved; the new allocation and replacement logic uses portable C++.

The repeatable `tests/mini_pages/run_benchmark.sh` compares the same public cache
interface against another checkout using `BUFANN_SOURCE_DIR`. The baseline here
was commit `ad231d13ed741c5a036851e7438d1864b31205ed`. Each workload executes one
million reads, with 392-byte slots, 10 slots/page, 1 MiB nominal budget, and
admission probability 1.0 in both versions. The heap is simulated by memory copies;
there is no real storage latency. Three alternating runs produced these median
CPU wall times (smaller is better):

| Workload | Circular, ns/access | Fixed frames, ns/access |
| --- | ---: | ---: |
| Resident hits | 90.7 | 75.6 |
| Uniform churn | 411.1 | 281.7 |
| 90% hot-set requests | 125.4 | 85.8 |

These are cache microbenchmarks, not ANN QPS claims or equal-RSS comparisons.
In the skewed workload, the circular cache had 900,770 hits versus 885,691 for
fixed frames, out of one million requests. Fixed frames incurred 114,309 misses
versus 99,230: lower CPU overhead can be offset by additional real disk reads.
The final resident node counts also differed (2,087 circular versus 2,064 fixed
in this workload). Windows query experiments must measure throughput, tail
latency, hit rate, physical I/O, and actual memory together before concluding
that the new backend is faster for the target dataset.
