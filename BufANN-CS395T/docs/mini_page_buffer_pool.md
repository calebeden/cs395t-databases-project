# Fixed-frame mini-page buffer pool

The implementation follows [DESIGN_SPEC.md](../../DESIGN_SPEC.md), which includes
the full cache-hit/miss sequence, memory accounting, synchronization, and writeback.

One hash entry identifies the mini-page for a physical heap page. Its directly
indexed slot map locates fixed node frames in a preallocated payload arena.
Siblings share a descriptor but need not occupy adjacent frames. CLOCK reclaims
individual clean frames with a bounded scan. Hits set a reference bit and copy
only the requested node into the existing guard; growth and aging never relocate
surviving nodes. The circular allocator remains as reference code and a standalone
regression test, but is no longer linked into the production cache.

Clean read admission defaults to 100%. Configure it with
`--read_admission_probability` (0 through 1); explicit warmup overrides sampling.
`--clock_scan_budget` defaults to 64 candidates per admission/commit. The legacy
`--second_chance_ratio` option is accepted but ignored. Benchmark wrappers accept
`BUFANN_READ_ADMISSION_PROBABILITY` and `BUFANN_CLOCK_SCAN_BUDGET`; explicit command
line options take precedence.

Dirty slots are grouped by physical page for read/merge/write. A read with no
available clean victim bypasses caching without forcing a write. A commit with
insufficient frame space writes its source page through, preserving dirty siblings.
Failed I/O leaves existing dirty cache records intact. Existing explicit background
flush controls remain; the worker also responds to admission pressure when enabled.

`buffer_pool_frames * page_size` budgets the fixed payload and metadata arrays.
Hash allocations, fixed control/latch storage, and temporary guard/I/O buffers are
additional. `Snapshot` reports payload capacity/occupancy, fixed metadata bytes,
frame capacity, mini-page count, and hash bucket count. Measure total resident
memory when comparing allocators. Legacy growth/promotion counters stay zero;
`clock_candidates` and `frame_capacity_bypasses` identify eviction work and pressure.

Run the dependency-free tests from the repository root:

```sh
bash BufANN-CS395T/tests/mini_pages/run_tests.sh
SANITIZE=address,undefined bash BufANN-CS395T/tests/mini_pages/run_tests.sh
SANITIZE=thread bash BufANN-CS395T/tests/mini_pages/run_tests.sh
```

The allocator uses standard C++ without new OS dependencies. Existing storage
backends and platform branches remain intact. Standalone tests exercise the POSIX
adapter on macOS; they do not establish full Windows/Linux ANN build compatibility
or an ANN throughput improvement. Compare real query traces at equal admission
probabilities and measured memory budgets on the experiment machine.

A storage-free microbenchmark is also available:

```sh
bash BufANN-CS395T/tests/mini_pages/run_benchmark.sh
BUFANN_SOURCE_DIR=/path/to/baseline/BufANN-CS395T \
  bash BufANN-CS395T/tests/mini_pages/run_benchmark.sh
```

It compiles the same harness against either checkout, with a 1 MiB nominal cache,
392-byte slots, 100% admission, and one million accesses per workload. The backing
file is simulated with a memory copy; results isolate CPU/cache-policy costs and
exclude SSD latency, ANN traversal/PQ work, and query concurrency. Repeated runs
and real workload tests are necessary. Equal nominal budgets are not equal RSS.
