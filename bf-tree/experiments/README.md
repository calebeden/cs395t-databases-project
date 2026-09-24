# Local Bf-Tree cache experiments

This lab compares **record caching with adaptive mini-pages** against **full-page
read caching**, using the same generated dataset, exact read trace and leaf-cache
memory budget. Rust runs the tree; Python generates inputs, launches experiments,
analyzes the results and saves plots. No dataset download or database server is needed.

## Start here

Run these commands from the `bf-tree` directory, not the outer project directory:

```sh
python3 -m venv experiments/.venv
source experiments/.venv/bin/activate
python -m pip install -r experiments/requirements.txt
python experiments/cache_lab.py run --preset quick --output experiments/results/first-run
```

You need Python 3.11+ and a current stable Rust toolchain. If Rust is not installed,
use the official installer at <https://rustup.rs>, then restart your terminal.
On this workspace, Rust was installed in `.local-tools/`; the Python runner detects
that installation automatically without changing your shell configuration. On
macOS, Rust also requires the Xcode command-line tools (`xcode-select --install`
if the linker reports they are missing).

The first run downloads Rust dependencies and compiles a release executable.
Later runs reuse the build. The quick preset runs 24 processes: two policies ×
three workloads × two cache sizes × two repetitions. Each process loads 20,000
records, resets the leaf cache, warms it with 10,000 reads, then measures 30,000
reads. The payload is about 2 MiB against 64 and 256 KiB cache budgets. Runtime
depends on the machine; this is a functionality/initial exploration preset,
not enough evidence for a publication-quality performance claim.

An output directory must be new. Use a new name on the next run, or omit
`--output` to create a timestamped directory. Existing experiments are not overwritten.

For a more substantial run:

```sh
python experiments/cache_lab.py run --preset standard --output experiments/results/standard
```

This uses 200,000 records, 100,000 warmup reads, 200,000 measured reads, cache
budgets of 256/1024/4096 KiB, and three repetitions. To customize:

```sh
python experiments/cache_lab.py run --preset standard \
  --records 500000 --operations 1000000 --warmup 250000 \
  --cache-kib 256 1024 4096 --trials 5 --sample-every 100 \
  --workloads scattered_hot uniform --output experiments/results/larger
```

Use `--backend memory` for an entirely RAM-backed experiment. The default `std`
backend works on macOS and Linux and uses a separate file for each trial. On
Linux, `--backend direct` uses the repo's direct-I/O implementation. Avoid
running unrelated intensive programs while collecting measurements.

## What gets created and recorded?

```text
results/first-run/
  manifest.json               settings, environment, source revision, binary hash
  Cargo.lock                  exact Rust dependency resolution used for this run
  inputs/dataset.bin          identical generated data used by every trial
  inputs/scattered_hot.bin    shared warmup + measured read IDs
  inputs/clustered_hot.bin
  inputs/uniform.bin
  scattered_hot-64k-t0-mini/
    spec.json                 standalone Rust-driver input
    result.json               timings, latency samples, counters and buffer stats
    timeseries.jsonl          per-batch throughput and counter deltas
    stderr.log                load/measurement progress and any Rust failure
  ...                         one directory per policy/cache/workload/repetition
  trials.csv                  one row per completed trial
  summary.csv                 medians and min/max throughput across repetitions
  paired.csv                  per-trial mini/full throughput ratios
  overview.png / overview.svg
  detail.png / detail.svg
  REPORT.md                   readable comparison table and figures
```

The disposable `tree.db` file is removed after each successful process unless
you specify `--keep-storage`. This file alone is **not a reopenable database**;
the tree's inner nodes and mapping state also live in memory. The experiment
reconstructs a fresh tree from `dataset.bin` every time. Use Bf-Tree's separate
snapshot/recovery APIs if you need to preserve/reopen an index.

Every warmup and measured read verifies the entire value against the dataset.
The Rust process fails on a missing or incorrect value. Full-page mode also
asserts that it never reads or creates a mini-page during warmup or measurement.
Both policies' result files carry the same dataset and trace SHA-256 hashes.

## How the two experiments differ

| Setting | Mini policy | Full policy |
|---|---|---|
| `Config::read_record_cache` | `true` | `false` |
| Read promotion probability | 100% by default | 100% by default |
| Leaf page size | 4096 bytes | 4096 bytes |
| Leaf-cache capacity | Selected budget | Same budget |
| Copy-on-access ratio | Repo default, 0.1 | Same |
| Threads | 1 | 1 |
| Timed operations | Point reads | Same point reads |

The full policy caches complete leaf pages through the existing
`upgrade_to_full_page` path. The mini policy retains Bf-Tree's normal adaptive
behavior: mini-pages can grow and eventually become full cached pages. It is
not artificially restricted to tiny pages.

The only added tree helper, `BfTree::clear_cache_for_experiment(&mut self)`, drains
the cache using the existing eviction/merge path, then flushes the backing file.
It is available only with the `cache-experiments` Cargo feature. It ensures that
mini-pages left by data loading cannot contaminate the full-page experiment.
It requires exclusive access and rejects snapshot and cache-only trees.

**Scope:** this isolates read-cache granularity. `read_record_cache(false)` does
not disable mini-page *write buffering*. Data loading uses the same normal
insertion machinery in both modes and is excluded from measured throughput.
There are no measured updates, deletes or scans. Do not describe this as a full
comparison of Bf-Tree against a conventional B+tree or as a write benchmark.

Promotion defaults to 100% here to isolate granularity and remove stochastic
admission as a source of variation. The repo's release default is 30%; test that
with `--promotion-percent 30`. Its internal admission random generator is not
seeded by this runner, so those decisions will vary despite identical inputs.

## Workloads and dataset

Keys are dense, ordered, 8-byte big-endian integers. Values are 96 bytes by
default and contain a repeated key pattern, making data validation cheap. Data
is inserted in key order in every process. Fixed-width binary records are used
to keep input parsing out of the timed section. This is a synthetic index
workload, not a model of a particular application's data distribution.

- `scattered_hot`: 90% of reads select from a seeded, random 1% of keys spread
  through the key space. This tests whether mini-pages retain hot records from
  many leaves within the same memory budget.
- `clustered_hot`: the same hot fraction/probability, but hot keys occupy one
  contiguous key range. Fetching a whole page is more useful when neighboring
  records are also accessed.
- `uniform`: each key is equally likely. This is a control with weaker reuse.

The remaining 10% of reads sample the entire dataset, including hot keys.
Thus the effective hot-key probability is approximately 90.1%. Change
`--hot-fraction`, `--hot-probability`, or `--seed` to explore other scenarios.
The warmup is a prefix of the saved trace; all modes replay the same suffix for
measurement. Repetitions replay the same inputs and alternate mini/full order.

## Analyze with Python

From a Python session started in `bf-tree/`:

```python
from experiments.cache_lab import (
    Experiment, run, load_results, summarize, paired_comparison, plot_results,
)

output = run(Experiment(
    records=100_000,
    operations=200_000,
    warmup=100_000,
    cache_kib=(128, 512, 2048),
    workloads=("scattered_hot", "uniform"),
    trials=3,
), "experiments/results/my-study")

df = load_results(output)
print(summarize(df))
print(paired_comparison(df)[["workload", "cache_kib", "trial", "mini_over_full"]])
plot_results(output)
```

For existing results:

```sh
python experiments/cache_lab.py plot experiments/results/first-run
```

`mini_over_full > 1` means mini-pages had higher measured throughput. Start with
`overview.png`: throughput, sampled p99 latency, cache hit rate and base-page
reads per operation, each against cache capacity. Throughput whiskers show
min/max trials, **not confidence intervals**. The detail figure shows latency
CDFs and batch throughput for the first trial at the smallest budget.

Useful raw counters in `result.json -> metrics -> counters`:

| Counter | Meaning |
|---|---|
| `MiniPageRead`, `MiniPageReadMiss` | Mini-page probes and fallbacks to the base page |
| `FullPageRead` | Full cached-page probes |
| `BasePageRead` | Lookups answered from the backing base page |
| `IOReadRequest`, `IOWriteRequest` | VFS read/write calls, not physical SSD operations |
| `ReadPromotionOk`, `ReadPromotionFailed` | Record-admission outcomes (mini policy) |
| `MoveMiniPageToTail`, `MoveFullPageToTail` | Copy-on-access activity |
| `EvictFromCircularBuffer` | Buffer eviction calls |

Cache hit rate is `(MiniPageRead - MiniPageReadMiss + FullPageRead)` divided by
that quantity plus `BasePageRead`. This is an **internal read-attempt** statistic;
retries can cause more than one attempt per user read. Raw I/O counts can include
cache-maintenance reads as well. `MemoryVfs` does not emit I/O request counters,
so analysis reports those values as missing for memory-backend runs.

`metrics.histograms.hit_mini_page` records accessed allocation sizes (including
full pages); `evict_node_size` records evicted sizes. `initial_buffer`,
`warm_buffer`, and `final_buffer` include allocator diagnostics. Their `size_cnt`
counts all allocations, including tombstones/free space, so it is not a live
record-count or live-cache-occupancy histogram.

## Measurement limits

- The budget covers Bf-Tree's circular leaf buffer, not total process RSS. Inner
  nodes, input data, the trace and temporary buffers use additional memory.
- On macOS/default `std`, the OS page cache remains enabled and may hold the
  entire backing file. Loading warms it. Results characterize this local
  configuration, not cold-SSD latency. Direct I/O on Linux is a separate study.
- Throughput times only read batches, including value verification, loop and
  sampling overhead. Input generation, loading, cache reset, warmup, JSON
  serialization and process teardown are excluded. `measurement_wall_seconds`
  additionally includes between-batch recording. Metrics instrumentation is
  enabled identically for both modes.
- Latency samples time only `tree.read`, before checking the returned bytes.
  Quick mode samples every 10th operation; standard mode every 100th. Increase
  operation count or use `--sample-every 1` for a stronger tail-latency estimate.
- Warmup length is explicit; the runner does not claim automatic steady-state
  detection. Inspect batch plots and repeat with longer warmup if necessary.
- WAL and snapshots are disabled. This does not measure durable transactions,
  concurrency scaling, write amplification, or crash recovery.

## Reproduce/debug one process

```sh
python experiments/cache_lab.py build
target/release/examples/cache_experiment path/to/spec.json
```

The spec's `storage` and `timeseries` paths must not exist; copy the spec and use
new paths for a rerun. JSON results go to stdout and progress goes to stderr.
`--no-plots` allows running without pandas/matplotlib and plotting later.

Validation commands (with Rust on PATH; the Python runner also auto-detects local Rust):

```sh
cargo test --release --features cache-experiments,metrics-rt cache_experiment
experiments/.venv/bin/python -m unittest discover -s experiments -p 'test_*.py'
```

The Rust regression test exercises inserts, updates, deletes, eviction and
repeated cache resets, verifies preserved values, and checks full-page read
caching under a constrained buffer. Python tests check deterministic input
generation and reject comparisons using different traces.
