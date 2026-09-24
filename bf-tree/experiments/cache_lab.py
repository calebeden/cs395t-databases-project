"""Reproducible Bf-Tree read-cache experiments. See README.md for the methodology.

Python API:
    run(Experiment(...), "results/my-run")
    df = load_results("results/my-run")
    summary = summarize(df)
    plot_results("results/my-run")
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import struct
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
WORKLOADS = ("scattered_hot", "clustered_hot", "uniform")


@dataclass(frozen=True)
class Experiment:
    records: int = 200_000
    value_bytes: int = 96
    operations: int = 200_000
    warmup: int = 100_000
    cache_kib: tuple[int, ...] = (256, 1024, 4096)
    workloads: tuple[str, ...] = WORKLOADS
    trials: int = 3
    seed: int = 395
    hot_fraction: float = 0.01
    hot_probability: float = 0.9
    promotion_percent: int = 100
    backend: str = "std"
    batch_ops: int = 10_000
    sample_every: int = 100
    keep_storage: bool = False
    timeout_seconds: int = 600

    def validate(self):
        if self.records < 1000 or not 8 <= self.value_bytes <= 1024:
            raise ValueError("records must be >=1000; value_bytes must be 8..1024")
        if min(self.operations, self.trials, self.batch_ops, self.sample_every, self.timeout_seconds) < 1 or self.warmup < 0:
            raise ValueError("counts must be positive (warmup may be zero)")
        if not self.cache_kib or any(k < 64 or k & (k - 1) for k in self.cache_kib):
            raise ValueError("cache_kib must contain powers of two >=64")
        if len(set(self.cache_kib)) != len(self.cache_kib):
            raise ValueError("cache_kib must not contain duplicates")
        if not self.workloads or any(w not in WORKLOADS for w in self.workloads) or len(set(self.workloads)) != len(self.workloads):
            raise ValueError(f"choose unique workloads from {WORKLOADS}")
        if not 0 < self.hot_fraction < 1 or not 0 <= self.hot_probability <= 1:
            raise ValueError("hot_fraction must be (0,1); hot_probability must be [0,1]")
        if not 0 <= self.promotion_percent <= 100:
            raise ValueError("promotion_percent must be 0..100")
        if self.backend not in ("std", "memory", "direct"):
            raise ValueError("backend must be std, memory, or direct")
        if self.backend == "direct" and platform.system() != "Linux":
            raise ValueError("direct I/O is available only on Linux; use std on macOS")


def _json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def _sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def generate_dataset(path, records=200_000, value_bytes=96):
    """Write dense 8-byte big-endian keys and deterministic fixed-width values.

    No external dataset is needed. Returns metadata including a content hash.
    Existing files are never overwritten.
    """
    if records < 1000 or not 8 <= value_bytes <= 1024:
        raise ValueError("records must be >=1000 and value_bytes must be 8..1024")
    path = Path(path)
    with path.open("xb") as stream:
        stream.write(struct.pack(">8sQQ", b"BFDATA01", records, value_bytes))
        for key_id in range(records):
            key = struct.pack(">Q", key_id)
            stream.write(key)
            stream.write((key * math.ceil(value_bytes / 8))[:value_bytes])
    return {"path": str(path.resolve()), "records": records, "value_bytes": value_bytes, "sha256": _sha256(path)}


def generate_trace(path, *, records, operations, workload, seed=395,
                   hot_fraction=0.01, hot_probability=0.9):
    """Write reusable read IDs; the exact file is replayed by both cache modes.

    Hot keys are scattered across the key space or occupy one contiguous range.
    The cold branch samples the entire dataset, so total hot probability is
    hot_probability + (1-hot_probability)*hot_fraction (approximately).
    """
    if workload not in WORKLOADS or records < 1 or operations < 0:
        raise ValueError("invalid trace parameters")
    if not 0 < hot_fraction < 1 or not 0 <= hot_probability <= 1:
        raise ValueError("invalid hot-set parameters")
    rng = random.Random(seed)
    hot_count = max(1, int(records * hot_fraction))
    hot_keys = rng.sample(range(records), hot_count) if workload == "scattered_hot" else range(hot_count)
    path = Path(path)
    with path.open("xb") as stream:
        for _ in range(operations):
            if workload != "uniform" and rng.random() < hot_probability:
                key_id = hot_keys[rng.randrange(hot_count)]
            else:
                key_id = rng.randrange(records)
            stream.write(struct.pack(">Q", key_id))
    return {"path": str(path.resolve()), "operations": operations, "workload": workload,
            "seed": seed, "hot_keys": hot_count if workload != "uniform" else None,
            "sha256": _sha256(path)}


def _cargo_environment():
    env = os.environ.copy()
    local = ROOT / ".local-tools"
    if not shutil.which("cargo") and (local / "cargo/bin/cargo").exists():
        env["CARGO_HOME"] = str(local / "cargo")
        env["RUSTUP_HOME"] = str(local / "rustup")
        env["PATH"] = str(local / "cargo/bin") + os.pathsep + env.get("PATH", "")
    if not shutil.which("cargo", path=env.get("PATH")):
        raise RuntimeError("Rust is missing. Install stable Rust with rustup, then rerun. See experiments/README.md.")
    # Keep the executable location independent of any global CARGO_TARGET_DIR.
    env["CARGO_TARGET_DIR"] = str(ROOT / "target")
    return env


def build():
    """Compile the release Rust driver once; return its executable path."""
    subprocess.run(["cargo", "build", "--release", "--example", "cache_experiment",
                    "--features", "cache-experiments,metrics-rt"], cwd=ROOT,
                   env=_cargo_environment(), check=True)
    suffix = ".exe" if os.name == "nt" else ""
    return ROOT / "target/release/examples" / ("cache_experiment" + suffix)


def _command_output(command, **kwargs):
    result = subprocess.run(command, text=True, capture_output=True, **kwargs)
    return result.stdout.strip() if result.returncode == 0 else None


def run(config: Experiment, output, *, executable=None):
    """Run paired trials in separate processes; return the new results directory.

    Alternate mode order between repetitions. Files, loading, warmup and cache
    budgets are shared in specification but each process constructs a fresh tree.
    """
    config.validate()
    executable = Path(executable).resolve() if executable else build()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / "inputs"
    inputs.mkdir()
    dataset = generate_dataset(inputs / "dataset.bin", config.records, config.value_bytes)
    traces = {
        workload: generate_trace(inputs / f"{workload}.bin", records=config.records,
                                 operations=config.warmup + config.operations, workload=workload,
                                 seed=config.seed, hot_fraction=config.hot_fraction,
                                 hot_probability=config.hot_probability)
        for workload in config.workloads
    }
    env = _cargo_environment()
    source_files = [ROOT / "Cargo.toml", Path(__file__).resolve(), ROOT / "examples/cache_experiment.rs"]
    source_files.extend(sorted((ROOT / "src").rglob("*.rs")))
    packages = {}
    for name in ("pandas", "matplotlib", "numpy"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    if (ROOT / "Cargo.lock").exists():
        shutil.copyfile(ROOT / "Cargo.lock", output / "Cargo.lock")
    manifest = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(config), "dataset": dataset, "traces": traces,
        "platform": platform.platform(), "machine": platform.machine(),
        "python": sys.version, "cpu_count": os.cpu_count(),
        "rustc": _command_output(["rustc", "--version"], env=env),
        "git_commit": _command_output(["git", "rev-parse", "HEAD"], cwd=ROOT),
        "git_status": _command_output(["git", "status", "--short", "--", "."], cwd=ROOT),
        "binary_sha256": _sha256(executable), "executable": str(executable),
        "source_sha256": {str(path.relative_to(ROOT)): _sha256(path) for path in source_files},
        "python_packages": packages,
        "methodology": "single-thread point reads; cache reset after load; warmup excluded; throughput includes value checks; OS cache not cleared",
    }
    _json(output / "manifest.json", manifest)
    total = len(config.workloads) * len(config.cache_kib) * config.trials * 2
    index = 0
    for workload in config.workloads:
        for cache_kib in config.cache_kib:
            for trial in range(config.trials):
                modes = ("mini", "full") if trial % 2 == 0 else ("full", "mini")
                for mode in modes:
                    index += 1
                    run_dir = output / f"{workload}-{cache_kib}k-t{trial}-{mode}"
                    run_dir.mkdir()
                    spec = {
                        "mode": mode, "backend": config.backend, "cache_bytes": cache_kib * 1024,
                        "promotion_percent": config.promotion_percent,
                        "dataset": dataset["path"], "trace": traces[workload]["path"],
                        "storage": str(run_dir / "tree.db"), "timeseries": str(run_dir / "timeseries.jsonl"),
                        "warmup": config.warmup, "operations": config.operations,
                        "batch_ops": config.batch_ops, "sample_every": config.sample_every,
                    }
                    _json(run_dir / "spec.json", spec)
                    print(f"[{index}/{total}] {workload}, {cache_kib} KiB, trial {trial}, {mode}", flush=True)
                    started = time.perf_counter()
                    with (run_dir / "stderr.log").open("w") as log:
                        completed = subprocess.run([str(executable), str(run_dir / "spec.json")],
                                                   stdout=subprocess.PIPE, stderr=log, text=True,
                                                   timeout=config.timeout_seconds, check=True)
                    result = json.loads(completed.stdout)
                    result.update(workload=workload, trial=trial, dataset_sha256=dataset["sha256"],
                                  trace_sha256=traces[workload]["sha256"],
                                  process_seconds=time.perf_counter() - started)
                    _json(run_dir / "result.json", result)
                    print(f"  {result['throughput_ops_s']:,.0f} reads/s; p99 {result['latency_us']['p99']:.2f} us", flush=True)
                    # Only remove the disposable file created for this exact run.
                    if not config.keep_storage:
                        (run_dir / "tree.db").unlink(missing_ok=True)
    return output


def _hit_fraction(counters):
    hits = counters.get("MiniPageRead", 0) - counters.get("MiniPageReadMiss", 0) + counters.get("FullPageRead", 0)
    attempts = hits + counters.get("BasePageRead", 0)
    return hits / attempts if attempts else float("nan")


def load_results(output):
    """Return a pandas DataFrame, one row per trial (raw JSON remains available)."""
    import pandas as pd
    rows = []
    for path in sorted(Path(output).glob("*/result.json")):
        result = json.loads(path.read_text())
        counters = result["metrics"]["counters"]
        rows.append({
            "workload": result["workload"], "mode": result["mode"], "trial": result["trial"],
            "backend": result["backend"], "cache_kib": result["cache_bytes"] // 1024,
            "throughput_ops_s": result["throughput_ops_s"],
            "p50_us": result["latency_us"]["p50"], "p95_us": result["latency_us"]["p95"],
            "p99_us": result["latency_us"]["p99"], "cache_hit_fraction": _hit_fraction(counters),
            "base_reads_per_op": counters["BasePageRead"] / result["operations"],
            "io_reads_per_op": counters["IOReadRequest"] / result["operations"] if result["backend"] != "memory" else float("nan"),
            "io_writes_per_op": counters["IOWriteRequest"] / result["operations"] if result["backend"] != "memory" else float("nan"),
            "evictions": counters["EvictFromCircularBuffer"],
            "mini_page_reads": counters["MiniPageRead"], "full_page_reads": counters["FullPageRead"],
            "dataset_sha256": result["dataset_sha256"], "trace_sha256": result["trace_sha256"],
            "result_path": str(path.resolve()),
        })
    if not rows:
        raise ValueError(f"no completed runs in {output}")
    return pd.DataFrame(rows)


def summarize(frame):
    """Median and min/max across repetitions, with explicit trial counts."""
    return frame.groupby(["workload", "cache_kib", "mode"], as_index=False).agg(
        trials=("trial", "count"), throughput_ops_s=("throughput_ops_s", "median"),
        throughput_min=("throughput_ops_s", "min"), throughput_max=("throughput_ops_s", "max"),
        p50_us=("p50_us", "median"), p99_us=("p99_us", "median"),
        cache_hit_fraction=("cache_hit_fraction", "median"),
        base_reads_per_op=("base_reads_per_op", "median"),
        io_reads_per_op=("io_reads_per_op", "median"),
    )


def paired_comparison(frame):
    """One mini/full throughput ratio per matched trial; >1 favors mini-pages."""
    import pandas as pd
    keys = ["workload", "cache_kib", "trial", "backend", "dataset_sha256", "trace_sha256"]
    pairs = frame.pivot(index=keys, columns="mode", values="throughput_ops_s")
    if not {"mini", "full"}.issubset(pairs.columns) or pairs[["mini", "full"]].isna().any().any():
        raise ValueError("incomplete paired trials; inspect stderr.log for failed runs")
    pairs["mini_over_full"] = pairs["mini"] / pairs["full"]
    return pd.DataFrame(pairs).reset_index()


def plot_results(output):
    """Save trial/summary CSVs and overview, latency CDF and time-series PNG/SVGs."""
    # Writable per-run cache also makes plotting work in restricted environments.
    output = Path(output).resolve()
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(output / ".cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    import numpy as np

    frame = load_results(output)
    summary = summarize(frame)
    pairs = paired_comparison(frame)
    frame.to_csv(output / "trials.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    pairs.to_csv(output / "paired.csv", index=False)
    workloads = list(frame.workload.unique())
    colors = {"mini": "#1976B5", "full": "#D87519"}
    labels = {"mini": "Mini-page policy", "full": "Full-page policy"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(4, len(workloads), figsize=(5 * len(workloads), 13), squeeze=False)
    for column, workload in enumerate(workloads):
        subset = summary[summary.workload == workload]
        axes[0, column].set_title(workload.replace("_", " ").title())
        for mode in ("mini", "full"):
            group = subset[subset["mode"] == mode].sort_values("cache_kib")
            x = group.cache_kib.to_numpy()
            y = group.throughput_ops_s.to_numpy() / 1000
            axes[0, column].errorbar(x, y,
                yerr=np.vstack([y - group.throughput_min.to_numpy()/1000, group.throughput_max.to_numpy()/1000 - y]),
                marker="o", capsize=4, label=labels[mode], color=colors[mode])
            for row, field, scale in [(1, "p99_us", 1), (2, "cache_hit_fraction", 100), (3, "base_reads_per_op", 1)]:
                axes[row, column].plot(x, group[field] * scale, "o-", color=colors[mode], label=labels[mode])
        for row, ylabel in enumerate(["Throughput (thousand reads/s)", "Sampled p99 latency (us)", "Cache hit rate (% of read attempts)", "Base-page reads / operation"]):
            ax = axes[row, column]
            ax.set_xscale("log", base=2)
            ax.set_xticks(sorted(subset.cache_kib.unique()), labels=[str(k) for k in sorted(subset.cache_kib.unique())])
            ax.set_xlabel("Leaf-cache budget (KiB)")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.2)
        axes[2, column].set_ylim(0, 100)
        axes[0, column].legend()
    fig.suptitle("Bf-Tree read-cache comparison — medians; throughput whiskers show min/max trials")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for extension in ("png", "svg"):
        fig.savefig(output / f"overview.{extension}", dpi=160)
    plt.close(fig)

    # Representative first trial at the smallest cache budget; do not silently
    # pool latency distributions from machines, cache sizes or repetitions.
    chosen_cache = int(frame.cache_kib.min())
    fig, axes = plt.subplots(2, len(workloads), figsize=(5 * len(workloads), 7), squeeze=False)
    for column, workload in enumerate(workloads):
        for mode in ("mini", "full"):
            row = frame[(frame.workload == workload) & (frame.cache_kib == chosen_cache) & (frame["mode"] == mode)].sort_values("trial").iloc[0]
            path = Path(row.result_path)
            result = json.loads(path.read_text())
            samples = np.asarray(result["latency_samples_ns"]) / 1000
            samples = np.sort(samples)
            axes[0, column].plot(samples, np.arange(1, len(samples)+1) / len(samples), color=colors[mode], label=labels[mode])
            series = [json.loads(line) for line in (path.parent / "timeseries.jsonl").read_text().splitlines()]
            axes[1, column].plot([p["completed"] for p in series], [p["throughput_ops_s"]/1000 for p in series], color=colors[mode], label=labels[mode])
        axes[0, column].set_title(workload.replace("_", " ").title())
        axes[0, column].set_xscale("log")
        axes[0, column].set_xlabel("Sampled read latency (us, log scale)")
        axes[0, column].set_ylabel("Cumulative fraction")
        axes[1, column].set_xlabel("Completed measured reads")
        axes[1, column].xaxis.set_major_locator(MaxNLocator(5, integer=True))
        axes[1, column].xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k"))
        axes[1, column].set_ylabel("Batch throughput (thousand reads/s)")
        for ax in axes[:, column]:
            ax.grid(alpha=0.2)
            ax.legend()
    fig.suptitle(f"First trial, {chosen_cache} KiB leaf cache — latency and performance over time")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for extension in ("png", "svg"):
        fig.savefig(output / f"detail.{extension}", dpi=160)
    plt.close(fig)
    report = [
        "# Bf-Tree local read-cache results", "",
        "Both policies replayed identical input files. Values were checked on every read.", "",
        "Throughput is the median across repetitions, including value verification and sampling overhead. "
        "Ratios below are medians of paired mini/full trial ratios; values above 1 favor mini-pages.", "",
        "| Workload | Cache KiB | Mini reads/s | Full reads/s | Paired ratio |",
        "|---|---:|---:|---:|---:|",
    ]
    for (workload, cache), group in summary.groupby(["workload", "cache_kib"]):
        values = group.set_index("mode")
        ratio = pairs[(pairs.workload == workload) & (pairs.cache_kib == cache)].mini_over_full.median()
        report.append(f"| {workload} | {cache} | {values.loc['mini', 'throughput_ops_s']:,.0f} | "
                      f"{values.loc['full', 'throughput_ops_s']:,.0f} | {ratio:.2f}x |")
    report.extend([
        "", "![Throughput, latency, cache hit rate and base reads](overview.png)", "",
        "![Latency distributions and throughput over time](detail.png)", "",
        "These are single-thread point-read experiments with a warmed backend. "
        "The std backend includes the OS file cache; VFS requests are not physical disk operations. "
        "Cache hit rates count internal attempts, and retries can produce more than one base read per operation. "
        "The leaf-cache budget excludes input buffers, inner nodes and other process memory. "
        "Full mode controls read caching; this is not a comparison of write-buffer policies.", "",
        "See manifest.json for the configuration/environment, summary.csv and paired.csv for tables, "
        "and each trial's result.json and timeseries.jsonl for the raw measurements.", "",
    ])
    (output / "REPORT.md").write_text("\n".join(report))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="compile the release driver")
    plot = commands.add_parser("plot", help="analyze/plot an existing results directory")
    plot.add_argument("output", type=Path)
    runner = commands.add_parser("run", help="generate inputs, run both policies, and plot")
    runner.add_argument("--preset", choices=("quick", "standard"), default="quick")
    runner.add_argument("--output", type=Path)
    for name in ("records", "value-bytes", "operations", "warmup", "trials", "seed", "promotion-percent", "batch-ops", "sample-every", "timeout-seconds"):
        runner.add_argument("--" + name, type=int)
    runner.add_argument("--cache-kib", type=int, nargs="+")
    runner.add_argument("--workloads", choices=WORKLOADS, nargs="+")
    runner.add_argument("--backend", choices=("std", "memory", "direct"))
    runner.add_argument("--hot-fraction", type=float)
    runner.add_argument("--hot-probability", type=float)
    runner.add_argument("--keep-storage", action="store_true")
    runner.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.command == "build":
        print(build())
    elif args.command == "plot":
        print(plot_results(args.output).to_string(index=False))
    else:
        options = asdict(Experiment())
        if args.preset == "quick":
            options.update(records=20_000, operations=30_000, warmup=10_000,
                           cache_kib=(64, 256), trials=2, batch_ops=5000, sample_every=10)
        for key in options:
            value = getattr(args, key, None)
            if value is not None:
                options[key] = tuple(value) if key in ("cache_kib", "workloads") else value
        if not args.no_plots:
            import importlib.util
            if any(importlib.util.find_spec(name) is None for name in ("pandas", "matplotlib")):
                parser.error("install experiments/requirements.txt, or pass --no-plots and plot later")
        output = args.output or ROOT / "experiments/results" / datetime.now().strftime("%Y%m%d-%H%M%S")
        run(Experiment(**options), output)
        if not args.no_plots:
            print(plot_results(output).to_string(index=False))
        print(f"Results: {output.resolve()}")


if __name__ == "__main__":
    main()
