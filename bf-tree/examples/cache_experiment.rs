//! Single-threaded point-read experiment; orchestrated by experiments/cache_lab.py.
use bf_tree::{metric, BfTree, Config, LeafInsertResult, LeafReadResult, StorageBackend};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    error::Error,
    fs::{self, File},
    io::{BufWriter, Write},
    path::PathBuf,
    time::Instant,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RunSpec {
    mode: String,
    backend: String,
    cache_bytes: usize,
    promotion_percent: usize,
    dataset: PathBuf,
    trace: PathBuf,
    storage: PathBuf,
    timeseries: PathBuf,
    warmup: usize,
    operations: usize,
    batch_ops: usize,
    sample_every: usize,
}

fn number(bytes: &[u8]) -> usize {
    u64::from_be_bytes(bytes.try_into().unwrap()) as usize
}

fn read_checked(tree: &BfTree, key: &[u8; 8], out: &mut [u8], data: &[u8], width: usize) {
    assert!(matches!(tree.read(key, out), LeafReadResult::Found(n) if n as usize == out.len()));
    let start = 24 + number(key) * width + 8;
    assert_eq!(out, &data[start..start + out.len()], "incorrect value");
}

fn recorder() -> Value {
    serde_json::to_value(metric::get_tls_recorder().clone()).unwrap()
}

fn counter(metrics: &Value, name: &str) -> u64 {
    metrics["counters"][name].as_u64().unwrap_or(0)
}

fn counters_since(current: &Value, previous: &Value) -> Value {
    let mut delta = serde_json::Map::new();
    for (key, value) in current["counters"].as_object().unwrap() {
        delta.insert(
            key.clone(),
            json!(value.as_u64().unwrap() - counter(previous, key)),
        );
    }
    Value::Object(delta)
}

fn percentile(sorted: &[u64], percentile: usize) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let index = (sorted.len() * percentile).div_ceil(100).saturating_sub(1);
    Some(sorted[index] as f64 / 1000.0)
}

fn main() -> Result<(), Box<dyn Error>> {
    let spec_path = std::env::args()
        .nth(1)
        .ok_or("usage: cache_experiment SPEC.json")?;
    let spec: RunSpec = serde_json::from_slice(&fs::read(spec_path)?)?;
    if !["mini", "full"].contains(&spec.mode.as_str())
        || spec.operations == 0
        || spec.batch_ops == 0
        || spec.sample_every == 0
        || spec.promotion_percent > 100
        || spec.cache_bytes < 65536
        || !spec.cache_bytes.is_power_of_two()
    {
        return Err("invalid run parameters".into());
    }
    if spec.storage.exists() || spec.timeseries.exists() {
        return Err("output already exists; choose a new run directory".into());
    }
    let data = fs::read(&spec.dataset)?;
    if data.len() < 24 || &data[..8] != b"BFDATA01" {
        return Err("invalid dataset header".into());
    }
    let records = number(&data[8..16]);
    let value_bytes = number(&data[16..24]);
    if records < 1000 || !(8..=1024).contains(&value_bytes) {
        return Err("need at least 1000 records and 8..1024 value bytes".into());
    }
    let width = 8 + value_bytes;
    if data.len() != 24 + records.checked_mul(width).ok_or("dataset too large")? {
        return Err("dataset length mismatch".into());
    }
    let trace_bytes = fs::read(&spec.trace)?;
    if trace_bytes.len() != (spec.warmup + spec.operations) * 8 {
        return Err("trace length mismatch".into());
    }
    let keys: Vec<[u8; 8]> = trace_bytes
        .chunks_exact(8)
        .map(|b| b.try_into().unwrap())
        .collect();
    if keys.iter().any(|key| number(key) >= records) {
        return Err("trace key outside dataset".into());
    }
    let backend = match spec.backend.as_str() {
        "std" => StorageBackend::Std,
        "memory" => StorageBackend::Memory,
        #[cfg(target_os = "linux")]
        "direct" => StorageBackend::StdDirect,
        _ => return Err("backend must be std, memory, or direct (Linux only)".into()),
    };
    let mut config = Config::new(&spec.storage, spec.cache_bytes);
    config
        .storage_backend(backend)
        .read_record_cache(spec.mode == "mini")
        .read_promotion_rate(spec.promotion_percent)
        .scan_promotion_rate(0);
    let mut tree = BfTree::with_config(config, None).map_err(|e| format!("config: {e:?}"))?;

    eprintln!("{}: loading {records} records", spec.mode);
    metric::get_tls_recorder().reset();
    let load_start = Instant::now();
    for (id, record) in data[24..].chunks_exact(width).enumerate() {
        if number(&record[..8]) != id {
            return Err("dataset keys must be dense, sorted big-endian u64 IDs".into());
        }
        assert!(matches!(
            tree.insert(&record[..8], &record[8..]),
            LeafInsertResult::Success
        ));
    }
    let load_seconds = load_start.elapsed().as_secs_f64();
    let load_metrics = recorder();

    // Both policies use exactly the same insertion path. Remove all resulting
    // mini/full pages so the full-page read experiment starts without mini-pages.
    let reset_start = Instant::now();
    tree.clear_cache_for_experiment();
    let cache_reset_seconds = reset_start.elapsed().as_secs_f64();
    let initial_buffer = tree.get_buffer_metrics();
    assert_eq!(initial_buffer.ready_cnt, 0);
    let mut out = vec![0; value_bytes];
    metric::get_tls_recorder().reset();
    let warmup_start = Instant::now();
    for key in &keys[..spec.warmup] {
        read_checked(&tree, key, &mut out, &data, width);
    }
    let warmup_seconds = warmup_start.elapsed().as_secs_f64();
    let warmup_metrics = recorder();
    let warm_buffer = tree.get_buffer_metrics();

    eprintln!("{}: measuring {} reads", spec.mode, spec.operations);
    let mut series = BufWriter::new(File::create(&spec.timeseries)?);
    let mut latency_ns = Vec::with_capacity(spec.operations.div_ceil(spec.sample_every));
    metric::get_tls_recorder().reset();
    let mut previous = recorder();
    let mut measured_seconds = 0.0;
    let mut completed = 0;
    let wall_start = Instant::now();
    for batch in keys[spec.warmup..].chunks(spec.batch_ops) {
        let start = Instant::now();
        for (index, key) in batch.iter().enumerate() {
            if (completed + index) % spec.sample_every == 0 {
                // Latency measures the tree call, excluding value verification.
                let call_start = Instant::now();
                let result = tree.read(key, &mut out);
                latency_ns.push(call_start.elapsed().as_nanos() as u64);
                assert!(matches!(result, LeafReadResult::Found(n) if n as usize == value_bytes));
                let offset = 24 + number(key) * width + 8;
                assert_eq!(&out, &data[offset..offset + value_bytes]);
            } else {
                read_checked(&tree, key, &mut out, &data, width);
            }
        }
        let seconds = start.elapsed().as_secs_f64();
        measured_seconds += seconds;
        completed += batch.len();
        // Serialization and series output are outside the reported batch time.
        let current = recorder();
        writeln!(
            series,
            "{}",
            json!({
                "completed": completed, "operations": batch.len(), "seconds": seconds,
                "elapsed_seconds": measured_seconds, "throughput_ops_s": batch.len() as f64 / seconds,
                "counters": counters_since(&current, &previous),
            })
        )?;
        previous = current;
    }
    let wall_seconds = wall_start.elapsed().as_secs_f64();
    series.flush()?;
    let metrics = recorder();
    let final_buffer = tree.get_buffer_metrics();
    if spec.mode == "full" {
        for phase in [&warmup_metrics, &metrics] {
            assert_eq!(
                counter(phase, "MiniPageRead"),
                0,
                "full mode used a mini-page"
            );
            assert_eq!(counter(phase, "InsertCreatedMiniPage"), 0);
        }
    }
    latency_ns.sort_unstable();
    let result = json!({
        "schema_version": 1, "mode": spec.mode, "backend": spec.backend,
        "cache_bytes": spec.cache_bytes, "promotion_percent": spec.promotion_percent,
        "records": records, "value_bytes": value_bytes, "key_bytes": 8,
        "logical_data_bytes": records * width, "leaf_page_bytes": 4096,
        "operations": spec.operations, "warmup_operations": spec.warmup,
        "sample_every": spec.sample_every, "latency_samples": latency_ns.len(),
        "load_seconds": load_seconds, "cache_reset_seconds": cache_reset_seconds,
        "warmup_seconds": warmup_seconds, "measured_seconds": measured_seconds,
        "measurement_wall_seconds": wall_seconds,
        "throughput_ops_s": spec.operations as f64 / measured_seconds,
        "latency_us": {"p50": percentile(&latency_ns, 50), "p95": percentile(&latency_ns, 95), "p99": percentile(&latency_ns, 99)},
        "latency_samples_ns": latency_ns,
        "load_metrics": load_metrics, "warmup_metrics": warmup_metrics, "metrics": metrics,
        "initial_buffer": initial_buffer, "warm_buffer": warm_buffer, "final_buffer": final_buffer,
        "all_reads_verified": true,
    });
    println!("{}", serde_json::to_string(&result)?);
    Ok(())
}
