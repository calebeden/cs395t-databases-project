#!/usr/bin/env bash
# Generate one reproducible skewed trace and run the existing query benchmark
# preparation/run scripts against it for each selected baseline.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DATASET="${DATASET:-sift10m}"
source "$REPO_DIR/benchmark/datasets/_load.sh"

SOURCE_QUERY_BIN="$QUERY_BIN"
SOURCE_DEEP_GT="$GT_BIN_KCACHED"
EVAL_TEMPFILES="${EVAL_TEMPFILES:-$REPO_DIR/eval_tempfiles}"
TRACE_DIR="${SKEW_TRACE_DIR:-$EVAL_TEMPFILES/skew_traces/$DATASET}"
SKEW_QUERY_COUNT="${SKEW_QUERY_COUNT:-100000}"
SKEW_HOT_SET_SIZE="${SKEW_HOT_SET_SIZE:-100}"
SKEW_HOT_SHARE="${SKEW_HOT_SHARE:-0.8}"
SKEW_SEED="${SKEW_SEED:-1}"
SKEW_BASELINES="${SKEW_BASELINES:-BufANN DiskANN Greator SPFresh OdinANN}"
SKEW_BUFANN_SWEEP="${SKEW_BUFANN_SWEEP:-0}"

[[ -f "$SOURCE_QUERY_BIN" ]] || {
    echo "ERROR: source query file missing: $SOURCE_QUERY_BIN" >&2
    exit 1
}
[[ -f "$SOURCE_DEEP_GT" ]] || {
    echo "ERROR: deep ground truth missing: $SOURCE_DEEP_GT" >&2
    echo "Generate it first with: bash benchmark/gen_deep_gt.sh $DATASET" >&2
    exit 1
}

python3 "$REPO_DIR/benchmark/generate_skewed_queries.py" \
    --queries "$SOURCE_QUERY_BIN" \
    --deep-gt "$SOURCE_DEEP_GT" \
    --out-dir "$TRACE_DIR" \
    --data-type "$DATA_TYPE" \
    --dim "$DIM" \
    --count "$SKEW_QUERY_COUNT" \
    --hot-set-size "$SKEW_HOT_SET_SIZE" \
    --hot-share "$SKEW_HOT_SHARE" \
    --seed "$SKEW_SEED"

# All existing prepare scripts derive their workload GT from GT_BIN_KCACHED,
# so point them to the trace-aligned deep truth file as well as the new queries.
export QUERY_BIN="$(readlink -f "$TRACE_DIR/queries.bin")"

# The common deep GT is normally K=100. Resolve the actual generated filename
# from the source header so datasets using a different cached K work as well.
GT_K="$(python3 - "$SOURCE_DEEP_GT" <<'PY'
import struct, sys
with open(sys.argv[1], "rb") as f:
    f.seek(4)
    print(struct.unpack("<i", f.read(4))[0])
PY
)"
export GT_BIN_KCACHED="$(readlink -f "$TRACE_DIR/deep_gt${GT_K}.bin")"
export EVAL_TEMPFILES

for baseline in $SKEW_BASELINES; do
    case "$baseline" in
        BufANN|DiskANN|Greator|SPFresh|OdinANN) ;;
        *) echo "ERROR: unsupported baseline '$baseline'" >&2; exit 1 ;;
    esac
    echo "=== Preparing $baseline query workload ==="
    bash "$REPO_DIR/benchmark/$baseline/sift/query_prepare.sh"
    if [[ "$baseline" == "BufANN" && "$SKEW_BUFANN_SWEEP" == "1" ]]; then
        sweep_stamp="$(date +%Y%m%d_%H%M%S)"
        export SWEEP_OUT="${SKEW_SWEEP_OUT:-$REPO_DIR/eval_results/bufann_skew_sweep/$DATASET/q${SKEW_QUERY_COUNT}_hot${SKEW_HOT_SET_SIZE}_share${SKEW_HOT_SHARE}_seed${SKEW_SEED}/$sweep_stamp}"
        echo "=== Sweeping BufANN buffer-pool capacity on the skewed trace ==="
        bash "$REPO_DIR/benchmark/BufANN/sift/sweep_query.sh"
    else
        echo "=== Running $baseline query workload ==="
        bash "$REPO_DIR/benchmark/$baseline/sift/query.sh"
    fi
done

echo "Results are under $EVAL_TEMPFILES/$DATASET/<baseline>/query/result.json"
echo "Trace artifacts and manifest are under $TRACE_DIR"
if [[ "$SKEW_BUFANN_SWEEP" == "1" && " $SKEW_BASELINES " == *" BufANN "* ]]; then
    echo "BufANN sweep results are under ${SWEEP_OUT:-$REPO_DIR/eval_results/bufann_skew_sweep/$DATASET}"
fi
