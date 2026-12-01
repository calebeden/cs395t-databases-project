#!/usr/bin/env bash
# Run the existing query benchmark preparation/run scripts on the full query set.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DATASET="${DATASET:-sift10m}"
source "$REPO_DIR/benchmark/datasets/_load.sh"

EVAL_TEMPFILES="${EVAL_TEMPFILES:-$REPO_DIR/eval_tempfiles}"
QUERY_BASELINES="${QUERY_BASELINES:-BufANN DiskANN Greator SPFresh OdinANN}"
QUERY_BUFANN_SWEEP="${QUERY_BUFANN_SWEEP:-0}"
REPS="${REPS:-5}"
RUN_OUT="${QUERY_RUN_OUT:-$REPO_DIR/eval_results/query_runs/$DATASET/$(date +%Y%m%d_%H%M%S)}"

[[ "$REPS" =~ ^[1-9][0-9]*$ ]] || {
    echo "ERROR: REPS must be a positive integer (got: $REPS)" >&2
    exit 1
}

[[ -f "$QUERY_BIN" ]] || {
    echo "ERROR: source query file missing: $QUERY_BIN" >&2
    exit 1
}
[[ -f "$GT_BIN_KCACHED" ]] || {
    echo "ERROR: cached ground truth missing: $GT_BIN_KCACHED" >&2
    echo "Generate it first with: bash benchmark/gen_deep_gt.sh $DATASET" >&2
    exit 1
}

export EVAL_TEMPFILES
mkdir -p "$RUN_OUT"

for baseline in $QUERY_BASELINES; do
    case "$baseline" in
        BufANN|DiskANN|Greator|SPFresh|OdinANN) ;;
        *) echo "ERROR: unsupported baseline '$baseline'" >&2; exit 1 ;;
    esac
    echo "=== Preparing $baseline query workload ==="
    bash "$REPO_DIR/benchmark/$baseline/sift/query_prepare.sh"
    if [[ "$baseline" == "BufANN" && "$QUERY_BUFANN_SWEEP" == "1" ]]; then
        sweep_stamp="$(date +%Y%m%d_%H%M%S)"
        export SWEEP_OUT="${QUERY_SWEEP_OUT:-$REPO_DIR/eval_results/bufann_query_sweep/$DATASET/$sweep_stamp}"
        echo "=== Sweeping BufANN buffer-pool capacity over the full query set ==="
        bash "$REPO_DIR/benchmark/BufANN/sift/sweep_query.sh"
    else
        WORK_DIR="$EVAL_TEMPFILES/$DATASET/$baseline/query"
        BASELINE_OUT="$RUN_OUT/$baseline"
        mkdir -p "$BASELINE_OUT"
        for rep in $(seq 1 "$REPS"); do
            tag="rep${rep}"
            echo "=== Running $baseline query workload ($tag/$REPS) ==="
            rm -f "$WORK_DIR/result.json"
            if bash "$REPO_DIR/benchmark/$baseline/sift/query.sh" >"$BASELINE_OUT/$tag.log" 2>&1; then
                if [[ -f "$WORK_DIR/result.json" ]]; then
                    cp "$WORK_DIR/result.json" "$BASELINE_OUT/$tag.json"
                else
                    echo "run failed: $baseline $tag (result.json was not produced; see log)" >&2
                fi
            else
                echo "run failed: $baseline $tag (see $BASELINE_OUT/$tag.log)" >&2
            fi
        done
    fi
done

echo "Results are under $EVAL_TEMPFILES/$DATASET/<baseline>/query/result.json"
python3 - "$RUN_OUT" <<'PY'
import csv
import glob
import json
import os
import sys

out_dir = sys.argv[1]
rows = []
fieldnames = {"baseline", "rep"}
for path in sorted(glob.glob(os.path.join(out_dir, "*", "rep*.json"))):
    with open(path) as result_file:
        result = json.load(result_file)
    row = {
        "baseline": os.path.basename(os.path.dirname(path)),
        "rep": int(os.path.basename(path)[3:-5]),
        **result,
    }
    rows.append(row)
    fieldnames.update(row)

if rows:
    columns = ["baseline", "rep"] + sorted(fieldnames - {"baseline", "rep"})
    with open(os.path.join(out_dir, "results.csv"), "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Archived {len(rows)} runs under {out_dir} (aggregate: {out_dir}/results.csv)")
else:
    print(f"No repeated-run results to aggregate under {out_dir}")
PY
if [[ "$QUERY_BUFANN_SWEEP" == "1" && " $QUERY_BASELINES " == *" BufANN "* ]]; then
    echo "BufANN sweep results are under ${SWEEP_OUT:-$REPO_DIR/eval_results/bufann_query_sweep/$DATASET}"
fi