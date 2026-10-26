#!/usr/bin/env bash
# Sweep BUFANN_BUFFER_POOL_FRAMES (as % of heap pages) and run query.sh several times per point.
# Usage: DATASET=sift10m REPS=5 PCTS="1 2 3 5 7 10 15 20 30 40 50" ./sweep_query.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"

export DATASET="${DATASET:-sift1m}"
REPS="${REPS:-5}"
PCTS="${PCTS:-1 2 3 5 7 10 15 20 30 40 50}"
PAGE_SIZE="${PAGE_SIZE:-4096}"

WORK_DIR="${EVAL_TEMPFILES:-$REPO_DIR/eval_tempfiles}/$DATASET/BufANN/query"
HEAP="$WORK_DIR/index/${DATASET}.heap"
[[ -f "$HEAP" ]] || { echo "missing $HEAP; run query_prepare.sh first" >&2; exit 1; }
HEAP_PAGES=$(( $(stat -c %s "$HEAP") / PAGE_SIZE ))

OUT_DIR="${SWEEP_OUT:-$REPO_DIR/eval_results/bufann_bp_sweep/$DATASET/$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT_DIR"
echo "heap pages: $HEAP_PAGES; results: $OUT_DIR"

for pct in $PCTS; do
    frames=$(( HEAP_PAGES * pct / 100 ))
    for rep in $(seq 1 "$REPS"); do
        tag="pct${pct}_frames${frames}_rep${rep}"
        echo "=== $tag ==="
        # Drop OS page cache if permitted so the OS doesn't mask BP misses.
        if [[ "${DROP_CACHES:-1}" == 1 ]]; then
            sync
            echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 \
                || echo "warn: could not drop page cache (need passwordless sudo)" >&2
        fi
        # Do not accidentally copy a previous repetition's result if this run
        # fails before query.sh writes a fresh result.json.
        rm -f "$WORK_DIR/result.json"
        if BUFANN_BUFFER_POOL_FRAMES="$frames" "$SCRIPT_DIR/query.sh" >"$OUT_DIR/$tag.log" 2>&1; then
            [[ -f "$WORK_DIR/result.json" ]] && cp "$WORK_DIR/result.json" "$OUT_DIR/$tag.json"
        else
            echo "run failed: $tag (see log)" >&2
        fi
    done
done

python3 - "$OUT_DIR" <<'EOF'
import csv, glob, json, os, re, sys
d = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(d, "pct*_rep*.json"))):
    m = re.match(r"pct(\d+)_frames\d+_rep(\d+)\.json", os.path.basename(f))
    r = json.load(open(f))
    r.update(pct=int(m[1]), rep=int(m[2]))
    rows.append(r)
if rows:
    with open(os.path.join(d, "results.csv"), "w", newline="") as o:
        w = csv.DictWriter(o, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
EOF

echo "done: $OUT_DIR (aggregated: $OUT_DIR/results.csv)"
