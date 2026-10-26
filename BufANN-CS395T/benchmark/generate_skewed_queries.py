#!/usr/bin/env python3
"""Generate a reproducible query trace and row-aligned deep ground truth.

Input vector and truth files use the DiskANN benchmark .bin layout: an int32
point count and int32 row width, followed by packed columns. The generated
truth file preserves the same ids/distances/tags layout as compute_groundtruth.
"""

import argparse
import json
import random
import shutil
import struct
import tempfile
from pathlib import Path


HEADER = struct.Struct("<ii")
SUPPORTED_TYPES = {
    "uint8": 1,
    "int8": 1,
    "float": 4,
    "float32": 4,
    "uint16": 2,
    "int16": 2,
}


def read_header(path: Path, label: str) -> tuple[int, int]:
    with path.open("rb") as src:
        raw = src.read(HEADER.size)
    if len(raw) != HEADER.size:
        raise ValueError(f"{label} has a truncated .bin header: {path}")
    count, width = HEADER.unpack(raw)
    if count <= 0 or width <= 0:
        raise ValueError(f"{label} has invalid header ({count}, {width}): {path}")
    return count, width


def copy_record(src, dst, offset: int, size: int, path: Path) -> None:
    src.seek(offset)
    record = src.read(size)
    if len(record) != size:
        raise ValueError(f"unexpected end of file while reading {path}")
    dst.write(record)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a fixed-size query trace with a controllable hot set."
    )
    parser.add_argument("--queries", required=True, type=Path,
                        help="source query .bin file")
    parser.add_argument("--deep-gt", required=True, type=Path,
                        help="deep ground-truth .bin for every source query")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--data-type", required=True, choices=SUPPORTED_TYPES)
    parser.add_argument("--dim", required=True, type=int)
    parser.add_argument("--count", required=True, type=int,
                        help="number of requests in the generated trace")
    parser.add_argument("--hot-set-size", required=True, type=int,
                        help="number of distinct source queries in the hot set")
    parser.add_argument("--hot-share", required=True, type=float,
                        help="fraction of requests drawn from the hot set, 0..1")
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.count <= 0:
        raise ValueError("--count must be positive")
    if args.dim <= 0:
        raise ValueError("--dim must be positive")
    if not 0.0 <= args.hot_share <= 1.0:
        raise ValueError("--hot-share must be between 0 and 1")

    query_count, query_dim = read_header(args.queries, "query file")
    gt_count, gt_k = read_header(args.deep_gt, "deep ground-truth file")
    if query_dim != args.dim:
        raise ValueError(f"query dimension {query_dim} != configured DIM {args.dim}")
    if gt_count != query_count:
        raise ValueError(
            f"deep GT has {gt_count} rows but query file has {query_count} rows"
        )
    if args.hot_set_size <= 0 or args.hot_set_size > query_count:
        raise ValueError(
            f"--hot-set-size must be between 1 and {query_count}"
        )
    if args.count > 2**31 - 1:
        raise ValueError("--count exceeds the signed int32 .bin header limit")

    rng = random.Random(args.seed)
    hot_query_ids = rng.sample(range(query_count), args.hot_set_size)
    hot_ids = set(hot_query_ids)
    cold_ids = [i for i in range(query_count) if i not in hot_ids]
    hot_request_count = round(args.count * args.hot_share)
    if hot_request_count < args.count and not cold_ids:
        raise ValueError("hot set covers all source queries but hot-share is below 1")

    trace_ids = [rng.choice(hot_query_ids) for _ in range(hot_request_count)]
    trace_ids.extend(rng.choice(cold_ids)
                     for _ in range(args.count - hot_request_count))
    rng.shuffle(trace_ids)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    query_out = args.out_dir / "queries.bin"
    gt_out = args.out_dir / f"deep_gt{gt_k}.bin"
    index_out = args.out_dir / "source_query_indices.u32"
    query_row_size = query_dim * SUPPORTED_TYPES[args.data_type]
    gt_ids_size = gt_k * 4
    gt_dists_size = gt_k * 4
    # compute_groundtruth stores each output column contiguously across all
    # queries: [header][all IDs][all distances][all tags]. A query's IDs and
    # distances therefore live in separate regions of the file.
    gt_ids_base = HEADER.size
    gt_dists_base = HEADER.size + gt_count * gt_ids_size

    with args.queries.open("rb") as query_src, args.deep_gt.open("rb") as gt_src:
        expected_query_size = HEADER.size + query_count * query_row_size
        expected_gt_size = HEADER.size + gt_count * gt_k * 12
        if args.queries.stat().st_size < expected_query_size:
            raise ValueError(f"query file is shorter than its header declares: {args.queries}")
        if args.deep_gt.stat().st_size < expected_gt_size:
            raise ValueError(f"deep GT is shorter than its header declares: {args.deep_gt}")

        with query_out.open("wb") as out_queries:
            out_queries.write(HEADER.pack(args.count, query_dim))
            for query_id in trace_ids:
                copy_record(query_src, out_queries,
                            HEADER.size + query_id * query_row_size,
                            query_row_size, args.queries)

        # Stream separate columns to temporary files, then compose the standard
        # ids / distances / tags output layout without holding the trace in RAM.
        with tempfile.TemporaryFile() as ids_tmp, tempfile.TemporaryFile() as dists_tmp:
            for query_id in trace_ids:
                copy_record(gt_src, ids_tmp,
                            gt_ids_base + query_id * gt_ids_size,
                            gt_ids_size, args.deep_gt)
                copy_record(gt_src, dists_tmp,
                            gt_dists_base + query_id * gt_dists_size,
                            gt_dists_size, args.deep_gt)
            with gt_out.open("wb") as out_gt:
                out_gt.write(HEADER.pack(args.count, gt_k))
                ids_tmp.seek(0)
                shutil.copyfileobj(ids_tmp, out_gt)
                dists_tmp.seek(0)
                shutil.copyfileobj(dists_tmp, out_gt)
                ids_tmp.seek(0)
                shutil.copyfileobj(ids_tmp, out_gt)  # tags duplicate ids

    with index_out.open("wb") as out_indices:
        for query_id in trace_ids:
            out_indices.write(struct.pack("<I", query_id))

    metadata = {
        "source_queries": str(args.queries.resolve()),
        "source_deep_groundtruth": str(args.deep_gt.resolve()),
        "query_count": args.count,
        "source_query_count": query_count,
        "hot_set_size": args.hot_set_size,
        "hot_share": args.hot_share,
        "hot_request_count": hot_request_count,
        "seed": args.seed,
        "dimension": query_dim,
        "data_type": args.data_type,
        "groundtruth_k": gt_k,
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))
    print(f"Generated queries: {query_out}")
    print(f"Generated deep GT: {gt_out}")


if __name__ == "__main__":
    main()
