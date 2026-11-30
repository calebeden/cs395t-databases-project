#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd "$(dirname "$0")/../.." && pwd)"
# Point this at the BufANN-CS395T directory of a baseline checkout to compare it
# using exactly the same workload/compiler options and 100% admission.
source_dir="${BUFANN_SOURCE_DIR:-$repo_dir}"
benchmark_binary="$(mktemp "${TMPDIR:-/tmp}/bufann-mini-bench.XXXXXX")"
trap 'rm -f "$benchmark_binary"' EXIT
"${CXX:-c++}" -std=c++17 -pthread -O3 -DNDEBUG -Wall -Wextra -Werror \
    -I"$source_dir/include" "$repo_dir/tests/mini_pages/mini_page_bench.cpp" \
    "$source_dir/src/bufann/buffer_pool_stats.cpp" \
    "$source_dir/src/bufann/circular_mini_page_arena.cpp" \
    "$source_dir/src/bufann/heap_page_io.cpp" \
    "$source_dir/src/bufann/mini_page_buffer_pool.cpp" -o "$benchmark_binary"
"$benchmark_binary"
