#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd "$(dirname "$0")/../.." && pwd)"
test_binary="$(mktemp "${TMPDIR:-/tmp}/bufann-mini-pages.XXXXXX")"
trap 'rm -f "$test_binary"' EXIT
compiler_flags=(-std=c++17 -pthread -Wall -Wextra -Werror -g -O1)
if [[ -n "${SANITIZE:-}" ]]; then
    compiler_flags+=("-fsanitize=${SANITIZE}" -fno-omit-frame-pointer)
fi
"${CXX:-c++}" "${compiler_flags[@]}" -I"$repo_dir/include" \
    "$repo_dir/tests/mini_pages/mini_page_tests.cpp" \
    "$repo_dir/src/bufann/buffer_pool_stats.cpp" \
    "$repo_dir/src/bufann/circular_mini_page_arena.cpp" \
    "$repo_dir/src/bufann/heap_page_io.cpp" \
    "$repo_dir/src/bufann/mini_page_buffer_pool.cpp" -o "$test_binary"
"$test_binary"
