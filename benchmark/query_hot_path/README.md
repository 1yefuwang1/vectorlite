# Query hot-path A/B benchmark

Paired measurement of DiskANN `knn_search` latency between two built extension
artifacts. Stdlib only (no numpy); deterministic fixture and query data.

Requires a Python whose `sqlite3` module supports `enable_load_extension`
(the repository's CI uses CPython 3.14); the script exits with a clear message
instead of failing obscurely if it does not.

```bash
# build the extension(s) first, e.g. cmake --build build/release
python3 ab_benchmark.py build --db /tmp/f20k.db --n 20000 --dim 128 \
    --extension "$PWD/build/release/vectorlite/vectorlite.so"
python3 ab_benchmark.py compare --db /tmp/f20k.db \
    --baseline /path/to/baseline/vectorlite.so \
    --candidate "$PWD/build/release/vectorlite/vectorlite.so" \
    --cells unfiltered_L100,unfiltered_L64,exact_rowid,exact_512,small_in,empty_route \
    --pairs 5
```

`compare` interleaves A/B order across pairs, reports the median of per-pair
medians, and records whether the ordered `(rowid, f32-bits)` rows match for every
pair. Protocol: k=10, `cache_size=-65536`, `synchronous=FULL`, `mmap_size=0`,
rotating query vectors after 100 warm-ups.

Used by [the query hot-path batching plan](../../plans/2026-12-11-query-hot-path-batching/plan.md);
results recorded in [results.md](../../plans/2026-12-11-query-hot-path-batching/results.md).
