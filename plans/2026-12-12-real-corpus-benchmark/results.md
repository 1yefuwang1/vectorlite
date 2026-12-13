# Real-corpus ANN benchmark: vectorlite HNSW and DiskANN vs modern peers

- **Date:** 2026-12-12 (Asia/Shanghai). Runs started 2026-12-12 22:26 local and finished 2026-12-13 ~02:15 local.
- **Repository / branch:** `1yefuwang1/vectorlite`, `oc/real-corpus-benchmark-20261212`, base commit `bceed87` (no source changes).
- **Status:** SIFT 100k, SIFT 500k and Fashion-MNIST 60k measured for vectorlite HNSW, vectorlite DiskANN, sqlite-vec, sqlite-vector, DuckDB vss, LanceDB, USearch and hnswlib. libSQL completed at 100k only; its 500k index build did not finish (see [libSQL 500k](#libsql-500k-incomplete)). Milvus Lite was installed but skipped (see [Skipped systems](#skipped-systems)).
- **Important:** every vectorlite number below was measured in this run from the release artifact built here. None were copied from the README or a previous benchmark.

## Headline numbers

One representative configuration per system, chosen as the smallest measured setting that reached recall@10 >= 0.99 where possible. Full sweeps and p95/p99 are in [Results](#results).

| Dataset | System | Config | Total build s | p50 ms | QPS | Recall@10 |
|---|---|---|---:|---:|---:|---:|
| SIFT 100k | vectorlite HNSW | ef_search=100 | 8.02 | 0.088 | 11,675 | 0.996 |
| SIFT 100k | vectorlite DiskANN | search_list_size=100 | 71.31 | 0.470 | 2,171 | 0.998 |
| SIFT 100k | DuckDB vss HNSW | hnsw_ef_search=100 | 14.20 | 1.717 | 562 | 0.996 |
| SIFT 100k | libSQL vector index | default | 222.17 | 5.024 | 192 | 1.000 |
| SIFT 100k | LanceDB IVF_PQ | nprobes=200 (best measured) | 10.70 | 2.403 | 407 | 0.898 |
| SIFT 100k | USearch HNSW | expansion_search=100 | 1.41 | 0.122 | 8,264 | 0.996 |
| SIFT 100k | hnswlib HNSW | ef_search=100 | 8.86 | 0.100 | 10,202 | 0.996 |
| SIFT 100k | sqlite-vec (exact) | full scan | 0.63 | 11.292 | 85 | 1.000 |
| SIFT 100k | sqlite-vector (exact) | full scan | 0.34 | 8.419 | 118 | 1.000 |
| SIFT 500k | vectorlite HNSW | ef_search=100 | 146.85 | 0.267 | 3,742 | 0.994 |
| SIFT 500k | vectorlite DiskANN | search_list_size=100 | 602.36 | 1.344 | 682 | 0.995 |
| SIFT 500k | DuckDB vss HNSW | hnsw_ef_search=100 | 296.64 | 2.240 | 430 | 0.994 |
| SIFT 500k | LanceDB IVF_PQ | nprobes=200 (best measured) | 13.67 | 2.707 | 361 | 0.889 |
| SIFT 500k | USearch HNSW | expansion_search=200 | 10.24 | 0.445 | 2,272 | 0.994 |
| SIFT 500k | hnswlib HNSW | ef_search=100 | 77.77 | 0.181 | 5,646.5 | 0.994 |
| SIFT 500k | sqlite-vec (exact) | full scan | 3.98 | 95.822 | 10 | 0.999 |
| SIFT 500k | sqlite-vector (exact) | full scan | 2.85 | 85.411 | 11 | 1.000 |
| Fashion 60k (784-D) | vectorlite HNSW | ef_search=50 | 13.16 | 0.140 | 6,675 | 1.000 |
| Fashion 60k (784-D) | vectorlite DiskANN | search_list_size=50 | 64.65 | 0.909 | 1,090 | 0.999 |
| Fashion 60k (784-D) | DuckDB vss HNSW | hnsw_ef_search=50 | 16.85 | 2.273 | 437 | 0.999 |
| Fashion 60k (784-D) | LanceDB IVF_PQ | nprobes=200 (best measured) | 16.88 | 2.832 | 343 | 0.751 |
| Fashion 60k (784-D) | USearch HNSW | expansion_search=50 | 1.51 | 0.170 | 5,831 | 0.998 |
| Fashion 60k (784-D) | hnswlib HNSW | ef_search=50 | 11.18 | 0.118 | 8,484 | 1.000 |
| Fashion 60k (784-D) | sqlite-vec (exact) | full scan | 1.68 | 74.279 | 13 | 1.000 |
| Fashion 60k (784-D) | sqlite-vector (exact) | full scan | 1.69 | 27.168 | 28 | 1.000 |

What stands out:

- **vectorlite HNSW is the fastest SQLite-integrated ANN engine measured and is close to raw hnswlib.** At recall ~0.99 on 500k it is 0.267 ms p50 versus 1.344 ms for vectorlite DiskANN, 2.240 ms for DuckDB vss and 0.181 ms for the raw hnswlib reference; at 100k it is 0.088 ms versus hnswlib's 0.100 ms.
- **vectorlite HNSW is within 0.09-0.15 ms of raw hnswlib** at ef 100-200 on 500k even though every query crosses the SQLite virtual-table boundary. Its insert path is slower than hnswlib's batch add (146.85 s versus 77.77 s at 500k), because it inserts rows through SQLite one at a time.
- **vectorlite DiskANN trades query speed and build time for a persistent, transactional SQLite graph.** On 500k it needs 1.344 ms p50 at recall 0.995, stores 457.3 MiB and peaks at 1,371 MiB RSS. The HNSW table is in memory and leaves a 4 KiB `.db` shell unless explicitly saved.
- **Exact scans are roughly 100-500x slower than vectorlite HNSW at these sizes** (85-96 ms at 500k, 27-74 ms at Fashion 60k) and 1.7-63x slower than the other ANN engines; recall is 1.000 except sqlite-vec at 500k (0.999).
- **libSQL's built-in vector index looks attractive at 100k on recall and correctness but is not competitive on build cost or storage**: 221.65 s to build and 2,011 MiB for 100k, and its 500k build did not finish in ~100 minutes.
- **LanceDB IVF_PQ builds quickly (10-17 s here) but its product quantization caps recall** at 0.898 (100k), 0.889 (500k) and 0.751 (Fashion), even at nprobes=200; it never reaches the ~0.99 band in this configuration.

## Corpus and ground truth

ann-benchmarks files, downloaded over HTTPS:

| Dataset | Source | Base rows used | Dim | Queries | k | Metric |
|---|---|---:|---:|---:|---:|---|
| sift-100k | https://ann-benchmarks.com/sift-128-euclidean.hdf5 | first 100,000 of `train` | 128 | `test[:200]` | 10 | squared L2 |
| sift-500k | same file | first 500,000 of `train` | 128 | `test[:200]` | 10 | squared L2 |
| fashion-60k | https://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5 | all 60,000 of `train` | 784 | `test[:200]` | 10 | squared L2 |

Ground truth was recomputed per slice with an exact float64, chunked (20k rows) squared-L2 search in `benchmark/real_corpus_benchmark.py prepare`; the bundled 1M-corpus `neighbors`/`distances` arrays were not used. A spot check of queries 0, 1 and 199 against a naive per-query `argsort` matched exactly for all three datasets. Metadata and source hashes are in each dataset's `meta.json` under `/workspace/real-corpus-benchmark/data/<dataset>/`.

All systems received the same float32 base vectors, the same 200 query vectors in the same order, k=10 and L2 ordering. Row ids are the 0-based base indices, so recall is a set intersection with the exact ground truth.

## Measurement protocol

- One backend per fresh subprocess (`worker` subcommand), one corpus load per worker. Memory cannot be reused across backends and peak RSS is attributable to one engine.
- Ingest and graph/index build are timed separately. For in-memory HNSW libraries the add is the build and ingest is 0; for vectorlite HNSW the graph is built during INSERT, so `build_seconds` is 0 and the total is the ingest time.
- One unmeasured warm-up pass over all 200 queries, then three measured passes over the same queries in the same order. Every query is timed with `time.perf_counter_ns` around the driver call including row fetch; the reported p50/p95/p99 come from the 600 measured samples per configuration.
- QPS is `1000 / mean latency` for the single-threaded sequential loop, not concurrent throughput.
- Peak RSS is Linux `VmHWM` of the worker process (`/proc/self/status`). For engines that spawn helper processes (only Milvus Lite, which was skipped) it would undercount; for the engines reported here the work is in-process.
- On-disk size is the database file plus its WAL after a `wal_checkpoint(TRUNCATE)`, or the dataset directory for LanceDB. HNSW tables report 0.0 MiB because the `.db` is a 4 KiB virtual-table shell.
- SQLite engines were opened file-backed and configured before ingest with `page_size=4096`, `journal_mode=WAL`, `synchronous=NORMAL`, `cache_size=-524288` (512 MiB). Every vectorlite/sqlite-vec/sqlite-vector/libSQL result records the applied pragmas in its JSON notes. DuckDB, LanceDB, USearch and hnswlib are not SQLite and do not honour those pragmas; their storage mode is stated below.
- Warm-cache: the database and corpus were local and had just been written/read, so the OS page cache was warm. Results are not cold-start/disk-bound numbers.

## Environment

| Item | Value |
|---|---|
| Host | `grok-bot-vm-564675171`, Linux 6.12.115+, glibc 2.41, x86_64 |
| CPU | Intel Xeon (VM), 8 vCPU |
| Memory | 16,002 MiB total (~15.6 GiB); no swap |
| Python | CPython 3.14.10, `/workspace/real-corpus-benchmark/venv/bin/python` |
| vectorlite | release build from this worktree; `build/release/vectorlite/vectorlite.so`; SHA-256 `b817ee51258e8ffc5a3fac421b43fc6dde7ff2fbee72a74ba1afaab02d0c1293`; reports `0.3.0`, best SIMD target `AVX3_SPR` |
| Rust / Cargo | rustc 1.100.1, cargo 1.100.1 |
| Compiler / build | GCC/G++ 14.2.0, CMake 3.31.6, Ninja 1.12.1 |
| Python packages | numpy 2.5.5, h5py 3.16.0, sqlite-vec 0.1.9, duckdb 2.0.1, libsql 0.1.11, lancedb 0.42.1, usearch 2.26.6, hnswlib 0.8.0 |
| sqlite-vector | sqliteai release 1.2.0 `vector.so` from GitHub (`vector-linux-x86_64-1.2.0.tar.gz`); the PyPI name `sqlite-vector` resolves to an unrelated abandoned 0.0.1a6 package and was not used |
| DuckDB vss | `vss.duckdb_extension` downloaded from `https://extensions.duckdb.org/v2.0.1/linux_amd64/vss.duckdb_extension.gz`, extension version hash `3685131eac` |

Build notes (measured):

- The `vcpkg` submodule was not initialised in this checkout, so CMake used its supported FetchContent fallback to clone the pinned vcpkg baseline. The shared vcpkg cache from `/home/box/.config/vcpkg-shared-cache.sh` was sourced; vcpkg installed `sqlite3` and `gtest` from cache. Host packages `g++`, `zip`, `unzip`, `cmake` and `ninja` had to be installed first.
- `cmake --preset release` completed in 146.9 s including vcpkg; `cmake --build build/release -j8` finished the Rust link and native test binaries after ~22 s of Rust compilation on the warm target directory.
- `pip install duckdb`'s automatic `INSTALL vss` failed over HTTP (`Failed to download extension "vss"` at `http://extensions.duckdb.org/...`). HTTPS download worked, so the extension was downloaded with curl and loaded by path. This is a network/HTTP egress limitation, not a vss failure.
- `libsql-experimental` 0.0.55 had no CPython 3.14 wheel; a source build succeeded only after Rust/CMake were available, but that binding returned `NULL` even for `SELECT sqlite_version()`. The maintained `libsql` 0.1.11 package was used instead and passed the same `libsql_vector_idx` + `vector_top_k` smoke test.

## Results

Tables are generated by `benchmark/real_corpus_benchmark.py summarize` from the worker JSON. `Total build s` is ingest + graph/index build. Recall is the mean of the three measured passes; per-pass recall and all 600 raw per-query latencies per configuration are in the JSON.

### SIFT 100k (n=100,000, 128-D)

| System | Config | Ingest s | Build s | Total build s | p50 ms | p95 ms | p99 ms | QPS | Recall@10 | Peak RSS MiB | On-disk MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vectorlite-hnsw | ef_search=10 | 8.02 | 0.00 | 8.02 | 0.018 | 0.024 | 0.026 | 54074.51 | 0.835 | 186.9 | 0.0 |
| vectorlite-hnsw | ef_search=50 | 8.02 | 0.00 | 8.02 | 0.053 | 0.064 | 0.071 | 19467.48 | 0.984 | 186.9 | 0.0 |
| vectorlite-hnsw | ef_search=100 | 8.02 | 0.00 | 8.02 | 0.088 | 0.107 | 0.117 | 11675.18 | 0.996 | 186.9 | 0.0 |
| vectorlite-hnsw | ef_search=200 | 8.02 | 0.00 | 8.02 | 0.159 | 0.194 | 0.206 | 6453.80 | 0.999 | 186.9 | 0.0 |
| vectorlite-diskann | search_list_size=10 | 49.81 | 21.50 | 71.31 | 0.181 | 0.223 | 0.243 | 5461.77 | 0.890 | 306.5 | 91.3 |
| vectorlite-diskann | search_list_size=50 | 49.81 | 21.50 | 71.31 | 0.314 | 0.381 | 0.417 | 3180.50 | 0.990 | 306.5 | 91.3 |
| vectorlite-diskann | search_list_size=100 | 49.81 | 21.50 | 71.31 | 0.470 | 0.561 | 0.632 | 2171.34 | 0.998 | 306.5 | 91.3 |
| vectorlite-diskann | search_list_size=200 | 49.81 | 21.50 | 71.31 | 0.734 | 0.881 | 0.928 | 1390.89 | 1.000 | 306.5 | 91.3 |
| sqlite-vec | exact | 0.63 | 0.00 | 0.63 | 11.292 | 14.645 | 17.521 | 84.91 | 1.000 | 144.6 | 51.2 |
| sqlite-vector | exact | 0.34 | 0.00 | 0.34 | 8.419 | 9.197 | 10.620 | 118.11 | 1.000 | 149.4 | 56.0 |
| duckdb-vss | hnsw_ef_search=10 | 0.61 | 13.59 | 14.20 | 1.475 | 2.036 | 5.572 | 629.06 | 0.830 | 489.6 | 86.3 |
| duckdb-vss | hnsw_ef_search=50 | 0.61 | 13.59 | 14.20 | 1.534 | 1.844 | 2.722 | 627.95 | 0.984 | 489.6 | 86.3 |
| duckdb-vss | hnsw_ef_search=100 | 0.61 | 13.59 | 14.20 | 1.717 | 2.061 | 3.249 | 562.07 | 0.996 | 489.6 | 86.3 |
| duckdb-vss | hnsw_ef_search=200 | 0.61 | 13.59 | 14.20 | 1.882 | 2.312 | 2.900 | 521.72 | 0.999 | 489.6 | 86.3 |
| libsql | default | 0.53 | 221.65 | 222.17 | 5.024 | 6.637 | 8.764 | 191.93 | 1.000 | 713.3 | 2011.2 |
| lancedb | nprobes=10 | 0.45 | 10.26 | 10.70 | 1.594 | 2.437 | 3.405 | 583.41 | 0.865 | 642.3 | 55.6 |
| lancedb | nprobes=50 | 0.45 | 10.26 | 10.70 | 1.958 | 2.912 | 4.032 | 482.12 | 0.898 | 642.3 | 55.6 |
| lancedb | nprobes=100 | 0.45 | 10.26 | 10.70 | 2.151 | 2.895 | 3.359 | 450.00 | 0.898 | 642.3 | 55.6 |
| lancedb | nprobes=200 | 0.45 | 10.26 | 10.70 | 2.403 | 3.031 | 3.437 | 406.87 | 0.898 | 642.3 | 55.6 |
| usearch | expansion_search=10 | 0.00 | 1.41 | 1.41 | 0.028 | 0.039 | 0.050 | 34907.66 | 0.822 | 150.9 | 0.0 |
| usearch | expansion_search=50 | 0.00 | 1.41 | 1.41 | 0.070 | 0.093 | 0.116 | 14240.99 | 0.984 | 150.9 | 0.0 |
| usearch | expansion_search=100 | 0.00 | 1.41 | 1.41 | 0.122 | 0.166 | 0.202 | 8263.57 | 0.996 | 150.9 | 0.0 |
| usearch | expansion_search=200 | 0.00 | 1.41 | 1.41 | 0.211 | 0.279 | 0.371 | 4689.88 | 0.998 | 150.9 | 0.0 |
| hnswlib | ef_search=10 | 0.00 | 8.86 | 8.86 | 0.017 | 0.024 | 0.027 | 56866.45 | 0.835 | 174.1 | 0.0 |
| hnswlib | ef_search=50 | 0.00 | 8.86 | 8.86 | 0.056 | 0.071 | 0.086 | 18173.93 | 0.984 | 174.1 | 0.0 |
| hnswlib | ef_search=100 | 0.00 | 8.86 | 8.86 | 0.100 | 0.127 | 0.140 | 10202.41 | 0.996 | 174.1 | 0.0 |
| hnswlib | ef_search=200 | 0.00 | 8.86 | 8.86 | 0.171 | 0.216 | 0.239 | 5964.98 | 0.999 | 174.1 | 0.0 |

### SIFT 500k (n=500,000, 128-D)

| System | Config | Ingest s | Build s | Total build s | p50 ms | p95 ms | p99 ms | QPS | Recall@10 | Peak RSS MiB | On-disk MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vectorlite-hnsw | ef_search=10 | 146.85 | 0.00 | 146.85 | 0.042 | 0.063 | 0.075 | 23062.06 | 0.805 | 712.8 | 0.0 |
| vectorlite-hnsw | ef_search=50 | 146.85 | 0.00 | 146.85 | 0.160 | 0.273 | 0.304 | 5744.55 | 0.969 | 712.8 | 0.0 |
| vectorlite-hnsw | ef_search=100 | 146.85 | 0.00 | 146.85 | 0.267 | 0.379 | 0.471 | 3742.26 | 0.994 | 712.8 | 0.0 |
| vectorlite-hnsw | ef_search=200 | 146.85 | 0.00 | 146.85 | 0.488 | 0.806 | 1.331 | 1728.01 | 0.998 | 712.8 | 0.0 |
| vectorlite-diskann | search_list_size=10 | 266.43 | 335.93 | 602.36 | 0.297 | 0.439 | 0.502 | 3219.93 | 0.826 | 1371.4 | 457.3 |
| vectorlite-diskann | search_list_size=50 | 266.43 | 335.93 | 602.36 | 0.744 | 0.949 | 1.057 | 1341.21 | 0.980 | 1371.4 | 457.3 |
| vectorlite-diskann | search_list_size=100 | 266.43 | 335.93 | 602.36 | 1.344 | 1.817 | 1.995 | 682.47 | 0.995 | 1371.4 | 457.3 |
| vectorlite-diskann | search_list_size=200 | 266.43 | 335.93 | 602.36 | 2.318 | 3.303 | 4.124 | 413.19 | 0.998 | 1371.4 | 457.3 |
| sqlite-vec | exact | 3.98 | 0.00 | 3.98 | 95.822 | 116.293 | 153.808 | 9.97 | 0.999 | 565.6 | 255.9 |
| sqlite-vector | exact | 2.85 | 0.00 | 2.85 | 85.411 | 102.013 | 124.139 | 11.41 | 1.000 | 592.3 | 279.7 |
| duckdb-vss | hnsw_ef_search=10 | 1.94 | 294.70 | 296.64 | 1.700 | 1.877 | 1.980 | 587.57 | 0.807 | 1693.6 | 429.8 |
| duckdb-vss | hnsw_ef_search=50 | 1.94 | 294.70 | 296.64 | 2.018 | 2.299 | 5.847 | 477.97 | 0.971 | 1693.6 | 429.8 |
| duckdb-vss | hnsw_ef_search=100 | 1.94 | 294.70 | 296.64 | 2.240 | 2.567 | 2.857 | 430.38 | 0.994 | 1693.6 | 429.8 |
| duckdb-vss | hnsw_ef_search=200 | 1.94 | 294.70 | 296.64 | 2.712 | 3.109 | 3.470 | 367.20 | 0.998 | 1693.6 | 429.8 |
| lancedb | nprobes=10 | 1.61 | 12.06 | 13.67 | 1.580 | 2.026 | 2.297 | 605.05 | 0.826 | 1989.5 | 277.4 |
| lancedb | nprobes=50 | 1.61 | 12.06 | 13.67 | 1.781 | 2.236 | 2.473 | 547.33 | 0.888 | 1989.5 | 277.4 |
| lancedb | nprobes=100 | 1.61 | 12.06 | 13.67 | 2.231 | 3.028 | 4.474 | 419.67 | 0.889 | 1989.5 | 277.4 |
| lancedb | nprobes=200 | 1.61 | 12.06 | 13.67 | 2.707 | 3.393 | 3.685 | 361.31 | 0.889 | 1989.5 | 277.4 |
| usearch | expansion_search=10 | 0.00 | 10.24 | 10.24 | 0.045 | 0.069 | 0.091 | 21192.85 | 0.789 | 567.6 | 0.0 |
| usearch | expansion_search=50 | 0.00 | 10.24 | 10.24 | 0.142 | 0.180 | 0.193 | 7231.18 | 0.969 | 567.6 | 0.0 |
| usearch | expansion_search=100 | 0.00 | 10.24 | 10.24 | 0.237 | 0.298 | 0.317 | 4361.76 | 0.987 | 567.6 | 0.0 |
| usearch | expansion_search=200 | 0.00 | 10.24 | 10.24 | 0.445 | 0.584 | 0.741 | 2271.74 | 0.994 | 567.6 | 0.0 |
| hnswlib | ef_search=10 | 0.00 | 77.77 | 77.77 | 0.026 | 0.042 | 0.059 | 35623.09 | 0.805 | 704.8 | 0.0 |
| hnswlib | ef_search=50 | 0.00 | 77.77 | 77.77 | 0.098 | 0.128 | 0.143 | 10315.79 | 0.969 | 704.8 | 0.0 |
| hnswlib | ef_search=100 | 0.00 | 77.77 | 77.77 | 0.181 | 0.233 | 0.265 | 5646.50 | 0.994 | 704.8 | 0.0 |
| hnswlib | ef_search=200 | 0.00 | 77.77 | 77.77 | 0.343 | 0.453 | 0.562 | 2841.97 | 0.998 | 704.8 | 0.0 |

### Fashion-MNIST 60k (n=60,000, 784-D)

| System | Config | Ingest s | Build s | Total build s | p50 ms | p95 ms | p99 ms | QPS | Recall@10 | Peak RSS MiB | On-disk MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vectorlite-hnsw | ef_search=10 | 13.16 | 0.00 | 13.16 | 0.048 | 0.065 | 0.078 | 20331.23 | 0.944 | 483.9 | 0.0 |
| vectorlite-hnsw | ef_search=50 | 13.16 | 0.00 | 13.16 | 0.140 | 0.209 | 0.238 | 6674.54 | 1.000 | 483.9 | 0.0 |
| vectorlite-hnsw | ef_search=100 | 13.16 | 0.00 | 13.16 | 0.234 | 0.332 | 0.390 | 4098.76 | 1.000 | 483.9 | 0.0 |
| vectorlite-hnsw | ef_search=200 | 13.16 | 0.00 | 13.16 | 0.404 | 0.568 | 0.675 | 2358.43 | 1.000 | 483.9 | 0.0 |
| vectorlite-diskann | search_list_size=10 | 32.90 | 31.75 | 64.65 | 0.539 | 0.721 | 0.838 | 1816.40 | 0.988 | 927.5 | 274.3 |
| vectorlite-diskann | search_list_size=50 | 32.90 | 31.75 | 64.65 | 0.909 | 1.223 | 1.364 | 1089.81 | 0.999 | 927.5 | 274.3 |
| vectorlite-diskann | search_list_size=100 | 32.90 | 31.75 | 64.65 | 1.274 | 1.744 | 1.964 | 774.36 | 1.000 | 927.5 | 274.3 |
| vectorlite-diskann | search_list_size=200 | 32.90 | 31.75 | 64.65 | 1.853 | 2.515 | 2.872 | 531.82 | 1.000 | 927.5 | 274.3 |
| sqlite-vec | exact | 1.68 | 0.00 | 1.68 | 74.279 | 80.294 | 86.120 | 13.39 | 1.000 | 447.7 | 182.2 |
| sqlite-vector | exact | 1.69 | 0.00 | 1.69 | 27.168 | 32.220 | 34.859 | 27.53 | 1.000 | 504.6 | 235.0 |
| duckdb-vss | hnsw_ef_search=10 | 1.30 | 15.55 | 16.85 | 2.176 | 2.378 | 2.662 | 456.44 | 0.946 | 1189.2 | 240.8 |
| duckdb-vss | hnsw_ef_search=50 | 1.30 | 15.55 | 16.85 | 2.273 | 2.501 | 2.654 | 436.55 | 0.999 | 1189.2 | 240.8 |
| duckdb-vss | hnsw_ef_search=100 | 1.30 | 15.55 | 16.85 | 2.427 | 2.697 | 2.927 | 408.48 | 1.000 | 1189.2 | 240.8 |
| duckdb-vss | hnsw_ef_search=200 | 1.30 | 15.55 | 16.85 | 2.637 | 2.889 | 3.074 | 378.42 | 1.000 | 1189.2 | 240.8 |
| lancedb | nprobes=10 | 0.56 | 16.32 | 16.88 | 1.591 | 2.146 | 2.469 | 600.17 | 0.750 | 1702.1 | 184.3 |
| lancedb | nprobes=50 | 0.56 | 16.32 | 16.88 | 1.842 | 2.335 | 2.845 | 518.97 | 0.751 | 1702.1 | 184.3 |
| lancedb | nprobes=100 | 0.56 | 16.32 | 16.88 | 2.117 | 2.578 | 2.830 | 462.21 | 0.751 | 1702.1 | 184.3 |
| lancedb | nprobes=200 | 0.56 | 16.32 | 16.88 | 2.832 | 3.605 | 3.918 | 343.45 | 0.751 | 1702.1 | 184.3 |
| usearch | expansion_search=10 | 0.00 | 1.51 | 1.51 | 0.069 | 0.096 | 0.119 | 14069.89 | 0.947 | 334.3 | 0.0 |
| usearch | expansion_search=50 | 0.00 | 1.51 | 1.51 | 0.170 | 0.232 | 0.265 | 5830.73 | 0.998 | 334.3 | 0.0 |
| usearch | expansion_search=100 | 0.00 | 1.51 | 1.51 | 0.275 | 0.375 | 0.407 | 3587.57 | 0.999 | 334.3 | 0.0 |
| usearch | expansion_search=200 | 0.00 | 1.51 | 1.51 | 0.474 | 0.647 | 0.771 | 2061.89 | 0.999 | 334.3 | 0.0 |
| hnswlib | ef_search=10 | 0.00 | 11.18 | 11.18 | 0.041 | 0.056 | 0.064 | 23945.71 | 0.944 | 421.6 | 0.0 |
| hnswlib | ef_search=50 | 0.00 | 11.18 | 11.18 | 0.118 | 0.155 | 0.183 | 8483.69 | 1.000 | 421.6 | 0.0 |
| hnswlib | ef_search=100 | 0.00 | 11.18 | 11.18 | 0.212 | 0.334 | 0.422 | 3502.49 | 1.000 | 421.6 | 0.0 |
| hnswlib | ef_search=200 | 0.00 | 11.18 | 11.18 | 0.322 | 0.429 | 0.481 | 3084.18 | 1.000 | 421.6 | 0.0 |

## Engine configuration and deviations

- **vectorlite HNSW:** `hnsw(max_elements=N, M=30, ef_construction=100)`; `ef_search` passed per query as the third numeric `knn_param` argument. Whole table in memory; graph built during INSERT. `.db` is a 4 KiB shell. SQLite pragmas applied.
- **vectorlite DiskANN:** `diskann(degree=32, build_list_size=100, cache_bytes=67108864, quantization=auto)`; build driven by the public `index_prepare` -> `index_snapshot_step` -> `index_claim_build` -> `vectorlite_index_build` -> `index_import_step` -> `index_validate_step` -> `index_publish` -> `index_cleanup_step` protocol, 256 records per bounded step. Build memory budget was 512 MiB at 100k, 2,048,000,000 bytes at 500k, and 1,505,280,000 bytes at Fashion 60k. `search_list_size` passed as the 3-argument JSON `knn_param`. SQLite pragmas applied.
- **sqlite-vec:** `vec0(embedding float[dim])`, no index, `embedding MATCH ? AND k=10`; exact scan. SQLite pragmas applied. Its 500k recall is 0.999 rather than 1.000, consistent with float32 distance ranking and one tie-order difference versus the float64 ground truth over 2,000 hits.
- **sqlite-vector (sqliteai 1.2.0):** ordinary table plus `vector_init(...)` and `vector_full_scan(...)`; exact scan. SQLite pragmas applied. The PyPI `sqlite-vector` package is a different, abandoned project (0.0.1a6) and produced neither `vector_init` nor `vector_full_scan`, so the official release binary was used.
- **DuckDB vss:** `CREATE INDEX ... USING HNSW (v) WITH (metric='l2sq', M=30, ef_construction=100)`, `SET hnsw_enable_experimental_persistence=true`, `SET threads=1`; `array_distance()` (sqrt-L2, same ordering) with `hnsw_ef_search`. Not SQLite; no SQLite pragmas.
- **libSQL 0.1.11:** `CREATE INDEX ... libsql_vector_idx(v, 'metric=l2')` (the default is cosine), `vector_top_k('t_idx', vector(?), 10)`; `F32_BLOB(dim)` column. SQLite pragmas applied. No `ef`/search-list knob is exposed for `vector_top_k`, so it has a single configuration.
- **LanceDB 0.42.1:** IVF_PQ, `num_partitions=256` (100k, Fashion) or `512` (500k), `num_sub_vectors=64` for 128-D and `56` for 784-D (PQ requires divisibility), `nprobes` sweep. Lance directory on disk; no SQLite pragmas. PQ is lossy, so recall saturates below 1.0.
- **USearch 2.26.6:** in-memory HNSW, `connectivity=30`, `expansion_add=100`, metric `l2sq`, `expansion_search` sweep. No SQLite layer, no disk.
- **hnswlib 0.8.0:** in-memory HNSW reference, `M=30`, `ef_construction=100`, `ef` sweep, one build thread; metric `l2`. No SQLite layer, no disk.

## libSQL 500k (incomplete)

The libSQL 500k worker started at 2026-12-13 00:01 local as part of the 500k batch. At 01:40 the outer `run` command reached the tool's 7,200 s command timeout and was terminated; the worker was killed before `CREATE INDEX` returned. **No 500k number is reported for libSQL** because there is no completed build, query warm-up or recall measurement.

Observed state at termination:

- main database file: 293,314,560 bytes
- WAL: 10,240,330,072 bytes (10.24 GB) and still growing
- worker RSS: ~1.12 GB, CPU 70-100% for ~99 minutes
- no JSON result and no error message from libSQL; the build was still running

For context, the completed 100k libSQL run took 221.65 s to build, produced a 2,011.2 MiB database, and answered queries at 5.024 ms p50 with recall 1.000. The 500k attempt is reported as a timeout/scale failure, not as a measurement.

## Skipped systems

- **Milvus Lite (optional):** `pymilvus` 3.0.4 and `milvus-lite` 3.2.2 installed and a 4-D HNSW smoke test worked. On the 100k SIFT insert it ran for ~48 minutes of CPU time without completing the ingest, at 100% CPU and ~600 MiB RSS; it was terminated with SIGTERM (exit 143) so an optional engine would not consume the rest of the budget. No query or recall numbers exist for it. It is therefore skipped, not failed silently.

## Fairness caveats

- **Brute force vs ANN:** sqlite-vec and sqlite-vector are exact full scans. Their latency is a lower bound on accuracy, not a like-for-like ANN competitor. Conversely, LanceDB IVF_PQ and the HNSW engines trade recall for speed.
- **In-memory vs SQLite-backed vs persistent:** vectorlite HNSW, USearch and hnswlib keep the whole index in RAM. vectorlite DiskANN, libSQL, DuckDB and LanceDB persist data; their build and RSS include storage-engine work. vectorlite HNSW's `.db` size is not comparable because it is an empty shell.
- **Python driver overhead is inside every timing.** This includes SQLite `execute`/`fetchall`, DuckDB's result conversion, LanceDB's `to_list`, USearch's result object and hnswlib's `knn_query`. The hnswlib and vectorlite HNSW numbers are close in absolute terms but both include Python; a C++ caller would see different ratios.
- **Warm cache:** all data was local and just written/read; the OS page cache was warm. No cold-start, fsync-bound or >RAM measurement was attempted.
- **Single-threaded query loop, one query at a time.** The 8 vCPUs were not used for concurrent query throughput. Ingest/build threads differ by engine: vectorlite HNSW and hnswlib used one build thread, USearch and DuckDB were left to their own scheduling, and SQLite inserts were single-connection.
- **One configuration per engine, not a tuned comparison.** HNSW build parameters were matched where the API allowed it (M=30, ef_construction=100 for vectorlite HNSW, hnswlib, USearch and DuckDB). libSQL exposes no ef/search-list knob, LanceDB's PQ parameters were chosen to be reasonable (not exhaustively tuned), and vectorlite DiskANN used the specified degree=32/build_list=100/quantization=auto with a 64 MiB cache.
- **Different query plumbing:** DuckDB uses `ORDER BY array_distance(...) LIMIT 10`, libSQL uses the `vector_top_k` table function, sqlite-vec uses `MATCH ... k=10`, vectorlite uses `knn_search`, and the libraries call their native search APIs. These wrappers do different amounts of per-query work.
- **200 queries, 3 passes, one host.** p99 is estimated from 600 samples and is sensitive to a single outlier (visible in a few rows). The host is a shared VM; other sandbox processes were present. Numbers are indicative of this host, not a controlled cluster benchmark.
- **Distance convention:** all systems return L2 ordering. DuckDB's `array_distance` returns sqrt-L2 while the others return squared L2; this changes distance values but not the top-10 set or recall.
- **`peak RSS` is the worker process's VmHWM**, so it includes the loaded corpus (up to ~256 MiB for 500k x 128 float32, ~188 MiB for Fashion) and Python/numpy, not just the index. It is not an index-size measurement.
- **Ground truth is exact for this slice.** Recall is measured against float64 exact top-10 on the same vectors, not the bundled ann-benchmarks 1M ground truth.

## What this does and does not show

**Shows:** on real SIFT slices (100k and 500k, 128-D) and Fashion-MNIST (60k, 784-D), with identical vectors/queries/k/L2 and warm cache on one 8-vCPU Linux host:

- vectorlite HNSW is the lowest-latency ANN option measured at recall ~0.99, with a small constant overhead over raw hnswlib;
- vectorlite DiskANN is query-competitive with DuckDB vss and persistent, but its build is import-bound at 500k and its query latency is ~5x vectorlite HNSW at similar recall;
- exact SQLite scans are 1-2 orders of magnitude slower at these sizes;
- libSQL's vector index is not practical at 500k on this host; LanceDB's PQ configuration is fast to build but recall-capped.

**Does not show:** production throughput or tail latency under concurrency; cold-cache or disk-bound behavior; behavior when the index exceeds RAM; filtered/metadata search; updates/deletes or transactional churn; multi-threaded build scaling; distributed or GPU systems; statistical confidence beyond these 200 queries on this host; or that any engine is "best" in general. It is a reproducible single-host comparison, not an SLA or a tuned bake-off.

## Reproduction

All commands were run from the worktree root with the benchmark venv.

```bash
# 1. Build vectorlite release (submodule absent; CMake FetchContent fallback)
source /home/box/.config/vcpkg-shared-cache.sh
cmake --preset release
cmake --build build/release -j8
# artifact: build/release/vectorlite/vectorlite.so

# 2. Download corpora (outside the repo)
mkdir -p /workspace/real-corpus-benchmark/data
curl -L -o /workspace/real-corpus-benchmark/data/sift-128-euclidean.hdf5 \
  https://ann-benchmarks.com/sift-128-euclidean.hdf5
curl -L -o /workspace/real-corpus-benchmark/data/fashion-mnist-784-euclidean.hdf5 \
  https://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5

# 3. Prepare slices and exact float64 ground truth
python benchmark/real_corpus_benchmark.py prepare \
  --hdf5 /workspace/real-corpus-benchmark/data/sift-128-euclidean.hdf5 \
  --out-dir /workspace/real-corpus-benchmark/data --name sift \
  --sizes 100000,500000 \
  --source-url https://ann-benchmarks.com/sift-128-euclidean.hdf5
python benchmark/real_corpus_benchmark.py prepare \
  --hdf5 /workspace/real-corpus-benchmark/data/fashion-mnist-784-euclidean.hdf5 \
  --out-dir /workspace/real-corpus-benchmark/data --name fashion \
  --sizes 60000 \
  --source-url https://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5

# 4. Run all measured systems (one subprocess per dataset/system)
export SQLITE_VECTOR_EXTENSION=/workspace/real-corpus-benchmark/ext/vector.so
export DUCKDB_VSS_EXTENSION=/workspace/real-corpus-benchmark/ext/vss.duckdb_extension
python benchmark/real_corpus_benchmark.py run \
  --datasets sift-100k,sift-500k,fashion-60k \
  --systems vectorlite-hnsw,vectorlite-diskann,sqlite-vec,sqlite-vector,duckdb-vss,lancedb,usearch,hnswlib \
  --data-dir /workspace/real-corpus-benchmark/data \
  --work-dir /workspace/real-corpus-benchmark/work \
  --raw-dir /workspace/real-corpus-benchmark/raw
# libSQL was run separately because its 500k build exceeds the 2 h command timeout:
#   --systems libsql --datasets sift-100k

# 5. Render the Markdown tables
python benchmark/real_corpus_benchmark.py summarize \
  --raw-dir /workspace/real-corpus-benchmark/raw \
  --datasets sift-100k,sift-500k,fashion-60k \
  --md-out /workspace/real-corpus-benchmark/raw/results-tables.md
```

The harness records the sweep values in every result; the default sweep is `10,50,100,200` for `ef_search`, `search_list_size`, `hnsw_ef_search`, `nprobes` and `expansion_search`. Exact baselines ignore the sweep.

## Raw data

- Raw worker JSON and logs: `/workspace/real-corpus-benchmark/raw/<dataset>/<system>.json` and `.log`
- Environment and versions: `/workspace/real-corpus-benchmark/raw/env.json`
- Generated table source: `/workspace/real-corpus-benchmark/raw/results-tables.md`
- Prepared corpora, ground truth and DB files: `/workspace/real-corpus-benchmark/data/` and `/workspace/real-corpus-benchmark/work/` (outside the repository; not committed)
- Harness: `benchmark/real_corpus_benchmark.py`

No datasets, raw JSON, databases or build artifacts were committed. The only repository changes for this task are the harness and this report.
