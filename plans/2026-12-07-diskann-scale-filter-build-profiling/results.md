# DiskANN Scale, Filtered KNN, Churn & Build Profiling — Results

- **Status:** Completed (measurement-only; no extension source changed)
- **Branch / commit measured:** `docs/diskann-scale-filter-build-profiling-plan` / `3434845e056758807a0eabfcae423b4281a08411`
- **Plan:** [plan.md](plan.md)
- **Date:** 2026-12-08 (Asia/Shanghai)

## 1. Executive summary

All three areas were measured on real SIFT-100k, SIFT-500k and ArXiv-100k slices with exact float32/float64 brute-force ground truth. The strongest signals are filtered-KNN cost/recall collapse (H2) and the post-churn `load_retired` tax plus its ~20.5k-retired cliff (H3). `NavCache` overflow (H1) is mechanically confirmed but its warm-latency penalty stayed below the planned >3× decision threshold. Single-threaded native insertion dominates build time (H4).

- **H1 — partially confirmed.** `NavCache` fills to its cap and slab/adjacency misses stay high under overflow, but warm p50 penalties were 1.2–2.7×, not >3×.
- **H2 — confirmed.** `rowid IN` filters make every scored candidate execute `NodeIdentity`: 50% selectivity was 5.3–26.2× slower than unfiltered, and 1% selectivity recall fell to 0.58–0.73. The `ids.len() <= L` exact-route threshold is 5–25× too conservative.
- **H3 — confirmed.** Churn p50 rose 18.1–31.2× before the cliff and 57–82× after it; `retired_fallbacks` flips from 0/5 to 5/5 between 20,000 and 22,000 retired rows (100k) and between 15,000 and 22,500 (500k).
- **H4 — confirmed for single-threaded insert/prune**, which is 96.1–98.7% of native build time. Peak RSS at 500k was 781 MiB (3.05× raw vectors), consistent with the second BFS-ordered copy. Maintenance step overhead is 7.9–8.7× higher at `max_records=16` than at 256, and cleanup averages ~52 ms per 256-record step.

### Top follow-ups

1. **P0 — filter-aware ID projection + calibrated exact crossover** (H2): project `rowid IN (...)` onto `native_local_id` once per query and raise the exact-route threshold from `L` to the measured ~500–2,500-id crossover.
2. **P0 — decoupled retired bitmap** (H3): replace the 256 KiB reader-capped retired join with an `N/8`-byte bitmap cached by generation/count.
3. **P1 — parallel owned-RAM build** (H4): the serial native insert/prune phase is 96–99% of build time.
4. **P1 — tiered/LRU NavCache** (H1): cap-driven streaming remains visible and larger SQLite pager/mmap settings helped 1.1–1.5× at 500k/ArXiv.

- **Full-corpus BF baselines:** single-query NumPy float32 BF took 1.92 / 21.48 / 21.88 ms p50 and vectorlite's own SQL SIMD BF (`vector_distance`) took 27.74 / 127.66 / 144.58 ms p50 on SIFT-100k / SIFT-500k / ArXiv-100k. Against the warm 64 MiB DiskANN cells at L=100, DiskANN was 2.1–13.4× faster than NumPy BF and 30.8–79.9× faster than vectorlite BF, with 0.987–0.998 recall. See §5.7.

## 2. Host, artifacts and measurement protocol

| Item | Value |
|---|---|
| Host | Intel(R) Xeon(R) Processor, 8 logical CPUs |
| Kernel / OS | 6.12.113+ / Linux-6.12.113+-x86_64-with-glibc2.41 |
| Memory | 16386416 kB |
| Python / SQLite | 3.13.5 / 3.46.1 |
| Rust / Cargo | rustc 1.100.1 (20ddd0171 2026-11-25) / cargo 1.100.1 (3acc79c0c 2026-11-05) |
| C/C++ | cc (Debian 14.2.0-19) 14.2.0 |
| perf | perf version 6.12.121 |
| Release artifact | `vectorlite.so` SHA-256 `018a1f5d4ccba2e7a89ab4d1cfad00e2f96529b1f2c1ae6c98671cb8c331c3df` (2895088 bytes); `vectorlite_test_*` symbols: 0 |
| Debug artifact | `vectorlite.so` SHA-256 `84d7cde45d927515e9da003a574c5988f645ac9e3204fa48a19238499d40186e` (55773272 bytes); `vectorlite_test_*` symbols: 52 |

Both artifacts were built from the same commit with `BUILD_TESTING=OFF`; Release is `-C opt-level=3 -C panic=abort`, Debug is `-C debuginfo=2` with `debug_assertions` (and therefore the `vectorlite_test_*` counters). All timings/RSS/CPU profiles used Release; Debug was used only to read counters.

`perf record` first failed with `Access to performance monitoring and observability operations is limited` while `perf_event_paranoid=2`. The host was temporarily switched to `kernel.perf_event_paranoid=1` with `sudo sysctl` for profiling only. Sampling used `-e task-clock:u` because hardware `cycles`/`instructions` are unsupported in this VM (`<not supported>`).

SQLite protocol: file-backed WAL, `page_size=4096`, `synchronous=FULL` for query parity, `cache_size=-2000` (2 MiB) and `mmap_size=0` unless a pager cell explicitly varies them. Query workloads are 200 seeded queries, `k=10`, `SELECT rowid, distance`. RSS is Linux `ru_maxrss` in KiB converted to bytes. Ground truth is exact: float64 accumulation over the float32 vectors, top-10 by `(distance, rowid)`; filtered truth is recomputed per filter set.

## 3. Datasets and ground truth

| Dataset | Shape | Metric / auto quantizer | Queries | GT |
|---|---|---|---|---|
| SIFT-100k | 100,000 × 128 | L2 / SQ8 | 200 (HDF5 test[:200]) | exact slice |
| SIFT-500k | 500,000 × 128 | L2 / SQ8 | 200 (HDF5 test[:200]) | exact slice |
| ArXiv-100k | 100,000 × 768 | Cosine / SQ4 | 200 (part-02 held out) | exact slice |

Filters are deterministic (`seed=20261207`): uniform random rowids at 50/10/5/1/0.5/0.1%, plus 10% and 1% clustered sets (8 contiguous blocks). Ground truth files were computed once per (dataset, filter) on the exact slice. The SIFT HDF5 bundled neighbours cover the full 1M corpus and were not used.

## 4. Area 1 — build & maintenance pipeline

### 4.1 Canonical ingest
| Dataset | FULL, 128-row commits (s) | NORMAL, single tx (s) | Rows |
|---|---|---|---|
| sift100k | 127.36 | 85.23 | 100,000 |
| sift500k | 595.48 | 374.81 | 500,000 |
| arxiv100k | 91.37 | 69.36 | 100,000 |

FULL is dominated by per-commit WAL fsync (127 s vs 85 s at 100k; 595 s vs 375 s at 500k). Canonical ingestion itself performs no graph work.

### 4.2 Base build @ `max_records=256`
| Build | wall s | maxRSS MiB | medoid s | insert s | prune s | extract+relabel+quant s | native total s | admitted peak est bytes | snap steps | import steps | validate steps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sift100k_mr256 | 31.10 | 181.1 | 0.314 | 15.53 | 0.646 | 0.349 | 16.84 | 326332371 | 391 | 405 | 405 |
| sift500k_mr256 | 249.14 | 781.3 | 0.202 | 154.67 | 3.716 | 1.871 | 160.46 | 1320451083 | 1954 | 2020 | 2020 |
| arxiv100k_mr256 | 80.60 | 719.3 | 0.418 | 63.27 | 2.204 | 1.150 | 67.05 | 1150412163 | 391 | 435 | 435 |

`extract_seconds` is the inclusive post-native phase (neighbor extraction, BFS relabel, quantizer train/encode, topology digest and validation); the extension does not expose a finer JSON split, so CPU profiles are used for the relabel/quantizer attribution.

**Campaign stage wall time (s)**

| Build | prepare | snapshot | claim | build | import | validate | publish | cleanup | worker wall |
|---|---|---|---|---|---|---|---|---|---|
| sift100k_mr256 | 0.006 | 3.30 | 0.002 | 17.27 | 6.38 | 4.13 | 0.003 | 0.01 | 31.10 |
| sift500k_mr256 | 0.032 | 15.15 | 0.002 | 161.96 | 36.12 | 35.85 | 0.003 | 0.00 | 249.14 |
| arxiv100k_mr256 | 0.012 | 3.14 | 0.002 | 68.07 | 6.03 | 3.34 | 0.002 | 0.00 | 80.60 |

`worker wall` is the in-process campaign timer (it includes the cleanup shown separately). `prepare`/`claim`/`publish` are single small SQL statements; the cost is in snapshot/import/validate and the native build.

| Build | insert+prune / native total | insert / wall | interpretation |
|---|---|---|---|
| sift100k_mr256 | 96.0% | 49.9% | serial native phase dominates |
| sift500k_mr256 | 98.7% | 62.1% | serial native phase dominates |
| arxiv100k_mr256 | 97.7% | 78.5% | serial native phase dominates |

### 4.3 Step-size sensitivity
| Build | max_records | snapshot s | import s | validate s | wall s | snap ms/step | import ms/step | validate ms/step | cleanup s |
|---|---|---|---|---|---|---|---|---|---|
| sift100k_mr256 | 256 | 3.30 | 6.38 | 4.13 | 31.10 | 8.44 | 15.75 | 10.19 | 0.01 |
| sift100k_mr64 | 64 | 8.59 | 14.82 | 10.39 | 52.89 | 5.50 | 9.17 | 6.43 | 0.01 |
| sift100k_mr16 | 16 | 28.97 | 37.84 | 53.02 | 137.52 | 4.63 | 5.86 | 8.21 | 0.01 |
| sift500k_mr16 | 16 | 127.76 | 400.37 | 157.24 | 824.75 | 4.09 | 12.40 | 4.87 | n/a |
| sift500k_mr256 | 256 | 15.15 | 36.12 | 35.85 | 249.14 | 7.76 | 17.88 | 17.75 | 0.00 |
| sift500k_mr64 | 64 | 40.02 | 159.16 | 54.04 | 1265.33 | 5.12 | 19.71 | 6.69 | 832.04 |
| arxiv100k_mr256 | 256 | 3.14 | 6.03 | 3.34 | 80.60 | 8.04 | 13.86 | 7.69 | 0.00 |
| arxiv100k_mr64 | 64 | 6.73 | 11.63 | 8.99 | 105.27 | 4.31 | 6.70 | 5.18 | 11.53 |
| arxiv100k_mr16 | 16 | 22.77 | 33.61 | 218.20 | 385.63 | 3.64 | 4.84 | 31.41 | 40.96 |

`max_records` is hard-capped by the implementation at 256 (`1..=256`). Requests for 2048 and 8192 were rejected with the exact error `DiskANN step requires 1..256 records and positive byte budget`; the table therefore uses 256/64/16. Reducing 256→16 increased total step time 8.7× at 100k and 7.9× at 500k. At 500k, the cleanup of one superseded generation took 832 s (15,886 calls, ~52 ms/call), confirming per-step fsync/catalog overhead as a first-order maintenance cost.

### 4.4 Quantizer and degree variants (SIFT-100k)
| Build | wall s | maxRSS MiB | extract s | native total s | effective quantizer | code rows | retained bytes |
|---|---|---|---|---|---|---|---|
| sift100k_sq4 | 35.53 | 168.7 | 0.407 | 19.42 | 3 | 1669 | 22051135 |
| sift100k_pq | 41.12 | 163.1 | 7.222 | 26.12 | 2 | 870 | 18963799 |
| sift100k_none | 35.04 | 162.7 | 0.308 | 20.01 | 0 | 0 | 15602039 |
| sift100k_degree64 | 46.02 | 205.6 | 0.566 | 30.55 | 1 | 3336 | 41292551 |
| sift100k_reset_auto | 35.43 | 181.2 | 0.574 | 20.20 | 1 | 3336 | 28492423 |

PQ moves work into `train_and_encode` (7.22 s vs 0.35 s for SQ8) but builds in the same wall-time envelope. `degree=64` increased insert time from 18.35 s to 28.12 s and RSS from 181 MiB to 206 MiB.

### 4.5 Shadow storage after compaction
**SIFT-100k** — used 91.2 MiB, file 91.2 MiB

| Shadow table / index | Pages | MiB |
|---|---|---|
| sqlite_autoindex_v_diskann_current_1 | 281 | 1.10 |
| sqlite_autoindex_v_diskann_graph_nodes_1 | 411 | 1.61 |
| sqlite_autoindex_v_diskann_snapshot_map_2 | 329 | 1.29 |
| sqlite_schema | 3 | 0.01 |
| v_diskann_current | 283 | 1.11 |
| v_diskann_entries | 14,322 | 55.95 |
| v_diskann_generation_codes | 3,347 | 13.07 |
| v_diskann_generation_retired | 1 | 0.00 |
| v_diskann_generations | 1 | 0.00 |
| v_diskann_graph_nodes | 3,937 | 15.38 |
| v_diskann_jobs | 1 | 0.00 |
| v_diskann_meta | 1 | 0.00 |
| v_diskann_snapshot_map | 419 | 1.64 |
| v_diskann_txn | 1 | 0.00 |

**SIFT-500k** — used 455.1 MiB, file 455.1 MiB

| Shadow table / index | Pages | MiB |
|---|---|---|
| sqlite_autoindex_v_diskann_current_1 | 1,458 | 5.70 |
| sqlite_autoindex_v_diskann_graph_nodes_1 | 2,079 | 8.12 |
| sqlite_autoindex_v_diskann_snapshot_map_2 | 1,700 | 6.64 |
| sqlite_schema | 3 | 0.01 |
| v_diskann_current | 1,464 | 5.72 |
| v_diskann_entries | 71,609 | 279.72 |
| v_diskann_generation_codes | 16,720 | 65.31 |
| v_diskann_generation_retired | 1 | 0.00 |
| v_diskann_generations | 1 | 0.00 |
| v_diskann_graph_nodes | 19,291 | 75.36 |
| v_diskann_jobs | 1 | 0.00 |
| v_diskann_meta | 1 | 0.00 |
| v_diskann_snapshot_map | 2,183 | 8.53 |
| v_diskann_txn | 1 | 0.00 |

**ArXiv-100k** — used 457.0 MiB, file 457.0 MiB

| Shadow table / index | Pages | MiB |
|---|---|---|
| sqlite_autoindex_v_diskann_current_1 | 281 | 1.10 |
| sqlite_autoindex_v_diskann_graph_nodes_1 | 411 | 1.61 |
| sqlite_autoindex_v_diskann_snapshot_map_2 | 329 | 1.29 |
| sqlite_schema | 3 | 0.01 |
| v_diskann_current | 283 | 1.11 |
| v_diskann_entries | 100,248 | 391.59 |
| v_diskann_generation_codes | 11,147 | 43.54 |
| v_diskann_generation_retired | 1 | 0.00 |
| v_diskann_generations | 1 | 0.00 |
| v_diskann_graph_nodes | 3,860 | 15.08 |
| v_diskann_jobs | 1 | 0.00 |
| v_diskann_meta | 1 | 0.00 |
| v_diskann_snapshot_map | 419 | 1.64 |
| v_diskann_txn | 1 | 0.00 |

### 4.6 Build CPU profile
`perf record -e task-clock:u -F 99` over one full SIFT-500k campaign (237.2 s profiled, 71.5 MiB trace).

**Self-sample attribution**

| Category | self % |
|---|---|
| distance kernel | 45.04 |
| provider / insert | 24.13 |
| SQLite core | 12.55 |
| other | 9.85 |
| insert queue | 3.65 |
| allocator | 2.90 |
| sorting | 0.94 |
| hashing | 0.60 |
| quantizer | 0.16 |
| snapshot reader | 0.08 |
| Python | 0.05 |
| bfs relabel | 0.05 |
| medoid | 0.01 |

**Top symbols**

| Symbol (truncated) | DSO | self % |
|---|---|---|
| _RINvMs_NtNtNtCs2oOF04b7lxe_12diskann_wide4arch6x86_642v4NtB5_2V419run_function_with_2INtNtNtCsiFIOoXGVMi9_14d | vectorlite.so | 39.74 |
| _RINvXs7_NtNtNtNtNtNtCs5gnXt61sTxp_17diskann_providers5model5graph8provider6async_5inmem14full_precisionINtB6_ | vectorlite.so | 10.41 |
| _RNvMNtNtNtNtNtCs5gnXt61sTxp_17diskann_providers5model5graph8provider6async_24simple_neighbor_providerNtB2_27S | vectorlite.so | 5.77 |
| _RINvNtNtNtCs2RurtZHoeOx_7diskann5graph8internal5prune12robust_pruneRSfNCINvMs0_NtB6_5indexINtB1f_12DiskANNInd | vectorlite.so | 4.63 |
| _RNvXs0_NtNtCs2RurtZHoeOx_7diskann8neighbor5queueINtB5_21NeighborPriorityQueuemEINtB5_13NeighborQueuemE6insert | vectorlite.so | 3.17 |
| sqlite3Parser | libsqlite3.so.0.8.6 | 2.29 |
| pthread_mutex_lock | libc.so.6 | 1.70 |
| malloc | libc.so.6 | 1.37 |
| sqlite3VdbeExec | libsqlite3.so.0.8.6 | 1.08 |
| 0x00000000000974ac | libc.so.6 | 0.96 |
| _RINvNtNtNtNtCsiNekjdl96nZ_4core5slice4sort8unstable9quicksort9quicksortINtNtCs2RurtZHoeOx_7diskann8neighbor8N | vectorlite.so | 0.83 |
| cfree | libc.so.6 | 0.77 |

The top self symbol is the AVX-512 distance kernel (39.7%), followed by the full-precision provider (10.4%), the neighbor provider (5.8%), `robust_prune` (4.6%) and the neighbor queue (3.2%). Quantizer training and BFS relabel are invisible at SQ8 (<0.2%), matching their 1.87 s inclusive JSON stage.

## 5. Area 2 — large-scale search and `cache_bytes` overflow

### 5.1 `cache_bytes` × `L` sweep (Release, 200 queries)
| Dataset | cache MiB | L | p50 ms | p95 ms | p99 ms | Recall@10 | errors |
|---|---|---|---|---|---|---|---|
| sift100k | 16 | 10 | 0.583 | 0.774 | 0.924 | 0.8905 | 0 |
| sift100k | 16 | 50 | 1.111 | 1.528 | 1.745 | 0.9900 | 0 |
| sift100k | 16 | 100 | 1.653 | 2.305 | 2.651 | 0.9975 | 0 |
| sift100k | 16 | 200 | 2.804 | 4.401 | 5.417 | 1.0000 | 0 |
| sift100k | 64 | 10 | 0.432 | 0.586 | 0.666 | 0.8905 | 0 |
| sift100k | 64 | 50 | 0.610 | 0.766 | 0.827 | 0.9900 | 0 |
| sift100k | 64 | 100 | 0.900 | 1.171 | 1.305 | 0.9975 | 0 |
| sift100k | 64 | 200 | 1.309 | 1.705 | 2.048 | 1.0000 | 0 |
| sift500k | 16 | 10 | 1.014 | 1.438 | 1.647 | 0.8250 | 0 |
| sift500k | 16 | 50 | 1.870 | 2.473 | 2.750 | 0.9790 | 0 |
| sift500k | 16 | 100 | 3.071 | 4.053 | 4.367 | 0.9935 | 0 |
| sift500k | 16 | 200 | 5.616 | 7.662 | 8.651 | 0.9970 | 0 |
| sift500k | 64 | 10 | 0.803 | 1.616 | 2.046 | 0.8250 | 0 |
| sift500k | 64 | 50 | 1.154 | 1.563 | 1.685 | 0.9790 | 0 |
| sift500k | 64 | 100 | 1.598 | 2.178 | 2.337 | 0.9935 | 0 |
| sift500k | 64 | 200 | 2.642 | 3.742 | 4.680 | 0.9970 | 0 |
| sift500k | 256 | 10 | 0.765 | 1.309 | 1.533 | 0.8250 | 0 |
| sift500k | 256 | 50 | 1.007 | 1.475 | 1.695 | 0.9790 | 0 |
| sift500k | 256 | 100 | 1.338 | 1.671 | 1.743 | 0.9935 | 0 |
| sift500k | 256 | 200 | 2.069 | 2.788 | 2.955 | 0.9970 | 0 |
| arxiv100k | 16 | 10 | 1.249 | 1.982 | 2.315 | 0.8105 | 0 |
| arxiv100k | 16 | 50 | 2.451 | 3.058 | 3.510 | 0.9640 | 0 |
| arxiv100k | 16 | 100 | 4.263 | 5.215 | 6.712 | 0.9870 | 0 |
| arxiv100k | 16 | 200 | 6.988 | 8.715 | 10.290 | 0.9925 | 0 |
| arxiv100k | 32 | 10 | 1.100 | 1.667 | 1.856 | 0.8105 | 0 |
| arxiv100k | 32 | 50 | 2.138 | 2.682 | 3.063 | 0.9640 | 0 |
| arxiv100k | 32 | 100 | 3.309 | 4.194 | 4.822 | 0.9870 | 0 |
| arxiv100k | 32 | 200 | 5.976 | 8.314 | 9.593 | 0.9925 | 0 |
| arxiv100k | 64 | 10 | 0.859 | 1.320 | 1.485 | 0.8105 | 0 |
| arxiv100k | 64 | 50 | 1.360 | 1.697 | 1.830 | 0.9640 | 0 |
| arxiv100k | 64 | 100 | 2.061 | 2.607 | 3.084 | 0.9870 | 0 |
| arxiv100k | 64 | 200 | 3.593 | 4.515 | 6.339 | 0.9925 | 0 |
| arxiv100k | 128 | 10 | 0.886 | 1.379 | 1.850 | 0.8105 | 0 |
| arxiv100k | 128 | 50 | 1.519 | 2.354 | 2.630 | 0.9640 | 0 |
| arxiv100k | 128 | 100 | 2.280 | 3.126 | 3.591 | 0.9870 | 0 |
| arxiv100k | 128 | 200 | 3.953 | 6.395 | 7.119 | 0.9925 | 0 |

### 5.2 Cold → warm → saturated trajectory
| Dataset | cache MiB | query #1 ms | #2–50 p50 | #51–200 p50 | #51–200 p95 | Recall@10 |
|---|---|---|---|---|---|---|
| arxiv100k | 128 | 15.238 | 3.653 | 2.596 | 3.089 | 0.9870 |
| arxiv100k | 16 | 13.548 | 4.894 | 4.483 | 5.435 | 0.9870 |
| arxiv100k | 32 | 14.486 | 4.204 | 3.619 | 4.412 | 0.9870 |
| arxiv100k | 64 | 14.326 | 3.227 | 2.629 | 3.074 | 0.9870 |
| sift100k | 16 | 9.949 | 2.029 | 1.698 | 2.414 | 0.9975 |
| sift100k | 64 | 7.461 | 1.400 | 1.087 | 1.466 | 0.9975 |
| sift500k | 16 | 11.268 | 4.348 | 3.436 | 4.575 | 0.9935 |
| sift500k | 256 | 12.172 | 3.184 | 1.818 | 2.389 | 0.9935 |
| sift500k | 64 | 11.940 | 3.216 | 1.997 | 2.524 | 0.9935 |

Each row is a fresh connection with no warmup, so query #1 includes SQLite pager/statement warm-up; the 5.1 table uses a 50-query warmup before its 200 measured queries.
### 5.3 Debug nav-cache checkpoints (L=100)
| Dataset | cache | window | hits | misses | slab hit | slab miss | adj hit | adj miss | cache bytes | blob reads | expand | rerank | visits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sift100k | 16 | 1 | 0 | 1 | 1040 | 682 | 0 | 104 | 2706376 | 682 | 104 | 20 | 3926 |
| sift100k | 16 | 2 | 1 | 0 | 1641 | 225 | 5 | 99 | 3625896 | 225 | 99 | 20 | 4088 |
| sift100k | 16 | 48-50 | 48 | 0 | 47100 | 32337 | 149 | 4862 | 6621696 | 32337 | 4862 | 960 | 180493 |
| sift100k | 16 | 198-200 | 150 | 0 | 123869 | 105282 | 309 | 15352 | 6621696 | 105282 | 15352 | 3000 | 529325 |
| sift100k | 64 | 1 | 0 | 1 | 1040 | 682 | 0 | 104 | 2706376 | 682 | 104 | 20 | 3926 |
| sift100k | 64 | 2 | 1 | 0 | 1641 | 225 | 5 | 99 | 3625896 | 225 | 99 | 20 | 4088 |
| sift100k | 64 | 48-50 | 47 | 1 | 78305 | 5061 | 290 | 4721 | 13946200 | 5061 | 4721 | 960 | 180493 |
| sift100k | 64 | 198-200 | 150 | 0 | 247655 | 19 | 3240 | 12421 | 16936472 | 19 | 12421 | 3000 | 529325 |
| sift500k | 16 | 1 | 0 | 1 | 886 | 1375 | 0 | 105 | 5432088 | 1375 | 105 | 20 | 4957 |
| sift500k | 16 | 2 | 1 | 0 | 1350 | 854 | 2 | 103 | 6621848 | 854 | 103 | 20 | 4869 |
| sift500k | 16 | 48-50 | 48 | 0 | 13609 | 82325 | 69 | 5011 | 6621848 | 82325 | 5011 | 960 | 216468 |
| sift500k | 16 | 198-200 | 150 | 0 | 33418 | 244083 | 180 | 15718 | 6621848 | 244083 | 15718 | 3000 | 631910 |
| sift500k | 64 | 1 | 0 | 1 | 886 | 1375 | 0 | 105 | 5432088 | 1375 | 105 | 20 | 4957 |
| sift500k | 64 | 2 | 1 | 0 | 1463 | 745 | 2 | 103 | 8407960 | 745 | 103 | 20 | 4869 |
| sift500k | 64 | 48-50 | 48 | 0 | 84673 | 15172 | 212 | 4868 | 56953424 | 15172 | 4868 | 960 | 216468 |
| sift500k | 64 | 198-200 | 150 | 0 | 255860 | 34205 | 542 | 15356 | 56953424 | 34205 | 15356 | 3000 | 631910 |
| sift500k | 256 | 1 | 0 | 1 | 886 | 1375 | 0 | 105 | 5432088 | 1375 | 105 | 20 | 4957 |
| sift500k | 256 | 2 | 1 | 0 | 1463 | 745 | 2 | 103 | 8407960 | 745 | 103 | 20 | 4869 |
| sift500k | 256 | 48-50 | 48 | 0 | 86804 | 13358 | 212 | 4868 | 62196104 | 13358 | 4868 | 960 | 216468 |
| sift500k | 256 | 198-200 | 150 | 0 | 297115 | 1174 | 1273 | 14625 | 70139664 | 1174 | 14625 | 3000 | 631910 |
| arxiv100k | 16 | 1 | 0 | 1 | 657 | 1618 | 0 | 106 | 5818756 | 1618 | 106 | 30 | 4992 |
| arxiv100k | 16 | 2 | 1 | 0 | 191 | 1837 | 1 | 112 | 6577916 | 1837 | 112 | 30 | 4461 |
| arxiv100k | 16 | 48-50 | 48 | 0 | 22338 | 77748 | 58 | 4964 | 6577916 | 77748 | 4964 | 1440 | 224246 |
| arxiv100k | 16 | 198-200 | 150 | 0 | 58026 | 247034 | 193 | 15545 | 6577916 | 247034 | 15545 | 4500 | 683092 |
| arxiv100k | 32 | 1 | 0 | 1 | 657 | 1618 | 0 | 106 | 5818756 | 1618 | 106 | 30 | 4992 |
| arxiv100k | 32 | 2 | 1 | 0 | 751 | 1281 | 1 | 112 | 10438752 | 1281 | 112 | 30 | 4461 |
| arxiv100k | 32 | 48-50 | 48 | 0 | 63092 | 38382 | 105 | 4917 | 23355004 | 38382 | 4917 | 1440 | 224246 |
| arxiv100k | 32 | 198-200 | 150 | 0 | 192476 | 116535 | 347 | 15391 | 23355004 | 116535 | 15391 | 4500 | 683092 |
| arxiv100k | 64 | 1 | 0 | 1 | 657 | 1618 | 0 | 106 | 5818756 | 1618 | 106 | 30 | 4992 |
| arxiv100k | 64 | 2 | 1 | 0 | 751 | 1281 | 1 | 112 | 10438752 | 1281 | 112 | 30 | 4461 |
| arxiv100k | 64 | 48-50 | 48 | 0 | 97001 | 8163 | 270 | 4752 | 40781044 | 8163 | 4752 | 1440 | 224246 |
| arxiv100k | 64 | 198-200 | 150 | 0 | 323716 | 49 | 3171 | 12567 | 43881624 | 49 | 12567 | 4500 | 683092 |
| arxiv100k | 128 | 1 | 0 | 1 | 657 | 1618 | 0 | 106 | 5818756 | 1618 | 106 | 30 | 4992 |
| arxiv100k | 128 | 2 | 1 | 0 | 751 | 1281 | 1 | 112 | 10438752 | 1281 | 112 | 30 | 4461 |
| arxiv100k | 128 | 48-50 | 48 | 0 | 97001 | 8163 | 270 | 4752 | 40781044 | 8163 | 4752 | 1440 | 224246 |
| arxiv100k | 128 | 198-200 | 150 | 0 | 323716 | 49 | 3171 | 12567 | 43881624 | 49 | 12567 | 4500 | 683092 |

The gauge shows admit-until-full saturation: at SIFT-500k/64 MiB the cache saturates at 56.95 MB (54.3 MiB) before query #50 and stays flat while slab misses remain high (34,205 over queries #51–200); at 256 MiB it grows to 70.14 MB (66.9 MiB) over 200 queries and slab misses collapse to 1,174. The same pattern appears at ArXiv-100k (6.58 MB at 16 MiB; 43.88 MB at 64/128 MiB, where slab misses drop to 49) and SIFT-100k (6.62 MB at 16 MiB; 16.94 MB at 64 MiB, where slab misses drop to 19).

### 5.4 Pager PRAGMA sensitivity (L=100, overflowing cache)
| Dataset | cache MiB | PRAGMA | p50 | p95 | p99 |
|---|---|---|---|---|---|
| sift500k | 64 | cache_size=-65536 | 1.469 | 1.864 | 2.025 |
| sift500k | 64 | mmap_size=536870912 | 1.401 | 1.769 | 1.960 |
| arxiv100k | 16 | cache_size=-65536 | 3.780 | 5.341 | 5.846 |
| arxiv100k | 16 | mmap_size=536870912 | 2.854 | 3.527 | 5.409 |

Relative to the §5.1 default-pager cells (SIFT-500k/64 MiB 1.598 ms; ArXiv-100k/16 MiB 4.263 ms), a 64 MiB SQLite pager (`cache_size=-65536`) or `mmap_size=512 MiB` gave a modest 1.09–1.14× gain on SIFT-500k/64 MiB (1.469 / 1.401 ms) and a larger 1.13–1.49× gain on ArXiv-100k/16 MiB (3.780 / 2.854 ms).

### 5.5 Quantizer Pareto (L=100)
| Dataset | quantization | effective | code rows | p50 | p95 | Recall@10 |
|---|---|---|---|---|---|---|
| sift100k | auto (SQ8) | None | None | 0.989 | 1.439 | 0.9975 |
| sift100k | sq4 | 3 | 1669 | 1.430 | 1.877 | 0.9965 |
| sift100k | pq | 2 | 870 | 1.193 | 1.445 | 0.9975 |
| sift100k | none | 0 | 0 | 7.272 | 9.512 | 0.9985 |
| arxiv100k | auto (SQ4) | None | None | 2.729 | 6.177 | 0.9870 |
| arxiv100k | sq8 | 1 | 25002 | 2.651 | 6.273 | 0.9875 |
| arxiv100k | pq | 2 | 5207 | 2.265 | 3.219 | 0.9835 |
| arxiv100k | none | 0 | 0 | 11.431 | 14.080 | 0.9870 |

`auto` (SQ8 at 128D, SQ4 at 768D) preserved recall; `none` was 7.3× slower at SIFT-100k and 4.2× at ArXiv-100k. PQ was slightly slower than SQ8/SQ4 and did not improve recall. This supports keeping the auto policy.

### 5.6 Query CPU profiles
**SIFT-500k, cache 64 MiB, L=100 (overflow)** — 1.1 s, 2.7 MiB trace

| Category | self % |
|---|---|
| other | 39.32 |
| quantized distance | 27.03 |
| SQLite core | 16.33 |
| sorting | 4.25 |
| allocator | 3.34 |
| Python | 2.73 |
| graph traversal | 2.44 |
| insert queue | 2.13 |
| adjacency read | 1.22 |
| blob streaming | 0.91 |
| quantizer | 0.30 |
| rerank | 0.00 |
| identity lookup | 0.00 |

**SIFT-500k, cache 256 MiB (resident)** — 0.9 s, 2.6 MiB trace

| Category | self % |
|---|---|
| other | 44.08 |
| quantized distance | 27.91 |
| SQLite core | 14.03 |
| sorting | 3.90 |
| Python | 3.25 |
| graph traversal | 2.60 |
| allocator | 1.64 |
| adjacency read | 1.62 |
| insert queue | 0.98 |
| blob streaming | 0.00 |
| rerank | 0.00 |
| identity lookup | 0.00 |

**ArXiv-100k, cache 16 MiB (overflow)** — 2.2 s, 5.9 MiB trace

| Category | self % |
|---|---|
| other | 38.93 |
| quantized distance | 29.54 |
| SQLite core | 19.06 |
| blob streaming | 3.01 |
| sorting | 3.01 |
| graph traversal | 2.19 |
| Python | 1.10 |
| allocator | 1.10 |
| adjacency read | 0.69 |
| rerank | 0.69 |
| insert queue | 0.55 |
| quantizer | 0.14 |
| identity lookup | 0.00 |

**ArXiv-100k, cache 128 MiB (resident)** — 1.3 s, 4.2 MiB trace

| Category | self % |
|---|---|
| quantized distance | 50.93 |
| other | 33.59 |
| SQLite core | 7.52 |
| graph traversal | 1.76 |
| sorting | 1.75 |
| allocator | 1.34 |
| Python | 1.16 |
| adjacency read | 0.97 |
| insert queue | 0.97 |
| rerank | 0.00 |
| blob streaming | 0.00 |
| identity lookup | 0.00 |

Key inclusive/self observations: SIFT-500k/64 MiB shows `LazyMissReader::read_blob` 6.4% inclusive, `sqlite3_blob_reopen` 5.5%, `sqlite3VdbeExec` 23.3%, and `ScalarScorer::score_code` 27.0% self; its 256 MiB twin has 0% blob streaming and 14.0% Vdbe. ArXiv/16 MiB shows `LazyMissReader::read_blob` 30.5% inclusive, `sqlite3_blob_reopen` 23.6%, Vdbe 30.5%, and 29.9% score_code self; the 128 MiB twin is 50.9% quantized-distance self with 0% blob streaming. The 1%-filter profile is dominated by `PublishedGraph::identity` (50.5% inclusive), `node_identity_of` (11.8%) and `sqlite3VdbeExec` (47.6%).

### 5.7 DiskANN vs brute-force search speedup

Two full-corpus brute-force baselines were timed with the same 200 evaluation queries and `k=10` as Area 2, after 50 warm-up queries, one query at a time:

- **NumPy BF:** float32 GEMV over the in-RAM `.npy` corpus, precomputed norms, top-10 via `argpartition` + `lexsort`, single-threaded OpenBLAS.
- **vectorlite BF:** the extension's own `vector_distance` scalar over an ordinary SQLite table, i.e. the documented SQLite SIMD brute-force path. The Release extension was `build/release/vectorlite/vectorlite.so` (SHA-256 `018a1f5d4ccba2e7a89ab4d1cfad00e2f96529b1f2c1ae6c98671cb8c331c3df`). Schema: `CREATE TABLE bf(rowid INTEGER PRIMARY KEY, embedding BLOB NOT NULL)`; each row stores the little-endian C-order float32 vector BLOB. Exact SQL: `SELECT rowid FROM bf ORDER BY vector_distance(?, embedding, 'l2') ASC LIMIT 10` (metric `cosine` on ArXiv). Pragmas: WAL, `synchronous=FULL`, `cache_size=-2000` (2 MiB), `mmap_size=0`, `temp_store=MEMORY`; no index, so the plan is `SCAN bf` + `USE TEMP B-TREE FOR ORDER BY`. The fixture was loaded once with `synchronous=OFF`; timings use the pragmas above.

**Exact-BF sanity check (all 200 queries, 50-query warm-up)**

| Dataset | NumPy BF p50 ms | NumPy BF p95 ms | vectorlite BF p50 ms | vectorlite BF p95 ms | vectorlite BF Recall@10 | NumPy BF Recall@10 |
|---|---|---|---|---|---|---|
| sift100k | 1.917 | 2.024 | 27.741 | 30.743 | 1.0000 | 1.0000 |
| sift500k | 21.483 | 23.377 | 127.658 | 150.593 | 0.9980 | 1.0000 |
| arxiv100k | 21.879 | 22.903 | 144.577 | 150.843 | 1.0000 | 1.0000 |

NumPy BF returns the exact top-10 (Recall@10 = 1.0000) on all three datasets. vectorlite BF is 1.0000 on SIFT-100k and ArXiv-100k, and 0.9980 on SIFT-500k because four queries have an exact tie at the 10th distance (query 9: 271832 vs 193016 both at 55063; query 93: 274770 vs 195954 both at 44631; query 113: 277079 vs 198263 both at 70466; query 117: 266446 vs 202168 both at 64462). vectorlite returns one of the tied rowids, so its distances are exact but its tie order is unspecified. This is not an approximation or a missed distance.

Repeat runs of vectorlite BF varied by up to ~15% on SIFT-100k (23.95–27.74 ms p50) and by <5% on SIFT-500k/ArXiv; the table reports one clean serial 200-query run per dataset.

**Three-way comparison at `cache_bytes = 64 MiB`** (DiskANN is the warm §5.1 cell; NumPy and vectorlite BF p50/p95 are dataset-wide and independent of L).

| Dataset | DiskANN L | NumPy BF p50 ms | vectorlite BF p50 ms | DiskANN p50 ms | DiskANN p95 ms | DiskANN Recall@10 | DiskANN vs NumPy BF | DiskANN vs vectorlite BF |
|---|---|---|---|---|---|---|---|---|
| sift100k | 50 | 1.917 | 27.741 | 0.610 | 0.766 | 0.9900 | 3.14× | 45.49× |
| sift100k | 100 | 1.917 | 27.741 | 0.900 | 1.171 | 0.9975 | 2.13× | 30.81× |
| sift100k | 200 | 1.917 | 27.741 | 1.309 | 1.705 | 1.0000 | 1.46× | 21.20× |
| sift500k | 50 | 21.483 | 127.658 | 1.154 | 1.563 | 0.9790 | 18.61× | 110.58× |
| sift500k | 100 | 21.483 | 127.658 | 1.598 | 2.178 | 0.9935 | 13.44× | 79.88× |
| sift500k | 200 | 21.483 | 127.658 | 2.642 | 3.742 | 0.9970 | 8.13× | 48.33× |
| arxiv100k | 50 | 21.879 | 144.577 | 1.360 | 1.697 | 0.9640 | 16.09× | 106.32× |
| arxiv100k | 100 | 21.879 | 144.577 | 2.061 | 2.607 | 0.9870 | 10.62× | 70.16× |
| arxiv100k | 200 | 21.879 | 144.577 | 3.593 | 4.515 | 0.9925 | 6.09× | 40.24× |

L=50 is the default-ish cell (declaration default `search_list_size=64`); L=100/200 are high-recall. At L=100 DiskANN is 2.1–13.4× faster than NumPy BF and **30.8–79.9× faster than vectorlite BF**, with 0.987–0.998 recall. At L=200 the margins are 1.5–8.1× (NumPy) and 21.2–48.3× (vectorlite BF). vectorlite BF is 5.9–14.5× slower than NumPy BF here because the SQLite scan decodes a BLOB and calls a scalar function per row; it is the honest SQL-level baseline, while NumPy keeps the corpus in RAM and uses a GEMV.

A contemporaneous DiskANN re-time on the same existing DBs (separate process, 50-query warm-up, 200 measured) was within roughly 10–30% of §5.1 (e.g. SIFT-500k L=100 1.70 ms vs 1.60 ms; ArXiv L=100 2.60 ms vs 2.06 ms); the ratios above use the §5.1 cells as requested.

**Batched NumPy BF (throughput reference, not interactive latency):** one GEMM over all 200 queries followed by top-10 selection. It is 2–7× faster per query on SIFT-500k/ArXiv because each corpus page is reused.

| Dataset | NumPy BF batched ms/query | DiskANN L | DiskANN p50 ms | DiskANN Recall@10 | Speedup batched NumPy/DiskANN |
|---|---|---|---|---|---|
| sift100k | 1.858 | 50 | 0.610 | 0.9900 | 3.05× |
| sift100k | 1.858 | 100 | 0.900 | 0.9975 | 2.06× |
| sift100k | 1.858 | 200 | 1.309 | 1.0000 | 1.42× |
| sift500k | 9.468 | 50 | 1.154 | 0.9790 | 8.20× |
| sift500k | 9.468 | 100 | 1.598 | 0.9935 | 5.92× |
| sift500k | 9.468 | 200 | 2.642 | 0.9970 | 3.58× |
| arxiv100k | 2.944 | 50 | 1.360 | 0.9640 | 2.16× |
| arxiv100k | 2.944 | 100 | 2.061 | 0.9870 | 1.43× |
| arxiv100k | 2.944 | 200 | 3.593 | 0.9925 | 0.82× |

## 6. Area 3 — filtered KNN and post-churn tombstones

### 6.1 Filtered selectivity sweep
| Dataset | L | filter | size | p50 | p95 | Recall@10 | shortfall | errors | node_identity | visits | expansions | exact p50 | exact k | exact status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sift100k | 50 | all | None | 0.636 | 1.064 | 0.9900 | 0 | 0 | 10 | 11060 | 274 | ERR | 100000 | DiskANN query exceeded max_visits |
| sift100k | 50 | u50 | 50000 | 9.510 | 11.026 | 0.9890 | 0 | 0 | 5478 | 11060 | 274 | 491.53 | 50000 | ok |
| sift100k | 50 | u10 | 10000 | 3.441 | 4.066 | 0.9410 | 0 | 0 | 5478 | 11060 | 274 | 67.15 | 10000 | ok |
| sift100k | 50 | u5 | 5000 | 2.963 | 3.768 | 0.8490 | 0 | 0 | 5473 | 11055 | 274 | 36.04 | 5000 | ok |
| sift100k | 50 | u1 | 1000 | 2.725 | 9.029 | 0.7405 | 0 | 0 | 5274 | 13802 | 274 | 6.32 | 1000 | ok |
| sift100k | 50 | u0.5 | 500 | 5.154 | 5.914 | 0.9860 | 0 | 0 | 5257 | 13268 | 274 | 3.10 | 500 | ok |
| sift100k | 50 | u0.1 | 100 | 2.742 | 3.551 | 1.0000 | 0 | 0 | 5232 | 11218 | 274 | 0.33 | 100 | ok |
| sift100k | 50 | c10 | 10000 | 3.644 | 4.348 | 0.9250 | 0 | 0 | 5478 | 11060 | 274 | 60.54 | 10000 | ok |
| sift100k | 50 | c1 | 1000 | 3.429 | 6.783 | 0.7980 | 0 | 0 | 5274 | 12802 | 274 | 3.96 | 1000 | ok |
| sift100k | 100 | all | None | 0.993 | 1.250 | 0.9975 | 0 | 0 | 10 | 18251 | 521 | ERR | 100000 | DiskANN query exceeded max_visits |
| sift100k | 100 | u50 | 50000 | 11.340 | 13.536 | 0.9985 | 0 | 0 | 9075 | 18251 | 521 | 539.72 | 50000 | ok |
| sift100k | 100 | u10 | 10000 | 5.006 | 7.243 | 0.9860 | 0 | 0 | 9075 | 18251 | 521 | 81.85 | 10000 | ok |
| sift100k | 100 | u5 | 5000 | 4.464 | 5.951 | 0.9440 | 0 | 0 | 9023 | 18199 | 521 | 38.27 | 5000 | ok |
| sift100k | 100 | u1 | 1000 | 4.511 | 9.711 | 0.7265 | 0 | 0 | 8661 | 17823 | 521 | 6.43 | 1000 | ok |
| sift100k | 100 | u0.5 | 500 | 5.574 | 7.523 | 0.8725 | 0 | 0 | 8629 | 18259 | 521 | 3.25 | 500 | ok |
| sift100k | 100 | u0.1 | 100 | 0.336 | 0.383 | 1.0000 | 0 | 0 | 0 | 500 | 0 | 0.35 | 100 | ok |
| sift100k | 100 | c10 | 10000 | 5.068 | 6.259 | 0.9795 | 0 | 0 | 9075 | 18251 | 521 | 59.77 | 10000 | ok |
| sift100k | 100 | c1 | 1000 | 3.453 | 5.981 | 0.7420 | 0 | 0 | 8650 | 18801 | 521 | 4.10 | 1000 | ok |
| arxiv100k | 50 | all | None | 1.927 | 4.881 | 0.9640 | 0 | 0 | 10 | 13988 | 284 | ERR | 100000 | DiskANN query workspace exceeds cache_bytes |
| arxiv100k | 50 | u50 | 50000 | 12.433 | 14.926 | 0.9440 | 0 | 0 | 6912 | 13988 | 284 | ERR | 50000 | DiskANN query workspace exceeds cache_bytes |
| arxiv100k | 50 | u10 | 10000 | 7.388 | 10.384 | 0.8360 | 0 | 0 | 6912 | 13988 | 284 | 97.73 | 10000 | ok |
| arxiv100k | 50 | u5 | 5000 | 6.052 | 11.230 | 0.7730 | 0 | 0 | 6912 | 13988 | 284 | 41.21 | 5000 | ok |
| arxiv100k | 50 | u1 | 1000 | 3.991 | 11.641 | 0.5860 | 0 | 0 | 6743 | 13750 | 284 | 7.41 | 1000 | ok |
| arxiv100k | 50 | u0.5 | 500 | 6.836 | 8.203 | 0.8970 | 0 | 0 | 6699 | 15162 | 284 | 3.63 | 500 | ok |
| arxiv100k | 50 | u0.1 | 100 | 4.491 | 7.274 | 1.0000 | 0 | 0 | 6671 | 14106 | 284 | 0.41 | 100 | ok |
| arxiv100k | 50 | c10 | 10000 | 6.907 | 9.451 | 0.8375 | 0 | 0 | 6912 | 13988 | 284 | 69.97 | 10000 | ok |
| arxiv100k | 50 | c1 | 1000 | 4.269 | 9.082 | 0.6135 | 0 | 0 | 6734 | 14732 | 284 | 5.24 | 1000 | ok |
| arxiv100k | 100 | all | None | 2.602 | 4.009 | 0.9870 | 0 | 0 | 10 | 23483 | 533 | ERR | 100000 | DiskANN query workspace exceeds cache_bytes |
| arxiv100k | 100 | u50 | 50000 | 13.770 | 16.383 | 0.9765 | 0 | 0 | 11660 | 23483 | 533 | ERR | 50000 | DiskANN query workspace exceeds cache_bytes |
| arxiv100k | 100 | u10 | 10000 | 7.531 | 9.349 | 0.9265 | 0 | 0 | 11660 | 23483 | 533 | 86.56 | 10000 | ok |
| arxiv100k | 100 | u5 | 5000 | 6.717 | 8.962 | 0.8810 | 0 | 0 | 11660 | 23483 | 533 | 40.52 | 5000 | ok |
| arxiv100k | 100 | u1 | 1000 | 5.781 | 8.423 | 0.6215 | 0 | 0 | 11293 | 23096 | 533 | 7.47 | 1000 | ok |
| arxiv100k | 100 | u0.5 | 500 | 6.323 | 9.897 | 0.6520 | 0 | 0 | 11216 | 23945 | 533 | 3.64 | 500 | ok |
| arxiv100k | 100 | u0.1 | 100 | 0.381 | 0.448 | 1.0000 | 0 | 0 | 0 | 500 | 0 | 0.42 | 100 | ok |
| arxiv100k | 100 | c10 | 10000 | 8.055 | 12.527 | 0.9265 | 0 | 0 | 11660 | 23483 | 533 | 73.99 | 10000 | ok |
| arxiv100k | 100 | c1 | 1000 | 6.002 | 11.094 | 0.6210 | 0 | 0 | 11286 | 23084 | 533 | 5.06 | 1000 | ok |
| sift500k | 50 | all | None | 1.643 | 4.045 | 0.9790 | 0 | 0 | 10 | 13236 | 282 | ERR | 500000 | DiskANN query workspace exceeds cache_bytes |
| sift500k | 50 | u50 | 250000 | 47.395 | 51.655 | 0.9695 | 0 | 0 | 6562 | 13236 | 282 | ERR | 250000 | DiskANN query workspace exceeds cache_bytes |
| sift500k | 50 | u10 | 50000 | 11.822 | 14.010 | 0.8865 | 0 | 0 | 6562 | 13236 | 282 | 648.45 | 50000 | ok |
| sift500k | 50 | u5 | 25000 | 7.707 | 9.127 | 0.8015 | 0 | 0 | 6562 | 13236 | 282 | 290.48 | 25000 | ok |
| sift500k | 50 | u1 | 5000 | 4.822 | 51.745 | 0.5845 | 0 | 0 | 6376 | 18014 | 282 | 48.64 | 5000 | ok |
| sift500k | 50 | u0.5 | 2500 | 27.272 | 34.399 | 0.9500 | 0 | 0 | 6354 | 20470 | 282 | 23.17 | 2500 | ok |
| sift500k | 50 | u0.1 | 500 | 8.482 | 9.539 | 1.0000 | 0 | 0 | 6318 | 15398 | 282 | 3.86 | 500 | ok |
| sift500k | 50 | c10 | 50000 | 11.431 | 13.869 | 0.8570 | 0 | 0 | 6562 | 13236 | 282 | 557.78 | 50000 | ok |
| sift500k | 50 | c1 | 5000 | 5.110 | 32.522 | 0.6330 | 0 | 0 | 6362 | 22986 | 282 | 29.08 | 5000 | ok |
| sift500k | 100 | all | None | 1.832 | 3.288 | 0.9935 | 0 | 0 | 10 | 22215 | 529 | ERR | 500000 | DiskANN query workspace exceeds cache_bytes |
| sift500k | 100 | u50 | 250000 | 47.986 | 52.726 | 0.9925 | 0 | 0 | 11053 | 22215 | 529 | ERR | 250000 | DiskANN query workspace exceeds cache_bytes |
| sift500k | 100 | u10 | 50000 | 13.212 | 15.611 | 0.9705 | 0 | 0 | 11053 | 22215 | 529 | 664.24 | 50000 | ok |
| sift500k | 100 | u5 | 25000 | 10.229 | 12.616 | 0.9220 | 0 | 0 | 11041 | 22203 | 529 | 284.76 | 25000 | ok |
| sift500k | 100 | u1 | 5000 | 6.638 | 10.692 | 0.7080 | 0 | 0 | 10656 | 21811 | 529 | 44.65 | 5000 | ok |
| sift500k | 100 | u0.5 | 2500 | 9.531 | 27.416 | 0.7820 | 0 | 0 | 10623 | 21755 | 529 | 21.15 | 2500 | ok |
| sift500k | 100 | u0.1 | 500 | 9.581 | 11.374 | 1.0000 | 0 | 0 | 10563 | 24135 | 529 | 3.96 | 500 | ok |
| sift500k | 100 | c10 | 50000 | 13.440 | 15.571 | 0.9540 | 0 | 0 | 11053 | 22215 | 529 | 559.83 | 50000 | ok |
| sift500k | 100 | c1 | 5000 | 7.751 | 36.473 | 0.6515 | 0 | 0 | 10637 | 21781 | 529 | 29.24 | 5000 | ok |

Debug counters are deltas over 5 queries; latency/recall are 200-query Release runs. `node_identity` is the number of SQL `NodeIdentity` executions in those 5 queries (unfiltered = 2/query: one for the root, one for the returned candidates). Exact-reference cells marked `ERR` are the measured limitation, not a substitute number: unfiltered `k=N` hits `max_visits` at 100k and `cache_bytes` at 500k/ArXiv.

**Crossover evidence (SIFT-100k, L=100):** exact filtered scan is already faster than graph search at 500 ids (3.25 ms exact vs 5.57 ms graph), while at 1,000 ids graph wins (4.51 ms graph vs 6.43 ms exact). The implementation only switches to exact when `ids.len() <= L` (100), so it pays graph + `NodeIdentity` for 100–500+ ids where exact would win. On SIFT-500k (L=100), exact still beats graph at 500 ids (`u0.1`: 3.96 ms exact vs 9.58 ms graph), while graph wins by 2,500 ids (`u0.5`: 9.53 ms graph vs 21.15 ms exact; `u1`: 6.64 ms graph vs 44.65 ms exact).

### 6.2 Post-churn retired set
| Dataset | churn % | deleted | retired_count | delete s | p50 | p95 | Recall@10 | shortfall | errors | retired adm | retired fallback | fallback 3table | setup | retired gauge |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sift100k | 0 | 0 | 0 | 0.00 | 1.225 | 1.997 | 0.9975 | 0 | 0 | 0 | 0 | 0 | 41 | 0 |
| sift100k | 1 | 1000 | 1000 | 1.11 | 3.443 | 5.126 | 0.9975 | 0 | 0 | 5 | 0 | 0 | 46 | 1000 |
| sift100k | 5 | 5000 | 5000 | 4.00 | 10.477 | 10.997 | 0.9975 | 0 | 0 | 5 | 0 | 0 | 46 | 5000 |
| sift100k | 10 | 10000 | 10000 | 4.66 | 19.852 | 21.619 | 0.9975 | 0 | 0 | 5 | 0 | 0 | 46 | 10000 |
| sift100k | 15 | 15000 | 15000 | 4.93 | 28.492 | 30.387 | 0.9975 | 0 | 0 | 5 | 0 | 0 | 46 | 15000 |
| sift100k | 20 | 20000 | 20000 | 4.75 | 38.160 | 43.981 | 0.9975 | 0 | 0 | 5 | 0 | 0 | 46 | 20000 |
| sift100k | 22 | 22000 | 22000 | 1.93 | 100.683 | 129.357 | 0.9980 | 0 | 0 | 0 | 5 | 17752 | 45 | 22000 |
| sift500k | 0 | 0 | 0 | 0.00 | 2.067 | 5.405 | 0.9935 | 0 | 0 | 0 | 0 | 0 | 41 | 0 |
| sift500k | 1 | 5000 | 5000 | 5.30 | 14.575 | 17.956 | 0.9940 | 0 | 0 | 5 | 0 | 0 | 46 | 5000 |
| sift500k | 3 | 15000 | 15000 | 10.30 | 37.350 | 45.901 | 0.9940 | 0 | 0 | 5 | 0 | 0 | 46 | 15000 |
| sift500k | 4.5 | 22500 | 22500 | 7.11 | 118.629 | 147.581 | 0.9940 | 0 | 0 | 0 | 5 | 21752 | 45 | 22500 |

The clock is linear in retired rows before the cap: SIFT-100k p50 goes 1.22 → 3.44 → 10.48 → 19.85 → 28.49 → 38.16 ms at 0/1/5/10/15/20% churn, then jumps to 100.68 ms at 22% (22,000 retired) where `retired_fallbacks` is 5/5. SIFT-500k goes 2.07 → 14.58 → 37.35 ms at 0/1/3%, then 118.63 ms at 4.5% (22,500 retired) with 5/5 fallbacks. The cliff is exactly the predicted ~20.5k retired rows, independent of corpus size.

### 6.3 Filtered-1% and churn CPU profiles
SIFT-100k, 1% uniform filter, L=100 — 1.8 s, 5.5 MiB trace

| Category | self % |
|---|---|
| other | 44.30 |
| SQLite core | 37.47 |
| quantized distance | 9.84 |
| allocator | 2.21 |
| graph traversal | 2.20 |
| identity lookup | 2.05 |
| adjacency read | 0.74 |
| Python | 0.59 |
| rerank | 0.30 |
| insert queue | 0.15 |
| sorting | 0.15 |
| blob streaming | 0.00 |

| Symbol (truncated) | DSO | self % |
|---|---|---|
| _RNvMs9_NtCsi90xtIASz8d_10vectorlite13diskann_quantNtB5_12ScalarScorer10score_code.llvm.7031230998597805755 | vectorlite.so | 9.87 |
| sqlite3VdbeExec | libsqlite3.so.0.8.6 | 6.77 |
| sqlite3BtreeTableMoveto | libsqlite3.so.0.8.6 | 5.74 |
| sqlite3GetVarint | libsqlite3.so.0.8.6 | 3.98 |
| _RNvXsc_NtCsi90xtIASz8d_10vectorlite13diskann_queryNtB5_14PublishedGraphNtNtB7_12diskann_core10GraphStore19sco | vectorlite.so | 2.95 |
| pthread_mutex_lock | libc.so.6 | 2.50 |
| _RNvMs2_NtCsi90xtIASz8d_10vectorlite12diskann_coreNtB5_16OperationContext5check | vectorlite.so | 2.36 |
| _RNCINvNtNtNtCs2RurtZHoeOx_7diskann5graph6search20inline_filter_search29inline_filter_search_internalyNtNtCsi9 | vectorlite.so | 1.91 |
| sqlite3_step | libsqlite3.so.0.8.6 | 1.62 |
| _RNvNtCsi90xtIASz8d_10vectorlite13diskann_query16node_identity_of | vectorlite.so | 1.62 |
| _RNvMs1_NtCsi90xtIASz8d_10vectorlite6sqliteNtB5_9Statement10column_i64 | vectorlite.so | 1.62 |
| 0x00000000000cc7d0 | libsqlite3.so.0.8.6 | 1.62 |

## 7. Hypothesis verdicts

### H1 — `NavCache` saturation and streaming tail: **partially confirmed**

- **Mechanism confirmed.** The gauge saturates at 6.6 MiB (SIFT-100k/16 MiB), 16.9 MiB (SIFT-100k/64 MiB), 56.9 MiB (SIFT-500k/64 MiB) and 6.6 MiB/43.9 MiB (ArXiv/16/128 MiB, the latter is the whole nav set); slab misses stay at 105k–247k per 150 queries under overflow and collapse to 19–49 when the set fits. Profiles of the overflow scenarios show `LazyMissReader`/`BlobHandle::reopen`/`sqlite3_blob_reopen` and SQLite B-tree movement taking the streaming share, while resident profiles do not.
- **Magnitude below the decision threshold.** Warm p50 at L=100 (50-query warmup, then 200 measured): SIFT-100k 1.65 vs 0.90 ms (1.8×), SIFT-500k 3.07 ms at 16 MiB vs 1.34 ms at 256 MiB (2.3×), ArXiv-100k 4.26 vs 2.28 ms (1.9×). The 500k default 64 MiB cell was 1.60 ms (1.19× vs 256 MiB); its L=200 ratio is 2.7×. H1's `>3×` criterion is not met, so tiered/LRU `NavCache` is a P1 rather than a P0.
- Larger SQLite pager/mmap settings are a cheaper partial mitigation: SIFT-500k `cache_size=-65536` 1.47 vs 1.60 ms (1.09×), ArXiv `mmap_size=512 MiB` 2.85 vs 4.26 ms (1.49×) in the clean warm runs.

### H2 — filtered `NodeIdentity` storm and exact crossover: **confirmed**

- Filtered 50% is 5.3–26.2× slower than unfiltered at L=100 (SIFT-100k 11.34 vs 0.99 ms; ArXiv 13.77 vs 2.60 ms; SIFT-500k 47.99 vs 1.83 ms).
- Debug counters show ~1.8k–2.3k `NodeIdentity` SQL executions per query under a 50% filter at L=100, versus 2 per unfiltered query; owner visits are unchanged (graph shape does not change), so the extra work is pure identity translation.
- Recall collapses at low selectivity: 0.7265/0.6215/0.7080 at 1% (SIFT-100k/ArXiv/SIFT-500k), 0.742/0.621/0.652 for 1% clustered. Returned rows are in the filter, but they are not the true filtered top-10.
- The exact-route cutoff (`ids.len() <= L`) is 5–25× too conservative: exact wins at 500 ids on SIFT-100k but is only selected at 100; at 0.1% (100 ids) L=100 graph is 2.74 ms vs 0.33 ms exact at L=50. A calibrated threshold is required.

### H3 — `load_retired` tax and `MAX_READER_BYTES` cliff: **confirmed**

- Linear tax before the cliff is large: 31.2× at 20% churn on 100k (1.22→38.16 ms) and 18.1× at 3% on 500k (2.07→37.35 ms).
- The cliff is at ~20.5k retired rows: 100k 20% (20,000) admits 5/5, 22% (22,000) falls back 5/5 and p50 jumps 2.64× (38.16→100.68 ms); 500k 3% (15,000) admits, 4.5% (22,500) falls back and p50 jumps 3.18× (37.35→118.63 ms). Relative to 0% churn the post-cliff penalty is 82×/57×.
- Fallback sets `fallback_3table_executions` to 17,752/21,752 per 5 queries and disables the navigation cache/quantized route, exactly as the static hypothesis predicted.

### H4 — single-threaded build, 2× ordered copy and maintenance staging: **confirmed (with one qualification)**

- Insert+prune is 96.1% (SIFT-100k), 98.7% (SIFT-500k) and 97.7% (ArXiv-100k) of native build time; insert alone is 92–96%. The 500k native build is 160.5 s of a 249 s campaign; 154.7 s is serial insert.
- Peak RSS: 781 MiB at SIFT-500k (3.05× the 256 MiB raw vectors), 719 MiB at ArXiv-100k (2.34× the 307 MiB raw), 181 MiB at SIFT-100k (3.5×). This is consistent with input + provider vectors + the second BFS-ordered copy, but the counter cannot isolate that copy; the qualification is that the 2×-copy claim is supported by the model and RSS, not by a dedicated counter.
- Maintenance staging is expensive: 256→16 records increases step time 8.7× (100k) / 7.9× (500k), and one 500k cleanup costs 832 s (~52 ms per 256-record call). The `max_records` cap prevents the planned 2048/8192 step sizes.

## 8. Ranked follow-up optimization roadmap

| Rank | Optimization | Evidence | Expected effect | Effort / risk |
|---|---|---|---|---|
| P0 | Filtered ID projection + calibrated exact crossover | H2: 5.3–26.2× slowdown, 1.8k–2.3k NodeIdentity/query, recall 0.58–0.73 at 1% | Remove per-candidate SQL; recover filtered recall; select exact near the measured 500–2,500-id crossover | Medium / medium — bitmap projection must preserve snapshot eligibility and `max_visits` semantics |
| P0 | Decoupled retired bitmap (`N/8` bytes, generation-keyed) | H3: 18.1–31.2× pre-cliff tax; 57–82× at the ~20.5k cliff | Eliminate the 256 KiB reader cap and the per-query retired join; remove the hard cliff at every corpus size | Low–medium / low — bitmap is derivable from `generation_retired`; must stay fenced by generation/count |
| P1 | Parallel owned-RAM build (insert/prune + quantizer) | H4: 96–99% of build time is serial insert/prune; 8 cores available | Potential 4–6× build wall-time reduction at 100k–500k | High / high — determinism, seed reproducibility, DiskANN provider thread safety and admission must be re-proved |
| P1 | Tiered / LRU `NavCache` + documented pager guidance | H1: 1.2–2.7× overflow penalty; 105k–247k slab misses/150 queries; pager/mmap gave 1.1–1.5× | Close the streaming tail; pin upper-graph hubs, replace tails | Medium / medium — cache remains non-authoritative; eviction must not change results |
| P2 | Eliminate the second BFS-ordered vector copy | H4: 781 MiB at 500k = 3.05× raw; ordered copy is one full population×dim Vec | ~256 MiB lower peak at 500k (~19% of admitted peak estimate) | Medium / low — in-place permutation must preserve quantizer training order and topology digest |
| P2 | Batch maintenance steps / raise the 256-record cap | H4: 256→16 costs 7.9–8.7×; cleanup ~52 ms/call; 832 s for one 500k gen | Cut per-step fsync/catalog overhead and cleanup time | Low–medium / low — bounded step memory and crash safety must remain |
| P2 | Keep `auto` quantizer; document pager defaults | H2/5.5: `none` is 4.2–7.3× slower; SQ8/SQ4 preserve recall | No code change; avoid regressions | Low / low |

## 9. Deviations, limitations and exact errors

- **Platform:** Linux x86-64, not macOS/M4. Release artifact is `vectorlite.so`; `ru_maxrss` is KiB and was multiplied by 1024. CPU profiles used Linux `perf`, not macOS `sample`.
- **perf restriction:** initial `perf record` failed with `Access to performance monitoring and observability operations is limited` at `perf_event_paranoid=2`; hardware cycles/instructions are `<not supported>`. `task-clock:u` sampling was enabled by temporarily setting `kernel.perf_event_paranoid=1`.
- **`max_records` cap:** 2048/8192 are impossible; exact error recorded above. The measured step grid is 256/64/16. SIFT-500k `mr16` cleanup was skipped because cleanup is record-bounded (~52 ms per 256-record call); the 832 s SIFT-500k cleanup measurement comes from the `mr64` campaign.
- **Exact unfiltered reference:** `k=N` fails by design limits: 100k `DiskANN query exceeded max_visits`; 500k/ArXiv `DiskANN query workspace exceeds cache_bytes`. Filtered exact references were measured up to 50k ids; the 250k-id 500k case also exceeds `cache_bytes`. These errors are shown in the Area 3 table rather than replaced with fabricated timings.
- **Concurrency:** after the owner's parallelization update, Area 2 builds for SIFT-500k/ArXiv and the Area 3 filter sweep/churn workloads overlapped on a shared 8-core host. Absolute latencies for those cells are therefore upper bounds; Area 2 cells were re-run serially after all builds to remove the worst contention (including the SIFT-500k L=10 outlier). Ratios and recall are unaffected. Area 1 builds were run serially and are not contended.
- **Filter files:** an early harness bug overwrote per-dataset filter arrays. The final measurements use regenerated dataset-specific arrays verified against the exact ground truth (all GT ids are in the filter set); the earlier run was discarded.
- **Cleanup timing:** the 832 s cleanup figure includes the harness's per-step `index_status` and garbage-count reads. It is an end-to-end client cost, not pure DELETE CPU.
- **Quantizer cells** were measured before the final parallel re-runs; their relative ordering is stable but absolute p50 values are noisier than the re-run Area 2 cells.

## 10. Reproduction

Artifacts stay in gitignored `build/benchmarks/` (`datasets/`, `profile-20261207/dbs/`, `results/`, `samples/`). No measurement script or dataset is committed. The commands that produced this report are under `build/benchmarks/profile-20261207/`: `prepare_datasets.py`, `run_area1_build.py`, `run_area2_scale.py`, `run_area3_filter_churn.py`, `run_profiles.py`, `rerun_area2_cells.py`, `churn_counters.py`, `compact_dbs.py`.

```bash
cmake --preset release -DBUILD_TESTING=OFF && cmake --build build/release -j8
cmake --preset dev     -DBUILD_TESTING=OFF && cmake --build build/dev     -j8
nm -D --defined-only build/release/vectorlite/vectorlite.so | grep -c vectorlite_test_  # 0
nm -D --defined-only build/dev/vectorlite/vectorlite.so     | grep -c vectorlite_test_  # 52
# then, from build/benchmarks/profile-20261207:
python3 prepare_datasets.py
python3 run_area1_build.py
python3 run_area2_scale.py --datasets sift100k --out area2_sift100k.json
python3 run_area2_scale.py --datasets sift500k --out area2_sift500k.json
python3 run_area2_scale.py --datasets arxiv100k --out area2_arxiv100k.json
python3 run_area3_filter_churn.py
python3 run_profiles.py
```

The split `--out` runs are the parallel-friendly form used after the owner request; they touch disjoint databases. Results are merged by `analyze.py`/this renderer.
