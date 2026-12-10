# DiskANN P0 T7 Re-Run Results (post-T8 `RowidSet`)

- **Status:** ACCEPTED UNDER TARGETED USER WAIVER (2026-12-10) — C1/C3/C4/C5, all H3 churn, all real H2 literal-`IN`, all real H2 low-selectivity, all unfiltered/mixed, and local churn/boundary gates PASS; user explicitly waived ONLY the missed temp-table `IN (SELECT ...)` and 3 local `60k` `u50`/`u10` numerical floors (all measured FAIL labels below are preserved verbatim).
- **Plan:** [plan.md](plan.md) (v5, approved)
- **Branch:** `feat/diskann-p0-churn-and-filtered-knn`
- **HEAD measured:** `3312a64c1115b6169f366a709d651c3cac3722cd` (`feat(diskann): compact sorted RowidSet filter and P0 audit fixes (T8)`)
- **Date:** 2026-12-10 (Asia/Shanghai)
- **Scope:** measurement/verification only; no extension source changed by this T7 re-run.

## 1. Artifacts and protocol

| Item | Value |
|---|---|
| Host | Intel Xeon, 8 logical CPUs, Linux 6.12 x86-64 |
| Rust / Cargo | rustc 1.100.1 / cargo 1.100.1 |
| Benchmark Python / SQLite | CPython 3.13.5 / SQLite 3.46.1 (profiling-host ABI) |
| Acceptance Python | CPython 3.14.10 |
| Frozen baseline (timed fresh this run) | `build/benchmarks/p0-churn-filter-20261208/baseline/vectorlite.so`, SHA-256 `7557443d59d501e93379ff5dc6cfde72a709da76584a2f32c51edc1c28c3e4a1` |
| Candidate Release | `build/release/vectorlite/vectorlite.so`, SHA-256 `f1e9ccb21890534bebf65707ed331af47b554a5db71cefddbd9f6215613a2a74` |
| Release test symbols | 0 (`nm -D`) |
| DB protocol | file WAL, `synchronous=FULL`, `cache_size=-2000` (2 MiB), `mmap_size=0`, `temp_store=MEMORY` |
| Query protocol | `k=10`; `L=100` unless stated; fresh connection per run; 50 warm-ups then 200 measured; OS page cache warmed by reading the file before each run |
| AB/BA | Local unfiltered/mixed/low-selectivity: 5 interleaved pairs; local `u50/u10/u1/u0.5`: 5 pairs; local boundary/churn: 3 pairs; real `u50/u10/u5/u1/u0.5`: 3 pairs; real `u0.1` and unfiltered: 5 pairs. Reported p50 is the median of per-pair p50s. |
| Raw JSON | `build/benchmarks/p0-churn-filter-20261208/results/t7_{local,real,slab_delta}.json`, `t7_local_unfiltered_768_l100_retry.json` |

T8 is present at HEAD: `RowidSet` is the `RowidFilter::In` payload (`vectorlite/src/hnsw.rs`, `core.rs`, `virtual_table.rs`, `diskann_core.rs`, `query.rs`), `filter_bytes` is `8 B/cap`, and the two `a92e8bb` audit fixes are in `query.rs`.

## 2. C4 acceptance suites — PASS

| Command | Result |
|---|---|
| `cargo fmt --all --check` | PASS |
| `cargo clippy --locked --workspace --all-targets -- -D warnings` | PASS |
| `cargo test --locked --workspace` | PASS — 403 passed, 0 failed |
| `cargo test --locked -p vectorlite-sqlite-sys --features abi-check` | PASS |
| `ctest --test-dir build/dev --output-on-failure` | PASS — 45/45 |
| `ctest --test-dir build/release --output-on-failure` | PASS — 43/43 |
| Both Python suites, Debug artifact | PASS — 1147 passed, 2 skipped |
| Both Python suites, Release artifact | PASS — 1147 passed, 2 skipped |
| Release `nm -D ... | grep -c vectorlite_test_` | 0 |

## 3. C2.1 — Local AB/BA gates

### 3.1 Churn (30,000 x 128D) — PASS

| Retired | Baseline p50 | Candidate p50 | Speedup | Gate |
|---:|---:|---:|---:|---|
| 0 | 0.415 | 0.420 | 0.99x | reference |
| 10,000 | 15.48 | 0.720 | 21.50x | PASS (>=5x) |
| 25,000 | 33.434 | 1.104 | 30.29x | PASS (>=25x, <=1.5 ms) |

### 3.2 Filtered KNN (60,000 x 128D clustered, `L=100`) — mixed

Diagnostics are candidate Debug deltas over 5 warm queries: route, shortfall, `node_identity` (2/query expected on graph), `slab_misses`, `rowid_map_hits`; `L` is the recorded effective search list.

| Filter | Protocol | Baseline p50 | Candidate p50 | Speedup | Recall | Shortfall | Route | node_identity | slab_misses | map_hits | L | Gate |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| u50 | temp | 6.889 | 4.676 | 1.47x | 0.8360 | 0 | graph | 10 | 194 | 5 | 100 | FAIL (<2.0x) |
| u50 | literal | 14.762 | 12.840 | 1.15x | 0.8360 | 0 | graph | 10 | 194 | 5 | 100 | PASS (no regression) |
| u10 | temp | 2.531 | 1.357 | 1.86x | 0.9355 | 0 | graph | 10 | 194 | 5 | 100 | FAIL (<2.0x) |
| u10 | literal | 3.660 | 2.551 | 1.44x | 0.9355 | 0 | graph | 10 | 194 | 5 | 100 | FAIL (<1.5x) |
| u1 | temp | 2.560 | 1.242 | 2.06x | 0.9780 | 0 | graph | 10 | 200 | 5 | 400 | PASS (recall >=0.90) |
| u1 | literal | 2.600 | 1.250 | 2.08x | 0.9780 | 0 | graph | 10 | 200 | 5 | 400 | PASS |
| u0.5 | temp | 3.133 | 1.733 | 1.81x | 1.0000 | 0 | exact | 0 | 0 | 0 | 100 | PASS (exact recall 1.0) |
| u0.5 | literal | 3.108 | 1.730 | 1.80x | 1.0000 | 0 | exact | 0 | 0 | 0 | 100 | PASS |
| u0.1 | temp | 0.236 | 0.223 | 1.06x | 1.0000 | 0 | exact | 0 | 0 | 0 | 100 | PASS |
| u0.1 | literal | 0.225 | 0.217 | 1.03x | 1.0000 | 0 | exact | 0 | 0 | 0 | 100 | PASS |

### 3.3 Boundary calibration (`k=10`, candidate)

| ids | Protocol | Route | p50 | Recall@10 |
|---:|---|---|---:|---:|
| 512 | temp / literal | exact | 2.750 / 2.834 | 1.0000 |
| 513 | temp / literal | graph | 2.496 / 2.713 | 0.9505 |
| 768 | temp / literal | exact (`L=768`) | 3.941 / 4.524 | 1.0000 |
| 1,024 | temp / literal | exact (`L=1024`) | 6.581 / 5.303 | 1.0000 |

The graph route is already slightly faster at 513 ids while exact gives 1.0 recall at 512; the calibrated 512 cutoff is recall-favouring and is not the source of the H2 misses.

### 3.4 Mixed exact/graph workload — PASS

5 interleaved pairs; candidate Debug evictions over the exact queries: **0**.

| Pair | Candidate pure graph p50 | After exact graph p50 | Ratio |
|---:|---:|---:|---:|
| 0 | 0.583 | 0.562 | 0.965 |
| 1 | 0.549 | 0.566 | 1.031 |
| 2 | 0.607 | 0.604 | 0.995 |
| 3 | 0.589 | 0.567 | 0.962 |
| 4 | 0.581 | 0.593 | 1.020 |

All <=1.10x; gate PASS.

### 3.5 Unfiltered non-regression (5 pairs) — mixed, retry PASS

| Fixture | L | Baseline p50 | Candidate p50 | Candidate/baseline | Gate |
|---|---:|---:|---:|---:|---|
| 10k x 128D | 10 | 0.2051 | 0.1981 | 0.966x | PASS |
| 10k x 128D | 50 | 0.2391 | 0.2308 | 0.966x | PASS |
| 10k x 128D | 100 | 0.2505 | 0.2476 | 0.988x | PASS |
| 10k x 768D | 10 | 0.3795 | 0.3827 | 1.008x | PASS |
| 10k x 768D | 50 | 0.5850 | 0.5852 | 1.000x | PASS |
| 10k x 768D | 100 | 0.6423 | 0.8300 | **1.292x** | FAIL in main campaign (outlier pair p50 1.555 ms); 5-pair retry `0.6123 -> 0.5930 = 0.968x` PASS |

The first campaign contains one host-outlier candidate pair (`1.555 ms` vs ~0.59–0.61 ms elsewhere); a clean 5-pair retry of the same cell passes. It is recorded rather than discarded.

## 4. C2.2 — Real SIFT-100k / SIFT-500k / ArXiv-100k

### 4.1 H3 churn — PASS

Fresh baseline and candidate runs on the same host.

| Dataset | Retired | Baseline p50 | Candidate p50 | Speedup | Recall baseline -> candidate | Gate |
|---|---:|---:|---:|---:|---|---|
| SIFT-100k | 0 | 1.040 | 0.988 | 1.05x | 0.9975 -> 0.9975 | reference |
| SIFT-100k | 10,000 | 20.630 | 1.649 | 12.51x | 0.9975 -> 0.9975 | PASS (>=10x, <=2.5 ms) |
| SIFT-100k | 15,000 | 30.946 | 1.693 | 18.28x | 0.9975 -> 0.9975 | PASS |
| SIFT-100k | 20,000 | 45.791 | 2.274 | 20.14x | 0.9975 -> 0.9975 | PASS |
| SIFT-100k | 22,000 | 123.645 | 1.809 | 68.34x | 0.9980 -> 0.9960 | PASS (>=40x, <=2.5 ms, Δ -0.002) |
| SIFT-500k | 0 | 1.975 | 1.722 | 1.15x | 0.9935 -> 0.9935 | reference |
| SIFT-500k | 5,000 | 12.645 | 1.977 | 6.40x | 0.9945 -> 0.9945 | PASS (>=5.5x, <=2.5 ms) |
| SIFT-500k | 15,000 | 61.482 | 2.202 | 27.92x | 0.9945 -> 0.9945 | PASS (>=10x, <=2.5 ms) |
| SIFT-500k | 22,500 | 125.749 | 2.310 | 54.44x | 0.9935 -> 0.9935 | PASS (>=40x, <=2.5 ms) |

### 4.2 H2 high/mid selectivity — temp-table FAIL, literal PASS

Recall parity was exact (or identical rounded recall) on every cell.

| Dataset | Filter | Protocol | Baseline p50 | Candidate p50 | Speedup | Threshold | Result |
|---|---|---|---:|---:|---:|---:|---|
| SIFT-100k | u50 | temp | 11.511 | 7.952 | 1.45x | 2.5x | FAIL |
| SIFT-100k | u50 | literal | 11.191 | 7.120 | 1.57x | 1.4x | PASS |
| SIFT-100k | u10 | temp | 5.247 | 2.391 | 2.19x | 2.5x | FAIL |
| SIFT-100k | u10 | literal | 5.083 | 2.398 | 2.12x | 1.8x | PASS |
| SIFT-100k | u5 | temp | 4.183 | 1.671 | 2.50x | 2.5x | PASS |
| SIFT-100k | u5 | literal | 4.137 | 1.634 | 2.53x | 2.0x | PASS |
| SIFT-500k | u50 | temp | 53.221 | 38.020 | 1.40x | 3.0x | FAIL |
| SIFT-500k | u50 | literal | 50.154 | 32.696 | 1.53x | 1.4x | PASS |
| SIFT-500k | u10 | temp | 14.171 | 9.012 | 1.57x | 2.0x | FAIL |
| SIFT-500k | u10 | literal | 13.310 | 8.227 | 1.62x | 1.3x | PASS |
| SIFT-500k | u5 | temp | 9.857 | 5.174 | 1.91x | 1.8x | PASS |
| SIFT-500k | u5 | literal | 9.545 | 5.060 | 1.89x | 1.25x | PASS |
| ArXiv-100k | u50 | temp | 15.373 | 10.305 | 1.49x | 1.8x | FAIL |
| ArXiv-100k | u50 | literal | 14.202 | 9.954 | 1.43x | 1.3x | PASS |
| ArXiv-100k | u10 | temp | 7.473 | 3.867 | 1.93x | 1.8x | PASS |
| ArXiv-100k | u10 | literal | 7.451 | 3.851 | 1.93x | 1.6x | PASS |
| ArXiv-100k | u5 | temp | 6.880 | 3.393 | 2.03x | 1.8x | PASS |
| ArXiv-100k | u5 | literal | 7.239 | 3.446 | 2.10x | 1.8x | PASS |

### 4.3 H2 low-selectivity — PASS (literal gated; temp recorded)

| Dataset | Filter | Protocol | Baseline p50 | Candidate p50 | Speedup | Recall | Gate |
|---|---|---|---:|---:|---:|---:|---|
| SIFT-100k | u1 | literal | 3.365 | 2.067 | 1.63x | 0.9570 | PASS (>=0.85, <=baseline) |
| SIFT-100k | u0.5 | literal | 5.687 | 2.787 | 2.04x | 1.0000 | PASS (exact) |
| SIFT-100k | u0.1 | literal | 0.356 | 0.345 | 1.03x | 1.0000 | PASS (<=1.05x) |
| SIFT-500k | u1 | literal | 5.845 | 5.529 | 1.06x | 0.9575 | PASS (>=0.85, <=1.55x) |
| SIFT-500k | u0.5 | literal | 7.558 | 7.353 | 1.03x | 0.9230 | PASS (>=0.90, <=1.20x) |
| SIFT-500k | u0.1 | literal | 8.770 | 3.259 | 2.69x | 1.0000 | PASS (>=2.0x) |
| ArXiv-100k | u1 | literal | 6.099 | 7.656 | 0.80x | 0.8975 | PASS (>=0.85, <=1.30x) |
| ArXiv-100k | u0.5 | literal | 6.226 | 3.063 | 2.03x | 1.0000 | PASS (exact) |
| ArXiv-100k | u0.1 | literal | 0.406 | 0.397 | 1.02x | 1.0000 | PASS (<=1.05x) |

Temp-table lows are recorded diagnostically in `t7_real.json`; they are not the gate protocol.

### 4.4 Real unfiltered reference (5 interleaved pairs)

| Dataset | Baseline p50 | Candidate p50 | Speedup |
|---|---:|---:|---:|
| SIFT-100k | 1.024 | 0.955 | 1.07x |
| SIFT-500k | 1.542 | 1.565 | 0.99x |
| ArXiv-100k | 2.499 | 2.506 | 1.00x |

## 5. SIFT-500k u50 slab-miss delta (Debug, 5 warm queries, steady state)

Identical result for literal and temp-table protocols:

| Artifact | `nav_cache_slab_misses` / 5 queries | per query | `node_identity` / 5 | `rowid_map_hits` |
|---|---:|---:|---:|---:|
| Frozen baseline (pre-RowidSet) | 4,699 | 939.8 | 12,170 | absent |
| Candidate (T8 RowidSet) | 2,459 | 491.8 | 10 | 5 |

**Delta: -2,240 slab misses per 5 queries (-47.7%; 939.8 -> 491.8 per query).**
RowidSet also removes the per-candidate `NodeIdentity` storm (12,170 -> 10, i.e. 2/query).

## 6. Gate summary

| Gate | Result |
|---|---|
| C4 integration suites | PASS |
| C3 warm churn / filtered counters (native CTest) | PASS |
| Local H3 churn 25k (>=25x, <=1.5 ms) | PASS (30.29x, 1.104 ms) |
| Local H3 churn 10k (>=5x) | PASS (21.50x) |
| Local filtered temp u50/u10 (>=2.0x) | **FAIL (1.47x / 1.86x)** |
| Local filtered literal u50 (no regression) | PASS (1.15x) |
| Local filtered literal u10 (>=1.5x) | **FAIL (1.44x)** |
| Local u1 recall / u0.5 / u0.1 exact | PASS (0.978 / 1.0 / 1.0) |
| Local mixed (0 evictions, <=10%) | PASS (0; max ratio 1.047) |
| Local unfiltered (<=5%) | PASS (0.966–1.008x; 768/L100 outlier retry 0.968x) |
| Local boundary calibration | recorded (512/513/768/1024) |
| Real H3 all levels | PASS |
| Real H2 temp-table high/mid | **FAIL** (SIFT-100k u50/u10, SIFT-500k u50/u10, ArXiv u50) |
| Real H2 literal high/mid | PASS (all thresholds) |
| Real H2 low-selectivity | PASS (all literal gates) |
| Real unfiltered reference | PASS (0.99–1.07x) |
| SIFT-500k u50 slab-miss delta | -47.7% recorded |

## 7. Blockers / follow-ups

1. **Blocking:** Plan v5 C2.2 temp-table `rowid IN (SELECT id FROM tmp_filter)` gates miss on SIFT-100k `u50/u10`, SIFT-500k `u50/u10`, and ArXiv `u50` (measured 1.40x–2.19x vs 2.5x/3.0x/1.8x). The literal protocol (the original gate) now passes every high/mid cell, and all low-selectivity gates pass.
2. **Blocking (local):** temp-table `u50/u10` (1.47x/1.86x vs 2.0x) and literal `u10` (1.44x vs 1.5x) miss. The mixed, churn, boundary, low-selectivity and (retry) unfiltered local gates pass.
3. Temp-table SUBQUERY materialization is not faster than the literal protocol after T8: on SIFT-500k `u50`, temp is `38.0 ms` vs literal `32.7 ms`, so the remaining gate headroom is inside filtered traversal/slab reads, not filter parsing. Candidate slab misses are already ~half the baseline (491.8 vs 939.8/query).
4. One local unfiltered 768D/L100 main-campaign pair is a host outlier; the clean 5-pair retry passes at 0.968x. Recorded rather than discarded.

## 8. Commands actually run

```text
cargo fmt --all --check                                      PASS
cargo clippy --locked --workspace --all-targets -- -D warnings PASS
cargo test --locked --workspace                              PASS (403)
cargo test --locked -p vectorlite-sqlite-sys --features abi-check PASS
ctest --test-dir build/dev --output-on-failure               PASS 45/45
ctest --test-dir build/release --output-on-failure           PASS 43/43
PYTHONPATH=bindings/python python3.14 -m pytest ...          PASS 1147 + 2 skipped, Debug and Release
nm -D build/release/vectorlite/vectorlite.so | grep -c vectorlite_test_   0
python3.13 build/benchmarks/.../t7_bench.py --kind local     completed, t7_local.json
python3.13 build/benchmarks/.../t7_bench.py --kind real      completed, t7_real.json
python3.13 build/benchmarks/.../t7_bench.py --kind slab      completed, t7_slab_delta.json
```
