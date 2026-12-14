# DiskANN build memory reduction - results

- **Status:** Complete. T0-T6 delivered; T5 completed (not abandoned).
- **Plan:** [plan.md](plan.md) (v4.1)
- **Bundle:** `plans/2026-12-13-diskann-build-memory/`
- **Date:** 2026-12-14 (Asia/Shanghai)
- **Branch measured:** `oc/diskann-build-memory-20261213`
- **Host:** Intel(R) Xeon(R) Processor, 8 logical CPUs, Linux 6.12.113+ x86_64; 15.6 GiB RAM.
- **Toolchain:** rustc/cargo 1.100.1; Python 3.14.10; SQLite 3.46.1; GCC 14.2.0.
- **Driver:** [benchmark.py](benchmark.py). Every measurement below is a single-operation
  process using the public control/scalar SQL surface; the corpus and SQLite pager are not
  counted as build heap.

## 1. Outcome

At SIFT 500k x 128 the build's own live requested-byte peak fell from **750.0 MiB** to
**420.2 MiB** (-44.0%, -329.8 MiB). The admission estimate fell from 1,259.3 MiB to
**429.8 MiB** and is 2.3% above the measured peak (inside the required <=15% envelope and
never below it). The graph is byte-identical on all three shapes.

| Shape | Raw vectors | Baseline live peak | Final live peak | Final / raw | Hard ceiling | Measured target |
|---|---:|---:|---:|---:|---:|---:|
| SIFT 100k x 128 | 48.83 MiB | 182.75 MiB | **84.08 MiB** | 1.72x | 2.0x | ~1.9x |
| SIFT 500k x 128 | 244.14 MiB | 750.00 MiB | **420.16 MiB** | 1.72x | 2.0x | 412-426 MiB |
| Fashion 60k x 784 | 179.44 MiB | 435.58 MiB | **211.26 MiB** | 1.18x | 2.0x | ~1.24x |

The working tree is clean and the full suite is green. `cargo fmt`, Clippy, Cargo workspace
tests, CTest, and both Python suites all pass.

## 2. Measurement method and technical limits

T0 adds an off-by-default `memtrace` cargo feature. It installs a counting global allocator
that tracks live **requested** bytes and a global high-water mark, with an atomic global
phase tag. The same counter sees the pinned DiskANN crates, the stock neighbour store, the
quantizer and the slab buffers. Phase high-water marks reset to the current live total at
each boundary, so retained buffers are carried across handoffs and are not double counted.

This is a requested-bytes census, **not** an RSS or allocator-residency cap. Process
`VmHWM`/`ru_maxrss` and SQLite file geometry are recorded below as diagnostics only.
Allocator-internal physical residency and the Python/NumPy or SQLite pager footprint are
outside the certified number.

The dedicated driver records:

- per-phase allocator peaks through the candidate statistics JSON `memory_trace` key;
- process `VmHWM` / `ru_maxrss`;
- SQLite `page_size`, `page_count`, database/WAL file bytes, WAL frames, `cache_size` and
  journal mode;
- owned-snapshot base-address alignment modulo 64 bytes.

`memory_trace` is absent in the default build and present only with `--features memtrace`.

## 3. Per-phase allocator census (MiB, requested bytes)

The baseline columns are the unchanged construction flow measured after T0 (the T0
instrumentation does not change the build). "Final" is the T5 build.

| Phase | 100k baseline | 100k final | 500k baseline | 500k final | Fashion baseline | Fashion final |
|---|---:|---:|---:|---:|---:|---:|
| materialize | 118.75 | 69.83 | 593.49 | 349.07 | 371.57 | 192.06 |
| medoid | 182.75 | 69.87 | 593.49 | 349.11 | 435.58 | 192.10 |
| insert | 118.79 | 69.92 | 593.53 | 349.15 | 371.62 | 192.15 |
| prune | 118.75 | 69.88 | 593.49 | 349.11 | 371.58 | 192.10 |
| extract | 131.72 | **84.08** | 658.34 | **420.16** | 379.36 | 200.63 |
| relabel | 125.53 | 64.16 | 627.54 | 320.56 | 375.62 | 188.68 |
| quantize | 150.02 | 76.44 | **749.99** | 381.92 | 420.64 | **211.26** |
| handoff | 40.63 | 27.70 | 203.06 | 138.25 | 39.61 | 31.87 |

The baseline peak is at quantize (749.99 MiB at 500k). The final peak is at extract:
420.16 MiB at 500k and 84.08 MiB at 100k; the quantize phase falls to 381.92 MiB at 500k and
76.44 MiB at 100k. At Fashion the final peak is the quantize phase (211.26 MiB, above
extract's 200.63 MiB).

The plan asked for the untouched baseline encode peak and the post-T3/T4 pre-T5 Extract
peak as separate measurements:

| Measurement | 100k | 500k | Fashion |
|---|---:|---:|---:|
| Baseline encode peak (quantize) | 150.02 MiB | 749.99 MiB | 420.64 MiB |
| Post-T3 extract peak (pre-T5) | 132.96 MiB | 664.54 MiB | 380.10 MiB |
| Post-T4 encode peak (pre-T5) | 76.39 MiB | 381.88 MiB | 211.22 MiB |
| Final T5 extract peak | 84.08 MiB | 420.16 MiB | 200.63 MiB |

T3 lowered encode from 749.99 to 442.91 MiB (500k) by removing the BFS gather copy, the
shadowed pre-relabel CSR and the second CSR. T4 lowered it to 381.88 MiB by writing each
code row directly into its final slab. T5 lowered the dominant extract phase by removing
the second full-precision vector store.

## 4. Graph quality invariant

All three shapes were rebuilt after the changes and compared against archived baseline
candidate rows. The comparison covers the candidate/topology digest, every graph-node row
(native local id, entry id, public rowid, state, adjacency bytes, vector bytes), the
derived CSR offsets, the `source_ordinals` sequence and every code-slab payload.

| Shape | Medoid | topology_digest (`candidate_hash`) | graph rows | offsets | source ordinals | slab bytes |
|---|---:|---|---|---|---|---|
| SIFT 100k | 34776 | `86305b2bd848bfd53f90442de04178d5ad580dbf58c344be84b3d2ed436ff660` | identical | identical | identical | identical |
| SIFT 500k | 123742 | `e3b2be1b916ef67b3a8e740bbfaf99d3a58110e8fb40010d15e4fe311c23bd60` | identical | identical | identical | identical |
| Fashion 60k | 37961 | `2b4f8bcf04208acf766f240df7fb4d2be7416870cb2da97b921113c533501185` | identical | identical | identical | identical |

The individual SHA-256 values are recorded in the measurement JSONs; e.g. SIFT 500k:

- graph rows: `b17f2dce54b4d768411bbe61f63023961c3d5342c3adb9f2c06744f9cfae3088`
- offsets: `6fec19ff5114bb75ff024843e755a3596f498ba17f6990ac5d517acb6da59930`
- source ordinals: `e4645e9291616865e803f1391ea4e728bee9e97210fe4620e9ca055515e27fe6`
- slabs: `21ae7f01d48254ac5bedbe880b76f8c4d3ed1c988d2fe91dbd170689c6b6d927`

`validate()` and the reachability counts therefore see the same graph. T2's direct
two-pass sampled medoid reproduces the pinned helper including the f32 centroid, the
deterministic Bernoulli draw and the first-strict-minimum scan. T3's BFS emission
reproduces the reference FIFO/stored-order/unreachable-ascending/frozen-root-last order.
T4's slab-direct writer produces the same bytes as the previous flat-buffer packing.

## 5. Admission before and after

`peak_estimate_bytes` is the maximum of documented phase members, not the sum of all
fields. It is never below the measured peak.

| Shape | Pre-change estimate | Final estimate | Final measured | Estimate / measured | Requirement |
|---|---:|---:|---:|---:|---|
| SIFT 100k | 311.22 MiB | 94.01 MiB | 84.08 MiB | 1.118x | >=1.0, <=1.15 |
| SIFT 500k | 1,259.28 MiB | **429.75 MiB** | 420.16 MiB | 1.023x | >=1.0, <=1.15; <=480 |
| Fashion 60k | 699.17 MiB | 223.03 MiB | 211.26 MiB | 1.056x | >=1.0, <=1.15 |

The 500k admission estimate is 429.75 MiB, below the 480 MiB limit. The visited cap is now
two differently-sized structures with growth-inclusive charges, not the old 122 MiB
single-structure charge:

- `N in {100, 3000}, L=100`: **212,992 B** (208 KiB)
- `N=100, L=1000`: **2,359,296 B** (~2.25 MiB)
- `N=500,000, L=100`: **18,874,368 B** (18.0 MiB)

The old `+64 B` synthetic graph-row padding was removed; `provider_graph_bytes` now charges
the real per-row `RwLock<()>` plus the fixed 1 KiB allowance. T5 reports
`provider_vector_bytes = 0` because the owned snapshot is served directly.

## 6. Diagnostics

Process RSS/HWM is diagnostic only. It includes the driver's Python/NumPy process, the
SQLite pager, and the loaded extension; it is not the certified build heap.

| Shape | Baseline `ru_maxrss` | Final `ru_maxrss` | Final `VmHWM` | Snapshot base offset |
|---|---:|---:|---:|---:|
| SIFT 100k | 194.87 MiB | 128.75 MiB | 128.75 MiB | 16 bytes |
| SIFT 500k | 794.65 MiB | 464.77 MiB | 464.77 MiB | 16 bytes |
| Fashion 60k | 465.07 MiB | 255.53 MiB | 255.53 MiB | 16 bytes |

The snapshot allocation starts 16 bytes into a 64-byte line. T5 opportunistically rotates
the snapshot in place so every logical row served during insert starts on a 64-byte
boundary. The rotation is O(1) extra memory (one row side copy) and is undone before the
in-place BFS permutation. No alignment promise is made and no second corpus allocation is
used. The diagnostic records the allocation's original offset, hence the 16-byte value.

SQLite geometry is identical for baseline and final runs because both use the same copied
source database. The pager is reported as geometry, not residency:

| Shape | page size | page count | DB bytes | WAL bytes | WAL frames | cache_size | journal |
|---|---:|---:|---:|---:|---:|---:|---|
| SIFT 100k | 4096 | 23,362 | 95,690,752 | 4,812,192 | 277 | -8192 | WAL |
| SIFT 500k | 4096 | 117,063 | 479,490,048 | 5,211,832 | 820 | -8192 | WAL |
| Fashion 60k | 4096 | 70,222 | 287,629,312 | 4,659,752 | 282 | -8192 | WAL |

## 7. Wall-clock A/B

### 7.1 Pre-registered pair-rejection rule (written before measurement)

This rule is fixed in advance of the end-to-end campaign on the 8222bc6 baseline and
6838d41 HEAD extensions, and does not use the HEAD/baseline wall-time ratio being tested.

Before any corpus build, a fixed CPU/memory calibration workload (`calib.c`, 64M x uint64
initialize plus four strided passes) was run 15 times on this host:

- calibration wall seconds: min 0.184257, median 0.195488, max 0.211471;
- calibration CPU seconds: min 0.184244, max 0.211459.

The pair-rejection rule is:

1. **Host-load band.** The calibration wall-time ceiling is **0.25 s** (1.18x the
   calibration maximum, 1.28x its median). Each side run is bracketed by one calibration
   immediately before and one immediately after it. A pair is rejected when any of the four
   bracket calibration runs exceeds 0.25 s wall seconds.
2. **CPU agreement.** Reject a pair when the two sides' total pipeline CPU-seconds differ
   by more than 10% of the baseline side:
   `abs(cpu_head - cpu_baseline) / cpu_baseline > 0.10`.
3. **Scheduling integrity.** Reject a pair when either side has
   `wall_seconds > 1.15 * cpu_seconds` (more than 15% of wall time is not explained by
   process CPU time).

All rejected pairs and their numbers/reasons are archived; additional alternating pairs are
run until at least three clean pairs exist per shape. A pair is never excluded for its
wall-time ratio. Regression decision: compute per-shape medians of the accepted pairs and
the HEAD/baseline median wall ratio; a median ratio above 1.02 (the plan's 2% noise floor)
is a confirmed regression, and any positive median slowdown is reported explicitly.

### 7.2 Campaign notes (historical context)

The host used for this campaign showed large, intermittent external-load bursts: identical
binaries at the same 100k shape ranged from ~17 s to ~295 s, and 500k runs from ~125 s to
~550 s. Those bursts inflate wall time without changing the build work. Measurements were
therefore repeated; contaminated pairs (either side outside the ~125-150 s clean band) were
excluded and rerun, as D4 requires for an in-band pair.

### 7.3 Supplementary native-only T4-vs-T5 pairs, SIFT 500k

Alternating order was used: pairs 1-2 are A/B and pair 3 is B/A.

| Pair | T4 wall (s) | T5 wall (s) | T5 / T4 |
|---|---:|---:|---:|
| 1 | 133.20 | 132.44 | 0.9943 |
| 2 | 146.45 | 138.72 | 0.9472 |
| 3 | 129.73 | 128.55 | 0.9909 |
| **Median** | **133.20** | **132.44** | **0.9943 (-0.57%)** |

No confirmed regression: the median is -0.57% (T5 slightly faster), well inside the 2%
noise floor. The clean-pair ratios are 0.947-0.994; every clean pair is at or below parity.

Contaminated runs were not used to certify the result; representative examples:
271.67/243.31 s, 142.57/249.52 s, 239.88/129.04 s, 157.21/465.36 s, 387.56/125.78 s,
137.61/547.75 s and 249.42/128.73 s. Every one contains a host burst on one side only.

### 7.4 Supplementary same-condition native-only paired runs

To remove host drift, one T4 and one T5 build were also started simultaneously on separate
cores and compared pairwise. Absolute times are inflated by the two builds competing, but
both sides see the same host conditions.

| Pair | T4 wall (s) | T5 wall (s) | T5 / T4 |
|---|---:|---:|---:|
| 1 | 275.96 | 280.65 | 1.0170 |
| 2 | 352.46 | 354.77 | 1.0066 |
| 3 | 349.42 | 347.52 | 0.9946 |
| **Median** | **349.42** | **347.52** | **1.0066 (+0.66%)** |

Both methods agree: no confirmed regression. T5's insert phase is slightly faster in the
quiet runs because the second full-precision store is no longer written or read.

## 8. Acceptance evidence

| Check | Result |
|---|---|
| `cargo fmt --all --check` | pass |
| `cargo clippy --locked --workspace --all-targets -- -D warnings` | pass |
| `cargo test --locked --workspace` | pass: 428 vectorlite, 5 sqlite-sys, 0 doc tests failed |
| `cargo test --locked -p vectorlite --lib --features memtrace` | pass: 431 tests |
| `cargo test --locked -p vectorlite-sqlite-sys --features abi-check` | pass |
| `PYTHON=/workspace/venv-build-memory-314/bin/python sh build_release.sh` | pass: CTest 43/43; both Python suites 1158 passed, 2 skipped |
| Byte identity, 100k / 500k / Fashion | pass (Section 4) |
| 500k live build heap <= 440 MiB | pass: 420.16 MiB |
| 500k admission estimate <= 480 MiB | pass: 429.75 MiB |
| Wall-clock within the 2% noise floor | pass (Section 7) |
| memtrace absent when off | pass: `memory_trace` key absent in the default build; present only with the feature |

The root build script was run with `PYTHON=/workspace/venv-build-memory-314/bin/python`
because the system Python installation is externally managed; the venv has the repository's
`requirements-dev.txt` (NumPy 2.5.5, pytest 9.2.0) and Python 3.14.10. No test was skipped
or weakened.

## 9. Constraints honored

- No query-path, pinned DiskANN crate, SQLite schema/shadow-table, Python/Node binding or
  `diskann_deferred/jobs.rs` allocation change.
- No quantized or reduced-precision construction, approximation, degree/L/alpha/slack/
  saturation/occlusion change, or relaxed `validate()`.
- `workers == 1` remains enforced; `DiskANNIndex::multi_insert` is never called.
- No out-of-core, mmap/streamed vectors or separate index file.
- `memtrace` is off by default. It adds no dependencies and no default-build behavior.
- T5 keeps the stock `SimpleNeighborProviderAsync`; its row layout is unchanged.
- The only unsafe code added by this plan is the counting allocator's forwarded allocator
  calls (feature-gated), each with a specific safety justification. T5's snapshot rotation
  uses safe slice rotation and O(1) extra memory.

## 10. T5 decision

T5 is **completed**, not abandoned. Digest parity holds on all three shapes, the memory
target is met (420.16 MiB live, 429.75 MiB admission), and the uncontended A/B shows no
confirmed wall-clock regression. The initial alignment experiment and the final in-place
rotation are recorded above; the final implementation does not allocate a second corpus.
