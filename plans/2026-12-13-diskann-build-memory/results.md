# DiskANN build memory reduction - results

- **Status:** Complete. T0-T6 delivered; T5 completed (not abandoned).
- **Plan:** [plan.md](plan.md) (v4.1)
- **Bundle:** `plans/2026-12-13-diskann-build-memory/`
- **Date:** 2026-12-15 (Asia/Shanghai); T0-T6 acceptance 2026-12-14, end-to-end Section 7 added 2026-12-15.
- **Branch measured:** `perf/query-hot-path-batching` at `6838d41` (baseline `8222bc6`); T0-T6 work originally landed from `oc/diskann-build-memory-20261213`.
- **Host:** Intel(R) Xeon(R) Processor, 8 logical CPUs, Linux 6.12.115+ x86_64; 15.6 GiB RAM.
- **Toolchain:** rustc/cargo 1.100.1; Python 3.14.10; SQLite 3.54.1; GCC 14.2.0; CMake 3.31.6; Ninja 1.12.1.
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

At the T0-T6 acceptance run the working tree was clean and the full suite was green:
`cargo fmt`, Clippy, Cargo workspace tests, CTest, and both Python suites all passed.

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

Extended 500k A/B + profiling campaign pre-registration (2026-12-15):
[`preregistration-2026-12-15-extended.md`](preregistration-2026-12-15-extended.md)
SHA-256 `e24f63efabe0238e096f7ee3490a8847a450de376f2acae0e5f9f0bc8cb7b6ee`,
committed as `e4d544669d7e39b289c8c1e8521bfccc340c56cc` at
2026-12-15 02:28:50 UTC (`10:28:50 +0800`) before any Part A profiling or Part B
measurement/corpus build. Its rule is unchanged from the rule below.

This rule was committed in `c8603253f9fcded3549d65e37bb72271eca5b451` before any corpus
build for this campaign (pre-registration snapshot of this file SHA-256
`812fdfff2b7f68d10f2053801ad3c5442d00d78ed9807091d830616e311aed46`; driver snapshot
SHA-256 `a167c409e831e77a69451e5a27cb4d35fe07e2fc1339e9c0c5b59829f2a91c88`). It compares
the `8222bc61bb49386c7c158c4872f024523bd15142` baseline against the
`6838d416816c3e718b6ca15a30290f8a0246f8d2` HEAD extensions and does not use the
HEAD/baseline wall-time ratio being tested.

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

### 7.2 End-to-end campaign setup

- **Baseline:** `8222bc61bb49386c7c158c4872f024523bd15142`, built from a clean detached
  worktree at `/workspace/vl-baseline-8222bc6` (vcpkg submodule pinned at
  `0e54c56a29db185d784a3afeb864b8ca822c1866`). Artifact
  `/workspace/vl-baseline-8222bc6/build/release/vectorlite/vectorlite.so` SHA-256
  `66b87ac192a66b425f4bde28aa65d277a2b5410904fb05ccc3781d950462eb27`.
- **HEAD:** `6838d416816c3e718b6ca15a30290f8a0246f8d2`, built in
  `/home/box/repos/worktrees/vectorlite-diskann-e2e-wallclock-ab-20261215` (same pinned
  vcpkg submodule). Artifact
  `/home/box/repos/worktrees/vectorlite-diskann-e2e-wallclock-ab-20261215/build/release/vectorlite/vectorlite.so`
  SHA-256 `16d0651731998da2d03b651980ad1ebf57185d7411c50075d9ab425a6f6667e0`.
- **Host and toolchain:** Intel(R) Xeon(R) Processor, 8 logical CPUs, Linux 6.12.115+
  x86_64, 15.6 GiB RAM; rustc/cargo 1.100.1; GCC/G++ 14.2.0; CMake 3.31.6; Ninja 1.12.1;
  Python 3.14.10 (`/workspace/venv-build-memory-314/bin/python`, SQLite 3.54.1); NumPy
  2.5.5. Both artifacts were fresh builds with the same release configuration:
  `cmake --preset release` (`CMAKE_BUILD_TYPE=Release`) then
  `cmake --build build/release --parallel 8` (Cargo `--locked --release`, vcpkg
  dependencies identical). No build setting differed between the sides; they build
  separate worktrees by design.
- **Corpora:** real corpora at `/workspace/real-corpus-benchmark/data/sift-100k`
  (100,000 x 128), `/workspace/real-corpus-benchmark/data/sift-500k` (500,000 x 128) and
  `/workspace/real-corpus-benchmark/data/fashion-60k` (60,000 x 784), verified against each
  `meta.json` and reusing the corpora previously used by session
  `ses_d90e2a82effe2OaYx5852hDXxs` (no synthetic substitute). Base databases were created
  fresh from those corpora with `benchmark.py create` and copied per run.
- **Timed pipeline (`benchmark.py e2e`):** `index_prepare`, all `index_snapshot_step`
  calls, `index_claim_build`, `vectorlite_index_build`, all `index_import_step` calls, all
  `index_validate_step` calls and `index_publish`; total wall runs from immediately before
  `index_prepare` to immediately after `index_publish` returns. `copy_db` is outside the
  timed pipeline and recorded separately. Settings: `max_records=256`, `max_bytes=64 MiB`,
  `memory_budget_bytes=2 GiB`, WAL, `synchronous=OFF`, `cache_size=-8192`, `mmap_size=0`,
  `cache_bytes=67108864`, metric `l2`, quantization `auto`. Each run records the loaded
  extension SHA-256 and asserts the job is published and cleared. The original `build`
  subcommand remains the native-only timing mode for continuity.
- **Protocol:** for each shape, 3 pairs were run in alternating order A/B (baseline then
  HEAD), B/A (HEAD then baseline), A/B; calibration ran immediately before and after every
  side. All accepted and rejected pair records are archived under
  `/workspace/scratch/e2e-wallclock-20261215/raw/<shape>/` (`meta.json`,
  `pairXX-baseline.json`, `pairXX-head.json`, `pairXX.json`, `pairs.json`, `summary.json`)
  with orchestration `run_ab.py` and aggregate `analysis.json` in the same scratch
  directory. `pairs.json` SHA-256: sift-100k
  `fc456f9bda658c78522def1b464c2977ce69eae2fd3b8af9097948ec0d1ab8d5`, sift-500k
  `5032379c86e2ada3a27794d4a97b990f121b5cfd053e9ad28ecb9c0860808cf5`, fashion-60k
  `6300be32f4a70206a06db5f8201148b749769671b075f07feddc2388329aaad3`;
  `analysis.json` `1dfd254f86802e72b8e26e8e79a45d4b9ca6ddea3108f316898ecbb96b0db37f`.

### 7.3 End-to-end wall-clock result (accepted pairs)

| Shape | Baseline median wall (s) | HEAD median wall (s) | HEAD / baseline | Delta | Confirmed regression (>1.02)? |
|---|---:|---:|---:|---:|---|
| SIFT 100k | 24.0637 | 23.9868 | 0.9968 | -0.32% | no |
| SIFT 500k | 172.7172 | 179.7798 | 1.0409 | +4.09% | **yes** |
| Fashion 60k | 31.5508 | 31.6286 | 1.0025 | +0.25% | no |

The decision uses the ratio of the per-side medians, as pre-registered. For transparency,
the median of the per-pair HEAD/baseline ratios is 1.0047 (SIFT 100k), 1.0069 (SIFT 500k)
and 0.9840 (Fashion 60k); SIFT 500k has pair ratios 1.0805, 1.0069 and 0.9793, so its
ratio-of-medians (+4.09%) exceeds the pre-registered 2% noise floor and is reported as a
confirmed regression under that rule, while its pair-ratio median (+0.69%) does not. SIFT
100k and Fashion 60k show no confirmed regression; Fashion's +0.25% median is a positive
slowdown within the 2% noise floor.

### 7.4 Raw accepted and rejected pair data

All 9 pairs (3 per shape) were accepted by the pre-registered rule; **0 pairs were
rejected** and no pair was excluded for its wall-time ratio. Raw numbers per pair:

**SIFT 100k**

| Pair | Order | Baseline wall (s) | HEAD wall (s) | HEAD/base | Baseline CPU (s) | HEAD CPU (s) | CPU diff | Calibration wall (s): base before/after; head before/after |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | A/B | 24.0637 | 24.3251 | 1.0109 | 24.0724 | 24.3351 | 1.09% | 0.178571/0.177162; 0.176603/0.175954 |
| 2 | B/A | 23.8752 | 23.9868 | 1.0047 | 23.8771 | 23.9952 | 0.49% | 0.184187/0.178743; 0.180304/0.183758 |
| 3 | A/B | 25.1462 | 23.5644 | 0.9371 | 25.1502 | 23.5682 | 6.29% | 0.179996/0.191077; 0.185060/0.183585 |

**SIFT 500k**

| Pair | Order | Baseline wall (s) | HEAD wall (s) | HEAD/base | Baseline CPU (s) | HEAD CPU (s) | CPU diff | Calibration wall (s): base before/after; head before/after |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | A/B | 166.3799 | 179.7798 | 1.0805 | 166.4083 | 179.7013 | 7.99% | 0.173840/0.179490; 0.194574/0.190882 |
| 2 | B/A | 185.9296 | 187.2102 | 1.0069 | 185.8877 | 187.1803 | 0.70% | 0.233449/0.193304; 0.189903/0.237114 |
| 3 | A/B | 172.7172 | 169.1485 | 0.9793 | 172.7702 | 169.1481 | 2.10% | 0.202821/0.182466; 0.188186/0.178716 |

**Fashion 60k**

| Pair | Order | Baseline wall (s) | HEAD wall (s) | HEAD/base | Baseline CPU (s) | HEAD CPU (s) | CPU diff | Calibration wall (s): base before/after; head before/after |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | A/B | 32.7891 | 31.7931 | 0.9696 | 32.8041 | 31.8117 | 3.03% | 0.191153/0.193416; 0.187771/0.175841 |
| 2 | B/A | 31.5508 | 31.6286 | 1.0025 | 31.5633 | 31.6468 | 0.26% | 0.173466/0.170957; 0.176250/0.173997 |
| 3 | A/B | 31.1501 | 30.6531 | 0.9840 | 31.1574 | 30.6673 | 1.57% | 0.172478/0.179542; 0.201594/0.172509 |

Rejected-pair archive: **none**. Every pair record in `pairs.json` has
`accepted: true` and `rejection_reasons: []`; therefore no pair has a host-contamination
rejection reason to report.

### 7.5 Per-stage breakdown (medians of accepted pairs, seconds)

| Stage | SIFT 100k base / HEAD | SIFT 500k base / HEAD | Fashion 60k base / HEAD |
|---|---:|---:|---:|
| `index_prepare` | 0.0024 / 0.0024 | 0.0025 / 0.0025 | 0.0026 / 0.0023 |
| `index_snapshot_step` | 1.8451 / 1.8464 | 9.4420 / 9.2245 | 1.3616 / 1.3335 |
| `index_claim_build` | 0.0015 / 0.0015 | 0.0015 / 0.0015 | 0.0015 / 0.0015 |
| `vectorlite_index_build` | 15.8710 / 15.7871 | 127.1163 / 133.3216 | 26.0109 / 26.0873 |
| `index_import_step` | 3.9232 / 3.8342 | 22.2635 / 23.2963 | 2.5280 / 2.5690 |
| `index_validate_step` | 2.4438 / 2.4955 | 12.9198 / 13.4557 | 1.6416 / 1.6254 |
| `index_publish` | 0.0019 / 0.0019 | 0.0020 / 0.0020 | 0.0019 / 0.0020 |

Corresponding HEAD/base stage ratios:

| Stage | SIFT 100k | SIFT 500k | Fashion 60k |
|---|---:|---:|---:|
| `index_prepare` | 0.9612 (-3.88%) | 0.9673 (-3.27%) | 0.9140 (-8.60%) |
| `index_snapshot_step` | 1.0007 (+0.07%) | 0.9770 (-2.30%) | 0.9794 (-2.06%) |
| `index_claim_build` | 1.0148 (+1.48%) | 0.9809 (-1.91%) | 0.9964 (-0.36%) |
| `vectorlite_index_build` | 0.9947 (-0.53%) | 1.0488 (+4.88%) | 1.0029 (+0.29%) |
| `index_import_step` | 0.9773 (-2.27%) | 1.0464 (+4.64%) | 1.0162 (+1.62%) |
| `index_validate_step` | 1.0211 (+2.11%) | 1.0415 (+4.15%) | 0.9901 (-0.99%) |
| `index_publish` | 0.9971 (-0.29%) | 0.9994 (-0.06%) | 1.0149 (+1.49%) |

The SIFT 500k median slowdown is concentrated in `vectorlite_index_build` (+4.88%),
`index_import_step` (+4.64%) and `index_validate_step` (+4.15%); snapshot was -2.30%.
The 100k and Fashion stage ratios are within the per-stage noise of the campaign.

### 7.6 Supplementary native-only T4-vs-T5 evidence (earlier campaign)

This subsection preserves the earlier campaign's native-only `vectorlite_index_build`-only
wall-clock pairs for T4 vs T5. It is supplementary evidence only: it is not the end-to-end
`8222bc6`-vs-`6838d41` comparison above, and it does not include snapshot, import,
validate or publish timing.

The host used for this earlier campaign showed large, intermittent external-load bursts:
identical binaries at the same 100k shape ranged from ~17 s to ~295 s, and 500k runs from
~125 s to ~550 s. Those bursts inflate wall time without changing the build work. Those
measurements were therefore repeated; contaminated pairs (either side outside the
~125-150 s clean band) were excluded and rerun, as D4 requires for an in-band pair.

**Three uncontended alternating pairs, SIFT 500k**

Alternating order was used: pairs 1-2 are A/B and pair 3 is B/A.

| Pair | T4 wall (s) | T5 wall (s) | T5 / T4 |
|---|---:|---:|---:|
| 1 | 133.20 | 132.44 | 0.9943 |
| 2 | 146.45 | 138.72 | 0.9472 |
| 3 | 129.73 | 128.55 | 0.9909 |
| **Median** | **133.20** | **132.44** | **0.9943 (-0.57%)** |

No confirmed regression in the native-only comparison: the median is -0.57% (T5 slightly
faster), well inside the 2% noise floor. The clean-pair ratios are 0.947-0.994; every clean
pair is at or below parity.

Contaminated runs were not used to certify the result; representative examples:
271.67/243.31 s, 142.57/249.52 s, 239.88/129.04 s, 157.21/465.36 s, 387.56/125.78 s,
137.61/547.75 s and 249.42/128.73 s. Every one contains a host burst on one side only.

**Same-condition paired native-only runs**

To remove host drift, one T4 and one T5 build were also started simultaneously on separate
cores and compared pairwise. Absolute times are inflated by the two builds competing, but
both sides see the same host conditions.

| Pair | T4 wall (s) | T5 wall (s) | T5 / T4 |
|---|---:|---:|---:|
| 1 | 275.96 | 280.65 | 1.0170 |
| 2 | 352.46 | 354.77 | 1.0066 |
| 3 | 349.42 | 347.52 | 0.9946 |
| **Median** | **349.42** | **347.52** | **1.0066 (+0.66%)** |

The two native-only T4-vs-T5 methods agree: no confirmed regression. T5's insert phase is
slightly faster in the quiet runs because the second full-precision store is no longer
written or read. The separate end-to-end baseline-vs-HEAD result above is governed by the
pre-registered rule in Section 7.1.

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
| Wall-clock A/B, T4-vs-T5 native-only supplementary | pass: median -0.57% / +0.66% (Section 7.6) |
| End-to-end wall-clock, 8222bc6 vs 6838d41 (Section 7.3) | SIFT 100k -0.32% and Fashion 60k +0.25%: no confirmed regression; SIFT 500k +4.09%: confirmed regression under the pre-registered >2% rule |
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
target is met (420.16 MiB live, 429.75 MiB admission), and the supplementary native-only
T4-vs-T5 A/B shows no confirmed wall-clock regression. The separate end-to-end
`8222bc6`-vs-`6838d41` campaign in Section 7 (3 alternating pairs per shape) found no
confirmed regression on SIFT 100k (-0.32%) or Fashion 60k (+0.25%), but a confirmed +4.09%
median regression on SIFT 500k under the pre-registered >2% rule. The initial alignment
experiment and the final in-place rotation are recorded above; the final implementation
does not allocate a second corpus.
