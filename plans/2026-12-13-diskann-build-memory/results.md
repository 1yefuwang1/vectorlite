# DiskANN build memory reduction - results

- **Status:** Complete. T0-T6 delivered; T5 completed (not abandoned).
- **Plan:** [plan.md](plan.md) (v4.1)
- **Bundle:** `plans/2026-12-13-diskann-build-memory/`
- **Date:** 2026-12-15 (Asia/Shanghai); T0-T6 acceptance 2026-12-14, end-to-end Section 7 added 2026-12-15.
- **Branch measured:** `perf/query-hot-path-batching`; baseline `8222bc6`. The fixed-HEAD memtrace census and admission refresh were measured at `0a21adb` (Section 3 provenance); the six-pair end-to-end campaign measured the `6838d41` extension (identical code through `c51a7bf`); T0-T6 work originally landed from `oc/diskann-build-memory-20261213`.
- **Host:** Intel(R) Xeon(R) Processor, 8 logical CPUs, Linux 6.12.115+ x86_64; 15.6 GiB RAM.
- **Toolchain:** rustc/cargo 1.100.1; Python 3.14.10; SQLite 3.54.1; GCC 14.2.0; CMake 3.31.6; Ninja 1.12.1.
- **Driver:** [benchmark.py](benchmark.py). Every measurement below is a single-operation
  process using the public control/scalar SQL surface; the corpus and SQLite pager are not
  counted as build heap.

## 1. Outcome

At SIFT 500k x 128 the build's own live requested-byte peak fell from **750.0 MiB** to
**420.2 MiB** (-44.0%, -329.8 MiB). The admission estimate fell from 1,259.3 MiB to
**440.2 MiB** and is 4.8% above the measured peak (inside the required <=15% envelope and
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

The baseline columns are historical baseline measurements taken with **pre-fix memtrace
semantics** (provider construction was tagged `materialize`); their phase attribution
predates the memtrace fix and they are retained only as a labelled baseline. "Final" is
the fixed-HEAD re-measurement described below.

**Fixed-HEAD census provenance (2026-12-15).** The Final columns and admission values
were re-measured on HEAD `0a21adb41d4ae3e8f6f65d2b0f69adda3c1c64f4` (a descendant of
`0cb7dba`) with the memtrace release artifact
`/workspace/scratch/memtrace-census-0a21adb-20261215/memtrace-cargo/x86_64-unknown-linux-gnu/release/libvectorlite.so`
SHA-256 `35cd13d75ae4aa8a891b0a7bc484748acaaa0e7a08bc38ed448e4ca564e0bc47` (normal
release artifact SHA-256
`76fd7c21d52d9f0706d3aab735a207566e96a7ece3e48f03aad5c0260d99a607`). Each shape was a
single-operation process (one build per process) driven by `benchmark.py` with the
campaign settings (`max_records=256`, `max_bytes=64 MiB`, budget 2 GiB, WAL,
`synchronous=OFF`, `cache_size=-8192`, `mmap_size=0`, `cache_bytes=67108864`, L2,
`quantization=auto`) against fresh real-corpus base databases. Raw JSON:
`/workspace/scratch/memtrace-census-0a21adb-20261215/raw/{sift-100k,sift-500k,fashion-60k}.json`.

| Phase | 100k baseline* | 100k final | 500k baseline* | 500k final | Fashion baseline* | Fashion final |
|---|---:|---:|---:|---:|---:|---:|
| materialize | 118.75 | 50.38 | 593.49 | 251.79 | 371.57 | 180.38 |
| medoid | 182.75 | 69.87 | 593.49 | 349.11 | 435.58 | 192.10 |
| insert | 118.79 | 69.92 | 593.53 | 349.15 | 371.62 | 192.15 |
| prune | 118.75 | 69.88 | 593.49 | 349.11 | 371.58 | 192.10 |
| extract | 131.72 | **84.08** | 658.34 | **420.16** | 379.36 | 200.63 |
| relabel | 125.53 | 64.16 | 627.54 | 320.56 | 375.62 | 188.68 |
| quantize | 150.02 | 76.44 | **749.99** | 381.92 | 420.64 | **211.26** |
| handoff | 40.63 | 27.70 | 203.06 | 138.25 | 39.61 | 31.87 |

\*Pre-fix baseline column (historical; provider construction tagged `materialize`). The
fixed-HEAD provider-construction attribution moves out of `materialize` into `medoid`,
so the corrected final `materialize` peaks are 50.38 / 251.79 / 180.38 MiB while `medoid`
and later phases keep their values.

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
| SIFT 100k | 311.22 MiB | 95.36 MiB | 84.08 MiB | 1.134x | >=1.0, <=1.15 |
| SIFT 500k | 1,259.28 MiB | **440.23 MiB** | 420.16 MiB | 1.048x | >=1.0, <=1.15; <=480 |
| Fashion 60k | 699.17 MiB | 224.51 MiB | 211.26 MiB | 1.063x | >=1.0, <=1.15 |

The 500k admission estimate is 440.23 MiB, below the 480 MiB limit. All three final
estimates are >= the measured peak and within the required 1.0..1.15 ratio (driver bytes:
100k estimate 99,988,587 vs measured 88,168,771; 500k 461,613,627 vs 440,568,771; Fashion
235,411,315 vs 221,519,699). The visited cap is now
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

For the extended 2026-12-15 campaign the same rejection rule applies with **six clean
interleaved pairs per shape** (`A/B`, `B/A`, `A/B`, `B/A`, `A/B`, `B/A`). The primary
decision statistic is the ratio of per-side medians against the 2% floor; secondary
descriptive statistics are the median of per-pair ratios, the full per-pair ratio list and
per-stage ratios. These terms are fixed in
[`preregistration-2026-12-15-extended.md`](preregistration-2026-12-15-extended.md)
(archived above) and were not changed after data existed.

### 7.2 Extended campaign setup (pre-registered 2026-12-15)

- **Baseline (`A`):** `8222bc61bb49386c7c158c4872f024523bd15142`, freshly built in
  release from a clean detached worktree at `/workspace/vl-baseline-extended-8222bc6`
  (vcpkg submodule pinned at `0e54c56a29db185d784a3afeb864b8ca822c1866`). Artifact
  `/workspace/vl-baseline-extended-8222bc6/build/release/vectorlite/vectorlite.so`
  SHA-256 `35f3fdf34be142cbb6d77d8f71297b4c612ddc0c72873af88315825b9f8e1f16`.
- **HEAD (`B`):** code commit `c51a7bf28c6c3c6bee9d5180602ecdc693801e66`; the worktree
  HEAD at build time was `e49e48e590927fa61d98a94da9cadd08b74bb8f6`, which differs only
  in bundle pre-registration/archive files after `c51a7bf`. Built fresh after deleting
  the prior build tree in `/home/box/repos/worktrees/vectorlite-diskann-e2e-wallclock-ab-20261215`.
  Artifact `/home/box/repos/worktrees/vectorlite-diskann-e2e-wallclock-ab-20261215/build/release/vectorlite/vectorlite.so`
  SHA-256 `16d0651731998da2d03b651980ad1ebf57185d7411c50075d9ab425a6f6667e0`.
- **Freshness:** both extension artifacts were built after the pre-registration commits
  with the same host/toolchain/release flags (`cmake --preset release`,
  `CMAKE_BUILD_TYPE=Release`, `cmake --build build/release --parallel 8`, Cargo
  `--locked --release`); no cached/stale extension was measured and the artifact
  SHA-256 was checked by every `benchmark.py e2e` run. The extended baseline artifact
  hash differs from the earlier worktree's baseline artifact hash because both are fresh
  builds from different clean worktree paths; each campaign compares only its own fresh
  pair of artifacts.
- **Host/toolchain:** Intel(R) Xeon(R) Processor, 8 logical CPUs, Linux 6.12.115+
  x86_64, 15.6 GiB RAM; rustc/cargo 1.100.1; GCC/G++ 14.2.0; CMake 3.31.6; Ninja
  1.12.1; Python 3.14.10 (`/workspace/venv-build-memory-314/bin/python`, SQLite 3.54.1);
  NumPy 2.5.5; perf 6.12.121 for Part A.
- **Corpora and settings:** real corpora at `/workspace/real-corpus-benchmark/data/`
  (`sift-100k` 100,000 x 128, `sift-500k` 500,000 x 128, `fashion-60k` 60,000 x 784),
  reused from session `ses_d90e2a82effe2OaYx5852hDXxs` with no download or synthetic
  substitute. Fresh base databases were created in
  `/workspace/scratch/e2e-extended-20261215/db/` using `benchmark.py create` with the
  same settings as the previous campaign (file sizes 61,181,952 / 306,167,808 /
  247,848,960 bytes). Timed `benchmark.py e2e` pipeline:
  `index_prepare`, all `index_snapshot_step` calls, `index_claim_build`,
  `vectorlite_index_build`, all `index_import_step` calls, all `index_validate_step`
  calls and `index_publish`; total wall runs from immediately before `index_prepare`
  to immediately after `index_publish` returns. `copy_db` remains outside the timed
  pipeline. Settings: `max_records=256`, `max_bytes=64 MiB`, `budget=2 GiB`, WAL,
  `synchronous=OFF`, `cache_size=-8192`, `mmap_size=0`, `cache_bytes=67108864`,
  metric `l2`, quantization `auto`. Driver `benchmark.py` SHA-256
  `a167c409e831e77a69451e5a27cb4d35fe07e2fc1339e9c0c5b59829f2a91c88`.
- **Protocol and raw archive:** six accepted pairs per shape in alternating order
  A/B, B/A, A/B, B/A, A/B, B/A (one additional A/B pair was run for SIFT 500k after
  a pre-registered rejection). Calibration ran immediately before and after every side
  (`calib.c` compiled to `/workspace/scratch/e2e-extended-20261215/calib`, SHA-256
  `92d1e5b0fead1a7d154527d34df3eeed7d0ee27cac5bbaa0b2426c022f857887`; all 76
  bracketing calibration walls were between 0.166239 and 0.223078 s, under the 0.25 s
  ceiling). Raw JSON is archived under
  `/workspace/scratch/e2e-extended-20261215/raw/<shape>/` (`meta.json`,
  `pairXX-baseline.json`, `pairXX-head.json`, `pairXX.json`, `pairs.json`,
  `summary.json`) with orchestration `run_ab.py` (SHA-256
  `1da058d838974beed4f062e11d1dcd670babf359c3b4432c7a2d9c28f87f4637`) and aggregate
  `analysis.json` (SHA-256
  `51e437c639307210d81a636c58a5bf2e97c28bcd3897def2a2d316b20d0b1c5c`).
  `pairs.json` SHA-256: sift-100k
  `b30dd43709047824e4efe578384d8edce298689d9462aeed378d5fb10ef7d6f9`,
  sift-500k `20cc4b416f481b9593586a8326558332988c4166cf2078f89984c8ba845d1d52`,
  fashion-60k `e5ca86297192535759e933a245fa658d6ae1d7200aad5d103c7846e56dce3f93`.
  The earlier 3-pair campaign raw archive remains preserved at
  `/workspace/scratch/e2e-wallclock-20261215/`; its preliminary SIFT 500k +4.09% is
  superseded by the extended six-pair result below.

### 7.3 Part A: SIFT 500k build-stage profiling

**Tool.** Linux `perf` 6.12.121 (`linux-perf` package installed for this follow-up;
`kernel.perf_event_paranoid` lowered from 2 to 1 with `sudo sysctl -w
kernel.perf_event_paranoid=1` to permit user-space `task-clock:u` sampling). No
product source was changed. Two profiling modes were used:

- A **normal release HEAD artifact** profile at `-F 1999` flat (260,602 samples;
  239,959 samples in the `vectorlite_index_build` window) confirmed the hot-symbol
  distribution; build wall 121.4838 s, candidate stats insert 114.3047 s, prune
  3.6536 s, extract 1.5693 s, total 119.6063 s.
- **Frame-pointer diagnostic release builds** of both revisions (`RUSTFLAGS="-C
  force-frame-pointers=yes"`, produced via Cargo into
  `/workspace/scratch/e2e-extended-20261215/profile-{head,base}-cargo`, artifact
  SHA-256 `f604594cc03e3d79f2474b8d2191cc530730621c06efe8898912febe86090f06` and
  `02b160b65da70d40eaf724da0c9c1d8ece8b13d6b0f94f3342c234d3e3e2f572`) profiled with
  `perf record -e task-clock:u -F 499 -g` (FP call graph) to attribute samples by
  callchain. These diagnostic artifacts were used only for profiling and were **never**
  used in the Part B A/B; Part B always used the recorded clean release artifacts.
  Raw profiles and analysis: `/workspace/scratch/e2e-extended-20261215/logs/perf-{head,base}-diag.data`,
  `profile-{head,base}-diag.json`, and `profile-analysis.json` (SHA-256
  `619d10b78fcd50fce840abba52090eb6620f42346993634e8a3821affd993554`).

**Per-stage medians from the existing accepted pairs.** The previous campaign's three
accepted SIFT 500k pairs gave:

| Stage / candidate statistic | Baseline (s) | HEAD (s) | HEAD / baseline |
|---|---:|---:|---:|
| `index_prepare` | 0.0025 | 0.0025 | 1.0000 |
| `index_snapshot_step` | 9.4420 | 9.2245 | 0.9770 (-2.30%) |
| `index_claim_build` | 0.0015 | 0.0015 | 1.0000 |
| `vectorlite_index_build` | 127.1163 | 133.3216 | 1.0488 (+4.88%) |
| `index_import_step` | 22.2635 | 23.2963 | 1.0464 (+4.64%) |
| `index_validate_step` | 12.9198 | 13.4557 | 1.0415 (+4.15%) |
| `index_publish` | 0.0020 | 0.0020 | 1.0000 |
| candidate `medoid_seconds` | 0.2128 | 0.0729 | 0.3426 (-65.74%) |
| candidate `insert_seconds` | 119.8991 | 126.3106 | 1.0535 (+5.35%) |
| candidate `prune_seconds` | 3.6621 | 3.8404 | 1.0487 (+4.87%) |
| candidate `extract_seconds` (inclusive) | 1.7857 | 1.3759 | 0.7705 (-22.95%) |
| candidate `total_seconds` | 125.5707 | 131.7196 | 1.0490 (+4.90%) |

In the extended six-pair campaign the same candidate statistics are: baseline vs
HEAD `medoid_seconds` 0.2234 vs 0.0679 (-69.63%), `insert_seconds` 118.5507 vs
116.0102 (-2.14%), `prune_seconds` 3.6448 vs 3.7334 (+2.43%), `extract_seconds`
1.7849 vs 1.3727 (-23.09%), and `total_seconds` 124.6898 vs 121.6012 (-2.48%). The
previous three-pair insert median (+5.35%) was therefore not reproducible.

**Profile run and stage shares.** Diagnostic profile run candidate stats:

| Quantity | Baseline | HEAD |
|---|---:|---:|
| build-call wall (s) | 126.9534 | 120.9896 |
| compute worker span (s) | 125.1187 | 119.4500 |
| `medoid_seconds` | 0.2650 | 0.0646 |
| `insert_seconds` | 119.3856 | 114.2477 |
| `prune_seconds` | 3.6578 | 3.6902 |
| `extract_seconds` | 1.8121 | 1.4487 |
| `total_seconds` | 125.1341 | 119.4551 |

Profile samples in the build window (`perf` samples; shares of the build-window
samples):

| Attribution | Baseline | HEAD |
|---|---:|---:|
| pre-compute materialization/setup | 1.5400 s (740 samples; 1.19%) | 1.2421 s (720 samples; 1.20%) |
| medoid | 0.263 s (132 samples) | 0.063 s (32 samples) |
| insert | 119.386 s (59,112 samples; 94.74%) | 114.248 s (56,872 samples; 94.81%) |
| final prune | 3.658 s (1,826 samples; 2.93%) | 3.690 s (1,839 samples; 3.07%) |
| extract (inclusive) | 1.812 s (689 samples; 1.10%) | 1.449 s (626 samples; 1.04%) |
| post-compute complete/validation | 0.295 s (147 samples) | 0.298 s (146 samples) |

Extract sub-stage profile shares (diagnostic callchain classification; scaled to
candidate `extract_seconds`):

| Extract work | Baseline samples / share | Baseline scaled (s) | HEAD samples / share | HEAD scaled (s) |
|---|---:|---:|---:|---:|
| old neighbor-extract loop vs HEAD BFS emission | 187 / 27.14% | 0.492 | 198 / 31.63% | 0.458 |
| relabel + gather vs HEAD permutation + remap | 116 / 16.84% | 0.305 | 1 + 15 / 2.56% | 0.002 + 0.035 |
| quantize (`train_and_encode`) | 151 / 21.92% | 0.397 | 149 / 23.80% | 0.345 |
| handoff / digest / validation | 235 / 34.11% | 0.618 | 263 / 42.01% | 0.609 |

The HEAD permutation is small (1 sample; ~0.002 s scaled; `memmove` may be
under-sampled by callchain unwind), and HEAD `remap_edges_in_place` was 15 samples
(~0.035 s).

**Hot-symbol self shares in the compute window** (diagnostic callgraph; normal
release flat profile HEAD agrees closely in parentheses):

| Self symbol | Baseline | HEAD diagnostic (normal release HEAD) |
|---|---:|---:|
| SIMD `SquaredL2` kernel | 54.84% | 53.03% (51.21%) |
| owned `OwnedSearchAccessor::expand_beam` vs stock `FullAccessor::expand_beam` | 15.04% | 16.51% (16.34%) |
| `SimpleNeighborProviderAsync::get_neighbors_sync` | 8.85% | 9.10% (9.53%) |
| `robust_prune` | 7.41% | 7.77% (7.50%) |
| `NeighborPriorityQueue::insert` | 5.13% | 5.35% (5.40%) |
| `[unknown]` | 3.77% | 3.54% (3.99%) |
| neighbor `quicksort` | 1.10% | 1.22% (1.18%) |
| `compute` async closure | 1.38% | 1.19% (1.13%) |

**Answers to the two Part A questions.**

1. **Is the BFS emission over the live graph materially more expensive than the old
   extract-then-relabel flow?** **No.** HEAD BFS emission is about **0.458 s** (31.63%
   of `extract_seconds`, ~0.38% of build wall), compared with baseline's old
   neighbor-extract loop (~0.492 s) plus relabel/gather (~0.305 s) = ~0.797 s.
   Inclusive `extract_seconds` fell from median 1.7857 s (baseline) to 1.3759 s
   (HEAD) in the earlier accepted pairs and from 1.7849 s to 1.3727 s (-23.09%) in
   the extended pairs. Quantize and handoff/validation are essentially unchanged
   (~0.35 vs 0.40 s and ~0.61 vs 0.62 s), and permutation/remap are ≤0.04 s. T3's
   BFS emission and in-place permutation are not a measurable build-stage
   regression at 500k.
2. **Is the T5 owned provider hotter or colder per insert?** **Marginal/neutral: the
   owned `expand_beam` self function is slightly hotter, but the insert stage
   overall is not hotter.** `OwnedSearchAccessor::expand_beam` is 16.51% of compute
   samples vs 15.04% for the stock `FullAccessor::expand_beam` (about +4.8% self
   time per insert, ~39.4 µs vs ~37.6 µs per insert in the profile run), while the
   SIMD distance kernel and neighbor-store symbols are slightly lower or equal.
   Candidate `insert_seconds` medians are 118.5507 s (baseline) vs 116.0102 s
   (HEAD, -2.14%) across the six extended pairs, and the profile run shows
   119.3856 s vs 114.2477 s (-4.3%). Thus the owned provider has no material net
   per-insert cost; the earlier three-pair insert median (+5.35%) was noise that
   disappeared in the extended data.

No product code was changed and no reliable build-stage cost was found; no follow-up
product plan is flagged from Part A or Part B.

### 7.4 Part B: extended end-to-end result (six accepted pairs per shape)

| Shape | Accepted pairs | Baseline median wall (s) | HEAD median wall (s) | HEAD / baseline (primary) | Delta | Median of per-pair ratios | Confirmed regression (>1.02)? |
|---|---:|---:|---:|---:|---:|---:|---|
| SIFT 100k | 6 (0 rejected) | 23.7732 | 24.0396 | 1.0112 | +1.12% | 1.0135 | no |
| SIFT 500k | 6 (1 rejected) | 172.5239 | 169.0190 | 0.9797 | -2.03% | 0.9702 | **no** |
| Fashion 60k | 6 (0 rejected) | 30.7947 | 29.1732 | 0.9473 | -5.27% | 0.9398 | no |

Under the unchanged pre-registered primary statistic (ratio of per-side medians
against the 2% noise floor), **SIFT 500k is not a confirmed regression** in the
extended campaign: the ratio is **0.9797 (-2.03%)**, below parity and well below the
1.02 threshold, with 4 of 6 accepted pairs faster on HEAD (the earlier 3-pair +4.09%
result was not reproduced by six clean pairs). SIFT 100k shows a +1.12% median
slowdown, inside the 2% noise floor (reported explicitly, no confirmed regression);
Fashion 60k is -5.27% (HEAD faster). The secondary median of per-pair ratios agrees
in direction for all shapes (SIFT 100k 1.0135, SIFT 500k 0.9702, Fashion 60k 0.9398).

### 7.5 Raw accepted and rejected pair data (extended campaign)

All six accepted pairs per shape and the one rejected pair are listed below; no pair
was excluded for its wall-time ratio. Pair 4 of SIFT 500k is the only rejected pair:
CPU-seconds relative difference **10.52% > 10%** (pre-registered CPU agreement), so
it was replaced by the next alternating pair (pair 7, A/B). All `pairs.json` records
have explicit `accepted` and `rejection_reasons` fields.

**SIFT 100k**

| Pair | Order | Accepted | Baseline wall (s) | HEAD wall (s) | HEAD/base | Baseline CPU (s) | HEAD CPU (s) | CPU diff | Calibration wall (s): base before/after; head before/after |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | A/B | yes | 23.6740 | 24.0695 | 1.0167 | 23.6795 | 24.0744 | 1.67% | 0.178271/0.177066; 0.170410/0.215485 |
| 2 | B/A | yes | 23.9120 | 23.1425 | 0.9678 | 23.9147 | 23.2822 | 2.64% | 0.175107/0.177125; 0.175432/0.182786 |
| 3 | A/B | yes | 23.8723 | 24.1163 | 1.0102 | 23.8776 | 24.1131 | 0.99% | 0.174993/0.174313; 0.185537/0.176765 |
| 4 | B/A | yes | 23.3847 | 23.8712 | 1.0208 | 23.3927 | 23.8790 | 2.08% | 0.172572/0.166239; 0.180206/0.173331 |
| 5 | A/B | yes | 23.5414 | 24.0097 | 1.0199 | 23.5489 | 24.0176 | 1.99% | 0.166769/0.181820; 0.172988/0.187045 |
| 6 | B/A | yes | 23.8727 | 24.1078 | 1.0098 | 23.9210 | 24.1596 | 1.00% | 0.184088/0.169530; 0.179865/0.194346 |

**SIFT 500k**

| Pair | Order | Accepted | Baseline wall (s) | HEAD wall (s) | HEAD/base | Baseline CPU (s) | HEAD CPU (s) | CPU diff | Calibration wall (s): base before/after; head before/after |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | A/B | yes | 156.1256 | 167.8625 | 1.0752 | 156.1352 | 167.8976 | 7.53% | 0.173371/0.183864; 0.182314/0.177194 |
| 2 | B/A | yes | 168.3460 | 162.6830 | 0.9664 | 168.3788 | 162.7306 | 3.35% | 0.181595/0.187517; 0.195999/0.175927 |
| 3 | A/B | yes | 168.1263 | 168.5327 | 1.0024 | 168.1888 | 168.5726 | 0.23% | 0.187643/0.198965; 0.186714/0.175445 |
| 4 | B/A | **no (rejected)** | 215.6307 | 193.5343 | 0.8975 | 215.6659 | 192.9770 | 10.52% | 0.207049/0.193746; 0.191300/0.185716 |
| 5 | A/B | yes | 177.5915 | 169.9288 | 0.9569 | 177.6133 | 169.9827 | 4.30% | 0.223078/0.214535; 0.201215/0.202925 |
| 6 | B/A | yes | 176.7019 | 172.0982 | 0.9739 | 176.2221 | 171.7757 | 2.52% | 0.190573/0.190112; 0.185566/0.192089 |
| 7 | A/B | yes | 183.0916 | 169.5053 | 0.9258 | 183.0113 | 169.5634 | 7.35% | 0.217056/0.194639; 0.186160/0.182898 |

Rejected pair record: SIFT 500k pair 4, reason `CPU agreement: relative difference
0.1052 > 0.1`; wall `215.6307 / 193.5343 s`, CPU `215.6659 / 192.9770 s`; archived in
`/workspace/scratch/e2e-extended-20261215/raw/sift-500k/pair04.json` and
`pairs.json`.

**Fashion 60k**

| Pair | Order | Accepted | Baseline wall (s) | HEAD wall (s) | HEAD/base | Baseline CPU (s) | HEAD CPU (s) | CPU diff | Calibration wall (s): base before/after; head before/after |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | A/B | yes | 30.5866 | 30.1924 | 0.9871 | 30.5988 | 30.2064 | 1.28% | 0.176599/0.177067; 0.171710/0.181749 |
| 2 | B/A | yes | 30.1777 | 29.4038 | 0.9744 | 30.1826 | 29.4111 | 2.56% | 0.197453/0.188172; 0.177116/0.205664 |
| 3 | A/B | yes | 31.6358 | 29.4466 | 0.9308 | 31.6121 | 29.4507 | 6.84% | 0.188595/0.175233; 0.171555/0.167112 |
| 4 | B/A | yes | 29.8259 | 28.2148 | 0.9460 | 29.8326 | 28.2250 | 5.39% | 0.177213/0.188315; 0.167572/0.173579 |
| 5 | A/B | yes | 31.0784 | 28.1847 | 0.9069 | 31.0854 | 28.1779 | 9.35% | 0.178707/0.173410; 0.172943/0.176583 |
| 6 | B/A | yes | 31.0028 | 28.9426 | 0.9335 | 31.0130 | 28.9500 | 6.65% | 0.208813/0.188135; 0.174312/0.182888 |

### 7.6 Per-stage breakdown (extended accepted-pair medians, seconds)

| Stage | SIFT 100k base / HEAD | SIFT 500k base / HEAD | Fashion 60k base / HEAD |
|---|---:|---:|---:|
| `index_prepare` | 0.0025 / 0.0024 | 0.0024 / 0.0024 | 0.0024 / 0.0024 |
| `index_snapshot_step` | 1.8791 / 1.8697 | 9.3512 / 9.5218 | 1.3582 / 1.3984 |
| `index_claim_build` | 0.0015 / 0.0015 | 0.0016 / 0.0015 | 0.0015 / 0.0015 |
| `vectorlite_index_build` | 15.4547 / 15.8531 | 126.1885 / 123.2058 | 25.2635 / 23.5419 |
| `index_import_step` | 3.8487 / 3.8804 | 22.1440 / 22.6507 | 2.5667 / 2.4851 |
| `index_validate_step` | 2.5003 / 2.4868 | 13.4130 / 13.2088 | 1.6214 / 1.5914 |
| `index_publish` | 0.0019 / 0.0019 | 0.0020 / 0.0020 | 0.0020 / 0.0019 |

Per-stage HEAD/baseline ratios:

| Stage | SIFT 100k | SIFT 500k | Fashion 60k |
|---|---:|---:|---:|
| `index_prepare` | 0.9267 (-7.33%) | 0.9865 (-1.35%) | 0.9836 (-1.64%) |
| `index_snapshot_step` | 0.9950 (-0.50%) | 1.0182 (+1.82%) | 1.0296 (+2.96%) |
| `index_claim_build` | 1.0045 (+0.45%) | 0.9367 (-6.33%) | 1.0048 (+0.48%) |
| `vectorlite_index_build` | 1.0258 (+2.58%) | 0.9764 (-2.36%) | 0.9319 (-6.81%) |
| `index_import_step` | 1.0083 (+0.83%) | 1.0229 (+2.29%) | 0.9682 (-3.18%) |
| `index_validate_step` | 0.9946 (-0.54%) | 0.9848 (-1.52%) | 0.9815 (-1.85%) |
| `index_publish` | 1.0014 (+0.14%) | 1.0006 (+0.06%) | 0.9820 (-1.80%) |

SIFT 500k's overall -2.03% is driven by `vectorlite_index_build` -2.36%
(candidate `insert_seconds` -2.14%, `extract_seconds` -23.09%); SIFT 100k's
`vectorlite_index_build` is +2.58% (insert +3.59%, extract -15.18%), giving a
+1.12% overall median within the 2% noise floor; Fashion's build stage is -6.81%
(insert -5.14%, extract -31.64%). Full per-pair stage times are in each
`pairXX-*.json` under `/workspace/scratch/e2e-extended-20261215/raw/<shape>/`.

### 7.7 Supplementary native-only T4-vs-T5 evidence (earlier campaign)

This subsection preserves the earlier campaign's native-only `vectorlite_index_build`-only
wall-clock pairs for T4 vs T5. It is supplementary evidence only: it is not the end-to-end
`8222bc6`-vs-`c51a7bf` extended comparison above, and it does not include snapshot,
import, validate or publish timing.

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
| `cargo test --locked --workspace` | pass: 431 vectorlite lib tests (430 pre-existing plus 1 new wide-row admission test), 5 build_support tests passed; 0 failed |
| `cargo test --locked -p vectorlite --lib --features memtrace` | pass: 438 passed, 0 failed (the stale `peak_requested_bytes == 0` expectation at `memtrace.rs:334` was corrected to the seeded live value after the `0a21adb` refresh exposed it) |
| `cargo test --locked -p vectorlite-sqlite-sys --features abi-check` | pass: 1 test |
| `pytest plans/2026-12-13-diskann-build-memory/test_benchmark_safety.py` | pass: 8 passed (exact-path, case-variant and hardlink alias identity; overwrite refusal; `--out` re-check before writing) |
| `PYTHON=/workspace/venv-build-memory-314/bin/python sh build_release.sh` | pass: CTest 43/43; both Python suites 1158 passed, 2 skipped |
| Byte identity, 100k / 500k / Fashion | pass (Section 4) |
| 500k live build heap <= 440 MiB | pass: 420.16 MiB |
| 500k admission estimate <= 480 MiB | pass: 440.23 MiB |
| Admission gates, all three shapes | pass: estimate >= measured and ratio in 1.0..1.15 (100k 1.134x, 500k 1.048x, Fashion 1.063x) |
| Extended campaign pre-registration before measurement | pass: `preregistration-2026-12-15-extended.md` SHA-256 `e24f63efabe0238e096f7ee3490a8847a450de376f2acae0e5f9f0bc8cb7b6ee`, committed `e4d5446` at 2026-12-15 02:28:50 UTC |
| Part A SIFT 500k profile (perf 6.12.121) | pass: no reproducible build-stage cost; BFS emission ~0.46 s vs old extract+relabel ~0.80 s; owned provider neutral per insert (Section 7.3) |
| Wall-clock A/B, T4-vs-T5 native-only supplementary | pass: median -0.57% / +0.66% (Section 7.7) |
| Extended end-to-end wall-clock, 8222bc6 vs c51a7bf, 6 accepted pairs/shape (Section 7.4) | SIFT 100k +1.12% (within 2% floor, no confirmed regression); SIFT 500k -2.03% (no confirmed regression; prior +4.09% not reproduced); Fashion 60k -5.27% (no confirmed regression) |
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
target is met (420.16 MiB live, 440.23 MiB admission), and the supplementary native-only
T4-vs-T5 A/B shows no confirmed wall-clock regression. The extended six-pair end-to-end
`8222bc6`-vs-`c51a7bf` campaign in Section 7 found **no confirmed regression on any
shape**: SIFT 100k +1.12% (inside the 2% noise floor), SIFT 500k -2.03%, Fashion 60k
-5.27%. The preliminary 3-pair SIFT 500k +4.09% result was not reproduced; Part A
profiling found no reproducible build-stage cost (Section 7.3). The initial alignment
experiment and the final in-place rotation are recorded above; the final implementation
does not allocate a second corpus.
