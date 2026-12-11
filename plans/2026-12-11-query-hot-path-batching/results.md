# Results: query hot-path batching (plan v5.2)

- **Plan:** [plan.md](plan.md) v5.2, approved 2026-12-11 (3/3 reviewer APPROVED; user gate recorded
  via `/review-gated-implementation`). v5.2 records the T5 envelope correction forced by the
  integrated review; scope and acceptance criteria are unchanged.
- **Base:** `faaba326b0f74d71f055f3576acdf1cff62016a2` plus the pre-existing, unrelated
  `vectorlite/ops/CMakeLists.txt` link fix and the `plans/README.md` findings row.
- **Host:** macOS arm64 (10 cores), Release `vectorlite.dylib`, CPython 3.14.7, SQLite 3.53.4.
- **Fixtures:** 20k and 100k x 128D, squared L2, SQ8, `cache_size=-65536`, `synchronous=FULL`,
  rotating query vectors, k=10.
- **Artifacts:** frozen baseline `build/bench-now/baseline/vectorlite.dylib`
  (sha256 `3599ddaf75c5e603d1b74f22bcf0acfba60cf991ca13b30966fd6d2c013a5d31`); candidate
  `ed9a3c259e7251a8d8db63384e7328e85d55d276ce13ab58da55745648390a3e`.
- **Harness:** `build/bench-now/ab.py` — one artifact per child process, five interleaved A/B pairs,
  per-pair p50, median of per-pair medians; each child also emits ordered `(rowid, f32-bits)` rows
  for three rotating queries and the `(sqlite_errorcode, exception, message)` tuple of any probe.
- **Raw files:** the numbers below come from the round-2 `build/bench-now/t7b-*` files and
  `probes-*.json`; the round-1 `t7-*` files are superseded (3 pairs on 100k, pre-T5-fix candidate).

## Primary metric (predeclared: wall p50, >= 10 % lower at L=100 on both fixtures, 5 pairs)

| Cell | Baseline p50 | Candidate p50 | Delta | Behaviour |
|---|---:|---:|---:|---|
| 20k unfiltered L=100 | 0.2635 ms | 0.2015 ms | **-23.5 %** | identical |
| 20k unfiltered L=64 | 0.1949 ms | 0.1503 ms | -22.9 % | identical |
| 20k exact `rowid = 1` | 0.0244 ms | 0.0144 ms | -40.9 % | identical |
| 20k exact 512-id `IN` | 0.7251 ms | 0.7026 ms | -3.1 % | identical |
| 20k small `IN` (10 ids) | 0.0659 ms | 0.0568 ms | -13.8 % | identical |
| 20k empty route | 0.0227 ms | 0.0124 ms | -45.2 % | identical |
| 20k dimension-mismatch probe | — | — | probe-only | identical error tuple |
| 100k unfiltered L=100 | 0.3177 ms | 0.2673 ms | **-15.9 %** | identical |
| 100k unfiltered L=64 | 0.2738 ms | 0.2196 ms | -19.8 % | identical |
| 100k exact `rowid = 1` | 0.0253 ms | 0.0150 ms | -40.6 % | identical |
| 100k exact 512-id `IN` | 0.7516 ms | 0.7384 ms | -1.7 % | identical |
| 100k small `IN` (10 ids) | 0.0696 ms | 0.0573 ms | -17.7 % | identical |
| 100k empty route | 0.0230 ms | 0.0131 ms | -43.2 % | identical |
| 100k dimension-mismatch probe | — | — | probe-only | identical error tuple |

Regression rule (>= 7 % slower blocks): no cell regressed; the slowest is the 512-id exact cell at
-1.7 %. Behavioural equality is over ordered rows with packed f32 distance bits and over the exact
error tuple, for every cell, on every pair.

## Suites (integrated tree, after the T5 fix)

| Check | Result |
|---|---|
| `cargo fmt --all --check` | pass |
| `cargo clippy --locked --workspace --all-targets -- -D warnings` | pass |
| `cargo test --locked --workspace` | **423 passed** (411 before the change) |
| `cargo test -p vectorlite-sqlite-sys --features abi-check` | pass |
| `ctest --test-dir build/dev` | **30/30** (includes `diskann_query_counts`) |
| `ctest --test-dir build/release` | **28/28** |
| Both Python suites (Release artifact) | **1146 passed, 14 skipped** |
| `nm -gU` | succeeds, 0 `vectorlite_test_*` symbols |

## Contract deltas

| Contract | Expected | Measured |
|---|---|---|
| Exact-route root prepares | 1 -> 0 on admitted warm exact queries | cold 6 prepares, warm 0 prepares / 0 finalizes, retained gauge flat |
| Visit totals, owner-visit identities | exactly equal | `diskann_query_counts` passes unmodified |
| Statement conservation | conserved | passes unmodified |
| `PREPARE_LIMIT`, `PARTIAL_ADMISSION_MAX_ATTEMPTS`, `setup`/`executions` | unchanged | passes unmodified |
| Cold exact `MEMUSED` samples | +1 (the cold-path measurement before the `cold_room` test) | +1 on cold, 0 on warm |

## T5 envelope correction (integrated-review blocker)

The first implementation spent `REPREPARE_HEADROOM` as usable room, double-counted the resident
root slot on reuse, and let `stage_reserved` invert Tier-B priority. The corrected arithmetic:

- `cold_room = allowance - live_stmt_bytes` (the reserve is never room);
- `reuse_room = allowance - (live_stmt_bytes - resident_bytes)` (the resident is credited once);
- a refused reuse serves the read from the taken statement and discards it (`ServeThenDiscard`),
  so two root VMs are never alive at once;
- the cold root is staged through the ordinary `pending.stage` path, so commit keeps strict Tier-B
  priority (anchor -> stamp -> setup readers).

Invariant: with the stale-slot trim guaranteeing `live <= allowance`,
`owner + nav_cap + allowance + REPREPARE_HEADROOM == cache_bytes` exactly, so a new statement of
`cold_room` bytes cannot exceed `cache_bytes`.

## Frozen-baseline parity probes

`build/bench-now/probes.py` builds the same fixture with each artifact and records ordered
`(rowid, f32-bits)` rows or the `(sqlite_errorcode, exception, message)` tuple. Each output records the
`sha256` of the artifact it loaded, so the two runs certify themselves:

```bash
VECTORLITE_ARTIFACT=$PWD/build/bench-now/baseline/vectorlite.dylib \
  venv/bin/python build/bench-now/probes.py > probes-baseline.json    # 3599ddaf…a5d31
VECTORLITE_ARTIFACT=$PWD/build/release/vectorlite/vectorlite.dylib \
  venv/bin/python build/bench-now/probes.py > probes-candidate.json   # ed9a3c25…0a3e
```

| Probe | Baseline | Candidate | Identical |
|---|---|---|---|
| published normal (6 rows) | 6 rows, bits `00000000…` | same | yes |
| populated but unpublished | `[]` | `[]` | yes |
| true empty publication (0 rows, published) | `[]` | `[]` | yes |
| post-churn (delete 2/4/6, republish) | rows 1, 3, 5 | rows 1, 3, 5 | yes |
| visit limit (200 rows, `max_visits=16`) | error `18` `DiskANN query exceeded max_visits` | same | yes |

## Verification limitations

- macOS arm64 only; Linux acceptance cells are not reproducible here.
- No unit test drives `knn()` (the crate reaches SQLite only through the host API table); T5's
  coverage is real `read_root_node` over a scripted host fixture plus the Python SQL suites, and the
  peak-byte claim is proven arithmetically (MEMUSED is mocked), not measured as RSS.
- `ab.py` diffs the measured latency cells; `probes.py` diffs true empty publication,
  populated-but-unpublished, post-republish churn and the graph visit-limit `SQLITE_TOOBIG` tuple.
  **Live-tombstone churn before republish** (rows deleted but no new generation yet) is covered by the
  suites (1146 Python, 423 Rust, C counter harness) rather than by `probes.py`.
- `vectorlite/src/sqlite.rs` gained an in-process host fixture, and it is **`#[cfg(test)]` only**:
  no production code, no new SQL surface, and Release still exports zero `vectorlite_test_*` symbols.
- The T5 two-cursor bound is a bound on **measured retained and staged root admission**, not on every
  transient SQLite allocation inside a statement.
- The diagnostic **T2 P1-only checkpoint** required by the plan was **not captured** after
  integration, so the integrated gain is not attributed to T2 alone; it is recorded as missing rather
  than estimated.

## Linux x86-64 reproduction

This section addresses the macOS-only limitation above: it repeats the predeclared paired protocol on
a Linux x86-64 host with independently built baseline and candidate artifacts.

- **Host:** `Linux grok-bot-vm-564675171 6.12.115+ #1 SMP PREEMPT_DYNAMIC Wed Dec 9 19:46:16 UTC 2026
  x86_64 GNU/Linux`, 8 logical CPUs.
- **Baseline artifact:** built from commit `faaba326b0f74d71f055f3576acdf1cff62016a2` in a separate
  worktree (`/tmp/vl-baseline`), sha256
  `5446c5898be9b90cb86327939af4ddc646a7c9c8194349c7877763583b11abfa`.
- **Candidate artifact:** built from `perf/query-hot-path-batching` at
  `0f41a26a38850fbabd1e7ef26923d94aa5b460bf`, sha256
  `b7f14aea39b23b3adbad836e981b59be110e5b888cf7f9b37c3700d9d5c7c2ab`.
- **Toolchain:** rustc 1.100.1 (20ddd0171 2026-11-25); CPython 3.14.10 (the interpreter used) with
  in-process SQLite 3.54.1; CMake 4.5.1; Ninja 1.13.2; GCC/G++ 14.2.0 (Debian 14.2.0-19).
- **Harness:** `benchmark/query_hot_path/ab_benchmark.py`, five interleaved A/B pairs, median of
  per-pair p50s, `k=10`, `cache_size=-65536`, `synchronous=FULL`, `mmap_size=0`, rotating query
  vectors after 100 warm-ups, 300 measured repetitions per child. Raw JSON is outside the repository
  at `/tmp/ab-20k.json` and `/tmp/ab-100k.json`.
- **Commands:** both trees were configured for Ninja Release (the candidate with `cmake --preset
  release`, the baseline with the same settings and the pinned vcpkg toolchain) and built with
  `cmake --build build/release -j8`; fixtures and comparisons were run with
  `/home/box/.local/bin/python3.14`:

```bash
python3.14 benchmark/query_hot_path/ab_benchmark.py build --db /tmp/f20k.db \
    --n 20000 --dim 128 --extension build/release/vectorlite/vectorlite.so
python3.14 benchmark/query_hot_path/ab_benchmark.py build --db /tmp/f100k.db \
    --n 100000 --dim 128 --extension build/release/vectorlite/vectorlite.so
python3.14 benchmark/query_hot_path/ab_benchmark.py compare --db /tmp/f20k.db \
    --baseline /tmp/vl-baseline/build/release/vectorlite/vectorlite.so \
    --candidate build/release/vectorlite/vectorlite.so \
    --cells unfiltered_L100,unfiltered_L64,exact_rowid,exact_512,small_in,empty_route --pairs 5
# same compare command with --db /tmp/f100k.db
```

### 20k x 128D Linux

| Cell | Baseline p50 | Candidate p50 | Delta | `rows_identical` |
|---|---:|---:|---:|---|
| unfiltered L=100 | 0.7716 ms | 0.5150 ms | **-33.3 %** | true |
| unfiltered L=64 | 0.5894 ms | 0.3968 ms | -32.7 % | true |
| exact `rowid = 1` | 0.0355 ms | 0.0196 ms | -44.7 % | true |
| exact 512-id `IN` | 1.0049 ms | 1.0313 ms | +2.6 % | true |
| small `IN` (10 ids) | 0.1015 ms | 0.0763 ms | -24.8 % | true |
| empty route | 0.0327 ms | 0.0168 ms | -48.6 % | true |

### 100k x 128D Linux

| Cell | Baseline p50 | Candidate p50 | Delta | `rows_identical` |
|---|---:|---:|---:|---|
| unfiltered L=100 | 0.9951 ms | 0.7169 ms | **-28.0 %** | true |
| unfiltered L=64 | 0.7130 ms | 0.5062 ms | -29.0 % | true |
| exact `rowid = 1` | 0.0315 ms | 0.0185 ms | -41.4 % | true |
| exact 512-id `IN` | 1.0441 ms | 1.0576 ms | +1.3 % | true |
| small `IN` (10 ids) | 0.1046 ms | 0.0790 ms | -24.4 % | true |
| empty route | 0.0307 ms | 0.0164 ms | -46.7 % | true |

Linux gate evaluation: the primary metric is met on both fixtures (-33.3 % and -28.0 % at L=100);
no cell is >= 7 % slower (the worst is the 20k 512-id exact cell at +2.6 %); and ordered
`(rowid, f32-bits)` rows are identical in every cell and on every pair.
