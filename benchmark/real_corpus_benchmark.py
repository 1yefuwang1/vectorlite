#!/usr/bin/env python3
"""Real-corpus ANN benchmark for vectorlite against modern vector-search peers.

The harness is deliberately split into three subcommands:

* ``prepare``  reads an ann-benchmarks HDF5 file, slices the first N training
  vectors, selects ``test[:queries]``, and recomputes exact float64 ground
  truth for the slice.  The bundled 1M-corpus neighbors are never used.
* ``run``      spawns one fresh worker process per (dataset, system) pair and
  aggregates the per-worker JSON.  One backend per process means a released
  index cannot be reused by the next backend and peak RSS is attributable.
* ``summarize`` renders the worker JSON as a Markdown table.

A worker loads the corpus once, measures canonical ingest and graph/index
build separately, runs one warm-up pass and three measured passes over the same
queries in the same order, and records per-query wall time with
``time.perf_counter_ns``.  All timings include Python driver overhead and are
warm-cache measurements.

SQLite-backed systems use file-backed WAL, ``page_size=4096``,
``cache_size=-524288`` (512 MiB) and ``synchronous=NORMAL`` where the driver
supports those pragmas.  Deviations are recorded in each result's ``notes``.
Non-SQLite engines cannot honour SQLite pragmas; their storage mode is noted.

Example:
    python benchmark/real_corpus_benchmark.py prepare \
        --hdf5 /workspace/real-corpus-benchmark/data/sift-128-euclidean.hdf5 \
        --out-dir /workspace/real-corpus-benchmark/data --name sift \
        --sizes 100000,500000

    python benchmark/real_corpus_benchmark.py run \
        --datasets sift-100k,sift-500k \
        --systems vectorlite-hnsw,vectorlite-diskann,sqlite-vec,sqlite-vector,duckdb-vss,libsql,lancedb,usearch,hnswlib \
        --data-dir /workspace/real-corpus-benchmark/data \
        --work-dir /workspace/real-corpus-benchmark/work \
        --raw-dir /workspace/real-corpus-benchmark/raw
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

WARMUP_PASSES = 1
MEASURED_PASSES = 3
DEFAULT_SWEEP = (10, 50, 100, 200)
DEFAULT_SQLITE_PRAGMAS = {
    "page_size": "4096",
    "journal_mode": "wal",
    "synchronous": "normal",
    "cache_size": "-524288",
}

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT = REPO_ROOT / "build" / "release" / "vectorlite" / "vectorlite.so"

SQLITE_SYSTEMS = {"vectorlite-hnsw", "vectorlite-diskann", "sqlite-vec", "sqlite-vector"}
ALL_SYSTEMS = [
    "vectorlite-hnsw",
    "vectorlite-diskann",
    "sqlite-vec",
    "sqlite-vector",
    "duckdb-vss",
    "libsql",
    "lancedb",
    "usearch",
    "hnswlib",
    "milvus-lite",
]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def exact_top_k(base: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    """Exact squared-L2 top-k in float64, chunked over the base corpus."""
    base64 = base.astype(np.float64)
    query64 = queries.astype(np.float64)
    query_norm = np.einsum("ij,ij->i", query64, query64)
    count, kk = len(queries), k
    best_d = np.full((count, kk), np.inf, dtype=np.float64)
    best_i = np.full((count, kk), -1, dtype=np.int64)
    chunk = 20_000
    for start in range(0, len(base64), chunk):
        stop = min(start + chunk, len(base64))
        block = base64[start:stop]
        block_norm = np.einsum("ij,ij->i", block, block)
        distances = query_norm[:, None] + block_norm[None, :] - 2.0 * query64 @ block.T
        np.maximum(distances, 0.0, out=distances)
        indices = np.broadcast_to(np.arange(start, stop, dtype=np.int64), distances.shape)
        cand_d = np.concatenate((best_d, distances), axis=1)
        cand_i = np.concatenate((best_i, indices), axis=1)
        keep = np.argpartition(cand_d, kk - 1, axis=1)[:, :kk]
        best_d = np.take_along_axis(cand_d, keep, axis=1)
        best_i = np.take_along_axis(cand_i, keep, axis=1)
    # Deterministic tie-break: distance first, then ascending row id.
    order = np.lexsort((best_i, best_d), axis=1)
    return np.take_along_axis(best_i, order, axis=1).astype(np.int64)


def percentile(values: np.ndarray, p: float) -> float:
    return float(np.percentile(values, p))


def peak_rss_mb() -> float:
    """Peak resident set size of this process in MiB (Linux VmHWM)."""
    try:
        with open("/proc/self/status", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return float("nan")


def total_bytes(paths) -> int:
    total = 0
    for path in paths:
        path = Path(path)
        if path.is_dir():
            total += sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
        elif path.exists():
            total += path.stat().st_size
    return total


def remove_files(*paths) -> None:
    for path in paths:
        path = Path(path)
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        else:
            try:
                path.unlink()
            except FileNotFoundError:
                pass


def sqlite_sidecars(db: Path):
    return [db, Path(str(db) + "-wal"), Path(str(db) + "-shm")]


def load_vectorlite(conn, args, notes):
    artifact = Path(args.artifact).expanduser().resolve()
    if not artifact.is_file():
        raise FileNotFoundError(f"vectorlite artifact not found: {artifact}")
    conn.enable_load_extension(True)
    conn.load_extension(str(artifact))
    conn.enable_load_extension(False)
    notes.append(f"vectorlite artifact: {artifact}")


def configure_sqlite(conn, notes):
    """Apply the common SQLite protocol; record anything the driver rejects."""
    applied = {}
    for pragma, value in DEFAULT_SQLITE_PRAGMAS.items():
        try:
            row = conn.execute(f"PRAGMA {pragma}={value}").fetchall()
            applied[pragma] = row[0][0] if row and row[0] else value
        except Exception as exc:  # pragma: no cover - engine-specific
            notes.append(f"PRAGMA {pragma}={value} rejected: {type(exc).__name__}: {exc}")
    notes.append(
        "SQLite protocol applied before ingest: "
        + ", ".join(f"{k}={v}" for k, v in applied.items())
    )
    return conn


def sqlite_checkpoint(conn, notes):
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    except Exception as exc:  # pragma: no cover - engine-specific
        notes.append(f"wal_checkpoint(TRUNCATE) rejected: {type(exc).__name__}: {exc}")


def start_ingest(conn):
    conn.execute("BEGIN")


def finish_ingest(conn):
    conn.execute("COMMIT")


def insert_rows_sqlite(conn, sql, base, start=0, chunk=10_000):
    """executemany in bounded chunks so peak RSS stays attributable."""
    total = len(base)
    for begin in range(start, total, chunk):
        stop = min(begin + chunk, total)
        rows = [(i, base[i].tobytes()) for i in range(begin, stop)]
        conn.executemany(sql, rows)


def stats_from_samples(samples_ns):
    arr = np.asarray(samples_ns, dtype=np.float64) / 1e6
    mean = float(arr.mean())
    return {
        "samples": int(arr.size),
        "p50_ms": round(percentile(arr, 50), 3),
        "p95_ms": round(percentile(arr, 95), 3),
        "p99_ms": round(percentile(arr, 99), 3),
        "mean_ms": round(mean, 3),
        "min_ms": round(float(arr.min()), 3),
        "max_ms": round(float(arr.max()), 3),
        "qps": round(1000.0 / mean, 2) if mean > 0 else None,
    }


def measure_config(name, value, queries, gt, query_fn):
    """One warm-up pass, three measured passes, identical query order."""
    for index in range(len(queries)):
        query_fn(queries[index])
    passes = []
    all_samples = []
    for _ in range(MEASURED_PASSES):
        samples = []
        hits = 0
        for index, query in enumerate(queries):
            start = time.perf_counter_ns()
            rowids = query_fn(query)
            samples.append(time.perf_counter_ns() - start)
            hits += len(set(int(r) for r in rowids) & set(int(r) for r in gt[index]))
        passes.append(
            {
                "recall_at_k": round(hits / (len(queries) * gt.shape[1]), 4),
                "latency_ns": samples,
            }
        )
        all_samples.extend(samples)
    stats = stats_from_samples(all_samples)
    stats["recall_at_k"] = round(
        sum(p["recall_at_k"] for p in passes) / len(passes), 4
    )
    return {
        "name": name,
        "value": value,
        "stats": stats,
        "recall_per_pass": [p["recall_at_k"] for p in passes],
        "latency_ns_per_pass": [p["latency_ns"] for p in passes],
    }


def load_dataset(data_dir: Path, dataset: str):
    directory = data_dir / dataset
    with (directory / "meta.json").open(encoding="utf-8") as handle:
        meta = json.load(handle)
    base = np.load(directory / "base.npy", mmap_mode=None)
    queries = np.load(directory / "queries.npy", mmap_mode=None)
    gt = np.load(directory / "gt.npy", mmap_mode=None)
    base = np.ascontiguousarray(base, dtype=np.float32)
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    return meta, base, queries, gt


def package_versions():
    packages = [
        "numpy",
        "h5py",
        "sqlite-vec",
        "sqlite-vector",
        "duckdb",
        "libsql",
        "libsql-experimental",
        "lancedb",
        "usearch",
        "hnswlib",
        "pymilvus",
        "milvus-lite",
    ]
    versions = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def mem_total_mb() -> float:
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return float("nan")


def git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def collect_env(artifact: Path | None) -> dict:
    env = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": cpu_model(),
        "cpu_count": os.cpu_count(),
        "mem_total_mb": mem_total_mb(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "git_revision": git_revision(),
        "packages": package_versions(),
    }
    if sys.platform.startswith("linux"):
        try:
            env["kernel"] = platform.release()
        except Exception:
            pass
    if artifact and artifact.is_file():
        env["vectorlite_artifact"] = str(artifact)
        env["vectorlite_artifact_sha256"] = sha256_file(artifact)
        try:
            conn = sqlite3.connect(":memory:")
            conn.enable_load_extension(True)
            conn.load_extension(str(artifact))
            conn.enable_load_extension(False)
            env["vectorlite_info"] = conn.execute("SELECT vectorlite_info()").fetchone()[0]
            conn.close()
        except Exception as exc:
            env["vectorlite_info_error"] = f"{type(exc).__name__}: {exc}"
    return env


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------


def run_vectorlite_hnsw(base, queries, gt, args, meta, notes):
    import sqlite3 as sqlite

    dim, n = meta["dim"], meta["n"]
    db = args.work_dir / f"vectorlite-hnsw-{meta['name']}.db"
    remove_files(*sqlite_sidecars(db))
    conn = sqlite.connect(str(db), isolation_level=None, timeout=120)
    configure_sqlite(conn, notes)
    load_vectorlite(conn, args, notes)
    notes.append(
        "HNSW graph and vectors are held in memory; the .db file is an empty "
        "virtual-table shell (4 KiB) unless the index is explicitly saved. "
        "On-disk size is therefore not comparable to persistent engines."
    )
    conn.execute(
        "CREATE VIRTUAL TABLE t USING vectorlite("
        f"e float32[{dim}] l2, hnsw(max_elements={n}, M=30, ef_construction=100))"
    )
    start = time.perf_counter()
    start_ingest(conn)
    insert_rows_sqlite(conn, "INSERT INTO t(rowid, e) VALUES (?, ?)", base)
    finish_ingest(conn)
    ingest = time.perf_counter() - start
    notes.append("HNSW graph construction happens inside INSERT; build_seconds is 0 by design.")

    configs = []
    for ef in args.sweep:
        def query(vector, ef=ef):
            return [
                row[0]
                for row in conn.execute(
                    "SELECT rowid FROM t WHERE knn_search(e, knn_param(?, ?, ?))",
                    (vector.tobytes(), 10, ef),
                )
            ]

        configs.append(measure_config("ef_search", ef, queries, gt, query))
    sqlite_checkpoint(conn, notes)
    conn.close()
    return {
        "ingest_seconds": round(ingest, 3),
        "build_seconds": 0.0,
        "build_detail": {"note": "graph built during ingest"},
        "configs": configs,
        "db_bytes": total_bytes([db, Path(str(db) + "-wal")]),
    }


def run_vectorlite_diskann(base, queries, gt, args, meta, notes):
    import sqlite3 as sqlite

    dim, n = meta["dim"], meta["n"]
    db = args.work_dir / f"vectorlite-diskann-{meta['name']}.db"
    remove_files(*sqlite_sidecars(db))
    conn = sqlite.connect(str(db), isolation_level=None, timeout=300)
    configure_sqlite(conn, notes)
    load_vectorlite(conn, args, notes)
    notes.append("DiskANN canonical rows, graph and generation metadata live in SQLite.")
    conn.execute(
        "CREATE VIRTUAL TABLE t USING vectorlite("
        f"e float32[{dim}] l2, diskann(degree=32, build_list_size=100, "
        "cache_bytes=67108864, quantization=auto))"
    )
    start = time.perf_counter()
    start_ingest(conn)
    insert_rows_sqlite(conn, "INSERT INTO t(rowid, e) VALUES (?, ?)", base)
    finish_ingest(conn)
    ingest = time.perf_counter() - start

    def status():
        return json.loads(
            conn.execute("SELECT vectorlite_index_status('main', 't')").fetchone()[0]
        )

    def control(operation, **options):
        conn.execute(
            "INSERT INTO t(operation, path) VALUES (?, ?)",
            (operation, json.dumps(options, separators=(",", ":"))),
        )

    # DiskANN's own admission estimate is several times the raw vector bytes
    # (100k x 128 needs ~326 MB); 8x with a 512 MiB floor covers it.
    budget = int(min(max(512 << 20, n * dim * 4 * 8), 3 << 30))
    # The public maintenance protocol bounds a step to 1..256 records.
    chunk = 256
    detail = {}
    build_start = time.perf_counter()

    control("index_prepare")
    current = status()["current_job"]
    job, fence = current["job_id"], current["fence"]
    stage = time.perf_counter()
    guard = 0
    while status()["current_job"]["phase"] == 0:
        control("index_snapshot_step", job_id=job, fence=fence, max_records=chunk)
        guard += 1
        if guard > 10 * n // chunk + 100:
            raise RuntimeError("snapshot_step did not converge")
    detail["snapshot_seconds"] = round(time.perf_counter() - stage, 3)

    stage = time.perf_counter()
    control("index_claim_build", job_id=job, fence=fence)
    candidate = json.loads(
        conn.execute(
            "SELECT vectorlite_index_build('main', 't', ?)",
            (
                json.dumps(
                    {
                        "job_id": job,
                        "fence": fence,
                        "memory_budget_bytes": budget,
                    }
                ),
            ),
        ).fetchone()[0]
    )
    token = candidate["candidate_token"]
    detail["build_ram_seconds"] = round(time.perf_counter() - stage, 3)
    detail["memory_budget_bytes"] = budget

    step = {"job_id": job, "fence": fence, "candidate_token": token, "max_records": chunk}
    stage = time.perf_counter()
    guard = 0
    while status()["current_job"]["phase"] == 2:
        control("index_import_step", **step)
        guard += 1
        if guard > 2 * n // chunk + 100:
            raise RuntimeError("import_step did not converge")
    detail["import_seconds"] = round(time.perf_counter() - stage, 3)
    stage = time.perf_counter()
    guard = 0
    while status()["current_job"]["phase"] == 3:
        control("index_validate_step", **step)
        guard += 1
        if guard > 2 * n // chunk + 100:
            raise RuntimeError("validate_step did not converge")
    detail["validate_seconds"] = round(time.perf_counter() - stage, 3)

    stage = time.perf_counter()
    control("index_publish", job_id=job, fence=fence, candidate_token=token)
    detail["publish_seconds"] = round(time.perf_counter() - stage, 3)
    control("index_cleanup_step")
    build = time.perf_counter() - build_start
    final = status()
    if final["published_generation"] is None:
        raise RuntimeError(f"DiskANN publication failed: {final}")
    if final["pending_count"]:
        notes.append(f"DiskANN pending_count after publish: {final['pending_count']}")
    detail["published_generation"] = final["published_generation"]
    detail["published_count"] = final["published_count"]

    configs = []
    for search_list in args.sweep:
        query_json = json.dumps({"search_list_size": search_list}, separators=(",", ":"))

        def query(vector, query_json=query_json):
            return [
                row[0]
                for row in conn.execute(
                    "SELECT rowid FROM t WHERE knn_search(e, knn_param(?, 10, ?))",
                    (vector.tobytes(), query_json),
                )
            ]

        configs.append(measure_config("search_list_size", search_list, queries, gt, query))
    sqlite_checkpoint(conn, notes)
    conn.close()
    return {
        "ingest_seconds": round(ingest, 3),
        "build_seconds": round(build, 3),
        "build_detail": detail,
        "configs": configs,
        "db_bytes": total_bytes([db, Path(str(db) + "-wal")]),
    }


def run_sqlite_vec(base, queries, gt, args, meta, notes):
    import sqlite3 as sqlite

    import sqlite_vec

    dim = meta["dim"]
    db = args.work_dir / f"sqlite-vec-{meta['name']}.db"
    remove_files(*sqlite_sidecars(db))
    conn = sqlite.connect(str(db), isolation_level=None, timeout=120)
    configure_sqlite(conn, notes)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    notes.append(f"sqlite-vec {conn.execute('SELECT vec_version()').fetchone()[0]} vec0 exact scan.")
    conn.execute(f"CREATE VIRTUAL TABLE t USING vec0(embedding float[{dim}])")
    start = time.perf_counter()
    start_ingest(conn)
    insert_rows_sqlite(conn, "INSERT INTO t(rowid, embedding) VALUES (?, ?)", base)
    finish_ingest(conn)
    ingest = time.perf_counter() - start

    def query(vector):
        return [
            row[0]
            for row in conn.execute(
                "SELECT rowid FROM t WHERE embedding MATCH ? AND k = 10",
                (vector.tobytes(),),
            )
        ]

    configs = [measure_config("scan", "exact", queries, gt, query)]
    sqlite_checkpoint(conn, notes)
    conn.close()
    return {
        "ingest_seconds": round(ingest, 3),
        "build_seconds": 0.0,
        "build_detail": {"note": "no index; brute-force vec0 scan"},
        "configs": configs,
        "db_bytes": total_bytes([db, Path(str(db) + "-wal")]),
    }


def run_sqlite_vector(base, queries, gt, args, meta, notes):
    import sqlite3 as sqlite

    if not args.sqlite_vector_extension:
        raise RuntimeError("sqlite-vector requires --sqlite-vector-extension or SQLITE_VECTOR_EXTENSION")
    extension = Path(args.sqlite_vector_extension).expanduser().resolve()
    if not extension.is_file():
        raise FileNotFoundError(f"sqlite-vector extension not found: {extension}")
    dim = meta["dim"]
    db = args.work_dir / f"sqlite-vector-{meta['name']}.db"
    remove_files(*sqlite_sidecars(db))
    conn = sqlite.connect(str(db), isolation_level=None, timeout=120)
    configure_sqlite(conn, notes)
    conn.enable_load_extension(True)
    conn.load_extension(str(extension))
    conn.enable_load_extension(False)
    version = conn.execute("SELECT vector_version()").fetchone()[0]
    notes.append(f"sqlite-vector {version} (sqliteai release binary) vector_full_scan exact scan.")
    conn.execute("CREATE TABLE t(id INTEGER PRIMARY KEY, v BLOB)")
    start = time.perf_counter()
    start_ingest(conn)
    insert_rows_sqlite(conn, "INSERT INTO t(id, v) VALUES (?, ?)", base)
    finish_ingest(conn)
    conn.execute(
        "SELECT vector_init('t', 'v', ?)",
        (f"dimension={dim},type=FLOAT32,distance=L2",),
    )
    ingest = time.perf_counter() - start

    def query(vector):
        return [
            row[0]
            for row in conn.execute(
                "SELECT id FROM vector_full_scan('t', 'v', ?, 10)",
                (vector.tobytes(),),
            )
        ]

    configs = [measure_config("scan", "exact", queries, gt, query)]
    sqlite_checkpoint(conn, notes)
    conn.close()
    return {
        "ingest_seconds": round(ingest, 3),
        "build_seconds": 0.0,
        "build_detail": {"note": "no index; full scan"},
        "configs": configs,
        "db_bytes": total_bytes([db, Path(str(db) + "-wal")]),
    }


def run_duckdb_vss(base, queries, gt, args, meta, notes):
    import duckdb
    import pyarrow as pa

    if not args.duckdb_vss_extension:
        raise RuntimeError("DuckDB vss requires --duckdb-vss-extension or DUCKDB_VSS_EXTENSION")
    extension = Path(args.duckdb_vss_extension).expanduser().resolve()
    if not extension.is_file():
        raise FileNotFoundError(f"DuckDB vss extension not found: {extension}")
    dim, n = meta["dim"], meta["n"]
    db = args.work_dir / f"duckdb-vss-{meta['name']}.duckdb"
    remove_files(db, Path(str(db) + ".wal"))
    conn = duckdb.connect(str(db), config={"allow_unsigned_extensions": "true"})
    conn.execute(f"LOAD '{extension}'")
    conn.execute("SET hnsw_enable_experimental_persistence = true")
    conn.execute("SET threads = 1")
    notes.append(
        "DuckDB vss HNSW with metric='l2sq', M=30, ef_construction=100; "
        "array_distance() returns sqrt-L2, so ordering is equivalent but "
        "distances are not squared."
    )
    notes.append(
        "DuckDB is not SQLite; SQLite pragmas do not apply. HNSW persistence is "
        "experimental; threads=1 for ingest, build and query."
    )
    conn.execute(f"CREATE TABLE t(id BIGINT, v FLOAT[{dim}])")

    start = time.perf_counter()
    table = pa.table(
        {
            "id": pa.array(np.arange(n, dtype=np.int64)),
            "v": pa.FixedSizeListArray.from_arrays(
                pa.array(base.reshape(-1)), dim
            ),
        }
    )
    conn.register("src", table)
    conn.execute("INSERT INTO t SELECT * FROM src")
    conn.unregister("src")
    del table
    ingest = time.perf_counter() - start

    build_start = time.perf_counter()
    conn.execute(
        "CREATE INDEX idx ON t USING HNSW (v) "
        "WITH (metric='l2sq', M=30, ef_construction=100)"
    )
    build = time.perf_counter() - build_start

    configs = []
    for ef in args.sweep:
        conn.execute(f"SET hnsw_ef_search = {int(ef)}")
        sql = "SELECT id FROM t ORDER BY array_distance(v, ?::FLOAT[{}]) LIMIT 10".format(dim)

        def query(vector, sql=sql):
            return [row[0] for row in conn.execute(sql, (vector.tolist(),)).fetchall()]

        configs.append(measure_config("hnsw_ef_search", ef, queries, gt, query))
    if hasattr(conn, "checkpoint"):
        try:
            conn.execute("CHECKPOINT")
        except Exception as exc:
            notes.append(f"CHECKPOINT rejected: {type(exc).__name__}: {exc}")
    conn.close()
    return {
        "ingest_seconds": round(ingest, 3),
        "build_seconds": round(build, 3),
        "build_detail": {"note": "CREATE INDEX USING HNSW"},
        "configs": configs,
        "db_bytes": total_bytes([db, Path(str(db) + ".wal")]),
    }


def run_libsql(base, queries, gt, args, meta, notes):
    import libsql

    dim = meta["dim"]
    db = args.work_dir / f"libsql-{meta['name']}.db"
    remove_files(*sqlite_sidecars(db))
    conn = libsql.connect(str(db))
    configure_sqlite(conn, notes)
    notes.append(
        "libSQL/Turso built-in DiskANN-backed vector index; the index metric is "
        "explicitly 'l2' because the libSQL default is cosine."
    )
    conn.execute(f"CREATE TABLE t(id INTEGER PRIMARY KEY, v F32_BLOB({dim}))")
    start = time.perf_counter()
    conn.execute("BEGIN")
    insert_rows_sqlite(conn, "INSERT INTO t(id, v) VALUES (?, ?)", base)
    conn.execute("COMMIT")
    ingest = time.perf_counter() - start

    build_start = time.perf_counter()
    conn.execute("CREATE INDEX t_idx ON t(libsql_vector_idx(v, 'metric=l2'))")
    build = time.perf_counter() - build_start

    def query(vector):
        return [
            row[0]
            for row in conn.execute(
                "SELECT id FROM vector_top_k('t_idx', vector(?), 10)",
                (vector.tobytes(),),
            ).fetchall()
        ]

    configs = [measure_config("index", "default", queries, gt, query)]
    sqlite_checkpoint(conn, notes)
    conn.close()
    return {
        "ingest_seconds": round(ingest, 3),
        "build_seconds": round(build, 3),
        "build_detail": {"note": "CREATE INDEX ... libsql_vector_idx"},
        "configs": configs,
        "db_bytes": total_bytes([db, Path(str(db) + "-wal")]),
    }


def run_lancedb(base, queries, gt, args, meta, notes):
    import lancedb
    import pyarrow as pa
    from lancedb.index import IvfPq

    dim, n = meta["dim"], meta["n"]
    directory = args.work_dir / f"lancedb-{meta['name']}"
    remove_files(directory)
    directory.mkdir(parents=True, exist_ok=True)
    db = lancedb.connect(str(directory))
    partitions = 256 if n <= 100_000 else 512
    # PQ requires the vector dimension to be divisible by the sub-vector count.
    sub_vectors = next(v for v in (64, 56, 48, 32, 28, 16, 8, 4, 2, 1) if dim % v == 0)
    notes.append(
        f"LanceDB IVF_PQ (num_partitions={partitions}, num_sub_vectors={sub_vectors}); "
        "approximate with product quantization, not an exact baseline. "
        "PQ is the recall ceiling even when every partition is probed."
    )
    notes.append("LanceDB is not SQLite; SQLite pragmas do not apply. Data lives in a Lance directory.")
    start = time.perf_counter()
    table = pa.table(
        {
            "id": pa.array(np.arange(n, dtype=np.int64)),
            "vector": pa.FixedSizeListArray.from_arrays(pa.array(base.reshape(-1)), dim),
        }
    )
    dataset = db.create_table("t", table)
    del table
    ingest = time.perf_counter() - start

    build_start = time.perf_counter()
    dataset.create_index(
        "vector",
        config=IvfPq(
            distance_type="l2",
            num_partitions=partitions,
            num_sub_vectors=sub_vectors,
        ),
    )
    build = time.perf_counter() - build_start

    configs = []
    for nprobes in args.sweep:
        def query(vector, nprobes=nprobes):
            rows = (
                dataset.search(vector)
                .metric("l2")
                .nprobes(nprobes)
                .limit(10)
                .select(["id", "_distance"])
                .to_list()
            )
            return [row["id"] for row in rows]

        configs.append(measure_config("nprobes", nprobes, queries, gt, query))
    return {
        "ingest_seconds": round(ingest, 3),
        "build_seconds": round(build, 3),
        "build_detail": {
            "index": "IVF_PQ",
            "num_partitions": partitions,
            "num_sub_vectors": sub_vectors,
        },
        "configs": configs,
        "db_bytes": total_bytes([directory]),
    }


def run_usearch(base, queries, gt, args, meta, notes):
    from usearch.index import Index

    dim, n = meta["dim"], meta["n"]
    notes.append("USearch is an in-memory HNSW library (l2sq); no SQLite layer.")
    start = time.perf_counter()
    index = Index(
        ndim=dim,
        metric="l2sq",
        connectivity=30,
        expansion_add=100,
    )
    index.add(np.arange(n, dtype=np.uint64), base)
    build = time.perf_counter() - start

    configs = []
    for ef in args.sweep:
        index.expansion_search = ef

        def query(vector):
            matches = index.search(vector, 10)
            return [int(key) for key in matches.keys]

        configs.append(measure_config("expansion_search", ef, queries, gt, query))
    return {
        "ingest_seconds": 0.0,
        "build_seconds": round(build, 3),
        "build_detail": {"note": "in-memory add (ingest and graph build are one step)"},
        "configs": configs,
        "db_bytes": 0,
    }


def run_hnswlib(base, queries, gt, args, meta, notes):
    import hnswlib

    dim, n = meta["dim"], meta["n"]
    notes.append("hnswlib in-memory HNSW reference (l2, M=30, ef_construction=100, 1 build thread).")
    index = hnswlib.Index(space="l2", dim=dim)
    index.init_index(max_elements=n, M=30, ef_construction=100)
    start = time.perf_counter()
    index.add_items(base, np.arange(n, dtype=np.int64), num_threads=1)
    build = time.perf_counter() - start

    configs = []
    for ef in args.sweep:
        index.set_ef(ef)

        def query(vector):
            labels, _ = index.knn_query(vector, k=10)
            return [int(x) for x in labels[0]]

        configs.append(measure_config("ef_search", ef, queries, gt, query))
    return {
        "ingest_seconds": 0.0,
        "build_seconds": round(build, 3),
        "build_detail": {"note": "in-memory add (ingest and graph build are one step)"},
        "configs": configs,
        "db_bytes": 0,
    }


def run_milvus_lite(base, queries, gt, args, meta, notes):
    from pymilvus import DataType, MilvusClient

    dim, n = meta["dim"], meta["n"]
    directory = args.work_dir / f"milvus-lite-{meta['name']}"
    remove_files(directory)
    directory.mkdir(parents=True, exist_ok=True)
    notes.append(
        "Milvus Lite embedded server with HNSW (M=30, efConstruction=100). "
        "Peak RSS covers the Python worker only; the embedded server's memory is not included."
    )
    notes.append("Milvus Lite is not SQLite; SQLite pragmas do not apply.")
    client = MilvusClient(uri=str(directory / "milvus.db"))
    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=dim)
    client.create_collection("t", schema=schema)

    start = time.perf_counter()
    batch = 1000
    for begin in range(0, n, batch):
        stop = min(begin + batch, n)
        client.insert(
            "t",
            [{"id": i, "vector": base[i].tolist()} for i in range(begin, stop)],
        )
    ingest = time.perf_counter() - start

    build_start = time.perf_counter()
    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="vector",
        index_type="HNSW",
        metric_type="L2",
        params={"M": 30, "efConstruction": 100},
    )
    client.create_index("t", index_params)
    client.load_collection("t")
    build = time.perf_counter() - build_start

    configs = []
    for ef in args.sweep:
        def query(vector, ef=ef):
            result = client.search(
                "t",
                data=[vector.tolist()],
                anns_field="vector",
                search_params={"metric_type": "L2", "params": {"ef": ef}},
                limit=10,
                output_fields=["id"],
            )
            return [hit["id"] for hit in result[0]]

        configs.append(measure_config("ef", ef, queries, gt, query))
    return {
        "ingest_seconds": round(ingest, 3),
        "build_seconds": round(build, 3),
        "build_detail": {"note": "CREATE INDEX + load_collection"},
        "configs": configs,
        "db_bytes": total_bytes([directory]),
    }


BACKENDS = {
    "vectorlite-hnsw": run_vectorlite_hnsw,
    "vectorlite-diskann": run_vectorlite_diskann,
    "sqlite-vec": run_sqlite_vec,
    "sqlite-vector": run_sqlite_vector,
    "duckdb-vss": run_duckdb_vss,
    "libsql": run_libsql,
    "lancedb": run_lancedb,
    "usearch": run_usearch,
    "hnswlib": run_hnswlib,
    "milvus-lite": run_milvus_lite,
}


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


def cmd_prepare(args):
    import h5py

    out_root = Path(args.out_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    source = Path(args.hdf5).expanduser().resolve()
    source_hash = sha256_file(source)
    with h5py.File(source, "r") as handle:
        train = handle["train"]
        test = handle["test"]
        queries = np.ascontiguousarray(test[: args.queries], dtype=np.float32)
        for size in args.sizes:
            if size > train.shape[0]:
                raise ValueError(f"requested {size} rows but {source} has {train.shape[0]}")
            name = f"{args.name}-{size // 1000}k"
            directory = out_root / name
            directory.mkdir(parents=True, exist_ok=True)
            base = np.ascontiguousarray(train[:size], dtype=np.float32)
            started = time.perf_counter()
            gt = exact_top_k(base, queries, args.k)
            elapsed = time.perf_counter() - started
            np.save(directory / "base.npy", base)
            np.save(directory / "queries.npy", queries)
            np.save(directory / "gt.npy", gt)
            meta = {
                "name": name,
                "n": int(size),
                "dim": int(base.shape[1]),
                "k": args.k,
                "queries": int(len(queries)),
                "metric": "l2",
                "source": str(source),
                "source_url": args.source_url,
                "source_sha256": source_hash,
                "ground_truth": "exact float64 squared L2 on this slice, chunked over base",
                "ground_truth_seconds": round(elapsed, 3),
                "query_slice": f"test[:{args.queries}]",
            }
            with (directory / "meta.json").open("w", encoding="utf-8") as handle:
                json.dump(meta, handle, indent=2)
            print(
                f"[prepare] {name}: n={size} dim={base.shape[1]} "
                f"gt={gt.shape} in {elapsed:.1f}s -> {directory}"
            )


def cmd_worker(args):
    data_dir = Path(args.data_dir).expanduser().resolve()
    work_dir = Path(args.work_dir).expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    meta, base, queries, gt = load_dataset(data_dir, args.dataset)
    notes = []
    result = {
        "status": "ok",
        "system": args.system,
        "dataset": args.dataset,
        "n": meta["n"],
        "dim": meta["dim"],
        "k": meta["k"],
        "queries": meta["queries"],
        "sweep": list(args.sweep),
        "notes": notes,
        "versions": package_versions(),
    }
    backend = BACKENDS[args.system]
    started = time.perf_counter()
    payload = backend(base, queries, gt, args, meta, notes)
    result["wall_seconds"] = round(time.perf_counter() - started, 3)
    result.update(payload)
    result["peak_rss_mb"] = peak_rss_mb()
    result["db_mb"] = round(result["db_bytes"] / (1024 * 1024), 1)
    output = Path(args.out_json).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    summary = ", ".join(
        f"{c['name']}={c['value']} p50={c['stats']['p50_ms']}ms "
        f"recall={c['stats']['recall_at_k']}"
        for c in result["configs"]
    )
    print(f"[worker] {args.system}/{args.dataset}: {summary}", flush=True)


def run_one(args, dataset: str, system: str) -> dict:
    raw_dir = Path(args.raw_dir).expanduser().resolve() / dataset
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_json = raw_dir / f"{system}.json"
    log_path = raw_dir / f"{system}.log"
    if args.skip_existing and out_json.exists():
        print(f"[run] skip existing {system}/{dataset}")
        return json.loads(out_json.read_text(encoding="utf-8"))
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "worker",
        "--system",
        system,
        "--dataset",
        dataset,
        "--data-dir",
        str(Path(args.data_dir).expanduser().resolve()),
        "--work-dir",
        str(Path(args.work_dir).expanduser().resolve()),
        "--out-json",
        str(out_json),
        "--artifact",
        str(Path(args.artifact).expanduser().resolve()),
        "--sweep",
        ",".join(str(x) for x in args.sweep),
    ]
    if args.sqlite_vector_extension:
        command += ["--sqlite-vector-extension", args.sqlite_vector_extension]
    if args.duckdb_vss_extension:
        command += ["--duckdb-vss-extension", args.duckdb_vss_extension]
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    elapsed = time.perf_counter() - started
    if completed.returncode == 0 and out_json.exists():
        result = json.loads(out_json.read_text(encoding="utf-8"))
        result["worker_wall_seconds"] = round(elapsed, 3)
        print(
            f"[run] ok {system}/{dataset} in {elapsed:.1f}s "
            f"(RSS {result.get('peak_rss_mb')} MiB)"
        )
        return result
    tail = "\n".join(log_path.read_text(encoding="utf-8").splitlines()[-20:])
    failure = {
        "status": "failed",
        "system": system,
        "dataset": dataset,
        "returncode": completed.returncode,
        "worker_wall_seconds": round(elapsed, 3),
        "error": f"worker exit {completed.returncode}",
        "stderr_tail": tail,
    }
    out_json.write_text(json.dumps(failure, indent=2), encoding="utf-8")
    print(f"[run] FAILED {system}/{dataset}: exit {completed.returncode} (see {log_path})")
    print(tail)
    return failure


def cmd_run(args):
    artifact = Path(args.artifact).expanduser().resolve()
    if not artifact.is_file():
        raise FileNotFoundError(f"vectorlite artifact not found: {artifact}")
    raw_root = Path(args.raw_dir).expanduser().resolve()
    raw_root.mkdir(parents=True, exist_ok=True)
    env = collect_env(artifact)
    with (raw_root / "env.json").open("w", encoding="utf-8") as handle:
        json.dump(env, handle, indent=2)
    print(json.dumps(env, indent=2))

    datasets = [d for d in args.datasets.split(",") if d]
    systems = [s for s in args.systems.split(",") if s]
    results = []
    for dataset in datasets:
        for system in systems:
            results.append(run_one(args, dataset, system))
    combined = {"env": env, "sweep": list(args.sweep), "results": results}
    with (raw_root / "combined.json").open("w", encoding="utf-8") as handle:
        json.dump(combined, handle, indent=2)
    print(f"[run] wrote {raw_root / 'combined.json'}")


def fmt(value, digits=2):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def cmd_summarize(args):
    raw_root = Path(args.raw_dir).expanduser().resolve()
    datasets = [d for d in args.datasets.split(",") if d] if args.datasets else None
    results = []
    for path in sorted(raw_root.glob("*/*.json")):
        if path.name in {"combined.json", "env.json"}:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if "system" not in data or "dataset" not in data:
            continue
        if datasets and data["dataset"] not in datasets:
            continue
        results.append(data)

    lines = []
    failures = [r for r in results if r.get("status") != "ok"]
    by_dataset = {}
    for result in results:
        if result.get("status") != "ok":
            continue
        by_dataset.setdefault(result["dataset"], []).append(result)

    for dataset in sorted(by_dataset):
        rows = by_dataset[dataset]
        meta = rows[0]
        lines += [
            f"### {dataset} (n={meta['n']}, dim={meta['dim']}, "
            f"queries={meta['queries']}, k={meta['k']}, metric=L2)",
            "",
            "| System | Config | Ingest s | Build s | Total build s | p50 ms | p95 ms | p99 ms | QPS | Recall@10 | Peak RSS MiB | On-disk MiB |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        order = {name: index for index, name in enumerate(ALL_SYSTEMS)}
        for result in sorted(rows, key=lambda r: (order.get(r["system"], 99), r["system"])):
            for config in result["configs"]:
                stat = config["stats"]
                label = (
                    str(config["value"])
                    if config["name"] in {"scan", "index"}
                    else f"{config['name']}={config['value']}"
                )
                lines.append(
                    "| {system} | {label} | {ingest} | {build} | {total} | {p50} | {p95} | {p99} | "
                    "{qps} | {recall} | {rss} | {disk} |".format(
                        system=result["system"],
                        label=label,
                        ingest=fmt(result.get("ingest_seconds")),
                        build=fmt(result.get("build_seconds")),
                        total=fmt(
                            (result.get("ingest_seconds") or 0.0)
                            + (result.get("build_seconds") or 0.0)
                        ),
                        p50=fmt(stat["p50_ms"], 3),
                        p95=fmt(stat["p95_ms"], 3),
                        p99=fmt(stat["p99_ms"], 3),
                        qps=fmt(stat["qps"]),
                        recall=fmt(stat["recall_at_k"], 3),
                        rss=fmt(result.get("peak_rss_mb"), 1),
                        disk=fmt(result.get("db_mb"), 1),
                    )
                )
        lines.append("")
        for result in sorted(rows, key=lambda r: r["system"]):
            if result.get("notes"):
                joined = "; ".join(result["notes"])
                lines.append(f"- **{result['system']}**: {joined}")
        lines.append("")

    if failures:
        lines += ["### Failed or skipped runs", ""]
        for failure in failures:
            lines.append(
                f"- **{failure['system']} / {failure['dataset']}**: "
                f"{failure.get('error')} — `{failure.get('stderr_tail', '').splitlines()[-1] if failure.get('stderr_tail') else ''}`"
            )
        lines.append("")

    text = "\n".join(lines)
    print(text)
    if args.md_out:
        Path(args.md_out).expanduser().resolve().write_text(text, encoding="utf-8")
        print(f"[summarize] wrote {args.md_out}")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare", help="slice HDF5 corpus and compute exact ground truth")
    prepare.add_argument("--hdf5", required=True)
    prepare.add_argument("--out-dir", required=True)
    prepare.add_argument("--name", required=True, help="dataset prefix, e.g. sift")
    prepare.add_argument("--sizes", default="100000,500000")
    prepare.add_argument("--queries", type=int, default=200)
    prepare.add_argument("--k", type=int, default=10)
    prepare.add_argument("--source-url", default="")
    prepare.set_defaults(func=cmd_prepare)

    run = sub.add_parser("run", help="run workers for each dataset/system pair")
    run.add_argument("--datasets", required=True)
    run.add_argument("--systems", default=",".join(ALL_SYSTEMS))
    run.add_argument("--data-dir", required=True)
    run.add_argument("--work-dir", required=True)
    run.add_argument("--raw-dir", required=True)
    run.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    run.add_argument("--sqlite-vector-extension", default=os.environ.get("SQLITE_VECTOR_EXTENSION"))
    run.add_argument("--duckdb-vss-extension", default=os.environ.get("DUCKDB_VSS_EXTENSION"))
    run.add_argument("--sweep", default=",".join(str(x) for x in DEFAULT_SWEEP))
    run.add_argument("--skip-existing", action="store_true")
    run.set_defaults(func=cmd_run)

    worker = sub.add_parser("worker", help="run one backend in this process")
    worker.add_argument("--system", required=True, choices=sorted(BACKENDS))
    worker.add_argument("--dataset", required=True)
    worker.add_argument("--data-dir", required=True)
    worker.add_argument("--work-dir", required=True)
    worker.add_argument("--out-json", required=True)
    worker.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    worker.add_argument("--sqlite-vector-extension", default=os.environ.get("SQLITE_VECTOR_EXTENSION"))
    worker.add_argument("--duckdb-vss-extension", default=os.environ.get("DUCKDB_VSS_EXTENSION"))
    worker.add_argument("--sweep", default=",".join(str(x) for x in DEFAULT_SWEEP))
    worker.set_defaults(func=cmd_worker)

    summarize = sub.add_parser("summarize", help="render worker JSON as Markdown")
    summarize.add_argument("--raw-dir", required=True)
    summarize.add_argument("--datasets", default=None)
    summarize.add_argument("--md-out", default=None)
    summarize.set_defaults(func=cmd_summarize)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(args, "sizes") and isinstance(args.sizes, str):
        args.sizes = [int(x) for x in args.sizes.split(",") if x]
    if hasattr(args, "sweep") and isinstance(args.sweep, str):
        args.sweep = [int(x) for x in args.sweep.split(",") if x]
    if hasattr(args, "data_dir"):
        args.data_dir = Path(args.data_dir)
        args.work_dir = Path(args.work_dir)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
