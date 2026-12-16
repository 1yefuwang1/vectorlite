#!/usr/bin/env python3
"""Single-operation DiskANN build driver for memory/wall-clock measurement.

This is deliberately independent of benchmark/diskann_benchmark.py and
benchmark/real_corpus_benchmark.py. It only drives the public control/scalar SQL
surface and reads the resulting candidate rows for byte-identity evidence.

Two timing modes are provided:

* ``build`` is the original native-only timing mode. It times index_prepare,
  index_snapshot_step, index_claim_build and vectorlite_index_build; import is
  only performed for optional evidence and validate/publish are not called.
* ``e2e`` times the complete deferred-build pipeline through publication:
  index_prepare, index_snapshot_step, index_claim_build,
  vectorlite_index_build, index_import_step, index_validate_step and
  index_publish. It reports total wall/CPU seconds and a per-stage breakdown.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import sqlite3
import struct
import sys
import time

import numpy as np

TABLE = "t"
BUDGET = 2 * 1024 * 1024 * 1024


def quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def connect(path: Path, extension: Path) -> sqlite3.Connection:
    db = sqlite3.connect(str(path), isolation_level=None, timeout=60)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=OFF")
    db.execute("PRAGMA cache_size=-8192")
    db.execute("PRAGMA mmap_size=0")
    db.enable_load_extension(True)
    db.load_extension(str(extension))
    db.enable_load_extension(False)
    return db


def database_files(path: Path) -> tuple[Path, Path, Path]:
    """The SQLite database file and its two sidecars, as absolute real paths."""
    resolved = Path(os.path.realpath(path))
    return (
        resolved,
        Path(str(resolved) + "-wal"),
        Path(str(resolved) + "-shm"),
    )


def same_file(left: Path, right: Path) -> bool:
    """True when two paths name the same entry, or resolve to the same name."""
    if Path(os.path.realpath(left)) == Path(os.path.realpath(right)):
        return True
    try:
        return os.path.samefile(left, right)
    except OSError:
        return False


def aliases_database(target: Path, database: Path) -> bool:
    """True when target names the database or one of its sidecars, by name or inode."""
    for database_file in database_files(database):
        for target_file in database_files(target):
            if same_file(database_file, target_file):
                return True
    return False


def refuse_alias(source: Path, target: Path) -> None:
    """Refuse a copy target that aliases the source database or one of its sidecars."""
    if aliases_database(target, source):
        raise SystemExit(
            f"refusing to write {target}: it aliases the base database {source} "
            "or one of its sidecars; choose a different --run-db"
        )


def refuse_existing_database(path: Path, overwrite: bool) -> None:
    """Refuse to replace an existing database or sidecar without --overwrite."""
    existing = [candidate for candidate in database_files(path) if candidate.exists()]
    if existing and not overwrite:
        names = ", ".join(str(candidate) for candidate in existing)
        raise SystemExit(
            f"refusing to overwrite existing database {path} ({names}); "
            "pass --overwrite to replace it"
        )


def refuse_out_alias(out: str, *databases: Path) -> None:
    """Refuse an --out target that aliases a database or one of its sidecars."""
    target = Path(out)
    for database in databases:
        if aliases_database(target, database):
            raise SystemExit(
                f"refusing to write --out {out}: it aliases database {database}; "
                "choose a different --out"
            )


def write_output(args: argparse.Namespace, result: dict) -> None:
    """Write the --out JSON, re-checking aliasing immediately before the write."""
    if not args.out:
        return
    refuse_out_alias(args.out, Path(args.base_db), Path(args.run_db))
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")


def create(args: argparse.Namespace) -> None:
    path = Path(args.db)
    refuse_existing_database(path, args.overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    for suffix in ("-wal", "-shm"):
        Path(str(path) + suffix).unlink(missing_ok=True)
    base = np.load(Path(args.dataset) / "base.npy", mmap_mode="r")
    meta = json.loads((Path(args.dataset) / "meta.json").read_text())
    n, dim = base.shape
    if n != meta["n"] or dim != meta["dim"]:
        raise SystemExit(f"dataset shape {base.shape} disagrees with meta {meta}")
    db = connect(path, Path(args.extension))
    try:
        metric = args.metric
        db.execute(
            f"CREATE VIRTUAL TABLE {quote(TABLE)} USING vectorlite("
            f"e float32[{dim}] {metric}, diskann(degree={args.degree}, "
            f"build_list_size={args.build_list_size}, alpha={args.alpha}, "
            f"cache_bytes=67108864, quantization={args.quantization}))"
        )
        insert = f"INSERT INTO {quote(TABLE)}(rowid,e) VALUES(?,?)"
        started = time.monotonic()
        for start in range(0, n, args.chunk):
            end = min(n, start + args.chunk)
            raw = np.ascontiguousarray(base[start:end], dtype="<f4").tobytes()
            rows = [(start + i, raw[i * dim * 4:(i + 1) * dim * 4]) for i in range(end - start)]
            db.execute("BEGIN")
            db.executemany(insert, rows)
            db.execute("COMMIT")
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        print(json.dumps({"database": str(path), "rows": n, "dim": dim, "seconds": time.monotonic() - started}))
    finally:
        db.close()


def control(db: sqlite3.Connection, operation: str, options: dict | None = None) -> None:
    db.execute(
        f"INSERT INTO {quote(TABLE)}(operation,path) VALUES(?,?)",
        (operation, json.dumps({} if options is None else options)),
    )


def status(db: sqlite3.Connection) -> dict:
    return json.loads(db.execute("SELECT vectorlite_index_status('main',?)", (TABLE,)).fetchone()[0])


def copy_db(source: Path, target: Path, overwrite: bool = False) -> None:
    source = Path(os.path.realpath(source))
    target = Path(os.path.realpath(target))
    # Check aliasing before any unlink: target may be the source or its WAL/SHM.
    refuse_alias(source, target)
    refuse_existing_database(target, overwrite)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        raise SystemExit(f"base database does not exist: {source}")
    for suffix in ("", "-wal", "-shm"):
        Path(str(target) + suffix).unlink(missing_ok=True)
    shutil.copy2(source, target)


def diagnostics(db: sqlite3.Connection, database: Path) -> dict:
    status = {}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in {"VmHWM", "VmRSS"}:
                status[key] = value.strip()
    except OSError as error:
        status["error"] = str(error)
    page_size = db.execute("PRAGMA page_size").fetchone()[0]
    page_count = db.execute("PRAGMA page_count").fetchone()[0]
    cache_size = db.execute("PRAGMA cache_size").fetchone()[0]
    journal_mode = db.execute("PRAGMA journal_mode").fetchone()[0]
    wal_frames = db.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()[1]
    # ru_maxrss is bytes on macOS and KiB on Linux; keep the key truthful per host.
    maxrss_key = (
        "process_maxrss_bytes" if sys.platform == "darwin" else "process_maxrss_kib"
    )
    return {
        maxrss_key: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "proc_status": status,
        "sqlite": {
            "page_size": page_size,
            "page_count": page_count,
            "database_bytes": page_size * page_count,
            "file_bytes": database.stat().st_size if database.exists() else 0,
            "wal_bytes": Path(str(database) + "-wal").stat().st_size
            if Path(str(database) + "-wal").exists() else 0,
            "wal_frames": wal_frames,
            "cache_size": cache_size,
            "journal_mode": journal_mode,
        },
    }


def hash_columns(hasher: hashlib._Hash, values) -> None:
    for value in values:
        if value is None:
            hasher.update(b"\xff" * 8)
        elif isinstance(value, int):
            hasher.update(struct.pack("<q", value))
        elif isinstance(value, float):
            hasher.update(struct.pack("<d", value))
        else:
            raw = bytes(value)
            hasher.update(struct.pack("<Q", len(raw)))
            hasher.update(raw)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def required_steps(
    db: sqlite3.Connection,
    operation: str,
    phase: int,
    key: dict,
    token: dict | None,
    max_records: int,
    max_bytes: int,
    limit: int,
) -> int:
    """Drive a bounded maintenance step while the job remains in ``phase``."""
    options = {
        **key,
        **(token or {}),
        "max_records": max_records,
        "max_bytes": max_bytes,
    }
    steps = 0
    while True:
        current = status(db)["current_job"]
        if current is None or current["phase"] != phase:
            return steps
        if steps >= limit:
            raise RuntimeError(
                f"{operation} failed to leave phase {phase} within {limit} bounded steps"
            )
        control(db, operation, options)
        steps += 1


def e2e(args: argparse.Namespace) -> None:
    """Time the complete build pipeline from index_prepare through publication."""
    base = Path(args.base_db)
    run = Path(args.run_db)
    if args.out:
        refuse_out_alias(args.out, base, run)
    copy_started = time.monotonic()
    copy_db(base, run, args.overwrite)
    copy_seconds = time.monotonic() - copy_started
    db = connect(run, Path(args.extension))
    result: dict = {
        "dataset": args.name,
        "mode": "end_to_end",
        "extension": args.extension,
        "extension_sha256": sha256_file(Path(args.extension)),
        "base_db": str(base),
        "run_db": str(run),
        "journal_mode": "WAL",
        "cache_bytes": 67108864,
        "max_records": args.max_records,
        "max_bytes": args.max_bytes,
        "memory_budget_bytes": args.budget,
        "copy_db_seconds": copy_seconds,
    }
    try:
        cpu_start = resource.getrusage(resource.RUSAGE_SELF)
        pipeline_started = time.monotonic()

        prepare_started = time.monotonic()
        control(db, "index_prepare", {})
        prepare_seconds = time.monotonic() - prepare_started
        job = status(db)["current_job"]
        if job is None:
            raise RuntimeError("index_prepare did not create a job")
        key = {"job_id": job["job_id"], "fence": job["fence"]}
        limit = job["cutoff_entry_id"] + 4

        snapshot_started = time.monotonic()
        snapshot_steps = required_steps(
            db,
            "index_snapshot_step",
            0,
            key,
            None,
            args.max_records,
            args.max_bytes,
            limit,
        )
        snapshot_seconds = time.monotonic() - snapshot_started
        job = status(db)["current_job"]
        if job is None or job["phase"] != 1:
            raise RuntimeError(
                f"unexpected phase after snapshot: {None if job is None else job['phase']}"
            )

        claim_started = time.monotonic()
        control(db, "index_claim_build", key)
        claim_seconds = time.monotonic() - claim_started

        build_started = time.monotonic()
        candidate = json.loads(
            db.execute(
                "SELECT vectorlite_index_build('main',?,?)",
                (
                    TABLE,
                    json.dumps(
                        {
                            **key,
                            "memory_budget_bytes": args.budget,
                        }
                    ),
                ),
            ).fetchone()[0]
        )
        build_seconds = time.monotonic() - build_started
        token = {"candidate_token": candidate["candidate_token"]}

        import_started = time.monotonic()
        import_steps = required_steps(
            db,
            "index_import_step",
            2,
            key,
            token,
            args.max_records,
            args.max_bytes,
            limit,
        )
        import_seconds = time.monotonic() - import_started

        validate_started = time.monotonic()
        validate_steps = required_steps(
            db,
            "index_validate_step",
            3,
            key,
            token,
            args.max_records,
            args.max_bytes,
            limit,
        )
        validate_seconds = time.monotonic() - validate_started
        before_publish = status(db)["current_job"]
        if before_publish is None or before_publish["phase"] != 4:
            raise RuntimeError(
                "candidate validation did not reach publication phase: "
                f"{None if before_publish is None else before_publish['phase']}"
            )

        publish_started = time.monotonic()
        control(db, "index_publish", {**key, **token})
        publish_seconds = time.monotonic() - publish_started

        pipeline_wall = time.monotonic() - pipeline_started
        cpu_end = resource.getrusage(resource.RUSAGE_SELF)
        cpu_seconds = (
            (cpu_end.ru_utime - cpu_start.ru_utime)
            + (cpu_end.ru_stime - cpu_start.ru_stime)
        )

        stages = {
            "prepare_seconds": prepare_seconds,
            "snapshot_seconds": snapshot_seconds,
            "claim_seconds": claim_seconds,
            "build_seconds": build_seconds,
            "import_seconds": import_seconds,
            "validate_seconds": validate_seconds,
            "publish_seconds": publish_seconds,
        }
        final_status = status(db)
        if final_status["current_job"] is not None:
            raise RuntimeError("maintenance job is still active after index_publish")
        if final_status.get("published_generation") is None:
            raise RuntimeError("index_publish did not publish a generation")

        result.update(
            {
                "candidate": candidate,
                "generation": job["generation_id"],
                "published_generation": final_status["published_generation"],
                "eligible_count": final_status.get("eligible_count"),
                "wall_seconds": pipeline_wall,
                "cpu_seconds": cpu_seconds,
                "stage_sum_seconds": sum(stages.values()),
                "stages": stages,
                "step_counts": {
                    "snapshot_steps": snapshot_steps,
                    "import_steps": import_steps,
                    "validate_steps": validate_steps,
                },
                "stats": candidate.get("stats"),
                "diagnostics": diagnostics(db, run),
            }
        )
        print(json.dumps(result))
        write_output(args, result)
    finally:
        db.close()


def build(args: argparse.Namespace) -> None:
    base = Path(args.base_db)
    run = Path(args.run_db)
    if args.out:
        refuse_out_alias(args.out, base, run)
    copy_db(base, run, args.overwrite)
    db = connect(run, Path(args.extension))
    result: dict = {"dataset": args.name, "extension": args.extension}
    try:
        control(db, "index_prepare", {})
        job = status(db)["current_job"]
        while job["phase"] == 0:
            control(db, "index_snapshot_step", {"job_id": job["job_id"], "fence": job["fence"], "max_records": 256, "max_bytes": 64 * 1024 * 1024})
            job = status(db)["current_job"]
        if job["phase"] != 1:
            raise RuntimeError(f"unexpected phase after snapshot: {job['phase']}")
        control(db, "index_claim_build", {"job_id": job["job_id"], "fence": job["fence"]})
        cpu_start = resource.getrusage(resource.RUSAGE_SELF)
        started = time.monotonic()
        candidate = json.loads(db.execute(
            "SELECT vectorlite_index_build('main',?,?)",
            (TABLE, json.dumps({"job_id": job["job_id"], "fence": job["fence"], "memory_budget_bytes": args.budget})),
        ).fetchone()[0])
        wall = time.monotonic() - started
        cpu_end = resource.getrusage(resource.RUSAGE_SELF)
        result["candidate"] = candidate
        result["wall_seconds"] = wall
        result["cpu_seconds"] = (
            (cpu_end.ru_utime - cpu_start.ru_utime)
            + (cpu_end.ru_stime - cpu_start.ru_stime)
        )
        generation = job["generation_id"]
        if args.skip_evidence:
            result["stats"] = candidate.get("stats")
            result["diagnostics"] = diagnostics(db, run)
            print(json.dumps(result))
            write_output(args, result)
            return
        total_units = candidate["total_units"]
        while True:
            row = db.execute("SELECT import_cursor FROM t_diskann_jobs WHERE job_id=?", (job["job_id"],)).fetchone()
            if row[0] >= total_units:
                break
            control(db, "index_import_step", {"job_id": job["job_id"], "fence": job["fence"], "candidate_token": candidate["candidate_token"], "max_records": 256, "max_bytes": 64 * 1024 * 1024})
        graph = hashlib.sha256()
        offsets = hashlib.sha256()
        offsets.update(struct.pack("<Q", 0))
        count = 0
        total_edges = 0
        cursor = db.execute(
            "SELECT native_local_id,entry_id,public_rowid,state,neighbors,vector FROM t_diskann_graph_nodes WHERE generation_id=? ORDER BY native_local_id",
            (generation,),
        )
        while True:
            rows = cursor.fetchmany(1024)
            if not rows:
                break
            for local, entry, public, state, neighbors, vector in rows:
                hash_columns(graph, (local, entry, public, state, neighbors, vector))
                total_edges += len(neighbors) // 4
                offsets.update(struct.pack("<Q", total_edges))
                count += 1
        result["graph_count"] = count
        result["graph_sha256"] = graph.hexdigest()
        result["offsets_sha256"] = offsets.hexdigest()
        source = hashlib.sha256()
        for (ordinal,) in db.execute(
            "SELECT m.ordinal FROM t_diskann_graph_nodes g JOIN t_diskann_snapshot_map m ON m.entry_id=g.entry_id WHERE g.generation_id=? ORDER BY g.native_local_id",
            (generation,),
        ):
            source.update(struct.pack("<q", ordinal))
        result["source_ordinals_sha256"] = source.hexdigest()
        slabs = hashlib.sha256()
        slab_count = 0
        for slab_id, payload in db.execute(
            "SELECT slab_id,payload FROM t_diskann_generation_codes WHERE generation_id=? ORDER BY slab_id",
            (generation,),
        ):
            slabs.update(struct.pack("<q", slab_id))
            hash_columns(slabs, (payload,))
            slab_count += 1
        result["slab_count"] = slab_count
        result["slabs_sha256"] = slabs.hexdigest()
        result["generation"] = generation
        result["stats"] = candidate.get("stats")
        result["diagnostics"] = diagnostics(db, run)
        print(json.dumps(result))
        write_output(args, result)
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    create_p = sub.add_parser("create")
    create_p.add_argument("--dataset", required=True)
    create_p.add_argument("--db", required=True)
    create_p.add_argument("--extension", required=True)
    create_p.add_argument("--metric", default="l2")
    create_p.add_argument("--degree", type=int, default=32)
    create_p.add_argument("--build-list-size", type=int, default=100)
    create_p.add_argument("--alpha", type=float, default=1.2)
    create_p.add_argument("--quantization", default="auto")
    create_p.add_argument("--chunk", type=int, default=1024)
    create_p.add_argument(
        "--overwrite", action="store_true", help="replace an existing database"
    )
    create_p.set_defaults(func=create)
    build_p = sub.add_parser("build")
    build_p.add_argument("--name", required=True)
    build_p.add_argument("--base-db", required=True)
    build_p.add_argument("--run-db", required=True)
    build_p.add_argument("--extension", required=True)
    build_p.add_argument("--budget", type=int, default=BUDGET)
    build_p.add_argument("--out")
    build_p.add_argument("--skip-evidence", action="store_true")
    build_p.add_argument(
        "--overwrite", action="store_true", help="replace an existing run database"
    )
    build_p.set_defaults(func=build)
    e2e_p = sub.add_parser(
        "e2e",
        help="time the complete pipeline through import, validate and publish",
    )
    e2e_p.add_argument("--name", required=True)
    e2e_p.add_argument("--base-db", required=True)
    e2e_p.add_argument("--run-db", required=True)
    e2e_p.add_argument("--extension", required=True)
    e2e_p.add_argument("--budget", type=int, default=BUDGET)
    e2e_p.add_argument("--max-records", type=int, default=256)
    e2e_p.add_argument("--max-bytes", type=int, default=64 * 1024 * 1024)
    e2e_p.add_argument("--out")
    e2e_p.add_argument(
        "--overwrite", action="store_true", help="replace an existing run database"
    )
    e2e_p.set_defaults(func=e2e)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
