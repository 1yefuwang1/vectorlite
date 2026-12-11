#!/usr/bin/env python3
"""Paired A/B benchmark for the DiskANN query path (stdlib only).

Builds a synthetic fixture, then measures wall p50 for one extension artifact per
child process (a SQLite extension cannot be loaded twice at different versions)
and reports the median of per-pair medians with bitwise row parity.

    python3 ab_benchmark.py build   --db /tmp/f20k.db --n 20000 --dim 128 --extension ./vectorlite.dylib
    python3 ab_benchmark.py run     --db /tmp/f20k.db --extension ./vectorlite.dylib --cell unfiltered_L100
    python3 ab_benchmark.py compare --db /tmp/f20k.db --baseline ./old.dylib --candidate ./new.dylib \
                                    --cells unfiltered_L100,exact_rowid --pairs 5

Fixture layout and the maintenance campaign mirror doc/diskann.md; the vector and
query data are generated from a fixed seed so runs are reproducible without numpy.
"""
import argparse, json, os, random, sqlite3, statistics, struct, subprocess, sys, time

TABLE = "embeddings"
MAX_RECORDS = 256
BUDGET = 512 * 1024 * 1024
PHASE_CAPTURING, PHASE_IMPORT, PHASE_VALIDATING = 0, 2, 3
QUERIES = 64

CELLS = {
    "unfiltered_L100": "SELECT rowid, distance FROM {t} WHERE knn_search(embedding, knn_param(?, 10, ?))",
    "unfiltered_L64": "SELECT rowid, distance FROM {t} WHERE knn_search(embedding, knn_param(?, 10))",
    "exact_rowid": "SELECT rowid, distance FROM {t} WHERE knn_search(embedding, knn_param(?, 10)) AND rowid = 1",
    "exact_512": ("SELECT rowid, distance FROM {t} WHERE knn_search(embedding, knn_param(?, 10)) "
                  "AND rowid IN (" + ",".join(str(i) for i in range(1, 513)) + ")"),
    "small_in": ("SELECT rowid, distance FROM {t} WHERE knn_search(embedding, knn_param(?, 10)) "
                 "AND rowid IN (" + ",".join(str(i) for i in range(1, 11)) + ")"),
    "empty_route": "SELECT rowid, distance FROM {t} WHERE knn_search(embedding, knn_param(?, 10)) AND rowid = -1",
}
L100 = '{"search_list_size":100}'


def vec(seed, index, dim):
    rng = random.Random((seed << 20) + index)
    return struct.pack("<%df" % dim, *[rng.uniform(-1.0, 1.0) for _ in range(dim)])


def queries(dim):
    return [vec(99, i, dim) for i in range(QUERIES)]


def connect(db, dylib):
    c = sqlite3.connect(db, isolation_level=None)
    if not hasattr(c, "enable_load_extension"):
        sys.exit("this interpreter's sqlite3 module has no loadable-extension support; "
                 "use a Python built with --enable-loadable-sqlite-extensions")
    c.enable_load_extension(True)
    c.load_extension(dylib)
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA synchronous=FULL")
    c.execute("PRAGMA cache_size=-65536")
    c.execute("PRAGMA mmap_size=0")
    c.execute("PRAGMA temp_store=MEMORY")
    return c


def status(w):
    return json.loads(w.execute("SELECT vectorlite_index_status(?,?)", ("main", TABLE)).fetchone()[0])


def control(w, op, **opts):
    w.execute("INSERT INTO %s(operation, path) VALUES (?, ?)" % TABLE,
              (op, json.dumps(opts, separators=(",", ":"))))


def campaign(w):
    control(w, "index_prepare")
    cur = status(w)["current_job"]
    job, fence = cur["job_id"], cur["fence"]
    while status(w)["phase"] == PHASE_CAPTURING:
        control(w, "index_snapshot_step", job_id=job, fence=fence, max_records=MAX_RECORDS)
    control(w, "index_claim_build", job_id=job, fence=fence)
    cand = json.loads(w.execute(
        "SELECT vectorlite_index_build(?,?,?)",
        ("main", TABLE, json.dumps({"job_id": job, "fence": fence,
                                    "memory_budget_bytes": BUDGET}, separators=(",", ":"))),
    ).fetchone()[0])
    tok = cand["candidate_token"]
    while status(w)["phase"] == PHASE_IMPORT:
        control(w, "index_import_step", job_id=job, fence=fence, candidate_token=tok, max_records=MAX_RECORDS)
    while status(w)["phase"] == PHASE_VALIDATING:
        control(w, "index_validate_step", job_id=job, fence=fence, candidate_token=tok, max_records=MAX_RECORDS)
    control(w, "index_publish", job_id=job, fence=fence, candidate_token=tok)


def build(args):
    if os.path.exists(args.db):
        os.remove(args.db)
    w = connect(args.db, args.extension)
    w.execute("CREATE VIRTUAL TABLE %s USING vectorlite(embedding float32[%d] l2, "
              "diskann(degree=32, build_list_size=100, search_list_size=64, cache_bytes=67108864))"
              % (TABLE, args.dim))
    for i in range(args.n):
        w.execute("INSERT INTO %s(rowid, embedding) VALUES (?,?)" % TABLE, (i + 1, vec(1, i, args.dim)))
    campaign(w)
    w.close()
    print(json.dumps({"db": args.db, "n": args.n, "dim": args.dim}))


def params(cell, q):
    if cell == "unfiltered_L100":
        return (q, L100)
    return (q,)


def run(args):
    qs = queries(dim_of(args.db))
    c = connect(args.db, args.extension)
    sql = CELLS[args.cell].format(t=TABLE)
    for i in range(args.warm):
        c.execute(sql, params(args.cell, qs[i % len(qs)])).fetchall()
    times = []
    for i in range(args.rep):
        t0 = time.perf_counter()
        c.execute(sql, params(args.cell, qs[i % len(qs)])).fetchall()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    probes = []
    for i in range(3):
        rows = c.execute(sql, params(args.cell, qs[i])).fetchall()
        probes.append([[r[0], struct.pack("<f", float(r[1])).hex()] for r in rows])
    c.close()
    print(json.dumps({"cell": args.cell, "p50": statistics.median(times),
                      "p95": times[int(0.95 * len(times))], "rows": probes}))


def dim_of(db):
    c = sqlite3.connect(db)
    row = c.execute("SELECT sql FROM sqlite_master WHERE name=?", (TABLE,)).fetchone()
    c.close()
    import re
    m = re.search(r"float32\[(\d+)\]", row[0])
    return int(m.group(1)) if m else 128


def compare(args):
    results = {}
    for cell in args.cells.split(","):
        pairs = []
        for p in range(args.pairs):
            order = ("A", "B") if p % 2 == 0 else ("B", "A")
            got = {}
            for tag in order:
                dylib = args.baseline if tag == "A" else args.candidate
                cmd = [sys.executable, __file__, "run", "--db", args.db, "--extension", dylib,
                       "--cell", cell, "--warm", str(args.warm), "--rep", str(args.rep)]
                got[tag] = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
            pairs.append(got)
        a = statistics.median([p["A"]["p50"] for p in pairs])
        b = statistics.median([p["B"]["p50"] for p in pairs])
        results[cell] = {"baseline_p50_ms": round(a, 4), "candidate_p50_ms": round(b, 4),
                         "delta_pct": round(100.0 * (b - a) / a, 1),
                         "rows_identical": all(p["A"]["rows"] == p["B"]["rows"] for p in pairs),
                         "pairs": [[round(p["A"]["p50"], 4), round(p["B"]["p50"], 4)] for p in pairs]}
    print(json.dumps(results, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("build")
    b.add_argument("--db", required=True); b.add_argument("--n", type=int, required=True)
    b.add_argument("--dim", type=int, default=128); b.add_argument("--extension", required=True)
    b.set_defaults(func=build)
    r = sub.add_parser("run")
    r.add_argument("--db", required=True); r.add_argument("--extension", required=True)
    r.add_argument("--cell", required=True); r.add_argument("--warm", type=int, default=100)
    r.add_argument("--rep", type=int, default=300); r.set_defaults(func=run)
    c = sub.add_parser("compare")
    c.add_argument("--db", required=True); c.add_argument("--baseline", required=True)
    c.add_argument("--candidate", required=True); c.add_argument("--cells", required=True)
    c.add_argument("--pairs", type=int, default=5); c.add_argument("--warm", type=int, default=100)
    c.add_argument("--rep", type=int, default=300); c.set_defaults(func=compare)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
