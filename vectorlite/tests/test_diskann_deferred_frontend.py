"""T4 public frontend tests against an explicit or deployed extension.

No successful candidate is synthesized by editing shadows; labelled corruption
injection tests intentionally bypass unsupported shadow editing protections.
"""
import hashlib
import json
import os
import re
import sqlite3
import struct
import sys
from pathlib import Path

import pytest

BUDGET = 128 * 1024 * 1024


def artifact():
    """Explicit VECTORLITE_RUST_EXTENSION override, else the deployed extension."""
    override = os.environ.get("VECTORLITE_RUST_EXTENSION")
    if override:
        return Path(override).resolve()
    import vectorlite_py
    suffix = "dll" if sys.platform == "win32" else "dylib" if sys.platform == "darwin" else "so"
    return Path(vectorlite_py.vectorlite_path()).with_suffix(f".{suffix}")


def blob(values):
    return struct.pack(f"<{len(values)}f", *values)


def connect(path=":memory:", readonly=False):
    library = artifact()
    assert library.is_file(), library
    db = sqlite3.connect(f"file:{path}?mode=ro" if readonly else str(path),
                         isolation_level=None, uri=readonly)
    db.enable_load_extension(True)
    db.load_extension(str(library))
    return db


def qi(text):
    return '"' + text.replace('"', '""') + '"'


def create(db, name="v", schema="main", metric="l2"):
    db.execute(f"CREATE VIRTUAL TABLE {qi(schema)}.{qi(name)} USING vectorlite(embedding float32[2] {metric},diskann(degree=4,build_list_size=8))")


def status(db, schema="main", name="v"):
    return json.loads(db.execute("SELECT vectorlite_index_status(?,?)", (schema, name)).fetchone()[0])


def control(db, operation, opts=None, schema="main", name="v"):
    db.execute(f"INSERT INTO {qi(schema)}.{qi(name)}(operation,path) VALUES(?,?)",
               (operation, json.dumps({} if opts is None else opts)))


def current(db, schema="main", name="v"):
    return status(db, schema, name)["current_job"]


def jf(job):
    return {"job_id": job["job_id"], "fence": job["fence"]}


def prepared(db, population=6, schema="main", name="v", claim=True):
    for i in range(population):
        db.execute(f"INSERT INTO {qi(schema)}.{qi(name)}(rowid,embedding) VALUES(?,?)", (i, blob((i, 1))))
    control(db, "index_prepare", schema=schema, name=name)
    job = current(db, schema, name)
    for _ in range(100):
        if job["phase"] == 1:
            break
        control(db, "index_snapshot_step", {**jf(job), "max_records": 2}, schema, name)
        job = current(db, schema, name)
    assert job["phase"] == 1
    if claim:
        control(db, "index_claim_build", jf(job), schema, name)
        job = current(db, schema, name)
    return job


def build(db, job, schema="main", name="v", **changes):
    opts = {**jf(job), "memory_budget_bytes": BUDGET, **changes}
    return json.loads(db.execute("SELECT vectorlite_index_build(?,?,?)", (schema, name, json.dumps(opts))).fetchone()[0])


def published(db, job, candidate, schema="main", name="v"):
    for operation, phase in [("index_import_step", 2), ("index_validate_step", 3)]:
        for _ in range(100):
            j = current(db, schema, name)
            if j["phase"] != phase:
                break
            control(db, operation, {**jf(j), "candidate_token": candidate["candidate_token"], "max_records": 1}, schema, name)
        else:
            pytest.fail("bounded control failed to progress")
    assert current(db, schema, name)["phase"] == 4
    control(db, "index_publish", {**jf(job), "candidate_token": candidate["candidate_token"]}, schema, name)
    assert current(db, schema, name) is None


@pytest.fixture
def db():
    connection = connect()
    create(connection)
    yield connection
    connection.close()


@pytest.mark.parametrize("population", [0, 1, 6])
@pytest.mark.parametrize("metric", ["l2", "cosine"])
def test_actual_native_full_pipeline_and_ready_replay(population, metric):
    db = connect()
    try:
        create(db, metric=metric)
        job = prepared(db, population)
        assert status(db)["pending_count"] == population
        candidate = build(db, job)
        assert candidate == build(db, job)
        assert re.fullmatch(r"cand:[A-Za-z0-9._-]+", candidate["candidate_token"])
        assert candidate["population"] == population
        assert candidate["root"] == (population if population else None)
        assert all(re.fullmatch(r"[0-9a-f]{64}", candidate[k]) for k in ["input_hash", "config_hash", "candidate_hash"])
        published(db, job, candidate)
        s = status(db)
        assert s["format"] == 7
        assert (s["canonical_count"], s["eligible_count"], s["pending_count"], s["published_count"]) == (population, population, 0, population)
        rows = db.execute("SELECT rowid,embedding FROM v WHERE knn_search(embedding,knn_param(?,20))", (blob((0, 1)),)).fetchall()
        assert {r[0] for r in rows} == set(range(population))
        if population:
            db.execute("UPDATE v SET embedding=? WHERE rowid=0", (blob((5, 5)),))
            assert status(db)["pending_count"] == 1
            assert struct.unpack("<2f", db.execute("SELECT embedding FROM v WHERE rowid=0").fetchone()[0]) == pytest.approx((5, 5) if metric == "l2" else (2 ** -.5, 2 ** -.5))
            assert 0 not in {r[0] for r in db.execute("SELECT rowid FROM v WHERE knn_search(embedding,knn_param(?,20))", (blob((5, 5)),))}
    finally:
        db.close()


@pytest.mark.parametrize("schema,name", [("main", "self"), ("temp", "Blob"), ("main", "Node"), ("main", 'a"b')])
def test_exact_names_and_runtime_leases(schema, name):
    db = connect()
    try:
        create(db, name, schema)
        job = prepared(db, 1, schema, name)
        candidate = build(db, job, schema, name)
        published(db, job, candidate, schema, name)
        assert status(db, schema, name)["eligible_count"] == 1
    finally:
        db.close()


@pytest.mark.parametrize("schema,name", [(None, "v"), (1, "v"), (b"main", "v"), ("main", None), ("main", b"v"), ("", "v"), ("main", ""), ("no_such_schema", "v"), ("main", "missing"), ("main", "v; DROP TABLE v"), ("main", "v\x00"), ("x" * 1025, "v")])
def test_strict_target_argument_types_and_names(db, schema, name):
    with pytest.raises(sqlite3.Error):
        status(db, schema, name)
    assert status(db)["canonical_count"] == 0


@pytest.mark.parametrize("ddl,name", [("CREATE TABLE plain(x)", "plain"), ("CREATE VIEW view_v AS SELECT 'USING vectorlite'", "view_v"), ("CREATE VIRTUAL TABLE other USING fts5(x)", "other"), ("CREATE VIRTUAL TABLE h USING vectorlite(embedding float32[2],hnsw(max_elements=8))", "h")])
def test_other_table_view_module_and_hnsw_never_authorize(db, ddl, name):
    db.execute(ddl)
    with pytest.raises(sqlite3.Error):
        status(db, "main", name)
    with pytest.raises(sqlite3.Error):
        db.execute("SELECT vectorlite_index_build('main',?,?)", (name, json.dumps({"job_id": 1, "fence": 1, "memory_budget_bytes": BUDGET}))).fetchone()


@pytest.mark.parametrize("path", [None, 1, b"{}", "[]", "null", '{"unknown":1}', '{"workers":1}', '{"owner_nonce":"fake"}', '{"x":1,"x":2}', " " * 4097])
def test_prepare_strict_json_unknown_keys_and_bytes(db, path):
    with pytest.raises(sqlite3.Error):
        db.execute("INSERT INTO v(operation,path) VALUES('index_prepare',?)", (path,))
    assert current(db) is None


@pytest.mark.parametrize("options", [{}, {"job_id": True, "fence": 1}, {"job_id": 1.0, "fence": 1}, {"job_id": "1", "fence": 1}, {"job_id": 1, "fence": False}, {"job_id": 1, "fence": 0}, {"job_id": 9223372036854775808, "fence": 1}, {"job_id": 1, "fence": 1, "max_records": 0}, {"job_id": 1, "fence": 1, "max_records": 257}, {"job_id": 1, "fence": 1, "max_records": True}, {"job_id": 1, "fence": 1, "max_bytes": 0}, {"job_id": 1, "fence": 1, "max_bytes": 1 << 40}])
def test_snapshot_strict_typed_fence_limits(db, options):
    prepared(db, 1, claim=False)
    with pytest.raises(sqlite3.Error):
        control(db, "index_snapshot_step", options)


@pytest.mark.parametrize("patch", [{"workers": 2}, {"workers": True}, {"memory_budget_bytes": 0}, {"memory_budget_bytes": 1}, {"memory_budget_bytes": True}, {"memory_budget_bytes": 1.0}, {"extra": 1}, {"fence": 999}, {"job_id": 999}])
def test_build_strict_options_and_admission_no_sql_mutation(db, patch):
    job = prepared(db, 1)
    before = current(db)
    with pytest.raises(sqlite3.Error):
        build(db, job, **patch)
    assert current(db) == before
    assert build(db, job)["population"] == 1


@pytest.mark.parametrize("operation", ["index_import_step", "index_validate_step", "index_publish"])
@pytest.mark.parametrize("token", [None, 42, "cand:unknown", "not-a-token"])
def test_foreign_candidate_tokens_and_missing_ram_fail_closed(db, operation, token):
    job = prepared(db, 1)
    build(db, job)
    before = current(db)
    with pytest.raises(sqlite3.Error):
        control(db, operation, {**jf(job), "candidate_token": token})
    assert current(db) == before


@pytest.mark.parametrize("kind", ["begin", "savepoint", "constant_cursor", "table_cursor", "outer_from"])
def test_native_build_rejects_transaction_cursor_and_outer_from(db, kind):
    job = prepared(db, 6)
    cursor = None
    try:
        if kind == "begin":
            db.execute("BEGIN")
        elif kind == "savepoint":
            db.execute("SAVEPOINT x")
        elif kind == "constant_cursor":
            cursor = db.execute("SELECT 1 UNION ALL SELECT 2")
            cursor.fetchone()
        elif kind == "table_cursor":
            cursor = db.execute("SELECT embedding FROM v WHERE rowid IN (0,1,2)")
            cursor.fetchone()
        with pytest.raises(sqlite3.Error):
            if kind == "outer_from":
                db.execute("SELECT vectorlite_index_build('main','v',?) FROM v_diskann_current", (json.dumps({**jf(job), "memory_budget_bytes": BUDGET}),)).fetchall()
            else:
                build(db, job)
    finally:
        if cursor:
            cursor.close()
        if db.in_transaction:
            db.execute("ROLLBACK")
    assert build(db, job)["population"] == 6


SHADOW_SUFFIXES = (
    "meta",
    "entries",
    "current",
    "generations",
    "graph_nodes",
    "generation_codes",
    "generation_retired",
    "jobs",
    "snapshot_map",
    "txn",
)


def test_status_reports_format7_and_registers_ten_shadow_names(db):
    """Format 7: the status JSON reports format 7 and all ten shadows exist.

    The status document is the public format signal (Format-7 readers must never
    depend on a guessed format), and the tenth shadow layout
    (v_diskann_generation_codes) is registered with the other nine so create,
    rename, drop and status enumerate the same fixed set.
    """
    assert status(db)["format"] == 7
    names = {row[0] for row in db.execute("SELECT name FROM main.sqlite_schema WHERE type='table'")}
    expected = {"v"} | {"v_diskann_" + suffix for suffix in SHADOW_SUFFIXES}
    assert expected <= names, expected - names
    job = prepared(db, 1)
    candidate = build(db, job)
    published(db, job, candidate)
    assert status(db)["format"] == 7
    names = {row[0] for row in db.execute("SELECT name FROM main.sqlite_schema WHERE type='table'")}
    assert expected <= names, expected - names


def test_status_readonly_bounded_and_no_recovery(tmp_path):
    path = tmp_path / "status.db"
    db = connect(path)
    create(db)
    prepared(db, 6)
    before = db.total_changes
    statements = []
    db.set_trace_callback(statements.append)
    for _ in range(3):
        assert status(db)["pending_count"] == 6
    db.set_trace_callback(None)
    assert db.total_changes == before
    population_reads = [sql for sql in statements if re.search(r"\bFROM\s+[^;]*diskann_(entries|snapshot_map|graph_nodes)", sql, re.IGNORECASE)]
    assert not population_reads, population_reads
    assert not any("SELECT * FROM" in sql for sql in statements)
    db.close()
    db = connect(path, readonly=True)
    try:
        assert status(db)["pending_count"] == 6
        with pytest.raises(sqlite3.Error):
            control(db, "index_prepare")
    finally:
        db.close()


def test_import_publish_rollback_replays_fresh_sql_progress(db):
    job = prepared(db, 6)
    candidate = build(db, job)
    opts = {**jf(job), "candidate_token": candidate["candidate_token"], "max_records": 2}
    db.execute("BEGIN")
    db.execute("SAVEPOINT chunk")
    control(db, "index_import_step", opts)
    assert current(db)["import_cursor"] == 2
    db.execute("ROLLBACK TO chunk")
    db.execute("RELEASE chunk")
    db.execute("COMMIT")
    assert current(db)["import_cursor"] == 0
    # Publication keeps candidate RAM until explicit cleanup, so rollback can retry.
    for op, phase in [("index_import_step", 2), ("index_validate_step", 3)]:
        while current(db)["phase"] == phase:
            control(db, op, opts)
    db.execute("BEGIN")
    control(db, "index_publish", {**jf(job), "candidate_token": candidate["candidate_token"]})
    assert status(db)["eligible_count"] == 6
    db.execute("ROLLBACK")
    assert current(db)["phase"] == 4
    control(db, "index_publish", {**jf(job), "candidate_token": candidate["candidate_token"]})
    assert status(db)["eligible_count"] == 6


def test_connection_close_lost_ram_requires_new_fenced_attempt(tmp_path):
    path = tmp_path / "lost.db"
    db = connect(path)
    create(db)
    old = prepared(db, 1)
    old_candidate = build(db, old)
    db.close()
    db = connect(path)
    try:
        assert current(db)["fence"] == old["fence"]
        with pytest.raises(sqlite3.Error):
            build(db, old)
        with pytest.raises(sqlite3.Error):
            control(db, "index_import_step", {**jf(old), "candidate_token": old_candidate["candidate_token"]})
        with pytest.raises(sqlite3.Error):
            control(db, "index_restart", jf(old))
        control(db, "index_restart", {**jf(old), "force": True})
        new = current(db)
        assert new["job_id"] > old["job_id"] and new["fence"] > old["fence"]
        while new["phase"] == 0:
            control(db, "index_snapshot_step", jf(new))
            new = current(db)
        control(db, "index_claim_build", jf(new))
        published(db, new, build(db, new))
    finally:
        db.close()


def test_same_connection_backup_copy_attach_and_detach_invalidation(tmp_path):
    path = tmp_path / "copy.db"
    db = connect()
    try:
        create(db)
        job = prepared(db, 1)
        candidate = build(db, job)
        copy = sqlite3.connect(path)
        db.backup(copy)
        copy.close()
        db.execute("ATTACH ? AS aux", (str(path),))
        assert status(db, "aux")["index_uuid"] == status(db)["index_uuid"]
        with pytest.raises(sqlite3.Error):
            control(db, "index_import_step", {**jf(job), "candidate_token": candidate["candidate_token"]}, "aux")
        db.execute("DETACH aux")
        db.execute("ATTACH ? AS aux", (str(path),))
        with pytest.raises(sqlite3.Error):
            control(db, "index_import_step", {**jf(job), "candidate_token": candidate["candidate_token"]}, "aux")
    finally:
        db.close()


def test_cancel_restart_rollback_ram_loss_is_explicit_and_recoverable(db):
    job = prepared(db, 1)
    candidate = build(db, job)
    db.execute("BEGIN")
    control(db, "index_cancel", jf(job))
    db.execute("ROLLBACK")
    assert current(db)["fence"] == job["fence"]
    with pytest.raises(sqlite3.Error, match="rebuild-needed"):
        control(db, "index_import_step", {**jf(job), "candidate_token": candidate["candidate_token"]})
    control(db, "index_restart", jf(job))
    assert current(db)["fence"] > job["fence"]


def test_rename_drop_recreate_invalidate_identity(db):
    job = prepared(db, 1)
    candidate = build(db, job)
    control(db, "index_cancel", jf(job))
    old_uuid = status(db)["index_uuid"]
    db.execute("ALTER TABLE v RENAME TO renamed")
    assert status(db, name="renamed")["index_uuid"] == old_uuid
    with pytest.raises(sqlite3.Error):
        control(db, "index_import_step", {**jf(job), "candidate_token": candidate["candidate_token"]}, name="renamed")
    db.execute("DROP TABLE renamed")
    create(db)
    assert status(db)["index_uuid"] != old_uuid
    with pytest.raises(sqlite3.Error):
        control(db, "index_import_step", {**jf(job), "candidate_token": candidate["candidate_token"]})


def test_consolidate_requests_same_prepare_protocol(db):
    db.execute("INSERT INTO v(operation) VALUES('consolidate')")
    assert current(db)["phase"] == 0
    assert db.execute("SELECT count(*) FROM v_diskann_graph_nodes").fetchone()[0] == 0


def test_canonical_whole_statement_rollback_and_integer_batch_rejection(db):
    with pytest.raises(sqlite3.Error):
        db.execute("INSERT INTO v(rowid,embedding) VALUES(1,?),(1,?)", (blob((1,2)), blob((3,4))))
    assert status(db)["canonical_count"] == 0
    with pytest.raises(sqlite3.Error):
        db.execute("INSERT INTO v(operation,embedding) VALUES('insert_batch',12345)")
    assert status(db)["canonical_count"] == 0


def test_directonly_nondeterministic_scalar_registration(db):
    rows = db.execute("PRAGMA function_list").fetchall()
    for name, argc in [("vectorlite_index_status", 2), ("vectorlite_index_build", 3)]:
        row = next(r for r in rows if r[0] == name)
        assert row[4] == argc and row[5] & 0x80000 and not row[5] & 0x800
    db.execute("CREATE VIEW bad AS SELECT vectorlite_index_status('main','v')")
    with pytest.raises(sqlite3.Error, match="unsafe use"):
        db.execute("SELECT * FROM bad").fetchall()


@pytest.mark.parametrize("operation", [123, b"index_prepare", "index_undefined", "INDEX_PREPARE", "index_build"])
def test_control_module_operation_types_and_names(db, operation):
    with pytest.raises(sqlite3.Error):
        db.execute("INSERT INTO v(operation,path) VALUES(?,?)", (operation, "{}"))
    assert current(db) is None


def test_build_requires_committed_same_session_claim(db):
    job = prepared(db, 1, claim=False)
    with pytest.raises(sqlite3.Error):
        build(db, job)
    with pytest.raises(sqlite3.Error):
        control(db, "index_claim_build", {**jf(job), "fence": job["fence"] + 1})
    assert current(db)["owner_nonce"] is None
    control(db, "index_claim_build", jf(job))
    assert re.fullmatch(r"[0-9a-f]{32}", current(db)["owner_nonce"])
    assert build(db, job)["population"] == 1


def test_multirow_control_whole_statement_rollback(db):
    before = status(db)
    with pytest.raises(sqlite3.Error):
        db.execute("INSERT INTO v(operation,path) VALUES('index_prepare','{}'),('index_prepare','{}')")
    assert status(db) == before
    assert db.execute("SELECT count(*) FROM v_diskann_jobs").fetchone()[0] == 0


@pytest.mark.parametrize("operation", ["index_import_step", "index_validate_step", "index_publish"])
def test_stale_fence_never_advances_candidate(db, operation):
    job = prepared(db, 1)
    candidate = build(db, job)
    before = current(db)
    with pytest.raises(sqlite3.Error):
        control(db, operation, {**jf(job), "fence": job["fence"] + 1, "candidate_token": candidate["candidate_token"]})
    assert current(db) == before


def test_source_digest_corruption_is_readonly_error_not_recovery(db):
    job = prepared(db, 1)
    # Unsupported direct shadow edit is explicit corruption injection.
    db.execute("UPDATE v_diskann_jobs SET source_hash=zeroblob(32)")
    before = db.total_changes
    with pytest.raises(sqlite3.Error):
        build(db, job)
    assert db.total_changes == before
    assert db.execute("SELECT import_cursor FROM v_diskann_jobs").fetchone()[0] == 0


def test_native_build_reentry_rejected_before_nested_constructor(db):
    job = prepared(db, 6)
    errors = []
    def recurse():
        db.set_progress_handler(None, 0)
        try:
            build(db, job)
        except sqlite3.Error as error:
            errors.append(str(error))
        return 0
    db.set_progress_handler(recurse, 50)
    try:
        candidate = build(db, job)
    finally:
        db.set_progress_handler(None, 0)
    assert len(errors) == 1 and "recursive DiskANN build" in errors[0]
    assert candidate["stats"]["coordinator_joined"]
    assert candidate["stats"]["native_alive_tasks_at_teardown"] == 0
    assert candidate == build(db, job)


def test_attach_target_detach_reattach_invalidates_old_source_binding(db):
    db.execute("ATTACH ':memory:' AS aux")
    create(db, schema="aux")
    job = prepared(db, 1, "aux")
    candidate = build(db, job, "aux")
    db.execute("DETACH aux")
    db.execute("ATTACH ':memory:' AS aux")
    create(db, schema="aux")
    new = prepared(db, 1, "aux")
    with pytest.raises(sqlite3.Error):
        control(db, "index_import_step", {**jf(new), "candidate_token": candidate["candidate_token"]}, "aux")
    published(db, new, build(db, new, "aux"), "aux")


@pytest.mark.parametrize("name,argc", [("vector_distance",3),("vector_from_json",1),("vector_to_json",1),("knn_search",2),("knn_param",-1),("vectorlite_info",0),("vectorlite_atomic_write",2),("vectorlite_index_status",2),("vectorlite_index_build",3)])
def test_loader_custom_function_collision_preserves_host_callback(name, argc):
    connection = sqlite3.connect(":memory:", isolation_level=None)
    calls = []
    def host(*args):
        calls.append(args)
        return "host-owned"
    connection.create_function(name, argc, host)
    connection.enable_load_extension(True)
    try:
        with pytest.raises(sqlite3.Error, match="already registered"):
            connection.load_extension(str(artifact()))
        assert calls == [], "preflight executed an untrusted host scalar"
        args = ",".join(["NULL"] * (2 if argc < 0 else argc))
        assert connection.execute(f"SELECT {name}({args})").fetchone() == ("host-owned",)
        assert len(calls) == 1
        assert connection.execute("SELECT count(*) FROM sqlite_schema").fetchone() == (0,)
    finally:
        connection.close()


def test_repeated_loader_rejection_preserves_hnsw_diskann_and_ready_candidate(db):
    db.execute("CREATE VIRTUAL TABLE h USING vectorlite(embedding float32[2],hnsw(max_elements=8))")
    db.execute("INSERT INTO h(rowid,embedding) VALUES(7,?)", (blob((1,2)),))
    job = prepared(db, 1)
    candidate = build(db, job)
    before = status(db)
    with pytest.raises(sqlite3.Error, match="already registered"):
        db.load_extension(str(artifact()))
    assert status(db) == before and build(db, job) == candidate
    assert db.execute("SELECT rowid FROM h WHERE knn_search(embedding,knn_param(?,1))", (blob((1,2)),)).fetchall() == [(7,)]
    published(db, job, candidate)


def test_build_required_keys_and_duplicate_args(db):
    job = prepared(db, 1)
    for text in ["{}", json.dumps(jf(job)), '{"job_id":1,"fence":1,"memory_budget_bytes":134217728,"fence":1}']:
        with pytest.raises(sqlite3.Error):
            db.execute("SELECT vectorlite_index_build('main','v',?)", (text,)).fetchone()
    assert build(db, job)["population"] == 1


# --- T5: per-maintenance tunable build parameters -------------------------
#
# Every case below drives the public control/scalar SQL only. Direct shadow
# writes are corruption/import-protocol fault injection and are labelled as
# such where they appear.

DIGEST_PREFIX = b"vectorlite/native-oneshot/0.60.0/config/v2"
DIGEST_SUFFIX = b"saturate=true/slack=1.3/occlusion=750/backedges=R/frozen=1/prefetch=default"
FLAT_PARAMETERS = ("degree", "build_list_size", "alpha", "quantization")
# The cheap declaration every control-surface case starts from: degree 4 keeps
# the adjacency tiny and max_visits stays at the 65,536 default.
LEGACY_OPTIONS = "degree=4,build_list_size=8"


def build_config_digest(dimension, metric, degree, build_list_size, alpha, quantization):
    """Mirrors BuildConfig::digest() in vectorlite/src/diskann_build.rs."""
    alpha_bits = struct.unpack("<I", struct.pack("<f", alpha))[0]
    return hashlib.sha256(
        b"".join(
            (
                DIGEST_PREFIX,
                struct.pack("<Q", dimension),
                struct.pack("<B", 1 if metric == "cosine" else 0),
                b"quantization=" + quantization.encode(),
                struct.pack("<Q", degree),
                struct.pack("<Q", build_list_size),
                struct.pack("<I", alpha_bits),
                struct.pack("<Q", 42),
                struct.pack("<Q", 1),
                DIGEST_SUFFIX,
            )
        )
    ).digest()


def decimal_f32(text):
    """The float32 a plain decimal token yields (exact off the f32 midpoints)."""
    return struct.unpack("<f", struct.pack("<f", float(text)))[0]


def alpha_bits(value):
    """The exact IEEE-754 bits a reported alpha float encodes."""
    return struct.unpack("<I", struct.pack("<f", value))[0]


def declaration(dim=2, metric="l2", options=LEGACY_OPTIONS, name="v", schema="main"):
    return (
        f"CREATE VIRTUAL TABLE {qi(schema)}.{qi(name)} USING "
        f"vectorlite(embedding float32[{dim}] {metric},diskann({options}))"
    )


def connect_options(options=LEGACY_OPTIONS, dim=2, metric="l2", rows=0, path=":memory:"):
    """One declared table with an explicit option string and optional rows."""
    db = connect(path)
    db.execute(declaration(dim, metric, options))
    for rowid in range(rows):
        db.execute(
            "INSERT INTO v(rowid,embedding) VALUES(?,?)",
            (rowid, blob([float(rowid)] * dim)),
        )
    return db


def control_raw(db, operation, text, schema="main", name="v"):
    """Binds the exact JSON TEXT a caller supplied, never a re-serialized one."""
    db.execute(
        f"INSERT INTO {qi(schema)}.{qi(name)}(operation,path) VALUES(?,?)",
        (operation, text),
    )


def shadow_state(db, name="v", schema="main"):
    """Every durable shadow row, so a rejection can prove ZERO SQL mutation."""
    return tuple(
        tuple(
            db.execute(
                f"SELECT * FROM {qi(schema)}.{qi(f'{name}_diskann_{suffix}')} ORDER BY 1,2"
            )
        )
        for suffix in SHADOW_SUFFIXES
    )


def flat(job):
    """The four flat build parameters index_status reports on current_job."""
    return tuple(job[key] for key in FLAT_PARAMETERS)


def publish_steps(db, job, candidate, schema="main", name="v", max_bytes=4096):
    """Drives import/validation with a byte budget the tight fixtures can admit."""
    for operation, phase in (("index_import_step", 2), ("index_validate_step", 3)):
        for _ in range(400):
            current_job = current(db, schema, name)
            if current_job["phase"] != phase:
                break
            control(
                db,
                operation,
                {
                    **jf(job),
                    "candidate_token": candidate["candidate_token"],
                    "max_records": 1,
                    "max_bytes": max_bytes,
                },
                schema,
                name,
            )
        else:
            pytest.fail("bounded control failed to progress")
    assert current(db, schema, name)["phase"] == 4
    control(
        db,
        "index_publish",
        {**jf(job), "candidate_token": candidate["candidate_token"]},
        schema,
        name,
    )
    assert current(db, schema, name) is None


def run_lifecycle(db, overrides=None, schema="main", name="v"):
    """Publishes one generation through the public fenced job protocol."""
    control(db, "index_prepare", {} if overrides is None else overrides, schema, name)
    job = current(db, schema, name)
    for _ in range(200):
        if job["phase"] == 1:
            break
        control(
            db,
            "index_snapshot_step",
            {**jf(job), "max_records": 256, "max_bytes": 4096},
            schema,
            name,
        )
        job = current(db, schema, name)
    else:
        pytest.fail("snapshot capture did not finish")
    assert job["phase"] == 1
    control(db, "index_claim_build", jf(job), schema, name)
    publish_steps(db, job, build(db, job, schema, name), schema, name)
    return job


def knn_rows(db, k=10, dim=2, project=False, vector=None, schema="main", name="v"):
    columns = "rowid,embedding,distance" if project else "rowid,distance"
    return db.execute(
        f"SELECT {columns} FROM {qi(schema)}.{qi(name)} "
        "WHERE knn_search(embedding,knn_param(?,?))",
        (blob((vector or [0.0] * dim)), k),
    ).fetchall()


# (raw JSON member list) so a lexeme is bound exactly as the caller wrote it.
INVALID_OVERRIDE_BODIES = [
    pytest.param('"degree":0', id="degree-0"),
    pytest.param('"degree":1', id="degree-1"),
    pytest.param('"degree":10001', id="degree-10001"),
    pytest.param('"degree":-4', id="degree-negative"),
    pytest.param('"degree":32.0', id="degree-fraction"),
    pytest.param('"degree":true', id="degree-bool"),
    pytest.param('"degree":"32"', id="degree-string"),
    pytest.param('"degree":null', id="degree-null"),
    pytest.param('"build_list_size":0', id="bls-0"),
    pytest.param('"build_list_size":65537', id="bls-above-max-visits"),
    pytest.param('"build_list_size":64.5', id="bls-fraction"),
    pytest.param('"build_list_size":false', id="bls-bool"),
    pytest.param('"build_list_size":"64"', id="bls-string"),
    pytest.param('"build_list_size":null', id="bls-null"),
    pytest.param('"alpha":0.99999', id="alpha-below-one"),
    pytest.param('"alpha":0', id="alpha-zero"),
    pytest.param('"alpha":-1.2', id="alpha-negative"),
    pytest.param('"alpha":1e40', id="alpha-infinity"),
    pytest.param('"alpha":true', id="alpha-bool"),
    pytest.param('"alpha":"1.2"', id="alpha-string"),
    pytest.param('"alpha":null', id="alpha-null"),
    pytest.param('"quantization":"SQ8"', id="quantization-uppercase"),
    pytest.param('"quantization":"invalid"', id="quantization-invalid"),
    pytest.param('"quantization":""', id="quantization-empty"),
    pytest.param('"quantization":0', id="quantization-number"),
    pytest.param('"quantization":true', id="quantization-bool"),
    pytest.param('"quantization":null', id="quantization-null"),
    pytest.param('"degree":8,"degree":16', id="duplicate-degree"),
    pytest.param('"alpha":1.2,"alpha":1.3', id="duplicate-alpha"),
    pytest.param('"search_list_size":10', id="unknown-search-list"),
    pytest.param('"redis":1', id="unknown-redis"),
]


@pytest.mark.parametrize("operation", ["index_prepare", "consolidate", "index_restart"])
@pytest.mark.parametrize("body", INVALID_OVERRIDE_BODIES)
def test_invalid_build_overrides_never_mutate_sql(operation, body):
    """T5.2: every invalid override fails closed before any SQL mutation.

    The same payload list is rejected on all three job-allocating operations.
    index_restart needs a live job, so its payload carries that job's real
    id/fence and the bad member is appended: the rejection must still be the
    build parameter and not a fence mismatch.
    """
    db = connect_options(LEGACY_OPTIONS)
    try:
        job = None
        if operation == "index_restart":
            control(db, "index_prepare", {})
            job = current(db)
            assert job["phase"] == 0 and job["owner_nonce"] is None
        before = shadow_state(db)
        text = "{" + body + "}"
        if job is not None:
            text = '{"job_id":%d,"fence":%d,%s}' % (job["job_id"], job["fence"], body)
        with pytest.raises(sqlite3.Error):
            control_raw(db, operation, text)
        assert shadow_state(db) == before
        if job is not None:
            # The failed restart leaves the original job untouched and active.
            assert current(db) == job
            control(db, "index_cancel", jf(job))
            assert current(db) is None
        # The table is still fully usable: a clean prepare succeeds afterwards.
        control(db, "index_prepare", {})
        assert flat(current(db)) == (4, 8, decimal_f32("1.2"), "auto")
        control(db, "index_cancel", jf(current(db)))
    finally:
        db.close()


@pytest.mark.parametrize("key", ["degree", "build_list_size", "alpha", "quantization"])
def test_cancel_rejects_build_override_keys(key):
    """T5.2: index_cancel is strictly job_id/fence/force, never a retune."""
    db = connect_options(LEGACY_OPTIONS)
    try:
        control(db, "index_prepare", {})
        job = current(db)
        before = shadow_state(db)
        with pytest.raises(sqlite3.Error, match="unknown DiskANN JSON key"):
            control(db, "index_cancel", {**jf(job), key: 1})
        assert shadow_state(db) == before
        assert current(db) == job
        # The canonical cancel payload is unaffected.
        control(db, "index_cancel", jf(job))
        assert current(db) is None
    finally:
        db.close()


def test_default_payloads_match_declaration_config_hash():
    """T5.2: the empty payload and consolidate's NULL path are bit-identical."""
    db = connect_options("degree=4,build_list_size=8,alpha=1.2,quantization=sq8")
    try:
        digest = build_config_digest(2, "l2", 4, 8, decimal_f32("1.2"), "sq8")
        # consolidate with no path column literal maps to the empty override.
        db.execute("INSERT INTO v(operation) VALUES('consolidate')")
        consolidated = current(db)
        assert consolidated["config_hash"] == digest.hex()
        assert flat(consolidated) == (4, 8, decimal_f32("1.2"), "sq8")
        control(db, "index_cancel", jf(consolidated))
        control(db, "index_prepare", {})
        prepared = current(db)
        assert prepared["config_hash"] == digest.hex() == consolidated["config_hash"]
        assert flat(prepared) == flat(consolidated)
        # index_prepare still requires TEXT JSON; NULL keeps failing closed.
        with pytest.raises(sqlite3.Error, match="TEXT JSON"):
            db.execute("INSERT INTO v(operation,path) VALUES('index_prepare',NULL)")
        assert current(db) == prepared
    finally:
        db.close()


def test_restart_resets_omitted_fields_to_defaults_and_accepts_overrides():
    """T5.2: restart never inherits the cancelled job's aggressive overrides."""
    db = connect_options(
        "degree=4,build_list_size=8,alpha=1.2,quantization=sq8,max_visits=4096"
    )
    try:
        default_digest = build_config_digest(2, "l2", 4, 8, decimal_f32("1.2"), "sq8")
        control(
            db,
            "index_prepare",
            {"degree": 16, "build_list_size": 16, "alpha": 1.3, "quantization": "none"},
        )
        job = current(db)
        assert flat(job) == (16, 16, decimal_f32("1.3"), "none")
        control(db, "index_restart", jf(job))
        restarted = current(db)
        assert restarted["job_id"] > job["job_id"]
        assert flat(restarted) == (4, 8, decimal_f32("1.2"), "sq8")
        assert restarted["config_hash"] == default_digest.hex()
        # Fresh overrides are honoured; omitted fields still inherit the default.
        control(db, "index_restart", {**jf(restarted), "degree": 8, "quantization": "pq"})
        fresh = current(db)
        assert flat(fresh) == (8, 8, decimal_f32("1.2"), "pq")
        assert fresh["config_hash"] == build_config_digest(
            2, "l2", 8, 8, decimal_f32("1.2"), "pq"
        ).hex()
    finally:
        db.close()



@pytest.mark.parametrize("dim,mode", [(3837, "sq8"), (7673, "sq4")])
def test_prepare_quantization_dimension_caps_fail_closed(dim, mode):
    """T5.2: an override cannot sneak past the metric-dependent dimension caps."""
    db = connect_options(
        "degree=4,build_list_size=8,quantization=none", dim=dim, metric="cosine"
    )
    try:
        before = shadow_state(db)
        with pytest.raises(sqlite3.Error) as error:
            control(db, "index_prepare", {"quantization": mode})
        assert "supports at most" in str(error.value)
        assert shadow_state(db) == before
        for allowed in ("none", "auto", "pq"):
            control(db, "index_prepare", {"quantization": allowed})
            assert current(db)["quantization"] == allowed
            control(db, "index_cancel", jf(current(db)))
    finally:
        db.close()


ALPHA_MIDPOINT_LOW = "1.00000005960464477539062499"
ALPHA_MIDPOINT_HIGH = "1.00000005960464477539062501"


def test_json_alpha_lexeme_matches_create_declaration_bit_for_bit():
    """T5.2: exact f32 midpoint parity between the JSON and DDL parsers.

    The two spellings straddle the f32 midpoint above 1.0. A parse through f64
    first double-rounds the low spelling up to 1.0's successor, so a JSON
    config_hash equal to the CREATE VIRTUAL TABLE declaration's hash for the
    same text is the proof that the raw lexeme was parsed.
    """
    hashes = {}
    alphas = {}
    for label, spelling in (("low", ALPHA_MIDPOINT_LOW), ("high", ALPHA_MIDPOINT_HIGH)):
        declared = connect_options(f"degree=4,build_list_size=8,alpha={spelling}")
        overridden = connect_options("degree=4,build_list_size=8,alpha=1.2")
        try:
            control(declared, "index_prepare", {})
            declared_job = current(declared)
            control_raw(overridden, "index_prepare", '{"alpha":' + spelling + "}")
            override_job = current(overridden)
            assert override_job["config_hash"] == declared_job["config_hash"], label
            assert override_job["alpha"] == declared_job["alpha"]
            assert override_job["config_hash"] == build_config_digest(
                2, "l2", 4, 8, override_job["alpha"], "auto"
            ).hex()
            hashes[label] = override_job["config_hash"]
            alphas[label] = override_job["alpha"]
        finally:
            declared.close()
            overridden.close()
    assert hashes["low"] != hashes["high"]
    # The low spelling really is 1.0 and the high one its immediate successor,
    # so the distinct hashes above are not a coincidence of two equal parses.
    # (asserted on the served bits: Python's float() already lands on the exact
    # f32 midpoint for the high spelling and would round it down.)
    assert alpha_bits(alphas["low"]) == 0x3F800000
    assert alpha_bits(alphas["high"]) == 0x3F800001


def test_rfc8259_scanner_ignores_sibling_strings_and_escaped_keys():
    """T5.2: the raw-lexeme walk is never confused by sibling/escaped text."""
    db = connect_options("degree=4,build_list_size=8,alpha=1.2")
    try:
        # An escaped key spelling is the same key the strict parser sees.
        control_raw(db, "index_prepare", '{"\\u0061lpha": 1.25}')
        job = current(db)
        assert job["alpha"] == decimal_f32("1.25")
        control(db, "index_cancel", jf(job))

        # A sibling string that spells "alpha" as its VALUE is not the alpha key.
        before = shadow_state(db)
        with pytest.raises(sqlite3.Error) as error:
            control_raw(db, "index_prepare", '{"quantization": "alpha", "alpha": 1.2}')
        assert "quantization" in str(error.value)
        assert shadow_state(db) == before

        # Escaped quotes that spell a key:value pair inside a string are inert.
        with pytest.raises(sqlite3.Error) as error:
            control_raw(
                db, "index_prepare", '{"quantization": "\\"alpha\\":9", "alpha": 1.2}'
            )
        assert "quantization" in str(error.value)
        assert shadow_state(db) == before

        # The valid combination succeeds and keeps the exact lexeme.
        control_raw(db, "index_prepare", '{"quantization": "sq8", "alpha": 1.25}')
        tail = current(db)
        assert flat(tail) == (4, 8, decimal_f32("1.25"), "sq8")
        assert tail["config_hash"] == build_config_digest(
            2, "l2", 4, 8, decimal_f32("1.25"), "sq8"
        ).hex()
    finally:
        db.close()


def test_raised_degree_override_rejected_when_minimal_knn_cannot_fit():
    """T5.3(a): a raised degree that cannot even reserve one KNN is TOOBIG.

    degree=32 admits the minimal non-empty KNN under cache_bytes=71500, so the
    table serves queries; degree=64 no longer does. The rejection happens before
    any carrier opens, and the serving degree=32 publication stays byte-identical
    and queryable.
    """
    options = (
        "degree=32,build_list_size=100,cache_bytes=71500,"
        "search_list_size=64,max_visits=65536"
    )
    db = connect_options(options, rows=10)
    try:
        run_lifecycle(db)
        served = status(db)
        assert served["published_config"]["degree"] == 32
        # k=5 is the largest top-k this pinned cache_bytes admits.
        assert len(knn_rows(db, k=5)) == 5
        with pytest.raises(sqlite3.Error) as error:
            control(db, "index_prepare", {"degree": 64})
        assert error.value.sqlite_errorcode == sqlite3.SQLITE_TOOBIG
        assert "query workspace exceeds cache_bytes" in str(error.value)
        # Zero state mutation, including the whole publication document.
        assert status(db) == served
        assert current(db) is None
        assert len(knn_rows(db, k=5)) == 5
        assert len(knn_rows(db, k=5, project=True)) == 5
    finally:
        db.close()


def test_raised_parameters_gate_on_the_graph_route_floor():
    """T5.3(b): defaults fit the graph-route core floor, raised values do not.

    cache_bytes=1300000 admits the declared degree=32/build_list_size=16 graph
    route (the query succeeds) and the raised values' minimal owner reservation,
    so the rejection is the core workspace floor - construction_l participates
    exactly as workspace_floor_for computes it - never the owner term. A
    one-step raise stays admissible, which pins the gate to the real budget edge.
    """
    options = (
        "degree=32,build_list_size=16,search_list_size=4,"
        "max_visits=4096,cache_bytes=1300000"
    )
    db = connect_options(options, rows=10)
    try:
        run_lifecycle(db)
        served = status(db)
        assert len(knn_rows(db)) == 10
        for overrides in ({"degree": 64}, {"build_list_size": 100}):
            with pytest.raises(sqlite3.Error) as error:
                control(db, "index_prepare", overrides)
            assert error.value.sqlite_errorcode == sqlite3.SQLITE_TOOBIG, overrides
            assert "build parameters exceed the query cache_bytes budget" in str(
                error.value
            ), overrides
            assert status(db) == served
        # One-step raises remain admitted: the gate never rejects a servable graph.
        for overrides in ({"degree": 33}, {"build_list_size": 17}):
            control(db, "index_prepare", overrides)
            job = current(db)
            assert job["degree"] == overrides.get("degree", 32)
            assert job["build_list_size"] == overrides.get("build_list_size", 16)
            control(db, "index_cancel", jf(job))
        assert status(db) == served
        assert len(knn_rows(db)) == 10
    finally:
        db.close()


def test_legacy_default_only_tight_cache_bytes_is_unaffected():
    """T5.3: the legacy tight-cache_bytes fixture keeps its exact behaviour.

    cache_bytes=27000 cannot serve KNN at all (the pinned 26,824-byte canonical
    workspace floor binds), yet a default-only empty job is still admitted
    because the override gate bypasses non-raising parameters completely. Only a
    raised parameter is rejected.
    """
    db = connect_options(
        "degree=4,build_list_size=8,cache_bytes=27000,max_visits=4096", rows=8
    )
    try:
        run_lifecycle(db)
        assert status(db)["published_config"]["degree"] == 4
        with pytest.raises(sqlite3.Error) as error:
            knn_rows(db)
        assert error.value.sqlite_errorcode == sqlite3.SQLITE_TOOBIG
        assert "query workspace" in str(error.value)
        # Default-only prepare is untouched by the gate.
        control(db, "index_prepare", {})
        job = current(db)
        assert flat(job) == (4, 8, decimal_f32("1.2"), "auto")
        control(db, "index_cancel", jf(job))
        with pytest.raises(sqlite3.Error) as error:
            control(db, "index_prepare", {"degree": 48})
        assert error.value.sqlite_errorcode == sqlite3.SQLITE_TOOBIG
    finally:
        db.close()


def test_publish_revalidates_the_query_budget_and_preserves_the_publication():
    """T5.3: publish re-runs the gate before swapping published_generation.

    A job prepared for the declared degree is driven to phase 4 (validated) and
    then - as labelled corruption injection - its persisted build parameters and
    config_hash are raised to a self-consistent degree=64 pair. Publish must fail
    closed with SQLITE_TOOBIG and leave the prior serving generation, the
    candidate generation and the job phase completely untouched.
    """
    options = (
        "degree=32,build_list_size=100,cache_bytes=71500,"
        "search_list_size=64,max_visits=65536"
    )
    db = connect_options(options, rows=10)
    try:
        run_lifecycle(db)
        served = status(db)
        assert served["published_config"]["degree"] == 32
        # No canonical row is touched, so the staged generation is empty: the
        # serving generation keeps every row eligible and queryable throughout.
        control(db, "index_prepare", {})
        job = current(db)
        for _ in range(200):
            if job["phase"] == 1:
                break
            control(
                db,
                "index_snapshot_step",
                {**jf(job), "max_records": 256, "max_bytes": 65536},
            )
            job = current(db)
        control(db, "index_claim_build", jf(job))
        candidate = build(db, job)
        for operation, phase in (("index_import_step", 2), ("index_validate_step", 3)):
            while current(db)["phase"] == phase:
                control(
                    db,
                    operation,
                    {
                        **jf(job),
                        "candidate_token": candidate["candidate_token"],
                        "max_records": 1,
                        "max_bytes": 4096,
                    },
                )
        staged = current(db)
        assert staged["phase"] == 4 and staged["degree"] == 32
        assert staged["expected_count"] == 10
        # Corruption injection: both rows describe the SAME raised build, so the
        # claim/bound fences agree and only the publish gate can reject it.
        alpha_bits = struct.unpack("<I", struct.pack("<f", 1.2))[0]
        raised = build_config_digest(2, "l2", 64, 100, decimal_f32("1.2"), "auto")
        db.execute(
            "UPDATE v_diskann_jobs SET degree=64,alpha_bits=?,config_hash=?"
            " WHERE job_id=?",
            (alpha_bits, raised, job["job_id"]),
        )
        db.execute(
            "UPDATE v_diskann_generations SET degree=64,alpha_bits=?,config_hash=?"
            " WHERE generation_id=?",
            (alpha_bits, raised, staged["generation_id"]),
        )
        with pytest.raises(sqlite3.Error) as error:
            control(
                db,
                "index_publish",
                {**jf(job), "candidate_token": candidate["candidate_token"]},
            )
        assert error.value.sqlite_errorcode == sqlite3.SQLITE_TOOBIG
        assert "query workspace exceeds cache_bytes" in str(error.value)
        # The prior publication, the staged candidate and the job phase survive.
        assert status(db)["published_generation"] == served["published_generation"]
        assert status(db)["published_config"] == served["published_config"]
        assert status(db)["candidate_generation"] == staged["generation_id"]
        assert current(db)["phase"] == 4
        assert db.execute(
            "SELECT state FROM v_diskann_generations WHERE generation_id=?",
            (staged["generation_id"],),
        ).fetchone() == (0,)
        # k=5 is the largest top-k this pinned cache_bytes admits.
        assert len(knn_rows(db, k=5)) == 5
    finally:
        db.close()

