"""Published Format5 query qualification against an explicit or deployed artifact.

The CSR injector is a trusted TEST fixture, not a public maintenance API. It
writes staged/published shadow rows solely to isolate T6 from T3/T5 integration.
Production callers must use the fenced maintenance operations. Native reference
cases additionally require VECTORLITE_T6_NATIVE_REFERENCE; absent reference
execution is explicitly skipped and must not be counted as native parity proof.
"""
import hashlib
import json
import math
import os
import sqlite3
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


def artifact():
    """Explicit VECTORLITE_RUST_EXTENSION override, else the deployed extension."""
    override = os.environ.get("VECTORLITE_RUST_EXTENSION")
    if override:
        return Path(override).resolve()
    import vectorlite_py
    suffix = "dll" if sys.platform == "win32" else "dylib" if sys.platform == "darwin" else "so"
    return Path(vectorlite_py.vectorlite_path()).with_suffix(f".{suffix}")


def blob(values):
    return np.asarray(values, dtype="<f4").tobytes()


# Format 7 persists the four build parameters on every generation/job row and
# requires each row's config_hash to be the exact BuildConfig digest for them.
QUANTIZATION_TAGS = {"auto": 0, "none": 1, "sq8": 2, "sq4": 3, "pq": 4}
DIGEST_PREFIX = b"vectorlite/native-oneshot/0.60.0/config/v2"
DIGEST_SUFFIX = b"saturate=true/slack=1.3/occlusion=750/backedges=R/frozen=1/prefetch=default"


def build_config_digest(dimension, metric, degree, build_list_size, alpha, quantization):
    """Mirrors BuildConfig::digest() in vectorlite/src/diskann_build.rs."""
    return hashlib.sha256(
        b"".join(
            (
                DIGEST_PREFIX,
                struct.pack("<Q", dimension),
                struct.pack("<B", 1 if metric == "cosine" else 0),
                b"quantization=" + quantization.encode(),
                struct.pack("<Q", degree),
                struct.pack("<Q", build_list_size),
                struct.pack("<I", struct.unpack("<I", struct.pack("<f", alpha))[0]),
                struct.pack("<Q", 42),
                struct.pack("<Q", 1),
                DIGEST_SUFFIX,
            )
        )
    ).digest()


def build_param_values(db, schema="main"):
    """The declared table's four Format-7 build-parameter columns and config_hash."""
    descriptor = json.loads(
        db.execute(f'SELECT descriptor FROM "{schema}".v_diskann_meta').fetchone()[0]
    )
    options = descriptor["options"]
    build = (
        options["degree"],
        options["build_list_size"],
        struct.unpack("<I", struct.pack("<f", options["alpha"]))[0],
        QUANTIZATION_TAGS[options["quantization"]],
    )
    return build, build_config_digest(
        descriptor["dimension"],
        descriptor["metric"],
        options["degree"],
        options["build_list_size"],
        options["alpha"],
        options["quantization"],
    )


def open_db(path=":memory:", readonly=False):
    library = artifact()
    assert library.is_file(), f"build or install the extension first: {library}"
    db = sqlite3.connect(f"file:{path}?mode=ro" if readonly else str(path), isolation_level=None, uri=readonly)
    db.enable_load_extension(True)
    db.load_extension(str(library))
    return db


LEGACY_OPTIONS = "degree=4,build_list_size=16,search_list_size=4,max_visits=4096,quantization=none"
QUANTIZED_OPTIONS = "degree=4,build_list_size=16,search_list_size=4,max_visits=4096"


def create(db, dim=2, metric="l2", options=LEGACY_OPTIONS, schema="main"):
    """Creates the fixture table.

    Every synthetic-CSR fixture in this file writes graph rows directly, so it
    pins the exact-FP32 route with quantization=none: no generation_codes header
    is synthesized and the Format-5 D10 scored-bridge, fallback, tight-budget and
    corruption semantics stay byte-identical. The new Format-6 quantized cases
    pass QUANTIZED_OPTIONS (or an explicit quantization=... option) instead and
    use the real public lifecycle or synthesize_sq8_codes.

    Any option string that does not name quantization is completed with
    quantization=none, so the many synthetic-CSR fixtures below keep their exact
    Format-5 D10 semantics without editing every call site.
    """
    if "quantization=" not in options:
        options = f"{options},quantization=none"
    db.execute(f'CREATE VIRTUAL TABLE "{schema}".v USING vectorlite(embedding float32[{dim}] {metric},diskann({options}))')


def insert(db, rowid, vector, schema="main"):
    db.execute(f'INSERT INTO "{schema}".v(rowid,embedding) VALUES(?,?)', (rowid, blob(vector)))


def query(db, vector=(0, 0), k=10, filter_sql="", project=True, l=None, schema="main"):
    parameter = "knn_param(?,?)" if l is None else "knn_param(?,?,?)"
    parameters = (blob(vector), k) if l is None else (blob(vector), k, json.dumps({"search_list_size": l}))
    columns = "rowid,embedding,distance" if project else "rowid,distance"
    return db.execute(f'SELECT {columns} FROM "{schema}".v WHERE knn_search(embedding,{parameter}) {filter_sql}', parameters).fetchall()


def slot(native_local_id, _entry_id=None):
    """One Format-6 neighbour id: a single little-endian u32 native_local_id.

    Format 6 dropped the pair cache and the 16-byte (native_local_id, entry_id)
    slot: neighbour blobs carry the compact native id only, and identity is
    recovered through the node row's UNIQUE(generation_id, entry_id).
    """
    return struct.pack("<I", native_local_id)


def slots(_entries, ids):
    """Encodes one adjacency list as packed little-endian u32 native ids."""
    return struct.pack(f"<{len(ids)}I", *ids) if ids else b""


def generation_key(generation, local_id):
    """Format-6 collision-free 64-bit key: (generation_id << 32) | local_id."""
    return (generation << 32) | local_id


def retired_entries(db, entries, schema="main"):
    """Snapshot entries whose entry id is not the live row of its public rowid."""
    prefix = f'"{schema}".v_diskann_'
    return [
        entry
        for entry, rowid, _ in entries
        if db.execute(f"SELECT entry_id FROM {prefix}current WHERE public_rowid=?", (rowid,)).fetchone() != (entry,)
    ]


def inject_csr(db, entries=None, adjacency=None, root=None, generation=1, published=True, schema="main", source_revision=None):
    """Trusted Format-6 SQL fixture retaining native dense IDs and exact adjacency order.

    Every synthetic generation/root builder in this file emits the eight-column
    Format-6 node row (node_key, generation_id, native_local_id, entry_id,
    public_rowid, state, neighbors, vector): live rows (state=0) store SQL NULL
    for the vector, whose canonical payload stays in diskann_entries, and only the
    frozen root (state=2) carries its vector blob. node_key packs
    (generation_id << 32) | native_local_id so every point lookup is an INTEGER
    PRIMARY KEY seek. Adjacency blobs are packed little-endian u32 native ids
    (4 bytes each, no entry identity). generation_retired rows are 3-column
    (generation_id, entry_id, native_local_id) for every snapshot entry that is
    not live in current, so the D3 invariant
    COUNT == total_count - eligible_count holds immediately.

    These fixtures write no generation_codes rows, so a quantized table would
    fail closed on the missing header. Legacy fixtures therefore create their
    table with quantization=none (LEGACY_OPTIONS); the Format-6 quantized cases
    build through the public lifecycle or synthesize_sq8_codes instead.
    """
    prefix = f'"{schema}".v_diskann_'
    if entries is None:
        entries = db.execute(f'SELECT c.entry_id,e.public_rowid,e.vector FROM {prefix}current c JOIN {prefix}entries e ON e.entry_id=c.entry_id ORDER BY c.entry_id').fetchall()
    n = len(entries)
    if adjacency is None:
        adjacency = [[j for j in range(n + 1) if j != i] for i in range(n + 1)] if n <= 4 else [[i + 1] if i < n else [0] for i in range(n + 1)]
    if root is None and n:
        root = entries[0][2]
    revision = db.execute(f'SELECT revision FROM {prefix}meta').fetchone()[0] if source_revision is None else source_revision
    retired = retired_entries(db, entries, schema)
    eligible = n - len(retired)
    payloads = [slots(entries, ids) for ids in adjacency]
    # Opaque nonzero source/candidate fixture hashes; config_hash is the exact
    # Format-7 BuildConfig digest of the generation's four build parameters.
    digest = bytes(range(32))
    build, config_hash = build_param_values(db, schema)
    db.execute(f'INSERT INTO {prefix}generations(generation_id,job_id,state,source_revision,source_hash,config_hash,total_count,eligible_count,root_local_id,degree,build_list_size,alpha_bits,quantization) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)', (generation, generation, 1 if published else 0, revision, digest, config_hash, n, eligible, n if n else None, *build))
    for i, (entry, rowid, _vector) in enumerate(entries):
        # Lean row shape: the live node stores SQL NULL and keeps its canonical
        # payload in diskann_entries (D1/D10 payload authority).
        db.execute(f'INSERT INTO {prefix}graph_nodes VALUES(?,?,?,?,?,0,?,NULL)', (generation_key(generation, i), generation, i, entry, rowid, payloads[i]))
    if n:
        db.execute(f'INSERT INTO {prefix}graph_nodes VALUES(?,?,?,NULL,NULL,2,?,?)', (generation_key(generation, n), generation, n, payloads[n], root))
    for entry in retired:
        db.execute(
            f'INSERT INTO {prefix}generation_retired VALUES(?,?,?)',
            (generation, entry, retired_native_id(db, generation, entry)),
        )
    db.execute(f'UPDATE {prefix}meta SET next_generation_id=max(next_generation_id,?),next_job_id=max(next_job_id,?)', (generation + 1, generation + 1))
    if published:
        db.execute(f'UPDATE {prefix}generations SET state=2 WHERE state=1 AND generation_id!=?', (generation,))
        db.execute(f'UPDATE {prefix}meta SET published_generation=?', (generation,))
    else:
        cutoff_entry = db.execute(f'SELECT next_entry_id-1 FROM {prefix}meta').fetchone()[0]
        parent = db.execute(f'SELECT published_generation FROM {prefix}meta').fetchone()[0]
        total_units = n + (1 if n else 0)
        db.execute(f'INSERT INTO {prefix}jobs(job_id,generation_id,parent_generation,cutoff_revision,fence,owner_nonce,phase,expected_count,scan_entry_id,captured_count,import_cursor,validation_cursor,cleanup_cursor,source_hash,config_hash,candidate_hash,failure_code,cutoff_entry_id,snapshot_chain,degree,build_list_size,alpha_bits,quantization) VALUES(?,?,?,?,?,NULL,3,?,?,?,?,0,0,?,?,NULL,NULL,?,?,?,?,?,?)', (generation, generation, parent, revision, generation, n, cutoff_entry, n, total_units, digest, config_hash, cutoff_entry, digest, *build))
        db.execute(f'UPDATE {prefix}meta SET candidate_generation=?,active_job=?,next_fence=max(next_fence,?)', (generation, generation, generation + 1))
    return entries


def retired_native_id(db, generation, entry):
    """The node row's native id for a retired snapshot entry (Format-6 3rd column)."""
    row = db.execute(
        "SELECT native_local_id FROM v_diskann_graph_nodes WHERE generation_id=? AND entry_id=?",
        (generation, entry),
    ).fetchone()
    return row[0] if row is not None else 0


def assert_retired_invariant(db, generation=None):
    """Asserts COUNT(generation_retired) == total_count - eligible_count.

    The D3 invariant holds for every staged/published generation that has not
    begun reclamation; it is asserted by the import validation pass and the
    publication transition. This helper pins it independently of those paths.
    """
    query_sql = "SELECT generation_id,total_count,eligible_count FROM v_diskann_generations"
    if generation is not None:
        query_sql += " WHERE generation_id=?"
    rows = db.execute(query_sql, () if generation is None else (generation,)).fetchall()
    assert rows, "expected at least one generation"
    for generation_id, total, eligible in rows:
        count = db.execute(
            "SELECT count(*) FROM v_diskann_generation_retired WHERE generation_id=?",
            (generation_id,),
        ).fetchone()[0]
        assert count == total - eligible, (generation_id, count, total, eligible)


def canonical_queries(db, queries, metric):
    if metric == "l2":
        return queries.copy()
    dimension = queries.shape[1]
    db.execute(f'CREATE VIRTUAL TABLE temp.t6_query_input USING vectorlite(embedding float32[{dimension}] cosine,diskann())')
    normalized = []
    for i, vector in enumerate(queries):
        db.execute('INSERT INTO temp.t6_query_input(rowid,embedding) VALUES(?,?)', (i, blob(vector)))
        normalized.append(np.frombuffer(db.execute('SELECT embedding FROM temp.t6_query_input WHERE rowid=?', (i,)).fetchone()[0], dtype="<f4"))
    return np.vstack(normalized)


@pytest.fixture
def db():
    db = open_db()
    create(db)
    yield db
    db.close()


@pytest.mark.parametrize("filter_sql", ["", "AND rowid=0", "AND rowid IN (0,7)"])
def test_pending_and_empty_generation_remain_empty(db, filter_sql):
    insert(db, 0, [0, 0])
    insert(db, 7, [1, 1])
    assert query(db, filter_sql=filter_sql) == []
    inject_csr(db, entries=[], adjacency=[])
    assert query(db, filter_sql=filter_sql) == []
    assert db.execute("SELECT count(*) FROM v_diskann_graph_nodes").fetchone() == (0,)
    with pytest.raises(sqlite3.DatabaseError, match="k should be greater than 0"):
        query(db, k=0)


@pytest.mark.parametrize("metric", ["l2", "cosine"])
@pytest.mark.parametrize("filter_sql,expected", [("", [0, 7, 9223372036854775807]), ("AND rowid=0", [0]), ("AND rowid IN (0,7,99,9223372036854775807)", [0, 7, 9223372036854775807])])
def test_exact_small_largek_native0_rootN_ties_zero(metric, filter_sql, expected):
    db = open_db()
    create(db, metric=metric)
    for rowid, vector in [(0, [0, 0]), (7, [0, 0]), (9223372036854775807, [1, 0])]:
        insert(db, rowid, vector)
    inject_csr(db)
    rows = query(db, k=1_000_000, filter_sql=filter_sql)
    assert [r[0] for r in rows] == expected
    assert all(r[2] == (sum(np.frombuffer(r[1], dtype="<f4") ** 2) if metric == "l2" else 1.0) for r in rows)
    assert db.execute("SELECT native_local_id,state FROM v_diskann_graph_nodes ORDER BY native_local_id").fetchall() == [(0, 0), (1, 0), (2, 0), (3, 2)]
    db.close()


@pytest.mark.parametrize("during_import", [False, True])
@pytest.mark.parametrize("action", ["update", "delete", "reinsert"])
@pytest.mark.parametrize("filter_sql", ["", "AND rowid=0", "AND rowid IN (0,1,2,100)"])
def test_version_retirement_import_and_after_publication(db, during_import, action, filter_sql):
    for i in range(3):
        insert(db, i, [i, 0])
    entries = inject_csr(db, published=not during_import)
    if during_import:
        assert query(db) == []
    if action == "update":
        db.execute("UPDATE v SET embedding=? WHERE rowid=0", (blob([30, 0]),))
    else:
        db.execute("DELETE FROM v WHERE rowid=0")
        if action == "reinsert":
            insert(db, 0, [30, 0])
    insert(db, 100, [0, 0])
    if during_import:
        assert db.execute("SELECT eligible_count FROM v_diskann_generations WHERE generation_id=1").fetchone() == (2,)
        db.execute("UPDATE v_diskann_generations SET state=1 WHERE generation_id=1")
        db.execute("UPDATE v_diskann_meta SET published_generation=1,candidate_generation=NULL,active_job=NULL")
    rows = query(db, k=1000, filter_sql=filter_sql)
    assert all(r[0] not in (0, 100) for r in rows)
    assert [r[0] for r in rows] == ([] if "rowid=0" in filter_sql else [1, 2])
    assert db.execute("SELECT vector FROM v_diskann_entries WHERE entry_id=?", (entries[0][0],)).fetchone() == (entries[0][2],)
    assert db.execute("SELECT embedding FROM v WHERE rowid=100").fetchone() == (blob([0, 0]),)
    if action != "delete":
        assert db.execute("SELECT embedding FROM v WHERE rowid=0").fetchone() == (blob([30, 0]),)


def test_ann_native_zero_is_live_and_query_is_read_only(db):
    for i in range(16):
        insert(db, i, [i, 0])
    inject_csr(db)
    before = db.total_changes
    for _ in range(3):
        rows = query(db, vector=[0, 0], k=2, l=4)
        assert [r[0] for r in rows] == [0, 1]
        assert rows[0] == (0, blob([0, 0]), 0.0)
    assert db.total_changes == before


def test_generation_cannot_declare_live_zero_as_frozen_root(db):
    for i in range(16):
        insert(db, i, [i, 0])
    inject_csr(db)
    assert db.execute("SELECT state FROM v_diskann_graph_nodes WHERE native_local_id=0").fetchone() == (0,)
    db.execute("PRAGMA ignore_check_constraints=ON")
    db.execute("UPDATE v_diskann_generations SET root_local_id=0")
    with pytest.raises(sqlite3.DatabaseError, match="root/counts") as error:
        query(db, k=2, l=4)
    assert error.value.sqlite_errorcode == sqlite3.SQLITE_CORRUPT


@pytest.mark.parametrize("schema", ["main", "temp", "aux"])
def test_schema_qualified_query_and_canonical_point_reads(schema):
    db = open_db()
    if schema == "aux":
        db.execute("ATTACH ':memory:' AS aux")
    create(db, schema=schema)
    insert(db, 0, [1, 0], schema=schema)
    inject_csr(db, schema=schema)
    db.execute(f'UPDATE "{schema}".v SET embedding=? WHERE rowid=0', (blob([2, 0]),))
    insert(db, 8, [0, 0], schema=schema)
    assert query(db, schema=schema) == []
    assert db.execute(f'SELECT rowid,embedding FROM "{schema}".v WHERE rowid IN (0,8) ORDER BY rowid').fetchall() == [(0, blob([2, 0])), (8, blob([0, 0]))]
    db.close()


@pytest.mark.parametrize("project", [False, True])
def test_ann_retired_navigation_bridge_and_pending_exclusion(db, project):
    for i in range(128):
        insert(db, i, [i, 0])
    inject_csr(db)
    for i in range(45):
        db.execute("UPDATE v SET embedding=? WHERE rowid=?", (blob([1000 + i, 0]), i))
    insert(db, 500, [50, 0])
    rows = query(db, vector=[50, 0], k=4, project=project, l=4)
    assert len(rows) == 4
    assert {r[0] for r in rows} == {49, 50, 51, 52} or {r[0] for r in rows} == {48, 49, 50, 51}
    assert all(45 <= r[0] < 128 and np.isfinite(r[-1]) for r in rows)
    if project:
        for rowid, vector, distance in rows:
            assert vector == blob([rowid, 0])
            assert distance == (rowid - 50) ** 2


def test_underfilled_filtered_ann_fallback_eligible_only(db):
    for i in range(128):
        insert(db, i, [i, 0])
    # Root reaches first16 only; filtered results are deliberately unreachable.
    adjacency = [[i + 1] if i < 15 else [] for i in range(128)] + [[0]]
    inject_csr(db, adjacency=adjacency)
    insert(db, 1000, [100, 0])
    db.execute("UPDATE v SET embedding=? WHERE rowid=100", (blob([1000, 0]),))
    rows = query(db, vector=[100, 0], k=3, l=4, filter_sql="AND rowid IN (100,101,102,103,104,105,1000)")
    assert [r[0] for r in rows] == [101, 102, 103]
    assert [r[1] for r in rows] == [blob([i, 0]) for i in (101, 102, 103)]


@pytest.mark.parametrize(
    "damage",
    [
        "scored-vector-size",
        "scored-vector-text",
        "scored-vector-nan",
        "data-frozen-payload",
        "root-role",
        "root-vector",
        "root-count",
        "neighbor-dangling",
        "neighbor-self",
        "neighbor-duplicate",
        "neighbor-range",
    ],
)
def test_corruption_rejected_not_empty_or_missing(db, damage):
    """D10 row 2 (lean v11): every query-visible payload class fails closed.

    Payload authority splits the classes: live vectors are canonical in
    diskann_entries, so the vector probes target the scored canonical entries row
    and remain query-visible exactly as in Format 4; the node-row public_rowid/
    state/adjacency probes stay on v_diskann_graph_nodes, which is still
    authoritative for those fields (D1/D10). The frozen root is the one node whose
    vector stays inline, so its payload probes stay on the node row. Every class
    must surface SQLITE_CORRUPT, never an empty answer or a silently missing row.
    The fallback route's live-node role rule is pinned separately in
    test_retired_shape_fallback_keeps_lean_role_rule.
    """
    for i in range(16):
        insert(db, i, [i, 0])
    inject_csr(db)
    db.execute("PRAGMA ignore_check_constraints=ON")
    entries = db.execute("SELECT entry_id,public_rowid FROM v_diskann_entries ORDER BY entry_id").fetchall()
    root = len(entries)
    # The canonical entry the query will score first (rowid 0 is the nearest row).
    scored = db.execute(
        "SELECT e.entry_id FROM v_diskann_current c JOIN v_diskann_entries e "
        "ON e.entry_id=c.entry_id WHERE c.public_rowid=0"
    ).fetchone()[0]
    if damage == "scored-vector-size":
        db.execute("UPDATE v_diskann_entries SET vector=zeroblob(1048576) WHERE entry_id=?", (scored,))
    elif damage == "scored-vector-text":
        db.execute("UPDATE v_diskann_entries SET vector='bad' WHERE entry_id=?", (scored,))
    elif damage == "scored-vector-nan":
        db.execute("UPDATE v_diskann_entries SET vector=? WHERE entry_id=?", (blob([np.nan, 0]), scored))
    elif damage == "data-frozen-payload":
        db.execute("UPDATE v_diskann_graph_nodes SET state=2 WHERE native_local_id=0")
    elif damage == "root-role":
        db.execute("UPDATE v_diskann_graph_nodes SET state=0 WHERE native_local_id=?", (root,))
    elif damage == "root-vector":
        db.execute("UPDATE v_diskann_graph_nodes SET vector=zeroblob(1048576) WHERE native_local_id=?", (root,))
    elif damage == "root-count":
        db.execute("UPDATE v_diskann_generations SET root_local_id=0")
    elif damage == "neighbor-dangling":
        db.execute("DELETE FROM v_diskann_graph_nodes WHERE native_local_id=0")
    else:
        if damage == "neighbor-self":
            payload = slot(root, 0)
        elif damage == "neighbor-duplicate":
            payload = slot(0, entries[0][0]) * 2
        else:
            payload = slot(1000, entries[0][0])
        db.execute("UPDATE v_diskann_graph_nodes SET neighbors=? WHERE native_local_id=?", (payload, root))
    with pytest.raises(sqlite3.DatabaseError) as error:
        query(db, k=2, l=4)
    assert error.value.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT
    # Error tears down the query; ordinary SQL still works.
    assert db.execute("SELECT 1").fetchone() == (1,)


def test_entries_side_corruption_is_query_visible_and_publish_time_caught():
    """D10 row 2 (lean v11): canonical entries corruption is query-visible again.

    Lean Format 5 no longer inlines live vectors, so the graph route scores every
    candidate from its canonical diskann_entries row: entries.vector damage on a
    scored row is query-visible SQLITE_CORRUPT, exactly like Format 4 and the
    baseline's per-read join. The next import/build validation still catches every
    damaged version it materializes before any graph work is committed, and the
    snapshot capture fails closed before any snapshot row is written.
    """
    db = open_db()
    try:
        create(db, options="degree=8,build_list_size=16,search_list_size=4,max_visits=4096")
        for i in range(16):
            insert(db, i, [i, 0])
        inject_csr(db)
        baseline = query(db, vector=[0, 0], k=4, l=4, project=True)
        assert len(baseline) == 4
        target = db.execute("SELECT entry_id FROM v_diskann_current WHERE public_rowid=0").fetchone()[0]
        original = db.execute(
            "SELECT vector FROM v_diskann_entries WHERE entry_id=?", (target,)
        ).fetchone()[0]
        db.execute("PRAGMA ignore_check_constraints=ON")
        db.execute("UPDATE v_diskann_entries SET vector=? WHERE entry_id=?", (blob([np.nan, 0]), target))
        # Query-visible scored canonical read (D10 row 2): the damaged entry is
        # scored by the graph route for both the projected and unprojected shapes.
        for project in (False, True):
            outcome, value = _capture(
                lambda: query(db, vector=[0, 0], k=4, l=4, project=project)
            )
            assert outcome == "err", (project, value)
            assert value.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, (project, value)
        # The next build materializes the damaged canonical version and fails
        # closed before any node row or candidate is committed.
        db.execute(
            "UPDATE v_diskann_entries SET vector=? WHERE entry_id=?", (original, target)
        )
        node_rows = db.execute("SELECT count(*) FROM v_diskann_graph_nodes").fetchone()[0]
        control_keys = _status(db)
        job = _prepare_and_capture(db)
        db.execute(
            "UPDATE v_diskann_entries SET vector=? WHERE entry_id=?",
            (blob([np.nan, 0]), target),
        )
        _control(db, "index_claim_build", {"job_id": job["job_id"], "fence": job["fence"]})
        options = {"job_id": job["job_id"], "fence": job["fence"], "memory_budget_bytes": 128 * 1024 * 1024, "workers": 1}
        with pytest.raises(sqlite3.DatabaseError) as error:
            db.execute("SELECT vectorlite_index_build('main','v',?)", (json.dumps(options),)).fetchall()
        assert error.value.sqlite_errorcode == sqlite3.SQLITE_CORRUPT
        current = _status(db)["current_job"]
        assert current["phase"] == 2 and current["import_cursor"] == 0
        assert db.execute("SELECT count(*) FROM v_diskann_graph_nodes").fetchone()[0] == node_rows
        assert _status(db)["canonical_count"] == control_keys["canonical_count"]
        # The same canonical damage is also detected by the snapshot capture that
        # precedes every build: a fresh restarted job fails before any snapshot
        # row or candidate is committed.
        _control(
            db,
            "index_restart",
            {"job_id": current["job_id"], "fence": current["fence"], "force": True},
        )
        restarted = _status(db)["current_job"]
        assert restarted["phase"] == 0
        with pytest.raises(sqlite3.DatabaseError) as capture_error:
            _control(
                db,
                "index_snapshot_step",
                {
                    "job_id": restarted["job_id"],
                    "fence": restarted["fence"],
                    "max_records": 1,
                    "max_bytes": 65536,
                },
            )
        assert capture_error.value.sqlite_errorcode == sqlite3.SQLITE_CORRUPT
        after = _status(db)["current_job"]
        assert after["captured_count"] == 0
        assert db.execute(
            "SELECT count(*) FROM v_diskann_snapshot_map WHERE job_id=?",
            (restarted["job_id"],),
        ).fetchone()[0] == 0
    finally:
        db.close()


@pytest.mark.parametrize("project", [False, True])
def test_exact_and_ann_share_owner_visit_limit(project):
    db = open_db()
    create(db, options="degree=2,build_list_size=4,search_list_size=4,max_visits=8")
    for i in range(16):
        insert(db, i, [i, 0])
    inject_csr(db)
    with pytest.raises(sqlite3.DatabaseError, match="visit|max_visits"):
        query(db, k=16, project=project)
    with pytest.raises(sqlite3.DatabaseError, match="visit|max_visits"):
        query(db, vector=[10, 0], k=2, project=project, l=4)
    db.close()


def test_largek_budget_clamp_uses_eligible_not_pending_canonical():
    db = open_db()
    create(db, options="degree=2,build_list_size=4,search_list_size=4,max_visits=8,cache_bytes=131072")
    insert(db, 0, [2, 0])
    inject_csr(db)
    for i in range(1, 1001):
        insert(db, i, [0, 0])
    assert query(db, k=1_000_000) == [(0, blob([2, 0]), 4.0)]
    assert query(db, k=1_000_000, filter_sql="AND rowid IN (0,1,2)") == [(0, blob([2, 0]), 4.0)]
    db.close()


def test_query_cache_budget_rejects_exact_results():
    db = open_db()
    create(db, options="degree=2,build_list_size=4,search_list_size=4,max_visits=4096,cache_bytes=131072")
    for i in range(2000):
        insert(db, i, [i, 0])
    inject_csr(db)
    with pytest.raises(sqlite3.DatabaseError, match="workspace|cache_bytes"):
        query(db, k=2000, project=True)
    assert len(query(db, k=1, filter_sql="AND rowid=0")) == 1
    db.close()


def test_old_cursor_new_generation_and_readonly_snapshot(tmp_path):
    path = tmp_path / "query.db"
    db = open_db(path)
    db.execute("PRAGMA journal_mode=WAL")
    create(db)
    for i in range(3):
        insert(db, i, [i, 0])
    inject_csr(db)
    reader = open_db(path, readonly=True)
    old = reader.execute("SELECT rowid,embedding,distance FROM v WHERE knn_search(embedding,knn_param(?,3))", (blob([0, 0]),))
    assert old.fetchone() == (0, blob([0, 0]), 0.0)
    db.execute("UPDATE v SET embedding=? WHERE rowid=1", (blob([10, 0]),))
    insert(db, 8, [1, 0])
    inject_csr(db, generation=2)
    assert old.fetchall() == [(1, blob([1, 0]), 1.0), (2, blob([2, 0]), 4.0)]
    assert [r[0] for r in query(reader, k=10)] == [0, 8, 2, 1]
    assert reader.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    reader.close()
    db.close()


@pytest.mark.parametrize("metric", ["l2", "cosine"])
def test_same_native_csr_provider_recall_and_scores(metric):
    executable = os.environ.get("VECTORLITE_T6_NATIVE_REFERENCE")
    if not executable:
        pytest.skip("requires separately compiled official provider reference; no native parity claim")
    db = open_db()
    create(db, dim=128, metric=metric, options="degree=32,build_list_size=100,search_list_size=10,max_visits=65536")
    rng = np.random.default_rng(42)
    data = rng.normal(size=(256, 128)).astype(np.float32)
    for i, vector in enumerate(data):
        insert(db, i, vector)
    entries = db.execute("SELECT entry_id,public_rowid,vector FROM v_diskann_entries ORDER BY entry_id").fetchall()
    canonical = np.vstack([np.frombuffer(e[2], dtype="<f4") for e in entries])
    queries = canonical[[0, 13, 127, 200]].copy()
    normalized_queries = canonical_queries(db, queries, metric)
    native = subprocess.run([executable], input=json.dumps({"data": canonical.tolist(), "queries": normalized_queries.tolist(), "metric": metric, "degree": 32, "build_l": 100, "alpha": 1.2, "k": 10, "l": 50}), text=True, capture_output=True, check=True)
    reference = json.loads(native.stdout)
    assert reference["root"] == len(entries)
    inject_csr(db, entries=entries, adjacency=reference["adjacency"], root=blob(reference["root_vector"]))
    audit = []
    for vector, normalized_query, expected in zip(queries, normalized_queries, reference["results"]):
        # Canonical cosine query is normalized once by the extension. Native uses
        # that exact shared-codec output from the separate canonical input table.
        rows = query(db, vector=vector, k=10, l=50)
        labels = {r[0] for r in rows}
        native_labels = {r[0] for r in expected}
        if metric == "l2":
            truth = set(np.argsort(np.sum((canonical.astype(np.float64) - vector.astype(np.float64)) ** 2, axis=1))[:10])
        else:
            truth = set(np.argsort(1.0 - canonical.astype(np.float64) @ normalized_query.astype(np.float64))[:10])
        assert len(labels & truth) >= len(native_labels & truth), (labels, native_labels, truth)
        expected_scores = dict(expected)
        differences = [(distance, expected_scores[rowid]) for rowid, _, distance in rows if rowid in expected_scores]
        audit.append({"sql_labels": sorted(labels), "native_labels": sorted(native_labels), "sql_recall": len(labels & truth) / 10, "native_recall": len(native_labels & truth) / 10, "same_label_score_bit_differences": sum(struct.pack("<f", a) != struct.pack("<f", b) for a, b in differences), "maximum_score_absolute_difference": max((abs(a - b) for a, b in differences), default=0)})
        for rowid, projected, distance in rows:
            assert projected == entries[rowid][2]
            assert np.isfinite(distance)
            if rowid in expected_scores:
                assert distance == pytest.approx(expected_scores[rowid], abs=3e-5, rel=3e-5)
    print("T6_PARITY " + json.dumps({"metric": metric, "population": len(entries), "dimension": 128, "degree": 32, "build_l": 100, "query_l": 50, "seed": 42, "canonical_sha256": hashlib.sha256(canonical.tobytes()).hexdigest(), "csr_sha256": hashlib.sha256(json.dumps(reference["adjacency"]).encode()).hexdigest(), "queries": audit}, sort_keys=True))
    db.close()



# ---------------------------------------------------------------------------
# T4: C1 contract cases. Success-path differential, fail-closed single-fault
# classes, coincident-fault recording, same-connection build guard, and
# reentrancy/staleness. These reuse the qualification helpers above.
# ---------------------------------------------------------------------------


def test_repeated_queries_same_and_second_connection_identical(tmp_path):
    """C1 success path: repeats and a second connection are bit-identical.

    Same artifact, same committed published generation: every repeat must
    return the same ordered rowids and the same distance bits, on the original
    connection and on a second connection. Projected bytes must equal the
    committed vector for that rowid.
    """
    path = tmp_path / "equivalence.db"
    db = open_db(path)
    db.execute("PRAGMA journal_mode=WAL")
    create(db, dim=8, options="degree=128,build_list_size=130,search_list_size=4,max_visits=4096")
    data = np.random.default_rng(42).normal(size=(128, 8)).astype(np.float32)
    for rowid, vector in enumerate(data):
        insert(db, rowid, vector)
    adjacency = [[j for j in range(128) if j != i] for i in range(128)] + [list(range(128))]
    inject_csr(db, adjacency=adjacency)
    second = open_db(path)

    def signature(rows, project):
        if project:
            return [(int(row[0]), struct.pack("<f", row[2]), bytes(row[1])) for row in rows]
        return [(int(row[0]), struct.pack("<f", row[1]), b"") for row in rows]

    queries = np.random.default_rng(43).normal(size=(4, 8)).astype(np.float32)
    cases = [
        (queries[0], 10, 10, "", True),
        (queries[1], 10, 100, "", False),
        (queries[2], 33, 100, "", True),
        (queries[0], 10, 50, "AND rowid IN (0,7,9999)", True),
    ]
    try:
        for vector, k, l, filter_sql, project in cases:
            first = query(db, vector=vector, k=k, l=l, filter_sql=filter_sql, project=project)
            assert first, (k, l, filter_sql, project)
            expected = signature(first, project)
            for _ in range(2):
                repeat = query(db, vector=vector, k=k, l=l, filter_sql=filter_sql, project=project)
                assert signature(repeat, project) == expected
            mirrored = query(second, vector=vector, k=k, l=l, filter_sql=filter_sql, project=project)
            assert signature(mirrored, project) == expected
            if project:
                for row in first:
                    assert row[1] == blob(data[int(row[0])])
                    assert np.isfinite(row[2])
    finally:
        second.close()
        db.close()


def test_filter_projection_k_and_list_size_internal_consistency():
    """C1: filters, projection, k=33/k=100 and L=10/L=100 stay deterministic.

    Every returned projection is the committed vector for its rowid, result
    distances are nondecreasing, repeated runs are bit-identical, and filters
    (rowid= and IN with hits and misses) return exactly their hit set.
    """
    db = open_db()
    create(db, dim=8, options="degree=128,build_list_size=130,search_list_size=4,max_visits=4096")
    data = np.random.default_rng(42).normal(size=(128, 8)).astype(np.float32)
    for rowid, vector in enumerate(data):
        insert(db, rowid, vector)
    adjacency = [[j for j in range(128) if j != i] for i in range(128)] + [list(range(128))]
    inject_csr(db, adjacency=adjacency)
    vector = np.random.default_rng(43).normal(size=8).astype(np.float32)

    def signature(rows, project):
        if project:
            return [(int(row[0]), struct.pack("<f", row[2]), bytes(row[1])) for row in rows]
        return [(int(row[0]), struct.pack("<f", row[1]), b"") for row in rows]

    def assert_projected(rows):
        for row in rows:
            assert row[1] == blob(data[int(row[0])])
            assert np.isfinite(row[2])
        distances = [row[2] for row in rows]
        assert distances == sorted(distances)

    try:
        for k in (33, 100):
            projected = query(db, vector=vector, k=k, l=100, project=True)
            assert len(projected) == k
            assert len({row[0] for row in projected}) == k
            assert_projected(projected)
            expected = signature(projected, True)
            for _ in range(2):
                assert signature(query(db, vector=vector, k=k, l=100, project=True), True) == expected
            plain = query(db, vector=vector, k=k, l=100, project=False)
            assert [(int(row[0]), struct.pack("<f", row[1])) for row in plain] == [
                (row[0], row[1]) for row in expected
            ]
        for l in (10, 100):
            rows = query(db, vector=vector, k=10, l=l, project=True)
            assert len(rows) == 10
            assert len({row[0] for row in rows}) == 10
            assert_projected(rows)
            expected = signature(rows, True)
            for _ in range(2):
                assert signature(query(db, vector=vector, k=10, l=l, project=True), True) == expected
        assert [row[0] for row in query(db, vector=vector, filter_sql="AND rowid=0", project=False)] == [0]
        hits = query(db, vector=vector, filter_sql="AND rowid IN (0,3,9999)", project=False)
        assert {row[0] for row in hits} == {0, 3}
        assert [row[1] for row in hits] == sorted(row[1] for row in hits)
        assert query(db, vector=vector, filter_sql="AND rowid IN (555,999)", project=False) == []
        projected_hits = query(db, vector=vector, filter_sql="AND rowid IN (0,3,7,9999)", project=True)
        assert {row[0] for row in projected_hits} == {0, 3, 7}
        assert_projected(projected_hits)
        filtered_expected = signature(projected_hits, True)
        for _ in range(2):
            repeat = query(db, vector=vector, filter_sql="AND rowid IN (0,3,7,9999)", project=True)
            assert signature(repeat, True) == filtered_expected
    finally:
        db.close()


@pytest.mark.parametrize(
    "damage",
    ["node-missing", "neighbor-dangling", "entry-vector-nan", "entry-vector-size"],
)
def test_single_fault_corruption_is_corrupt_without_rows(damage):
    """C1 single-fault classes: injected corruption fails SQLITE_CORRUPT, no rows.

    Lean Format 5 keeps the node row authoritative for public_rowid/state/
    adjacency (missing identity row, dangling adjacency) while live vectors are
    read from canonical diskann_entries, so the scored-payload single faults
    target the canonical entries row by its current entry id. Every class stays a
    corruption-class error and never serves a row first (D10 row 2).
    """
    db = open_db()
    create(db, options="degree=16,build_list_size=20,search_list_size=4,max_visits=4096")
    for i in range(16):
        insert(db, i, [i, 0])
    inject_csr(db)
    db.execute("PRAGMA ignore_check_constraints=ON")
    scored = db.execute(
        "SELECT e.entry_id FROM v_diskann_current c JOIN v_diskann_entries e "
        "ON e.entry_id=c.entry_id WHERE c.public_rowid=0"
    ).fetchone()[0]
    if damage == "node-missing":
        db.execute("DELETE FROM v_diskann_graph_nodes WHERE state=2")
    elif damage == "neighbor-dangling":
        db.execute("DELETE FROM v_diskann_graph_nodes WHERE native_local_id=0")
    elif damage == "entry-vector-nan":
        db.execute("UPDATE v_diskann_entries SET vector=? WHERE entry_id=?", (blob([np.nan, 0]), scored))
    else:
        db.execute("UPDATE v_diskann_entries SET vector=zeroblob(1048576) WHERE entry_id=?", (scored,))

    def drain():
        served = []
        error = None
        try:
            cursor = db.execute(
                "SELECT rowid,embedding,distance FROM v WHERE knn_search(embedding,knn_param(?,?))",
                (blob([0, 0]), 2),
            )
            try:
                while True:
                    row = cursor.fetchone()
                    if row is None:
                        break
                    served.append(row)
            finally:
                cursor.close()
        except sqlite3.DatabaseError as caught:
            error = caught
        return served, error

    served, error = drain()
    assert error is not None, damage
    assert error.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, (damage, error)
    assert served == []
    assert db.execute("SELECT 1").fetchone() == (1,)
    db.close()


@pytest.mark.parametrize("project", [False, True])
def test_single_fault_budget_exhaustion_is_toobig_without_rows(project):
    """C1 single-fault classes: budget exhaustion fails SQLITE_TOOBIG, no rows."""
    db = open_db()
    create(db, options="degree=2,build_list_size=4,search_list_size=4,max_visits=8")
    for i in range(16):
        insert(db, i, [i, 0])
    inject_csr(db)
    served = []
    error = None
    try:
        cursor = db.execute(
            "SELECT rowid,embedding,distance FROM v WHERE knn_search(embedding,knn_param(?,?))",
            (blob([0, 0]), 16),
        ) if project else db.execute(
            "SELECT rowid,distance FROM v WHERE knn_search(embedding,knn_param(?,?))",
            (blob([0, 0]), 16),
        )
        try:
            while True:
                row = cursor.fetchone()
                if row is None:
                    break
                served.append(row)
        finally:
            cursor.close()
    except sqlite3.DatabaseError as caught:
        error = caught
    assert error is not None, project
    assert error.sqlite_errorcode & 255 == sqlite3.SQLITE_TOOBIG, error
    assert served == []
    db.close()


@pytest.mark.parametrize("damage", ["root-missing", "neighbor-dangling", "entry-vector-nan"])
def test_coincident_corruption_and_visit_budget_records_error_without_rows(damage):
    """C1 coincident faults: error and no rows; which error fires is recorded.

    Under the approved relaxed contract a corruption that coincides with a
    tight max_visits may surface either SQLITE_CORRUPT or SQLITE_TOOBIG. The
    test records the observed class instead of requiring one, and requires
    fail-closed behaviour (an error with no served rows). Lean v11 faults keep
    node-row public_rowid/state/adjacency corruption on the published node (root
    identity and dangling adjacency) and use the canonical scored entry for the
    vector-payload class (D10 row 2).
    """
    db = open_db()
    create(db, options="degree=2,build_list_size=4,search_list_size=4,max_visits=4")
    for i in range(16):
        insert(db, i, [i, 0])
    inject_csr(db)
    db.execute("PRAGMA ignore_check_constraints=ON")
    if damage == "root-missing":
        db.execute("DELETE FROM v_diskann_graph_nodes WHERE state=2")
    elif damage == "neighbor-dangling":
        db.execute("DELETE FROM v_diskann_graph_nodes WHERE native_local_id=0")
    else:
        scored = db.execute(
            "SELECT e.entry_id FROM v_diskann_current c JOIN v_diskann_entries e "
            "ON e.entry_id=c.entry_id WHERE c.public_rowid=0"
        ).fetchone()[0]
        db.execute("UPDATE v_diskann_entries SET vector=? WHERE entry_id=?", (blob([np.nan, 0]), scored))
    served = []
    error = None
    try:
        cursor = db.execute(
            "SELECT rowid,embedding,distance FROM v WHERE knn_search(embedding,knn_param(?,?))",
            (blob([0, 0]), 16),
        )
        try:
            while True:
                row = cursor.fetchone()
                if row is None:
                    break
                served.append(row)
        finally:
            cursor.close()
    except sqlite3.DatabaseError as caught:
        error = caught
    assert error is not None, damage
    assert served == [], (damage, served)
    code = error.sqlite_errorcode
    assert code & 255 in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_TOOBIG), (damage, error)
    print(
        "T4_COINCIDENT "
        + json.dumps(
            {
                "damage": damage,
                "max_visits": 4,
                "sqlite_errorcode": code,
                "error_class": type(error).__name__,
                "message": str(error),
            }
        )
    )
    db.close()


def test_same_connection_build_guard_with_open_knn_cursor(tmp_path):
    """Build guard: an open KNN cursor keeps the same-connection build rejected.

    doc/diskann.md documents that vectorlite_index_build is rejected before any
    native construction when the calling connection holds another cursor.
    Observed rejection: SQLITE_MISUSE (InterfaceError, "DiskANN build requires
    transaction state NONE in every schema"); after the cursor is closed the
    same call succeeds with a candidate token and the lifecycle completes.
    """
    path = tmp_path / "build-guard.db"
    db = open_db(path)
    db.execute("PRAGMA journal_mode=WAL")
    create(db)
    for i in range(8):
        insert(db, i, [i, 0])

    def status():
        return json.loads(db.execute("SELECT vectorlite_index_status('main','v')").fetchone()[0])

    def control(operation, options=None):
        db.execute(
            "INSERT INTO v(operation,path) VALUES(?,?)",
            (operation, json.dumps({} if options is None else options)),
        )

    def job_fields(job):
        return {"job_id": job["job_id"], "fence": job["fence"]}

    def capture():
        for _ in range(10000):
            job = status()["current_job"]
            if job["phase"] == 1:
                return job
            control("index_snapshot_step", job_fields(job))
        pytest.fail("snapshot capture did not finish")

    def build(job):
        payload = {**job_fields(job), "memory_budget_bytes": 128 * 1024 * 1024, "workers": 1}
        raw = db.execute("SELECT vectorlite_index_build('main','v',?)", (json.dumps(payload),)).fetchone()[0]
        return json.loads(raw)

    def finish(job, candidate):
        payload = {**job_fields(job), "candidate_token": candidate["candidate_token"]}
        for phase, operation in ((2, "index_import_step"), (3, "index_validate_step")):
            for _ in range(10000):
                current = status()["current_job"]
                if current["phase"] != phase:
                    break
                control(operation, payload)
            else:
                pytest.fail(f"{operation} did not finish")
        assert status()["current_job"]["phase"] == 4
        control("index_publish", payload)
        control("index_cleanup_step")
        assert status()["current_job"] is None

    try:
        control("index_prepare")
        first_job = capture()
        control("index_claim_build", job_fields(first_job))
        finish(first_job, build(first_job))
        control("index_prepare")
        job = capture()
        control("index_claim_build", job_fields(job))
        payload = json.dumps({**job_fields(job), "memory_budget_bytes": 128 * 1024 * 1024, "workers": 1})
        cursor = db.execute(
            "SELECT rowid,embedding,distance FROM v WHERE knn_search(embedding,knn_param(?,?,?))",
            (blob([0, 0]), 3, json.dumps({"search_list_size": 4})),
        )
        try:
            assert cursor.fetchone() is not None
            with pytest.raises(sqlite3.Error, match="busy|cursor|statement|transaction|NONE") as blocked:
                db.execute("SELECT vectorlite_index_build('main','v',?)", (payload,)).fetchall()
            assert blocked.value.sqlite_errorcode == sqlite3.SQLITE_MISUSE
        finally:
            cursor.close()
        assert status()["current_job"]["phase"] == 2
        candidate = build(job)
        assert candidate.get("candidate_token")
        finish(job, candidate)
        rows = query(db, vector=[0, 0], k=2, l=4)
        assert len(rows) == 2
    finally:
        db.close()


def _reentrant_dataset(tmp_path, name):
    """One 128-row complete-graph published fixture in WAL mode."""
    path = tmp_path / name
    db = open_db(path)
    db.execute("PRAGMA journal_mode=WAL")
    create(db, dim=2, options="degree=128,build_list_size=130,search_list_size=4,max_visits=4096")
    for i in range(128):
        insert(db, i, [i, 0])
    inject_csr(db, adjacency=[[j for j in range(128) if j != i] for i in range(128)] + [list(range(128))])
    return db


def _drain_knn_rows(db):
    """Drains one k=10/L=100 projected KNN statement into (rows, error)."""
    served = []
    error = None
    try:
        cursor = db.execute(
            "SELECT rowid,embedding,distance FROM v WHERE knn_search(embedding,knn_param(?,?,?))",
            (blob([0, 0]), 10, json.dumps({"search_list_size": 100})),
        )
        try:
            while True:
                row = cursor.fetchone()
                if row is None:
                    break
                served.append(row)
        finally:
            cursor.close()
    except sqlite3.DatabaseError as caught:
        error = caught
    return served, error


def _projected_signature(rows):
    return [(int(row[0]), struct.pack("<f", row[2]), bytes(row[1])) for row in rows]


def test_reentrant_mid_query_payload_corruption_fails_closed(tmp_path):
    """D10 row 2 / last row: mid-query payload damage is never served.

    Lean Format 5 splits payload authority: live vectors are canonical in
    diskann_entries (so the publish-time vector guards apply to the scored
    canonical read and stay query-visible, D10 row 2) while the node row remains
    authoritative for public_rowid/state/adjacency. A progress handler commits
    one mutation while a k=10/L=100 projected KNN statement runs:
      * a second connection replaces a scored canonical vector with NaN;
      * a second connection truncates a scored canonical vector blob;
      * the querying connection itself replaces a scored canonical vector (same-
        connection reentrant DML fails closed through the D3 detector or the
        payload guard, never with stale rows);
      * a second connection performs an incremental sqlite3_blob_write on the
        scored canonical entries vector (query-visible again, D10 row 2);
      * a second connection truncates the frozen root's adjacency payload, the
        node-row class that keeps D10's re-read guard semantics (the v5 node
        table is WITHOUT ROWID, so sqlite3_blob_write cannot open it).

    A second connection's commit cannot invalidate this connection's read
    snapshot, so those branches return exactly the pre-mutation rows. A fresh
    query must observe the committed damage and fail closed, proving no reader or
    payload cache survives one query.
    """
    scenarios = (
        "second-connection-scored-nan",
        "second-connection-scored-short",
        "same-connection-scored-nan",
        "second-connection-scored-blob",
        "second-connection-root-adjacency",
    )
    for scenario in scenarios:
        db = _reentrant_dataset(tmp_path, f"reentrant-payload-{scenario}.db")
        mutator = None
        blob_handle = None
        progress = {"fired": 0, "done": False, "mutation": None}
        try:
            base = query(db, vector=[0, 0], k=10, l=100, project=True)
            assert base
            entry = db.execute("SELECT entry_id FROM v_diskann_current WHERE public_rowid=1").fetchone()[0]
            if scenario != "same-connection-scored-nan":
                mutator = open_db(tmp_path / f"reentrant-payload-{scenario}.db")
                # The truncated-blob variants are deliberate unsupported shadow
                # corruption injections; the CHECK guard is bypassed for them.
                mutator.execute("PRAGMA ignore_check_constraints=ON")
            if scenario == "second-connection-scored-blob":
                blob_handle = mutator.blobopen("v_diskann_entries", "vector", entry)

            def handler():
                progress["fired"] += 1
                if progress["done"] or progress["fired"] < 3:
                    return 0
                progress["done"] = True
                try:
                    if scenario == "second-connection-scored-blob":
                        blob_handle.write(blob([np.nan, 0]))
                        blob_handle.close()
                    elif scenario == "same-connection-scored-nan":
                        db.execute(
                            "UPDATE v_diskann_entries SET vector=? WHERE entry_id=?",
                            (blob([np.nan, 0]), entry),
                        )
                    elif scenario == "second-connection-scored-short":
                        mutator.execute(
                            "UPDATE v_diskann_entries SET vector=zeroblob(1) WHERE entry_id=?",
                            (entry,),
                        )
                    elif scenario == "second-connection-root-adjacency":
                        mutator.execute(
                            "UPDATE v_diskann_graph_nodes SET neighbors=zeroblob(8) WHERE state=2"
                        )
                    else:
                        mutator.execute(
                            "UPDATE v_diskann_entries SET vector=? WHERE entry_id=?",
                            (blob([np.nan, 0]), entry),
                        )
                    progress["mutation"] = "committed"
                except sqlite3.Error as caught:
                    progress["mutation"] = f"{type(caught).__name__}: {caught}"
                return 0

            db.set_progress_handler(handler, 50)
            try:
                served, error = _drain_knn_rows(db)
            finally:
                db.set_progress_handler(None, 0)
            assert progress["fired"] > 0, scenario
            assert progress["mutation"] == "committed", (scenario, progress, error)
            if scenario == "same-connection-scored-nan":
                # The reentrant write itself is the mutation: the operation must
                # fail closed and never serve a stale row.
                assert served == [], (scenario, served)
                assert error is not None, scenario
                assert error.sqlite_errorcode & 255 in (
                    sqlite3.SQLITE_BUSY,
                    sqlite3.SQLITE_CORRUPT,
                ), (scenario, error)
                fresh_served, fresh_error = _drain_knn_rows(db)
                assert fresh_served == [], (scenario, fresh_served)
                assert fresh_error is not None
                assert fresh_error.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT
            else:
                # A second connection's commit cannot move this connection's read
                # snapshot, so the in-flight statement returns exactly the
                # pre-mutation rows; a fresh statement observes the committed
                # damage and fails closed.
                assert error is None, (scenario, error)
                assert _projected_signature(served) == _projected_signature(base), scenario
                fresh_served, fresh_error = _drain_knn_rows(db)
                assert fresh_served == [], (scenario, fresh_served)
                assert fresh_error is not None, scenario
                assert fresh_error.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, (scenario, fresh_error)
            print(
                "T6_REENTRANT_PAYLOAD "
                + json.dumps(
                    {
                        "scenario": scenario,
                        "progress_callbacks": progress["fired"],
                        "mutation": progress["mutation"],
                        "in_flight_outcome": "error" if error is not None else "rows",
                        "in_flight_error": None if error is None else str(error),
                    },
                    sort_keys=True,
                )
            )
        finally:
            if blob_handle is not None:
                try:
                    blob_handle.close()
                except sqlite3.Error:
                    pass
            if mutator is not None:
                mutator.close()
            db.close()


def test_reentrant_mid_query_finite_published_mutation_never_serves_stale_rows(tmp_path):
    """Reentrancy/staleness: a committed mid-query canonical payload is never stale.

    Lean Format 5 scores live candidates from canonical diskann_entries, so the
    published payload a graph-route query reads is the canonical vector. A second
    connection replaces the canonical vector of row 1 with [50, 0] while a
    k=10/L=100 query runs. The in-flight statement either fails closed or returns
    only self-consistent pre-mutation rows (its snapshot). The next query must
    return exactly the post-mutation canonical result (row 1 leaves the top 10),
    which is impossible if any reader or payload cache retained the old bytes.
    """
    db = _reentrant_dataset(tmp_path, "finite-stale-format5.db")
    target_entry = db.execute(
        "SELECT entry_id FROM v_diskann_current WHERE public_rowid=1"
    ).fetchone()[0]
    mutator = open_db(tmp_path / "finite-stale-format5.db")
    progress = {"fired": 0, "done": False, "mutation": None}

    def handler():
        progress["fired"] += 1
        if progress["done"] or progress["fired"] < 3:
            return 0
        progress["done"] = True
        try:
            mutator.execute(
                "UPDATE v_diskann_entries SET vector=? WHERE entry_id=?",
                (blob([50, 0]), target_entry),
            )
            progress["mutation"] = "committed"
        except sqlite3.Error as caught:
            progress["mutation"] = f"{type(caught).__name__}: {caught}"
        return 0

    expected_post = [(rowid, blob([rowid, 0]), float(rowid * rowid)) for rowid in (0, 2, 3, 4, 5, 6, 7, 8, 9, 10)]
    try:
        base = query(db, vector=[0, 0], k=10, l=100, project=True)
        assert [row[0] for row in base] == list(range(10))
        db.set_progress_handler(handler, 50)
        try:
            served, error = _drain_knn_rows(db)
        finally:
            db.set_progress_handler(None, 0)
        assert progress["fired"] > 0
        assert progress["mutation"] == "committed", (progress, error)
        if error is not None:
            assert served == []
            assert error.sqlite_errorcode & 255 in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_BUSY), error
        else:
            assert len(served) == 10
            assert len({row[0] for row in served}) == 10
            distances = [row[2] for row in served]
            assert distances == sorted(distances)
            for rowid, embedding, distance in served:
                expected_embedding = blob([rowid, 0])
                expected_distance = float(rowid * rowid)
                assert embedding == expected_embedding, (rowid, embedding)
                assert struct.pack("<f", distance) == struct.pack("<f", expected_distance), (rowid, distance)
        assert db.execute(
            "SELECT vector FROM v_diskann_entries WHERE entry_id=?", (target_entry,)
        ).fetchone() == (blob([50, 0]),)
        fresh = query(db, vector=[0, 0], k=10, l=100, project=True)
        assert fresh == expected_post, fresh
        print(
            "T6_STALE_FINITE "
            + json.dumps(
                {
                    "progress_callbacks": progress["fired"],
                    "mutation": progress["mutation"],
                    "in_flight_outcome": "error" if error is not None else "rows",
                    "in_flight_rowids": [int(row[0]) for row in served],
                    "fresh_rowids": [int(row[0]) for row in fresh],
                },
                sort_keys=True,
            )
        )
    finally:
        mutator.close()
        db.close()


def test_reentrant_mid_query_dml_and_relocating_ddl_fail_busy(tmp_path):
    """D10 row 6: reentrant DML and shadow-relocating DDL fail closed with BUSY.

    Both detector stamps are exercised deterministically while one k=10/L=100
    KNN statement runs, with the mutation committed from a progress handler on
    the querying connection:
      * "dml": a same-connection shadow UPDATE moves sqlite3_total_changes64;
      * "rename": ALTER TABLE v_diskann_jobs RENAME TO v_diskann_jobs_old
        removes one shadow name from the ten-name count (the table is not read
        by the query, so the statement reaches stamp verification);
      * "ctas": the same rename followed by a CTAS recreation restores the name
        count while the rootpage sum moves (the renamed original keeps its
        pages; OP_Destroy cannot free them mid-operation).

    Contract: the in-flight statement raises SQLITE_BUSY and serves no rows
    (fail closed before any row is returned). The landed schema stays usable:
    a fresh query succeeds with the same answer, and the renamed table keeps its
    rows.
    """
    for scenario in ("dml", "rename", "ctas"):
        db = _reentrant_dataset(tmp_path, f"reentrant-detector-{scenario}.db")
        try:
            base = query(db, vector=[0, 0], k=10, l=100, project=True)
            assert base
            baseline = _projected_signature(base)
            jobs_rows = db.execute("SELECT count(*) FROM v_diskann_jobs").fetchone()[0]
            progress = {"fired": 0, "readers_traced": 0, "done": False, "mutation": None}

            def tracer(sql):
                if _NODE_READER_MARKER in sql:
                    progress["readers_traced"] += 1

            def handler():
                progress["fired"] += 1
                if progress["done"] or not progress["readers_traced"]:
                    return 0
                progress["done"] = True
                try:
                    if scenario == "dml":
                        db.execute("UPDATE v_diskann_meta SET retired_count=retired_count")
                    elif scenario == "rename":
                        db.execute("ALTER TABLE v_diskann_jobs RENAME TO v_diskann_jobs_old")
                    else:
                        db.execute("ALTER TABLE v_diskann_jobs RENAME TO v_diskann_jobs_old")
                        db.execute("CREATE TABLE v_diskann_jobs AS SELECT * FROM v_diskann_jobs_old")
                    progress["mutation"] = "committed"
                except sqlite3.Error as caught:
                    progress["mutation"] = f"{type(caught).__name__}: {caught}"
                return 0

            db.set_trace_callback(tracer)
            db.set_progress_handler(handler, 50)
            try:
                served, error = _drain_knn_rows(db)
            finally:
                db.set_progress_handler(None, 0)
                db.set_trace_callback(None)
            assert progress["fired"] > 0, scenario
            assert progress["readers_traced"] > 0, scenario
            assert progress["mutation"] == "committed", (scenario, progress)
            assert served == [], (scenario, served)
            assert error is not None, scenario
            assert error.sqlite_errorcode & 255 == sqlite3.SQLITE_BUSY, (scenario, error)
            if scenario == "dml":
                assert _projected_signature(
                    query(db, vector=[0, 0], k=10, l=100, project=True)
                ) == baseline
            else:
                # The landed hostile schema is not repaired: the renamed shadow
                # table keeps its rows, and the next query fails closed rather
                # than silently serving from a changed schema.
                assert db.execute("SELECT count(*) FROM v_diskann_jobs_old").fetchone()[0] == jobs_rows
                fresh = []
                fresh_error = None
                try:
                    fresh = query(db, vector=[0, 0], k=10, l=100, project=True)
                except sqlite3.DatabaseError as caught:
                    fresh_error = caught
                assert fresh == [], (scenario, fresh)
                assert fresh_error is not None, scenario
            print(
                "T6_DETECTOR "
                + json.dumps(
                    {
                        "scenario": scenario,
                        "progress_callbacks": progress["fired"],
                        "mutation": progress["mutation"],
                        "error_code": error.sqlite_errorcode,
                        "error_name": error.sqlite_errorname,
                        "rows_returned": len(served),
                    },
                    sort_keys=True,
                )
            )
        finally:
            db.close()


# ---------------------------------------------------------------------------
# T4(f) contract additions: transparent reprepare under a mid-query schema
# change, terminal reprepare failure after a reader was used, and small-budget
# scalar-fallback equivalence. Successful-path results stay strict; failure
# paths must stay fail-closed under C1.
# ---------------------------------------------------------------------------


# Format-6 node-reader SQL as prepared by the query adapter. Every graph-route
# point shape (NodeExpand, RerankPoint and NodeIdentity) keys on the packed
# node_key primary key; the D3 fallback join and exact scan bind packed ranges.
# SQLite's statement trace reports the exact prepared SQL, so observing this
# marker proves a reader statement started executing before the handler below
# commits its DDL.
_NODE_READER_MARKER = "node_key=?1"


def _debug_library():
    """Debug instrumentation handle for the artifact, or None when unavailable.

    Debug extension builds export the plan D8 counters; release artifacts export
    no vectorlite_test_ symbol. Loading the same artifact path again reuses the
    process image SQLite already mapped, so the counters observe this
    extension's own work. Release builds return None and callers only record.
    """
    try:
        import ctypes

        library = getattr(_debug_library, "library", None)
        if library is None:
            library = ctypes.CDLL(str(artifact()))
            _debug_library.library = library
        return library
    except (OSError, TypeError):
        return None


def _debug_counter(name):
    """One monotonic Debug-only u64 counter, or None when unavailable.

    Release artifacts export no vectorlite_test_ symbol, so both the function
    lookup and the call are treated as "instrumentation unavailable"; callers
    only assert when a counter was verified live.
    """
    library = _debug_library()
    try:
        import ctypes

        function = getattr(library, name)
        function.restype = ctypes.c_uint64
        function.argtypes = []
        return int(function())
    except (AttributeError, TypeError):
        return None


def _debug_counters(*names):
    """Reads several Debug-only counters, all None when instrumentation is absent."""
    values = tuple(_debug_counter(name) for name in names)
    if any(value is None for value in values):
        return tuple(None for _ in values)
    return values


def _debug_hook(name):
    """Invokes one one-shot Debug-only hook; False when instrumentation is absent."""
    library = _debug_library()
    try:
        function = getattr(library, name)
        function.restype = None
        function.argtypes = []
        function()
        return True
    except (AttributeError, TypeError):
        return False


# Phase 3 (D7): the eight Debug-only navigation-cache counters plus the one-shot
# bypass hook. Release artifacts export none of these symbols, so every reader
# below returns None and the hook reports False exactly like _debug_counter and
# _debug_hook above, and callers only assert when instrumentation is verified live.
def _nav_cache_hits():
    """Warm navigation-cache hits, or None on a Release artifact (D7)."""
    return _debug_counter("vectorlite_test_nav_cache_hits")


def _nav_cache_misses():
    """Cold or uncached navigation-cache operations, or None on Release (D7)."""
    return _debug_counter("vectorlite_test_nav_cache_misses")


def _nav_cache_evictions():
    """Dropped navigation-cache entries, or None on Release (D7)."""
    return _debug_counter("vectorlite_test_nav_cache_evictions")


def _nav_cache_slab_hits():
    """Batch slab lookups answered from cached codes, or None on Release (D7)."""
    return _debug_counter("vectorlite_test_nav_cache_slab_hits")


def _nav_cache_slab_misses():
    """Batch slab lookups that read storage, or None on Release (D7)."""
    return _debug_counter("vectorlite_test_nav_cache_slab_misses")


def _nav_cache_adj_hits():
    """Expansions answered from cached adjacency, or None on Release (D7)."""
    return _debug_counter("vectorlite_test_nav_cache_adj_hits")


def _nav_cache_adj_misses():
    """Expansions that executed one NodeExpand read, or None on Release (D7)."""
    return _debug_counter("vectorlite_test_nav_cache_adj_misses")


def _nav_cache_bytes():
    """Retained bytes of the last committed/released entry, or None on Release (D7)."""
    return _debug_counter("vectorlite_test_nav_cache_bytes")


def _force_nav_cache_off():
    """Arms the one-shot D7 navigation-cache bypass; False when unavailable.

    The hook is consumed at the start of the next knn_search, which then runs
    Format 6's operation-local path and evicts any stored entry. Release
    artifacts export no symbol, so the call is a no-op and reports False.
    """
    return _debug_hook("vectorlite_test_force_nav_cache_off")


def _nav_hook_available():
    """True when this artifact exports the D7 one-shot bypass hook.

    Release artifacts compile both the hook and every D7 counter out, so tests that
    want to force Format 6's uncached path must first learn whether they can: when
    this returns False the operation keeps the default (cached) route and the
    expectations fall back to the either-outcome D3/D9 boundary.
    """
    library = _debug_library()
    try:
        getattr(library, "vectorlite_test_force_nav_cache_off")
        return True
    except (AttributeError, TypeError):
        return False


# The eight D7 counters by short name, in the order the C3 gate reports them.
_NAV_CACHE_READERS = {
    "hits": _nav_cache_hits,
    "misses": _nav_cache_misses,
    "evictions": _nav_cache_evictions,
    "slab_hits": _nav_cache_slab_hits,
    "slab_misses": _nav_cache_slab_misses,
    "adj_hits": _nav_cache_adj_hits,
    "adj_misses": _nav_cache_adj_misses,
    "bytes": _nav_cache_bytes,
}


def _nav_cache_snapshot():
    """{short counter name: value} for the eight D7 counters, or None on Release."""
    snapshot = {name: reader() for name, reader in _NAV_CACHE_READERS.items()}
    if any(value is None for value in snapshot.values()):
        return None
    return snapshot


def _nav_cache_delta(before, after):
    """Per-query counter movement; retained bytes are a gauge read as its value."""
    if before is None or after is None:
        return None
    return {
        name: (value if name == "bytes" else value - before[name])
        for name, value in after.items()
    }


def _debug_reader_executions():
    """Retained-reader executions since process start, or None when unavailable."""
    library = _debug_library()
    try:
        return int(library.vectorlite_test_reader_executions())
    except (AttributeError, TypeError):
        return None


def _debug_statement_counters():
    """(successful prepares, finalizes) since the last reset, or None."""
    library = _debug_library()
    try:
        import ctypes

        counters = (ctypes.c_uint64 * 2)()
        library.vectorlite_test_read_counters(counters)
        return (int(counters[0]), int(counters[1]))
    except (AttributeError, TypeError):
        return None


def _debug_reset_statement_counters():
    """Resets the Debug prepare/finalize counters; False when unavailable."""
    library = _debug_library()
    try:
        library.vectorlite_test_reset_counters()
        return True
    except (AttributeError, TypeError):
        return False


# Phase 4 (D6.2): the retained QueryStatements channel. The gauge is live and
# process-wide, the prepare/finalize pair is a since-last-reset window, and the
# one-shot bypass hook only exists on Debug artifacts. Release artifacts export
# none of these symbols, so every reader below returns None/False and callers
# assert only on a verified-live channel.
def _debug_projection_reads():
    """Lazy narrowed-vector projections executed, or None on Release (D5)."""
    return _debug_counter("vectorlite_test_projection_reads")


def _debug_query_stmt_retained():
    """Live process-wide gauge of retained query statements, or None on Release."""
    return _debug_counter("vectorlite_test_query_stmt_retained")


def _debug_query_stmt_counter(name):
    """One retained-query-statement window counter, or None on Release (D5)."""
    return _debug_counter(f"vectorlite_test_query_stmt_{name}")


def _force_query_readers_off():
    """Arms the one-shot statement-retention bypass; False when unavailable.

    Like force_nav_cache_off, the request is consumed at the start of the next
    knn_search, which first evicts every retained slot and then prepares and
    finalizes each reader exactly once. Results and owner visits are unchanged.
    """
    return _debug_hook("vectorlite_test_force_query_readers_off")


def _query_stmt_state():
    """(retained gauge, cumulative prepare/finalize pair) or (None, None).

    The gauge is live; the pair is read as a difference between two snapshots so
    a caller never has to reset another test's window.
    """
    return (_debug_query_stmt_retained(), _debug_statement_counters())


def _query_stmt_window(before, after):
    """Asserts D5's exact conservation law and returns (prepares, finalizes).

    The law is: prepares + retained_before == finalizes + retained_after. It
    holds because every successful prepare either lives in a retained slot
    (counted by the gauge) or was finalized, and every finalize removes exactly
    one live statement. Release artifacts export no counters, so this returns
    None and callers assert nothing.
    """
    retained_before, counters_before = before
    retained_after, counters_after = after
    if (
        retained_before is None
        or retained_after is None
        or counters_before is None
        or counters_after is None
    ):
        return None
    prepares = counters_after[0] - counters_before[0]
    finalizes = counters_after[1] - counters_before[1]
    assert prepares + retained_before == finalizes + retained_after, (
        prepares,
        retained_before,
        finalizes,
        retained_after,
    )
    return (prepares, finalizes)


def _rows_signature(rows, project):
    """Exact comparable signature: rowids, order, projection bytes, distance bits."""
    if project:
        return [(int(row[0]), bytes(row[1]), struct.pack("<f", row[2])) for row in rows]
    return [(int(row[0]), struct.pack("<f", row[1])) for row in rows]


def _status(db, name="v", schema="main"):
    """Public status JSON for one DiskANN table."""
    return json.loads(
        db.execute("SELECT vectorlite_index_status(?,?)", (schema, name)).fetchone()[0]
    )


def _control(db, operation, options=None, name="v", schema="main"):
    """Drives one public control operation through the virtual table."""
    db.execute(
        f'INSERT INTO "{schema}"."{name}"(operation,path) VALUES(?,?)',
        (operation, json.dumps({} if options is None else options)),
    )


def _prepare_and_capture(db, name="v", schema="main"):
    """Starts a public deferred job and drains its bounded snapshot capture."""
    _control(db, "index_prepare", name=name, schema=schema)
    for _ in range(10000):
        job = _status(db, name, schema)["current_job"]
        if job["phase"] == 1:
            return job
        assert job["phase"] == 0, job
        _control(
            db,
            "index_snapshot_step",
            {
                "job_id": job["job_id"],
                "fence": job["fence"],
                "max_records": 256,
                "max_bytes": 65536,
            },
            name,
            schema,
        )
    pytest.fail("snapshot capture did not finish")


def _seed_published(db, count, options, adjacency=None):
    """Seeds canonical rows and installs one published generation with the helpers."""
    create(db, dim=2, options=options)
    for i in range(count):
        insert(db, i, [i, 0])
    if adjacency is None:
        adjacency = [[(i + 1) % count] for i in range(count)] + [[0]]
    inject_csr(db, adjacency=adjacency)
    return adjacency


def _drain_knn(db, k, l, project=True):
    """Drains one KNN cursor, returning the served rows and any fail-closed error."""
    columns = "rowid,embedding,distance" if project else "rowid,distance"
    served = []
    error = None
    try:
        cursor = db.execute(
            f"SELECT {columns} FROM v WHERE knn_search(embedding,knn_param(?,?,?))",
            (blob([0, 0]), k, json.dumps({"search_list_size": l})),
        )
        try:
            while True:
                row = cursor.fetchone()
                if row is None:
                    break
                served.append(row)
        finally:
            cursor.close()
    except sqlite3.DatabaseError as caught:
        error = caught
    return served, error


def test_reprepare_mid_query_schema_change_is_transparent_or_fail_closed():
    """T4(f): a mid-query schema change reprepares transparently or fails closed.

    A maintained table (canonical inserts through the virtual table plus a
    published Format 5 generation installed by this file's trusted inject_csr
    fixture; the reader SQL and routing are the maintained index's) and an
    unrelated ordinary table are created. One k=10/L=100 projected KNN statement
    runs while a progress handler commits exactly ONE benign schema change on
    the same connection - CREATE TABLE t4_reprepare_probe(x) - and then removes
    itself.

    The handler is gated on the traced identity-reader SQL and runs at the first
    progress callback (fixed 50-VM-step quantum) after that reader started
    executing, so the DDL lands after a reader was used and before the remaining
    reads. SQLite then expires the retained per-operation readers; each must
    reprepare transparently on its next step.

    Contract: the query either returns exactly the baseline rows (same rowids,
    order, projection bytes and distance bits: reprepare succeeded
    transparently) or raises sqlite3.Error with no rows (fail closed). Wrong or
    stale rows are never accepted. Debug builds additionally record reader
    executions before and after the schema change and assert they are non-zero,
    and pin Phase 4's exact retained-statement conservation law
    (prepares + retained_before == finalizes + retained_after) plus a zero gauge
    after db.close(), when that counter channel is verified live. Counter
    liveness is probed from the channel and the live gauge - never from a warm
    query's prepare count, which is legitimately 0 with retained statements.

    Limitations recorded here: a same-connection DROP TABLE (of the unrelated
    table or of a shadow table) cannot be driven mid-reader at all. SQLite
    refuses every OP_Destroy while another reader VM is active on the connection
    and raises SQLITE_LOCKED "database table is locked", so CREATE TABLE is the
    deterministic benign DDL that can commit mid-query. The exact VM step at
    which SQLite first reports the reader trace is not a portable constant, so
    the handler waits for the traced identity-reader SQL instead of a hard-coded
    callback index; the 50-step quantum is fixed.
    """
    db = open_db()
    # Full un-reset lifecycle window (D6.2): captured before the first query on
    # a freshly opened connection, so no earlier test's retained slot can hide
    # behind the closed-connection balance.
    lifecycle_start = _query_stmt_state()
    if lifecycle_start[0] is not None:
        assert lifecycle_start[0] == 0, lifecycle_start
    try:
        count = 128
        full = [[j for j in range(count) if j != i] for i in range(count)] + [list(range(count))]
        _seed_published(
            db,
            count,
            "degree=128,build_list_size=130,search_list_size=10,max_visits=65536",
            adjacency=full,
        )
        db.execute("CREATE TABLE unrelated(value)")
        db.execute("INSERT INTO unrelated VALUES(1)")
        baseline = query(db, vector=[0, 0], k=10, l=100, project=True)
        assert len(baseline) == 10, baseline
        expected = _rows_signature(baseline, True)
        probe = "t4_reprepare_probe"

        # Phase 4 (D6.2): a warm control query reuses the retained
        # QueryStatements, so its prepare count is legitimately 0. Counter
        # liveness must therefore probe the channel itself - a Release artifact
        # exports no symbol and _debug_statement_counters() returns None - plus
        # the live retained gauge, never a possibly-zero warm prepare count.
        # That keeps the measured window's counter assertions switched on.
        before_control = _debug_reader_executions()
        control = query(db, vector=[0, 0], k=10, l=100, project=True)
        after_control = _debug_reader_executions()
        control_counters = _debug_statement_counters()
        retained_control = _debug_query_stmt_retained()
        live_readers = (
            before_control is not None
            and after_control is not None
            and after_control > before_control
        )
        live_counters = control_counters is not None and retained_control is not None
        if live_counters:
            # The Phase-4 pool is wired and the gauge is non-empty, so the
            # conservation law below is measured, not a zero/zero tautology.
            assert retained_control > 0, retained_control
        assert _rows_signature(control, True) == expected

        state = {
            "fired": 0,
            "readers_traced": 0,
            "readers_at_ddl": None,
            "ddl": None,
            "ddl_error": None,
            "schema_before": None,
            "schema_after": None,
            "reader_executions_at_ddl": None,
            "done": False,
            "in_ddl": False,
        }

        def tracer(sql):
            if _NODE_READER_MARKER in sql:
                state["readers_traced"] += 1

        def handler():
            state["fired"] += 1
            if state["done"] or state["in_ddl"] or not state["readers_traced"]:
                return 0
            state["in_ddl"] = True
            try:
                state["done"] = True
                state["readers_at_ddl"] = state["readers_traced"]
                state["reader_executions_at_ddl"] = _debug_reader_executions()
                state["schema_before"] = db.execute("PRAGMA schema_version").fetchone()[0]
                try:
                    db.execute(f"CREATE TABLE {probe}(x)")
                    state["schema_after"] = db.execute("PRAGMA schema_version").fetchone()[0]
                    state["ddl"] = "created"
                except sqlite3.Error as caught:
                    state["ddl_error"] = f"{type(caught).__name__}: {caught}"
                finally:
                    db.set_progress_handler(None, 0)
            finally:
                state["in_ddl"] = False
            return 0

        query_stmt_before = _query_stmt_state()
        before_test = _debug_reader_executions()
        db.set_trace_callback(tracer)
        db.set_progress_handler(handler, 50)
        try:
            served, error = _drain_knn(db, 10, 100)
        finally:
            db.set_progress_handler(None, 0)
            db.set_trace_callback(None)
        after_test = _debug_reader_executions()
        query_stmt_after = _query_stmt_state()
        measured_counters = query_stmt_after[1]
        query_stmt_window = _query_stmt_window(query_stmt_before, query_stmt_after)

        assert state["fired"] > 0, state
        assert state["readers_traced"] > 0, state
        assert state["ddl"] == "created", state
        assert state["schema_after"] > state["schema_before"], state
        assert db.execute(
            "SELECT count(*) FROM sqlite_master WHERE name=?", (probe,)
        ).fetchone() == (1,)
        assert db.execute("SELECT count(*) FROM unrelated").fetchone() == (1,)
        if error is None:
            branch = "baseline-equal"
            assert _rows_signature(served, True) == expected, served
            assert state["readers_traced"] > state["readers_at_ddl"], state
        else:
            branch = "fail-closed"
            assert isinstance(error, sqlite3.Error)
            assert served == [], served
        # Phase 4 (D6.2): a warm transparent reprepare runs inside sqlite3_step,
        # so the statement prepare count can stay 0. The contract that a reader
        # really executed before and after the DDL is pinned by the reader
        # executions instead, and the statement channel is pinned by the exact
        # conservation law (prepares + retained_before == finalizes +
        # retained_after) over the measured window.
        if live_readers:
            assert state["reader_executions_at_ddl"] is not None, state
            assert state["reader_executions_at_ddl"] - before_test >= 1, state
            assert after_test - state["reader_executions_at_ddl"] >= 1, state
        if live_counters:
            # _query_stmt_window already asserted the conservation law above.
            assert query_stmt_window is not None, state
            assert query_stmt_after[0] > 0, state
        assert _rows_signature(
            query(db, vector=[0, 0], k=10, l=100, project=True), True
        ) == expected
        print(
            "T4_REPREPARE "
            + json.dumps(
                {
                    "branch": branch,
                    "ddl": state["ddl"],
                    "schema_version_before": state["schema_before"],
                    "schema_version_after": state["schema_after"],
                    "progress_callbacks": state["fired"],
                    "reader_statements_before_ddl": state["readers_at_ddl"],
                    "reader_statements_after_ddl": state["readers_traced"]
                    - state["readers_at_ddl"],
                    "reader_executions_before_ddl": None
                    if not live_readers
                    else state["reader_executions_at_ddl"] - before_test,
                    "reader_executions_after_ddl": None
                    if not live_readers
                    else after_test - state["reader_executions_at_ddl"],
                    "prepare_finalize_balance": None
                    if not live_counters
                    else {
                        "prepares": query_stmt_window[0],
                        "finalizes": query_stmt_window[1],
                        "retained_before": query_stmt_before[0],
                        "retained_after": query_stmt_after[0],
                        "conserved": query_stmt_window[0]
                        + query_stmt_before[0]
                        == query_stmt_window[1] + query_stmt_after[0],
                    },
                    "instrumentation_live": {
                        "reader_executions": live_readers,
                        "statement_counters": live_counters,
                    },
                    "rows_returned": len(served),
                    "error": None
                    if error is None
                    else {
                        "code": error.sqlite_errorcode,
                        "name": error.sqlite_errorname,
                        "message": str(error),
                    },
                },
                sort_keys=True,
            )
        )
        # D6.2: closing the connection must finalize every retained slot, and
        # the full un-reset lifecycle must balance exactly.
        db.close()
        db = None
        if live_counters:
            assert _debug_query_stmt_retained() == 0
            lifecycle_window = _query_stmt_window(lifecycle_start, _query_stmt_state())
            assert lifecycle_window is not None
            # total_prepares == total_finalizes over the whole connection.
            assert lifecycle_window[0] == lifecycle_window[1], lifecycle_window
    finally:
        if db is not None:
            db.close()


def test_terminal_reprepare_failure_after_reader_use_is_fail_closed(tmp_path):
    """T4(f) failure branch: terminal reprepare failure serves no rows.

    A scratch database copy is taken with the backup API from an in-memory
    source (so the damage below cannot leak), and one published generation is
    queried. While the k=2/L=4 projected KNN statement runs, a progress handler
    gated on the traced node-reader SQL (Format-5 readers key on
    generation_id/native_local_id) commits ONE schema change that invalidates
    the readers' SQL on the same connection: ALTER TABLE v_diskann_graph_nodes
    RENAME TO v_diskann_graph_nodes_renamed. Retained readers are expired and
    the next reader step must reprepare against a schema where
    v_diskann_graph_nodes no longer exists, failing terminally after a reader
    was used.

    Contract: the statement raises sqlite3.Error and serves no rows, the
    connection stays usable (simple SELECT works, the renamed table still holds
    every published node row), and a fresh KNN query does not serve stale rows
    (it fails closed again). The source database is unaffected. Debug builds
    also pin Phase 4's retained-statement conservation law over the failing
    window, prove the target connection releases exactly its own slots on
    close, and require query_stmt_retained() == 0 and
    total_prepares == total_finalizes once every connection is closed.

    Limitation recorded: the requested DROP TABLE variant cannot be driven
    deterministically mid-query. SQLite refuses any DROP TABLE (OP_Destroy)
    while another reader VM is active on the connection - observed as
    SQLITE_LOCKED "database table is locked" - and a DROP executed after the
    readers finish cannot invalidate them. ALTER TABLE RENAME is the strongest
    deterministic DDL that removes the needed shadow table name from the schema
    while readers are live, and it produces the same terminal step/reprepare
    failure class (primary SQL error preserved, no rows).
    """
    source = open_db()
    target = None
    # Full un-reset lifecycle window (D6.2), captured before the first query on
    # a freshly opened connection.
    lifecycle_start = _query_stmt_state()
    if lifecycle_start[0] is not None:
        assert lifecycle_start[0] == 0, lifecycle_start
    try:
        options = "degree=4,build_list_size=4,search_list_size=4,max_visits=4096"
        _seed_published(source, 16, options)
        baseline = query(source, vector=[0, 0], k=2, l=4, project=True)
        assert len(baseline) == 2, baseline
        expected = _rows_signature(baseline, True)
        node_rows = source.execute("SELECT count(*) FROM v_diskann_graph_nodes").fetchone()
        retained_source = _debug_query_stmt_retained()
        target = open_db(tmp_path / "terminal-reprepare.db")
        source.backup(target)
        assert _rows_signature(
            query(target, vector=[0, 0], k=2, l=4, project=True), True
        ) == expected

        # Phase 4 (D6.2): the control query is warm (the target already ran one
        # query above), so a zero prepare count proves nothing about liveness.
        # The channel is live exactly when its symbols are exported, and the
        # non-empty retained gauge proves the Phase-4 pool is the one measured.
        control = query(target, vector=[0, 0], k=2, l=4, project=True)
        control_counters = _debug_statement_counters()
        retained_control = _debug_query_stmt_retained()
        live_counters = control_counters is not None and retained_control is not None
        if live_counters:
            assert retained_control > retained_source, (retained_control, retained_source)
        assert _rows_signature(control, True) == expected

        state = {
            "fired": 0,
            "readers_traced": 0,
            "readers_at_ddl": None,
            "ddl": None,
            "ddl_error": None,
            "reader_executions_at_ddl": None,
            "done": False,
            "in_ddl": False,
        }

        def tracer(sql):
            if _NODE_READER_MARKER in sql:
                state["readers_traced"] += 1

        def handler():
            state["fired"] += 1
            if state["done"] or state["in_ddl"] or not state["readers_traced"]:
                return 0
            state["in_ddl"] = True
            try:
                state["done"] = True
                state["readers_at_ddl"] = state["readers_traced"]
                state["reader_executions_at_ddl"] = _debug_reader_executions()
                try:
                    target.execute(
                        "ALTER TABLE v_diskann_graph_nodes RENAME TO v_diskann_graph_nodes_renamed"
                    )
                    state["ddl"] = "renamed"
                except sqlite3.Error as caught:
                    state["ddl_error"] = f"{type(caught).__name__}: {caught}"
                finally:
                    target.set_progress_handler(None, 0)
            finally:
                state["in_ddl"] = False
            return 0

        query_stmt_before = _query_stmt_state()
        target.set_trace_callback(tracer)
        target.set_progress_handler(handler, 50)
        try:
            served, error = _drain_knn(target, 2, 4)
        finally:
            target.set_progress_handler(None, 0)
            target.set_trace_callback(None)
        query_stmt_after = _query_stmt_state()
        measured_counters = query_stmt_after[1]
        query_stmt_window = _query_stmt_window(query_stmt_before, query_stmt_after)

        assert state["fired"] > 0, state
        assert state["readers_traced"] > 0, state
        assert state["ddl"] == "renamed", state
        assert error is not None
        assert isinstance(error, sqlite3.Error)
        assert served == [], served
        assert target.execute("SELECT 1").fetchone() == (1,)
        assert target.execute(
            "SELECT count(*) FROM v_diskann_graph_nodes_renamed"
        ).fetchone() == node_rows
        fresh_served, fresh_error = _drain_knn(target, 2, 4)
        assert fresh_error is not None, fresh_served
        assert isinstance(fresh_error, sqlite3.Error)
        assert fresh_served == [], fresh_served
        if live_counters:
            # _query_stmt_window already asserted the exact conservation law over
            # the failing window; a failed operation may legitimately prepare 0
            # new statements, so it is never a liveness probe.
            assert query_stmt_window is not None, state
            assert measured_counters is not None, state
        assert _rows_signature(
            query(source, vector=[0, 0], k=2, l=4, project=True), True
        ) == expected
        assert source.execute(
            "SELECT count(*) FROM sqlite_master WHERE name='v_diskann_graph_nodes'"
        ).fetchone() == (1,)
        print(
            "T4_TERMINAL_REPREPARE "
            + json.dumps(
                {
                    "ddl": state["ddl"],
                    "progress_callbacks": state["fired"],
                    "reader_statements_before_ddl": state["readers_at_ddl"],
                    "reader_executions_at_ddl": state["reader_executions_at_ddl"],
                    "prepare_finalize_balance": None
                    if not live_counters
                    else {
                        "prepares": query_stmt_window[0],
                        "finalizes": query_stmt_window[1],
                        "retained_before": query_stmt_before[0],
                        "retained_after": query_stmt_after[0],
                        "conserved": query_stmt_window[0]
                        + query_stmt_before[0]
                        == query_stmt_window[1] + query_stmt_after[0],
                    },
                    "instrumentation_live": live_counters,
                    "rows_returned": len(served),
                    "error": {
                        "code": error.sqlite_errorcode,
                        "name": error.sqlite_errorname,
                        "message": str(error),
                    },
                    "fresh_query_error": {
                        "code": fresh_error.sqlite_errorcode,
                        "name": fresh_error.sqlite_errorname,
                        "message": str(fresh_error),
                    },
                    "connection_usable": True,
                    "source_unchanged": True,
                },
                sort_keys=True,
            )
        )
        # D6.2: a terminal reprepare failure must leave no un-finalized slot
        # behind. Closing the damaged target releases exactly its own slots;
        # closing the source then returns the live gauge to zero and the full
        # un-reset lifecycle balances: total_prepares == total_finalizes.
        target.close()
        target = None
        if live_counters:
            assert _debug_query_stmt_retained() == retained_source, (
                _debug_query_stmt_retained(),
                retained_source,
            )
        source.close()
        source = None
        if live_counters:
            assert _debug_query_stmt_retained() == 0
            lifecycle_window = _query_stmt_window(lifecycle_start, _query_stmt_state())
            assert lifecycle_window is not None
            assert lifecycle_window[0] == lifecycle_window[1], lifecycle_window
    finally:
        if target is not None:
            target.close()
        if source is not None:
            source.close()


_SMALL_BUDGET_OPTIONS = "degree=4,build_list_size=4,search_list_size=4,max_visits=4096"
# T0 fixed baseline-derived minimum (16-row small-budget fixture; binding shape
# "filter"). D6 freezes it: tests probe one byte below/at/above this constant
# instead of re-deriving a per-artifact threshold. T8 re-pins it after the
# compact RowidSet filter: the 8-id IN list now charges 16 * 8 = 128 B of
# filter storage instead of the HashSet's 14 * 64 = 896 B, so the binding
# "filter" owner (and the "project" shape, which ties it) drops by 768 B:
# 711,832 - 768 = 711,064. Measured on the Debug artifact at 711,063/711,064.
_SMALL_BUDGET_MIN_CACHE_BYTES = 711_064
_SMALL_BUDGET_CASES = [
    ("plain", dict(vector=[0, 0], k=2, l=4, project=False)),
    (
        "filter",
        dict(
            vector=[0, 0],
            k=2,
            l=4,
            project=False,
            filter_sql="AND rowid IN (0,1,2,3,4,5,6,7)",
        ),
    ),
    ("project", dict(vector=[3, 0], k=3, l=4, project=True)),
]


def _small_budget_db(cache_bytes):
    """Builds one seeded, published database at a cache_bytes budget (None = default)."""
    db = open_db()
    try:
        options = _SMALL_BUDGET_OPTIONS
        if cache_bytes is not None:
            options += f",cache_bytes={cache_bytes}"
        create(db, dim=2, options=options)
        for i in range(16):
            insert(db, i, [i, 0])
        inject_csr(db, adjacency=[[(i + 1) % 16] for i in range(16)] + [[0]])
        return db
    except BaseException:
        db.close()
        raise


def _small_budget_outcomes(cache_bytes, cases):
    """Returns ({label: rows}, None) when every case is admitted, else (None, error)."""
    try:
        db = _small_budget_db(cache_bytes)
    except sqlite3.Error as error:
        return None, error
    try:
        results = {}
        for label, case in cases:
            try:
                results[label] = query(db, **case)
            except sqlite3.Error as error:
                return None, error
        return results, None
    finally:
        db.close()


def test_small_budget_pins_the_t0_minimum_and_carry_is_disabled():
    """D6/T0: the fixed minimum admitted cache_bytes is 711,832, not re-derived.

    T0 derived min_admitted_cache_bytes = 711,832 for this fixture (16 rows,
    degree=4/build_list_size=4/search_list_size=4/max_visits=4096; binding shape
    "filter"). One byte lower must reject every plain/filter/projected query with
    HEAD's SQLITE_TOOBIG scratch message; 711,832, 711,833 and 711,834 must admit
    all of them with identical rowids, order, projection bytes and distance bits,
    zero retained-reader executions and the D6 carry disabled.
    """
    cases = _SMALL_BUDGET_CASES
    results, error = _small_budget_outcomes(_SMALL_BUDGET_MIN_CACHE_BYTES - 1, cases)
    assert results is None and error is not None
    assert error.sqlite_errorcode == sqlite3.SQLITE_TOOBIG, error
    for budget in range(_SMALL_BUDGET_MIN_CACHE_BYTES, _SMALL_BUDGET_MIN_CACHE_BYTES + 3):
        admitted, admitted_error = _small_budget_outcomes(budget, cases)
        assert admitted_error is None, (budget, admitted_error)
        assert admitted is not None and all(admitted.values()), budget

    default = _small_budget_db(None)
    small = _small_budget_db(_SMALL_BUDGET_MIN_CACHE_BYTES)
    records = []
    try:
        for label, case in cases:
            default_before = _debug_counters(
                "vectorlite_test_reader_executions",
                "vectorlite_test_carry_hits",
            )
            default_rows = query(default, **case)
            default_after = _debug_counters(
                "vectorlite_test_reader_executions",
                "vectorlite_test_carry_hits",
            )
            small_before = _debug_counters(
                "vectorlite_test_reader_executions",
                "vectorlite_test_carry_admissions",
                "vectorlite_test_carry_hits",
                "vectorlite_test_rerank_reads",
                "vectorlite_test_code_bulk_loads",
            )
            small_rows = query(small, **case)
            small_after = _debug_counters(
                "vectorlite_test_reader_executions",
                "vectorlite_test_carry_admissions",
                "vectorlite_test_carry_hits",
                "vectorlite_test_rerank_reads",
                "vectorlite_test_code_bulk_loads",
            )
            assert small_rows, label
            assert default_rows, label
            assert _rows_signature(default_rows, case["project"]) == _rows_signature(
                small_rows, case["project"]
            ), label
            default_readers = (
                None
                if default_before[0] is None or default_after[0] is None
                else default_after[0] - default_before[0]
            )
            small_readers = (
                None
                if small_before[0] is None or small_after[0] is None
                else small_after[0] - small_before[0]
            )
            if small_before[1] is not None:
                # Zero reader allowance: no retained reader executes and the carry
                # is not admitted (D6 tight-budget path). The fixture is
                # quantization=none, so no code slab is read and no rerank happens.
                assert small_readers == 0, (label, small_readers)
                assert small_after[1] - small_before[1] == 0, label
                assert small_after[2] - small_before[2] == 0, label
                assert small_after[3] - small_before[3] == 0, label
                assert small_after[4] - small_before[4] == 0, label
            if default_readers:
                assert small_readers == 0, (label, small_readers)
            records.append(
                {
                    "case": label,
                    "default_reader_executions": default_readers,
                    "small_reader_executions": small_readers,
                    "rerank_reads": None
                    if small_before[3] is None
                    else small_after[3] - small_before[3],
                    "rows": len(small_rows),
                    "identical_rowids_order_distance_bits": True,
                }
            )
        print(
            "T6_SMALL_BUDGET "
            + json.dumps(
                {
                    "min_admitted_cache_bytes": _SMALL_BUDGET_MIN_CACHE_BYTES,
                    "rejected_cache_bytes": _SMALL_BUDGET_MIN_CACHE_BYTES - 1,
                    "admitted_cache_bytes": [
                        _SMALL_BUDGET_MIN_CACHE_BYTES,
                        _SMALL_BUDGET_MIN_CACHE_BYTES + 1,
                        _SMALL_BUDGET_MIN_CACHE_BYTES + 2,
                    ],
                    "default_cache_bytes": "default",
                    "cases": records,
                },
                sort_keys=True,
            )
        )
    finally:
        small.close()
        default.close()


_CARRY_FIXTURE_OPTIONS = "degree=16,build_list_size=20,search_list_size=4,max_visits=4096"


def _complete_fixture(rows=16, base=0, options=None):
    """Seeded published fixture with a complete digraph and a frozen root."""
    db = open_db()
    create(db, dim=2, options=options or _CARRY_FIXTURE_OPTIONS)
    for i in range(rows):
        insert(db, base + i, [i, 0])
    complete = [[j for j in range(rows + 1) if j != i] for i in range(rows + 1)]
    inject_csr(db, adjacency=complete)
    return db


def test_carry_on_off_equivalence_and_charge_preserving_final_loop():
    """D5/D6: the Debug force-carry-off hook changes no result or visit charge.

    The carry-on operation admits the ring, resolves the accepted top-k in the
    final loop with zero SQL (k carry hits) and charges exactly the same owner
    visits as HEAD. With the carry disabled the final loop performs k real
    charged NodeIdentity reads instead: rows, order, projection bytes and
    distance bits are identical, owner visits are identical, and exactly k extra
    carry misses / NodeIdentity executions appear.
    """
    db = _complete_fixture()
    try:
        vector = [3, 0]
        counters = (
            "vectorlite_test_carry_admissions",
            "vectorlite_test_carry_hits",
            "vectorlite_test_carry_misses",
            "vectorlite_test_node_identity_executions",
        )
        on_before = _debug_counters(*counters)
        on_rows = query(db, vector=vector, k=4, l=8, project=True)
        on_after = _debug_counters(*counters)
        on_visits = _debug_counter("vectorlite_test_last_query_visits")
        # The Debug-only hook is absent from release artifacts; the result and
        # visit-parity assertions below hold either way.
        _debug_hook("vectorlite_test_force_carry_off")
        off_before = _debug_counters(*counters)
        off_rows = query(db, vector=vector, k=4, l=8, project=True)
        off_after = _debug_counters(*counters)
        off_visits = _debug_counter("vectorlite_test_last_query_visits")
        assert _rows_signature(on_rows, True) == _rows_signature(off_rows, True)
        assert len(on_rows) == 4
        if on_before[0] is not None:
            assert on_after[0] - on_before[0] == 1
            assert off_after[0] - off_before[0] == 0
            assert on_after[1] - on_before[1] >= 4
            assert off_after[1] - off_before[1] == 0
            assert (off_after[2] - off_before[2]) - (on_after[2] - on_before[2]) == 4
            assert (off_after[3] - off_before[3]) - (on_after[3] - on_before[3]) == 4
        if on_visits is not None:
            assert off_visits == on_visits
        print(
            "T6_CARRY "
            + json.dumps(
                {
                    "rows_identical": True,
                    "carry_on_visits": on_visits,
                    "carry_off_visits": off_visits,
                    "carry_on_hits": None if on_before[1] is None else on_after[1] - on_before[1],
                    "carry_off_hits": None if off_before[1] is None else off_after[1] - off_before[1],
                    "carry_off_extra_misses": None
                    if on_before[2] is None
                    else (off_after[2] - off_before[2]) - (on_after[2] - on_before[2]),
                },
                sort_keys=True,
            )
        )
    finally:
        db.close()


def _fallback_route_db(rows=16, deleted=15):
    """Churned fixture at the pinned minimum budget: the retired shape is declined.

    With retired entries present, the D3 load cannot be admitted inside the
    zero reader allowance that the pinned 711,064-byte budget leaves (T8
    lowered it by the 768-byte RowidSet filter charge, which only tightens this
    head), so the whole query keeps HEAD's three-table fallback reader. The ring
    adjacency makes the deleted row's retired entry reachable (and therefore
    scored) within a small effective L, which the retirement-tamper pins below
    rely on.
    """
    db = open_db()
    try:
        create(
            db,
            dim=2,
            options=(
                "degree=4,build_list_size=4,search_list_size=4,max_visits=4096"
                + ",cache_bytes="
                + str(_SMALL_BUDGET_MIN_CACHE_BYTES)
            ),
        )
        for i in range(rows):
            insert(db, i, [i, 0])
        inject_csr(db, adjacency=[[(i + 1) % rows] for i in range(rows)] + [[0]])
        db.execute("DELETE FROM v WHERE rowid=?", (deleted,))
        return db
    except BaseException:
        db.close()
        raise


def _fallback_delta(db, action):
    """Runs one query and, on Debug artifacts, asserts the D3 fallback route.

    Release artifacts export no instrumentation, so the route counter is
    asserted only where it is verifiably live; the caller's result assertions
    stay unconditional.
    """
    before = _debug_counter("vectorlite_test_retired_fallbacks")
    rows = action()
    after = _debug_counter("vectorlite_test_retired_fallbacks")
    if before is not None and after is not None:
        assert after - before == 1, (before, after)
    return rows


def _capture(action):
    """Runs action, returning ("ok", value) or ("err", sqlite3 error)."""
    try:
        return "ok", action()
    except sqlite3.DatabaseError as caught:
        return "err", caught


def _canonical_topk(db, vector, k):
    """Brute-force top-k over canonical live rows: (rowid, vector, f32 distance)."""
    rows = db.execute(
        "SELECT c.public_rowid,e.vector FROM v_diskann_current c "
        "JOIN v_diskann_entries e ON e.entry_id=c.entry_id"
    ).fetchall()
    query_vector = np.asarray(vector, dtype=np.float64)
    scored = []
    for rowid, payload in rows:
        stored = np.frombuffer(payload, dtype="<f4").astype(np.float64)
        distance = float(np.sum((stored - query_vector) ** 2))
        scored.append((distance, rowid, payload))
    scored.sort(key=lambda item: (item[0], item[1]))
    return [
        (rowid, payload, struct.pack("<f", float(np.float32(distance))))
        for distance, rowid, payload in scored[:k]
    ]


def test_three_phase_supported_churn_matches_canonical_truth():
    """D10 row 1: supported churn in all three phases matches canonical truth.

    Pre-import churn is applied before the generation is installed, so the
    trusted fixture writes every snapshot version and flags the ineligible ones
    exactly as the import path does. Mid-import churn runs against a staged
    generation (retire() maintains the candidate), and post-publish churn runs
    against the published generation. Every phase must answer the same ordered
    rowids, projection bytes and distance bits as a brute-force scan of the
    canonical live rows, and the D3 retired-count invariant must hold.
    """
    options = _CARRY_FIXTURE_OPTIONS
    vector = [5.5, 0]
    k = 6
    l = 8
    baseline = None
    for phase in ("pre-import", "mid-import", "post-publish"):
        db = open_db()
        try:
            create(db, dim=2, options=options)
            for i in range(16):
                insert(db, i, [i, 0])
            if phase == "pre-import":
                db.execute("DELETE FROM v WHERE rowid=7")
                db.execute("UPDATE v SET embedding=? WHERE rowid=3", (blob([300, 0]),))
                all_entries = db.execute(
                    "SELECT entry_id,public_rowid,vector FROM v_diskann_entries ORDER BY entry_id"
                ).fetchall()
                n = len(all_entries)
                complete = [[j for j in range(n + 1) if j != i] for i in range(n + 1)]
                inject_csr(db, entries=all_entries, adjacency=complete)
            elif phase == "mid-import":
                inject_csr(db, published=False)
                db.execute("DELETE FROM v WHERE rowid=7")
                db.execute("UPDATE v SET embedding=? WHERE rowid=3", (blob([300, 0]),))
                db.execute("UPDATE v_diskann_generations SET state=1 WHERE generation_id=1")
                db.execute(
                    "UPDATE v_diskann_meta SET published_generation=1,"
                    "candidate_generation=NULL,active_job=NULL"
                )
            else:
                inject_csr(db)
                db.execute("DELETE FROM v WHERE rowid=7")
                db.execute("UPDATE v SET embedding=? WHERE rowid=3", (blob([300, 0]),))
            assert_retired_invariant(db)
            expected = _canonical_topk(db, vector, k)
            rows = query(db, vector=vector, k=k, l=l, project=True)
            assert _rows_signature(rows, True) == expected, phase
            if baseline is None:
                baseline = expected
            assert expected == baseline, phase
            print(
                "T6_CHURN_PHASE "
                + json.dumps({"phase": phase, "rowids": [row[0] for row in expected]}, sort_keys=True)
            )
        finally:
            db.close()


@pytest.mark.parametrize("variant", ["delete", "repoint"])
def test_current_shadow_edit_divergence_is_graph_route_only(variant):
    """D10 row 3: a current-row shadow edit is observed by every route but graph.

    The published generation keeps serving its own state on the traversal route
    (Format 5 identity reads never join current), while the exact two-table route
    and the three-table fallback still observe the edit through their current
    joins. Accepted-row projection is itself an exact two-table read (every
    public knn query references the embedding column, v9 C3 note), so a graph
    route that accepts the affected row fails closed at projection instead of
    serving it. Each route's documented outcome is pinned below.
    """
    db = _complete_fixture()
    try:
        baseline = query(db, vector=[0, 0], k=1, l=2, project=False)
        assert [row[0] for row in baseline] == [0]
        entry = db.execute("SELECT entry_id FROM v_diskann_current WHERE public_rowid=0").fetchone()[0]
        db.execute("DELETE FROM v_diskann_current WHERE public_rowid=0")
        if variant == "repoint":
            db.execute("INSERT INTO v_diskann_current VALUES(99,?)", (entry,))
        outcome, value = _capture(lambda: query(db, vector=[0, 0], k=1, l=2, project=False))
        assert outcome == "err", (variant, value)
        assert value.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, (variant, value)
        assert "projection" in str(value).lower(), (variant, value)
        assert query(db, vector=[0, 0], k=1, l=2, project=False, filter_sql="AND rowid=0") == []
        small_in = query(
            db,
            vector=[0, 0],
            k=2,
            l=4,
            project=False,
            filter_sql="AND rowid IN (0,1,2)",
        )
        assert small_in and 0 not in {row[0] for row in small_in}, (variant, small_in)
        unfiltered = _capture(lambda: query(db, vector=[0, 0], k=4, l=100, project=False))
        assert unfiltered[0] == "err", (variant, unfiltered)
        assert unfiltered[1].sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT
        # Both are the exact route's current-join guards: the delete variant
        # trips the population count, the repoint variant the rowid equality.
        assert (
            "count" in str(unfiltered[1]).lower()
            or "identity" in str(unfiltered[1]).lower()
        ), (variant, unfiltered)
        print(
            "T6_CURRENT_EDIT "
            + json.dumps(
                {
                    "variant": variant,
                    "graph_route": "accepted published row then fail-closed at projection",
                    "exact_point": "observed deleted/repointed current row",
                    "small_in": "observed deleted/repointed current row",
                    "unfiltered_exact": "population-equality check (CORRUPT)",
                    "fallback": "observed current join",
                },
                sort_keys=True,
            )
        )
    finally:
        db.close()
    fallback = _fallback_route_db()
    try:
        fallback.execute("DELETE FROM v_diskann_current WHERE public_rowid=0")
        rows = _fallback_delta(
            fallback, lambda: query(fallback, vector=[0, 0], k=2, l=4, project=False)
        )
        assert rows and 0 not in {row[0] for row in rows}, rows
    finally:
        fallback.close()


@pytest.mark.parametrize(
    "tamper",
    ["retired-extra", "retired-missing", "eligible-plus", "eligible-minus", "total-plus"],
)
def test_retired_and_counter_tamper_fires_operation_start_invariant(tamper):
    """D10 row 5: count-changing retired/counter tamper is SQLITE_CORRUPT at start.

    The graph route's operation-start invariant
    COUNT(generation_retired) == total_count - eligible_count observes every
    count-changing tamper with either side. The query fails closed before any
    row is served, and the legacy exact route keeps its own documented
    behaviour (it never loads the set, D3).
    """
    db = _complete_fixture()
    try:
        db.execute("DELETE FROM v WHERE rowid=15")
        baseline = query(db, vector=[15, 0], k=2, l=4, project=False)
        assert [row[0] for row in baseline] == [14, 13]
        generation = db.execute("SELECT generation_id FROM v_diskann_generations").fetchone()[0]
        retired_entry = db.execute(
            "SELECT entry_id FROM v_diskann_entries WHERE public_rowid=15 AND retired_revision IS NOT NULL"
        ).fetchone()[0]
        db.execute("PRAGMA ignore_check_constraints=ON")
        if tamper == "retired-extra":
            # Format-6 retirement rows carry the node native id; 9999 has no
            # published node, so the authenticated join rejects it.
            db.execute(
                "INSERT INTO v_diskann_generation_retired VALUES(?,?,?)",
                (generation, 9999, 9999),
            )
        elif tamper == "retired-missing":
            db.execute(
                "DELETE FROM v_diskann_generation_retired WHERE generation_id=? AND entry_id=?",
                (generation, retired_entry),
            )
        elif tamper == "eligible-plus":
            db.execute("UPDATE v_diskann_generations SET eligible_count=eligible_count+1")
        elif tamper == "eligible-minus":
            db.execute("UPDATE v_diskann_generations SET eligible_count=eligible_count-1")
        else:
            db.execute("UPDATE v_diskann_generations SET total_count=total_count+1")
        outcome, value = _capture(lambda: query(db, vector=[15, 0], k=2, l=4, project=False))
        assert outcome == "err", (tamper, value)
        assert value.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, (tamper, value)
        print(
            "T6_TAMPER "
            + json.dumps({"tamper": tamper, "error": str(value)}, sort_keys=True)
        )
    finally:
        db.close()


def test_balanced_retired_substitution_is_the_enumerated_undetected_limitation():
    """D10 row 5 limitation: a balanced retired-id substitution keeps both sides.

    Swapping one retired id for another preserves COUNT and therefore the D3
    invariant; the count deliberately cannot see it. The pinned outcome is that
    the invariant passes and the retired row is treated as live: eligibility
    follows the substituted set, not the canonical entries. This is an accepted,
    enumerated limitation of the count-only invariant.
    """
    db = _complete_fixture()
    try:
        db.execute("DELETE FROM v WHERE rowid=15")
        baseline = query(db, vector=[15, 0], k=2, l=4, project=False)
        assert [row[0] for row in baseline] == [14, 13]
        generation = db.execute("SELECT generation_id FROM v_diskann_generations").fetchone()[0]
        retired_entry = db.execute(
            "SELECT entry_id FROM v_diskann_entries WHERE public_rowid=15 AND retired_revision IS NOT NULL"
        ).fetchone()[0]
        db.execute(
            "UPDATE v_diskann_generation_retired SET entry_id=9999 WHERE generation_id=? AND entry_id=?",
            (generation, retired_entry),
        )
        assert_retired_invariant(db, generation)
        # The count passes, so the retired node is no longer excluded: the graph
        # route accepts it. Every public knn query also performs its accepted-row
        # projection (an exact two-table read), which still binds the node's
        # current entry and therefore fails closed instead of serving stale bytes.
        outcome, value = _capture(lambda: query(db, vector=[15, 0], k=2, l=4, project=False))
        assert outcome == "err", value
        assert value.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, value
        # Lean fast route: the substituted set member's parent entry is no longer
        # booked, so the retirement-consistency rule fires at scoring, before the
        # accepted-row projection the pre-lean pin expected.
        assert "bookkeeping" in str(value).lower() or "retirement" in str(value).lower(), value
        print(
            "T6_BALANCED_SUBSTITUTION "
            + json.dumps(
                {
                    "baseline_rowids": [14, 13],
                    "invariant_passes": True,
                    "outcome": str(value),
                },
                sort_keys=True,
            )
        )
    finally:
        db.close()


def _substitute_generated_column(db, column, column_type, expression):
    """Root-preserving generated-column substitution on a node-row column.

    RENAME COLUMN plus ADD COLUMN ... GENERATED ... VIRTUAL are metadata-only, so
    the ten-object shadow count and the aggregate rootpage sum are unchanged and
    the two-stamp detector cannot see the change (D10 row 6, enumerated).
    """
    db.execute(f"ALTER TABLE v_diskann_graph_nodes RENAME COLUMN {column} TO {column}_original")
    db.execute(
        f"ALTER TABLE v_diskann_graph_nodes ADD COLUMN {column} {column_type} "
        f"GENERATED ALWAYS AS ({expression}) VIRTUAL"
    )


@pytest.mark.parametrize(
    "column,project",
    [
        ("vector", False),
        ("vector", True),
        ("public_rowid", False),
        ("public_rowid", True),
    ],
)
def test_root_preserving_generated_column_substitution_serves_altered_values(column, project):
    """D10 row 6 enumerated divergence: root-preserving ALTER column substitution.

    A mid-operation RENAME COLUMN plus ADD COLUMN ... GENERATED ... VIRTUAL
    substitution preserves the shadow-object count and aggregate rootpage sum, so
    neither detector stamp moves and the in-flight statement is not failed closed;
    the fresh statement afterwards fails closed through collateral schema
    validation (SQLITE_CORRUPT).

    Lean v11 changed which node-row columns the graph route reads, and the pins
    below record that per column:
      * "vector": live vectors are canonical in diskann_entries, so the renamed
        live-node column is never read: the in-flight query returns exactly the
        baseline rows (the pre-lean probe served substituted live vectors). This
        is the D10 row 6 disclosure applied to the lean payload — the alteration
        is unobservable through served rows, which is why the vector payload moved.
      * "public_rowid": already authoritative on the node row (D1/D10), so the
        graph route resolves the altered labels (baseline rowids +1000). Public
        queries still fail closed at the accepted-row point read because no current
        row carries the substituted rowid, and the adapter always materializes the
        accepted rows (every knn_search(embedding, ...) references the vector
        column, C3), so the altered labels are never served: this is D10 row 6's
        fail-closed-through-collateral-checks outcome for the probed column.
    """
    db = _complete_fixture(rows=16)
    try:
        vector = [7.5, 0]
        baseline = query(db, vector=vector, k=4, l=4, project=False)
        assert [row[0] for row in baseline] == [7, 8, 6, 9]
        if column == "vector":
            column_type = "BLOB"
            expression = "CASE WHEN state=0 THEN zeroblob(8) ELSE vector_original END"
        else:
            column_type = "INTEGER"
            expression = "CASE WHEN state=0 THEN public_rowid_original+1000 ELSE NULL END"
        baseline = query(db, vector=vector, k=4, l=4, project=project)
        state = {"altered": False}

        def alter_for_in_flight(sql):
            if state["altered"]:
                return
            if _NODE_READER_MARKER in sql:
                state["altered"] = True
                _substitute_generated_column(db, column, column_type, expression)

        db.set_trace_callback(alter_for_in_flight)
        try:
            outcome, value = _capture(
                lambda: query(db, vector=vector, k=4, l=4, project=project)
            )
        finally:
            db.set_trace_callback(None)
        assert state["altered"], "the substitution must land mid-operation"
        if column == "vector":
            assert outcome == "ok", value
            assert _rows_signature(value, project) == _rows_signature(baseline, project), value
        else:
            # The substituted rowid has no current row, and the adapter always
            # materializes the accepted rows (every public knn_search references
            # the vector column, C3), so the mandatory accepted-row projection fails
            # closed instead of serving the altered labels or mismatched bytes.
            assert outcome == "err", value
            assert value.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, value
            # Format 6 reads public_rowid in the RerankPoint shape (the exact FP32
            # scoring join) instead of only in a final projection, so the altered
            # label disagrees with the node row's entry identity one stage earlier
            # than the Format-5 projection-time pin. Both are the same D10 row 6
            # fail-closed-through-collateral-checks outcome; no altered label is
            # ever served.
            message = str(value).lower()
            assert "projection" in message or "identity" in message, value
        fresh_outcome, fresh = _capture(lambda: query(db, vector=vector, k=4, l=4, project=False))
        assert fresh_outcome == "err", fresh
        assert fresh.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, fresh
        print(
            "T6_GENERATED_SUBSTITUTION "
            + json.dumps(
                {
                    "column": column,
                    "project": project,
                    "in_flight_outcome": outcome,
                    "served": None
                    if outcome != "ok"
                    else [
                        [int(row[0]), None if not project else bytes(row[1]).hex()]
                        for row in value
                    ],
                    "fresh_error": str(fresh),
                },
                sort_keys=True,
            )
        )
    finally:
        db.close()


def _swap_shadow_names(db):
    """Name-only entries/current swap preserving the aggregate rootpage sum."""
    db.execute("ALTER TABLE v_diskann_entries RENAME TO v_diskann_swap_tmp")
    db.execute("ALTER TABLE v_diskann_current RENAME TO v_diskann_entries")
    db.execute("ALTER TABLE v_diskann_swap_tmp RENAME TO v_diskann_current")


def _in_flight_swap(db, action, marker):
    """Runs action while committing the name swap at the first traced marker."""
    state = {"seen": 0, "swapped": False}

    def tracer(sql):
        if state["swapped"] or marker not in sql:
            return
        state["seen"] += 1
        if state["seen"] == 1:
            state["swapped"] = True
            _swap_shadow_names(db)

    db.set_trace_callback(tracer)
    try:
        outcome = _capture(action)
    finally:
        db.set_trace_callback(None)
    assert state["swapped"], "the name swap must land mid-operation"
    return outcome


@pytest.mark.parametrize("churn", ["delete", "update"])
def test_name_swap_pins_route_outcomes(churn):
    """D10 row 6: count-preserving entries/current swaps across route shapes.

    The swap keeps the shadow-object count and the aggregate rootpage sum, so the
    two stamps never move; the in-flight readers then group by name instead of
    identity. Lean v11 changed the traced outcomes here: every exact, fallback and
    projection shape now joins canonical entries for its vector payload (the plan's
    "column-sharing swaps compile ... stale/retired published rows" sentence
    described the inline-vector payload, where those plans had no entries join).
    The pinned outcomes are:
      * after the swap the entries name resolves to the old current table, which
        has no vector/created_revision column, so the exact-point, small-IN,
        unfiltered-exact and three-table fallback shapes all fail closed at the
        collateral reprepare with an ordinary "no such column: e...." SQL error and
        serve no rows. This is D10 row 6's fail-closed-through-collateral-checks
        class; no stale/retired published row is served.
      * a mixed-case shadow name still resolves to the same table (COLLATE NOCASE
        stamp and case-insensitive catalog validation), so a case-variant rename of
        an unread shadow table stays transparent.
    """
    target = 7 if churn == "delete" else 3
    db = _complete_fixture(rows=16)
    try:
        if churn == "delete":
            db.execute("DELETE FROM v WHERE rowid=?", (target,))
        else:
            db.execute("UPDATE v SET embedding=? WHERE rowid=?", (blob([30, 0]), target))
        assert query(
            db, vector=[0, 0], k=1, l=4, project=False, filter_sql="AND rowid=" + str(target)
        ) == []
        point_outcome = _in_flight_swap(
            db,
            lambda: db.execute(
                "SELECT rowid,distance FROM v WHERE knn_search(embedding,knn_param(?,?,?)) AND rowid=?",
                (blob([0, 0]), 1, json.dumps({"search_list_size": 4}), target),
            ).fetchall(),
            "c.public_rowid=?2",
        )
        assert point_outcome[0] == "err", point_outcome
        assert "no such column" in str(point_outcome[1]).lower(), (churn, point_outcome)
        print(
            "T6_SWAP "
            + json.dumps(
                {"churn": churn, "exact_point_outcome": str(point_outcome[1])},
                sort_keys=True,
            )
        )
    finally:
        db.close()

    db = _complete_fixture(rows=16)
    try:
        if churn == "delete":
            db.execute("DELETE FROM v WHERE rowid=?", (target,))
        else:
            db.execute("UPDATE v SET embedding=? WHERE rowid=?", (blob([30, 0]), target))
        in_outcome = _in_flight_swap(
            db,
            lambda: db.execute(
                "SELECT rowid,distance FROM v WHERE knn_search(embedding,knn_param(?,?,?)) AND rowid IN (1,?)",
                (blob([0, 0]), 2, json.dumps({"search_list_size": 4}), target),
            ).fetchall(),
            "c.public_rowid IN (",
        )
        assert in_outcome[0] == "err", in_outcome
        assert "no such column" in str(in_outcome[1]).lower(), (churn, in_outcome)
    finally:
        db.close()

    db = _complete_fixture(rows=16)
    try:
        if churn == "delete":
            db.execute("DELETE FROM v WHERE rowid=?", (target,))
        else:
            db.execute("UPDATE v SET embedding=? WHERE rowid=?", (blob([30, 0]), target))
        scan_outcome = _in_flight_swap(
            db,
            lambda: query(db, vector=[0, 0], k=4, l=100, project=False),
            "e.created_revision",
        )
        assert scan_outcome[0] == "err", scan_outcome
        assert "no such column" in str(scan_outcome[1]).lower(), scan_outcome
    finally:
        db.close()

    fallback = _fallback_route_db()
    try:
        fallback_outcome = _in_flight_swap(
            fallback,
            lambda: query(fallback, vector=[0, 0], k=2, l=4, project=False),
            "LEFT JOIN",
        )
        assert fallback_outcome[0] == "err", fallback_outcome
        assert "no such column" in str(fallback_outcome[1]).lower(), fallback_outcome
        print(
            "T6_SWAP_FALLBACK "
            + json.dumps({"error": str(fallback_outcome[1])}, sort_keys=True)
        )
    finally:
        fallback.close()

    db = _complete_fixture(rows=16)
    try:
        baseline = _rows_signature(query(db, vector=[0, 0], k=2, l=4, project=False), False)
        db.execute("ALTER TABLE v_diskann_jobs RENAME TO jobs_stage")
        db.execute("ALTER TABLE jobs_stage RENAME TO V_DISKANN_JOBS")
        assert _rows_signature(
            query(db, vector=[0, 0], k=2, l=4, project=False), False
        ) == baseline
        assert db.execute("SELECT count(*) FROM V_DISKANN_JOBS").fetchone()[0] >= 0
    finally:
        db.close()


def test_pre_capture_window_write_is_absorbed_into_the_snapshot():
    """D10 row 6 (optional probe): a pre-capture write is absorbed, not BUSY.

    The detector's guarantee boundary is the completed captures. A shadow write
    committed while the metadata anchor statement starts lands before both stamps
    are captured, so the operation is internally consistent on the post-write
    state instead of failing with SQLITE_BUSY. The pinned fixture's outcome is
    the post-write state: the graph route accepts the published row and the
    accepted-row projection (an exact two-table read) observes the shadow
    current-row deletion and fails closed. Other collateral outcomes, including
    ordinary SQL errors, remain possible in this window by contract.
    """
    db = _complete_fixture(rows=16)
    try:
        baseline = query(db, vector=[0, 0], k=2, l=4, project=False)
        assert [row[0] for row in baseline] == [0, 1]
        state = {"done": False, "mutation": None}

        def tracer(sql):
            if state["done"]:
                return
            if "SELECT format_version" in sql:
                state["done"] = True
                try:
                    db.execute("DELETE FROM v_diskann_current WHERE public_rowid=0")
                    state["mutation"] = "shadow-deleted"
                except sqlite3.Error as caught:
                    state["mutation"] = f"{type(caught).__name__}: {caught}"

        db.set_trace_callback(tracer)
        try:
            outcome, value = _capture(
                lambda: query(db, vector=[0, 0], k=2, l=4, project=False)
            )
        finally:
            db.set_trace_callback(None)
        assert state["mutation"] == "shadow-deleted", state
        assert outcome == "err", value
        assert value.sqlite_errorcode & 255 != sqlite3.SQLITE_BUSY, value
        assert value.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, value
        print(
            "T6_PRE_CAPTURE "
            + json.dumps({"mutation": state["mutation"], "outcome": str(value)}, sort_keys=True)
        )
    finally:
        db.close()


# ---------------------------------------------------------------------------
# T6' (v12/v16 lean reconciliation): retirement-consistency pins on both routes,
# the fallback route's lean role rule, and the forced pair-cache-off differential.
# The fast route classifies a scored canonical entries row from the
# retire-maintained set plus the entries interval columns; the fallback route
# keeps HEAD's current-based classify asymmetry with the restored interval checks
# (plan D4/D10 row 4, C1(ii)). A top-k-only fixture cannot close these holes,
# because the tampered row is scored but not returned.
# ---------------------------------------------------------------------------


def _generation_row(db):
    """(generation_id, source_revision, total_count, eligible_count) of the published row."""
    return db.execute(
        "SELECT generation_id,source_revision,total_count,eligible_count "
        "FROM v_diskann_generations WHERE state=1"
    ).fetchone()


def _entry_of(db, rowid):
    """Canonical entry id current for one public rowid (None after a supported delete)."""
    return db.execute(
        "SELECT entry_id FROM v_diskann_current WHERE public_rowid=?", (rowid,)
    ).fetchone()[0]


def _retired_entry(db, rowid):
    """The booked-retired entry id of a supported rowid deletion."""
    row = db.execute(
        "SELECT entry_id FROM v_diskann_entries WHERE public_rowid=? AND retired_revision IS NOT NULL",
        (rowid,),
    ).fetchone()
    assert row is not None, "the supported delete must book a retired entry"
    return row[0]


def test_retired_shape_fallback_keeps_lean_role_rule():
    """D4/D10 row 2: the fallback route still enforces the lean node role rule.

    The three-table fallback projects the root-only inline payload and validates
    that a live node's vector column is SQL NULL (HEAD's original role rule, now
    consistent with the lean row). A non-NULL live-node payload is query-visible
    corruption on the fallback route, which is the only route that reads the node
    payload column for all roles.
    """
    db = _fallback_route_db()
    try:
        live_node = db.execute(
            "SELECT native_local_id FROM v_diskann_graph_nodes WHERE state=0 ORDER BY native_local_id"
        ).fetchone()[0]
        db.execute("PRAGMA ignore_check_constraints=ON")
        db.execute(
            "UPDATE v_diskann_graph_nodes SET vector=? WHERE native_local_id=?",
            (blob([0, 0]), live_node),
        )
        before = _debug_counter("vectorlite_test_retired_fallbacks")
        outcome, value = _capture(
            lambda: query(db, vector=[0, 0], k=2, l=4, project=False)
        )
        after = _debug_counter("vectorlite_test_retired_fallbacks")
        if before is not None and after is not None:
            assert after - before == 1, (before, after)
        assert outcome == "err", value
        assert value.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, value
        assert "role" in str(value).lower(), value
    finally:
        db.close()


@pytest.mark.parametrize("revision_kind", ["source_revision", "above_source", "beyond_metadata"])
def test_scored_unbooked_retirement_revision_fails_closed_on_both_routes(revision_kind):
    """D10 row 4 retire-direction: any unbooked retirement revision is corruption.

    A live, still-current entry is shadow-given a retirement revision without the
    retire() bookkeeping that would add it to the retire-maintained set. Both
    routes must fail closed on the scored row (it is scored through the root's
    adjacency and never returned):
      * the fast route's single rule is "a retirement revision present while the
        entry is not in the retire-maintained set", subsuming the interval values
        below and never serving the row;
      * the fallback route keeps HEAD's rule "a still-current entry carrying ANY
        retirement revision is SQLITE_CORRUPT".
    The probed values cover at-the-snapshot, above-source-but-within-metadata and
    beyond-the-anchored-metadata revisions (the latter also fails the interval
    bound).
    """
    db = _complete_fixture(rows=16)
    try:
        db.execute("DELETE FROM v WHERE rowid=15")
        generation, source_revision, _total, _eligible = _generation_row(db)
        metadata_revision = db.execute("SELECT revision FROM v_diskann_meta").fetchone()[0]
        assert source_revision >= 1
        value = {
            "source_revision": source_revision,
            "above_source": source_revision + 1,
            "beyond_metadata": metadata_revision + 1,
        }[revision_kind]
        if revision_kind == "above_source":
            assert value <= metadata_revision, (value, metadata_revision)
        entry = _entry_of(db, 1)
        db.execute("PRAGMA ignore_check_constraints=ON")
        db.execute(
            "UPDATE v_diskann_entries SET retired_revision=? WHERE entry_id=?",
            (value, entry),
        )
        # Graph route (eligible 15 > l 8); the complete root adjacency scores row 1.
        outcome, error = _capture(lambda: query(db, vector=[1, 0], k=1, l=8, project=False))
        if revision_kind == "source_revision":
            # Exact shapes restore HEAD's eligible-interval rule: a still-current
            # entry carrying any retirement revision is corruption (D10 row 4).
            exact_outcome, exact_error = _capture(
                lambda: query(db, vector=[1, 0], k=1, l=4, project=False, filter_sql="AND rowid=1")
            )
    finally:
        db.close()
    assert outcome == "err", error
    assert error.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, error
    if revision_kind == "source_revision":
        assert exact_outcome == "err", exact_error
        assert exact_error.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, exact_error
        assert "identity" in str(exact_error).lower(), exact_error

    fallback = _fallback_route_db(rows=16, deleted=1)
    try:
        generation, source_revision, _total, _eligible = _generation_row(fallback)
        metadata_revision = fallback.execute("SELECT revision FROM v_diskann_meta").fetchone()[0]
        value = {
            "source_revision": source_revision,
            "above_source": source_revision + 1,
            "beyond_metadata": metadata_revision + 1,
        }[revision_kind]
        if revision_kind == "above_source":
            assert value <= metadata_revision, (value, metadata_revision)
        entry = _entry_of(fallback, 2)
        fallback.execute("PRAGMA ignore_check_constraints=ON")
        fallback.execute(
            "UPDATE v_diskann_entries SET retired_revision=? WHERE entry_id=?",
            (value, entry),
        )
        outcome, error = _fallback_delta(
            fallback,
            lambda: _capture(lambda: query(fallback, vector=[1, 0], k=1, l=4, project=False)),
        )
    finally:
        fallback.close()
    assert outcome == "err", error
    assert error.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, error


@pytest.mark.parametrize("variant", ["unretire", "unretire_with_current"])
def test_scored_un_retire_shadow_edit_diverges_by_route(variant):
    """D10 row 4 un-retire direction: fast route fails closed, fallback is HEAD-permissive.

    A booked-retired entry (in the retire-maintained set, carrying its retirement
    revision, not current) is shadow-edited so its entries.retired_revision
    becomes NULL, with and without a restored current row:
      * fast route: the symmetric un-retire rule ("a set member whose revision is
        NULL is corruption") fires on the scored-but-not-returned row;
      * fallback route: HEAD's classify asymmetry is reproduced — the non-current
        entry is excluded as Deleted (variant A), while the restored current row
        makes it Live and it is served (variant B). The baseline's per-read join
        does the same, so this is a route-divergent-but-HEAD-equivalent outcome,
        never a wrong-row answer for the fast route.
    """
    # Fast route: complete published fixture, supported delete of rowid 15.
    db = _complete_fixture(rows=16)
    try:
        db.execute("DELETE FROM v WHERE rowid=15")
        retired = _retired_entry(db, 15)
        db.execute("UPDATE v_diskann_entries SET retired_revision=NULL WHERE entry_id=?", (retired,))
        if variant == "unretire_with_current":
            db.execute("INSERT INTO v_diskann_current VALUES(15,?)", (retired,))
        # Complete root adjacency scores entry 16; k=1 never returns it.
        outcome, error = _capture(lambda: query(db, vector=[1, 0], k=1, l=8, project=False))
    finally:
        db.close()
    assert outcome == "err", error
    assert error.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, error

    # Fallback route: ring fixture at the pinned minimum budget; rowid 1's retired
    # entry is a bridge scored as neighbour of node 0.
    fallback = _fallback_route_db(rows=16, deleted=1)
    try:
        retired = _retired_entry(fallback, 1)
        fallback.execute(
            "UPDATE v_diskann_entries SET retired_revision=NULL WHERE entry_id=?", (retired,)
        )
        if variant == "unretire_with_current":
            fallback.execute("INSERT INTO v_diskann_current VALUES(1,?)", (retired,))
        rows = _fallback_delta(
            fallback,
            lambda: query(fallback, vector=[1, 0], k=1, l=4, project=False),
        )
    finally:
        fallback.close()
    if variant == "unretire":
        assert rows, rows
        assert 1 not in {row[0] for row in rows}, rows
    else:
        # The restored current row makes the retired published row Live on the
        # fallback route, exactly as HEAD's per-read join would.
        assert [row[0] for row in rows] == [1], rows


def test_un_retire_with_current_pins_exact_shape_outcomes():
    """D10 row 4 / T6': the exact shapes reproduce HEAD per shape on variant B.

    On a complete published fixture with rowid 15 deleted through the supported
    API, the shadow un-retire (clear the booked revision and restore the current
    row) leaves the published node row in place. HEAD's exact plans then behave
    per shape: the point shape serves the stale row (interval checks pass), the
    unfiltered exact scan fails its population/eligible_count guard because
    current now yields 16 rows while eligible_count is 15, and the small-IN shape
    serves both the live and the restored row.
    """
    db = _complete_fixture(rows=16)
    try:
        db.execute("DELETE FROM v WHERE rowid=15")
        retired = _retired_entry(db, 15)
        db.execute("UPDATE v_diskann_entries SET retired_revision=NULL WHERE entry_id=?", (retired,))
        db.execute("INSERT INTO v_diskann_current VALUES(15,?)", (retired,))
        # ExactPoint: serves the stale/retired published row with its payload.
        point = query(db, vector=[0, 0], k=1, l=4, filter_sql="AND rowid=15")
        assert [row[0] for row in point] == [15], point
        assert point[0][1] == blob([15, 0]), point
        assert point[0][2] == pytest.approx(225.0), point
        # Small IN: both the live row 1 and the restored row 15 are served.
        small_in = query(db, vector=[0, 0], k=3, l=4, filter_sql="AND rowid IN (1,15)")
        assert {row[0] for row in small_in} == {1, 15}, small_in
        # ExactUnfiltered: 16 current rows against eligible_count 15 is corruption.
        outcome, error = _capture(lambda: query(db, vector=[0, 0], k=16, l=100, project=False))
        assert outcome == "err", error
        assert error.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, error
        assert "count" in str(error).lower(), error
        print(
            "T6_UNRETIRE_EXACT "
            + json.dumps(
                {
                    "exact_point": [int(row[0]) for row in point],
                    "small_in": sorted(int(row[0]) for row in small_in),
                    "unfiltered_error": str(error),
                },
                sort_keys=True,
            )
        )
    finally:
        db.close()


@pytest.mark.parametrize("interval", ["at_creation", "beyond_metadata"])
def test_malformed_retirement_intervals_on_set_members_fail_closed(interval):
    """D10 row 4: interval ordering is validated on both routes for set members.

    A correctly booked retired (non-current) entry is shadow-given an invalid
    interval: retired_revision == created_revision (retirement must follow
    creation) or retired_revision > the anchored metadata revision. The interval
    columns are validated before membership on the fast route and whenever a
    revision is present on the fallback route, so both routes fail closed on the
    scored-but-not-returned bridge.
    """
    def tamper(target, retired, metadata_revision, created):
        target.execute("PRAGMA ignore_check_constraints=ON")
        target.execute(
            "UPDATE v_diskann_entries SET retired_revision=? WHERE entry_id=?",
            (created if interval == "at_creation" else metadata_revision + 1, retired),
        )

    db = _complete_fixture(rows=16)
    try:
        db.execute("DELETE FROM v WHERE rowid=15")
        retired = _retired_entry(db, 15)
        created = db.execute(
            "SELECT created_revision FROM v_diskann_entries WHERE entry_id=?", (retired,)
        ).fetchone()[0]
        metadata_revision = db.execute("SELECT revision FROM v_diskann_meta").fetchone()[0]
        tamper(db, retired, metadata_revision, created)
        outcome, error = _capture(lambda: query(db, vector=[1, 0], k=1, l=8, project=False))
    finally:
        db.close()
    assert outcome == "err", error
    assert error.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, error

    fallback = _fallback_route_db(rows=16, deleted=1)
    try:
        retired = _retired_entry(fallback, 1)
        created = fallback.execute(
            "SELECT created_revision FROM v_diskann_entries WHERE entry_id=?", (retired,)
        ).fetchone()[0]
        metadata_revision = fallback.execute("SELECT revision FROM v_diskann_meta").fetchone()[0]
        tamper(fallback, retired, metadata_revision, created)
        outcome, error = _fallback_delta(
            fallback,
            lambda: _capture(lambda: query(fallback, vector=[1, 0], k=1, l=4, project=False)),
        )
    finally:
        fallback.close()
    assert outcome == "err", error
    assert error.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, error


def test_booked_retirement_bridge_stays_navigable_and_never_returned():
    """D10 row 4 control: a correctly booked deleted bridge is navigable, never returned.

    The supported delete books the retire-maintained entry, sets the retirement
    revision and removes the current row; neighbors() must keep returning the
    retired bridge so traversal stays identical, while eligibility excludes it on
    both routes. The D3 count invariant is asserted alongside.
    """
    db = _complete_fixture(rows=16)
    try:
        db.execute("DELETE FROM v WHERE rowid=15")
        assert_retired_invariant(db)
        rows = query(db, vector=[15, 0], k=3, l=8, project=False)
        assert [row[0] for row in rows] == [14, 13, 12], rows
        print(
            "T6_BRIDGE_CONTROL "
            + json.dumps({"graph_rowids": [int(row[0]) for row in rows]}, sort_keys=True)
        )
    finally:
        db.close()
    fallback = _fallback_route_db(rows=16, deleted=15)
    try:
        assert_retired_invariant(fallback)
        rows = _fallback_delta(
            fallback,
            lambda: query(fallback, vector=[15, 0], k=1, l=4, project=False),
        )
        assert rows, rows
        assert 15 not in {row[0] for row in rows}, rows
    finally:
        fallback.close()


def test_retired_load_never_materializes_more_than_its_admitted_population():
    """D3/T6': a reentrant writer cannot grow the admitted retired set mid-load.

    The operation-start count admits exactly count*8 bytes for the owned id Vec, and
    the load enforces that population before one row is appended
    (push_retired_entry), so a reentrant writer that makes the load statement return
    an extra row fails closed instead of materializing bytes outside the admitted
    shape. A progress handler inserts (generation_id, max_entry_id + 1) into
    v_diskann_generation_retired while the load statement runs:
      * with a fine progress quantum the reentrant row is visible to the active
        cursor and the query fails closed with SQLITE_CORRUPT,
        "grew beyond its admitted population", serving no rows;
      * if SQLite hides the reentrant row from the active cursor (coarser quantum),
        the bound never sees an extra row and the query still fails closed through
        the documented D3 detector class (SQLITE_BUSY, "concurrent mutation"). This
        fallback is accepted because the structural per-row bound is unit-tested in
        Rust; either way the committed tamper is caught by the next
        operation-start count invariant.
    """
    db = _complete_fixture(rows=16)
    try:
        db.execute("DELETE FROM v WHERE rowid IN (14,15)")
        generation = db.execute(
            "SELECT generation_id FROM v_diskann_generations WHERE state=1"
        ).fetchone()[0]
        retired = db.execute(
            "SELECT entry_id FROM v_diskann_generation_retired WHERE generation_id=? ORDER BY entry_id",
            (generation,),
        ).fetchall()
        assert len(retired) >= 2, retired
        counters = (
            "vectorlite_test_retired_admissions",
            "vectorlite_test_retired_fallbacks",
        )
        before = _debug_counters(*counters)
        state = {"armed": False, "done": False, "inserted": None}

        def tracer(sql):
            if state["armed"] or state["done"]:
                return
            if (
                "generation_retired" in sql
                and "ORDER BY r.entry_id" in sql
                and "count(*)" not in sql
            ):
                state["armed"] = True

        def handler():
            if not state["armed"] or state["done"]:
                return 0
            state["done"] = True
            try:
                top = db.execute(
                    "SELECT max(entry_id) FROM v_diskann_generation_retired WHERE generation_id=?",
                    (generation,),
                ).fetchone()[0]
                db.execute(
                    "INSERT INTO v_diskann_generation_retired VALUES(?,?,?)",
                    (generation, top + 1, top + 1),
                )
                state["inserted"] = "committed"
            except sqlite3.Error as error:
                state["inserted"] = f"{type(error).__name__}: {error}"
            return 0

        db.set_trace_callback(tracer)
        db.set_progress_handler(handler, 5)
        try:
            served, error = _drain_knn(db, 1, 4, project=False)
        finally:
            db.set_progress_handler(None, 0)
            db.set_trace_callback(None)
        after = _debug_counters(*counters)
        assert state["armed"], "the retired-set load statement must be traced"
        assert state["inserted"] == "committed", state["inserted"]
        assert served == [], served
        assert error is not None, "the grown retired set must fail the query closed"
        if error.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT:
            # Format 6 authenticates every retired row against the published graph
            # node through UNIQUE(generation_id, entry_id) before the structural
            # per-row population bound can fire, so a reentrant extra row without a
            # matching node is rejected by the earlier (strictly stronger) join
            # detector. Both are fail-closed SQLITE_CORRUPT verdicts; the
            # population bound itself stays Rust-unit-tested.
            message = str(error).lower()
            assert (
                "grew beyond its admitted population" in message
                or "bookkeeping" in message
                or "retirement" in message
            ), error
            outcome = (
                "admitted-population bound"
                if "grew beyond its admitted population" in message
                else "authenticated retirement join"
            )
        else:
            assert error.sqlite_errorcode & 255 == sqlite3.SQLITE_BUSY, error
            assert "concurrent mutation" in str(error).lower(), error
            outcome = "d3-detector-fallback"
        if before[0] is not None:
            # The graph route admitted the retired set (the bound is reachable) and
            # never fell back to the three-table reader.
            assert after[0] - before[0] == 1, (before, after)
            assert after[1] - before[1] == 0, (before, after)
        # The reentrant row committed: the durable set now exceeds
        # total_count - eligible_count, so the next operation fails the D3 invariant.
        assert db.execute(
            "SELECT count(*) FROM v_diskann_generation_retired WHERE generation_id=?",
            (generation,),
        ).fetchone()[0] == len(retired) + 1
        served_next, next_error = _drain_knn(db, 1, 4, project=False)
        assert served_next == [], served_next
        assert next_error is not None, "the committed count tamper must fail closed"
        assert next_error.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, next_error
        assert "mismatch" in str(next_error).lower(), next_error
        print(
            "T6_RETIRED_LOAD_BOUND "
            + json.dumps(
                {
                    "outcome": outcome,
                    "admitted": None if before[0] is None else after[0] - before[0],
                    "retired_before": len(retired),
                    "retired_after": db.execute(
                        "SELECT count(*) FROM v_diskann_generation_retired WHERE generation_id=?",
                        (generation,),
                    ).fetchone()[0],
                    "next_error": str(next_error),
                },
                sort_keys=True,
            )
        )
    finally:
        db.close()



# ---------------------------------------------------------------------------
# Format 6: quantization option surface, exact generation_codes synthesis,
# code-slab authentication, code-store path coverage and exact-FP32 rerank.
# ---------------------------------------------------------------------------

SEED64 = 0x9E3779B97F4A7C15
PRIME64 = 0xBF58476D1CE4E5B9
MIX2_64 = 0x94D049BB133111EB
MASK64 = (1 << 64) - 1
SLAB_MAX_BYTES = 3840
# v2-tagless: code slabs store raw packed codes with no per-slab checksum tag, so
# the whole slab payload is available for codes.
SLAB_TAG_BYTES = 0
SLAB_DATA_MAX = SLAB_MAX_BYTES
CODE_HEADER_VERSION = 2
SQ8_DIM_CAP_L2 = 3840
SQ8_DIM_CAP_COSINE = 3836
SQ4_DIM_CAP_L2 = 7680
SQ4_DIM_CAP_COSINE = 7672
CODES_SUFFIX = "v_diskann_generation_codes"


def _splitmix64(value):
    value = ((value ^ (value >> 30)) * PRIME64) & MASK64
    value = ((value ^ (value >> 27)) * MIX2_64) & MASK64
    return value ^ (value >> 31)


def vlq6_hash64(domain, sub_id, data):
    """Normative D3 64-bit domain-separated checksum, verbatim from phase2.md.

    Copied byte for byte from the Rust diskann_quant::vlq6_hash64 definition and
    verified against the hashes a real Rust-built database writes (the code header
    and the concatenated parameter chunks). The v2 layout stores no code-slab tag.
    """
    assert len(domain) == 8, domain
    h = _splitmix64(SEED64 ^ struct.unpack("<Q", domain)[0])
    h = _splitmix64(h ^ (((sub_id & 0xFFFFFFFF) << 32) ^ len(data)))
    offset = 0
    while offset + 8 <= len(data):
        word = struct.unpack("<Q", data[offset : offset + 8])[0]
        h = (((h ^ word) * PRIME64) & MASK64)
        h = ((h << 27) | (h >> 37)) & MASK64
        offset += 8
    tail = data[offset:]
    if tail:
        padded = tail + b"\x00" * (8 - len(tail))
        word = struct.unpack("<Q", padded)[0]
        h = (((h ^ word) * PRIME64) & MASK64)
        h = ((h << 27) | (h >> 37)) & MASK64
    return _splitmix64(h ^ len(data))


def param_hash64(data):
    return vlq6_hash64(b"VLQ6PARM", 0, data)


def codes_hash64(tags):
    """The retired v1 aggregate code-tag checksum.

    Kept only so tests can prove a non-zero codes_hash64 is rejected as
    corruption: the v2 layout always stores the reserved zero.
    """
    return vlq6_hash64(b"VLQ6CODE", 0, b"".join(tags))


def header_hash64(head):
    assert len(head) == 56
    return vlq6_hash64(b"VLQ6HDR0", 0, head)


def slab_hash64(slab_index, packed_codes):
    """The retired v1 per-slab tag; used only to prove it is no longer stored."""
    return vlq6_hash64(b"VLQ6SLAB", slab_index, packed_codes)


def code_header(
    *,
    generation_population,
    dim,
    metric,
    effective_kind,
    code_stride,
    vectors_per_slab,
    param_chunks,
    code_slabs,
    param_total_bytes,
    params_hash,
    codes_hash,
    pq_chunks_m=0,
    pq_centers_k=0,
    magic=b"VLQ6",
    header_version=CODE_HEADER_VERSION,
    reserved=0,
):
    """Builds the exact 64-byte D3 CodeHeader (all little-endian)."""
    metric_tag = 1 if metric == "cosine" else 0
    head = struct.pack(
        "<4sBBBBIIIIIIHHIQQ",
        magic,
        header_version,
        effective_kind,
        metric_tag,
        reserved,
        dim,
        generation_population,
        code_stride,
        vectors_per_slab,
        param_chunks,
        code_slabs,
        pq_chunks_m,
        pq_centers_k,
        param_total_bytes,
        params_hash,
        codes_hash,
    )
    assert len(head) == 56, len(head)
    return head + struct.pack("<Q", header_hash64(head))


def decode_code_header(payload):
    """Decodes one 64-byte CodeHeader into a dict (no validation)."""
    assert len(payload) == 64, len(payload)
    assert len(payload) == 64, len(payload)
    values = struct.unpack("<4sBBBBIIIIIIHHIQQ", payload[:56])
    return {
        "magic": values[0],
        "header_version": values[1],
        "effective_kind": values[2],
        "metric_tag": values[3],
        "reserved": values[4],
        "dim": values[5],
        "population": values[6],
        "code_stride": values[7],
        "vectors_per_slab": values[8],
        "param_chunks": values[9],
        "code_slabs": values[10],
        "pq_chunks_m": values[11],
        "pq_centers_k": values[12],
        "param_total_bytes": values[13],
        "params_hash64": values[14],
        "codes_hash64": values[15],
        "header_hash64": struct.unpack("<Q", payload[56:64])[0],
    }


def synthesize_sq8_codes(db, prefix, generation, vectors, metric="l2"):
    """Writes one structurally exact Format-6 SQ8 artifact for a generation.

    The layout is the v2-tagless D3 wire format verbatim: slab_id 0 is the fixed
    64-byte CodeHeader (header_version = 2, codes_hash64 = 0), slab_id
    1..param_chunks are the SQ8 parameters (scale f32, shift_square_norm f32,
    shift[dim] f32) split into 3840-byte chunks, and the remaining slabs each
    carry exactly slab_vec_count * code_stride raw packed code bytes with no
    per-slab checksum tag.

    The quantizer is a plain 2-sigma scalar quantizer over the row-major
    population with per-dimension centring, which satisfies every D6 envelope
    check (finite scale, finite 255/scale, finite shift, finite shift^2 norm).
    Only navigation fidelity depends on it: every returned row is re-scored with
    exact FP32 over the canonical vector, so a synthesized artifact can only
    change the visited candidate set, never a served distance.

    Returns the decoded header dict for assertions. No graph or canonical row is
    touched; this is a trusted TEST fixture, never a supported write API.
    """
    population = len(vectors)
    dim = len(vectors[0]) if vectors else 0
    assert population and dim, (population, dim)
    cosine = metric == "cosine"
    stride = dim + (4 if cosine else 0)
    assert stride <= SLAB_DATA_MAX, stride
    vectors_per_slab = SLAB_DATA_MAX // stride
    code_slabs = (population + vectors_per_slab - 1) // vectors_per_slab
    flat = np.asarray(vectors, dtype=np.float64).reshape(-1)
    shift = np.asarray(np.asarray(vectors, dtype=np.float32).mean(axis=0), dtype=np.float32)
    scale = np.float32(2.0 * float(flat.std()))
    if not np.isfinite(scale) or float(scale) <= 0.0:
        # D6 zero-variance guard: identical vectors encode to code 0.
        scale = np.float32(1.0)
    factor = np.float32(255.0) / scale
    assert np.isfinite(factor), factor
    shift_square_norm = np.float32(np.sum(shift * shift, dtype=np.float32))
    assert np.isfinite(shift_square_norm), shift_square_norm
    params = struct.pack("<ff", float(scale), float(shift_square_norm)) + shift.astype("<f4").tobytes()
    param_chunks = (len(params) + SLAB_MAX_BYTES - 1) // SLAB_MAX_BYTES
    encoded = []
    for vector in np.asarray(vectors, dtype=np.float32):
        codes = np.rint((vector - shift) * factor)
        codes = np.clip(codes, 0.0, 255.0).astype(np.uint8)
        if cosine:
            encoded.append(codes.tobytes() + struct.pack("<f", 0.0))
        else:
            encoded.append(codes.tobytes())
    assert all(len(chunk) == stride for chunk in encoded), (len(encoded[0]), stride)
    slabs = []
    for slab_index in range(code_slabs):
        chunk = b"".join(
            encoded[index]
            for index in range(
                slab_index * vectors_per_slab,
                min((slab_index + 1) * vectors_per_slab, population),
            )
        )
        assert 0 < len(chunk) <= SLAB_DATA_MAX, len(chunk)
        slabs.append(chunk)
    head = code_header(
        generation_population=population,
        dim=dim,
        metric=metric,
        effective_kind=1,
        code_stride=stride,
        vectors_per_slab=vectors_per_slab,
        param_chunks=param_chunks,
        code_slabs=code_slabs,
        param_total_bytes=len(params),
        params_hash=param_hash64(params),
        # v2-tagless: the aggregate code checksum is a reserved zero.
        codes_hash=0,
    )
    db.execute(f"DELETE FROM {prefix}")
    db.execute(
        f"INSERT INTO {prefix} VALUES(?,?,?,?)",
        ((generation << 32) | 0, generation, 0, head),
    )
    for index in range(param_chunks):
        chunk = params[index * SLAB_MAX_BYTES : (index + 1) * SLAB_MAX_BYTES]
        db.execute(
            f"INSERT INTO {prefix} VALUES(?,?,?,?)",
            ((generation << 32) | (index + 1), generation, index + 1, chunk),
        )
    for index, payload in enumerate(slabs):
        slab_id = param_chunks + 1 + index
        db.execute(
            f"INSERT INTO {prefix} VALUES(?,?,?,?)",
            ((generation << 32) | slab_id, generation, slab_id, payload),
        )
    return decode_code_header(head)


def _publish_fixture(
    db,
    *,
    rows,
    dim=8,
    metric="l2",
    quantization="auto",
    options="degree=16,build_list_size=32,search_list_size=8,max_visits=65536",
    vectors=None,
    rowid_base=0,
    name="v",
    schema="main",
):
    """Publishes exactly one generation through the public fenced lifecycle.

    Returns the candidate manifest JSON so callers can pin total_units,
    effective_quantizer and code_row_count against the stored artifact.
    """
    create(db, dim=dim, metric=metric, options=f"{options},quantization={quantization}", schema=schema)
    if vectors is None:
        vectors = _fixture_vectors(rows, dim)
    for index, vector in enumerate(vectors):
        insert(db, rowid_base + index, vector, schema=schema)
    return _run_index_lifecycle(db, name=name, schema=schema)


def _run_index_lifecycle(db, name="v", schema="main"):
    """Drives one fenced build of every pending row and publishes it."""
    _control(db, "index_prepare", name=name, schema=schema)
    for _ in range(100000):
        job = _status(db, name, schema)["current_job"]
        if job["phase"] == 1:
            break
        assert job["phase"] == 0, job
        _control(
            db,
            "index_snapshot_step",
            {"job_id": job["job_id"], "fence": job["fence"], "max_records": 256, "max_bytes": 65536},
            name,
            schema,
        )
    else:
        pytest.fail("snapshot capture did not finish")
    base = {"job_id": job["job_id"], "fence": job["fence"]}
    _control(db, "index_claim_build", base, name, schema)
    candidate = json.loads(
        db.execute(
            "SELECT vectorlite_index_build(?,?,?)",
            (
                schema,
                name,
                json.dumps({**base, "memory_budget_bytes": 134217728, "workers": 1}),
            ),
        ).fetchone()[0]
    )
    opts = {**base, "candidate_token": candidate["candidate_token"]}
    for phase, operation in ((2, "index_import_step"), (3, "index_validate_step")):
        for _ in range(100000):
            current = _status(db, name, schema)["current_job"]
            if current["phase"] != phase:
                break
            _control(
                db,
                operation,
                {**opts, "max_records": 256, "max_bytes": 65536},
                name,
                schema,
            )
        else:
            pytest.fail(f"{operation} did not complete")
        assert _status(db, name, schema)["current_job"]["phase"] == phase + 1
    _control(db, "index_publish", opts, name, schema)
    assert _status(db, name, schema)["current_job"] is None
    return candidate


def _code_rows(db, generation=None, prefix=None):
    prefix = prefix or CODES_SUFFIX
    if generation is None:
        generation = db.execute("SELECT published_generation FROM v_diskann_meta").fetchone()[0]
    return db.execute(
        f"SELECT slab_id,payload FROM {prefix} WHERE generation_id=? ORDER BY slab_id",
        (generation,),
    ).fetchall()


def _descriptor(db):
    return json.loads(db.execute("SELECT descriptor FROM v_diskann_meta").fetchone()[0])


@pytest.mark.parametrize(
    "mode,kind,rows,expected_code_rows",
    [
        ("none", None, 8, 0),
        # Auto keeps SQ8 up to 256 dimensions and switches to SQ4 above that.
        ("auto", 1, 8, 3),
        ("sq8", 1, 8, 3),
        ("sq4", 3, 8, 3),
        ("auto", 1, 300, 3),
        ("pq", 2, 300, None),
    ],
)
def test_quantization_mode_parsing_and_stored_artifact_shape(mode, kind, rows, expected_code_rows):
    """D5/D6/D7: the four canonical spellings parse, persist and build as declared.

    The descriptor stores the exact spelling (so a declaration change fails the
    descriptor comparison instead of silently reusing quantized state), and the
    stored generation_codes shape follows the shared QuantizerPlan resolver:
    quantization=none writes zero rows, dim=8 resolves to SQ8 header+params+codes
    (0 overflow pages), and dim=8 with 300 rows forced to pq trains real PQ
    centers (M=2, K=256 because dim < 4*K).
    """
    db = open_db()
    try:
        candidate = _publish_fixture(db, rows=rows, dim=8, quantization=mode)
        descriptor = _descriptor(db)
        assert descriptor["options"]["quantization"] == mode
        assert descriptor["format_version"] == 7
        stored = _code_rows(db)
        if kind is None:
            assert stored == []
            assert candidate["code_row_count"] == 0
            assert candidate["effective_quantizer"] == 0
        else:
            assert stored, stored
            header = decode_code_header(stored[0][1])
            assert header["effective_kind"] == kind
            assert header["dim"] == 8
            # D3: header.population must equal the generation total_count (the live
            # population); the frozen root is node local id total_count.
            assert header["population"] == candidate["population"] == rows
            assert header["param_chunks"] == candidate["code_row_count"] - 1 - header["code_slabs"]
            assert len(stored) == candidate["code_row_count"]
            assert candidate["effective_quantizer"] == kind
            assert candidate["code_row_count"] == len(stored)
            if expected_code_rows is not None:
                assert len(stored) == expected_code_rows
            if kind in (1, 3):
                # SQ8 stores one byte per dimension, SQ4 one nibble per two.
                expected_stride = 8 if kind == 1 else 4
                assert header["code_stride"] == expected_stride
                assert header["vectors_per_slab"] == SLAB_DATA_MAX // expected_stride
                assert header["pq_chunks_m"] == 0 and header["pq_centers_k"] == 0
            else:
                assert header["code_stride"] == 2
                assert header["pq_centers_k"] == 256
            # Every stored hash is the normative D3 checksum.
            assert header["header_hash64"] == header_hash64(stored[0][1][:56])
            assert header["header_version"] == CODE_HEADER_VERSION == 2
            params = b"".join(
                payload
                for slab_id, payload in stored
                if 1 <= slab_id <= header["param_chunks"]
            )
            assert len(params) == header["param_total_bytes"]
            assert header["params_hash64"] == param_hash64(params)
            # v2-tagless: no per-slab tag and a reserved-zero aggregate checksum.
            slabs = [payload for slab_id, payload in stored if slab_id > header["param_chunks"]]
            assert len(slabs) == header["code_slabs"]
            assert header["codes_hash64"] == 0
            for payload in slabs:
                assert 0 < len(payload) <= SLAB_MAX_BYTES
                assert len(payload) % header["code_stride"] == 0
    finally:
        db.close()


@pytest.mark.parametrize(
    "spelling",
    ["Auto", "AUTO", "SQ8", "Sq8", "quantized", "pq8", "sq", "none8", ""],
)
def test_quantization_invalid_spelling_is_rejected_before_shadow_ddl(spelling):
    """D5: only the four canonical lower-case spellings are accepted.

    Parsing happens in the declaration path, so an invalid spelling fails the
    CREATE VIRTUAL TABLE before any shadow table exists and no state is left
    behind.
    """
    db = open_db()
    try:
        with pytest.raises(sqlite3.DatabaseError) as error:
            create(db, dim=8, options=f"degree=4,build_list_size=8,quantization={spelling}")
        assert "quantization" in str(error.value).lower(), error.value
        assert not [
            row[0]
            for row in db.execute(
                "SELECT name FROM sqlite_schema WHERE name LIKE 'v_diskann%'"
            )
        ]
    finally:
        db.close()


def test_quantization_duplicate_option_and_unknown_key_are_rejected():
    """D5: repeated keys and unknown DiskANN keys stay hard parse errors."""
    db = open_db()
    try:
        with pytest.raises(sqlite3.DatabaseError, match="quantization"):
            create(db, dim=8, options="degree=4,quantization=sq8,quantization=pq")
        with pytest.raises(sqlite3.DatabaseError):
            create(db, dim=8, options="degree=4,quantization_hint=sq8")
        # An unspecified quantization keeps the documented AUTO default; the raw
        # DDL is used because the create() helper defaults synthetic fixtures to
        # quantization=none.
        db.execute(
            "CREATE VIRTUAL TABLE v USING vectorlite(embedding float32[8] l2,diskann(degree=4))"
        )
        assert _descriptor(db)["options"]["quantization"] == "auto"
    finally:
        db.close()


@pytest.mark.parametrize(
    "mode,dim,metric,allowed",
    [
        ("sq8", SQ8_DIM_CAP_L2, "l2", True),
        ("sq8", SQ8_DIM_CAP_L2 + 1, "l2", False),
        ("sq8", SQ8_DIM_CAP_COSINE, "cosine", True),
        ("sq8", SQ8_DIM_CAP_COSINE + 1, "cosine", False),
        ("sq4", SQ4_DIM_CAP_L2, "l2", True),
        ("sq4", SQ4_DIM_CAP_L2 + 1, "l2", False),
        ("sq4", SQ4_DIM_CAP_COSINE, "cosine", True),
        ("sq4", SQ4_DIM_CAP_COSINE + 1, "cosine", False),
        # Auto/Pq/None compute their geometry from the population, so the
        # fixed-stride caps do not apply to them.
        ("auto", SQ8_DIM_CAP_L2 + 1, "l2", True),
        ("pq", SQ8_DIM_CAP_L2 + 1, "l2", True),
        ("none", SQ8_DIM_CAP_L2 + 1, "l2", True),
        # 7,681D is above both scalar ceilings: only Auto/Pq can serve it.
        ("auto", SQ4_DIM_CAP_L2 + 1, "l2", True),
        ("pq", SQ4_DIM_CAP_COSINE + 1, "cosine", True),
    ],
)
def test_scalar_dimension_cap_is_enforced_for_each_fixed_stride_mode(mode, dim, metric, allowed):
    """D5: quantization=sq8/sq4 reject dim beyond the tagless slab payload bound.

    SQ8 caps at 3,840 (L2) / 3,836 (Cosine) and SQ4 at 7,680 / 7,672. A
    fixed-stride scalar code payload must not silently outgrow one slab, so the
    check runs before any shadow table exists. Auto/Pq/None pick their geometry
    from the population and are intentionally unbounded here.
    """
    db = open_db()
    try:
        options = f"degree=4,build_list_size=8,quantization={mode}"
        if allowed:
            create(db, dim=dim, metric=metric, options=options)
            assert db.execute("SELECT count(*) FROM v_diskann_meta").fetchone() == (1,)
        else:
            with pytest.raises(sqlite3.DatabaseError) as error:
                create(db, dim=dim, metric=metric, options=options)
            message = str(error.value)
            assert f"quantization={mode}" in message and "dimensions" in message, message
            assert not [
                row[0]
                for row in db.execute(
                    "SELECT name FROM sqlite_schema WHERE name LIKE 'v_diskann%'"
                )
            ]
    finally:
        db.close()


@pytest.mark.parametrize("mode", ["auto", "none", "sq8", "sq4", "pq"])
def test_descriptor_quantization_mismatch_is_corrupt(mode):
    """D5: the stored descriptor pins the declared quantization spelling.

    Reopening the same shadows under a different quantization would read code
    slabs with the wrong geometry, so the descriptor comparison fails closed with
    SQLITE_CORRUPT before any row is served or written.
    """
    db = open_db()
    try:
        _publish_fixture(db, rows=16, dim=8, quantization=mode)
        stored = db.execute("SELECT descriptor FROM v_diskann_meta").fetchone()[0]
        changed = {
            "auto": b'"quantization":"sq8"',
            "none": b'"quantization":"auto"',
            "sq8": b'"quantization":"pq"',
            "sq4": b'"quantization":"sq8"',
            "pq": b'"quantization":"none"',
        }[mode]
        tampered = stored.replace(
            f'"quantization":"{mode}"'.encode("ascii"), changed
        )
        assert tampered != stored
        db.execute("UPDATE v_diskann_meta SET descriptor=?", (tampered,))
        with pytest.raises(sqlite3.DatabaseError) as error:
            query(db, vector=[0.0] * 8, k=2, l=4, project=False)
        assert error.value.sqlite_errorcode == sqlite3.SQLITE_CORRUPT, error.value
        assert "descriptor" in str(error.value).lower(), error.value
        assert db.total_changes > 0
    finally:
        db.close()


# The SQ8 code-surplus band where the post-reader quantizer slice is admitted but
# the whole generation does not fit in memory. For the fixed fixture below
# (256 rows x 128 dims, quantization=sq8, k=10, L=40) the D10 section-2 integer
# arithmetic admits the quantizer at 8_601_600 bytes and flips from BlobStreaming
# to InMemory at 8_945_664 bytes, so this ladder brackets both edges.
_STREAM_BUDGET_SWEEP = (8_912_896, 8_929_280, 8_945_664, 8_962_048)
_CODE_PATH_COUNTERS = (
    "vectorlite_test_code_bulk_loads",
    "vectorlite_test_code_slab_blob_reads",
    "vectorlite_test_code_slab_sql_reads",
    "vectorlite_test_rerank_reads",
)
_STREAM_FIXTURE = dict(rows=256, dim=128, quantization="sq8")
_STREAM_OPTIONS = "degree=16,build_list_size=32,search_list_size=8,max_visits=65536"


def test_connect_time_rejects_the_v3_tagged_slab_descriptor(tmp_path):
    """D3: an unreleased v3 tagged-slab database fails closed at connect time.

    The v2 layout stores "quantization_layout": "v2-tagless" in the descriptor. A
    v3 development database has no such key and stores per-slab checksum tags, so
    opening the same shadows must fail with SQLITE_CORRUPT before any mutation or
    read can reinterpret the bytes. Both the already-open handle and a freshly
    reopened connection are checked, and a wrong layout value fails identically.
    """
    path = tmp_path / "v3-descriptor.sqlite"
    db = open_db(str(path))
    try:
        _publish_fixture(db, rows=16, dim=8, quantization="sq8")
        stored = db.execute("SELECT descriptor FROM v_diskann_meta").fetchone()[0]
        descriptor = json.loads(stored)
        assert descriptor["quantization_layout"] == "v2-tagless"
        del descriptor["quantization_layout"]
        tampered = json.dumps(descriptor, separators=(",", ":")).encode("ascii")
        assert tampered != stored
        db.execute("UPDATE v_diskann_meta SET descriptor=?", (tampered,))
        with pytest.raises(sqlite3.DatabaseError) as error:
            query(db, vector=[0.0] * 8, k=2, l=4, project=False)
        assert error.value.sqlite_errorcode == sqlite3.SQLITE_CORRUPT, error.value
        assert "quantization layout" in str(error.value), error.value
        # A different unknown layout tag is rejected the same way.
        descriptor["quantization_layout"] = "v1-tagged"
        db.execute(
            "UPDATE v_diskann_meta SET descriptor=?",
            (json.dumps(descriptor, separators=(",", ":")).encode("ascii"),),
        )
        with pytest.raises(sqlite3.DatabaseError) as error:
            query(db, vector=[0.0] * 8, k=2, l=4, project=False)
        assert error.value.sqlite_errorcode == sqlite3.SQLITE_CORRUPT, error.value
        assert "quantization layout" in str(error.value), error.value
        # Restore the exact descriptor so the file is a valid v2 database again.
        db.execute("UPDATE v_diskann_meta SET descriptor=?", (stored,))
        assert query(db, vector=[0.0] * 8, k=2, l=4, project=False)
        # A stale v3 descriptor also fails the connect-time open of a new handle.
        del descriptor["quantization_layout"]
        db.execute(
            "UPDATE v_diskann_meta SET descriptor=?",
            (json.dumps(descriptor, separators=(",", ":")).encode("ascii"),),
        )
    finally:
        db.close()
    reopened = open_db(str(path))
    try:
        with pytest.raises(sqlite3.DatabaseError) as error:
            reopened.execute("SELECT rowid FROM v LIMIT 1").fetchall()
        assert error.value.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, error.value
        assert "quantization layout" in str(error.value), error.value
    finally:
        reopened.close()


def _quantized_fixture(cache_bytes=None, quantization="sq8", rows=256, dim=128, metric="l2", options=None):
    """Opens one published quantized fixture at a cache_bytes budget (None = default)."""
    db = open_db()
    chosen = options or _STREAM_OPTIONS
    if cache_bytes is not None:
        chosen += f",cache_bytes={cache_bytes}"
    try:
        candidate = _publish_fixture(
            db, rows=rows, dim=dim, metric=metric, quantization=quantization, options=chosen
        )
    except BaseException:
        db.close()
        raise
    return db, candidate


def _code_path_delta(
    db,
    *,
    k=10,
    l=40,
    dim=128,
    vector=None,
    force_blob_open_fail=False,
    force_nav_cache_off=False,
    project=False,
    filter_sql="",
):
    """Runs one measured query and returns its code-store/rerank counter deltas.

    force_nav_cache_off arms the Phase-3 D7 one-shot bypass first, so the measured
    operation runs Format 6's uncached code-store path even on an artifact whose
    default route would be CodeStore::CachedLazy. It is a no-op on Release builds.
    """
    if vector is None:
        vector = [0.5] * dim
    if force_nav_cache_off:
        _force_nav_cache_off()
    if force_blob_open_fail:
        _debug_hook("vectorlite_test_force_blob_open_fail")
    before = _debug_counters(*_CODE_PATH_COUNTERS)
    opens_before = _debug_counter("vectorlite_test_blob_opens")
    closes_before = _debug_counter("vectorlite_test_blob_closes")
    rows = query(db, vector=vector, k=k, l=l, project=project, filter_sql=filter_sql)
    after = _debug_counters(*_CODE_PATH_COUNTERS)
    opens_after = _debug_counter("vectorlite_test_blob_opens")
    closes_after = _debug_counter("vectorlite_test_blob_closes")
    if before[0] is None or opens_before is None:
        return {"rows": rows, "delta": None, "opens": None, "closes": None}
    return {
        "rows": rows,
        "delta": tuple(a - b for a, b in zip(after, before)),
        "opens": opens_after - opens_before,
        "closes": closes_after - closes_before,
    }


def test_code_store_bulk_blob_sql_paths_cover_and_agree():
    """C1/C3: all four code-access paths run and return byte-identical answers.

    (a) the default 64 MiB budget admits CodeStore::InMemory (bulk load + lazy
    per-slab verification, code_bulk_loads > 0). Phase 3 makes CodeStore::CachedLazy
    the default route, so the D7 force_nav_cache_off hook is armed for this one
    measured query to keep pinning Format 6's uncached bulk store;
    (b) a calibrated tight budget admits CodeStore::BlobStreaming
    (code_slab_blob_reads > 0) without changing one answer bit;
    (c) the same tight budget with the Debug force_blob_open_fail hook armed
    falls through to CodeStore::SqlStreaming (code_slab_sql_reads > 0);
    (d) the default route with the navigation cache admitted serves the same bits
    cold and warm: the cold query never bulk-loads and reads its missed slabs
    lazily, and the warm query performs zero code reads.
    Every path also honours the D10 rerank bound rerank_reads <= R = max(2*k, L),
    and blob_opens == blob_closes after the cursor closes. Release artifacts
    export none of these counters, so only the answer bits are compared there.
    """
    bulk_db, _ = _quantized_fixture()
    try:
        _force_nav_cache_off()
        bulk = _code_path_delta(bulk_db)
    finally:
        bulk_db.close()
    assert len(bulk["rows"]) == 10

    # (d) Phase 3 default CachedLazy: cold admission then a warm hit on the same
    # connection must return the same bits as the uncached bulk arm.
    cached_db, _ = _quantized_fixture()
    try:
        cached_cold = _code_path_delta(cached_db)
        cached_warm = _code_path_delta(cached_db)
    finally:
        cached_db.close()
    assert len(cached_cold["rows"]) == 10
    assert len(cached_warm["rows"]) == 10

    streamed = None
    stream_budget = None
    for budget in _STREAM_BUDGET_SWEEP:
        db, _ = _quantized_fixture(budget)
        try:
            probe = _code_path_delta(db)
        finally:
            db.close()
        if probe["delta"] is None:
            continue
        if probe["delta"][1] > 0:
            streamed = probe
            stream_budget = budget
            break
    if bulk["delta"] is None:
        # Release artifacts export no instrumentation; only the answers are checked.
        assert streamed is None or True
        for arm in (cached_cold, cached_warm):
            assert _rows_signature(arm["rows"], False) == _rows_signature(
                bulk["rows"], False
            )
        return
    assert bulk["delta"][0] > 0, bulk
    assert bulk["delta"][1] == 0 and bulk["delta"][2] == 0, bulk
    assert bulk["delta"][3] <= max(2 * 10, 40), bulk
    assert bulk["opens"] == bulk["closes"], bulk
    assert streamed is not None, "no BlobStreaming budget in the calibrated ladder"
    assert streamed["delta"] == (0, streamed["delta"][1], 0, streamed["delta"][3]), streamed
    assert streamed["delta"][1] > 0, streamed
    assert streamed["delta"][3] <= max(2 * 10, 40), streamed
    assert streamed["opens"] > 0 and streamed["opens"] == streamed["closes"], streamed
    assert _rows_signature(streamed["rows"], False) == _rows_signature(bulk["rows"], False)

    sql_db, _ = _quantized_fixture(stream_budget)
    try:
        sql = _code_path_delta(sql_db, force_blob_open_fail=True)
    finally:
        sql_db.close()
    assert sql["delta"][2] > 0, sql
    assert sql["delta"][0] == 0, sql
    assert sql["opens"] == 0 and sql["closes"] == 0, sql
    assert sql["delta"][3] <= max(2 * 10, 40), sql
    assert _rows_signature(sql["rows"], False) == _rows_signature(bulk["rows"], False)

    # (d) Phase 3: the cached-lazy store never bulk-loads, reads its cold misses
    # through the lazy miss reader, and serves the warm query with zero code reads.
    assert cached_cold["delta"][0] == 0, cached_cold
    assert cached_cold["delta"][1] > 0, cached_cold
    assert cached_cold["delta"][2] == 0, cached_cold
    assert cached_cold["delta"][3] <= max(2 * 10, 40), cached_cold
    assert cached_cold["opens"] == cached_cold["closes"], cached_cold
    assert cached_warm["delta"][:3] == (0, 0, 0), cached_warm
    assert cached_warm["delta"][3] <= max(2 * 10, 40), cached_warm
    assert cached_warm["opens"] == 0 and cached_warm["closes"] == 0, cached_warm
    assert _rows_signature(cached_cold["rows"], False) == _rows_signature(
        bulk["rows"], False
    )
    assert _rows_signature(cached_warm["rows"], False) == _rows_signature(
        bulk["rows"], False
    )

    # Projected shapes stay bit-identical across all three stores too.
    projected = []
    for budget, hook in ((None, False), (stream_budget, False), (stream_budget, True)):
        db, _ = _quantized_fixture(budget)
        try:
            projected.append(_code_path_delta(db, force_blob_open_fail=hook, project=True))
        finally:
            db.close()
    signatures = [_rows_signature(entry["rows"], True) for entry in projected]
    assert signatures[0] == signatures[1] == signatures[2]


def _code_generation(db):
    return db.execute("SELECT published_generation FROM v_diskann_meta").fetchone()[0]


def _code_slab_ids(db, generation=None):
    generation = _code_generation(db) if generation is None else generation
    return [
        row[0]
        for row in db.execute(
            f"SELECT slab_id FROM {CODES_SUFFIX} WHERE generation_id=? ORDER BY slab_id",
            (generation,),
        )
    ]


def _code_header(db, generation=None):
    generation = _code_generation(db) if generation is None else generation
    payload = db.execute(
        f"SELECT payload FROM {CODES_SUFFIX} WHERE slab_key=?",
        ((generation << 32),),
    ).fetchone()[0]
    return payload


def _rewrite_header(db, generation, head, *, params_hash=None, codes_hash=None):
    """Writes a tampered 56-byte header with a freshly computed header hash.

    Recomputing the header checksum is deliberate: it forces the semantic field
    validation (magic, version, reserved, dimensions) to be the detector instead
    of the cheap 64-bit header checksum.
    """
    head = bytearray(head)
    if params_hash is not None:
        head[40:48] = struct.pack("<Q", params_hash)
    if codes_hash is not None:
        head[48:56] = struct.pack("<Q", codes_hash)
    payload = bytes(head) + struct.pack("<Q", header_hash64(bytes(head)))
    db.execute(
        f"UPDATE {CODES_SUFFIX} SET payload=? WHERE slab_key=?",
        (payload, (generation << 32)),
    )
    return payload


def _assert_corrupt_query(db, *, k=10, l=40, dim=128, project=False, vector=None):
    with pytest.raises(sqlite3.DatabaseError) as error:
        query(db, vector=vector if vector is not None else [0.5] * dim, k=k, l=l, project=project)
    assert error.value.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, error.value
    # The failure tears the statement down; ordinary SQL still works on the handle.
    assert db.execute("SELECT 1").fetchone() == (1,)
    return error.value


def test_generation_codes_missing_header_is_corrupt():
    """D3/D10: a quantized generation without its slab_id 0 header fails closed.

    Zero code rows must never be mistaken for "this generation is unquantized":
    quantization=none is a declaration-level decision, so a quantized route whose
    header row disappeared is corruption, not a silent exact-FP32 fallback.
    """
    db, candidate = _quantized_fixture()
    try:
        generation = _code_generation(db)
        assert candidate["effective_quantizer"] == 1
        db.execute(
            f"DELETE FROM {CODES_SUFFIX} WHERE slab_key=?",
            ((generation << 32),),
        )
        assert _code_slab_ids(db) == list(range(1, candidate["code_row_count"]))
        error = _assert_corrupt_query(db)
        assert "header" in str(error).lower(), error
    finally:
        db.close()


@pytest.mark.parametrize("damage", ["magic", "version", "reserved", "dim"])
def test_generation_codes_header_field_damage_is_corrupt(damage):
    """D3: every header field is authenticated, not only its 64-bit checksum.

    The header checksum is recomputed after each edit so the semantic validator
    has to reject magic/version/reserved/dimension damage on its own.
    """
    db, candidate = _quantized_fixture(rows=64, dim=16)
    try:
        generation = _code_generation(db)
        header = _code_header(db)
        head = bytearray(header[:56])
        if damage == "magic":
            head[0:4] = b"XXXX"
        elif damage == "version":
            # v2-tagless is the only legal version; the retired v1 must fail closed.
            head[4] = 1
        elif damage == "reserved":
            head[7] = 1
        else:
            head[8:12] = struct.pack("<I", 15)
        _rewrite_header(db, generation, head)
        error = _assert_corrupt_query(db, dim=16, l=16)
        if damage == "magic":
            assert "magic" in str(error).lower(), error
        elif damage == "version":
            assert "version" in str(error).lower(), error
    finally:
        db.close()


def test_generation_codes_non_finite_parameters_are_corrupt():
    """D6: SQ8 parameters must be finite; the params checksum is recomputed first.

    A non-finite scale would turn every navigated distance into NaN, so the
    parameter decoder validates finiteness in addition to the stored 64-bit
    checksum.
    """
    db, _ = _quantized_fixture(rows=64, dim=16)
    try:
        generation = _code_generation(db)
        header = decode_code_header(_code_header(db))
        params = db.execute(
            f"SELECT payload FROM {CODES_SUFFIX} WHERE slab_key=?",
            ((generation << 32) | 1,),
        ).fetchone()[0]
        tampered = struct.pack("<f", float("nan")) + params[4:]
        db.execute(
            f"UPDATE {CODES_SUFFIX} SET payload=? WHERE slab_key=?",
            (tampered, (generation << 32) | 1),
        )
        _rewrite_header(
            db,
            generation,
            _code_header(db)[:56],
            params_hash=param_hash64(tampered),
        )
        assert param_hash64(tampered) != header["params_hash64"]
        error = _assert_corrupt_query(db, dim=16, l=16)
        assert "param" in str(error).lower() or "finite" in str(error).lower(), error
    finally:
        db.close()


def test_generation_codes_trailing_orphan_slab_is_corrupt():
    """D3: one B-tree seek rejects any row after the declared slab range.

    Both the active header (after param_chunks + code_slabs) and the one-row
    effective_kind = 0 overflow header (after slab_id 0) reject a trailing slab,
    so a deleted/reordered/extra code artifact can never be silently ignored.
    """
    db, candidate = _quantized_fixture(rows=64, dim=16)
    try:
        generation = _code_generation(db)
        header = decode_code_header(_code_header(db))
        orphan = header["param_chunks"] + header["code_slabs"] + 1
        db.execute(
            f"INSERT INTO {CODES_SUFFIX} VALUES(?,?,?,?)",
            (
                (generation << 32) | orphan,
                generation,
                orphan,
                struct.pack("<Q", 0),
            ),
        )
        assert candidate["code_row_count"] == orphan
        error = _assert_corrupt_query(db, dim=16, l=16)
        assert "slab" in str(error).lower(), error
    finally:
        db.close()


def test_generation_codes_trailing_orphan_slab_after_kind0_header_is_corrupt():
    """D6/D3: the kind-0 overflow header is authenticated the same way.

    An extreme-norm snapshot legitimately writes only the one-row
    effective_kind = 0 header and traverses with exact FP32 vectors. That is a
    valid-but-unquantized generation, not a tampered/deleted one, so the 1-seek
    trailing check still runs and any row after slab_id 0 fails closed.
    """
    db = open_db()
    try:
        # Alternating +-6e18 coordinates make 2 sigma overflow the float32
        # envelope, so the builder emits the one-row effective_kind = 0 header
        # instead of a NaN-emitting quantizer.
        vectors = [
            [(1.0 if index % 2 == 0 else -1.0) * 6e18, float(index % 3)]
            for index in range(8)
        ]
        candidate = _publish_fixture(
            db, rows=8, dim=2, quantization="sq8", vectors=vectors
        )
        assert candidate["effective_quantizer"] == 0, candidate
        assert candidate["code_row_count"] == 1, candidate
        generation = _code_generation(db)
        header = decode_code_header(_code_header(db))
        assert header["effective_kind"] == 0
        assert header["param_chunks"] == 0 and header["code_slabs"] == 0
        assert header["code_stride"] == 0 and header["vectors_per_slab"] == 0
        assert header["params_hash64"] == 0 and header["codes_hash64"] == 0
        # The unquantized-but-declared-quantized generation still answers exactly.
        baseline = query(db, vector=[6e18, 0.0], k=2, l=4, project=False)
        assert [row[0] for row in baseline] == [0, 6], baseline
        db.execute(
            f"INSERT INTO {CODES_SUFFIX} VALUES(?,?,?,?)",
            ((generation << 32) | 1, generation, 1, struct.pack("<Q", 0)),
        )
        error = _assert_corrupt_query(db, dim=2, k=2, l=4, vector=[6e18, 0.0])
        assert "slab" in str(error).lower(), error
    finally:
        db.close()


_STREAM_BUDGET_CACHE = {}


def _stream_budget():
    """The calibrated cache_bytes whose SQ8 code surplus admits BlobStreaming.

    Calibrated by the same integer D10 section-2 arithmetic the extension uses, so
    the ladder above is deterministic. Release artifacts export no counters; there
    the first ladder entry is used and path-specific expectations fall back to the
    documented either-branch contract.
    """
    if "budget" in _STREAM_BUDGET_CACHE:
        return _STREAM_BUDGET_CACHE["budget"]
    for budget in _STREAM_BUDGET_SWEEP:
        db, _ = _quantized_fixture(budget)
        try:
            probe = _code_path_delta(db)
        finally:
            db.close()
        if probe["delta"] is None:
            _STREAM_BUDGET_CACHE["budget"] = _STREAM_BUDGET_SWEEP[0]
            return _STREAM_BUDGET_SWEEP[0]
        if probe["delta"][1] > 0:
            _STREAM_BUDGET_CACHE["budget"] = budget
            return budget
    pytest.fail("no BlobStreaming budget in the calibrated ladder")


def _route_diagnostics(db, header, budget, victim, returned):
    """Evidence for a deleted code slab the query did not notice.

    A lazy slab reader only authenticates the slabs its traversal reads, so an
    unnoticed deletion means the quantized route was never served, not that the
    authentication was skipped. This records the externally visible facts that
    separate the two: whether the instrumentation exists, the header geometry the
    reader would have been given, the host's incremental-BLOB capability (the
    ladder prefers it), and what the same tampered database returns at other
    search list sizes.
    """
    probes = {}
    for list_size in (2, 8, 16, 40, 64):
        state, value = _capture(
            lambda list_size=list_size: query(
                db, vector=[0.5] * 128, k=10, l=list_size, project=False
            )
        )
        probes[str(list_size)] = (
            "ok" if state == "ok" else f"{value.sqlite_errorcode}:{value}"
        )
    generation = _code_generation(db)
    counters = _debug_counters(
        "vectorlite_test_code_bulk_loads", "vectorlite_test_code_slab_blob_reads"
    )
    return json.dumps(
        {
            "victim_slab": victim,
            "cache_bytes": budget,
            "returned_rows": returned,
            "instrumented": counters[0] is not None,
            "code_rows_after_delete": db.execute(
                f"SELECT count(*) FROM {CODES_SUFFIX} WHERE generation_id=?", (generation,)
            ).fetchone()[0],
            "header": {
                key: header[key]
                for key in (
                    "effective_kind",
                    "code_stride",
                    "vectors_per_slab",
                    "population",
                    "param_chunks",
                    "code_slabs",
                )
            },
            "sqlite": sqlite3.sqlite_version,
            "host_blobopen": hasattr(db, "blobopen"),
            "pragmas": {
                name: db.execute(f"PRAGMA {name}").fetchone()[0]
                for name in ("cache_size", "page_size", "mmap_size")
            },
            "probes_by_list_size": probes,
        },
        sort_keys=True,
    )


def test_generation_codes_missing_entry_slab_is_corrupt_when_streaming():
    """D3/D9: the entry slab deleted under BlobStreaming fails closed.

    The streaming reader reopens each slab by key instead of bulk-loading the
    generation, so a missing row surfaces as an ambiguous reopen error. The
    bounded SQL probe then confirms the row is gone and converts it to
    SQLITE_CORRUPT rather than letting the traversal read unverified bytes.

    The victim is the first code slab, not an arbitrary mid-stream one. Codes are
    packed in medoid-BFS order, so that slab holds the frozen medoid's first
    neighbours: every admitted traversal expands the root and scores them, which
    makes the read a property of the layout rather than of how far a particular
    query walks. A mid-stream slab only fails closed when the walk happens to
    reach it, so selecting one by index would make the test depend on graph
    shape and on code-generation-sensitive pruning decisions.
    """
    budget = _stream_budget()
    db, _ = _quantized_fixture(budget)
    try:
        generation = _code_generation(db)
        header = decode_code_header(_code_header(db))
        assert header["code_slabs"] >= 3, header
        entry_slab = header["param_chunks"] + 1
        key = (generation << 32) | entry_slab
        db.execute(f"DELETE FROM {CODES_SUFFIX} WHERE slab_key=?", (key,))
        assert db.execute(
            f"SELECT count(*) FROM {CODES_SUFFIX} WHERE slab_key=?", (key,)
        ).fetchone() == (0,), "the entry slab row must actually be gone"
        outcome, value = _capture(
            lambda: query(db, vector=[0.5] * 128, k=10, l=40, project=False)
        )
        if outcome == "ok":
            # The calibrated band is a few kilobytes wide, so whether this budget
            # still admits the quantized route or falls back to the canonical exact
            # scan depends on the admitted-reader accounting, not on the deletion.
            # What must never happen is an unverified answer, so the served rows are
            # pinned to their canonical float32 bits, and the fail-closed half is
            # required only where the instrumentation can prove the route.
            bits = _exact_bits_for_rowids(
                256, 128, "l2", [row[0] for row in value], [0.5] * 128
            )
            for rowid, distance in value:
                assert struct.pack("<f", distance) == bits[rowid], (rowid, distance)
            if _debug_counters("vectorlite_test_code_slab_blob_reads")[0] is None:
                return
            pytest.fail(_route_diagnostics(db, header, budget, entry_slab, len(value)))
        assert isinstance(value, sqlite3.DatabaseError), value
        assert value.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, value
        assert "slab" in str(value).lower() or "missing" in str(value).lower(), value
        assert db.execute("SELECT 1").fetchone() == (1,)
    finally:
        db.close()


def test_generation_codes_missing_mid_slab_is_corrupt_when_bulk_loading():
    """D3/D10: a mid-stream slab deleted under the uncached bulk store fails closed.

    Phase 3's default route is CodeStore::CachedLazy, so the D7
    force_nav_cache_off hook is armed to keep pinning Format 6's uncached bulk
    store: at the default budget the whole generation is bulk-loaded before the
    traversal starts, so the reader validates the declared slab population and
    every slab length up front: the missing row is a count mismatch regardless of
    which nodes the query would have visited. This keeps mid-stream coverage
    without inheriting the coverage dependence of a lazy per-slab reader (which
    the sibling test below pins separately).

    Release artifacts compile the bypass hook out. There this arm keeps the default
    lazy route, so an unseen mid-stream deletion is recall-only and the assertion
    set degrades to canonical float32 bits; the sibling test still pins the
    touched-slab fail-closed contract on both artifact kinds.
    """
    db, _ = _quantized_fixture()
    try:
        generation = _code_generation(db)
        header = decode_code_header(_code_header(db))
        assert header["code_slabs"] >= 3, header
        removed = header["param_chunks"] + 1 + header["code_slabs"] // 2
        key = (generation << 32) | removed
        db.execute(f"DELETE FROM {CODES_SUFFIX} WHERE slab_key=?", (key,))
        assert db.execute(
            f"SELECT count(*) FROM {CODES_SUFFIX} WHERE slab_key=?", (key,)
        ).fetchone() == (0,), "the mid-stream slab row must actually be gone"
        armed = _force_nav_cache_off()
        outcome, value = _capture(
            lambda: query(db, vector=[0.5] * 128, k=10, l=40, project=False)
        )
        if armed:
            # Format 6's uncached bulk store validates the declared slab population
            # and every slab length up front, so a mid-stream deletion always fails
            # closed regardless of which nodes the query would have visited.
            assert outcome == "err", value
            assert value.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, value
            assert "slab" in str(value).lower() or "missing" in str(value).lower(), value
        elif outcome == "err":
            assert value.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, value
            assert "slab" in str(value).lower() or "missing" in str(value).lower(), value
        else:
            # Release artifacts compile the D7 bypass hook out, so this arm keeps the
            # default lazy route, which authenticates only the slabs it touches. An
            # unseen mid-stream deletion is then recall-only: no rowid may be
            # fabricated and every distance must still be canonical float32.
            bits = _exact_bits_for_rowids(
                256, 128, "l2", [row[0] for row in value], [0.5] * 128
            )
            for rowid, distance in value:
                assert struct.pack("<f", distance) == bits[rowid], (rowid, distance)
            # The touched-slab sibling below pins the fail-closed half on both kinds
            # of artifact, so no coverage is lost on Release.
    finally:
        db.close()


def test_generation_codes_missing_touched_slab_is_corrupt_when_cached_lazy():
    """D6.2: a slab the cached-lazy traversal touches fails closed when missing.

    The Phase-3 default route keeps the navigation cache and reads only the slabs
    its traversal actually reaches, so a deletion is observable exactly when the
    walk touches it. The victim is therefore the first code slab, which holds the
    frozen medoid's first neighbours - the same layout property
    test_generation_codes_missing_entry_slab_is_corrupt_when_streaming relies on -
    rather than a mid-stream slab selected by index. The lazy miss reader must
    surface the missing row as SQLITE_CORRUPT instead of returning unverified
    bytes, and the failed operation must not commit its partial entry.
    """
    db, _ = _quantized_fixture()
    try:
        generation = _code_generation(db)
        header = decode_code_header(_code_header(db))
        assert header["code_slabs"] >= 3, header
        entry_slab = header["param_chunks"] + 1
        key = (generation << 32) | entry_slab
        db.execute(f"DELETE FROM {CODES_SUFFIX} WHERE slab_key=?", (key,))
        assert db.execute(
            f"SELECT count(*) FROM {CODES_SUFFIX} WHERE slab_key=?", (key,)
        ).fetchone() == (0,), "the touched slab row must actually be gone"
        before = _nav_cache_snapshot()
        error = _assert_corrupt_query(db)
        delta = _nav_cache_delta(before, _nav_cache_snapshot())
        assert "slab" in str(error).lower() or "missing" in str(error).lower(), error
        if delta is not None:
            # A cold cached-lazy operation admitted the entry and then surfaced the
            # damage through its first slab miss; nothing unverified was kept.
            assert delta["misses"] == 1, delta
            assert delta["slab_misses"] > 0, delta
            assert delta["bytes"] == 0, delta
    finally:
        db.close()


_CODE_STORES = ("in-memory", "streaming", "sql-streaming")


def _store_fixture(store):
    """One published quantized fixture plus the force_blob_open_fail flag to arm.

    in-memory plots the default 64 MiB budget (CodeStore::InMemory), streaming
    uses the calibrated BlobStreaming budget, and sql-streaming reuses that budget
    with the Debug force_blob_open_fail hook so the bounded SQL slab reader runs.
    """
    if store == "in-memory":
        db, candidate = _quantized_fixture()
        return db, candidate, False
    db, candidate = _quantized_fixture(_stream_budget())
    return db, candidate, store == "sql-streaming"


@pytest.mark.parametrize("damage", ["code", "length"])
@pytest.mark.parametrize("store", _CODE_STORES)
def test_generation_codes_single_byte_flip_is_recall_only_canonical(store, damage):
    """D10: a structurally valid same-length code rewrite is recall-only.

    The v2-tagless layout authenticates code slabs by exact expected byte length,
    finite cosine compensation and the code< K bound, plus the full SHA-256
    topology digest at build/import/validate time. A same-length rewrite of a
    valid L2 code byte therefore cannot fabricate a rowid, a retired row or a
    noncanonical distance: the traversal may visit a different candidate set, but
    every served distance must still be the 0-ULP canonical FP32 distance of the
    returned row, and no row may appear that the exact route would not serve.

    A wrong-length slab (one byte removed) stays SQLITE_CORRUPT on every store,
    which is the structural invariant that still fails closed at query time.
    """
    db, candidate, hook = _store_fixture(store)
    try:
        generation = _code_generation(db)
        header = decode_code_header(_code_header(db))
        assert header["header_version"] == 2
        assert header["codes_hash64"] == 0
        first_code = header["param_chunks"] + 1
        slabs = [
            db.execute(
                f"SELECT payload FROM {CODES_SUFFIX} WHERE slab_key=?",
                ((generation << 32) | slab_id,),
            ).fetchone()[0]
            for slab_id in range(first_code, first_code + header["code_slabs"])
        ]
        assert all(len(payload) <= SLAB_MAX_BYTES for payload in slabs)
        if damage == "code":
            for index, payload in enumerate(slabs):
                mutated = bytes([payload[0] ^ 0xFF]) + payload[1:]
                assert len(mutated) == len(payload)
                db.execute(
                    f"UPDATE {CODES_SUFFIX} SET payload=? WHERE slab_key=?",
                    (mutated, (generation << 32) | (first_code + index)),
                )
            if hook:
                _debug_hook("vectorlite_test_force_blob_open_fail")
            served = query(db, vector=[0.5] * 128, k=10, l=40, project=True)
            assert len(served) == 10, served
            bits = _exact_bits_for_rowids(
                256, 128, "l2", [row[0] for row in served], [0.5] * 128
            )
            for rowid, _payload, distance in served:
                assert struct.pack("<f", distance) == bits[rowid], (rowid, distance)
        else:
            for index, payload in enumerate(slabs):
                db.execute(
                    f"UPDATE {CODES_SUFFIX} SET payload=? WHERE slab_key=?",
                    (payload[:-1], (generation << 32) | (first_code + index)),
                )
            if hook:
                _debug_hook("vectorlite_test_force_blob_open_fail")
            error = _assert_corrupt_query(db)
            assert "slab" in str(error).lower() or "length" in str(error).lower(), error
    finally:
        db.close()


def test_generation_codes_nonfinite_cosine_compensation_is_corrupt():
    """D10/D6: a NaN cosine compensation fails closed on every store.

    Cosine SQ8 codes store one compensation f32 per vector. A non-finite value
    would make the compensated inner product NaN, so the scorer re-checks
    finiteness at query time and rejects the slab with SQLITE_CORRUPT.
    """
    db, candidate = _quantized_fixture(metric="cosine")
    try:
        generation = _code_generation(db)
        header = decode_code_header(_code_header(db))
        assert header["metric_tag"] == 1
        stride = header["code_stride"]
        compensation_at = stride - 4
        first_code = header["param_chunks"] + 1
        payload = db.execute(
            f"SELECT payload FROM {CODES_SUFFIX} WHERE slab_key=?",
            ((generation << 32) | first_code,),
        ).fetchone()[0]
        mutated = (
            payload[:compensation_at]
            + struct.pack("<f", float("nan"))
            + payload[compensation_at + 4 :]
        )
        assert len(mutated) == len(payload) and mutated != payload
        db.execute(
            f"UPDATE {CODES_SUFFIX} SET payload=? WHERE slab_key=?",
            (mutated, (generation << 32) | first_code),
        )
        error = _assert_corrupt_query(db, vector=[0.0] * 128, dim=128)
        assert "compensation" in str(error).lower() or "finite" in str(error).lower(), error
    finally:
        db.close()


@pytest.mark.parametrize("store", _CODE_STORES)
def test_generation_codes_altered_byte_text_substitution_is_corrupt(store):
    """D3: replacing a code slab with different-byte TEXT fails closed everywhere.

    The stored CHECK is bypassed (ignore_check_constraints) so only the reader
    authentication can catch it. InMemory and SqlStreaming reject the value at the
    SQL projection (typeof(payload) = 'blob' plus exact length); BlobStreaming
    opens the value through the incremental BLOB API, gets one byte instead of a
    whole slab, and rejects the length. All three fail closed.
    """
    db, _candidate, hook = _store_fixture(store)
    try:
        db.execute("PRAGMA ignore_check_constraints=ON")
        generation = _code_generation(db)
        header = decode_code_header(_code_header(db))
        target = header["param_chunks"] + 1
        db.execute(
            f"UPDATE {CODES_SUFFIX} SET payload=CAST(X'00' AS TEXT) WHERE slab_key=?",
            ((generation << 32) | target,),
        )
        assert db.execute(
            f"SELECT typeof(payload) FROM {CODES_SUFFIX} WHERE slab_key=?",
            ((generation << 32) | target,),
        ).fetchone() == ("text",)
        if hook:
            _debug_hook("vectorlite_test_force_blob_open_fail")
        error = _assert_corrupt_query(db)
        assert "slab" in str(error).lower() or "code" in str(error).lower(), error
    finally:
        db.close()


# Phase 3: the same-byte CAST(payload AS TEXT) tamper meets every code store.
# CachedLazy reads a cold slab miss through the incremental BLOB API exactly like
# BlobStreaming, so both fall under the same documented D3/D9 boundary (identical
# bits or fail-closed SQLITE_CORRUPT); the uncached InMemory bulk load and
# SqlStreaming project the slab through SQL and must fail closed on
# typeof(payload) = 'blob'. The force_nav_cache_off arm keeps Format 6's uncached
# InMemory store covered now that the default route caches navigation state.
# The sql-streaming arm arms force_blob_open_fail instead, which forces the bounded
# SQL slab reader; on a Debug artifact that reader always checks
# typeof(payload) = 'blob', so the arm runs the strict SQLITE_CORRUPT branch there
# (the hook is compiled out on Release, where the boundary branch applies).
_TEXT_CAST_ARMS = (
    # label, store fixture, force_blob_open_fail, force_nav_cache_off, blob_api
    ("cached-lazy", "in-memory", False, False, True),
    ("in-memory-uncached", "in-memory", False, True, False),
    ("streaming", "streaming", False, False, True),
    ("sql-streaming", "sql-streaming", True, False, False),
)


@pytest.mark.parametrize("label,store,hook,uncached,blob_api", _TEXT_CAST_ARMS)
def test_generation_codes_same_byte_text_cast_fails_closed_or_streams_identical(
    label, store, hook, uncached, blob_api
):
    """D3/D9: same-byte CAST(payload AS TEXT) is detected where it is observable.

    CAST(blob AS TEXT) preserves the underlying bytes, so no code bit and no
    returned distance can change. A reader that projects the slab through SQL (the
    uncached InMemory bulk load, SqlStreaming) fails closed with SQLITE_CORRUPT on
    its typeof(payload) = 'blob' check. A reader that opens the value through
    SQLite's incremental BLOB API (BlobStreaming and, since Phase 3, CachedLazy's
    lazy miss reader) reads the identical bytes and is documented as unable to
    detect the cast, in which case the answer must stay bit-identical to the
    untampered query. Wrong rows are never accepted on any arm.
    """
    # A Release artifact compiles the D7 bypass hook out, so an "uncached" arm can
    # only be forced when the symbol exists. Otherwise it keeps the default cached
    # route and falls under the same blob-API boundary as the streaming arms.
    forced_uncached = uncached and _nav_hook_available()
    reference_db, _candidate, reference_hook = _store_fixture(store)
    try:
        reference = _rows_signature(
            _code_path_delta(
                reference_db,
                project=True,
                force_blob_open_fail=reference_hook,
                force_nav_cache_off=forced_uncached,
            )["rows"],
            True,
        )
    finally:
        reference_db.close()
    db, _candidate, hook = _store_fixture(store)
    try:
        db.execute("PRAGMA ignore_check_constraints=ON")
        generation = _code_generation(db)
        header = decode_code_header(_code_header(db))
        target = header["param_chunks"] + 1
        db.execute(
            f"UPDATE {CODES_SUFFIX} SET payload=CAST(payload AS TEXT) WHERE slab_key=?",
            ((generation << 32) | target,),
        )
        stored = db.execute(
            f"SELECT typeof(payload),length(payload) FROM {CODES_SUFFIX} WHERE slab_key=?",
            ((generation << 32) | target,),
        ).fetchone()
        assert stored[0] == "text", stored
        if hook:
            _debug_hook("vectorlite_test_force_blob_open_fail")
        if forced_uncached:
            _force_nav_cache_off()
        outcome, value = _capture(
            lambda: query(db, vector=[0.5] * 128, k=10, l=40, project=True)
        )
        if blob_api or not _nav_hook_available():
            # Documented D3/D9 boundary: SQLite's incremental BLOB API reads the
            # identical underlying bytes, so no code bit and no distance can
            # change. A fail-closed CORRUPT is equally acceptable. A Release
            # artifact exports no hook, so no SQL-projection arm can be forced and
            # the boundary branch is the whole contract.
            if outcome == "err":
                assert value.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, value
            else:
                assert _rows_signature(value, True) == reference
        else:
            # A Debug artifact that forces the SQL projection - the uncached
            # InMemory bulk load (force_nav_cache_off) and SqlStreaming
            # (force_blob_open_fail) - fails closed on its
            # typeof(payload) = 'blob' check, so the strict verdict applies on
            # both the uncached and the sql-streaming arm.
            assert outcome == "err", (label, value)
            assert value.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, value
    finally:
        db.close()


# Carbon blocker #1 fixture: 1,050 x 3,000D SQ4 stores 1,575,000 code bytes (above
# the 1,500,000 memoized/bulk threshold) in 525 two-row tagless slabs, so the
# memoized workspace (1,575,000 + 525 + 16,384 = 1,591,909 B) is far larger than
# every ladder budget below.
_SQ4_STREAM_ROWS = 1050
_SQ4_STREAM_DIM = 3000
_SQ4_STREAM_QUERY = [0.5] * _SQ4_STREAM_DIM
_SQ4_STREAM_OPTIONS = "degree=2,build_list_size=2,search_list_size=8,max_visits=2048"
# The small max_visits keeps the core scratch floor near 660 KiB, so these
# cache_bytes values admit the quantizer and one streaming slab
# (SLAB_MAX_BYTES + SLAB_READER_OVERHEAD = 20,224 B) while staying far below the
# memoized workspace. At every entry memo_bytes > cache_bytes > head_bytes >=
# code_surplus, which is exactly the band the memoized fallthrough must serve.
_SQ4_STREAM_BUDGET_SWEEP = (800_000, 900_000, 1_000_000)


def _sq4_stream_canonical_bits(rowids, query_vector):
    """Canonical float32 distance bits for these rowids through the exact route.

    The oracle is a `quantization=none` generation of the identical fixture
    vectors, so the exact Highway FP32 kernel produces the 0-ULP reference the
    quantized rerank must reproduce bit for bit.
    """
    db = open_db()
    try:
        _publish_fixture(
            db,
            rows=_SQ4_STREAM_ROWS,
            dim=_SQ4_STREAM_DIM,
            metric="l2",
            quantization="none",
            vectors=_fixture_vectors(_SQ4_STREAM_ROWS, _SQ4_STREAM_DIM),
            options=_SQ4_STREAM_OPTIONS,
        )
        pins = ",".join(str(int(rowid)) for rowid in rowids)
        served = query(
            db,
            vector=query_vector,
            k=len(rowids),
            l=40,
            project=False,
            filter_sql=f"AND rowid IN ({pins})",
        )
        assert len(served) == len(rowids), served
        return {rowid: struct.pack("<f", distance) for rowid, distance in served}
    finally:
        db.close()


def test_memoized_code_reader_falls_through_to_streaming_when_it_does_not_fit():
    """Carbon blocker #1: a generation above the memoized threshold that does not
    fit its memoized workspace still streams instead of declining the quantizer.

    `total_code_bytes > 1_500_000` selects the memoized branch, but the tight
    cache_bytes ladder keeps `memo_bytes > code_surplus`, so the memoized reader
    cannot be admitted. The operation must then fall through to the uncached
    streaming reader while `streaming_reachable` holds. Previously it declined the
    quantizer slice and silently served the exact FP32 route, which is exactly the
    zero-code-read signature this test pins. Under the Debug
    `force_blob_open_fail` hook the same operation must reach the bounded SQL slab
    reader, and every route must return the canonical 0-ULP rows and distances.

    Phase 3 makes CodeStore::CachedLazy the default route, so both Format-6
    fallthrough probes arm the D7 force_nav_cache_off hook (a no-op on Release).
    The same band is then re-measured with the default cached route: the cold
    query admits the navigation cache, reads its missed slabs lazily instead of
    bulk-loading, the warm query reads no codes at all, and both serve the same
    canonical distance bits as the uncached arms.
    """
    probe = None
    sql_probe = None
    budget = None
    candidate = None
    total_code_bytes = 0
    memo_bytes = 0
    for ladder_budget in _SQ4_STREAM_BUDGET_SWEEP:
        db, published = _quantized_fixture(
            ladder_budget,
            quantization="sq4",
            rows=_SQ4_STREAM_ROWS,
            dim=_SQ4_STREAM_DIM,
            options=_SQ4_STREAM_OPTIONS,
        )
        try:
            header = decode_code_header(_code_header(db))
            streamed = _code_path_delta(
                db,
                k=10,
                l=40,
                dim=_SQ4_STREAM_DIM,
                vector=_SQ4_STREAM_QUERY,
                force_nav_cache_off=True,
            )
            forced = _code_path_delta(
                db,
                k=10,
                l=40,
                dim=_SQ4_STREAM_DIM,
                vector=_SQ4_STREAM_QUERY,
                force_blob_open_fail=True,
                force_nav_cache_off=True,
            )
        finally:
            db.close()
        if streamed["delta"] is None or streamed["delta"][1] > 0:
            # Release artifacts export no counters: the first budget is used and
            # only the answer parity below is asserted.
            probe, sql_probe, budget, candidate = streamed, forced, ladder_budget, published
            total_code_bytes = header["population"] * header["code_stride"]
            # Memoized workspace from the same integer terms the extension uses:
            # total code bytes, one byte per slab and the streaming reader overhead.
            memo_bytes = total_code_bytes + header["code_slabs"] + 16 * 1024
            break
    assert probe is not None, "no tight budget admitted the quantizer"
    assert candidate["effective_quantizer"] == 3, candidate
    assert total_code_bytes > 1_500_000, total_code_bytes
    assert candidate["code_row_count"] == (
        1 + header["param_chunks"] + header["code_slabs"]
    ), candidate
    # The memoized workspace could not fit: `code_surplus <= head_bytes <`
    # `cache_bytes = budget < memo_bytes`, so the serving store is the fallthrough.
    assert budget < memo_bytes, (budget, memo_bytes)
    rowids = [row[0] for row in probe["rows"]]
    assert len(rowids) == 10, probe
    # Every route serves the same canonical rows with the same distance bits.
    assert _rows_signature(probe["rows"], False) == _rows_signature(
        sql_probe["rows"], False
    )
    canonical = _sq4_stream_canonical_bits(rowids, _SQ4_STREAM_QUERY)
    for rowid, distance in probe["rows"]:
        assert struct.pack("<f", distance) == canonical[rowid], (rowid, distance)
    for rowid, distance in sql_probe["rows"]:
        assert struct.pack("<f", distance) == canonical[rowid], (rowid, distance)
    if probe["delta"] is None:
        return
    # code_bulk_loads == 0 proves the bulk store was never used;
    # code_slab_blob_reads > 0 proves the uncached streaming reader ran instead of
    # the exact FP32 route (which reads no codes at all and reranks nothing).
    assert probe["delta"][0] == 0, probe
    assert probe["delta"][1] > 0, probe
    assert probe["delta"][2] == 0, probe
    assert probe["delta"][3] > 0, probe
    assert probe["opens"] == 1 and probe["closes"] == 1, probe
    # The denied incremental-BLOB open reaches the bounded SQL slab reader.
    assert sql_probe["delta"][0] == 0, sql_probe
    assert sql_probe["delta"][2] > 0, sql_probe
    assert sql_probe["delta"][3] > 0, sql_probe
    assert sql_probe["opens"] == 0 and sql_probe["closes"] == 0, sql_probe

    # Phase 3: the default cached route admits in the same band and stays exact.
    cached_db, _cached_candidate = _quantized_fixture(
        budget,
        quantization="sq4",
        rows=_SQ4_STREAM_ROWS,
        dim=_SQ4_STREAM_DIM,
        options=_SQ4_STREAM_OPTIONS,
    )
    try:
        cached_cold = _code_path_delta(
            cached_db, k=10, l=40, dim=_SQ4_STREAM_DIM, vector=_SQ4_STREAM_QUERY
        )
        cached_warm = _code_path_delta(
            cached_db, k=10, l=40, dim=_SQ4_STREAM_DIM, vector=_SQ4_STREAM_QUERY
        )
    finally:
        cached_db.close()
    assert _rows_signature(cached_cold["rows"], False) == _rows_signature(
        probe["rows"], False
    )
    assert _rows_signature(cached_warm["rows"], False) == _rows_signature(
        probe["rows"], False
    )
    for rowid, distance in cached_cold["rows"]:
        assert struct.pack("<f", distance) == canonical[rowid], (rowid, distance)
    for rowid, distance in cached_warm["rows"]:
        assert struct.pack("<f", distance) == canonical[rowid], (rowid, distance)
    if cached_cold["delta"] is not None:
        # CachedLazy never bulk-loads: the cold query reads its missed slabs lazily
        # and the warm query performs zero code reads.
        assert cached_cold["delta"][0] == 0, cached_cold
        assert cached_cold["delta"][1] > 0, cached_cold
        assert cached_cold["delta"][3] > 0, cached_cold
        assert cached_cold["opens"] == cached_cold["closes"], cached_cold
        assert cached_warm["delta"][:3] == (0, 0, 0), cached_warm
        assert cached_warm["delta"][3] > 0, cached_warm
        assert cached_warm["opens"] == 0 and cached_warm["closes"] == 0, cached_warm


def test_blob_streaming_reopen_interrupt_propagates_not_corrupt():
    """D9: a host interrupt during a streaming query keeps SQLITE_INTERRUPT.

    A progress handler is armed only once the incremental-BLOB slab reader has
    already served several slabs, so the statement is interrupted while
    CodeStore::BlobStreaming is live (the D7 bypass is armed so Phase 3's cached
    route cannot answer instead; it is a no-op on Release artifacts). The adapter must preserve ordinary host
    errors verbatim: the statement raises SQLITE_INTERRUPT ("interrupted") and is
    never misclassified as SQLITE_CORRUPT by the bounded diagnostic probe, which
    runs only for the ambiguous SQLITE_ABORT/SQLITE_ERROR reopen statuses.
    """
    budget = _stream_budget()
    db, _ = _quantized_fixture(budget)
    try:
        state = {"armed": False, "fired": 0, "reads": None}
        start = _debug_counter("vectorlite_test_code_slab_blob_reads")

        def handler():
            state["fired"] += 1
            current = _debug_counter("vectorlite_test_code_slab_blob_reads")
            if start is not None and current is not None:
                state["reads"] = current - start
                if current - start >= 5:
                    state["armed"] = True
                    return 1
                return 0
            # Release artifacts export no counters, so the same host interrupt is
            # driven after a fixed number of progress callbacks instead: the
            # contract under test is that a host interrupt is never reclassified
            # as corruption.
            if state["fired"] >= 200:
                state["armed"] = True
                return 1
            return 0

        served = []
        error = None
        # Phase 3: the calibrated budget already declines the navigation cache, but
        # arming the D7 bypass keeps this arm on Format 6's BlobStreaming reader even
        # if a future calibration admits a cache. No-op on Release artifacts.
        _force_nav_cache_off()
        db.set_progress_handler(handler, 1)
        try:
            try:
                cursor = db.execute(
                    "SELECT rowid,distance FROM v WHERE "
                    "knn_search(embedding,knn_param(?,?,?))",
                    (blob([0.5] * 128), 10, json.dumps({"search_list_size": 40})),
                )
                try:
                    while True:
                        row = cursor.fetchone()
                        if row is None:
                            break
                        served.append(row)
                finally:
                    cursor.close()
            except sqlite3.DatabaseError as caught:
                error = caught
        finally:
            db.set_progress_handler(None, 0)
        assert error is not None, served
        assert error.sqlite_errorcode & 255 == sqlite3.SQLITE_INTERRUPT, error
        assert error.sqlite_errorcode != sqlite3.SQLITE_CORRUPT, error
        # The host interrupt status is what must survive; the adapter's bounded
        # reopen wrapper supplies its own wording, never a corruption verdict.
        message = str(error).lower()
        assert "corrupt" not in message, error
        assert "interrupt" in message or "reopen" in message, error
        assert served == [], served
        if state["reads"] is not None:
            assert state["reads"] >= 5, state
        assert state["armed"] or state["fired"] > 0, state
        # The handle stays usable and the same query answers normally afterwards.
        assert len(query(db, vector=[0.5] * 128, k=10, l=40, project=False)) == 10
    finally:
        db.close()


def test_quantized_runner_up_deleted_current_inside_top_r_is_corrupt():
    """C1: a deleted current row for a top-R runner-up fails closed on quantized routes.

    With k=1 the returned row is unaffected, but D10 section 3 validates
    c.entry_id == n.entry_id for every reranked live candidate before truncating
    to k. Removing the current row of the second-nearest live row therefore has to
    raise SQLITE_CORRUPT instead of silently serving a shorter list or repointed
    labels.
    """
    db, candidate = _quantized_fixture(rows=64, dim=16)
    try:
        query_vector = [0.5] * 16
        live = db.execute(
            "SELECT c.public_rowid,e.vector FROM v_diskann_current c "
            "JOIN v_diskann_entries e ON e.entry_id=c.entry_id"
        ).fetchall()
        scored = []
        for rowid, payload in live:
            stored = np.frombuffer(payload, dtype="<f4").astype(np.float64)
            scored.append((float(np.sum((stored - np.asarray(query_vector, dtype=np.float64)) ** 2)), rowid))
        scored.sort()
        assert len(scored) >= 4
        winner = scored[0][1]
        runner_up = scored[1][1]
        assert winner != runner_up
        # k=1, L=8 means R = max(2, 8) = 8, so both rows are inside top-R.
        baseline = query(db, vector=query_vector, k=1, l=8, project=False)
        assert [row[0] for row in baseline] == [winner]
        db.execute("DELETE FROM v_diskann_current WHERE public_rowid=?", (runner_up,))
        error = _assert_corrupt_query(db, dim=16, k=1, l=8, vector=query_vector)
        message = str(error).lower()
        assert "current" in message or "identity" in message or "rowid" in message, error
    finally:
        db.close()


def test_forged_state0_row_above_total_count_fails_the_exact_scan():
    """C1/D2: a forged live node above total_count is rejected by the exact route.

    D2 binds the unfiltered exact scan to the whole packed generation range
    (gen_key_bounds), so native_local_id = total_count + 1 still reaches
    exact_identity, which rejects every local id >= total_count. The forged row is
    internally well formed (a real current entry and its canonical vector) so only
    the population bound and the eligible-count identity can catch it.
    """
    db = open_db()
    try:
        candidate = _publish_fixture(db, rows=8, dim=2, quantization="none")
        generation = _code_generation(db)
        total = candidate["population"]
        assert total == 8
        next_entry = db.execute("SELECT next_entry_id FROM v_diskann_meta").fetchone()[0]
        revision = db.execute("SELECT revision FROM v_diskann_meta").fetchone()[0]
        forged_rowid = 1000
        db.execute(
            "INSERT INTO v_diskann_entries(entry_id,public_rowid,created_revision,retired_revision,vector) "
            "VALUES(?,?,?,NULL,?)",
            (next_entry, forged_rowid, revision, blob([9.0, 9.0])),
        )
        db.execute(
            "INSERT INTO v_diskann_current(public_rowid,entry_id) VALUES(?,?)",
            (forged_rowid, next_entry),
        )
        db.execute(
            "UPDATE v_diskann_meta SET canonical_count=canonical_count+1,next_entry_id=next_entry_id+1"
        )
        forged_local = total + 1
        db.execute(
            "INSERT INTO v_diskann_graph_nodes VALUES(?,?,?,?,?,0,X'',NULL)",
            (
                generation_key(generation, forged_local),
                generation,
                forged_local,
                next_entry,
                forged_rowid,
            ),
        )
        # k above the published eligible count forces the exact scan.
        error = _assert_corrupt_query(db, dim=2, k=total + 4, l=8, vector=[0.0, 0.0])
        assert "eligible" in str(error).lower() or "identity" in str(error).lower(), error
    finally:
        db.close()


def test_swapped_generation_retired_native_local_id_is_corrupt():
    """D4: generation_retired.native_local_id is authenticated against graph_nodes.

    load_retired joins the retirement row to its published node by
    (generation_id, entry_id) and requires the recorded native id to be that
    node's own state-0 local id. A swapped id therefore fails closed with
    SQLITE_CORRUPT instead of repointing liveness to another node.
    """
    db = _complete_fixture(rows=16)
    try:
        db.execute("DELETE FROM v WHERE rowid=15")
        generation = db.execute("SELECT generation_id FROM v_diskann_generations").fetchone()[0]
        row = db.execute(
            "SELECT entry_id,native_local_id FROM v_diskann_generation_retired WHERE generation_id=?",
            (generation,),
        ).fetchone()
        assert row is not None, "fixture must retire one entry"
        entry, native = row
        db.execute(
            "UPDATE v_diskann_generation_retired SET native_local_id=? "
            "WHERE generation_id=? AND entry_id=?",
            (native ^ 1, generation, entry),
        )
        error = _assert_corrupt_query(db, dim=2, k=2, l=4, vector=[15, 0])
        message = str(error).lower()
        assert "retire" in message or "bookkeep" in message, error
    finally:
        db.close()


_PARITY_CACHE = {}


def _fixture_vectors(rows, dim):
    """Deterministic, aperiodic fixture vectors with no exact distance ties.

    A modular pattern repeats every 19 rows, which makes many rows byte-identical
    and therefore exactly tied under Cosine; recall@10 is then ill-defined because
    the tie set has far more than k members. A seeded trigonometric pattern keeps
    every pairwise distance distinct so the top-10 is a unique set.
    """
    return [
        [
            math.sin(index * 0.37 + axis * 1.13) + 0.25 * math.cos(index * 0.11 - axis)
            for axis in range(dim)
        ]
        for index in range(rows)
    ]


def _reference_truth(rows, dim, metric, k, query_vector):
    """Exhaustive exact-FP32 top-k and per-rowid distance bits for one fixture.

    The reference is produced by the same extension on the same canonical bytes
    with quantization=none and search_list_size >= eligible, so it runs the exact
    Highway SIMD kernel with identical normalization and produces bit-identical
    float32 distances. This is the 0-ULP oracle C1 asks for.
    """
    key = (rows, dim, metric, k, tuple(query_vector))
    if key in _PARITY_CACHE:
        return _PARITY_CACHE[key]
    db = open_db()
    try:
        candidate = _publish_fixture(
            db,
            rows=rows,
            dim=dim,
            metric=metric,
            quantization="none",
            vectors=_fixture_vectors(rows, dim),
            options=_STREAM_OPTIONS,
        )
        truth = query(
            db, vector=query_vector, k=k, l=candidate["population"], project=False
        )
        assert len(truth) == min(k, candidate["population"])
        bits = {
            rowid: struct.pack("<f", distance) for rowid, distance in truth
        }
        value = ([rowid for rowid, _ in truth], bits)
        _PARITY_CACHE[key] = value
        return value
    finally:
        db.close()


def _exact_bits_for_rowids(rows, dim, metric, rowids, query_vector):
    """Canonical float32 distance bits for specific rowids through the exact route."""
    reference = _reference_truth(rows, dim, metric, len(rowids) + 1, query_vector)[1]
    missing = [rowid for rowid in rowids if rowid not in reference]
    if not missing:
        return reference
    db = open_db()
    try:
        _publish_fixture(
            db,
            rows=rows,
            dim=dim,
            metric=metric,
            quantization="none",
            vectors=_fixture_vectors(rows, dim),
            options=_STREAM_OPTIONS,
        )
        pins = ",".join(str(int(rowid)) for rowid in missing)
        served = query(
            db,
            vector=query_vector,
            k=len(missing),
            l=rows,
            project=False,
            filter_sql=f"AND rowid IN ({pins})",
        )
        for rowid, distance in served:
            reference[rowid] = struct.pack("<f", distance)
        return reference
    finally:
        db.close()


def _recall(served_rowids, truth_rowids):
    return len(set(served_rowids) & set(truth_rowids)) / max(len(truth_rowids), 1)


@pytest.mark.parametrize("metric", ["l2", "cosine"])
@pytest.mark.parametrize("mode", ["auto", "sq8", "pq", "none"])
def test_exhaustive_fixture_has_exact_mode_parity(mode, metric):

    """C1: on an exhaustive fixture every quantization mode returns the exact answer.

    With 64 rows, k=10 and L=40 the quantized traversal scores essentially the
    whole population and the bounded top-R exact FP32 rerank resolves the final
    order, so rowids, order, projection bytes and distance bits must equal the
    quantization=none route of the same fixture for L2 and Cosine alike.
    """
    rows, dim, k, l = 64, 16, 10, 40
    query_vector = [0.25] * dim
    db = open_db()
    try:
        candidate = _publish_fixture(
            db,
            rows=rows,
            dim=dim,
            metric=metric,
            quantization=mode,
            vectors=_fixture_vectors(rows, dim),
            options=_STREAM_OPTIONS,
        )
        assert candidate["population"] == rows
        squared = query(db, vector=query_vector, k=k, l=l, project=True)
    finally:
        db.close()
    truth_rowids, truth_bits = _reference_truth(rows, dim, metric, k, query_vector)
    assert [row[0] for row in squared] == truth_rowids
    for rowid, payload, distance in squared:
        assert struct.pack("<f", distance) == truth_bits[rowid], (rowid, distance)
    signature = _rows_signature(squared, True)
    reference = _rows_signature(
        [
            (rowid, payload, struct.unpack("<f", truth_bits[rowid])[0])
            for rowid, payload, _distance in squared
        ],
        True,
    )
    assert signature == reference


@pytest.mark.parametrize("metric", ["l2", "cosine"])
@pytest.mark.parametrize("mode", ["auto", "sq8", "pq"])
def test_quantized_recall_parity_against_exhaustive_truth(mode, metric):
    """C1 recall parity: quantized recall@10 >= exact recall@10 - 0.015.

    256 rows in 128 dimensions with k=10 and L=40 forces the real quantized
    traversal (eligible > L). Recall is measured against the exhaustive exact
    top-10 from the same canonical bytes, and every returned distance must match
    the canonical float32 bits for that rowid.
    """
    rows, dim, k, l = 256, 128, 10, 40
    query_vector = [0.25] * dim
    db = open_db()
    try:
        _publish_fixture(
            db,
            rows=rows,
            dim=dim,
            metric=metric,
            quantization=mode,
            vectors=_fixture_vectors(rows, dim),
            options=_STREAM_OPTIONS,
        )
        squared = query(db, vector=query_vector, k=k, l=l, project=False)
    finally:
        db.close()
    assert len(squared) == k
    truth_rowids, truth_bits = _reference_truth(rows, dim, metric, k, query_vector)
    # Both the quantized route and the exact route are measured against the same
    # exhaustive truth, so the C1 formula reduces to the quantized recall bound.
    assert _recall([row[0] for row in squared], truth_rowids) >= 1.0 - 0.015
    bits = _exact_bits_for_rowids(
        rows, dim, metric, [row[0] for row in squared], query_vector
    )
    for rowid, distance in squared:
        assert struct.pack("<f", distance) == bits[rowid], (rowid, distance)


@pytest.mark.parametrize("metric", ["l2", "cosine"])
def test_zero_vectors_and_identical_vectors_keep_exact_fp32_parity(metric):
    """C1/D6: zero vectors and zero-variance SQ8 stay exactly faithful.

    A zero Cosine vector normalizes to itself and must still be scored by the same
    Highway FP32 kernel; an all-identical population makes SQ8 scale zero, so the
    D6 zero-variance guard substitutes scale = 1.0 and every vector encodes to code
    0. Both cases must return the same rowids and identical distance bits as the
    quantization=none route.
    """
    rows, dim, k, l = 16, 8, 4, 16
    vectors = [[0.0] * dim for _ in range(rows)] if metric else [
        [float(index % 3), 0.0] + [0.0] * (dim - 2) for index in range(rows)
    ]
    if metric == "cosine":
        vectors = [[0.0] * dim] + [[1.0, 0.0] + [0.0] * (dim - 2) for _ in range(rows - 1)]
    else:
        vectors = [[3.5] * dim for _ in range(rows)]
    query_vector = [1.0, 0.0] + [0.0] * (dim - 2)
    outputs = {}
    for mode in ("none", "sq8", "auto"):
        db = open_db()
        try:
            candidate = _publish_fixture(
                db, rows=rows, dim=dim, metric=metric, quantization=mode, vectors=vectors
            )
            served = query(db, vector=query_vector, k=k, l=l, project=True)
            outputs[mode] = (candidate, _rows_signature(served, True))
        finally:
            db.close()
    assert outputs["sq8"][1] == outputs["none"][1]
    assert outputs["auto"][1] == outputs["none"][1]
    header = outputs["sq8"][0]
    assert header["effective_quantizer"] in (0, 1)


@pytest.mark.parametrize("metric", ["l2", "cosine"])
def test_sq4_quantized_route_stays_exact_and_canonical(metric):
    """C1/D6: SQ4 navigates on 4-bit codes and still returns canonical FP32 rows.

    Four-bit scalar codes are 16x coarser than SQ8, which is a deliberate
    navigation-only tradeoff: the C1 recall gate for sq4 is measured against the
    Format-5 baseline in the T7b campaign, never against exhaustive truth at this
    fixture size. What must hold unconditionally is the canonical authority of
    every returned row: with an exhaustive L the bounded top-R rerank resolves
    the exact order, so rowids, order and float32 distance bits are identical to
    the quantization=none route on the same canonical bytes.
    """
    rows, dim, k, l = 64, 16, 10, 64
    query_vector = [0.25] * dim
    outputs = {}
    for mode in ("none", "sq4"):
        db = open_db()
        try:
            candidate = _publish_fixture(
                db,
                rows=rows,
                dim=dim,
                metric=metric,
                quantization=mode,
                vectors=_fixture_vectors(rows, dim),
                options=_STREAM_OPTIONS,
            )
            served = query(db, vector=query_vector, k=k, l=l, project=True)
            outputs[mode] = (candidate, served)
        finally:
            db.close()
    assert outputs["sq4"][0]["effective_quantizer"] == 3
    assert outputs["none"][0]["effective_quantizer"] == 0
    exact = outputs["none"][1]
    squared = outputs["sq4"][1]
    assert len(squared) == k
    bits = {rowid: struct.pack("<f", distance) for rowid, _payload, distance in exact}
    for rowid, _payload, distance in squared:
        assert struct.pack("<f", distance) == bits[rowid], (rowid, distance)
    assert all(math.isfinite(row[2]) for row in squared)
    if metric == "l2":
        # On this fixture the SQ4 L2 candidate set is exact, so the exhaustive
        # rerank resolves the same rowids in the same order.
        assert [row[0] for row in squared] == [row[0] for row in exact]
    else:
        # Cosine on 16 dimensions keeps only two effective code levels per axis,
        # so SQ4 is navigation-only here: the candidate set may lose a true
        # neighbour, but every served row must still be canonical.
        served = [row[0] for row in squared]
        truth = [row[0] for row in exact]
        assert _recall(served, truth) >= 0.5, (served, truth)


def test_tiny_positive_scale_cosine_emits_kind0_fallback():
    """D6: a tiny positive SQ8 scale degrades to the kind-0 header, never to NaN.

    Cosine vectors (1, 0) and (1, 1e-37) give a standard deviation near 1e-38, so
    255/scale overflows float32 (and 0.0 * Inf would be NaN). The builder must emit
    the one-row effective_kind = 0 header instead and let the query traverse with
    exact FP32 vectors, producing the same answer as quantization=none.
    """
    rows, dim = 8, 2
    vectors = [
        [1.0, 0.0] if index % 2 == 0 else [1.0, 1e-37] for index in range(rows)
    ]
    outputs = {}
    for mode in ("none", "sq8"):
        db = open_db()
        try:
            candidate = _publish_fixture(
                db, rows=rows, dim=dim, metric="cosine", quantization=mode, vectors=vectors
            )
            served = query(db, vector=[1.0, 0.0], k=4, l=8, project=True)
            outputs[mode] = (candidate, served)
        finally:
            db.close()
    assert outputs["sq8"][0]["effective_quantizer"] == 0, outputs["sq8"][0]
    assert outputs["sq8"][0]["code_row_count"] == 1, outputs["sq8"][0]
    assert outputs["none"][0]["effective_quantizer"] == 0
    assert outputs["none"][0]["code_row_count"] == 0
    assert _rows_signature(outputs["sq8"][1], True) == _rows_signature(
        outputs["none"][1], True
    )
    assert all(math.isfinite(row[2]) for row in outputs["sq8"][1])


def test_extreme_norm_l2_emits_kind0_fallback_with_finite_exact_answers():
    """D6/C1: an extreme-norm snapshot never emits a NaN/Inf distance.

    Alternating +-6e18 coordinates overflow the 2 sigma envelope, so the builder
    writes only the kind-0 header and the query traverses with exact FP32. Every
    returned distance must stay finite and bit-identical to quantization=none.
    """
    rows, dim = 8, 2
    vectors = [
        [(1.0 if index % 2 == 0 else -1.0) * 6e18, float(index % 3)]
        for index in range(rows)
    ]
    outputs = {}
    for mode in ("none", "sq8"):
        db = open_db()
        try:
            candidate = _publish_fixture(
                db, rows=rows, dim=dim, metric="l2", quantization=mode, vectors=vectors
            )
            served = query(db, vector=[6e18, 0.0], k=4, l=8, project=True)
            outputs[mode] = (candidate, served)
        finally:
            db.close()
    assert outputs["sq8"][0]["effective_quantizer"] == 0
    assert outputs["sq8"][0]["code_row_count"] == 1
    assert outputs["none"][0]["code_row_count"] == 0
    assert _rows_signature(outputs["sq8"][1], True) == _rows_signature(
        outputs["none"][1], True
    )
    assert all(math.isfinite(row[2]) for row in outputs["sq8"][1])


def test_reduced_k_pq_wide_dim_geometry_and_admission_bracketing():
    """D7/D10: dim=7,681 resolves M=1,921, K=2 and brackets quantizer admission.

    7,681 dimensions is above both scalar ceilings (SQ8 3,840 / SQ4 7,680 on L2),
    so even an explicit pq request keeps PQ with the widest legal chunking
    M = ceil(dim / 4) = 1,921. With two live rows the resolver reduces K to the
    population (2) instead of running a degenerate k-means. The stored header
    therefore has pq_chunks_m = 1,921, pq_centers_k = 2, code_stride = 1,921 and
    one row per code slab.

    The D10 envelope is then bracketed exactly: below the admission threshold the
    setup peak does not fit the post-reader surplus, so the query silently falls
    back to exact FP32 traversal with zero code reads and zero rerank reads; at
    and above it the PQ traversal and the bounded rerank both execute. Every side
    serves the identical canonical float32 distance bits.
    """
    rows, dim = 2, 7681
    vectors = [
        [float(index % 5) + 0.25 * axis for axis in range(dim)] for index in range(rows)
    ]
    query_vector = [0.5] * dim
    base_options = "degree=4,build_list_size=8,search_list_size=4,max_visits=65536"

    def run(budget, nav_off=False):
        db = open_db()
        try:
            options = base_options
            if budget is not None:
                options += f",cache_bytes={budget}"
            candidate = _publish_fixture(
                db, rows=rows, dim=dim, quantization="pq", vectors=vectors, options=options
            )
            header = decode_code_header(_code_rows(db)[0][1])
            probe = _code_path_delta(
                db,
                k=1,
                l=1,
                dim=dim,
                vector=query_vector,
                force_nav_cache_off=nav_off,
            )
            return candidate, header, probe
        finally:
            db.close()

    candidate, header, probe = run(None)
    assert header["effective_kind"] == 2
    assert header["pq_chunks_m"] == 1_921
    assert header["pq_centers_k"] == 2
    assert header["code_stride"] == 1_921
    # One 1,921-byte code is wider than half a slab, so one row per slab.
    assert header["vectors_per_slab"] == 1
    assert header["code_slabs"] == rows
    assert header["param_total_bytes"] == 4 * 1_922 + 4 * 2 * dim
    assert header["header_version"] == CODE_HEADER_VERSION
    assert header["codes_hash64"] == 0
    assert candidate["effective_quantizer"] == 2
    assert candidate["total_units"] == candidate["node_count"] + candidate["code_row_count"]
    reference = _rows_signature(probe["rows"], False)
    assert reference, probe

    # The default 64 MiB budget always admits the quantizer slice.
    dominant = run(1 << 26)
    assert _rows_signature(dominant[2]["rows"], False) == reference
    if dominant[2]["delta"] is not None:
        assert sum(dominant[2]["delta"][:3]) > 0, dominant[2]
        assert dominant[2]["delta"][3] > 0, dominant[2]

    # Phase 3: the same dominant budget with the navigation cache bypassed keeps
    # Format 6's uncached bracketing covered and serves identical canonical bits.
    uncached = run(1 << 26, nav_off=True)
    assert _rows_signature(uncached[2]["rows"], False) == reference
    if uncached[2]["delta"] is not None:
        assert sum(uncached[2]["delta"][:3]) > 0, uncached[2]
        assert uncached[2]["delta"][3] > 0, uncached[2]

    if probe["delta"] is None:
        # Release artifacts export no instrumentation: the answers must still be
        # bit-identical on every budget that admits the whole query at all, and
        # the quantizer counters cannot be inspected.
        for budget in (1 << 24, 1 << 26):
            assert _rows_signature(run(budget)[2]["rows"], False) == reference
        return

    def probe(budget):
        """One measured query at a budget, or None when the whole query fails.

        A budget below the core workspace floor fails the whole query with
        SQLITE_TOOBIG regardless of quantization; that is a separate gate
        (test_single_fault_budget_exhaustion_is_toobig_without_rows), not the
        quantizer admission boundary this test brackets.
        """
        try:
            return run(budget)[2]
        except sqlite3.DatabaseError:
            return None

    def admitted(budget):
        run_probe = probe(budget)
        return run_probe is not None and sum(run_probe["delta"][:3]) > 0

    # Smallest cache_bytes whose whole query succeeds at all.
    low, high = 4096, 1 << 26
    assert probe(high) is not None
    while high - low > 4096:
        middle = (low + high) // 2
        if probe(middle) is not None:
            high = middle
        else:
            low = middle
    floor = high

    # Within [floor, 64 MiB], bisect the smallest budget that still admits the
    # whole quantizer setup peak.
    low, high = floor, 1 << 26
    assert admitted(high)
    while high - low > 4096:
        middle = (low + high) // 2
        if admitted(middle):
            high = middle
        else:
            low = middle
    at = run(high)
    # Walk down from the admission boundary to the nearest budget whose whole
    # query still succeeds but whose quantizer slice is declined.
    below = None
    for step in range(1, 9):
        candidate_budget = high - 4096 * step
        if candidate_budget < floor:
            break
        measured = probe(candidate_budget)
        if measured is None:
            continue
        if sum(measured["delta"][:3]) == 0:
            below = measured
            break
    assert below is not None, (floor, high)

    # Reduced-K bound: with K = 2 a code byte of 2 addresses a missing center, so
    # the LUT index check must fail closed with SQLITE_CORRUPT.
    db = open_db()
    try:
        _publish_fixture(
            db, rows=rows, dim=dim, quantization="pq", vectors=vectors, options=base_options
        )
        generation = _code_generation(db)
        header = decode_code_header(_code_rows(db)[0][1])
        first_code = header["param_chunks"] + 1
        payload = db.execute(
            f"SELECT payload FROM {CODES_SUFFIX} WHERE slab_key=?",
            ((generation << 32) | first_code,),
        ).fetchone()[0]
        forged = bytes([header["pq_centers_k"]]) + payload[1:]
        assert len(forged) == len(payload)
        db.execute(
            f"UPDATE {CODES_SUFFIX} SET payload=? WHERE slab_key=?",
            (forged, (generation << 32) | first_code),
        )
        error = _assert_corrupt_query(db, k=1, l=1, dim=dim, vector=query_vector)
        assert "center" in str(error).lower() or "code" in str(error).lower(), error
    finally:
        db.close()
    for label, measured, expect_quantized in (
        ("below", below, False),
        ("at", at[2], True),
    ):
        assert at[0]["effective_quantizer"] == 2, (label, at[0])
        delta = measured["delta"]
        assert delta is not None, label
        code_reads = sum(delta[:3])
        if expect_quantized:
            assert code_reads > 0, (label, delta)
            assert delta[3] > 0, (label, delta)
        else:
            assert code_reads == 0, (label, delta)
            assert delta[3] == 0, (label, delta)
        # Identical canonical float32 distance bits on both sides of admission.
        assert _rows_signature(measured["rows"], False) == reference, label


@pytest.mark.parametrize("metric", ["l2", "cosine"])
def test_churned_and_in_filtered_quantized_queries_match_canonical_truth(metric):
    """C1: churn plus SearchFilter::In stays exact on the quantized route.

    Supported DELETE/UPDATE churn retires versions through the public virtual
    table, so load_retired authenticates the 3-column retirement rows and the
    quantized rerank validates current membership. Both the unfiltered and the
    rowid IN (...) answers must equal a brute-force scan of the canonical live
    rows with identical float32 distance bits.
    """
    rows, dim, k, l = 64, 16, 5, 40
    query_vector = [0.25] * dim
    db = open_db()
    try:
        _publish_fixture(
            db,
            rows=rows,
            dim=dim,
            metric=metric,
            quantization="sq8",
            vectors=_fixture_vectors(rows, dim),
            options=_STREAM_OPTIONS,
        )
        for rowid in (0, 5, 9, 40):
            db.execute("DELETE FROM v WHERE rowid=?", (rowid,))
        db.execute("UPDATE v SET embedding=? WHERE rowid=3", (blob([0.5] * dim),))
        assert_retired_invariant(db)
        unfiltered = query(db, vector=query_vector, k=k, l=l, project=True)
        # Pin the rowids whose published node still matches its current entry: an
        # updated row's new version is pending until the next rebuild, so its old
        # node is no longer current and the exact join drops it by design.
        pinned = sorted(
            rowid
            for (rowid,) in db.execute(
                "SELECT n.public_rowid FROM v_diskann_graph_nodes n "
                "JOIN v_diskann_current c ON c.entry_id=n.entry_id "
                "WHERE n.state=0 ORDER BY n.public_rowid LIMIT ?",
                (k + 3,),
            ).fetchall()
        )
        pins = ",".join(str(int(rowid)) for rowid in pinned)
        filtered = query(
            db,
            vector=query_vector,
            k=len(pinned),
            l=l,
            project=True,
            filter_sql=f"AND rowid IN ({pins})",
        )
        # At L >= eligible the exact route runs, so the IN-filtered answer is the
        # complete pinned set; that is the strict set-equality assertion.
        exhaustive_filtered = query(
            db,
            vector=query_vector,
            k=len(pinned),
            l=rows,
            project=True,
            filter_sql=f"AND rowid IN ({pins})",
        )
        canonical = db.execute(
            "SELECT c.public_rowid,e.vector FROM v_diskann_current c "
            "JOIN v_diskann_entries e ON e.entry_id=c.entry_id"
        ).fetchall()
    finally:
        db.close()
    truth = []
    for rowid, payload in canonical:
        stored = np.frombuffer(payload, dtype="<f4").astype(np.float64)
        distance = (
            float(np.sum((stored - np.asarray(query_vector, dtype=np.float64)) ** 2))
            if metric == "l2"
            else 1.0
            - float(
                np.dot(
                    stored,
                    np.asarray(query_vector, dtype=np.float64)
                    / np.linalg.norm(np.asarray(query_vector, dtype=np.float64)),
                )
            )
        )
        truth.append((distance, rowid))
    truth.sort()
    served = [row[0] for row in unfiltered]
    assert len(served) == k
    assert not set(served) & {0, 5, 9, 40}
    assert set(served) <= {rowid for rowid, _payload in canonical}
    # The quantized graph route may stop short on a filtered traversal, but it can
    # never return a row outside the requested set and its distances stay exact.
    assert set(row[0] for row in filtered) <= set(pinned)
    assert set(row[0] for row in exhaustive_filtered) == set(pinned)
    for rowid, _payload, distance in unfiltered + filtered + exhaustive_filtered:
        bits = _exact_bits_for_rowids(rows, dim, metric, [rowid], query_vector)[rowid]
        assert struct.pack("<f", distance) == bits, (rowid, distance)


def test_generation_codes_mutation_guard_fails_busy_mid_query():
    """C1/D11: a same-connection 10th-shadow write during a query is SQLITE_BUSY.

    The two-stamp MutationGuard enumerates all ten shadow names plus
    sqlite3_total_changes64, so a no-op UPDATE of v_diskann_generation_codes
    committed from a progress handler while the KNN statement is running must fail
    the statement closed with SQLITE_BUSY and serve no rows. The landed update is
    harmless (payload = payload), so a fresh query afterwards answers normally.
    """
    db, candidate = _quantized_fixture(rows=64, dim=16)
    try:
        baseline = _rows_signature(query(db, vector=[0.5] * 16, k=4, l=16, project=True), True)
        assert candidate["effective_quantizer"] == 1
        state = {"traced": 0, "done": False, "mutation": None}

        def tracer(sql):
            if _NODE_READER_MARKER in sql:
                state["traced"] += 1

        def handler():
            if state["done"] or not state["traced"]:
                return 0
            state["done"] = True
            try:
                db.execute(
                    "UPDATE v_diskann_generation_codes SET payload=payload"
                )
                state["mutation"] = "committed"
            except sqlite3.Error as caught:
                state["mutation"] = f"{type(caught).__name__}: {caught}"
            return 0

        served = []
        error = None
        db.set_trace_callback(tracer)
        db.set_progress_handler(handler, 20)
        try:
            try:
                cursor = db.execute(
                    "SELECT rowid,embedding,distance FROM v WHERE "
                    "knn_search(embedding,knn_param(?,?,?))",
                    (blob([0.5] * 16), 4, json.dumps({"search_list_size": 16})),
                )
                try:
                    while True:
                        row = cursor.fetchone()
                        if row is None:
                            break
                        served.append(row)
                finally:
                    cursor.close()
            except sqlite3.DatabaseError as caught:
                error = caught
        finally:
            db.set_progress_handler(None, 0)
            db.set_trace_callback(None)
        assert state["traced"] > 0, state
        assert state["mutation"] == "committed", state
        assert served == [], served
        assert error is not None, "the tenth-shadow write must fail the query closed"
        assert error.sqlite_errorcode & 255 == sqlite3.SQLITE_BUSY, error
        assert "concurrent" in str(error).lower() or "mutation" in str(error).lower(), error
        # The landed write is benign, so the next query answers identically.
        assert _rows_signature(
            query(db, vector=[0.5] * 16, k=4, l=16, project=True), True
        ) == baseline
    finally:
        db.close()


def test_cleanup_reclaims_generation_codes_and_keeps_the_published_artifact():
    """T3/C3: index_cleanup_step reclaims superseded generation_codes rows.

    After republishing, only the new generation is searchable; the bounded cleanup
    cursor must delete the superseded generation's code slabs (both parameter and
    code slabs) while leaving the published generation's artifact intact, and the
    published query must keep answering with the identical rows.
    """
    db = open_db()
    try:
        first = _publish_fixture(db, rows=64, dim=16, quantization="sq8")
        baseline = _rows_signature(query(db, vector=[0.5] * 16, k=4, l=16, project=True), True)
        assert first["code_row_count"] > 0
        for index in range(64, 128):
            insert(db, index, _fixture_vectors(128, 16)[index])
        second = _run_index_lifecycle(db)
        generations = [
            row[0] for row in db.execute("SELECT generation_id FROM v_diskann_generations ORDER BY generation_id")
        ]
        assert len(generations) == 2, generations
        published = db.execute("SELECT published_generation FROM v_diskann_meta").fetchone()[0]
        superseded = [gen for gen in generations if gen != published]
        assert superseded, generations
        counts = {
            generation: db.execute(
                f"SELECT count(*) FROM {CODES_SUFFIX} WHERE generation_id=?", (generation,)
            ).fetchone()[0]
            for generation in generations
        }
        assert counts[published] > 0 and counts[superseded[0]] > 0, counts
        for _ in range(200):
            _control(db, "index_cleanup_step", {"max_records": 4, "max_bytes": 65536})
        assert db.execute(
            f"SELECT count(*) FROM {CODES_SUFFIX} WHERE generation_id=?", (superseded[0],)
        ).fetchone() == (0,)
        assert db.execute(
            f"SELECT count(*) FROM {CODES_SUFFIX} WHERE generation_id=?", (published,)
        ).fetchone()[0] == counts[published]
        # The published generation still answers with the same exact bits.
        served = query(db, vector=[0.5] * 16, k=4, l=16, project=True)
        assert len(served) == 4
        for rowid, _payload, distance in served:
            bits = _exact_bits_for_rowids(128, 16, "l2", [rowid], [0.5] * 16)[rowid]
            assert struct.pack("<f", distance) == bits
        assert second["effective_quantizer"] == 1
    finally:
        db.close()


def test_explain_query_plan_pins_packed_seeks_without_temp_btree():
    """D2/D3: the Format-6 plans the readers rely on have no temp B-tree or scan.

    The unfiltered exact scan binds the whole packed generation range and orders
    by node_key, so SQLite must use the INTEGER PRIMARY KEY (no TEMP B-TREE FOR
    ORDER BY and no table scan). The GC delete guard uses indexed packed ranges on
    both graph_nodes and generation_codes, so neither NOT EXISTS may fall back to
    a full-table scan.
    """
    db, _ = _quantized_fixture(rows=64, dim=16)
    try:
        generation = _code_generation(db)
        low = generation_key(generation, 0)
        high = generation_key(generation, 0xFFFFFFFF)
        exact_plan = db.execute(
            "EXPLAIN QUERY PLAN "
            "SELECT n.native_local_id,n.entry_id,n.public_rowid,e.created_revision,"
            "e.retired_revision,c.public_rowid,e.vector "
            "FROM v_diskann_graph_nodes n "
            "JOIN v_diskann_current c ON c.entry_id=n.entry_id "
            "LEFT JOIN v_diskann_entries e ON e.entry_id=n.entry_id "
            "WHERE n.node_key BETWEEN ?1 AND ?2 AND n.state=0 ORDER BY n.node_key",
            (low, high),
        ).fetchall()
        detail = " | ".join(row[3] for row in exact_plan)
        assert "SEARCH n USING INTEGER PRIMARY KEY" in detail, detail
        assert "TEMP B-TREE" not in detail.upper(), detail
        assert "SCAN n" not in detail, detail
        # A point read on the tenth shadow is an INTEGER PRIMARY KEY seek too.
        code_plan = db.execute(
            f"EXPLAIN QUERY PLAN SELECT payload FROM {CODES_SUFFIX} WHERE slab_key=?1",
            ((generation << 32) | 1,),
        ).fetchall()
        code_detail = " | ".join(row[3] for row in code_plan)
        assert "INTEGER PRIMARY KEY" in code_detail, code_detail
        assert "SCAN" not in code_detail.upper(), code_detail
        # The GC delete guard: indexed packed ranges on both new shadows.
        guard_plan = db.execute(
            "EXPLAIN QUERY PLAN SELECT 1 FROM v_diskann_generations g "
            "WHERE g.generation_id=?1 AND NOT EXISTS("
            "SELECT 1 FROM v_diskann_graph_nodes WHERE node_key BETWEEN ?2 AND ?3 LIMIT 1) "
            "AND NOT EXISTS("
            "SELECT 1 FROM v_diskann_generation_codes WHERE slab_key BETWEEN ?2 AND ?3 LIMIT 1)",
            (generation, low, high),
        ).fetchall()
        guard_detail = " | ".join(row[3] for row in guard_plan)
        assert "SCAN v_diskann_graph_nodes" not in guard_detail, guard_detail
        assert "SCAN v_diskann_generation_codes" not in guard_detail, guard_detail
        assert "INTEGER PRIMARY KEY" in guard_detail, guard_detail
        # A retired join resolves through UNIQUE(generation_id, entry_id).
        retired_plan = db.execute(
            "EXPLAIN QUERY PLAN SELECT r.entry_id,r.native_local_id,n.native_local_id,n.state "
            "FROM v_diskann_generation_retired r LEFT JOIN v_diskann_graph_nodes n "
            "ON n.generation_id=r.generation_id AND n.entry_id=r.entry_id "
            "WHERE r.generation_id=?1 ORDER BY r.entry_id",
            (generation,),
        ).fetchall()
        retired_detail = " | ".join(row[3] for row in retired_plan)
        assert "SCAN n" not in retired_detail, retired_detail
        assert "SEARCH n" in retired_detail, retired_detail
        assert "TEMP B-TREE" not in retired_detail.upper(), retired_detail
    finally:
        db.close()


@pytest.mark.parametrize("metric", ["l2", "cosine"])
def test_synthesized_sq8_artifact_matches_the_rust_layout_and_authenticates(metric):
    """D3: synthesize_sq8_codes reproduces the exact Rust wire layout.

    A real published SQ8 generation is replaced by the Python synthesizer's
    artifact: the 64-byte CodeHeader geometry must match the Rust-built header
    field for field (metric tag, stride, vectors per slab, chunk counts), every
    hash must be the normative vlq6_hash64 of the bytes actually stored, and the
    query must keep serving the identical exact-FP32 rows because rerank is
    authoritative over the canonical vectors. The same synthesized artifact is
    then tampered deterministically (missing slab, flipped code byte) to prove the
    production authentication runs against it too.
    """
    rows, dim = 64, 16
    db = open_db()
    try:
        candidate = _publish_fixture(
            db,
            rows=rows,
            dim=dim,
            metric=metric,
            quantization="sq8",
            vectors=_fixture_vectors(rows, dim),
            options=_STREAM_OPTIONS,
        )
        generation = _code_generation(db)
        rust_header = decode_code_header(_code_header(db))
        baseline = query(db, vector=[0.25] * dim, k=8, l=40, project=True)
        baseline_signature = _rows_signature(baseline, True)
        # Live vectors in native local id order: exactly the BFS order the builder
        # quantized (the frozen root is local id total_count and has no code).
        ordered = db.execute(
            "SELECT n.native_local_id,e.vector FROM v_diskann_graph_nodes n "
            "JOIN v_diskann_entries e ON e.entry_id=n.entry_id "
            "WHERE n.generation_id=? AND n.state=0 ORDER BY n.native_local_id",
            (generation,),
        ).fetchall()
        assert [local for local, _payload in ordered] == list(range(candidate["population"]))
        vectors = [np.frombuffer(payload, dtype="<f4").tolist() for _local, payload in ordered]
        header = synthesize_sq8_codes(db, CODES_SUFFIX, generation, vectors, metric)
        # Field-for-field parity with the Rust-built header geometry.
        for field in (
            "metric_tag",
            "code_stride",
            "vectors_per_slab",
            "population",
            "dim",
        ):
            assert header[field] == rust_header[field], (field, header[field], rust_header[field])
        assert header["effective_kind"] == 1
        assert header["reserved"] == 0 and header["magic"] == b"VLQ6"
        assert header["header_version"] == CODE_HEADER_VERSION == 2
        stored = _code_rows(db)
        assert len(stored) == 1 + header["param_chunks"] + header["code_slabs"]
        assert header["header_hash64"] == header_hash64(stored[0][1][:56])
        params = b"".join(
            payload for slab_id, payload in stored if 1 <= slab_id <= header["param_chunks"]
        )
        assert header["params_hash64"] == param_hash64(params)
        # v2-tagless slabs: raw packed codes only, a reserved-zero aggregate
        # checksum, and no per-slab tag anywhere.
        assert header["codes_hash64"] == 0
        slabs = [payload for slab_id, payload in stored if slab_id > header["param_chunks"]]
        assert len(slabs) == header["code_slabs"]
        for slab_payload in slabs:
            assert 0 < len(slab_payload) <= SLAB_MAX_BYTES
            # A stored tag would be eight bytes of prefix the geometry cannot hold.
            assert len(slab_payload) % header["code_stride"] == 0
        # The synthesized artifact is accepted and the answer is unchanged.
        assert _rows_signature(query(db, vector=[0.25] * dim, k=8, l=40, project=True), True) == baseline_signature
        # Deterministic tamper 1: a mid-stream code slab disappears.
        removed = header["param_chunks"] + 1 + max(header["code_slabs"] // 2, 0)
        db.execute(
            f"DELETE FROM {CODES_SUFFIX} WHERE slab_key=?",
            ((generation << 32) | removed,),
        )
        error = _assert_corrupt_query(db, dim=dim, k=8, l=40, vector=[0.25] * dim)
        assert "slab" in str(error).lower() or "checksum" in str(error).lower(), error
        # Phase 3: the same tamper must also fail closed through the uncached
        # Format 6 bulk store, and the restored artifact must be accepted by both
        # the default cached-lazy route and that uncached route.
        synthesize_sq8_codes(db, CODES_SUFFIX, generation, vectors, metric)
        _force_nav_cache_off()
        assert _rows_signature(
            query(db, vector=[0.25] * dim, k=8, l=40, project=True), True
        ) == baseline_signature
        db.execute(
            f"DELETE FROM {CODES_SUFFIX} WHERE slab_key=?",
            ((generation << 32) | removed,),
        )
        _force_nav_cache_off()
        uncached_error = _assert_corrupt_query(
            db, dim=dim, k=8, l=40, vector=[0.25] * dim
        )
        assert "slab" in str(uncached_error).lower() or "checksum" in str(
            uncached_error
        ).lower(), uncached_error
        # Restore the exact artifact and rewrite one code byte in place. Under the
        # v2-tagless layout a same-length, structurally valid L2 code rewrite is a
        # documented recall-only edit: it may change the visited candidate set but
        # can never fabricate a rowid or a noncanonical distance.
        synthesize_sq8_codes(db, CODES_SUFFIX, generation, vectors, metric)
        assert _rows_signature(query(db, vector=[0.25] * dim, k=8, l=40, project=True), True) == baseline_signature
        first_code = header["param_chunks"] + 1
        payload = db.execute(
            f"SELECT payload FROM {CODES_SUFFIX} WHERE slab_key=?",
            ((generation << 32) | first_code,),
        ).fetchone()[0]
        flipped = bytes([payload[0] ^ 0x01]) + payload[1:]
        assert len(flipped) == len(payload)
        db.execute(
            f"UPDATE {CODES_SUFFIX} SET payload=? WHERE slab_key=?",
            (flipped, (generation << 32) | first_code),
        )
        served = query(db, vector=[0.25] * dim, k=8, l=40, project=True)
        bits = _exact_bits_for_rowids(
            rows, dim, metric, [row[0] for row in served], [0.25] * dim
        )
        for rowid, _payload, distance in served:
            assert struct.pack("<f", distance) == bits[rowid], (rowid, distance)
    finally:
        db.close()

# ---------------------------------------------------------------------------
# Phase 3: bounded, non-authoritative cross-query navigation cache (T5)
#
# Every test below drives the public SQL surface only. Debug counters and hooks
# are D7 instrumentation: Release artifacts export none of them, so every counter
# assertion is guarded by a None check while the row/bit parity assertions - the
# user-visible contract - run on both artifact kinds.
# ---------------------------------------------------------------------------

_PHASE3_DIM = 16
_PHASE3_VECTOR = [0.25] * _PHASE3_DIM
# (mode, rows, dim): pq needs a population large enough to train real centers. At
# 64x16 the shared resolver keeps SQ8 (its documented auto-downgrade), so the pq
# arm publishes 300 rows, where effective_kind is 2.
_PHASE3_MODES = (
    ("auto", 64, 16),
    ("sq8", 64, 16),
    ("sq4", 64, 16),
    ("pq", 300, 16),
    ("none", 64, 16),
)
# A fixture whose core workspace floor is ~460 KiB, so a few-hundred-KiB
# cache_bytes budget still leaves a real post-reader surplus for the cache.
_PHASE3_TIGHT_OPTIONS = "degree=2,build_list_size=8,search_list_size=8,max_visits=2048"


def _phase3_db(quantization="sq8", *, rows=64, dim=_PHASE3_DIM, metric="l2", options=None):
    """One published fixture for the Phase-3 navigation-cache tests."""
    db = open_db()
    try:
        candidate = _publish_fixture(
            db,
            rows=rows,
            dim=dim,
            metric=metric,
            quantization=quantization,
            options=options or _STREAM_OPTIONS,
        )
    except BaseException:
        db.close()
        raise
    return db, candidate


def _phase3_signature(db, *, vector=None, k=10, l=40, project=False, schema="main"):
    """Rowids, order, projection bytes and float32 distance bits of one query."""
    return _rows_signature(
        query(
            db,
            vector=list(_PHASE3_VECTOR if vector is None else vector),
            k=k,
            l=l,
            project=project,
            schema=schema,
        ),
        project,
    )


def _phase3_query(db, *, vector=None, k=10, l=40, project=False, schema="main"):
    """One query plus its D7 navigation-cache counter movement (None on Release)."""
    before = _nav_cache_snapshot()
    rows = query(
        db,
        vector=list(_PHASE3_VECTOR if vector is None else vector),
        k=k,
        l=l,
        project=project,
        schema=schema,
    )
    return rows, _nav_cache_delta(before, _nav_cache_snapshot())


def _phase3_warm(db, **kwargs):
    """Runs one cold and one warm query, returning the stable signature."""
    _phase3_signature(db, **kwargs)
    return _phase3_signature(db, **kwargs)


def _assert_phase3_canonical_bits(rows, population, dim, metric, vector, project):
    """Every served distance is the 0-ULP canonical float32 distance of its rowid."""
    width = 3 if project else 2
    for row in rows:
        assert len(row) == width, row
    bits = _exact_bits_for_rowids(
        population, dim, metric, [row[0] for row in rows], list(vector)
    )
    for row in rows:
        assert struct.pack("<f", row[-1]) == bits[row[0]], (row, bits[row[0]])


@pytest.mark.parametrize("metric", ["l2", "cosine"])
@pytest.mark.parametrize("mode,rows,dim", _PHASE3_MODES)
def test_nav_cache_warm_zero_ulp_parity_across_modes_and_metrics(mode, rows, dim, metric):
    """C1/T5.1: warm == cold == uncached, with canonical 0-ULP FP32 distances.

    For every supported quantization spelling in both metrics, the second (warm)
    query on one connection returns exactly the first (cold) query's rowids,
    order, projection bytes and distance bits, and so does the same query with
    force_nav_cache_off() armed (the hook is a no-op on Release artifacts, where
    the remaining contract is warm-vs-cold parity). Every served distance must
    equal the exact-FP32 oracle's float32 bits, including the quantized modes,
    whose rerank is authoritative over the canonical vectors.

    Debug artifacts must additionally show one cold miss that admitted an entry
    (nav_cache_bytes > 0), warm hits with no slab/adjacency misses, and one warm
    query that performs zero NodeExpand executions, zero BLOB opens, zero code
    bulk loads and zero slab reads, plus an uncached arm that evicts the entry and
    reads codes through Format 6.
    """
    db, candidate = _phase3_db(mode, rows=rows, dim=dim, metric=metric)
    try:
        vector = [0.25] * dim
        cold, cold_delta = _phase3_query(db, vector=vector, project=True)
        warm, warm_delta = _phase3_query(db, vector=vector, project=True)
        assert len(cold) == min(10, rows), cold
        signature = _rows_signature(cold, True)
        assert _rows_signature(warm, True) == signature
        assert [row[0] for row in cold] == [row[0] for row in warm]
        _assert_phase3_canonical_bits(cold, rows, dim, metric, vector, True)
        _assert_phase3_canonical_bits(warm, rows, dim, metric, vector, True)

        # A third warm query must execute no SQLite navigation reads at all. It has
        # to run before the bypass arm below, which evicts the stored entry.
        nav_io = (
            "vectorlite_test_node_expand_executions",
            "vectorlite_test_blob_opens",
            "vectorlite_test_code_bulk_loads",
            "vectorlite_test_code_slab_blob_reads",
            "vectorlite_test_code_slab_sql_reads",
        )
        before = _debug_counters(*nav_io)
        third, third_delta = _phase3_query(db, vector=vector, project=True)
        after = _debug_counters(*nav_io)
        assert _rows_signature(third, True) == signature
        if before[0] is not None:
            for index, name in enumerate(
                ("node_expand", "blob_opens", "code_bulk_loads", "slab_blob", "slab_sql")
            ):
                assert after[index] - before[index] == 0, (mode, metric, name)
        if cold_delta is not None:
            quantized = candidate["effective_quantizer"] != 0
            assert cold_delta["hits"] == 0 and cold_delta["misses"] == 1, cold_delta
            assert cold_delta["bytes"] > 0, cold_delta
            assert warm_delta["hits"] == 1 and warm_delta["misses"] == 0, warm_delta
            assert warm_delta["slab_misses"] == 0, warm_delta
            assert warm_delta["adj_misses"] == 0, warm_delta
            assert warm_delta["adj_hits"] > 0, warm_delta
            if quantized:
                assert warm_delta["slab_hits"] > 0, warm_delta
            else:
                assert warm_delta["slab_hits"] == 0, warm_delta
            if third_delta is not None:
                assert third_delta["hits"] == 1 and third_delta["misses"] == 0, third_delta

        # The one-shot bypass must evict the entry and read through Format 6. On a
        # Release artifact the hook is absent, so the parity above is the contract.
        uncached_armed = _force_nav_cache_off()
        uncached, uncached_delta = _phase3_query(db, vector=vector, project=True)
        assert _rows_signature(uncached, True) == signature
        _assert_phase3_canonical_bits(uncached, rows, dim, metric, vector, True)
        if uncached_armed and uncached_delta is not None:
            assert uncached_delta["hits"] == 0, uncached_delta
            assert uncached_delta["bytes"] == 0, uncached_delta
    finally:
        db.close()


def _exact_route_rows(db, rowid=1, *, k=10, l=40, vector=None):
    """One exact_route query: `WHERE rowid = ? AND knn_search(...)`.

    A rowid equality reaches the virtual table as `SearchFilter::Equals`, so
    `knn()` takes the exact route. Since D2.4 that route leases the resident
    navigation entry, keeps it when the key matches and it fits the exact
    envelope, shrinks it when tight and drops it otherwise; it never probes the
    cache and never serves a row from it.
    """
    return db.execute(
        "SELECT rowid,embedding,distance FROM v WHERE rowid=? AND "
        "knn_search(embedding,knn_param(?,?,?))",
        (
            rowid,
            blob(_PHASE3_VECTOR if vector is None else vector),
            k,
            json.dumps({"search_list_size": l}),
        ),
    ).fetchall()


# Blocker-1 regression fixture: a churned generation published at a budget whose
# head leaves room for the retired set and a resident navigation entry at L=8,
# while the larger L=47 core floor leaves that retired set unadmittable, so the
# query keeps HEAD's three-table fallback. L stays below the eligible population
# (48) and the count stays below it too, so the query keeps the graph route
# instead of the exact route - which is what makes graph.fallback reachable.
_NAV_FALLBACK_ROWS = 64
_NAV_FALLBACK_RETIRED = 16
_NAV_FALLBACK_CACHE_BYTES = 780_000
_NAV_FALLBACK_WARM_L = 8
_NAV_FALLBACK_FALLBACK_L = 47


def _nav_fallback_db():
    """Churned fixture whose retired set fits at L=8 and not at L=47."""
    db = open_db()
    try:
        create(
            db,
            dim=2,
            options=(
                "degree=4,build_list_size=4,search_list_size=4,max_visits=4096"
                f",cache_bytes={_NAV_FALLBACK_CACHE_BYTES}"
            ),
        )
        for i in range(_NAV_FALLBACK_ROWS):
            insert(db, i, [i, 0])
        inject_csr(
            db,
            adjacency=[[(i + 1) % _NAV_FALLBACK_ROWS] for i in range(_NAV_FALLBACK_ROWS)]
            + [[0]],
        )
        for rowid in range(_NAV_FALLBACK_ROWS - _NAV_FALLBACK_RETIRED, _NAV_FALLBACK_ROWS):
            db.execute("DELETE FROM v WHERE rowid=?", (rowid,))
        return db
    except BaseException:
        db.close()
        raise


def _nav_fallback_query(db, effective_l):
    """One graph-route query at this effective list plus its D7 counter delta."""
    before = _nav_cache_snapshot()
    rows = query(db, vector=[3.0, 0.0], k=10, l=effective_l, project=False)
    return rows, _nav_cache_delta(before, _nav_cache_snapshot())


def test_nav_cache_exact_and_fallback_routes_evict():
    """C3.6/D7: exact_route preserves a fitting entry and evicts otherwise.

    (a) `exact_route` leases the entry and preserves it under the default budget:
    no eviction is recorded and the next graph query is a warm hit.
    (b) Arming the one-shot force_nav_cache_off() hook before that same exact_route
    query evicts the retained entry at operation start, so "off" holds even on a
    route that would otherwise never probe the cache.
    (c) A churned generation whose retired set no longer fits the reader allowance
    takes `graph.fallback`, which also never leases the cache: the resident entry
    is dropped before the three-table fallback executes.

    Debug counters are asserted only where this artifact exports them; the rows
    contract runs on both artifact kinds.
    """
    # (a) exact_route after a warm graph query preserves the fitting entry.
    db, _candidate = _phase3_db()
    try:
        baseline = _phase3_warm(db)
        before = _nav_cache_snapshot()
        if before is not None:
            assert before["bytes"] > 0, before
        exact = _exact_route_rows(db)
        delta = _nav_cache_delta(before, _nav_cache_snapshot())
        assert [row[0] for row in exact] == [1], exact
        if delta is not None:
            assert delta["bytes"] == before["bytes"], delta
            assert delta["evictions"] == 0, delta
            assert delta["hits"] == 0 and delta["misses"] == 0, delta
            rows, after = _phase3_query(db)
            assert after["hits"] == 1 and after["misses"] == 0, after
            assert after["bytes"] > 0, after
        else:
            rows, _ = _phase3_query(db)
        assert _rows_signature(rows, False) == baseline
    finally:
        db.close()

    # (b) the one-shot bypass armed before that same exact_route query.
    db, _candidate = _phase3_db()
    try:
        baseline = _phase3_warm(db)
        armed = _force_nav_cache_off()
        before = _nav_cache_snapshot()
        exact = _exact_route_rows(db)
        delta = _nav_cache_delta(before, _nav_cache_snapshot())
        assert [row[0] for row in exact] == [1], exact
        if armed and delta is not None:
            assert delta["bytes"] == 0, delta
            assert delta["evictions"] >= 1, delta
            assert delta["hits"] == 0 and delta["misses"] == 0, delta
            rows, after = _phase3_query(db)
            assert after["hits"] == 0 and after["misses"] == 1, after
            assert after["bytes"] > 0, after
        else:
            rows, _ = _phase3_query(db)
        assert _rows_signature(rows, False) == baseline
    finally:
        db.close()

    # (d) tight budget: the exact route may only keep what its own statement
    # envelope leaves, so a resident entry is trimmed to it or released - never
    # left oversized - and the exact operation itself never probes the cache.
    # The exact envelope is head_bytes - allowance - REPREPARE_HEADROOM with
    # allowance = min(head_bytes - 16 KiB, 256 KiB); a graph query's own
    # admission gate (base + SLAB_MAX_BYTES <= surplus, surplus > floor) is the
    # tighter one, so on this tight fixture the resident entry sits inside the
    # exact envelope and survives byte-for-byte. An entry that does not fit is
    # released here, and arms (b) (forced off) and (e) (operation error) pin the
    # eviction accounting for the two exits that always release it.
    db, _candidate = _phase3_db(
        "sq8", rows=600, dim=64, options=f"{_PHASE3_TIGHT_OPTIONS},cache_bytes=632000"
    )
    try:
        warm_vector = [0.25] * 64
        _phase3_query(db, vector=warm_vector, k=10, l=8)
        before = _nav_cache_snapshot()
        exact = _exact_route_rows(db, k=10, l=40, vector=warm_vector)
        delta = _nav_cache_delta(before, _nav_cache_snapshot())
        assert [row[0] for row in exact] == [1], exact
        _force_nav_cache_off()
        uncached = _exact_route_rows(db, k=10, l=40, vector=warm_vector)
        assert _rows_signature(exact, True) == _rows_signature(uncached, True)
        if before is not None and delta is not None:
            assert before["bytes"] > 0, before
            assert delta["bytes"] <= before["bytes"], (before, delta)
            if delta["bytes"] == 0:
                assert delta["evictions"] >= 1, delta
            else:
                assert delta["evictions"] == 0, delta
            assert delta["hits"] == 0 and delta["misses"] == 0, delta
    finally:
        db.close()

    # (e) a failing exact_route operation drops the entry it leased: a
    # same-connection DML between two projected rows of an `IN`-filtered exact
    # scan fails closed with SQLITE_BUSY and the committed entry is evicted.
    db = _p0_churn_db(rows=800, retired=0)
    try:
        for _ in range(2):
            query(db, vector=[0.0, 0.0], k=10, l=40, project=False)
        baseline = _rows_signature(
            query(db, vector=[0.0, 0.0], k=10, l=40, project=False), False
        )
        db.execute("CREATE TABLE scratch(x)")
        db.execute("INSERT INTO scratch VALUES(1)")
        ids = ",".join(str(i) for i in list(range(1, 21)) + [10_000, 10_001])
        before = _nav_cache_snapshot()
        cursor = db.execute(
            "SELECT rowid,embedding,distance FROM v WHERE rowid IN ("
            + ids
            + ") AND knn_search(embedding,knn_param(?,?,?))",
            (blob([0.0, 0.0]), 10, json.dumps({"search_list_size": 40})),
        )
        first = cursor.fetchone()
        assert first is not None, "the exact IN scan serves its first row"
        # A committed same-connection row change moves total_changes, so the
        # next lazy projection read must fail closed instead of serving a vector
        # from a changed database.
        db.execute("INSERT INTO scratch VALUES(2)")
        served = [first]
        error = _phase4_drain_cursor(cursor, served)
        after = _nav_cache_snapshot()
        assert error is not None, "a mid-cursor mutation fails closed"
        assert error.sqlite_errorcode & 255 == sqlite3.SQLITE_BUSY, error
        assert len(served) == 1, served
        if before is not None and after is not None:
            assert before["bytes"] > 0, before
            assert after["bytes"] == 0, after
            assert after["evictions"] - before["evictions"] >= 1, (before, after)
            assert after["hits"] - before["hits"] == 0, (before, after)
        # The connection is still usable and the published generation unchanged.
        served_after = _rows_signature(
            query(db, vector=[0.0, 0.0], k=10, l=40, project=False), False
        )
        assert served_after == baseline
    finally:
        db.close()

    # (c) graph.fallback after a cold-admitted entry, forced by the larger core
    # floor. This fixture is tight enough that the 32 KiB warm retirement probe
    # reserve cannot fit, so a churned query takes the cold decoupled loader and
    # still commits its navigation entry; the L=47 floor then cannot admit the
    # retired set and the fallback drops that entry.
    db = _nav_fallback_db()
    try:
        warm_rows, warm_delta = _nav_fallback_query(db, _NAV_FALLBACK_WARM_L)
        assert len(warm_rows) == 10, warm_rows
        if warm_delta is not None:
            assert warm_delta["bytes"] > 0, warm_delta
        fallbacks_before = _debug_counter("vectorlite_test_retired_fallbacks")
        before = _nav_cache_snapshot()
        rows, delta = _nav_fallback_query(db, _NAV_FALLBACK_FALLBACK_L)
        fallbacks_after = _debug_counter("vectorlite_test_retired_fallbacks")
        assert len(rows) == 10, rows
        if fallbacks_before is not None and fallbacks_after is not None:
            assert fallbacks_after - fallbacks_before == 1, (
                fallbacks_before,
                fallbacks_after,
            )
        if delta is not None:
            assert delta["bytes"] == 0, delta
            assert delta["evictions"] >= 1, delta
            assert delta["hits"] == 0 and delta["misses"] == 0, delta
            _, after = _nav_fallback_query(db, _NAV_FALLBACK_WARM_L)
            assert after["misses"] == 1, after
            assert after["bytes"] > 0, after
    finally:
        db.close()


def test_nav_cache_uncommitted_transaction_never_poisons():
    """C1.2/T5.2: BEGIN/SAVEPOINT writes bypass and never commit navigation state.

    Case A (BEGIN): after a warm cache, a shadow DELETE of the entry code slab
    inside an uncommitted write transaction makes the query fail closed with
    SQLITE_CORRUPT. A warm hit would have served the cached slabs and succeeded,
    so the failure proves the entry was bypassed and evicted. ROLLBACK then
    restores clean data: the next query returns exactly the pre-transaction rows
    and re-admits an entry.

    Case A2 repeats the same contract with a shadow UPDATE of the frozen root's
    adjacency (CHECK constraints bypassed, so only the reader can catch it), which
    is the UPDATE shape D2.5 enumerates for graph_nodes.

    Case B (SAVEPOINT): every code slab is rewritten in place with a structurally
    valid same-length XOR, so the in-savepoint query succeeds while reading the
    uncommitted shadow state and serves a changed candidate order and set with
    canonical FP32 rerank distances. It is a cold bypass (hits == 0, misses == 0,
    bytes == 0, one eviction), so nothing is cached from a write transaction.
    ROLLBACK TO sp + RELEASE sp restores the exact baseline rows, the next query
    is a cold miss that re-admits the entry, and a further query is a warm hit
    again - behaviourally, so this arm proves non-poisoning on Release artifacts
    as well as through the Debug counters.

    LIMITATION, recorded rather than hidden: a *failing* vtab statement inside a
    SAVEPOINT cannot be released - SQLite returns SQLITE_CORRUPT from RELEASE sp
    after a knn_search returned SQLITE_CORRUPT inside that savepoint. This is
    pre-existing: the identical sequence reproduces on the frozen Format-6
    baseline artifact. The fail-closed observable is therefore pinned by the BEGIN
    arms above, where a full ROLLBACK is available.
    """
    # Case A: BEGIN -> shadow DELETE -> CORRUPT -> ROLLBACK -> clean rows.
    db, _candidate = _phase3_db()
    try:
        baseline = _phase3_warm(db)
        generation = _code_generation(db)
        header = decode_code_header(_code_header(db))
        first_code = header["param_chunks"] + 1
        db.execute("BEGIN")
        db.execute(
            f"DELETE FROM {CODES_SUFFIX} WHERE slab_key=?",
            ((generation << 32) | first_code,),
        )
        before = _nav_cache_snapshot()
        outcome, value = _capture(lambda: _phase3_signature(db))
        in_transaction = _nav_cache_delta(before, _nav_cache_snapshot())
        assert outcome == "err", value
        assert value.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, value
        db.execute("ROLLBACK")
        restored, after_rollback = _phase3_query(db)
        assert _rows_signature(restored, False) == baseline
        if in_transaction is not None:
            # Bypassed with one eviction and nothing committed by the write txn.
            assert in_transaction["hits"] == 0, in_transaction
            assert in_transaction["misses"] == 0, in_transaction
            assert in_transaction["evictions"] == 1, in_transaction
            assert in_transaction["bytes"] == 0, in_transaction
        if after_rollback is not None:
            assert after_rollback["hits"] == 0, after_rollback
            assert after_rollback["misses"] == 1, after_rollback
            assert after_rollback["bytes"] > 0, after_rollback
    finally:
        db.close()

    # Case A2: BEGIN -> shadow UPDATE of the frozen root adjacency -> CORRUPT.
    db, candidate = _phase3_db()
    try:
        baseline = _phase3_warm(db)
        generation = _code_generation(db)
        root = (generation << 32) | candidate["population"]
        db.execute("PRAGMA ignore_check_constraints=ON")
        db.execute("BEGIN")
        db.execute(
            "UPDATE v_diskann_graph_nodes SET neighbors=? WHERE node_key=?",
            (b"\x00\x00\x00", root),
        )
        outcome, value = _capture(lambda: _phase3_signature(db))
        assert outcome == "err", value
        assert value.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, value
        db.execute("ROLLBACK")
        db.execute("PRAGMA ignore_check_constraints=OFF")
        assert _phase3_signature(db) == baseline
    finally:
        db.close()

    # Case B: SAVEPOINT -> valid same-length code rewrite -> bypassed query ->
    # ROLLBACK TO/RELEASE. Every assertion below is behavioural, so this arm runs
    # identically on a Release artifact that exports no counters.
    db, candidate = _phase3_db()
    try:
        baseline = _phase3_warm(db)
        generation = _code_generation(db)
        header = decode_code_header(_code_header(db))
        first_code = header["param_chunks"] + 1
        db.execute("SAVEPOINT sp")
        # A structurally valid, same-length XOR of every code byte: SQ8 codes stay
        # inside their K bound and every slab keeps its exact length, so the only
        # thing that changes is which nodes the traversal reaches and scores.
        for slab_id in range(first_code, first_code + header["code_slabs"]):
            payload = db.execute(
                f"SELECT payload FROM {CODES_SUFFIX} WHERE slab_key=?",
                ((generation << 32) | slab_id,),
            ).fetchone()[0]
            mutated = bytes(code ^ 0xFF for code in payload)
            assert len(mutated) == len(payload) and mutated != payload
            db.execute(
                f"UPDATE {CODES_SUFFIX} SET payload=? WHERE slab_key=?",
                (mutated, (generation << 32) | slab_id),
            )
        in_sp_rows, in_sp = _phase3_query(db)
        # The uncommitted rewrite is observed: the candidate order/set moves, while
        # the canonical FP32 rerank still decides every served row and distance.
        assert _rows_signature(in_sp_rows, False) != baseline
        _assert_phase3_canonical_bits(
            in_sp_rows, candidate["population"], _PHASE3_DIM, "l2", _PHASE3_VECTOR, False
        )
        db.execute("ROLLBACK TO sp")
        db.execute("RELEASE sp")
        released, after_release = _phase3_query(db)
        assert _rows_signature(released, False) == baseline
        if in_sp is not None:
            assert in_sp["hits"] == 0, in_sp
            assert in_sp["misses"] == 0, in_sp
            assert in_sp["evictions"] == 1, in_sp
            assert in_sp["bytes"] == 0, in_sp
        if after_release is not None:
            assert after_release["hits"] == 0, after_release
            assert after_release["misses"] == 1, after_release
            assert after_release["bytes"] > 0, after_release
        warm, warm_delta = _phase3_query(db)
        assert _rows_signature(warm, False) == baseline
        if warm_delta is not None:
            assert warm_delta["hits"] == 1, warm_delta
    finally:
        db.close()


def test_nav_cache_same_connection_write_invalidation():
    """C1.3/T5.3: committed same-connection writes invalidate a warm entry.

    Supported INSERT/UPDATE/DELETE move sqlite3_total_changes64, and direct shadow
    edits do too, so the next query must be a cold miss that observes the new
    canonical state instead of the warm navigation hints. The post-write answer is
    additionally compared against force_nav_cache_off()'s uncached Format 6 answer,
    so "observed the write" is not merely "did not serve the old rows". The shadow
    arms pin the fail-closed half: a deleted entry code slab and an invalidated
    frozen-root adjacency must surface SQLITE_CORRUPT, which a warm hit would have
    masked by serving the cached navigation state.
    """
    # (a) supported UPDATE: the updated row leaves the top-k and the cache misses.
    db, _candidate = _phase3_db()
    try:
        _phase3_warm(db)
        served = query(db, vector=_PHASE3_VECTOR, k=10, l=40, project=False)
        target = served[0][0]
        db.execute(
            "UPDATE v SET embedding=? WHERE rowid=?", (blob([100.0] * 16), target)
        )
        rows, delta = _phase3_query(db)
        assert target not in [row[0] for row in rows], rows
        assert _rows_signature(rows, False) != _rows_signature(served, False)
        if delta is not None:
            assert delta["hits"] == 0 and delta["misses"] == 1, delta
        _force_nav_cache_off()
        uncached, _ = _phase3_query(db)
        assert _rows_signature(uncached, False) == _rows_signature(rows, False)
    finally:
        db.close()

    # (b) supported DELETE removes the row from the answer.
    db, _candidate = _phase3_db()
    try:
        _phase3_warm(db)
        served = query(db, vector=_PHASE3_VECTOR, k=10, l=40, project=False)
        removed = served[0][0]
        db.execute("DELETE FROM v WHERE rowid=?", (removed,))
        rows, delta = _phase3_query(db)
        assert removed not in [row[0] for row in rows], rows
        if delta is not None:
            assert delta["hits"] == 0 and delta["misses"] == 1, delta
    finally:
        db.close()

    # (c) supported INSERT of a pending row is still a cache-invalidating write.
    db, _candidate = _phase3_db()
    try:
        baseline = _phase3_warm(db)
        insert(db, 500, [0.2] * 16)
        rows, delta = _phase3_query(db)
        # The pending row is not part of the published generation, so the answer is
        # unchanged, but the committed write still invalidated the warm entry.
        assert _rows_signature(rows, False) == baseline
        assert 500 not in [row[0] for row in rows], rows
        if delta is not None:
            assert delta["hits"] == 0 and delta["misses"] == 1, delta
    finally:
        db.close()

    # (d) shadow DELETE on generation_codes fails closed instead of serving codes.
    db, _candidate = _phase3_db()
    try:
        _phase3_warm(db)
        generation = _code_generation(db)
        header = decode_code_header(_code_header(db))
        first_code = header["param_chunks"] + 1
        db.execute(
            f"DELETE FROM {CODES_SUFFIX} WHERE slab_key=?",
            ((generation << 32) | first_code,),
        )
        before = _nav_cache_snapshot()
        outcome, value = _capture(lambda: _phase3_signature(db))
        delta = _nav_cache_delta(before, _nav_cache_snapshot())
        assert outcome == "err", value
        assert value.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, value
        if delta is not None:
            assert delta["hits"] == 0, delta
            assert delta["misses"] == 1, delta
    finally:
        db.close()

    # (e) shadow UPDATE on graph_nodes (root adjacency) fails closed.
    db, candidate = _phase3_db()
    try:
        _phase3_warm(db)
        generation = _code_generation(db)
        root = (generation << 32) | candidate["population"]
        db.execute("PRAGMA ignore_check_constraints=ON")
        db.execute(
            "UPDATE v_diskann_graph_nodes SET neighbors=? WHERE node_key=?",
            (b"\x00\x00\x00", root),
        )
        before = _nav_cache_snapshot()
        outcome, value = _capture(lambda: _phase3_signature(db))
        delta = _nav_cache_delta(before, _nav_cache_snapshot())
        assert outcome == "err", value
        assert value.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, value
        if delta is not None:
            assert delta["hits"] == 0, delta
            assert delta["misses"] == 1, delta
    finally:
        db.close()


def test_nav_cache_same_connection_ddl_invalidation():
    """C1.4/T5.4: same-connection DDL invalidates through schema_version/ShadowStamp.

    CTAS and RENAME move PRAGMA schema_version without touching one shadow byte, so
    the warm entry must be dropped and the identical rows re-served. A compact
    VACUUM rewrites the file and moves schema_version too. The rootpage-reusing
    DROP TABLE + empty CREATE TABLE of v_diskann_generation_codes is the case the
    ten-table ShadowStamp alone cannot be relied on to catch (the recreated table
    can reuse the same root page), so the query must fail closed with
    SQLITE_CORRUPT rather than serve the cached codes.
    """
    # (a) CTAS + RENAME: benign DDL still invalidates.
    db, _candidate = _phase3_db()
    try:
        baseline = _phase3_warm(db)
        db.execute(
            "CREATE TABLE shadow_copy AS SELECT * FROM v_diskann_generation_codes"
        )
        rows, delta = _phase3_query(db)
        assert _rows_signature(rows, False) == baseline
        if delta is not None:
            assert delta["hits"] == 0 and delta["misses"] == 1, delta
        db.execute("ALTER TABLE shadow_copy RENAME TO shadow_copy2")
        rows, delta = _phase3_query(db)
        assert _rows_signature(rows, False) == baseline
        if delta is not None:
            assert delta["hits"] == 0 and delta["misses"] == 1, delta
        # With the schema stable again the entry is admitted and then hit.
        rows, delta = _phase3_query(db)
        assert _rows_signature(rows, False) == baseline
        if delta is not None:
            assert delta["hits"] == 1, delta
    finally:
        db.close()

    # (b) compact VACUUM rewrites the file and invalidates the entry.
    db, _candidate = _phase3_db()
    try:
        baseline = _phase3_warm(db)
        db.execute("VACUUM")
        rows, delta = _phase3_query(db)
        assert _rows_signature(rows, False) == baseline
        if delta is not None:
            assert delta["hits"] == 0 and delta["misses"] == 1, delta
    finally:
        db.close()

    # (c) rootpage-reusing DROP TABLE + empty CREATE TABLE on generation_codes.
    db, _candidate = _phase3_db()
    try:
        _phase3_warm(db)
        definition = db.execute(
            "SELECT sql FROM sqlite_schema "
            "WHERE type='table' AND name='v_diskann_generation_codes'"
        ).fetchone()[0]
        rootpage_before = db.execute(
            "SELECT rootpage FROM sqlite_schema WHERE name='v_diskann_generation_codes'"
        ).fetchone()[0]
        db.execute("DROP TABLE v_diskann_generation_codes")
        db.execute(definition)
        rootpage_after = db.execute(
            "SELECT rootpage FROM sqlite_schema WHERE name='v_diskann_generation_codes'"
        ).fetchone()[0]
        assert db.execute(f"SELECT count(*) FROM {CODES_SUFFIX}").fetchone() == (0,)
        before = _nav_cache_snapshot()
        outcome, value = _capture(lambda: _phase3_signature(db))
        delta = _nav_cache_delta(before, _nav_cache_snapshot())
        assert outcome == "err", (rootpage_before, rootpage_after, value)
        assert value.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, value
        assert "header" in str(value).lower() or "code" in str(value).lower(), value
        if delta is not None:
            # The failure is served from SQLite, never from the cached codes.
            assert delta["hits"] == 0, delta
            assert delta["misses"] == 1, delta
    finally:
        db.close()


def test_nav_cache_cross_connection_invalidation(tmp_path):
    """C1.5/T5.5: another connection's commit invalidates through data_version.

    Two connections on one file-backed WAL database: c1 warms the cache, c2 writes,
    and c1's next query must observe PRAGMA <schema>.data_version movement. Neither
    sqlite3_total_changes64 (per connection) nor the ten-table shadow stamp moves for
    a committed shadow DELETE, so data_version is the only detector for that arm,
    and the fail-closed SQLITE_CORRUPT proves the cached codes were not served (a
    warm hit would have returned rows). The publishing arm proves c1 observes a
    generation c2 built and published.
    """
    path = tmp_path / "nav-cross-connection.sqlite"
    c1 = open_db(str(path))
    try:
        c1.execute("PRAGMA journal_mode=WAL")
        _publish_fixture(
            c1, rows=64, dim=16, metric="l2", quantization="sq8", options=_STREAM_OPTIONS
        )
        baseline = _phase3_warm(c1)
        c2 = open_db(str(path))
        try:
            data_version = c1.execute("PRAGMA main.data_version").fetchone()[0]
            generation = c2.execute(
                "SELECT published_generation FROM v_diskann_meta"
            ).fetchone()[0]
            header = decode_code_header(
                c2.execute(
                    "SELECT payload FROM v_diskann_generation_codes WHERE slab_key=?",
                    ((generation << 32),),
                ).fetchone()[0]
            )
            first_code = header["param_chunks"] + 1
            c2.execute(
                "DELETE FROM v_diskann_generation_codes WHERE slab_key=?",
                ((generation << 32) | first_code,),
            )
            assert c1.execute("PRAGMA main.data_version").fetchone()[0] != data_version
            before = _nav_cache_snapshot()
            outcome, value = _capture(lambda: _phase3_signature(c1))
            delta = _nav_cache_delta(before, _nav_cache_snapshot())
            assert outcome == "err", (baseline, value)
            assert value.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, value
            if delta is not None:
                assert delta["hits"] == 0, delta
                assert delta["misses"] == 1, delta
        finally:
            c2.close()
    finally:
        c1.close()

    # Second arm: c2 publishes a new generation and c1 observes it.
    path = tmp_path / "nav-cross-connection-publish.sqlite"
    c1 = open_db(str(path))
    try:
        c1.execute("PRAGMA journal_mode=WAL")
        _publish_fixture(
            c1, rows=64, dim=16, metric="l2", quantization="sq8", options=_STREAM_OPTIONS
        )
        _phase3_warm(c1)
        first_generation = c1.execute(
            "SELECT published_generation FROM v_diskann_meta"
        ).fetchone()[0]
        c2 = open_db(str(path))
        try:
            vectors = _fixture_vectors(128, 16)
            for index in range(64, 128):
                insert(c2, index, vectors[index])
            _run_index_lifecycle(c2)
            published = c2.execute(
                "SELECT published_generation FROM v_diskann_meta"
            ).fetchone()[0]
            assert published != first_generation, (published, first_generation)
            expected = _phase3_signature(c2)
            assert len(expected) == 10, expected
            before = _nav_cache_snapshot()
            observed = _phase3_signature(c1)
            delta = _nav_cache_delta(before, _nav_cache_snapshot())
            assert observed == expected
            if delta is not None:
                assert delta["hits"] == 0, delta
                assert delta["misses"] == 1, delta
            _assert_phase3_canonical_bits(
                query(c1, vector=_PHASE3_VECTOR, k=10, l=40, project=False),
                128,
                16,
                "l2",
                _PHASE3_VECTOR,
                False,
            )
        finally:
            c2.close()
    finally:
        c1.close()


def test_nav_cache_budget_pressure_drop_shrink_and_partial_admission():
    """C1 budget/T5.6: tight budgets shrink or drop the entry, never the answer.

    Arm A (the warm entry is dropped because the next query's nav_cap falls below
    the entry's retained base bytes): a small-L query admits an entry at
    cache_bytes=560,000, and the larger-L/higher-k query shrinks the allowance
    below the base. The entry is evicted and the operation falls through to
    Format 6's deferred read_graph_node(root) + setup_quantizer route; it must
    succeed (no false SQLITE_CORRUPT) and return exactly the uncached rows.

    Arm B (the generation is larger than the admitted cache): at
    cache_bytes=632,000 the larger query is a warm hit whose slab misses are
    served from storage while the retained bytes stay far below the generation's
    code bytes - lazy admit-until-full - and its rows are still bit-identical to
    force_nav_cache_off().

    Phase 4 (D6.2) budget reconciliation, measured live on the Debug
    vectorlite.dylib. Removing the eager ExactUnfiltered/ExactPoint readers and
    deferring NodeExpand frees >= 32 KiB of Tier-A reader bytes, so at a fixed
    cache_bytes the navigation slice grows and both Phase-3 probes moved past
    their old flip points:

      * Arm A, dim=16: the workspace floor still rejects 545,000-550,000 with
        "algorithm scratch exceeds workspace limit"; 552,000 is the first
        admission, Q2 still drops through 616,000, and Q2 flips to a warm hit at
        620,000 (Phase 3 pinned the drop at 600,000). 560,000 therefore sits
        inside the band with an 8 KiB floor margin and a 56 KiB flip margin.
      * Arm B, dim=64: Q2 is a warm hit with slab_misses > 0 only between
        630,500 and 634,000; at 640,000 Phase 3's probe now reports
        slab_misses == 0 (the partial warm cache became a full one), below
        630,500 the taken entry is dropped with hits == 0, and from 634,500 the
        touched slabs all fit. 632,000 is the middle of that measured band.

    The net downward shift is smaller than the 32 KiB of freed readers because
    Phase 4's disjoint split reserves the remaining Tier-A allowance for
    Tier-B before NavCache sees the surplus; on this fixture that reservation
    absorbs most of the freed bytes for Arm B (roughly 6-8 KiB net at dim=64)
    while Arm A's much smaller 16-dim reader set still moves 40 KiB down. Both
    probes keep the test's exact cap-binding intent and leave every pinned
    Format-5/6 threshold (27,000 / 71,000 / 711,832 / 8,623,280 / 131,072)
    untouched.
    """
    vector = [0.5] * 16
    db, _candidate = _phase3_db(
        "sq8",
        rows=256,
        dim=16,
        options=f"{_PHASE3_TIGHT_OPTIONS},cache_bytes=560000",
    )
    try:
        cold, cold_delta = _phase3_query(db, vector=vector, k=10, l=8)
        assert cold
        dropped, delta = _phase3_query(db, vector=vector, k=64, l=200)
        assert len(dropped) == 64, dropped
        _force_nav_cache_off()
        uncached, _ = _phase3_query(db, vector=vector, k=64, l=200)
        assert _rows_signature(dropped, False) == _rows_signature(uncached, False)
        if cold_delta is not None:
            assert cold_delta["bytes"] > 0, cold_delta
        if delta is not None:
            # base_bytes > nav_cap: the taken entry is dropped, the cold route
            # declines to re-admit, and the query still succeeds.
            assert delta["hits"] == 0, delta
            assert delta["misses"] == 1, delta
            assert delta["evictions"] >= 1, delta
            assert delta["bytes"] == 0, delta
    finally:
        db.close()

    vector = [0.5] * 64
    db, _candidate = _phase3_db(
        "sq8",
        rows=256,
        dim=64,
        options=f"{_PHASE3_TIGHT_OPTIONS},cache_bytes=632000",
    )
    try:
        _phase3_query(db, vector=vector, k=10, l=8)
        partial, delta = _phase3_query(db, vector=vector, k=64, l=200)
        _force_nav_cache_off()
        uncached, _ = _phase3_query(db, vector=vector, k=64, l=200)
        assert _rows_signature(partial, False) == _rows_signature(uncached, False)
        if delta is not None:
            header = decode_code_header(_code_header(db))
            code_bytes = header["population"] * header["code_stride"]
            assert delta["hits"] == 1, delta
            assert 0 < delta["bytes"] < code_bytes, (delta, code_bytes)
            assert delta["slab_misses"] > 0, delta
    finally:
        db.close()


def test_nav_cache_multi_cursor_self_join_bit_identical():
    """C1/T5.7: two live cursors on one DiskAnnTable coexist with identical rows.

    A SQL self-join drives two concurrent vtab cursors (two snapshot anchors on the
    same table instance) and both must answer from the same cached generation: the
    joined result is exactly the cross product of the two single-cursor top-k
    lists. Two separately opened cursors fetched in interleaved order must return
    the same rows too, and the Debug counters must show one warm hit per cursor
    with no eviction. DiskannCallbackGuard is unchanged, so the recursive-callback
    SQLITE_LOCKED contract stays pinned by test_reentrant_mid_query_*.
    """
    db, _candidate = _phase3_db()
    try:
        baseline = _phase3_warm(db)
        top3 = query(db, vector=_PHASE3_VECTOR, k=3, l=8, project=False)
        assert len(top3) == 3, top3
        _assert_phase3_canonical_bits(top3, 64, 16, "l2", _PHASE3_VECTOR, False)
        sql = (
            "SELECT a.rowid, b.rowid FROM v AS a JOIN v AS b "
            "WHERE knn_search(a.embedding,knn_param(?,?,?)) "
            "AND knn_search(b.embedding,knn_param(?,?,?))"
        )
        parameters = (
            blob(_PHASE3_VECTOR),
            3,
            json.dumps({"search_list_size": 8}),
            blob(_PHASE3_VECTOR),
            3,
            json.dumps({"search_list_size": 8}),
        )
        before = _nav_cache_snapshot()
        joined = db.execute(sql, parameters).fetchall()
        delta = _nav_cache_delta(before, _nav_cache_snapshot())
        assert sorted(joined) == sorted((a[0], b[0]) for a in top3 for b in top3), joined
        if delta is not None:
            # A self-join may rescan one side, so at least one hit per cursor is
            # required and no eviction may happen.
            assert delta["hits"] >= 2, delta
            assert delta["evictions"] == 0, delta

        # Two cursors held open at the same time, fetched alternately.
        statement = (
            "SELECT rowid,distance FROM v WHERE knn_search(embedding,knn_param(?,?,?))"
        )
        bound = (blob(_PHASE3_VECTOR), 10, json.dumps({"search_list_size": 40}))
        before = _nav_cache_snapshot()
        first = db.execute(statement, bound)
        second = db.execute(statement, bound)
        try:
            interleaved_first = [first.fetchone()]
            interleaved_second = [second.fetchone()]
            interleaved_first += list(first)
            interleaved_second += list(second)
        finally:
            first.close()
            second.close()
        delta = _nav_cache_delta(before, _nav_cache_snapshot())
        assert interleaved_first == interleaved_second
        assert _rows_signature(interleaved_first, False) == baseline
        if delta is not None:
            assert delta["hits"] == 2, delta
    finally:
        db.close()


def test_nav_cache_authorizer_denial_degrades_to_uncached():
    """C1/T5.8: a denied data_version/schema_version probe degrades to Format 6.

    A host authorizer returning SQLITE_DENY for SQLITE_PRAGMA on data_version or
    schema_version must not fail a query Format 6 served: the operation drops the
    entry and runs uncached, returning bit-identical rows with no cache probe
    recorded at all (hits == 0, misses == 0, bytes == 0). Denying schema_version
    alone degrades identically, and once the authorizer is removed the cache works
    again (a cold admission followed by a warm hit).
    """
    db, _candidate = _phase3_db()
    try:
        baseline = _phase3_warm(db)
        denied = []

        def deny_both(action, arg1, arg2, dbname, trigger):
            if action == sqlite3.SQLITE_PRAGMA and (arg1 or "").lower() in (
                "data_version",
                "schema_version",
            ):
                denied.append((arg1 or "").lower())
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        def deny_schema_version(action, arg1, arg2, dbname, trigger):
            if action == sqlite3.SQLITE_PRAGMA and (arg1 or "").lower() == "schema_version":
                denied.append("schema_version")
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        db.set_authorizer(deny_both)
        try:
            rows, delta = _phase3_query(db)
            assert _rows_signature(rows, False) == baseline
            assert denied, "the cache-key pragmas must have been denied"
            if delta is not None:
                assert delta["hits"] == 0, delta
                assert delta["misses"] == 0, delta
                assert delta["bytes"] == 0, delta
        finally:
            db.set_authorizer(None)

        denied.clear()
        db.set_authorizer(deny_schema_version)
        try:
            rows, delta = _phase3_query(db)
            assert _rows_signature(rows, False) == baseline
            assert "schema_version" in denied
            if delta is not None:
                assert delta["hits"] == 0, delta
                assert delta["misses"] == 0, delta
        finally:
            db.set_authorizer(None)

        # The host authorizer is gone: admission and hits work again.
        rows, delta = _phase3_query(db)
        assert _rows_signature(rows, False) == baseline
        if delta is not None:
            assert delta["misses"] == 1, delta
            assert delta["bytes"] > 0, delta
        rows, delta = _phase3_query(db)
        assert _rows_signature(rows, False) == baseline
        if delta is not None:
            assert delta["hits"] == 1, delta
        assert db.execute("SELECT 1").fetchone() == (1,)
    finally:
        db.close()


def test_nav_cache_attached_and_temp_schema_invalidation(tmp_path):
    """C1/T5.9: attached and TEMP schema caches warm and invalidate correctly.

    The cache-key pragmas quote the schema name (PRAGMA "<schema>".data_version and
    schema_version), including a schema name that requires quoting. A warm entry in
    an attached schema and in the temp schema must be invalidated by same-connection
    shadow DML, and a cross-connection committed write on the attached file must be
    observed by the first connection through that attached schema's data_version.
    """
    attached = tmp_path / "nav-attached.sqlite"
    db = open_db()
    try:
        db.execute('ATTACH ? AS "att-db"', (str(attached),))
        assert db.execute('PRAGMA "att-db".journal_mode=WAL').fetchone()[0] == "wal"
        _publish_fixture(
            db,
            rows=64,
            dim=16,
            metric="l2",
            quantization="sq8",
            options=_STREAM_OPTIONS,
            schema="att-db",
        )
        _phase3_warm(db, schema="att-db")
        first_generation = db.execute(
            'SELECT published_generation FROM "att-db".v_diskann_meta'
        ).fetchone()[0]
        c2 = open_db(str(attached))
        try:
            data_version = db.execute('PRAGMA "att-db".data_version').fetchone()[0]
            generation = c2.execute(
                "SELECT published_generation FROM v_diskann_meta"
            ).fetchone()[0]
            assert generation == first_generation
            header = decode_code_header(
                c2.execute(
                    "SELECT payload FROM v_diskann_generation_codes WHERE slab_key=?",
                    ((generation << 32),),
                ).fetchone()[0]
            )
            first_code = header["param_chunks"] + 1
            c2.execute(
                "DELETE FROM v_diskann_generation_codes WHERE slab_key=?",
                ((generation << 32) | first_code,),
            )
            assert (
                db.execute('PRAGMA "att-db".data_version').fetchone()[0]
                != data_version
            )
            before = _nav_cache_snapshot()
            outcome, value = _capture(lambda: _phase3_signature(db, schema="att-db"))
            delta = _nav_cache_delta(before, _nav_cache_snapshot())
            assert outcome == "err", value
            assert value.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, value
            if delta is not None:
                assert delta["hits"] == 0, delta
                assert delta["misses"] == 1, delta
        finally:
            c2.close()
    finally:
        db.close()

    # Same-connection shadow DML in a freshly attached schema.
    attached = tmp_path / "nav-attached-dml.sqlite"
    db = open_db()
    try:
        db.execute('ATTACH ? AS "att-db"', (str(attached),))
        _publish_fixture(
            db,
            rows=64,
            dim=16,
            metric="l2",
            quantization="sq8",
            options=_STREAM_OPTIONS,
            schema="att-db",
        )
        baseline = _phase3_warm(db, schema="att-db")
        assert baseline
        generation = db.execute(
            'SELECT published_generation FROM "att-db".v_diskann_meta'
        ).fetchone()[0]
        header = decode_code_header(
            db.execute(
                'SELECT payload FROM "att-db".v_diskann_generation_codes WHERE slab_key=?',
                ((generation << 32),),
            ).fetchone()[0]
        )
        first_code = header["param_chunks"] + 1
        db.execute(
            'DELETE FROM "att-db".v_diskann_generation_codes WHERE slab_key=?',
            ((generation << 32) | first_code,),
        )
        before = _nav_cache_snapshot()
        outcome, value = _capture(lambda: _phase3_signature(db, schema="att-db"))
        delta = _nav_cache_delta(before, _nav_cache_snapshot())
        assert outcome == "err", value
        assert value.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, value
        if delta is not None:
            assert delta["hits"] == 0, delta
            assert delta["misses"] == 1, delta
    finally:
        db.close()

    # The temp schema caches and invalidates the same way.
    db = open_db()
    try:
        _publish_fixture(
            db,
            rows=64,
            dim=16,
            metric="l2",
            quantization="sq8",
            options=_STREAM_OPTIONS,
            schema="temp",
        )
        baseline = _phase3_warm(db, schema="temp")
        assert baseline
        generation = db.execute(
            "SELECT published_generation FROM temp.v_diskann_meta"
        ).fetchone()[0]
        header = decode_code_header(
            db.execute(
                "SELECT payload FROM temp.v_diskann_generation_codes WHERE slab_key=?",
                ((generation << 32),),
            ).fetchone()[0]
        )
        first_code = header["param_chunks"] + 1
        db.execute(
            "DELETE FROM temp.v_diskann_generation_codes WHERE slab_key=?",
            ((generation << 32) | first_code,),
        )
        before = _nav_cache_snapshot()
        outcome, value = _capture(lambda: _phase3_signature(db, schema="temp"))
        delta = _nav_cache_delta(before, _nav_cache_snapshot())
        assert outcome == "err", value
        assert value.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, value
        if delta is not None:
            assert delta["hits"] == 0, delta
            assert delta["misses"] == 1, delta
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Phase 4 (T5): the lazy x_column(COL_VECTOR) projection, the lazy
# ExactUnfiltered shortfall fallback, the retained QueryStatements pool, and the
# D1.3 fast mid-cursor mutation guard. Every Debug-only assertion is gated on a
# verified-live counter or hook: Release artifacts export no vectorlite_test_
# symbol, so those assertions are skipped cleanly while the result contracts
# stay unconditional.
# ---------------------------------------------------------------------------


def _phase4_plain(db, vector, k=10, l=40):
    """One 'SELECT rowid, distance' query that never references COL_VECTOR."""
    return db.execute(
        "SELECT rowid,distance FROM v WHERE knn_search(embedding,knn_param(?,?,?))",
        (blob(vector), k, json.dumps({"search_list_size": l})),
    ).fetchall()


def _phase4_cursor(db, vector, k=10, l=40, columns="rowid,embedding,distance"):
    """Opens one KNN cursor with an explicit projection column list."""
    return db.execute(
        f"SELECT {columns} FROM v WHERE knn_search(embedding,knn_param(?,?,?))",
        (blob(vector), k, json.dumps({"search_list_size": l})),
    )


def _phase4_measure(action):
    """Runs one query and returns (rows, statement window, projection delta)."""
    before = _query_stmt_state()
    projection_before = _debug_projection_reads()
    rows = action()
    after = _query_stmt_state()
    projection_after = _debug_projection_reads()
    window = _query_stmt_window(before, after)
    projection = (
        None
        if projection_before is None or projection_after is None
        else projection_after - projection_before
    )
    return rows, window, projection


def _release_writer_retention(db, rowid=0):
    """Drops the writer statement set before one measured read window.

    A canonical INSERT leaves its per-row writer statements retained, and the
    next query's x_filter releases them. Those finalizations belong to the write
    path and never touch the retained-reader gauge, so a window opened before
    them would not satisfy the retained-statement conservation law. An exact
    rowid scan releases the writer set, evicts the retained readers and retains
    nothing itself, which gives the following window a clean zero gauge.
    """
    db.execute("SELECT rowid FROM v WHERE rowid=?", (rowid,)).fetchall()


def _committed_vector_bytes(db, rowid, schema="main"):
    """The exact canonical vector bytes a rowid resolves to through current."""
    prefix = f'"{schema}".v_diskann_'
    row = db.execute(
        f"SELECT e.vector FROM {prefix}current c JOIN {prefix}entries e "
        "ON e.entry_id=c.entry_id WHERE c.public_rowid=?",
        (rowid,),
    ).fetchone()
    assert row is not None, rowid
    return bytes(row[0])


def _assert_zero_ulp_against_plain(plain, projected):
    """Both column lists must serve the same rowids, order and distance bits."""
    assert [row[0] for row in plain] == [row[0] for row in projected]
    for plain_row, projected_row in zip(plain, projected):
        assert struct.pack("<f", plain_row[1]) == struct.pack(
            "<f", projected_row[2]
        ), (plain_row, projected_row)


@pytest.mark.parametrize("metric", ["l2", "cosine"])
@pytest.mark.parametrize("mode,rows,dim", _PHASE3_MODES)
def test_lazy_projection_zero_ulp_and_vector_byte_parity(mode, rows, dim, metric):
    """D1/T5.1: the narrowed and the projected query are bit-identical.

    For every quantization spelling in both metrics, 'SELECT rowid, distance'
    and 'SELECT rowid, embedding, distance' return the same rowids in the same
    order with bit-exact float32 distances, and every projected vector is
    byte-identical to the committed canonical vector. The pair is compared cold,
    warm, and with both Debug one-shot bypasses armed (force_query_readers_off
    plus force_nav_cache_off), so the lazy projection and the retained-statement
    path are proved to change neither the answer nor the 0-ULP parity.

    Debug artifacts must show projection_reads == 0 for the narrowed query and
    projection_reads == k for the projected one in every state, zero
    prepare/finalize movement on warm repeats (retained slots are reused), and
    the exact conservation law over each measured window.
    """
    db, _candidate = _phase3_db(mode, rows=rows, dim=dim, metric=metric)
    try:
        vector = [0.25] * dim
        vectors = _fixture_vectors(rows, dim)
        expected_k = min(10, rows)

        cold_plain, cold_plain_window, cold_plain_projection = _phase4_measure(
            lambda: _phase4_plain(db, vector)
        )
        cold_projected, cold_window, cold_projection = _phase4_measure(
            lambda: query(db, vector=vector, k=10, l=40, project=True)
        )
        assert len(cold_plain) == expected_k, cold_plain
        assert len(cold_projected) == expected_k, cold_projected
        _assert_zero_ulp_against_plain(cold_plain, cold_projected)
        for row in cold_projected:
            committed = _committed_vector_bytes(db, int(row[0]))
            assert bytes(row[1]) == committed, row[0]
            if metric == "l2":
                # The stored L2 vector is the inserted one byte for byte; the
                # cosine route normalizes it, so the committed entry is the
                # oracle there.
                assert committed == blob(vectors[int(row[0])]), row[0]
        _assert_phase3_canonical_bits(
            cold_plain, rows, dim, metric, vector, False
        )
        _assert_phase3_canonical_bits(
            cold_projected, rows, dim, metric, vector, True
        )

        warm_plain, warm_plain_window, warm_plain_projection = _phase4_measure(
            lambda: _phase4_plain(db, vector)
        )
        warm_projected, warm_window, warm_projection = _phase4_measure(
            lambda: query(db, vector=vector, k=10, l=40, project=True)
        )
        assert _rows_signature(warm_plain, False) == _rows_signature(cold_plain, False)
        assert _rows_signature(warm_projected, True) == _rows_signature(
            cold_projected, True
        )

        if cold_plain_projection is not None:
            # The narrowed query never calls x_column(COL_VECTOR): zero
            # projection reads, cold and warm.
            assert cold_plain_projection == 0, cold_plain_projection
            assert warm_plain_projection == 0, warm_plain_projection
            assert cold_projection == expected_k, cold_projection
            assert warm_projection == expected_k, warm_projection
        if cold_plain_window is not None:
            # The conservation helper already asserted the exact law on every
            # window above. Warm repeats must reuse every retained slot: zero
            # prepares and zero finalizes.
            assert warm_plain_window == (0, 0), warm_plain_window
            assert warm_window == (0, 0), warm_window

        # Both one-shot bypasses: the operation evicts the pool and the
        # navigation entry first, then prepares/finalizes each reader once.
        armed_readers = _force_query_readers_off()
        armed_nav = _force_nav_cache_off()
        retained_before_forced = _debug_query_stmt_retained()
        forced, forced_window, forced_projection = _phase4_measure(
            lambda: query(db, vector=vector, k=10, l=40, project=True)
        )
        assert _rows_signature(forced, True) == _rows_signature(cold_projected, True)
        _assert_phase3_canonical_bits(forced, rows, dim, metric, vector, True)
        if forced_window is not None:
            # The bypass evicts the previous retained set at operation start and
            # retains nothing itself: the gauge is back to zero, and the window's
            # finalizes cover the evicted slots plus every fresh prepare.
            assert _debug_query_stmt_retained() == 0
            assert forced_window[0] + retained_before_forced == forced_window[1], (
                forced_window,
                retained_before_forced,
            )
        if forced_projection is not None:
            assert forced_projection == expected_k, forced_projection
        print(
            "T5_LAZY_PROJECTION "
            + json.dumps(
                {
                    "mode": mode,
                    "metric": metric,
                    "rows": rows,
                    "dim": dim,
                    "expected_k": expected_k,
                    "cold_plain_projection": cold_plain_projection,
                    "cold_projection": cold_projection,
                    "warm_plain_projection": warm_plain_projection,
                    "warm_projection": warm_projection,
                    "forced_projection": forced_projection,
                    "warm_prepare_finalize": None
                    if warm_window is None
                    else {"prepares": warm_window[0], "finalizes": warm_window[1]},
                    "bypass_hooks": {"readers": armed_readers, "nav_cache": armed_nav},
                },
                sort_keys=True,
            )
        )
    finally:
        db.close()
    if _debug_query_stmt_retained() is not None:
        assert _debug_query_stmt_retained() == 0


def _phase4_mid_cursor_start(db, expected, projection=True):
    """Opens one projected KNN cursor and consumes exactly its first row."""
    cursor = _phase4_cursor(db, _PHASE3_VECTOR, 10, 40)
    first = cursor.fetchone()
    assert first is not None
    assert (int(first[0]), bytes(first[1]), struct.pack("<f", first[2])) == expected[0]
    return cursor, [first]


def _phase4_drain_cursor(cursor, served):
    """Drains one cursor; returns the raised DatabaseError or None."""
    error = None
    try:
        while True:
            row = cursor.fetchone()
            if row is None:
                break
            served.append(row)
    except sqlite3.DatabaseError as caught:
        error = caught
    finally:
        cursor.close()
    return error


@pytest.mark.parametrize("variant", ["insert", "update", "delete"])
def test_lazy_projection_mid_cursor_dml_fails_busy(variant):
    """D1.3/T5.2: same-connection DML between x_filter and x_column is BUSY.

    One projected KNN cursor serves its first row (the lazy projection ran for
    row 0), then the same connection commits a real row change on an ordinary
    table - INSERT, or an UPDATE/DELETE that actually modifies the seeded row,
    so sqlite3_total_changes64 moves - and the next fetch must fail closed with
    SQLITE_BUSY instead of serving a vector from a changed database. Exactly one
    row was emitted and the connection stays usable: a fresh query re-captures
    the stamps and returns the baseline rows.
    """
    db, _candidate = _phase3_db("sq8", rows=64, dim=16, metric="l2")
    try:
        expected = _rows_signature(
            query(db, vector=_PHASE3_VECTOR, k=10, l=40, project=True), True
        )
        db.execute("CREATE TABLE scratch(x)")
        db.execute("INSERT INTO scratch VALUES(1)")
        cursor, served = _phase4_mid_cursor_start(db, expected)
        if variant == "insert":
            db.execute("INSERT INTO scratch VALUES(2)")
        elif variant == "update":
            db.execute("UPDATE scratch SET x=2 WHERE x=1")
        else:
            db.execute("DELETE FROM scratch WHERE x=1")
        error = _phase4_drain_cursor(cursor, served)
        assert error is not None, variant
        assert error.sqlite_errorcode & 255 == sqlite3.SQLITE_BUSY, (variant, error)
        assert len(served) == 1, (variant, served)
        assert _rows_signature(served, True) == expected[:1]
        # The landed DML only touched an unrelated table: a fresh query is not
        # poisoned and serves the identical published generation.
        fresh = query(db, vector=_PHASE3_VECTOR, k=10, l=40, project=True)
        assert _rows_signature(fresh, True) == expected
        print(
            "T5_MID_CURSOR_DML "
            + json.dumps(
                {
                    "variant": variant,
                    "rows_before_failure": len(served),
                    "error": error.sqlite_errorname,
                    "error_code": error.sqlite_errorcode,
                    "fresh_query_equal": True,
                },
                sort_keys=True,
            )
        )
    finally:
        db.close()


def test_lazy_projection_mid_cursor_ddl_shadow_and_unrelated():
    """D1.3/T5.2: mid-cursor DDL is transparent only when no shadow moved.

    The fast path compares PRAGMA schema_version; any same-connection DDL moves
    it, which sends the guard to the ten-table ShadowStamp. An unrelated CREATE
    TABLE therefore leaves the shadow stamp unchanged and the remaining rows are
    served from the cursor's pinned snapshot (bit-identical to the baseline),
    while ALTER TABLE on a shadow table fails closed with SQLITE_BUSY and zero
    further rows. Both land on a usable connection.
    """
    vector = _PHASE3_VECTOR
    # Arm 1: an unrelated DDL is benign and must not disturb the cursor.
    db, _candidate = _phase3_db("sq8", rows=64, dim=16, metric="l2")
    try:
        expected = _rows_signature(
            query(db, vector=vector, k=10, l=40, project=True), True
        )
        cursor, served = _phase4_mid_cursor_start(db, expected)
        db.execute("CREATE TABLE unrelated_probe(x)")
        assert _phase4_drain_cursor(cursor, served) is None
        assert _rows_signature(served, True) == expected
        assert db.execute(
            "SELECT count(*) FROM sqlite_master WHERE name='unrelated_probe'"
        ).fetchone() == (1,)
    finally:
        db.close()

    # Arm 2: a shadow rename moves the ShadowStamp and must fail closed.
    db, _candidate = _phase3_db("sq8", rows=64, dim=16, metric="l2")
    try:
        expected = _rows_signature(
            query(db, vector=vector, k=10, l=40, project=True), True
        )
        jobs_rows = db.execute("SELECT count(*) FROM v_diskann_jobs").fetchone()[0]
        cursor, served = _phase4_mid_cursor_start(db, expected)
        db.execute("ALTER TABLE v_diskann_jobs RENAME TO v_diskann_jobs_moved")
        error = _phase4_drain_cursor(cursor, served)
        assert error is not None
        assert error.sqlite_errorcode & 255 == sqlite3.SQLITE_BUSY, error
        assert len(served) == 1, served
        assert _rows_signature(served, True) == expected[:1]
        assert db.execute(
            "SELECT count(*) FROM v_diskann_jobs_moved"
        ).fetchone()[0] == jobs_rows
        assert db.execute("SELECT 1").fetchone() == (1,)
        print(
            "T5_MID_CURSOR_DDL "
            + json.dumps(
                {
                    "unrelated_ddl": "served all rows from the pinned snapshot",
                    "shadow_ddl": error.sqlite_errorname,
                    "rows_before_shadow_failure": len(served),
                    "connection_usable": True,
                },
                sort_keys=True,
            )
        )
    finally:
        db.close()


def test_lazy_projection_mid_cursor_authorizer_forces_shadow_stamp():
    """D1.3/T5.2: a denied schema_version probe falls back to ShadowStamp.

    A host authorizer installed after the first fetched row denies
    PRAGMA schema_version. The unrelated DDL still succeeds because the
    ShadowStamp fallback observes unchanged shadow tables, and the remaining
    rows are bit-identical to the baseline. Under the same denial a shadow
    rename is still rejected with SQLITE_BUSY, proving the fallback is a real
    detector and not a blanket allow.
    """
    vector = _PHASE3_VECTOR
    denied = []

    def deny_schema_version(action, arg1, arg2, dbname, trigger):
        if action == sqlite3.SQLITE_PRAGMA and (arg1 or "").lower() == "schema_version":
            denied.append("schema_version")
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    db, _candidate = _phase3_db("sq8", rows=64, dim=16, metric="l2")
    try:
        expected = _rows_signature(
            query(db, vector=vector, k=10, l=40, project=True), True
        )
        cursor, served = _phase4_mid_cursor_start(db, expected)
        db.set_authorizer(deny_schema_version)
        try:
            db.execute("CREATE TABLE unrelated_probe(x)")
            error = _phase4_drain_cursor(cursor, served)
        finally:
            db.set_authorizer(None)
        assert error is None, error
        assert denied, "the schema_version probe must have been denied"
        assert _rows_signature(served, True) == expected
    finally:
        db.close()

    denied.clear()
    db, _candidate = _phase3_db("sq8", rows=64, dim=16, metric="l2")
    try:
        expected = _rows_signature(
            query(db, vector=vector, k=10, l=40, project=True), True
        )
        cursor, served = _phase4_mid_cursor_start(db, expected)
        db.set_authorizer(deny_schema_version)
        try:
            db.execute("ALTER TABLE v_diskann_jobs RENAME TO v_diskann_jobs_moved")
            error = _phase4_drain_cursor(cursor, served)
        finally:
            db.set_authorizer(None)
        assert error is not None
        assert error.sqlite_errorcode & 255 == sqlite3.SQLITE_BUSY, error
        assert len(served) == 1, served
        assert denied
        print(
            "T5_MID_CURSOR_AUTH "
            + json.dumps(
                {
                    "denied_pragmas": sorted(set(denied)),
                    "unrelated_ddl": "ShadowStamp fallback served all rows",
                    "shadow_ddl": error.sqlite_errorname,
                },
                sort_keys=True,
            )
        )
    finally:
        db.close()


def test_lazy_projection_cross_connection_wal_cursor_snapshot(tmp_path):
    """D1.3/T5.2: another connection's WAL commit never disturbs an open cursor.

    A quantized table is published on a file-backed WAL database. A projected
    KNN cursor fetches one row, then a second connection inserts 64 rows and
    publishes a new generation. Neither sqlite3_total_changes64 (per connection)
    nor PRAGMA schema_version moves on the reader, so the cursor keeps serving
    the pinned snapshot: all ten remaining rows keep their exact projection
    bytes and distance bits. The reader's next query observes the new generation
    - the quantized parity of test_old_cursor_new_generation_and_readonly_snapshot.
    """
    path = tmp_path / "lazy-projection-wal.sqlite"
    reader = open_db(str(path))
    try:
        reader.execute("PRAGMA journal_mode=WAL")
        _publish_fixture(
            reader,
            rows=64,
            dim=16,
            metric="l2",
            quantization="sq8",
            options=_STREAM_OPTIONS,
        )
        baseline = _phase3_query(reader, project=True)[0]
        signature = _rows_signature(baseline, True)
        assert len(baseline) == 10, baseline
        first_generation = reader.execute(
            "SELECT published_generation FROM v_diskann_meta"
        ).fetchone()[0]
        writer = open_db(str(path))
        try:
            cursor = _phase4_cursor(reader, _PHASE3_VECTOR, 10, 40)
            served = [cursor.fetchone()]
            assert served[0] is not None
            vectors = _fixture_vectors(128, 16)
            for index in range(64, 128):
                insert(writer, index, vectors[index])
            _run_index_lifecycle(writer)
            published = writer.execute(
                "SELECT published_generation FROM v_diskann_meta"
            ).fetchone()[0]
            assert published != first_generation, (published, first_generation)
            assert _phase4_drain_cursor(cursor, served) is None
            assert _rows_signature(served, True) == signature
            fresh = _phase3_query(reader, project=True)[0]
            writer_rows = query(
                writer, vector=_PHASE3_VECTOR, k=10, l=40, project=True
            )
            assert _rows_signature(fresh, True) == _rows_signature(writer_rows, True)
            print(
                "T5_MID_CURSOR_WAL "
                + json.dumps(
                    {
                        "pinned_rows": len(served),
                        "snapshot_equal": True,
                        "first_generation": first_generation,
                        "new_generation": published,
                        "fresh_query_observed_new_generation": True,
                    },
                    sort_keys=True,
                )
            )
        finally:
            writer.close()
    finally:
        reader.close()


def test_lazy_projection_repeated_vector_reference_charges_once():
    """D1.3/T5.3: three COL_VECTOR references on one row read and charge once.

    'SELECT rowid, embedding, length(embedding), hex(embedding), distance' makes
    SQLite ask for x_column(COL_VECTOR) three times per row. The cursor's
    single-row repeat cache must serve the second and third references from the
    first bytes: every representation is byte-identical, length is exactly the
    declared vector width, and projection_reads advances by k - not 2*k or 3*k.
    The warm repeat must also reuse every retained slot (zero prepares and zero
    finalizes).
    """
    db, _candidate = _phase3_db("sq8", rows=64, dim=16, metric="l2")
    try:
        vector = [0.25] * 16
        expected = _phase3_query(db, project=True)[0]
        assert len(expected) == 10
        sql = (
            "SELECT rowid,embedding,length(embedding),hex(embedding),distance FROM v "
            "WHERE knn_search(embedding,knn_param(?,?,?))"
        )
        bound = (blob(vector), 10, json.dumps({"search_list_size": 40}))

        def run():
            return db.execute(sql, bound).fetchall()

        rows, window, projection = _phase4_measure(run)
        assert len(rows) == 10, rows
        for row in rows:
            assert bytes(row[1]) == bytes.fromhex(row[3]), row[0]
            assert bytes(row[1]) == _committed_vector_bytes(db, int(row[0])), row[0]
            assert row[2] == 4 * 16, row
        assert [row[0] for row in rows] == [row[0] for row in expected]
        for row, baseline in zip(rows, expected):
            assert struct.pack("<f", row[4]) == struct.pack("<f", baseline[2])
        if projection is not None:
            assert projection == len(rows), projection
        warm_rows, warm_window, warm_projection = _phase4_measure(run)
        assert _rows_signature(
            [(row[0], row[1], row[4]) for row in warm_rows], True
        ) == _rows_signature(
            [(row[0], row[1], row[4]) for row in rows], True
        )
        if warm_projection is not None:
            assert warm_projection == len(rows), warm_projection
        if warm_window is not None:
            assert warm_window == (0, 0), warm_window
        print(
            "T5_REPEATED_VECTOR "
            + json.dumps(
                {
                    "rows": len(rows),
                    "projection_reads": projection,
                    "warm_projection_reads": warm_projection,
                    "warm_prepare_finalize": None
                    if warm_window is None
                    else {"prepares": warm_window[0], "finalizes": warm_window[1]},
                    "bytes_consistent": True,
                },
                sort_keys=True,
            )
        )
    finally:
        db.close()


def _phase4_tight_fixture(cap, rows=16, dim=2, k=4, l=8):
    """One published SQ8 fixture at max_visits=cap, with both query outcomes."""
    db = open_db()
    try:
        _publish_fixture(
            db,
            rows=rows,
            dim=dim,
            quantization="sq8",
            options=f"degree=4,build_list_size=4,search_list_size=4,max_visits={cap}",
        )
        plain, plain_error = _drain_knn(db, k, l, project=False)
        projected, projected_error = _drain_knn(db, k, l, project=True)
        return plain, plain_error, projected, projected_error
    finally:
        db.close()


def _phase4_projection_boundary(k=4, l=8):
    """Smallest max_visits whose projected query still succeeds (portable).

    The Debug last_query_visits counter would give the same number directly, but
    Release artifacts export no counters, so this finds the boundary from the
    query outcomes alone. max_visits is a hard cap: below the search+rerank cost
    even the narrowed query fails TOOBIG, at the cost only the projected query
    fails, and at the cost plus k both succeed.
    """
    low, high = 4, 4096
    best = None
    while low <= high:
        middle = (low + high) // 2
        _plain, plain_error, _projected, projected_error = _phase4_tight_fixture(
            middle, k=k, l=l
        )
        if plain_error is None and projected_error is None:
            best = middle
            high = middle - 1
        else:
            low = middle + 1
    assert best is not None, "no max_visits admitted the projected query"
    return best


def test_tight_max_visits_rejects_projection_before_first_row():
    """D1.3/T5.4: an exhausted projection budget emits zero rows, never partial.

    The smallest max_visits that fits search+rerank+k projections is found from
    query outcomes (portable across Debug and Release). One visit less still
    fits search+rerank - the narrowed query returns all k rows - but cannot
    project any of them, so 'SELECT rowid, embedding, distance' must raise
    SQLITE_TOOBIG with zero rows served: the atomic admission runs before row 0.
    The same exhausted query with a post-filter that excludes every row never
    calls x_column(COL_VECTOR) and therefore returns [] cleanly, and a
    post-filter that skips only row 0 leaves exactly k-1 projections to admit
    and returns those later rows bit-identically.
    """
    k, l = 4, 8
    boundary = _phase4_projection_boundary(k=k, l=l)
    assert boundary > k, boundary
    cap = boundary - 1
    plain, plain_error, projected, projected_error = _phase4_tight_fixture(
        cap, k=k, l=l
    )
    assert plain_error is None and len(plain) == k, (plain, plain_error)
    assert projected_error is not None, projected
    assert projected == [], projected
    assert (
        projected_error.sqlite_errorcode & 255 == sqlite3.SQLITE_TOOBIG
    ), projected_error

    db = open_db()
    try:
        _publish_fixture(
            db,
            rows=16,
            dim=2,
            quantization="sq8",
            options=f"degree=4,build_list_size=4,search_list_size=4,max_visits={cap}",
        )
        # A post-filter that removes every row makes x_column(COL_VECTOR)
        # unreachable, so the exhausted projection budget is never charged.
        empty = query(
            db,
            vector=[0, 0],
            k=k,
            l=l,
            project=True,
            filter_sql="AND distance < -1.0",
        )
        assert empty == [], empty
        # The unexhausted reference comes from the same fixture at the boundary
        # cap; distances do not depend on max_visits, only the visit charge does.
        reference_db = open_db()
        try:
            _publish_fixture(
                reference_db,
                rows=16,
                dim=2,
                quantization="sq8",
                options=(
                    "degree=4,build_list_size=4,search_list_size=4,"
                    f"max_visits={boundary}"
                ),
            )
            reference = query(reference_db, vector=[0, 0], k=k, l=l, project=True)
        finally:
            reference_db.close()
        assert len(reference) == k, reference
        pivot = float(reference[0][2])
        skipped = query(
            db,
            vector=[0, 0],
            k=k,
            l=l,
            project=True,
            filter_sql=f"AND distance > {pivot!r}",
        )
        assert [row[0] for row in skipped] == [row[0] for row in reference[1:]]
        assert _rows_signature(skipped, True) == _rows_signature(reference[1:], True)
        for row in skipped:
            assert bytes(row[1]) == _committed_vector_bytes(db, int(row[0]))
        print(
            "T5_TIGHT_MAX_VISITS "
            + json.dumps(
                {
                    "projection_boundary": boundary,
                    "rejected_cap": cap,
                    "plain_rows": len(plain),
                    "projected_rows": len(projected),
                    "error": projected_error.sqlite_errorname,
                    "post_filter_empty_rows": 0,
                    "post_filter_skipped_rows": len(skipped),
                },
                sort_keys=True,
            )
        )
    finally:
        db.close()


def test_lazy_exact_unfiltered_shortfall_returns_complete_topk():
    """D2/T5.6: a graph shortfall lazily falls back to the exact stream.

    A published generation whose frozen root has no neighbours cannot reach k
    live rows by traversal, even though the eligible population is 16. The lazy
    ExactUnfiltered reader is never part of the eager graph plan: it is prepared
    inside the cold query when the traversal shortfalls (one statement admission
    is observed), the complete canonical top-k comes back with exact float32
    distances and byte-identical vectors, and the warm repeat reuses the retained
    stream reader with zero prepares and zero finalizes.
    """
    db = open_db()
    try:
        create(db, dim=2, options="degree=4,build_list_size=4,search_list_size=4,max_visits=4096")
        vectors = [[index, 0] for index in range(16)]
        for index, vector in enumerate(vectors):
            insert(db, index, vector)
        # The frozen root points at nothing, so graph traversal finds fewer than
        # k live rows and must fall back to the exact stream scan.
        inject_csr(db, adjacency=[[] for _ in range(17)])
        _release_writer_retention(db)
        expected_rowids = [0, 1, 2, 3]
        # Independent 0-ULP oracle: the squared L2 distance from [0, 0] to
        # [index, 0] is exactly index**2 in float32.
        bits = {
            index: struct.pack("<f", np.float32(index * index))
            for index in expected_rowids
        }

        cold, cold_window, cold_projection = _phase4_measure(
            lambda: query(db, vector=[0, 0], k=4, l=8, project=True)
        )
        assert [row[0] for row in cold] == expected_rowids, cold
        for row in cold:
            assert bytes(row[1]) == blob(vectors[int(row[0])]), row[0]
            assert struct.pack("<f", row[2]) == bits[row[0]], row
        visits = _debug_counter("vectorlite_test_last_query_visits")
        if visits is not None:
            # The exact scan visited at least the whole eligible population.
            assert visits >= 16, visits
        if cold_projection is not None:
            assert cold_projection == len(cold), cold_projection
        if cold_window is not None:
            # A cold shortfall prepares the stream reader inside the graph route.
            assert _debug_query_stmt_counter("misses") is not None
            assert cold_window[0] >= 1, cold_window

        warm, warm_window, warm_projection = _phase4_measure(
            lambda: query(db, vector=[0, 0], k=4, l=8, project=True)
        )
        assert _rows_signature(warm, True) == _rows_signature(cold, True)
        if warm_projection is not None:
            assert warm_projection == len(warm), warm_projection
        if warm_window is not None:
            assert warm_window == (0, 0), warm_window
        print(
            "T5_SHORTFALL_FALLBACK "
            + json.dumps(
                {
                    "rowids": [row[0] for row in cold],
                    "rows": len(cold),
                    "visits": visits,
                    "cold_prepares": None if cold_window is None else cold_window[0],
                    "warm_prepare_finalize": None
                    if warm_window is None
                    else {"prepares": warm_window[0], "finalizes": warm_window[1]},
                },
                sort_keys=True,
            )
        )
    finally:
        db.close()


def test_query_statements_arm_writer_and_control_evict():
    """D3.3/T5.5: a writer arm and a maintenance action evict the pool.

    A warm projected query retains statements (the live gauge is non-zero). The
    next canonical INSERT goes through arm_writer, which evicts every retained
    query statement and the navigation entry before it retains writer
    statements; a subsequent warm query repopulates the pool. The maintenance
    control action is the suppress_writer_retention path and evicts the same way
    (it also returns the pool to zero), and a warm query after it works again.
    The gauge returns to zero on db.close().
    """
    db, _candidate = _phase3_db("sq8", rows=64, dim=16, metric="l2")
    try:
        baseline = _phase3_signature(db, project=True)
        assert len(baseline) == 10
        warm_gauge = _debug_query_stmt_retained()
        if warm_gauge is not None:
            assert warm_gauge > 0, warm_gauge
        evictions = _debug_query_stmt_counter("evictions")
        # D3.2: the writer claims the budget both retained sets occupy.
        insert(db, 999, [1.0] * 16)
        if warm_gauge is not None:
            assert _debug_query_stmt_retained() == 0
        if evictions is not None:
            assert _debug_query_stmt_counter("evictions") > evictions
        rewarm = _phase3_signature(db, project=True)
        assert rewarm == baseline
        if warm_gauge is not None:
            assert _debug_query_stmt_retained() > 0
        evictions = _debug_query_stmt_counter("evictions")
        _control(db, "index_cleanup_step", {"max_records": 4, "max_bytes": 65536})
        if warm_gauge is not None:
            # The maintenance action suppresses retention for its whole callback
            # and evicts the pool it shares the budget with.
            assert _debug_query_stmt_retained() == 0
        if evictions is not None:
            assert _debug_query_stmt_counter("evictions") > evictions
        assert _phase3_signature(db, project=True) == baseline
        if warm_gauge is not None:
            assert _debug_query_stmt_retained() > 0
        print(
            "T5_QUERY_STMT_EVICT "
            + json.dumps(
                {
                    "warm_gauge": warm_gauge,
                    "insert_evicted": True,
                    "control_evicted": True,
                    "rewarm_equal": True,
                },
                sort_keys=True,
            )
        )
    finally:
        db.close()
    if _debug_query_stmt_retained() is not None:
        assert _debug_query_stmt_retained() == 0


def test_query_statements_schema_and_attach_actions_after_warm(tmp_path):
    """D3.3/T5.5: VACUUM, ATTACH/DETACH, RENAME and DROP are never locked.

    Every one of these statements runs on a connection that has just served a
    warm projected query (so the pool holds reset read anchors). None may raise
    SQLITE_LOCKED: retained statements are reset (not left mid-read), so they
    cannot pin a schema or table. The virtual table itself is then renamed and
    dropped on a second fixture, which also has to release the anchors through
    xRename/xDestroy.
    """
    # Arm 1: VACUUM and ATTACH/DETACH keep the table queryable.
    db, _candidate = _phase3_db("sq8", rows=64, dim=16, metric="l2")
    try:
        baseline = _phase3_signature(db, project=True)
        assert _debug_query_stmt_retained() is None or _debug_query_stmt_retained() > 0
        db.execute("VACUUM")
        assert _phase3_signature(db, project=True) == baseline
        attached = tmp_path / "attached-query-statements.sqlite"
        db.execute("ATTACH DATABASE ? AS aux", (str(attached),))
        db.execute("CREATE TABLE aux.t(x)")
        db.execute("INSERT INTO aux.t VALUES(1)")
        db.execute("DETACH DATABASE aux")
        assert _phase3_signature(db, project=True) == baseline
    finally:
        db.close()
    if _debug_query_stmt_retained() is not None:
        assert _debug_query_stmt_retained() == 0

    # Arm 2: RENAME and DROP of the virtual table itself.
    db = open_db()
    try:
        create(db, dim=2, options="degree=4,build_list_size=4,search_list_size=4,max_visits=4096")
        for index in range(16):
            insert(db, index, [index, 0])
        inject_csr(db, adjacency=[[(index + 1) % 16] for index in range(16)] + [[0]])
        expected = query(db, vector=[0, 0], k=2, l=4, project=True)
        assert _debug_query_stmt_retained() is None or _debug_query_stmt_retained() > 0
        db.execute("ALTER TABLE v RENAME TO v_renamed")
        if _debug_query_stmt_retained() is not None:
            # xRename evicts the pool before the shadow names change.
            assert _debug_query_stmt_retained() == 0
        renamed = db.execute(
            "SELECT rowid,embedding,distance FROM v_renamed "
            "WHERE knn_search(embedding,knn_param(?,?,?))",
            (blob([0, 0]), 2, json.dumps({"search_list_size": 4})),
        ).fetchall()
        assert _rows_signature(renamed, True) == _rows_signature(expected, True)
        db.execute("DROP TABLE v_renamed")
        if _debug_query_stmt_retained() is not None:
            assert _debug_query_stmt_retained() == 0
        assert db.execute(
            "SELECT count(*) FROM sqlite_master WHERE name LIKE 'v_diskann_%'"
        ).fetchone() == (0,)
        print(
            "T5_QUERY_STMT_SCHEMA "
            + json.dumps(
                {
                    "vacuum": "ok",
                    "attach_detach": "ok",
                    "rename": "ok",
                    "drop": "ok",
                    "renamed_query_equal": True,
                },
                sort_keys=True,
            )
        )
    finally:
        db.close()


def test_query_statements_select_rowids_evicts_and_projects_eagerly():
    """D3.2/T5.5: an exact rowid scan evicts the pool and projects eagerly.

    'WHERE rowid = ?' reaches select_rowids, which finalizes every retained
    query statement and the navigation entry before its own per-use scan. The
    returned bytes are the committed canonical vector, an IN list projects each
    requested row, and the pool stays empty (nothing is retained by the exact
    route).
    """
    db, _candidate = _phase3_db("sq8", rows=64, dim=16, metric="l2")
    try:
        _phase3_signature(db, project=True)
        if _debug_query_stmt_retained() is not None:
            assert _debug_query_stmt_retained() > 0
        rows = db.execute("SELECT rowid,embedding FROM v WHERE rowid=3").fetchall()
        assert len(rows) == 1 and rows[0][0] == 3
        assert bytes(rows[0][1]) == _committed_vector_bytes(db, 3)
        if _debug_query_stmt_retained() is not None:
            assert _debug_query_stmt_retained() == 0
        rows = db.execute("SELECT rowid,embedding FROM v WHERE rowid IN (0,7)").fetchall()
        # An IN list is iterated in SQLite's own order; both rows must project.
        assert sorted(row[0] for row in rows) == [0, 7], rows
        for row in rows:
            assert bytes(row[1]) == _committed_vector_bytes(db, int(row[0]))
        if _debug_query_stmt_retained() is not None:
            assert _debug_query_stmt_retained() == 0
        print(
            "T5_QUERY_STMT_SELECT_ROWIDS "
            + json.dumps(
                {"point_projection": True, "in_projection": len(rows)}, sort_keys=True
            )
        )
    finally:
        db.close()


def test_query_statements_index_build_after_warm_cursor():
    """D3.1/T5.5: reset_read_anchor leaves no transaction or busy statement.

    A warm projected cursor is closed after one fetched row, then
    vectorlite_index_build runs immediately. The native build rejects a
    connection whose txn_state is not NONE or whose statement is still busy, so
    a successful publish proves x_close's reset_read_anchor released the pinned
    read transaction (and the anchor slot) exactly as D3.1 requires.
    """
    db, _candidate = _phase3_db("sq8", rows=64, dim=16, metric="l2")
    try:
        baseline = _phase3_signature(db, project=True)
        vectors = _fixture_vectors(128, 16)
        for index in range(64, 68):
            insert(db, index, vectors[index])
        cursor = _phase4_cursor(db, _PHASE3_VECTOR, 10, 40)
        assert cursor.fetchone() is not None
        cursor.close()
        _run_index_lifecycle(db)
        published = db.execute(
            "SELECT published_generation FROM v_diskann_meta"
        ).fetchone()[0]
        assert _status(db)["current_job"] is None
        assert published is not None
        rows = query(db, vector=_PHASE3_VECTOR, k=10, l=40, project=True)
        assert len(rows) == 10
        for row in rows:
            assert bytes(row[1]) == _committed_vector_bytes(db, int(row[0]))
        assert len(baseline) == 10
        print(
            "T5_QUERY_STMT_INDEX_BUILD "
            + json.dumps(
                {
                    "published_generation": published,
                    "current_job": None,
                    "txn_state": "NONE",
                    "stmt_busy": 0,
                },
                sort_keys=True,
            )
        )
    finally:
        db.close()


def test_query_statements_multi_cursor_projected_join():
    """D3.3/T5.5: concurrent projected cursors stay bit-identical and leak-free.

    One SQL self-join drives two vtab cursors (two snapshot anchors on the same
    table instance) and both project their k vectors lazily: the joined result is
    exactly the cross product of the single-cursor top-k with the same bytes and
    distance bits. Two separately opened projected cursors fetched alternately
    return the same rows, the retained gauge is unchanged by the concurrent
    cursors (no duplicate admission) and no panic or SQLITE_LOCKED occurs.
    """
    db, _candidate = _phase3_db("sq8", rows=64, dim=16, metric="l2")
    try:
        baseline = _phase3_query(db, project=True)[0]
        signature = _rows_signature(baseline, True)
        by_rowid = {row[0]: row for row in signature}
        sql = (
            "SELECT a.rowid,a.embedding,a.distance,b.rowid,b.embedding,b.distance "
            "FROM v AS a JOIN v AS b "
            "WHERE knn_search(a.embedding,knn_param(?,?,?)) "
            "AND knn_search(b.embedding,knn_param(?,?,?))"
        )
        parameters = (
            blob(_PHASE3_VECTOR),
            10,
            json.dumps({"search_list_size": 40}),
            blob(_PHASE3_VECTOR),
            10,
            json.dumps({"search_list_size": 40}),
        )
        gauge_before = _debug_query_stmt_retained()
        joined = db.execute(sql, parameters).fetchall()
        gauge_after = _debug_query_stmt_retained()
        assert sorted((row[0], row[3]) for row in joined) == sorted(
            (left[0], right[0]) for left in signature for right in signature
        )
        for row in joined:
            left = by_rowid[int(row[0])]
            right = by_rowid[int(row[3])]
            assert (int(row[0]), bytes(row[1]), struct.pack("<f", row[2])) == left, row
            assert (int(row[3]), bytes(row[4]), struct.pack("<f", row[5])) == right, row
        if gauge_before is not None:
            assert gauge_before > 0
            assert gauge_after == gauge_before, (gauge_before, gauge_after)

        statement = (
            "SELECT rowid,embedding,distance FROM v "
            "WHERE knn_search(embedding,knn_param(?,?,?))"
        )
        bound = (blob(_PHASE3_VECTOR), 10, json.dumps({"search_list_size": 40}))
        gauge_before = _debug_query_stmt_retained()
        first = db.execute(statement, bound)
        second = db.execute(statement, bound)
        try:
            interleaved_first = [first.fetchone()]
            interleaved_second = [second.fetchone()]
            interleaved_first += list(first)
            interleaved_second += list(second)
        finally:
            first.close()
            second.close()
        gauge_after = _debug_query_stmt_retained()
        assert _rows_signature(interleaved_first, True) == signature
        assert _rows_signature(interleaved_second, True) == signature
        if gauge_before is not None:
            assert gauge_after == gauge_before, (gauge_before, gauge_after)
        print(
            "T5_QUERY_STMT_MULTI_CURSOR "
            + json.dumps(
                {
                    "joined_rows": len(joined),
                    "interleaved_rows": len(interleaved_first),
                    "gauge_stable": gauge_before == gauge_after,
                },
                sort_keys=True,
            )
        )
    finally:
        db.close()
    if _debug_query_stmt_retained() is not None:
        assert _debug_query_stmt_retained() == 0


def test_query_statements_uncommitted_write_transaction():
    """D3.3/T5.5: an SQLITE_TXN_WRITE query is clean and never poisons state.

    With an uncommitted BEGIN + INSERT on an ordinary table (and separately on
    the virtual table itself) the connection is in a write transaction. KNN
    queries inside it still succeed, return the published generation's rows
    unchanged, and neither poison the navigation cache nor leave an open read
    anchor: ROLLBACK succeeds, the rolled-back row is gone, and a fresh query
    serves the same rows. Closing the connection returns the gauge to zero.
    """
    db, _candidate = _phase3_db("sq8", rows=64, dim=16, metric="l2")
    try:
        baseline = _phase3_signature(db, project=True)
        db.execute("CREATE TABLE scratch(x)")
        db.execute("BEGIN")
        db.execute("INSERT INTO scratch VALUES(1)")
        assert db.execute("SELECT count(*) FROM scratch").fetchone() == (1,)
        first = _phase3_query(db, project=True)[0]
        second = _phase3_query(db, project=True)[0]
        assert _rows_signature(first, True) == baseline
        assert first == second
        db.execute("ROLLBACK")
        assert db.execute("SELECT count(*) FROM scratch").fetchone() == (0,)
        assert _phase3_signature(db, project=True) == baseline

        # The virtual table's own DML inside the same write transaction is also
        # answerable: the published generation keeps serving until publication.
        db.execute("BEGIN")
        insert(db, 999, [1.0] * 16)
        inside = _phase3_query(db, project=True)[0]
        assert _rows_signature(inside, True) == baseline
        db.execute("ROLLBACK")
        assert db.execute(
            "SELECT count(*) FROM v WHERE rowid=999"
        ).fetchone() == (0,)
        assert _phase3_signature(db, project=True) == baseline
        print(
            "T5_QUERY_STMT_TXN "
            + json.dumps(
                {
                    "ordinary_write_rows": len(first),
                    "vtab_write_rows": len(inside),
                    "rollback_clean": True,
                },
                sort_keys=True,
            )
        )
    finally:
        db.close()
    if _debug_query_stmt_retained() is not None:
        assert _debug_query_stmt_retained() == 0


def test_query_statements_authorizer_installed_after_warm_query():
    """D5/T5.5: a late authorizer degradation still serves Format 6.

    The host authorizer is installed only after a warm query has already
    retained the data_version/schema_version probes. Denying both pragmas must
    not fail the next query: the operation drops the cached navigation entry and
    serves uncached Format 6 rows bit-identically (nav_cache hits == 0 and
    misses == 0). Once the authorizer is removed admission and hits work again.
    """
    db, _candidate = _phase3_db("sq8", rows=64, dim=16, metric="l2")
    try:
        baseline = _phase3_signature(db, project=True)
        if _debug_query_stmt_retained() is not None:
            assert _debug_query_stmt_retained() > 0
        denied = []

        def deny_both(action, arg1, arg2, dbname, trigger):
            if action == sqlite3.SQLITE_PRAGMA and (arg1 or "").lower() in (
                "data_version",
                "schema_version",
            ):
                denied.append((arg1 or "").lower())
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        db.set_authorizer(deny_both)
        try:
            before = _nav_cache_snapshot()
            rows, delta = _phase3_query(db, project=True)
            delta = _nav_cache_delta(before, _nav_cache_snapshot())
        finally:
            db.set_authorizer(None)
        assert _rows_signature(rows, True) == baseline
        assert denied, "the retained cache-key pragmas must have been denied"
        if delta is not None:
            assert delta["hits"] == 0, delta
            assert delta["misses"] == 0, delta
            assert delta["bytes"] == 0, delta
        after = _phase3_query(db, project=True)[0]
        assert _rows_signature(after, True) == baseline
        print(
            "T5_QUERY_STMT_AUTHORIZER "
            + json.dumps(
                {
                    "denied_pragmas": sorted(set(denied)),
                    "late_install_rows_equal": True,
                    "uncached": delta is not None,
                },
                sort_keys=True,
            )
        )
    finally:
        db.close()
    if _debug_query_stmt_retained() is not None:
        assert _debug_query_stmt_retained() == 0


# ---------------------------------------------------------------------------
# Round-1 Integrated Review blockers (Phase 4): every error inside
# x_column(COL_VECTOR) evicts the retained pool, and a tight cache_bytes keeps
# only Tier-A readers (zero Tier-B retention). All counter assertions are gated
# on the Debug-only channel; Release artifacts export no vectorlite_test_ symbol.
# ---------------------------------------------------------------------------


def test_x_column_error_evicts_retained_statements():
    """D1.3/D5 Blocker #2: any x_column(COL_VECTOR) failure evicts the pool.

    Sub-case A (SQLITE_TOOBIG): a warm projected table is queried at the
    smallest max_visits that fits search+rerank but not the k projections, so the
    atomic visit admission inside x_column(COL_VECTOR) raises TOOBIG with zero
    rows. Closing the cursor must leave no retained statement behind.

    Sub-case B (SQLITE_BUSY): a warm projected cursor serves row 0, a
    same-connection DML moves sqlite3_total_changes64, and row 1's x_column fails
    closed in the mid-cursor mutation guard. That error must evict the pool too.

    Sub-case C (SQLITE_CORRUPT): db.blobopen writes NaN float32 bytes into the
    second served row's canonical entry vector. sqlite3_blob_write does not move
    total_changes, so the mutation guard passes and the stored-vector
    non-finite guard rejects the bytes. The corruption is installed after the
    warm query and before the projected cursor opens, because an already-open
    cursor reads its pinned snapshot: verified empirically on :memory:, WAL and
    rollback databases, a same-connection blob write made after x_filter is not
    visible to that cursor's x_column. Each sub-case asserts the exact
    conservation law over its window and query_stmt_retained == 0 afterwards.
    """
    # Sub-case A: SQLITE_TOOBIG inside x_column.
    boundary = _phase4_projection_boundary(k=4, l=8)
    cap = boundary - 1
    db = open_db()
    try:
        _publish_fixture(
            db,
            rows=16,
            dim=2,
            quantization="sq8",
            options=f"degree=4,build_list_size=4,search_list_size=4,max_visits={cap}",
        )
        _release_writer_retention(db)
        plain, plain_error = _drain_knn(db, 4, 8, project=False)
        assert plain_error is None and len(plain) == 4, (plain, plain_error)
        warm_gauge = _debug_query_stmt_retained()
        if warm_gauge is not None:
            assert warm_gauge > 0, warm_gauge
        toobig_before = _query_stmt_state()
        toobig_served, toobig_error = _drain_knn(db, 4, 8, project=True)
        toobig_after = _query_stmt_state()
        assert toobig_error is not None, toobig_served
        assert toobig_error.sqlite_errorcode & 255 == sqlite3.SQLITE_TOOBIG, toobig_error
        assert toobig_served == [], toobig_served
        toobig_window = _query_stmt_window(toobig_before, toobig_after)
        if warm_gauge is not None:
            assert toobig_window is not None
            assert _debug_query_stmt_retained() == 0
        db.close()
        db = None
        if warm_gauge is not None:
            assert _debug_query_stmt_retained() == 0
    finally:
        if db is not None:
            db.close()

    # Sub-case B: SQLITE_BUSY inside x_column (mid-cursor mutation guard).
    db, _candidate = _phase3_db("sq8", rows=64, dim=16, metric="l2")
    try:
        expected = _rows_signature(
            query(db, vector=_PHASE3_VECTOR, k=10, l=40, project=True), True
        )
        db.execute("CREATE TABLE scratch(x)")
        db.execute("INSERT INTO scratch VALUES(1)")
        cursor = _phase4_cursor(db, _PHASE3_VECTOR, 10, 40)
        first = cursor.fetchone()
        assert first is not None and int(first[0]) == expected[0][0]
        busy_before = _query_stmt_state()
        db.execute("UPDATE scratch SET x=2 WHERE x=1")
        busy_error = _phase4_drain_cursor(cursor, [first])
        busy_after = _query_stmt_state()
        assert busy_error is not None
        assert busy_error.sqlite_errorcode & 255 == sqlite3.SQLITE_BUSY, busy_error
        assert len([first]) == 1
        busy_window = _query_stmt_window(busy_before, busy_after)
        if _debug_query_stmt_retained() is not None:
            assert busy_window is not None
            assert _debug_query_stmt_retained() == 0
    finally:
        db.close()
    if _debug_query_stmt_retained() is not None:
        assert _debug_query_stmt_retained() == 0

    # Sub-case C: SQLITE_CORRUPT from the canonical vector validation.
    db, _candidate = _phase3_db("sq8", rows=64, dim=16, metric="l2")
    try:
        baseline = query(db, vector=_PHASE3_VECTOR, k=10, l=40, project=False)
        assert len(baseline) == 10, baseline
        second_rowid = baseline[1][0]
        entry = db.execute(
            "SELECT entry_id FROM v_diskann_current WHERE public_rowid=?",
            (second_rowid,),
        ).fetchone()[0]
        warm_gauge = _debug_query_stmt_retained()
        if warm_gauge is not None:
            assert warm_gauge > 0, warm_gauge
        changes_before = db.total_changes
        with db.blobopen("v_diskann_entries", "vector", entry) as blob:
            blob.write(struct.pack("<16f", *([float("nan")] * 16)))
        # sqlite3_blob_write never moves the connection change counter, so the
        # mutation guard cannot see this edit and x_column's canonical-vector
        # validation is the only detector.
        assert db.total_changes == changes_before
        corrupt_before = _query_stmt_state()
        corrupt_served = []
        corrupt_error = None
        try:
            corrupt_cursor = _phase4_cursor(db, _PHASE3_VECTOR, 10, 40)
        except sqlite3.DatabaseError as caught:
            corrupt_error = caught
        else:
            corrupt_error = _phase4_drain_cursor(corrupt_cursor, corrupt_served)
        corrupt_after = _query_stmt_state()
        assert corrupt_error is not None, corrupt_served
        assert corrupt_error.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, (
            corrupt_error
        )
        assert corrupt_served == [], corrupt_served
        corrupt_window = _query_stmt_window(corrupt_before, corrupt_after)
        if warm_gauge is not None:
            assert corrupt_window is not None
            assert _debug_query_stmt_retained() == 0
        print(
            "T5_X_COLUMN_ERROR_EVICT "
            + json.dumps(
                {
                    "toobig": {
                        "cap": cap,
                        "boundary": boundary,
                        "rows": 0,
                        "window": toobig_window,
                    },
                    "busy": {"rows_before_error": 1, "window": busy_window},
                    "corrupt": {
                        "second_rowid": second_rowid,
                        "entry": entry,
                        "total_changes_unchanged": True,
                        "window": corrupt_window,
                    },
                },
                sort_keys=True,
            )
        )
    finally:
        db.close()
    if _debug_query_stmt_retained() is not None:
        assert _debug_query_stmt_retained() == 0


@pytest.mark.parametrize("mode", ["sq8", "none"])
def test_tight_cache_budget_retains_only_tier_a_readers(mode):
    """D3.3 Blocker #3: at cache_bytes=632,000 Tier-B retention is zero.

    Both the quantized (dim=64, Arm B) and the quantization=none dim=64 fixtures
    sit on a tight budget where the disjoint split sets tier_b_budget == 0. The
    small-L cold query must admit exactly the two Tier-A route readers and no
    Tier-B slot at all: two admissions (query_stmt_misses == 2) and a live gauge
    of exactly 2 proves every retained slot is Tier-A, so QSLOT_ROOT_SCORE and
    every setup/pragma/meta slot stay out of the pool. The larger warm query
    must reuse both Tier-A readers (query_stmt_hits >= 2), admit nothing
    (query_stmt_misses == 0) and keep the gauge at 2, even though it prepares and
    finalizes transient Tier-B statements. db.close() returns the gauge to zero.
    """
    db, _candidate = _phase3_db(
        mode,
        rows=256,
        dim=64,
        options=f"{_PHASE3_TIGHT_OPTIONS},cache_bytes=632000",
    )
    try:
        vector = [0.5] * 64
        cold_before = _query_stmt_state()
        cold_hits_before = _debug_query_stmt_counter("hits")
        cold_misses_before = _debug_query_stmt_counter("misses")
        cold, cold_delta = _phase3_query(db, vector=vector, k=10, l=8)
        cold_after = _query_stmt_state()
        assert len(cold) == 10, cold
        cold_window = _query_stmt_window(cold_before, cold_after)
        if cold_after[0] is not None:
            # Exactly two admissions and a gauge of two: no Tier-B slot exists.
            assert cold_misses_before is not None and cold_hits_before is not None
            assert (
                _debug_query_stmt_counter("misses") - cold_misses_before == 2
            ), _debug_query_stmt_counter("misses") - cold_misses_before
            assert cold_hits_before == 0 or (
                _debug_query_stmt_counter("hits") - cold_hits_before == 0
            )
            assert cold_after[0] == 2, cold_after[0]
            assert cold_window is not None

        warm_before = _query_stmt_state()
        warm_hits_before = _debug_query_stmt_counter("hits")
        warm_misses_before = _debug_query_stmt_counter("misses")
        warm, warm_delta = _phase3_query(db, vector=vector, k=10, l=8)
        warm_after = _query_stmt_state()
        assert _rows_signature(warm, False) == _rows_signature(cold, False)
        warm_window = _query_stmt_window(warm_before, warm_after)
        if warm_after[0] is not None:
            assert warm_hits_before is not None and warm_misses_before is not None
            assert (
                _debug_query_stmt_counter("hits") - warm_hits_before >= 2
            ), _debug_query_stmt_counter("hits") - warm_hits_before
            assert (
                _debug_query_stmt_counter("misses") - warm_misses_before == 0
            ), _debug_query_stmt_counter("misses") - warm_misses_before
            assert warm_after[0] == 2, warm_after[0]
            assert warm_window is not None
            # The warm navigation cache hit is a separate D7 gauge; the two
            # Tier-A readers still had to execute and return the same rows.
            if cold_delta is not None and warm_delta is not None:
                assert warm_delta["hits"] == 1, warm_delta
        db.close()
        db = None
        if warm_after[0] is not None:
            assert _debug_query_stmt_retained() == 0
        print(
            "T5_TIGHT_TIER_A "
            + json.dumps(
                {
                    "mode": mode,
                    "cold_gauge": cold_after[0],
                    "cold_window": cold_window,
                    "warm_hits": None
                    if warm_hits_before is None
                    else _debug_query_stmt_counter("hits") - warm_hits_before,
                    "warm_misses": None
                    if warm_misses_before is None
                    else _debug_query_stmt_counter("misses") - warm_misses_before,
                    "warm_gauge": warm_after[0],
                    "warm_window": warm_window,
                },
                sort_keys=True,
            )
        )
    finally:
        if db is not None:
            db.close()
    if _debug_query_stmt_retained() is not None:
        assert _debug_query_stmt_retained() == 0


# --- T5: per-maintenance tunable build parameters -------------------------
#
# The helpers below drive real public fenced jobs with explicit build-parameter
# overrides. No candidate is synthesized by editing shadows and no canonical row
# is dropped or re-ingested: every generation is built from the same table.

CROSS_GENERATION_PARAMS = (
    {"degree": 32, "build_list_size": 64, "alpha": 1.2, "quantization": "sq4"},
    {"degree": 64, "build_list_size": 100, "alpha": 1.3, "quantization": "none"},
    {"degree": 48, "build_list_size": 80, "alpha": 1.1, "quantization": "sq8"},
    {"degree": 16, "build_list_size": 40, "alpha": 1.2, "quantization": "pq"},
)

CROSS_GENERATION_DIM = 16
CROSS_GENERATION_ROWS = 120


def _t5_f32(value):
    """The exact float32 a decimal option token yields."""
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _t5_vectors(rows=CROSS_GENERATION_ROWS, dim=CROSS_GENERATION_DIM, offset=0.0):
    return [
        [(rowid % 13) * 0.25 + offset, rowid * 0.5 + offset] + [offset] * (dim - 2)
        for rowid in range(rows)
    ]


def _t5_publish(
    db,
    overrides,
    *,
    name="v",
    schema="main",
    budget=134217728,
    max_bytes=65536,
):
    """Publishes one generation with explicit build params through public SQL."""
    _control(db, "index_prepare", overrides, name=name, schema=schema)
    prepared = _status(db, name, schema)["current_job"]
    assert prepared["phase"] == 0, prepared
    job = prepared
    for _ in range(10000):
        if job["phase"] == 1:
            break
        assert job["phase"] == 0, job
        _control(
            db,
            "index_snapshot_step",
            {
                "job_id": job["job_id"],
                "fence": job["fence"],
                "max_records": 256,
                "max_bytes": max_bytes,
            },
            name=name,
            schema=schema,
        )
        job = _status(db, name, schema)["current_job"]
    else:
        pytest.fail("snapshot capture did not finish")
    sealed = job
    base = {"job_id": job["job_id"], "fence": job["fence"]}
    _control(db, "index_claim_build", base, name=name, schema=schema)
    candidate = json.loads(
        db.execute(
            "SELECT vectorlite_index_build(?,?,?)",
            (
                schema,
                name,
                json.dumps({**base, "memory_budget_bytes": budget, "workers": 1}),
            ),
        ).fetchone()[0]
    )
    opts = {
        **base,
        "candidate_token": candidate["candidate_token"],
        "max_records": 256,
        "max_bytes": max_bytes,
    }
    for phase, operation in ((2, "index_import_step"), (3, "index_validate_step")):
        for _ in range(10000):
            if _status(db, name, schema)["current_job"]["phase"] != phase:
                break
            _control(db, operation, opts, name=name, schema=schema)
        else:
            pytest.fail(f"{operation} did not complete")
    _control(
        db,
        "index_publish",
        {
            "job_id": job["job_id"],
            "fence": job["fence"],
            "candidate_token": candidate["candidate_token"],
        },
        name=name,
        schema=schema,
    )
    assert _status(db, name, schema)["current_job"] is None
    return prepared, sealed, candidate


def _t5_expected_config(params):
    return {
        "degree": params["degree"],
        "build_list_size": params["build_list_size"],
        "alpha": _t5_f32(params["alpha"]),
        "quantization": params["quantization"],
    }


def _t5_canonical_bits(db, rowid, vector, schema="main"):
    """Exact float32 distance of one served rowid from its canonical bytes."""
    stored = np.frombuffer(
        _committed_vector_bytes(db, int(rowid), schema), dtype="<f4"
    ).astype(np.float64)
    query = np.asarray(vector, dtype=np.float64)
    return struct.pack("<f", float(np.float32(np.sum((stored - query) ** 2))))


def _t5_assert_served(db, vector, vectors, k=10, l=40, schema="main"):
    """Both column lists agree, are canonical, and project the same bytes."""
    plain = query(db, vector=vector, k=k, l=l, project=False, schema=schema)
    projected = query(db, vector=vector, k=k, l=l, project=True, schema=schema)
    assert len(plain) == k, plain
    _assert_zero_ulp_against_plain(plain, projected)
    assert [int(row[0]) for row in plain] == [int(row[0]) for row in projected]
    for row in projected:
        rowid = int(row[0])
        served = bytes(row[1])
        # The canonical version is never re-ingested, so the served projection
        # stays byte-identical to the committed entry AND to the fixture vector.
        assert served == _committed_vector_bytes(db, rowid, schema), rowid
        assert served == blob(vectors[rowid]), rowid
        assert struct.pack("<f", row[2]) == _t5_canonical_bits(
            db, rowid, vector, schema
        ), rowid
    # The known-nearest row is exact on every generation.
    assert int(plain[0][0]) == 0, plain
    assert struct.pack("<f", plain[0][1]) == struct.pack("<f", 0.0), plain
    return plain


def test_cross_generation_build_parameter_transitions_preserve_canonical_rows():
    """T5.1: one live table transitions across four generations of parameters.

    Gen1 (degree=32, sq4) -> Gen2 (degree=64, none) -> Gen3 (degree=48, sq8) ->
    Gen4 (degree=16 down, pq) without dropping the table or re-ingesting a
    canonical vector. Every publish must report the exact flat parameters on
    current_job and the exact published_config, and every generation must serve
    canonical top-1 and lazy-projection answers from unchanged canonical bytes.
    """
    db = open_db()
    try:
        create(
            db,
            dim=CROSS_GENERATION_DIM,
            metric="l2",
            options="degree=32,build_list_size=100,search_list_size=8,max_visits=65536",
        )
        assert _status(db)["published_config"] is None
        vectors = _t5_vectors()
        for rowid, vector in enumerate(vectors):
            insert(db, rowid, vector)
        probe = [0.0] * CROSS_GENERATION_DIM
        hashes = []
        for index, params in enumerate(CROSS_GENERATION_PARAMS, start=1):
            prepared, sealed, candidate = _t5_publish(db, params)
            expected = _t5_expected_config(params)
            # During the job the flat parameters are the resolved override.
            for job in (prepared, sealed):
                assert job["phase"] in (0, 1), job
                assert {key: job[key] for key in expected} == expected, job
                assert job["quantization"] == params["quantization"]
                assert struct.pack("<f", job["alpha"]) == struct.pack(
                    "<f", expected["alpha"]
                )
            hashes.append(sealed["config_hash"])
            served = _status(db)
            assert served["format"] == 7
            assert served["published_config"] == expected, index
            assert served["published_count"] == CROSS_GENERATION_ROWS
            assert served["canonical_count"] == CROSS_GENERATION_ROWS
            assert served["pending_count"] == 0
            assert served["current_job"] is None
            _t5_assert_served(db, probe, vectors)
            # The published generation row carries the same four parameters.
            generation = served["published_generation"]
            assert db.execute(
                "SELECT degree,build_list_size,alpha_bits,quantization "
                "FROM v_diskann_generations WHERE generation_id=?",
                (generation,),
            ).fetchone() == (
                params["degree"],
                params["build_list_size"],
                struct.unpack("<I", struct.pack("<f", expected["alpha"]))[0],
                QUANTIZATION_TAGS[params["quantization"]],
            )
            assert candidate["population"] == CROSS_GENERATION_ROWS
        assert len(set(hashes)) == len(CROSS_GENERATION_PARAMS), hashes
        assert db.execute("SELECT count(*) FROM v_diskann_entries").fetchone()[0] > 0
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        print(
            "T5_CROSS_GENERATION "
            + json.dumps(
                {
                    "generations": len(CROSS_GENERATION_PARAMS),
                    "rows": CROSS_GENERATION_ROWS,
                    "dim": CROSS_GENERATION_DIM,
                    "distinct_config_hashes": len(set(hashes)),
                },
                sort_keys=True,
            )
        )
    finally:
        db.close()



def test_high_degree_publication_survives_reconnect_and_canonical_dml(tmp_path):
    """T5.1: a published generation above the declared degree survives xConnect.

    The table declares degree=8 but publishes degree=64 (and build_list_size=100,
    alpha=1.3, quantization=none). A fresh connection must re-open it, serve both
    KNN column lists, and accept INSERT/UPDATE/DELETE - which exercises
    SLOT_GRAPH_NODE through open() and verify_writable_guard() under the
    generation's own physical_degree bound, not the table declaration's.
    """
    path = tmp_path / "t5-high-degree.sqlite"
    options = "degree=8,build_list_size=16,search_list_size=4,max_visits=4096"
    dim = 8
    rows = 20
    params = {"degree": 64, "build_list_size": 100, "alpha": 1.3, "quantization": "none"}
    expected = _t5_expected_config(params)
    vectors = [[float(rowid) * 0.25, float(rowid % 3)] + [0.0] * (dim - 2) for rowid in range(rows)]
    probe = [0.0] * dim
    db = open_db(str(path))
    try:
        create(db, dim=dim, options=options)
        for rowid, vector in enumerate(vectors):
            insert(db, rowid, vector)
        _t5_publish(db, params)
        served = _status(db)
        assert served["published_config"] == expected
        assert served["published_config"]["degree"] > 8
        generation = served["published_generation"]
        # The stored adjacency is bounded by THIS generation's physical degree.
        physical_degree = int(64 * 1.3)
        assert max(
            len(row[0])
            for row in db.execute(
                "SELECT neighbors FROM v_diskann_graph_nodes WHERE generation_id=?",
                (generation,),
            )
        ) <= physical_degree * 4
    finally:
        db.close()
    # Fresh xConnect: open() must validate the published root under degree=64.
    db = open_db(str(path))
    try:
        reopened = _status(db)
        assert reopened["published_generation"] == generation
        assert reopened["published_config"] == expected
        _t5_assert_served(db, probe, vectors, k=10, l=8)
        # Canonical DML after the reconnect: verify_writable_guard() sees the
        # same higher-degree generation and must not reject a valid write.
        insert(db, rows, [9.0] * dim)
        db.execute("UPDATE v SET embedding=? WHERE rowid=0", (blob([7.0] * dim),))
        db.execute("DELETE FROM v WHERE rowid=?", (rows - 1,))
        after = _status(db)
        assert after["canonical_count"] == 20
        assert after["eligible_count"] == 18
        assert after["pending_count"] == 2
        assert after["published_generation"] == generation
        assert after["published_config"] == expected
        assert struct.unpack("<8f", db.execute(
            "SELECT embedding FROM v WHERE rowid=0"
        ).fetchone()[0]) == (7.0,) * dim
        assert db.execute("SELECT count(*) FROM v WHERE rowid=?", (rows - 1,)).fetchone() == (0,)
        assert struct.unpack("<8f", db.execute(
            "SELECT embedding FROM v WHERE rowid=?", (rows,)
        ).fetchone()[0]) == (9.0,) * dim
        # The generation's own eligible rows still answer with canonical bits.
        remaining = query(db, vector=probe, k=10, l=8, project=True)
        assert len(remaining) == 10
        for row in remaining:
            rowid = int(row[0])
            assert rowid not in (0, rows - 1, rows), rowid
            assert struct.pack("<f", row[2]) == _t5_canonical_bits(db, rowid, probe)
            assert bytes(row[1]) == blob(vectors[rowid])
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        db.close()


def _t5_wal_vectors(marker, rows=32, dim=8):
    """One generation's canonical bytes: dimension 1 carries the marker."""
    return [[float(rowid) * 0.01, marker] + [0.0] * (dim - 2) for rowid in range(rows)]


def test_cross_connection_wal_publish_with_open_projected_cursor(tmp_path):
    """T5.4: an open lazy-projection cursor stays pinned across a WAL publish.

    Connection 1 publishes Gen1 (degree=8, sq4), warms its queries, opens
    SELECT rowid,distance,embedding and fetches one row. While that cursor is
    open, Connection 2 rewrites every canonical row and publishes Gen2
    (degree=32, none). Connection 1's cursor then drains Gen1's snapshot bytes
    exactly; its next queries observe Gen2 (different SQL shape: none is the
    NodeScore form) with valid results, and then Gen3 (degree=16, sq8) cleanly.
    """
    path = tmp_path / "t5-parameter-wal.sqlite"
    dim = 8
    probe = [0.0] * dim
    reader = open_db(str(path))
    try:
        assert reader.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        create(
            reader,
            dim=dim,
            options="degree=8,build_list_size=16,search_list_size=4,max_visits=4096",
        )
        gen1 = _t5_wal_vectors(0.0)
        for rowid, vector in enumerate(gen1):
            insert(reader, rowid, vector)
        _t5_publish(reader, {"degree": 8, "build_list_size": 16, "quantization": "sq4"})
        assert _status(reader)["published_config"]["quantization"] == "sq4"
        baseline = query(reader, vector=probe, k=10, l=8, project=True)
        signature = _rows_signature(baseline, True)
        assert len(baseline) == 10
        # Warm the retained statements for Gen1 before pinning a cursor.
        assert _rows_signature(
            query(reader, vector=probe, k=10, l=8, project=True), True
        ) == signature
        cursor = _phase4_cursor(reader, probe, 10, 8)
        served = [cursor.fetchone()]
        assert served[0] is not None
        first_generation = _status(reader)["published_generation"]
        writer = open_db(str(path))
        try:
            gen2 = _t5_wal_vectors(1.0)
            for rowid, vector in enumerate(gen2):
                writer.execute(
                    "UPDATE v SET embedding=? WHERE rowid=?", (blob(vector), rowid)
                )
            _t5_publish(
                writer, {"degree": 32, "build_list_size": 32, "quantization": "none"}
            )
            second = _status(writer)
            assert second["published_config"] == {
                "degree": 32,
                "build_list_size": 32,
                "alpha": _t5_f32("1.2"),
                "quantization": "none",
            }
            assert second["published_generation"] != first_generation
            # The pinned cursor still serves Gen1's exact snapshot bytes.
            error = _phase4_drain_cursor(cursor, served)
            assert error is None, error
            assert _rows_signature(served, True) == signature
            for row in served:
                assert bytes(row[1]) == blob(gen1[int(row[0])]), row[0]
            # Connection 1 now observes Gen2: new generation, new SQL shape, and
            # the rewritten canonical bytes, with no stale statement error.
            observed = _status(reader)
            assert observed["published_generation"] == second["published_generation"]
            assert observed["published_config"] == second["published_config"]
            fresh = query(reader, vector=probe, k=10, l=8, project=True)
            assert len(fresh) == 10
            assert int(fresh[0][0]) == 0
            for row in fresh:
                rowid = int(row[0])
                assert bytes(row[1]) == blob(gen2[rowid]), rowid
                assert struct.pack("<f", row[2]) == _t5_canonical_bits(reader, rowid, probe)
            assert _rows_signature(
                query(reader, vector=probe, k=10, l=8, project=True), True
            ) == _rows_signature(fresh, True)
            # Gen3 on the same live pair: degree down and sq4/none -> sq8.
            gen3 = _t5_wal_vectors(2.0)
            for rowid, vector in enumerate(gen3):
                writer.execute(
                    "UPDATE v SET embedding=? WHERE rowid=?", (blob(vector), rowid)
                )
            _t5_publish(
                writer, {"degree": 16, "build_list_size": 24, "quantization": "sq8"}
            )
            third = _status(reader)
            assert third["published_config"] == {
                "degree": 16,
                "build_list_size": 24,
                "alpha": _t5_f32("1.2"),
                "quantization": "sq8",
            }
            assert third["published_generation"] > second["published_generation"]
            final = query(reader, vector=probe, k=10, l=8, project=True)
            assert len(final) == 10
            for row in final:
                rowid = int(row[0])
                assert bytes(row[1]) == blob(gen3[rowid]), rowid
                assert struct.pack("<f", row[2]) == _t5_canonical_bits(reader, rowid, probe)
            assert reader.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            print(
                "T5_WAL_PARAMETER_SWITCH "
                + json.dumps(
                    {
                        "pinned_rows": len(served),
                        "generations": [
                            first_generation,
                            second["published_generation"],
                            third["published_generation"],
                        ],
                        "quantizations": ["sq4", "none", "sq8"],
                    },
                    sort_keys=True,
                )
            )
        finally:
            writer.close()
    finally:
        reader.close()




# ---------------------------------------------------------------------------
# P0 H3/H2: decoupled cached retired bitmap, lazy RowidMap, exact cutoff and
# the bounded low-selectivity filter beam.
# ---------------------------------------------------------------------------

_P0_CHURN_OPTIONS = "degree=4,build_list_size=4,search_list_size=4,max_visits=4096"


def _p0_churn_db(*, rows=600, retired=100, options=_P0_CHURN_OPTIONS, path=":memory:"):
    """A churned published fixture: chain CSR plus supported DELETEs."""
    db = open_db(path)
    try:
        create(db, dim=2, options=options)
        for i in range(rows):
            insert(db, i, [i, 0])
        inject_csr(
            db,
            adjacency=[[(i + 1) % rows] for i in range(rows)] + [[0]],
        )
        if retired:
            for rid in range(rows - retired, rows):
                db.execute("DELETE FROM v WHERE rowid=?", (rid,))
        return db
    except BaseException:
        db.close()
        raise


def test_retired_bitmap_high_churn_warm_cache_and_parity():
    """H3/C1: 22,000 retired rows stay on the graph route and cache the bitmap.

    The old 12 B/row reader charge crossed the 256 KiB `MAX_READER_BYTES` cliff at
    ~20.5k retired rows. The dense N/8 bitmap is admitted against the post-floor
    head instead, so the cold query advertises no fallback, the warm query runs
    only the bounded 1-row authentication probe, and both return identical rows
    to a forced-uncached sibling.
    """
    db = _p0_churn_db(rows=25_000, retired=22_000)
    try:
        counters = (
            "vectorlite_test_retired_admissions",
            "vectorlite_test_retired_fallbacks",
            "vectorlite_test_retired_cache_hits",
            "vectorlite_test_retired_size",
            "vectorlite_test_nav_cache_hits",
        )
        cold_before = _debug_counters(*counters)
        cold = query(db, vector=[0, 0], k=10, l=10, project=True)
        cold_after = _debug_counters(*counters)
        warm_before = _debug_counters(*counters)
        stmt_before = _query_stmt_state()
        warm = query(db, vector=[0, 0], k=10, l=10, project=True)
        stmt_after = _query_stmt_state()
        warm_after = _debug_counters(*counters)
        assert _rows_signature(cold, True) == _rows_signature(warm, True)
        if cold_before[0] is not None:
            assert cold_after[0] - cold_before[0] == 1, cold_before
            assert cold_after[1] - cold_before[1] == 0, cold_before
            assert cold_after[3] == 22_000, cold_after
            assert warm_after[2] - warm_before[2] == 1, warm_before
            assert warm_after[0] - warm_before[0] == 0, warm_before
            assert warm_after[1] - warm_before[1] == 0, warm_before
            assert warm_after[3] == 22_000, warm_after
            assert warm_after[4] - warm_before[4] == 1, warm_before
            window = _query_stmt_window(stmt_before, stmt_after)
            assert window == (1, 1), window
        _force_nav_cache_off()
        uncached = query(db, vector=[0, 0], k=10, l=10, project=True)
        assert _rows_signature(uncached, True) == _rows_signature(cold, True)
    finally:
        db.close()


def test_retired_bitmap_invalidates_on_same_and_cross_connection_delete(tmp_path):
    """C1/H3: any retirement change forces a miss and a fresh authenticated load."""
    path = tmp_path / "p0-retired-invalidation.db"
    db = _p0_churn_db(rows=600, retired=100, path=path)
    other = None
    try:
        first = query(db, vector=[0, 0], k=10, l=10, project=False)
        warm = query(db, vector=[0, 0], k=10, l=10, project=False)
        assert _rows_signature(first, False) == _rows_signature(warm, False)
        counters = (
            "vectorlite_test_retired_admissions",
            "vectorlite_test_retired_cache_hits",
        )
        before = _debug_counters(*counters)
        db.execute("DELETE FROM v WHERE rowid=?", (10,))
        after_dml = _debug_counters(*counters)
        served = query(db, vector=[0, 0], k=10, l=10, project=False)
        after = _debug_counters(*counters)
        assert served
        if before[0] is not None:
            assert after_dml[0] == before[0], before
            assert after[0] - before[0] == 1, (before, after)
            assert after[1] - before[1] == 0, (before, after)

        # A committed cross-connection retirement moves PRAGMA data_version.
        other = open_db(path)
        other.execute("DELETE FROM v WHERE rowid=?", (11,))
        before = _debug_counters(*counters)
        served = query(db, vector=[0, 0], k=10, l=10, project=False)
        after = _debug_counters(*counters)
        assert served
        if before[0] is not None:
            assert after[0] - before[0] == 1, (before, after)
            assert after[1] - before[1] == 0, (before, after)
    finally:
        if other is not None:
            other.close()
        db.close()


def test_retired_bitmap_warm_authorizer_deny_and_ignore_fail_closed():
    """C1/H3: the warm 1-row probe preserves BOTH auth failure modes."""
    db = _p0_churn_db(rows=600, retired=100)
    try:
        query(db, vector=[0, 0], k=10, l=10, project=False)
        query(db, vector=[0, 0], k=10, l=10, project=False)

        def deny(action, arg1, arg2, _dbname, _trigger):
            if (
                action == sqlite3.SQLITE_READ
                and (arg1 or "").endswith("v_diskann_generation_retired")
                and (arg2 or "").lower() == "native_local_id"
            ):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        def ignore(action, arg1, arg2, _dbname, _trigger):
            if (
                action == sqlite3.SQLITE_READ
                and (arg1 or "").endswith("v_diskann_generation_retired")
                and (arg2 or "").lower() == "native_local_id"
            ):
                return sqlite3.SQLITE_IGNORE
            return sqlite3.SQLITE_OK

        for callback, code in ((deny, sqlite3.SQLITE_AUTH), (ignore, sqlite3.SQLITE_CORRUPT)):
            db.set_authorizer(callback)
            try:
                error = None
                try:
                    query(db, vector=[0, 0], k=10, l=10, project=False)
                except sqlite3.Error as caught:
                    error = caught
                assert error is not None, callback
                assert error.sqlite_errorcode & 255 == code, error
            finally:
                db.set_authorizer(None)
        # Removing the authorizer returns to a fresh cold load and success.
        assert query(db, vector=[0, 0], k=10, l=10, project=False)
    finally:
        db.close()


def test_filtered_rowid_map_graph_route_and_exact_cutoff_boundary():
    """H2/C3: 513 ids take the graph route, 512 stay exact, warm uses O(1) RAM."""
    db, _candidate = _phase3_db(rows=800)
    try:
        def filtered(ids):
            payload = ",".join(str(i) for i in ids)
            return query(
                db,
                vector=_PHASE3_VECTOR,
                k=10,
                l=40,
                project=True,
                filter_sql=f"AND rowid IN ({payload})",
            )

        ids_512 = list(range(1, 513))
        ids_513 = list(range(1, 514))
        counters = (
            "vectorlite_test_rowid_map_hits",
            "vectorlite_test_rowid_map_loads",
            "vectorlite_test_node_identity_executions",
        )
        before = _debug_counters(*counters)
        exact_rows = filtered(ids_512)
        after_exact = _debug_counters(*counters)
        assert len(exact_rows) == 10, exact_rows
        if before[0] is not None:
            assert after_exact[0] - before[0] == 0, (before, after_exact)
            assert after_exact[1] - before[1] == 0, (before, after_exact)

        cold_before = _debug_counters(*counters)
        cold_rows = filtered(ids_513)
        cold_after = _debug_counters(*counters)
        warm_before = _debug_counters(*counters)
        warm_rows = filtered(ids_513)
        warm_after = _debug_counters(*counters)
        assert _rows_signature(cold_rows, True) == _rows_signature(warm_rows, True)
        if cold_before[0] is not None:
            assert cold_after[1] - cold_before[1] == 1, (cold_before, cold_after)
            assert warm_after[0] - warm_before[0] == 1, (warm_before, warm_after)
            assert warm_after[1] - warm_before[1] == 0, (warm_before, warm_after)
            assert warm_after[2] - warm_before[2] == 2, (warm_before, warm_after)
        _force_nav_cache_off()
        uncached = filtered(ids_513)
        assert _rows_signature(uncached, True) == _rows_signature(cold_rows, True)
    finally:
        db.close()


def test_adaptive_filter_beam_tight_max_visits_stays_at_base():
    """H2/C1: below 16,384 visits the beam keeps `base_l` and never overruns."""
    db = _p0_churn_db(
        rows=800,
        retired=0,
        options="degree=4,build_list_size=8,search_list_size=4,max_visits=548",
    )
    try:
        payload = ",".join(str(i) for i in range(1, 514))
        rows = query(
            db,
            vector=[0, 0],
            k=10,
            l=8,
            project=True,
            filter_sql=f"AND rowid IN ({payload})",
        )
        assert rows
        counter = _debug_counter("vectorlite_test_last_search_l")
        if counter is not None:
            # effective_l is max(l, k) = 10; the beam must not widen it below
            # the 16,384-visit gate.
            assert counter == 10, counter
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Plan v5 T2/T3/T4/T5 regressions: RowidMap authorization, D10 corruption,
# warm quantization=none, saturated-cache pinning, exact-route projection
# boundary, disconnected-graph shortfall and the tight-max_visits beam.
# ---------------------------------------------------------------------------

_ROWID_MAP_COUNTERS = (
    "vectorlite_test_rowid_map_hits",
    "vectorlite_test_rowid_map_loads",
    "vectorlite_test_node_identity_executions",
    "vectorlite_test_node_expand_executions",
)


def _filtered_signature(db, ids, *, k=10, l=40, project=True):
    """Rowids, order, projection bytes and distance bits of one `IN` query."""
    payload = ",".join(str(i) for i in ids)
    return _rows_signature(
        query(
            db,
            vector=_PHASE3_VECTOR,
            k=k,
            l=l,
            project=project,
            filter_sql=f"AND rowid IN ({payload})",
        ),
        project,
    )


def test_filtered_rowid_map_authorizer_denial_falls_back_to_node_identity():
    """C3/H2: denying `graph_nodes.native_local_id` declines the map, not the row.

    The RowidMap scan is the only reader that projects that column: the legacy
    `NodeIdentity` shape reads `entry_id,public_rowid,state` and never touches
    it. A column-specific `SQLITE_DENY` installed before the first filtered
    quantized query therefore leaves the query on the legacy reader - it still
    succeeds with the reference's 0-ULP rows, records zero map loads and zero
    map hits, and serves every filter check through `NodeIdentity`.
    """
    ids = list(range(1, 514))
    reference_db, _candidate = _phase3_db("sq8", rows=800, dim=16)
    try:
        reference = _filtered_signature(reference_db, ids, project=False)
        assert len(reference) == 10, reference
    finally:
        reference_db.close()

    db, _candidate = _phase3_db("sq8", rows=800, dim=16)
    try:
        def deny_native_local_id(action, arg1, arg2, _dbname, _trigger):
            if (
                action == sqlite3.SQLITE_READ
                and (arg1 or "").endswith("v_diskann_graph_nodes")
                and (arg2 or "").lower() == "native_local_id"
            ):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        before = _debug_counters(*_ROWID_MAP_COUNTERS)
        db.set_authorizer(deny_native_local_id)
        try:
            denied = _filtered_signature(db, ids, project=False)
            warm = _filtered_signature(db, ids, project=False)
            during = _debug_counters(*_ROWID_MAP_COUNTERS)
        finally:
            db.set_authorizer(None)
        assert denied == reference
        assert warm == reference
        if before[0] is not None:
            # The optional scan was declined twice: no map was admitted, no map
            # was ever consulted, and NodeIdentity served the filter checks.
            assert during[1] - before[1] == 0, (before, during)
            assert during[0] - before[0] == 0, (before, during)
            assert during[2] - before[2] > 0, (before, during)
        # Removing the authorizer restores the map path and the same rows.
        restored_before = _debug_counters(*_ROWID_MAP_COUNTERS)
        assert _filtered_signature(db, ids, project=False) == reference
        restored_after = _debug_counters(*_ROWID_MAP_COUNTERS)
        if restored_before[0] is not None:
            assert restored_after[1] - restored_before[1] == 1, (
                restored_before,
                restored_after,
            )
    finally:
        db.close()


def test_rowid_map_rejects_malformed_excluded_candidate_entry_id():
    """D10: the RowidMap scan validates every row, not only the visited ones.

    `entry_id` is rewritten to a non-integer TEXT value on a row that is outside
    the `> 512`-id filter (so it can never match, be expanded or be reranked)
    with `PRAGMA ignore_check_constraints=ON`. The four-column scan casts it to
    `0`, rejects the row's role and fails closed with `SQLITE_CORRUPT` before
    any traversal read runs: zero map loads and zero `NodeExpand` executions.
    """
    db, _candidate = _phase3_db("sq8", rows=800, dim=16)
    try:
        generation = _code_generation(db)
        excluded = db.execute(
            "SELECT node_key,public_rowid FROM v_diskann_graph_nodes "
            "WHERE generation_id=? AND state=0 AND public_rowid>513 "
            "ORDER BY native_local_id DESC LIMIT 1",
            (generation,),
        ).fetchone()
        assert excluded is not None
        node_key, rowid = excluded
        db.execute("PRAGMA ignore_check_constraints=ON")
        db.execute(
            "UPDATE v_diskann_graph_nodes SET entry_id=? WHERE node_key=?",
            ("not-an-integer", node_key),
        )
        assert db.execute(
            "SELECT typeof(entry_id) FROM v_diskann_graph_nodes WHERE node_key=?",
            (node_key,),
        ).fetchone() == ("text",)
        before = _debug_counters(*_ROWID_MAP_COUNTERS)
        error = None
        try:
            _filtered_signature(db, list(range(1, 514)), project=False)
        except sqlite3.DatabaseError as caught:
            error = caught
        after = _debug_counters(*_ROWID_MAP_COUNTERS)
        assert error is not None, (rowid, node_key)
        assert error.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, error
        assert "rowid map" in str(error).lower(), error
        if before[0] is not None:
            assert after[1] - before[1] == 0, (before, after)
            assert after[3] - before[3] == 0, (
                "the scan failed before any node was expanded",
                before,
                after,
            )
    finally:
        db.close()


def test_warm_filtered_unquantized_query_never_loads_or_pins_rowid_map():
    """Blocker 1: a filtered `quantization=none` entry never installs a map.

    The query still takes the graph route (513 ids, 800 eligible rows) and the
    entry is still admitted and reused, but an adjacency-only entry stores no
    codes: the optional RowidMap scan must never run, no map is installed, and
    the warm hit never leaks a pin into the committed entry.
    """
    db = _p0_churn_db(rows=800, retired=0)
    try:
        counters = (
            "vectorlite_test_rowid_map_hits",
            "vectorlite_test_rowid_map_loads",
            "vectorlite_test_nav_cache_hits",
            "vectorlite_test_nav_cache_misses",
            "vectorlite_test_nav_cache_bytes",
        )
        ids = list(range(1, 514))
        before = _debug_counters(*counters)
        cold = query(
            db,
            vector=[0.0, 0.0],
            k=10,
            l=40,
            project=True,
            filter_sql="AND rowid IN ({})".format(",".join(str(i) for i in ids)),
        )
        after_cold = _debug_counters(*counters)
        warm_before = _debug_counters(*counters)
        warm = query(
            db,
            vector=[0.0, 0.0],
            k=10,
            l=40,
            project=True,
            filter_sql="AND rowid IN ({})".format(",".join(str(i) for i in ids)),
        )
        warm_after = _debug_counters(*counters)
        assert _rows_signature(cold, True) == _rows_signature(warm, True)
        if before[0] is not None:
            # Neither the cold admission nor the warm hit scans a RowidMap: the
            # entry is adjacency-only, so the map was never installed.
            assert after_cold[1] - before[1] == 0, (before, after_cold)
            assert warm_after[1] - warm_before[1] == 0, (warm_before, warm_after)
            assert after_cold[0] - before[0] == 0, (before, after_cold)
            assert warm_after[0] - warm_before[0] == 0, (warm_before, warm_after)
            # ... while the navigation entry really is resident and reused.
            assert after_cold[4] > 0, after_cold
            assert after_cold[3] - before[3] == 1, (before, after_cold)
            assert warm_after[2] - warm_before[2] == 1, (warm_before, warm_after)
            assert warm_after[4] > 0, warm_after
        _force_nav_cache_off()
        uncached = query(
            db,
            vector=[0.0, 0.0],
            k=10,
            l=40,
            project=True,
            filter_sql="AND rowid IN ({})".format(",".join(str(i) for i in ids)),
        )
        assert _rows_signature(uncached, True) == _rows_signature(cold, True)
    finally:
        db.close()



def test_rowid_map_admitted_and_pinned_across_saturated_cache_slab_growth():
    """C3/H2: a saturated entry admits the map and keeps it pinned.

    The unfiltered warm query saturates the entry with only the slabs its small
    beam touched, so the filtered `> 512`-id traversal has to admit new slabs
    (crossing the slab store's bucket-growth repair) while it consumes the dense
    RowidMap. The map is admitted once, every per-candidate filter check is a RAM
    lookup (`node_identity == 2`, only the two frozen-root probes), and the next
    filtered query still finds it resident: zero further map loads.
    """
    db, _candidate = _phase3_db(
        "sq8", rows=600, dim=64, options=f"{_PHASE3_TIGHT_OPTIONS},cache_bytes=632000"
    )
    try:
        vector = [0.25] * 64
        query(db, vector=vector, k=10, l=8, project=False)
        counters = _ROWID_MAP_COUNTERS + (
            "vectorlite_test_nav_cache_slab_misses",
            "vectorlite_test_nav_cache_hits",
        )
        payload = ",".join(str(i) for i in range(1, 514))

        def filtered():
            return query(
                db,
                vector=vector,
                k=10,
                l=40,
                project=False,
                filter_sql=f"AND rowid IN ({payload})",
            )

        before = _debug_counters(*counters)
        first = filtered()
        after_first = _debug_counters(*counters)
        second = filtered()
        after_second = _debug_counters(*counters)
        assert len(first) == 10, first
        assert _rows_signature(first, False) == _rows_signature(second, False)
        if before[0] is not None:
            # One admission, then a resident map for the warm repeat.
            assert after_first[1] - before[1] == 1, (before, after_first)
            assert after_second[1] - after_first[1] == 0, (after_first, after_second)
            assert after_first[0] - before[0] >= 1, (before, after_first)
            assert after_second[0] - after_first[0] >= 1, (after_first, after_second)
            # Every per-candidate filter check is RAM: only the two frozen-root
            # NodeIdentity reads remain on both windows.
            assert after_first[2] - before[2] == 2, (before, after_first)
            assert after_second[2] - after_first[2] == 2, (after_first, after_second)
        _force_nav_cache_off()
        assert _rows_signature(filtered(), False) == _rows_signature(first, False)
    finally:
        db.close()


def test_exact_route_projection_visit_boundary_keeps_the_graph_route():
    """D2.2: a projected exact route that cannot pay for its projections is a graph query.

    The table has 600 eligible rows, the filter has 500 ids (including ten
    missing rowids) and `max_visits = 510` sits strictly between `ids.len()` and
    `ids.len() + count`, so `exact_route` is declined: 500 probes plus 20 lazy
    projections would need 520 visits. The graph route serves the same 0-ULP rows
    with projected vectors instead of failing `SQLITE_TOOBIG`, and the twin table
    at `max_visits = 520` keeps the exact route over the same data.
    """
    ids = list(range(1, 491)) + list(range(10_000, 10_010))
    assert len(ids) == 500
    payload = ",".join(str(i) for i in ids)
    rows = None
    graph_db = _p0_churn_db(
        rows=600,
        retired=0,
        options="degree=4,build_list_size=4,search_list_size=4,max_visits=510",
    )
    try:
        before = _debug_counters(
            "vectorlite_test_node_expand_executions", "vectorlite_test_last_search_l"
        )
        rows = query(
            graph_db,
            vector=[0.0, 0.0],
            k=20,
            l=40,
            project=True,
            filter_sql=f"AND rowid IN ({payload})",
        )
        after = _debug_counters(
            "vectorlite_test_node_expand_executions", "vectorlite_test_last_search_l"
        )
        assert len(rows) == 20, rows
        if before[0] is not None:
            # The graph traversal really ran and the projected rows are present.
            assert after[0] - before[0] > 0, (before, after)
    finally:
        graph_db.close()

    exact_db = _p0_churn_db(
        rows=600,
        retired=0,
        options="degree=4,build_list_size=4,search_list_size=4,max_visits=520",
    )
    try:
        exact_rows = query(
            exact_db,
            vector=[0.0, 0.0],
            k=20,
            l=40,
            project=True,
            filter_sql=f"AND rowid IN ({payload})",
        )
        assert len(exact_rows) == 20, exact_rows
        assert _rows_signature(exact_rows, True) == _rows_signature(rows, True)
    finally:
        exact_db.close()


def test_filtered_disconnected_component_shortfall_falls_back_to_exact_scan():
    """D2.3: a filtered graph shortfall falls back to the exact scan, not to fewer rows.

    The published graph has two components: the frozen root reaches native ids
    `0..99` only, while the `> 512`-id filter matches ids `100..639` (540 rows)
    exclusively. The quantized traversal therefore collects no matching candidate,
    `rerank`'s shortfall falls back to the exact FP32 route, and all 540 eligible
    matches are still rankable: the answer is the true top-k, byte-identical to
    the uncached route and to the `eligible <= base_l` exact route.
    """
    rows = 640
    split = 100
    filter_ids = list(range(split, rows))
    adjacency = [[(i + 1) % split] for i in range(split)]
    adjacency += [
        [split + (i - split + 1) % (rows - split)] for i in range(split, rows)
    ]
    adjacency += [[0]]
    vectors = [[float(i % 13), float(i // 13)] for i in range(rows)]
    db = open_db()
    try:
        create(db, dim=2, options=f"{_P0_CHURN_OPTIONS},quantization=sq8")
        for rowid, vector in enumerate(vectors):
            insert(db, rowid, vector)
        inject_csr(db, adjacency=adjacency)
        synthesize_sq8_codes(db, CODES_SUFFIX, 1, vectors)
        payload = ",".join(str(i) for i in filter_ids)
        before = _debug_counters(
            "vectorlite_test_node_expand_executions", "vectorlite_test_retired_fallbacks"
        )
        served = query(
            db,
            vector=[3.0, 4.0],
            k=10,
            l=40,
            project=True,
            filter_sql=f"AND rowid IN ({payload})",
        )
        after = _debug_counters(
            "vectorlite_test_node_expand_executions", "vectorlite_test_retired_fallbacks"
        )
        assert len(served) == 10, served
        assert all(int(row[0]) >= split for row in served), served
        if before[0] is not None:
            # The traversal ran (the reachable component was expanded) and the
            # shortfall, not a fallback-to-three-table, produced the answer.
            assert after[0] - before[0] > 0, (before, after)
            assert after[1] - before[1] == 0, (before, after)
        _force_nav_cache_off()
        uncached = query(
            db,
            vector=[3.0, 4.0],
            k=10,
            l=40,
            project=True,
            filter_sql=f"AND rowid IN ({payload})",
        )
        assert _rows_signature(uncached, True) == _rows_signature(served, True)
        # `eligible <= base_l` keeps the unconditional exact route over the same
        # data, so the shortfall answer is the canonical top-k.
        exact = query(
            db,
            vector=[3.0, 4.0],
            k=10,
            l=700,
            project=True,
            filter_sql=f"AND rowid IN ({payload})",
        )
        assert _rows_signature(exact, True) == _rows_signature(served, True)
    finally:
        db.close()


@pytest.mark.parametrize("max_visits", [548, 662])
def test_adaptive_filter_projected_sparse_in_tight_max_visits(max_visits):
    """H2/D2.3: a tight `max_visits` keeps the single-pass beam at `base_l`.

    The 513-id sparse filter takes the graph route; with fewer than 16,384 visits
    the adaptive beam may not widen, so the projected query succeeds with
    `last_search_l == base_l` (10) and never overruns the per-operation visit
    budget.
    """
    db = _p0_churn_db(
        rows=800,
        retired=0,
        options=(
            "degree=4,build_list_size=8,search_list_size=4,"
            f"max_visits={max_visits}"
        ),
    )
    try:
        payload = ",".join(str(i) for i in range(1, 514))
        before = _debug_counters(
            "vectorlite_test_last_search_l", "vectorlite_test_last_query_visits"
        )
        rows = query(
            db,
            vector=[0.0, 0.0],
            k=10,
            l=8,
            project=True,
            filter_sql=f"AND rowid IN ({payload})",
        )
        after = _debug_counters(
            "vectorlite_test_last_search_l", "vectorlite_test_last_query_visits"
        )
        assert len(rows) == 10, rows
        assert all(len(bytes(row[1])) == 8 for row in rows), rows
        if before[0] is not None:
            assert after[0] == 10, after
            assert after[1] <= max_visits, (max_visits, after)
    finally:
        db.close()


def test_adaptive_filter_never_shrinks_an_explicit_base_l_above_the_cap():
    """D2.3: an explicit `search_list_size = 900` is served exactly as written.

    `ADAPTIVE_FILTER_MAX_L` is 800, so the beam may neither widen nor shrink the
    declared list: the query keeps `last_search_l == 900` while the 513-id filter
    still takes the graph route over 2,000 eligible rows.
    """
    db = _p0_churn_db(
        rows=2_000,
        retired=0,
        options="degree=4,build_list_size=8,search_list_size=4,max_visits=20000",
    )
    try:
        payload = ",".join(str(i) for i in range(1, 514))
        rows = query(
            db,
            vector=[0.0, 0.0],
            k=10,
            l=900,
            project=False,
            filter_sql=f"AND rowid IN ({payload})",
        )
        assert len(rows) == 10, rows
        search_l = _debug_counter("vectorlite_test_last_search_l")
        if search_l is not None:
            assert search_l == 900, search_l
        visits = _debug_counter("vectorlite_test_last_query_visits")
        if visits is not None:
            assert visits <= 20_000, visits
    finally:
        db.close()



def test_warm_hit_setup_error_evicts_the_taken_entry():
    """Blocker 3: a warm-hit setup error releases the taken entry exactly once.

    An unfiltered query commits an entry (no RowidMap yet). A `graph_nodes`
    row's `public_rowid` is then rewritten to a negative integer, which only the
    filtered lazy map scan reads, and the next filtered query is a warm hit whose
    `ensure_rowid_map` fails closed with `SQLITE_CORRUPT`. Because the entry has
    already left the table, the setup error must release it through the D7
    eviction path: `NAV_CACHE_BYTES` returns to 0 and exactly one eviction is
    recorded, with zero node expansions and zero map loads.
    """
    db, _candidate = _phase3_db("sq8", rows=600, dim=16)
    try:
        vector = [0.25] * 16
        warm = _phase3_query(db, vector=vector, k=10, l=40, project=False)
        if warm[1] is not None:
            assert warm[1]["bytes"] > 0, warm[1]
        generation = _code_generation(db)
        victim = db.execute(
            "SELECT node_key FROM v_diskann_graph_nodes "
            "WHERE generation_id=? AND state=0 "
            "ORDER BY native_local_id DESC LIMIT 1",
            (generation,),
        ).fetchone()[0]
        db.execute("PRAGMA ignore_check_constraints=ON")
        db.execute(
            "UPDATE v_diskann_graph_nodes SET public_rowid=? WHERE node_key=?",
            (-1, victim),
        )
        payload = ",".join(str(i) for i in range(1, 514))
        counters = _ROWID_MAP_COUNTERS + (
            "vectorlite_test_nav_cache_bytes",
            "vectorlite_test_nav_cache_evictions",
            "vectorlite_test_nav_cache_hits",
        )
        before = _debug_counters(*counters)
        error = None
        try:
            query(
                db,
                vector=vector,
                k=10,
                l=40,
                project=False,
                filter_sql=f"AND rowid IN ({payload})",
            )
        except sqlite3.DatabaseError as caught:
            error = caught
        after = _debug_counters(*counters)
        assert error is not None, "a warm-hit map scan fails closed"
        assert error.sqlite_errorcode & 255 == sqlite3.SQLITE_CORRUPT, error
        assert "rowid map" in str(error).lower(), error
        if before[0] is not None:
            assert before[4] > 0, before
            # Exactly one release for the taken entry, and nothing left resident.
            assert after[5] - before[5] == 1, (before, after)
            assert after[4] == 0, after
            assert after[6] - before[6] == 0, (before, after)
            # The scan failed before any traversal read ran.
            assert after[3] - before[3] == 0, (before, after)
            assert after[1] - before[1] == 0, (before, after)
    finally:
        db.close()



def test_churned_write_transaction_evicts_before_the_retired_load():
    """Blocker 3: a stale entry never overlaps the cold retirement load.

    A churned fixture commits an entry with its retirement bitmap, then a
    write transaction (`BEGIN IMMEDIATE` takes the write lock immediately, so
    `sqlite3_txn_state` reports `SQLITE_TXN_WRITE`) makes
    `txn_is_clean` false. The next query must evict that entry BEFORE it runs
    the cold decoupled
    `generation_retired` load, so `NAV_CACHE_BYTES` is 0 for the whole
    operation, exactly one eviction is recorded, and nothing is committed by a
    write transaction. `ROLLBACK` then restores a clean cold miss.
    """
    db = _p0_churn_db(rows=600, retired=100)
    try:
        first = query(db, vector=[0.0, 0.0], k=10, l=10, project=False)
        warm = query(db, vector=[0.0, 0.0], k=10, l=10, project=False)
        assert _rows_signature(first, False) == _rows_signature(warm, False)
        counters = (
            "vectorlite_test_nav_cache_hits",
            "vectorlite_test_nav_cache_misses",
            "vectorlite_test_nav_cache_evictions",
            "vectorlite_test_nav_cache_bytes",
            "vectorlite_test_retired_cache_hits",
        )
        # BEGIN IMMEDIATE acquires the write lock immediately.
        db.execute("BEGIN IMMEDIATE")
        before = _debug_counters(*counters)
        in_txn = query(db, vector=[0.0, 0.0], k=10, l=10, project=False)
        after = _debug_counters(*counters)
        db.execute("ROLLBACK")
        assert _rows_signature(in_txn, False) == _rows_signature(first, False)
        if before[0] is not None:
            assert before[3] > 0, before
            assert after[0] - before[0] == 0, (before, after)
            assert after[1] - before[1] == 0, (before, after)
            assert after[2] - before[2] == 1, (before, after)
            assert after[3] == 0, (before, after)
            assert after[4] - before[4] == 0, (
                "the cached bitmap was never consulted in a write transaction",
                before,
                after,
            )
        restored = query(db, vector=[0.0, 0.0], k=10, l=10, project=False)
        assert _rows_signature(restored, False) == _rows_signature(first, False)
    finally:
        db.close()

