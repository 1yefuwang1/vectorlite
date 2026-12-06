"""Deferred job protocol via real public SQL operations and explicit private artifact.

No shadow write simulates a successful build. Fault injection is clearly labelled.
Driver options are the root integration contract; unwired operations FAIL, not skip.
"""
import hashlib
import json
import os
import sqlite3
import struct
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
    return struct.pack(f"<{len(values)}f", *values)


def connect(path=":memory:", readonly=False):
    artifact_path = artifact()
    assert artifact_path.is_file(), artifact_path
    uri = f"file:{path}?mode=ro" if readonly else str(path)
    db = sqlite3.connect(uri, isolation_level=None, uri=readonly)
    db.row_factory = sqlite3.Row
    db.enable_load_extension(True)
    db.load_extension(str(artifact_path))
    return db


# The fixtures below declare degree=4, and the extension caps one adjacency blob
# at physical_degree = int(degree * 1.3) = 5 packed 4-byte ids.
DB_DEGREE_BOUND = 5


def create(db, metric="l2", schema="main", name="v", options=None):
    options = options or "degree=4,build_list_size=8"
    db.execute(f'CREATE VIRTUAL TABLE "{schema}"."{name}" USING vectorlite(embedding float32[2] {metric},diskann({options}))')


def knn(db, vector=(0, 0), k=10, search_list_size=None, filter_sql="", schema="main", name="v"):
    """Public KNN query over one deferred DiskANN table."""
    args = [blob(vector), k]
    parameter = "knn_param(?,?)"
    if search_list_size is not None:
        parameter = "knn_param(?,?,?)"
        args.append(json.dumps({"search_list_size": search_list_size}))
    return db.execute(
        f'SELECT rowid,distance FROM "{schema}"."{name}" WHERE knn_search(embedding,{parameter}) {filter_sql}',
        args,
    ).fetchall()


def canonical_topk(db, vector, k, schema="main", name="v"):
    """Brute-force top-k over canonical live rows: (rowid, f32 distance bits)."""
    rows = db.execute(
        f'SELECT c.public_rowid,e.vector FROM "{schema}"."{name}_diskann_current" c '
        f'JOIN "{schema}"."{name}_diskann_entries" e ON e.entry_id=c.entry_id'
    ).fetchall()
    query = np.asarray(vector, dtype=np.float64)
    scored = []
    for rowid, payload in rows:
        stored = np.frombuffer(payload, dtype="<f4").astype(np.float64)
        distance = float(np.sum((stored - query) ** 2))
        scored.append((distance, rowid))
    scored.sort(key=lambda item: (item[0], item[1]))
    return [(rowid, struct.pack("<f", float(np.float32(distance)))) for distance, rowid in scored[:k]]


def assert_retired_invariant(db, generation_id, schema="main", name="v"):
    """Asserts COUNT(generation_retired) == total_count - eligible_count."""
    row = db.execute(
        f'SELECT total_count,eligible_count FROM "{schema}"."{name}_diskann_generations" WHERE generation_id=?',
        (generation_id,),
    ).fetchone()
    assert row is not None
    count = db.execute(
        f'SELECT count(*) FROM "{schema}"."{name}_diskann_generation_retired" WHERE generation_id=?',
        (generation_id,),
    ).fetchone()[0]
    assert count == row[0] - row[1], (generation_id, count, tuple(row))


def retired_members(db, generation_id, schema="main", name="v"):
    """Sorted retired entry ids recorded for one generation (the D3 read set)."""
    return [
        row[0]
        for row in db.execute(
            f'SELECT entry_id FROM "{schema}"."{name}_diskann_generation_retired" '
            "WHERE generation_id=? ORDER BY entry_id",
            (generation_id,),
        )
    ]


def control(db, op, schema="main", name="v", **opts):
    if "job_id" in opts and "fence" not in opts:
        opts["fence"] = job(db, schema=schema, name=name, job_id=opts["job_id"])["fence"]
    db.execute(f'INSERT INTO "{schema}"."{name}"(operation,path) VALUES (?,?)', (op, json.dumps(opts)))


def job(db, schema="main", name="v", job_id=None):
    if job_id is None:
        job_id = db.execute(f'SELECT active_job FROM "{schema}"."{name}_diskann_meta"').fetchone()[0]
    row = db.execute(f'SELECT * FROM "{schema}"."{name}_diskann_jobs" WHERE job_id=?', (job_id,)).fetchone()
    assert row is not None
    return dict(row)


def prepare(db, **kwargs):
    control(db, "index_prepare", **kwargs)
    return job(db, **kwargs)


def snapshot(db, j, records=1, **kwargs):
    for _ in range(1000):
        if j["phase"] == 1:
            return j
        control(db, "index_snapshot_step", job_id=j["job_id"], max_records=records, max_bytes=65536, **kwargs)
        j = job(db, job_id=j["job_id"], **kwargs)
    pytest.fail("snapshot did not finish within fixture's bounded history")


def candidate(db, j, schema="main", name="v", budget=128 * 1024 * 1024):
    control(db, "index_claim_build", schema=schema, name=name, job_id=j["job_id"])
    row = db.execute("SELECT vectorlite_index_build(?,?,?)", (schema, name, json.dumps({"job_id": j["job_id"], "fence": j["fence"], "memory_budget_bytes": budget, "workers": 1}))).fetchone()
    result = json.loads(row[0])
    assert isinstance(result["candidate_token"], str)
    return result


def finish(db, j, result, records=1, publish=True, **kwargs):
    for phase, operation, cursor in [(2, "index_import_step", "import_cursor"), (3, "index_validate_step", "validation_cursor")]:
        for _ in range(1000):
            current = job(db, job_id=j["job_id"], **kwargs)
            if current["phase"] != phase:
                break
            before = current[cursor]
            control(db, operation, job_id=j["job_id"], candidate_token=result["candidate_token"], max_records=records, max_bytes=65536, **kwargs)
            after = job(db, job_id=j["job_id"], **kwargs)
            assert 0 <= after[cursor] - before <= records
        else:
            pytest.fail(f"{operation} did not complete")
    assert job(db, job_id=j["job_id"], **kwargs)["phase"] == 4
    if publish:
        control(db, "index_publish", job_id=j["job_id"], candidate_token=result["candidate_token"], **kwargs)
        assert job(db, job_id=j["job_id"], **kwargs)["phase"] == 5


def source_chain(j, rows):
    header = b"vectorlite/deferred/source-chain/v1" + j["config_hash"] + struct.pack("<QQQ", j["cutoff_revision"], j["cutoff_entry_id"], j["expected_count"])
    digest = hashlib.sha256(header).digest()
    for ordinal, entry, rowid, vector in rows:
        digest = hashlib.sha256(b"vectorlite/deferred/source-row/v1" + digest + struct.pack("<QQQQ", ordinal, entry, rowid, len(vector)) + vector).digest()
    return digest


def test_source_chain_independent_known_digest():
    # Independently computed with Node crypto SHA256, not the Rust implementation.
    j = {"config_hash": bytes([7]) * 32, "cutoff_revision": 12,
         "cutoff_entry_id": 25, "expected_count": 2}
    rows = [(0, 3, 99, bytes([0, 1, 2, 3])), (1, 8, 99, bytes([4, 5, 6, 7]))]
    assert source_chain(j, rows).hex() == "a92e10d03af8451a7c5c57a6fef1d3dac432eb34e0c162a729e7986931c64d59"


@pytest.mark.parametrize("metric", ["l2", "cosine"])
def test_cutoff_membership_original_rowids_and_resumable_chain(metric):
    db = connect()
    try:
        create(db, metric)
        # A retired gap is scanned but not emitted; N captured from canonical_count.
        db.execute("INSERT INTO v(rowid,embedding) VALUES(1,?)", (blob((1, 2)),))
        db.execute("DELETE FROM v WHERE rowid=1")
        for rowid in [0, 7, 9223372036854775807]:
            db.execute("INSERT INTO v(rowid,embedding) VALUES(?,?)", (rowid, blob((3, 4))))
        j = prepare(db)
        assert j["expected_count"] == 3 and j["cutoff_entry_id"] == 4
        assert j["source_hash"] is None
        control(db, "index_snapshot_step", job_id=j["job_id"], max_records=1, max_bytes=65536)
        first = job(db)
        assert (first["scan_entry_id"], first["captured_count"]) == (1, 0)
        # Versions retired after cutoff remain input even before they are captured.
        db.execute("UPDATE v SET embedding=? WHERE rowid=7", (blob((8, 9)),))
        db.execute("DELETE FROM v WHERE rowid=0")
        db.execute("INSERT INTO v(rowid,embedding) VALUES(0,?)", (blob((5, 6)),))
        db.execute("INSERT INTO v(rowid,embedding) VALUES(22,?)", (blob((7, 8)),))
        # GC must pin still-uncaptured cutoff versions.
        for _ in range(12):
            control(db, "index_cleanup_step", max_records=1, max_bytes=65536)
        j = snapshot(db, first)
        rows = db.execute("SELECT m.ordinal,m.entry_id,m.public_rowid,e.vector FROM v_diskann_snapshot_map m JOIN v_diskann_entries e USING(entry_id) WHERE m.job_id=? ORDER BY ordinal", (j["job_id"],)).fetchall()
        assert [tuple(r)[:3] for r in rows] == [(0, 2, 0), (1, 3, 7), (2, 4, 9223372036854775807)]
        assert j["source_hash"] == source_chain(j, rows) == j["snapshot_chain"]
        assert db.execute("SELECT source_hash FROM v_diskann_generations").fetchone()[0] == j["source_hash"]
    finally:
        db.close()


def test_capture_savepoint_rollback_and_strict_options():
    db = connect()
    try:
        create(db)
        for i in range(4):
            db.execute("INSERT INTO v(rowid,embedding) VALUES(?,?)", (i, blob((i, 1))))
        j = prepare(db)
        db.execute("BEGIN")
        db.execute("SAVEPOINT chunk")
        control(db, "index_snapshot_step", job_id=j["job_id"], max_records=2, max_bytes=65536)
        assert job(db)["captured_count"] == 2
        db.execute("ROLLBACK TO chunk")
        db.execute("RELEASE chunk")
        db.execute("COMMIT")
        assert job(db)["captured_count"] == 0
        assert db.execute("SELECT count(*) FROM v_diskann_snapshot_map").fetchone()[0] == 0
        for options in [{"max_records": 0}, {"max_records": 257}, {"max_records": True}, {"max_records": "1"}, {"max_bytes": 0}, {"unknown": 1}]:
            with pytest.raises(sqlite3.DatabaseError):
                control(db, "index_snapshot_step", job_id=j["job_id"], **options)
        assert job(db)["captured_count"] == 0
    finally:
        db.close()


@pytest.mark.parametrize("population", [0, 1, 6])
def test_real_native_candidate_import_atomic_publish_and_root(population):
    db = connect()
    try:
        create(db)
        for i in range(population):
            db.execute("INSERT INTO v(rowid,embedding) VALUES(?,?)", (i, blob((i, 1))))
        j = snapshot(db, prepare(db))
        result = candidate(db, j)
        finish(db, j, result, publish=False)
        g = dict(db.execute("SELECT * FROM v_diskann_generations WHERE generation_id=?", (j["generation_id"],)).fetchone())
        assert g["state"] == 0 and g["eligible_count"] == population
        # Format-6 eight-column node rows and 4-byte u32 neighbour ids.
        nodes = db.execute(
            "SELECT generation_id,native_local_id,entry_id,public_rowid,state,neighbors,vector,node_key "
            "FROM v_diskann_graph_nodes WHERE generation_id=? ORDER BY native_local_id",
            (j["generation_id"],),
        ).fetchall()
        assert len(nodes) == (population + 1 if population else 0)
        assert g["root_local_id"] == (population if population else None)
        assert all(node[0] == j["generation_id"] for node in nodes)
        # Compact Format-6 adjacency: whole u32 ids only.
        assert all(len(node[5]) % 4 == 0 for node in nodes)
        # D1 packing: node_key == (generation_id << 32) | native_local_id.
        assert all(node[7] == (j["generation_id"] << 32) | node[1] for node in nodes)
        if population:
            assert nodes[0][1] == 0 and nodes[0][4] == 0
            assert nodes[0][2] is not None and nodes[0][3] is not None
            assert tuple(nodes[-1])[1:5] == (population, None, None, 2)
            assert len(nodes[-1][6]) == 8
            for node in nodes:
                ids = struct.unpack(f"<{len(node[5]) // 4}I", node[5])
                assert len(ids) <= DB_DEGREE_BOUND, (node[1], ids)
                # Every neighbour id is a node of this generation (root included
                # as the frozen id N), never the owner itself, never duplicated.
                assert node[1] not in ids, (node[1], ids)
                assert len(set(ids)) == len(ids), (node[1], ids)
                assert all(target < (population + 1 if population else 0) for target in ids), (node[1], ids)
        db.execute("BEGIN")
        control(db, "index_publish", job_id=j["job_id"], candidate_token=result["candidate_token"])
        assert db.in_transaction
        assert db.execute("SELECT published_generation FROM v_diskann_meta").fetchone()[0] == j["generation_id"]
        db.execute("ROLLBACK")
        assert db.execute("SELECT published_generation FROM v_diskann_meta").fetchone()[0] is None
        assert job(db)["phase"] == 4
        # A rolled-back publication may have released RAM; explicit restart, not
        # a fake candidate inserted into SQL, is the allowed recovery.
        old = job(db)
        control(db, "index_restart", job_id=old["job_id"], fence=old["fence"], force=True)
        new = snapshot(db, job(db))
        assert new["generation_id"] > old["generation_id"] and new["fence"] > old["fence"]
        finish(db, new, candidate(db, new))
    finally:
        db.close()


def test_retirement_before_after_import_and_no_publication_reconcile():
    db = connect()
    try:
        create(db)
        for i in range(4):
            db.execute("INSERT INTO v(rowid,embedding) VALUES(?,?)", (i, blob((i, 1))))
        j = snapshot(db, prepare(db))
        result = candidate(db, j)
        pre_import_retired = db.execute(
            "SELECT entry_id FROM v_diskann_current WHERE public_rowid=0"
        ).fetchone()[0]
        db.execute("DELETE FROM v WHERE rowid=0")  # before import
        control(db, "index_import_step", job_id=j["job_id"], candidate_token=result["candidate_token"], max_records=2, max_bytes=65536)
        assert db.execute("SELECT eligible_count FROM v_diskann_generations").fetchone()[0] == 1
        imported = db.execute("SELECT import_cursor FROM v_diskann_jobs").fetchone()[0]
        if imported >= 1:
            # The pre-import retirement is import-maintained: the ineligible
            # version is a member of the generation retired set (D3 read set).
            # The count invariant is asserted only once import has completed.
            assert pre_import_retired in retired_members(db, j["generation_id"])
        db.execute("UPDATE v SET embedding=? WHERE rowid=1", (blob((30, 40)),))  # after import
        assert db.execute("SELECT eligible_count FROM v_diskann_generations").fetchone()[0] == 0
        mid_import_retired = db.execute(
            "SELECT entry_id FROM v_diskann_entries WHERE public_rowid=1 AND retired_revision IS NOT NULL"
        ).fetchone()[0]
        assert mid_import_retired in retired_members(db, j["generation_id"])
        finish(db, j, result, publish=False)
        # Import completed, so the D3 count invariant holds for the staged
        # generation even before publication.
        assert_retired_invariant(db, j["generation_id"])
        db.execute("DELETE FROM v WHERE rowid=2")  # after validation, before publish
        assert db.execute("SELECT eligible_count FROM v_diskann_generations").fetchone()[0] == 1
        control(db, "index_publish", job_id=j["job_id"], candidate_token=result["candidate_token"])
        assert db.execute("SELECT eligible_count,total_count FROM v_diskann_generations").fetchone()[:] == (1, 4)
        assert_retired_invariant(db, j["generation_id"])
    finally:
        db.close()


def test_three_phase_supported_churn_queries_match_canonical_truth():
    """D10 row 1 (real lifecycle): churn in all three retirement phases.

    A real published generation is built only through the public fenced job
    operations, so the production import-time (!eligible_now) and retire-time
    retired-row writers are the ones exercised. Supported UPDATE/DELETE churn is
    applied pre-import (after the sealed capture), mid-import (between bounded
    import steps) and post-publish. In every phase the published KNN answer must
    equal a brute-force scan of the canonical live rows (ordered rowids and
    distance bits), and the D3 retired-count invariant must hold.
    """
    options = "degree=16,build_list_size=20,search_list_size=4,max_visits=4096"
    vector = (5.5, 0)
    k = 6
    l = 8
    baseline = None
    for phase in ("pre-import", "mid-import", "post-publish"):
        db = connect()
        try:
            create(db, options=options)
            for i in range(16):
                db.execute("INSERT INTO v(rowid,embedding) VALUES(?,?)", (i, blob((i, 0))))
            j = snapshot(db, prepare(db))
            result = candidate(db, j)
            if phase == "pre-import":
                db.execute("DELETE FROM v WHERE rowid=7")
                db.execute("UPDATE v SET embedding=? WHERE rowid=3", (blob((300, 0)),))
                finish(db, j, result)
            elif phase == "mid-import":
                control(
                    db,
                    "index_import_step",
                    job_id=j["job_id"],
                    candidate_token=result["candidate_token"],
                    max_records=1,
                    max_bytes=65536,
                )
                db.execute("DELETE FROM v WHERE rowid=7")
                db.execute("UPDATE v SET embedding=? WHERE rowid=3", (blob((300, 0)),))
                finish(db, j, result)
            else:
                finish(db, j, result)
                db.execute("DELETE FROM v WHERE rowid=7")
                db.execute("UPDATE v SET embedding=? WHERE rowid=3", (blob((300, 0)),))
            assert_retired_invariant(db, j["generation_id"])
            retired = retired_members(db, j["generation_id"])
            assert len(retired) == 2, (phase, retired)
            expected = canonical_topk(db, vector, k)
            rows = knn(db, vector=vector, k=k, search_list_size=l)
            served = [(rowid, struct.pack("<f", distance)) for rowid, distance in rows]
            assert served == expected, phase
            if baseline is None:
                baseline = expected
            assert expected == baseline, phase
            print(
                "T6_JOBS_CHURN_PHASE "
                + json.dumps(
                    {"phase": phase, "rowids": [rowid for rowid, _ in expected], "retired": len(retired)},
                    sort_keys=True,
                )
            )
        finally:
            db.close()


def test_late_snapshot_sql_error_rolls_back_map_and_cursor():
    db = connect()
    try:
        create(db)
        db.execute("INSERT INTO v(rowid,embedding) VALUES(7,?)", (blob((1, 2)),))
        j = prepare(db)
        denied = []

        def authorizer(action, table, column, schema, source):
            if action == sqlite3.SQLITE_UPDATE and table == "v_diskann_jobs":
                denied.append(column)
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        db.set_authorizer(authorizer)
        try:
            with pytest.raises(sqlite3.DatabaseError) as error:
                control(db, "index_snapshot_step", job_id=j["job_id"], max_records=1, max_bytes=65536)
            assert error.value.sqlite_errorcode == sqlite3.SQLITE_AUTH
            assert denied, "must reach a real late durable progress SQL failure"
        finally:
            db.set_authorizer(None)
        assert job(db)["captured_count"] == 0
        assert db.execute("SELECT count(*) FROM v_diskann_snapshot_map").fetchone()[0] == 0
        snapshot(db, job(db))
    finally:
        db.close()


def test_claim_fence_and_build_transaction_guard():
    db = connect()
    try:
        create(db)
        db.execute("INSERT INTO v(rowid,embedding) VALUES(0,?)", (blob((1, 2)),))
        db.execute("INSERT INTO v(rowid,embedding) VALUES(1,?)", (blob((2, 3)),))
        j = snapshot(db, prepare(db))
        with pytest.raises(sqlite3.DatabaseError):
            control(db, "index_claim_build", job_id=j["job_id"], fence=j["fence"] + 1)
        assert job(db)["phase"] == 1
        control(db, "index_claim_build", job_id=j["job_id"])
        options = json.dumps({"job_id": j["job_id"], "fence": j["fence"], "memory_budget_bytes": 128 * 1024 * 1024})
        db.execute("BEGIN")
        try:
            with pytest.raises(sqlite3.Error, match="autocommit|BEGIN|transaction") as blocked:
                db.execute("SELECT vectorlite_index_build('main','v',?)", (options,)).fetchall()
            assert blocked.value.sqlite_errorcode == sqlite3.SQLITE_MISUSE
        finally:
            db.execute("ROLLBACK")
        assert job(db)["phase"] == 2
        cursor = db.execute("SELECT * FROM v_diskann_entries")
        assert cursor.fetchone() is not None
        try:
            with pytest.raises(sqlite3.Error, match="busy|cursor|statement|transaction") as blocked:
                db.execute("SELECT vectorlite_index_build('main','v',?)", (options,)).fetchall()
            assert blocked.value.sqlite_errorcode == sqlite3.SQLITE_MISUSE
        finally:
            cursor.close()
        assert job(db)["candidate_hash"] is None
    finally:
        db.close()


def test_late_import_sql_error_rolls_back_nodes_eligibility_and_cursor():
    db = connect()
    try:
        create(db)
        for i in range(3):
            db.execute("INSERT INTO v(rowid,embedding) VALUES(?,?)", (i, blob((i, 1))))
        j = snapshot(db, prepare(db))
        result = candidate(db, j)
        denied = []

        def authorizer(action, table, column, schema, source):
            if action == sqlite3.SQLITE_UPDATE and table == "v_diskann_jobs":
                denied.append(column)
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        db.set_authorizer(authorizer)
        try:
            with pytest.raises(sqlite3.Error) as error:
                control(db, "index_import_step", job_id=j["job_id"], candidate_token=result["candidate_token"], max_records=2, max_bytes=65536)
            assert error.value.sqlite_errorcode == sqlite3.SQLITE_AUTH
            assert denied
        finally:
            db.set_authorizer(None)
        assert job(db)["import_cursor"] == 0
        assert db.execute("SELECT count(*) FROM v_diskann_graph_nodes").fetchone()[0] == 0
        assert db.execute("SELECT eligible_count FROM v_diskann_generations").fetchone()[0] == 0
        finish(db, j, result)
    finally:
        db.close()


@pytest.mark.parametrize("fault", ["logical_source", "original_rowid", "nonfinite_vector"])
def test_materializer_rejects_corrupt_sealed_input_without_sql_progress(fault):
    db = connect()
    try:
        create(db)
        for i in range(3):
            db.execute("INSERT INTO v(rowid,embedding) VALUES(?,?)", (i, blob((i, 1))))
        j = snapshot(db, prepare(db))
        control(db, "index_claim_build", job_id=j["job_id"])
        # Explicit unsupported shadow corruption for fault injection only.
        if fault == "logical_source":
            db.execute("UPDATE v_diskann_entries SET vector=? WHERE entry_id=1", (blob((10, 20)),))
        elif fault == "original_rowid":
            db.execute("UPDATE v_diskann_snapshot_map SET public_rowid=55 WHERE ordinal=0")
        else:
            db.execute("UPDATE v_diskann_entries SET vector=? WHERE entry_id=1", (blob((float("nan"), 1)),))
        options = json.dumps({"job_id": j["job_id"], "fence": j["fence"], "memory_budget_bytes": 128 * 1024 * 1024})
        with pytest.raises(sqlite3.Error) as error:
            db.execute("SELECT vectorlite_index_build('main','v',?)", (options,)).fetchall()
        assert error.value.sqlite_errorcode == sqlite3.SQLITE_CORRUPT
        current = job(db)
        assert current["phase"] == 2 and current["import_cursor"] == 0 and current["candidate_hash"] is None
        assert db.execute("SELECT count(*) FROM v_diskann_graph_nodes").fetchone()[0] == 0
    finally:
        db.close()


def test_progressive_validation_compares_ordered_native_adjacency():
    db = connect()
    try:
        create(db)
        for i in range(6):
            db.execute("INSERT INTO v(rowid,embedding) VALUES(?,?)", (i, blob((i, 1))))
        j = snapshot(db, prepare(db))
        result = candidate(db, j)
        # Format 6 imports node units and quantization code units as separate
        # bounded chunks, so drive the phase to completion first.
        for _ in range(10000):
            if job(db)["phase"] != 2:
                break
            control(db, "index_import_step", job_id=j["job_id"], candidate_token=result["candidate_token"], max_records=256, max_bytes=65536)
        else:
            pytest.fail("import did not complete")
        assert job(db)["phase"] == 3 and job(db)["validation_cursor"] == 0
        original = db.execute("SELECT neighbors FROM v_diskann_graph_nodes WHERE native_local_id=0").fetchone()[0]
        # Format-6 adjacency is packed 4-byte u32 native ids; at least two ids
        # are needed so the reversal below is a genuine ordering change.
        assert len(original) >= 8, "fixture must exercise native adjacency ordering"
        # Reverse the 4-byte id order while keeping every id valid and in range:
        # same ids, degree and range, different native order, so only the ordered
        # comparison can reject it.
        slots = [original[offset : offset + 4] for offset in range(0, len(original), 4)]
        changed = b"".join(reversed(slots))
        assert changed != original
        # Same valid degree/range/IDs but different native order: fault injection.
        db.execute("UPDATE v_diskann_graph_nodes SET neighbors=? WHERE native_local_id=0", (changed,))
        with pytest.raises(sqlite3.Error) as error:
            control(db, "index_validate_step", job_id=j["job_id"], candidate_token=result["candidate_token"], max_records=1, max_bytes=65536)
        assert error.value.sqlite_errorcode == sqlite3.SQLITE_CORRUPT
        assert job(db)["validation_cursor"] == 0 and job(db)["phase"] == 3
        db.execute("UPDATE v_diskann_graph_nodes SET neighbors=? WHERE native_local_id=0", (original,))
        finish(db, j, result)
    finally:
        db.close()


def test_gc_bounded_data_rows_actual_retired_count_and_published_navigation():
    db = connect()
    try:
        create(db)
        for i in range(6):
            db.execute("INSERT INTO v(rowid,embedding) VALUES(?,?)", (i, blob((i, 1))))
        old = snapshot(db, prepare(db))
        finish(db, old, candidate(db, old))
        db.execute("DELETE FROM v WHERE rowid=0")
        # Retired entry remains needed by the raw published navigation graph.
        for _ in range(10):
            control(db, "index_cleanup_step", max_records=1, max_bytes=65536)
        assert db.execute("SELECT count(*) FROM v_diskann_entries WHERE entry_id=1").fetchone()[0] == 1
        assert db.execute("SELECT retired_count FROM v_diskann_meta").fetchone()[0] == 1
        new = snapshot(db, prepare(db))
        finish(db, new, candidate(db, new))

        def counts():
            return tuple(db.execute(f"SELECT count(*) FROM v_diskann_{table}").fetchone()[0] for table in ["graph_nodes", "snapshot_map", "generation_retired", "entries"])

        for _ in range(60):
            before = counts()
            control(db, "index_cleanup_step", max_records=1, max_bytes=65536)
            after = counts()
            assert sum(a - b for a, b in zip(before, after)) <= 1
            assert db.execute("SELECT retired_count FROM v_diskann_meta").fetchone()[0] == db.execute("SELECT count(*) FROM v_diskann_entries WHERE retired_revision IS NOT NULL").fetchone()[0]
        assert db.execute("SELECT count(*) FROM v_diskann_generations WHERE state=2").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM v_diskann_entries WHERE entry_id=1").fetchone()[0] == 0
        assert db.execute("SELECT retired_count FROM v_diskann_meta").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM v_diskann_graph_nodes WHERE generation_id=?", (new["generation_id"],)).fetchone()[0] == 6
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        db.close()


def test_readonly_reopen_status_and_explicit_fresh_takeover(tmp_path):
    path = tmp_path / "jobs.db"
    db = connect(path)
    try:
        create(db)
        db.execute("INSERT INTO v(rowid,embedding) VALUES(7,?)", (blob((1, 2)),))
        old = snapshot(db, prepare(db))
        candidate(db, old)
        old = job(db)
    finally:
        db.close()  # candidate RAM lost; durable snapshot retained
    ro = connect(path, readonly=True)
    try:
        before = tuple(ro.execute("SELECT * FROM v_diskann_jobs").fetchone())
        status = json.loads(ro.execute("SELECT vectorlite_index_status('main','v')").fetchone()[0])
        assert isinstance(status, dict)
        assert tuple(ro.execute("SELECT * FROM v_diskann_jobs").fetchone()) == before
    finally:
        ro.close()
    db = connect(path)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            control(db, "index_claim_build", job_id=old["job_id"])
        control(db, "index_restart", job_id=old["job_id"], fence=old["fence"], force=True)
        new = snapshot(db, job(db))
        assert new["job_id"] > old["job_id"] and new["generation_id"] > old["generation_id"] and new["fence"] > old["fence"]
        finish(db, new, candidate(db, new))
        for _ in range(30):
            control(db, "index_cleanup_step", max_records=1, max_bytes=65536)
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert db.execute("SELECT count(*) FROM v_diskann_generations WHERE state=2").fetchone()[0] == 0
    finally:
        db.close()


@pytest.mark.parametrize("mode,kind", [("auto", 1), ("sq4", 3)])
def test_candidate_cursor_bounds_cover_sq4_code_units(mode, kind):
    """T3/D5: the SQ4 plan's code units are bounded exactly like SQ8's.

    With six 2D rows the SQ4 stride is one byte (one nibble per dimension), so the
    plan is still header + one parameter chunk + one code slab. The candidate
    cursor must walk all of them and land exactly on total_units, and the stored
    header must carry the SQ4 effective kind with a reserved-zero code checksum.
    """
    db = connect()
    try:
        create(db, options=f"degree=4,build_list_size=8,quantization={mode}")
        for index in range(6):
            db.execute("INSERT INTO v(rowid,embedding) VALUES(?,?)", (index, blob((index, 1))))
        j = snapshot(db, prepare(db))
        result = candidate(db, j)
        assert result["effective_quantizer"] == kind, result
        assert result["node_count"] == 7, result
        assert result["code_row_count"] == 3, result
        finish(db, j, result, publish=False)
        row = job(db, job_id=j["job_id"])
        assert row["import_cursor"] == result["total_units"]
        assert row["validation_cursor"] == result["total_units"]
        assert (
            db.execute("SELECT count(*) FROM v_diskann_generation_codes").fetchone()[0]
            == result["code_row_count"]
        )
        payload = db.execute(
            "SELECT payload FROM v_diskann_generation_codes WHERE slab_id=0"
        ).fetchone()[0]
        header = struct.unpack("<4sBBBBIIIIIIHHIQQ", payload[:56])
        assert header[1] == 2, header  # header_version
        assert header[2] == kind, header  # effective_kind
        # code_stride, vectors_per_slab: 1 byte per vector, 3840 vectors per slab.
        assert header[7] == (1 if kind == 3 else 2), header
        assert header[8] == (3840 if kind == 3 else 1920), header
        assert header[15] == 0, header  # reserved codes_hash64
    finally:
        db.close()


def test_candidate_cursor_bounds_cover_node_and_code_units():
    """T3: total_units = node_count + code_row_count bounds both cursors.

    The bounded import walks node units first and then quantization code units, so
    the completion cursors land exactly on total_units and a forged cursor one past
    the plan's max_units is rejected as stale before any shadow row is written.
    """
    db = connect()
    try:
        create(db)
        for index in range(6):
            db.execute("INSERT INTO v(rowid,embedding) VALUES(?,?)", (index, blob((index, 1))))
        j = snapshot(db, prepare(db))
        result = candidate(db, j)
        assert result["node_count"] == 7, result
        assert result["code_row_count"] == 3, result
        assert result["total_units"] == result["node_count"] + result["code_row_count"]
        # Node units drain before any code row exists.
        control(
            db,
            "index_import_step",
            job_id=j["job_id"],
            candidate_token=result["candidate_token"],
            max_records=4,
            max_bytes=65536,
        )
        assert job(db, job_id=j["job_id"])["import_cursor"] == 4
        assert db.execute("SELECT count(*) FROM v_diskann_generation_codes").fetchone()[0] == 0
        finish(db, j, result, publish=False)
        row = job(db, job_id=j["job_id"])
        assert row["import_cursor"] == result["total_units"]
        assert row["validation_cursor"] == result["total_units"]
        assert (
            db.execute("SELECT count(*) FROM v_diskann_generation_codes").fetchone()[0]
            == result["code_row_count"]
        )
        assert (
            db.execute("SELECT count(*) FROM v_diskann_graph_nodes").fetchone()[0]
            == result["node_count"]
        )
        # A forged cursor past the plan's max_units is stale, never a valid resume.
        control(db, "index_restart", job_id=j["job_id"], fence=j["fence"], force=True)
        restarted = job(db)
        assert restarted["phase"] == 0
        db.execute("PRAGMA ignore_check_constraints=ON")
        db.execute(
            "UPDATE v_diskann_jobs SET import_cursor=? WHERE job_id=?",
            (result["total_units"] + 5, restarted["job_id"]),
        )
        with pytest.raises(sqlite3.DatabaseError) as error:
            control(
                db,
                "index_snapshot_step",
                job_id=restarted["job_id"],
                fence=restarted["fence"],
                max_records=4,
                max_bytes=65536,
            )
        # The forged cursor is a direct shadow edit, so the durable job identity
        # check fails closed with SQLITE_CORRUPT before any progress is written.
        assert error.value.sqlite_errorcode == sqlite3.SQLITE_CORRUPT, error.value
    finally:
        db.close()


# --- T5: per-maintenance tunable build parameters -------------------------


def t5_prepare(db, **params):
    """Starts one job with explicit build-parameter overrides."""
    control(db, "index_prepare", **params)
    return job(db)


def build_param_tuple(record):
    return (
        record["degree"],
        record["build_list_size"],
        record["alpha_bits"],
        record["quantization"],
        record["config_hash"],
    )


def test_claim_build_rejects_split_tampered_job_and_generation_config():
    """T5.5: the claim fence cross-checks the job and candidate generation.

    Two independently valid (build params, config_hash) pairs exist for the same
    table: the sealed job carries degree=8 and the candidate generation is
    tampered to degree=16 with degree=16's own matching hash. Each row is
    self-consistent, so only the claim cross-check can reject it - and it must
    reject it BEFORE mutating phase or owner_nonce.
    """
    db = connect()
    try:
        create(db)
        for rowid in range(4):
            db.execute(
                "INSERT INTO v(rowid,embedding) VALUES(?,?)", (rowid, blob((rowid, 1)))
            )
        # Capture a self-consistent degree=16 pair from a throwaway job.
        sixteen = t5_prepare(db, degree=16, build_list_size=8)
        assert sixteen["degree"] == 16 and sixteen["build_list_size"] == 8
        control(db, "index_cancel", job_id=sixteen["job_id"])
        # The sealed job describes degree=8 with its own matching hash.
        sealed = snapshot(db, t5_prepare(db, degree=8, build_list_size=8))
        assert sealed["phase"] == 1 and sealed["owner_nonce"] is None
        assert sealed["degree"] == 8
        assert sealed["config_hash"] != sixteen["config_hash"]
        # Corruption injection: move ONLY the candidate generation to the other
        # individually valid pair. Its own config_hash still matches its columns.
        db.execute("PRAGMA ignore_check_constraints=ON")
        db.execute(
            "UPDATE v_diskann_generations SET degree=?,build_list_size=?,"
            "alpha_bits=?,quantization=?,config_hash=? WHERE generation_id=?",
            (
                sixteen["degree"],
                sixteen["build_list_size"],
                sixteen["alpha_bits"],
                sixteen["quantization"],
                sixteen["config_hash"],
                sealed["generation_id"],
            ),
        )
        generation_row = tuple(db.execute("SELECT * FROM v_diskann_generations"))
        job_row = tuple(db.execute("SELECT * FROM v_diskann_jobs"))
        meta_row = tuple(db.execute("SELECT * FROM v_diskann_meta"))
        with pytest.raises(sqlite3.DatabaseError) as error:
            control(db, "index_claim_build", job_id=sealed["job_id"])
        assert error.value.sqlite_errorcode == sqlite3.SQLITE_CORRUPT, error.value
        # Zero state mutation: the phase never advanced and no owner was claimed.
        after = job(db, job_id=sealed["job_id"])
        assert after["phase"] == 1
        assert after["owner_nonce"] is None
        assert build_param_tuple(after) == build_param_tuple(sealed)
        assert tuple(db.execute("SELECT * FROM v_diskann_generations")) == generation_row
        assert tuple(db.execute("SELECT * FROM v_diskann_jobs")) == job_row
        assert tuple(db.execute("SELECT * FROM v_diskann_meta")) == meta_row
    finally:
        db.close()


def test_mixed_degree_retired_generation_cleanup_uses_each_degree():
    """T5.6: GC sizes each retired generation by ITS OWN physical degree.

    Gen1 is degree=1000 (physical 1300, per = 1300*4 + 8 + 96 = 5304), Gen2 is
    degree=8 (physical 10, per = the 3936 slab floor) and Gen3 (degree=16) stays
    published. cleanup_step(max_bytes=4500) must fail closed on Gen1 because
    4500 < 5304, then reclaim Gen1 at 6000, and finally reclaim Gen2 at the same
    4500 because 4500 >= 3936. Gen3 remains published and queryable throughout.
    """
    db = connect()
    try:
        create(
            db,
            options="degree=8,build_list_size=16,search_list_size=4,"
            "max_visits=4096,cache_bytes=536870912",
        )
        vectors = [[float(rowid), 0.0] for rowid in range(12)]
        for rowid, vector in enumerate(vectors):
            db.execute(
                "INSERT INTO v(rowid,embedding) VALUES(?,?)", (rowid, blob(vector))
            )

        def republish(**params):
            for rowid, vector in enumerate(vectors):
                db.execute(
                    "UPDATE v SET embedding=? WHERE rowid=?", (blob(vector), rowid)
                )
            j = snapshot(db, t5_prepare(db, **params))
            finish(db, j, candidate(db, j, budget=536870912))
            return j

        first = republish(degree=1000, build_list_size=200)
        second = republish(degree=8, build_list_size=16)
        third = republish(degree=16, build_list_size=40)
        assert (first["generation_id"], second["generation_id"], third["generation_id"]) == (1, 2, 3)
        # The two retired generations sit on opposite sides of the slab floor.
        def per(degree):
            return max(int(degree * 1.3) * 4 + 2 * 4 + 96, 3840 + 96)

        assert per(1000) == 5304 and per(8) == 3936 and per(16) == 3936
        assert [
            tuple(row)
            for row in db.execute(
                "SELECT generation_id,state,degree FROM v_diskann_generations "
                "ORDER BY generation_id"
            )
        ] == [(1, 2, 1000), (2, 2, 8), (3, 1, 16)]
        assert db.execute(
            "SELECT published_generation FROM v_diskann_meta"
        ).fetchone()[0] == third["generation_id"]

        def generations():
            return [
                tuple(row)
                for row in db.execute(
                    "SELECT generation_id,state FROM v_diskann_generations "
                    "ORDER BY generation_id"
                )
            ]

        def served_rowids():
            return [row[0] for row in knn(db, vector=(0.0, 0.0), k=3, search_list_size=4)]

        assert len(served_rowids()) == 3
        # 4500 < 5304: the high-degree retired generation is rejected fail-closed.
        with pytest.raises(sqlite3.DatabaseError) as error:
            control(db, "index_cleanup_step", max_records=1, max_bytes=4500)
        assert error.value.sqlite_errorcode == sqlite3.SQLITE_TOOBIG, error.value
        assert "cleanup byte budget below one record" in str(error.value)
        assert generations() == [(1, 2), (2, 2), (3, 1)]
        assert len(served_rowids()) == 3
        # 6000 >= 5304: Gen1 alone is reclaimed, Gen2 stays retired.
        for _ in range(60):
            control(db, "index_cleanup_step", max_records=1, max_bytes=6000)
            if db.execute(
                "SELECT count(*) FROM v_diskann_generations WHERE generation_id=1"
            ).fetchone()[0] == 0:
                break
        else:
            pytest.fail("Gen1 was not reclaimed at max_bytes=6000")
        assert generations() == [(2, 2), (3, 1)]
        assert db.execute(
            "SELECT published_generation FROM v_diskann_meta"
        ).fetchone()[0] == 3
        assert len(served_rowids()) == 3
        # 4500 >= 3936: the low-degree retired generation is reclaimed at the
        # budget that just failed on Gen1.
        for _ in range(120):
            control(db, "index_cleanup_step", max_records=1, max_bytes=4500)
            if db.execute(
                "SELECT count(*) FROM v_diskann_generations WHERE state=2"
            ).fetchone()[0] == 0:
                break
        else:
            pytest.fail("Gen2 was not reclaimed at max_bytes=4500")
        assert generations() == [(3, 1)]
        assert db.execute(
            "SELECT published_generation FROM v_diskann_meta"
        ).fetchone()[0] == 3
        assert tuple(
            db.execute(
                "SELECT degree,quantization FROM v_diskann_generations "
                "WHERE generation_id=3"
            ).fetchone()
        ) == (16, 0)
        assert len(served_rowids()) == 3
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        db.close()

