import json
import os
import sqlite3
import tempfile

import numpy as np
import pytest

from vectorlite_py.test.diskann_helpers import (
    control,
    publish,
    read_vector,
    status,
    vector,
)
from vectorlite_py.test.helpers import (
    brute_force_knn,
    get_connection,
    l2_squared,
    random_vectors,
)

DIM = 8
SCHEMA = 'main'
TABLE = 'vectors'


def create(conn, options='degree=4, build_list_size=8', metric='l2', table=TABLE):
    conn.execute(
        f'create virtual table "{table}" using vectorlite('
        f'embedding float32[{DIM}] {metric}, diskann({options}))')


def insert(conn, rowid, values, table=TABLE):
    conn.execute(
        f'insert into "{table}"(rowid, embedding) values (?, ?)',
        (rowid, vector(values))).fetchall()


def knn(conn, query, k, options=None, table=TABLE):
    if options is None:
        return conn.execute(
            f'select rowid, distance from "{table}" '
            f'where knn_search(embedding, knn_param(?, ?))',
            (vector(query), k)).fetchall()
    return conn.execute(
        f'select rowid, distance from "{table}" '
        f'where knn_search(embedding, knn_param(?, ?, ?))',
        (vector(query), k, json.dumps(options))).fetchall()


@pytest.fixture
def diskann(conn):
    create(conn)
    yield conn


@pytest.fixture
def seeded(diskann):
    vectors = random_vectors(np.random.default_rng(101), 5, DIM)
    for rowid in range(len(vectors)):
        insert(diskann, rowid, vectors[rowid])
    publish(diskann)
    return diskann, vectors


def test_pending_rows_are_readable_but_not_searchable_until_publish(diskann):
    vectors = {
        1: [1.0, 0.0] + [0.0] * (DIM - 2),
        7: [0.0, 2.0] + [0.0] * (DIM - 2),
        19: [3.0, 4.0] + [0.0] * (DIM - 2),
    }
    for rowid, values in vectors.items():
        insert(diskann, rowid, values)

    state = status(diskann)
    assert (state['format'], state['canonical_count'], state['eligible_count'],
            state['pending_count']) == (7, 3, 0, 3)
    assert state['published_generation'] is None
    assert knn(diskann, vectors[1], 3) == []
    assert read_vector(diskann.execute(
        'select embedding from vectors where rowid = 1').fetchone()[0]) == pytest.approx(
            tuple(vectors[1]), abs=1e-6)

    publish(diskann)
    state = status(diskann)
    assert state['eligible_count'] == 3
    assert state['pending_count'] == 0
    assert state['published_generation'] is not None
    published = state['published_config']
    assert published['degree'] == 4
    assert published['build_list_size'] == 8
    assert published['alpha'] == pytest.approx(1.2, abs=1e-6)
    assert published['quantization'] == 'auto'

    rows = knn(diskann, vectors[1], 3, {'search_list_size': 100})
    assert [rowid for rowid, _ in rows] == [1, 7, 19]
    assert [distance for _, distance in rows] == pytest.approx([0.0, 5.0, 20.0])
    # k greater than the published population returns every eligible row.
    assert len(knn(diskann, vectors[1], 1000, {'search_list_size': 100})) == 3


def test_cosine_declaration_normalizes_on_read_and_search(conn):
    create(conn, metric='cosine')
    raw = np.float32([3.0, 0.0, 4.0] + [0.0] * (DIM - 3))
    insert(conn, 1, raw)
    back = np.frombuffer(conn.execute(
        'select embedding from vectors where rowid = 1').fetchone()[0],
        dtype=np.float32)
    assert np.isclose(np.linalg.norm(back), 1.0, atol=1e-5)
    assert np.allclose(back, raw / np.linalg.norm(raw), atol=1e-5)

    publish(conn)
    nearest = knn(conn, raw, 1)
    assert nearest[0][0] == 1
    assert nearest[0][1] == pytest.approx(0.0, abs=1e-6)
    with pytest.raises(sqlite3.OperationalError):
        conn.execute('select rowid from vectors').fetchall()


def test_update_delete_and_insert_stay_pending_until_next_publish(diskann):
    for rowid, values in {
        1: [1.0, 0.0] + [0.0] * (DIM - 2),
        2: [0.0, 1.0] + [0.0] * (DIM - 2),
        3: [0.0, 0.0, 1.0] + [0.0] * (DIM - 3),
    }.items():
        insert(diskann, rowid, values)
    publish(diskann)

    updated = [2.0, 0.0] + [0.0] * (DIM - 2)
    diskann.execute(
        'update vectors set embedding = ? where rowid = 1', (vector(updated),))
    diskann.execute('delete from vectors where rowid = 2')
    insert(diskann, 4, [0.0, 0.0, 0.0, 2.0] + [0.0] * (DIM - 4))

    state = status(diskann)
    assert (state['canonical_count'], state['eligible_count'],
            state['pending_count']) == (3, 1, 2)
    assert state['retired_count'] == 2
    assert read_vector(diskann.execute(
        'select embedding from vectors where rowid = 1').fetchone()[0]) == pytest.approx(
            tuple(updated), abs=1e-6)
    # The old version of row 1 is hidden immediately; row 2 is deleted and the
    # freshly inserted row 4 has never been published.
    assert [rowid for rowid, _ in knn(
        diskann, [1.0, 0.0] + [0.0] * (DIM - 2), 10)] == [3]

    publish(diskann)
    nearest = knn(diskann, updated, 1, {'search_list_size': 100})
    assert nearest[0][0] == 1
    assert nearest[0][1] == pytest.approx(0.0, abs=1e-6)
    rowids = {rowid for rowid, _ in knn(diskann, updated, 10)}
    assert rowids == {1, 3, 4}


def test_transaction_and_late_failure_restore_diskann_state(diskann):
    insert(diskann, 1, [1.0] * DIM)
    insert(diskann, 7, [2.0] * DIM)
    publish(diskann)
    before = status(diskann)

    diskann.execute('begin')
    insert(diskann, 42, [3.0] * DIM)
    diskann.execute('update vectors set embedding = ? where rowid = 1',
                    (vector([4.0] * DIM),))
    diskann.execute('delete from vectors where rowid = 7')
    assert diskann.execute(
        'select rowid from vectors where rowid in (1, 7, 42) order by rowid'
    ).fetchall() == [(1,), (42,)]
    diskann.execute('rollback')
    assert status(diskann) == before

    diskann.execute(
        "create trigger fail_entry before insert on vectors_diskann_entries "
        "begin select raise(abort, 'late DiskANN entry failure'); end")
    with pytest.raises(sqlite3.DatabaseError, match='late DiskANN entry failure'):
        insert(diskann, 42, [5.0] * DIM)
    assert status(diskann) == before
    assert [rowid for rowid, _ in knn(diskann, [1.0] * DIM, 10)] == [1, 7]
    diskann.execute('drop trigger fail_entry')


def test_diskann_query_supports_rowid_filters_and_named_search(seeded):
    conn, vectors = seeded
    query = vectors[0]
    filtered = conn.execute(
        'select rowid from vectors where '
        'knn_search(embedding, knn_param(?, ?)) and rowid in (1, 2, 3)',
        (vector(query), 5)).fetchall()
    assert filtered
    assert {rowid for (rowid,) in filtered} <= {1, 2, 3}

    tuned = knn(conn, query, 5, {'search_list_size': 100})
    assert [rowid for rowid, _ in tuned] == [rowid for rowid, _ in
                                             brute_force_knn(vectors, query, 5)]
    for rowid, distance in tuned:
        assert distance == pytest.approx(
            l2_squared(query, vectors[rowid]), rel=1e-4, abs=1e-4)

    for options in (20, 0, {'ef': 10}, {'search_list_size': 0},
                    {'search_list_size': 10, 'extra': 1}, 'not-json'):
        with pytest.raises(sqlite3.OperationalError):
            knn(conn, query, 1, options)


@pytest.mark.parametrize('options', [
    '',
    'degree=4',
    'degree=4, build_list_size=8',
    'degree=4, build_list_size=8, search_list_size=16, alpha=1.2, '
    'cache_bytes=1048576, max_visits=128, quantization=none',
    'degree=4, build_list_size=8, quantization=sq8',
])
def test_documented_diskann_options_create_queryable_tables(options):
    conn = get_connection()
    try:
        create(conn, options)
        insert(conn, 1, [1.0] + [0.0] * (DIM - 1))
        publish(conn)
        assert knn(conn, [1.0] + [0.0] * (DIM - 1), 1)[0][0] == 1
    finally:
        conn.close()


@pytest.mark.parametrize('options', [
    'degree=1',
    'degree=10001',
    'degree=4, degree=8',
    'build_list_size=0',
    'search_list_size=0',
    'cache_bytes=4095',
    'max_visits=0',
    'alpha=0.9',
    'unknown=1',
])
def test_invalid_diskann_options_are_rejected_before_table_creation(conn, options):
    with pytest.raises(sqlite3.OperationalError):
        create(conn, options, table='bad')
    names = {row[0] for row in conn.execute(
        "select name from sqlite_schema where name like 'bad%'")}
    assert names == set()


@pytest.mark.parametrize('declaration', [
    f'embedding float32[{DIM}] ip, diskann()',
    f'embedding float16[{DIM}], diskann()',
    f'embedding bfloat16[{DIM}], diskann()',
])
def test_diskann_rejects_unsupported_declarations(conn, declaration):
    with pytest.raises(sqlite3.OperationalError):
        conn.execute(f'create virtual table bad using vectorlite({declaration})')
    assert not {row[0] for row in conn.execute(
        "select name from sqlite_schema where name like 'bad%'")}


def test_empty_table_can_publish_an_empty_generation(conn):
    create(conn)
    assert status(conn)['published_generation'] is None
    assert knn(conn, [1.0] * DIM, 3) == []

    publish(conn)
    state = status(conn)
    assert state['canonical_count'] == state['published_count'] == 0
    assert state['published_generation'] is not None
    assert state['published_config']['degree'] == 4

    insert(conn, 1, [1.0] * DIM)
    assert status(conn)['pending_count'] == 1
    assert knn(conn, [1.0] * DIM, 1) == []
    publish(conn)
    assert knn(conn, [1.0] * DIM, 1)[0][0] == 1


def test_explicit_control_protocol_reports_status_and_phases(conn):
    create(conn)
    insert(conn, 1, [1.0] * DIM)
    control(conn, 'index_prepare', {'degree': 8, 'quantization': 'none'})
    job = status(conn)['current_job']
    assert job['phase'] == 0
    assert (job['degree'], job['build_list_size'], job['quantization']) == (
        8, 8, 'none')
    assert status(conn)['published_config'] is None

    for _ in range(10):
        if job['phase'] != 0:
            break
        control(conn, 'index_snapshot_step', {
            'job_id': job['job_id'], 'fence': job['fence'], 'max_records': 1,
        })
        job = status(conn)['current_job']
    assert job['phase'] == 1

    ids = {'job_id': job['job_id'], 'fence': job['fence']}
    control(conn, 'index_claim_build', ids)
    candidate = json.loads(conn.execute(
        'select vectorlite_index_build(?, ?, ?)',
        (SCHEMA, TABLE, json.dumps({
            **ids, 'memory_budget_bytes': 128 * 1024 * 1024, 'workers': 1,
        })),
    ).fetchone()[0])
    assert candidate['population'] == 1

    options = {**ids, 'candidate_token': candidate['candidate_token'],
               'max_records': 1}
    for phase, operation in [(2, 'index_import_step'),
                             (3, 'index_validate_step')]:
        while status(conn)['current_job']['phase'] == phase:
            control(conn, operation, options)
    assert status(conn)['current_job']['phase'] == 4
    control(conn, 'index_publish', {
        'job_id': job['job_id'], 'fence': job['fence'],
        'candidate_token': candidate['candidate_token'],
    })
    assert status(conn)['current_job'] is None
    published = status(conn)['published_config']
    assert (published['degree'], published['build_list_size'],
            published['quantization']) == (8, 8, 'none')


def test_per_maintenance_overrides_do_not_change_declaration_defaults(conn):
    create(conn, 'degree=4, build_list_size=8')
    insert(conn, 1, [1.0] * DIM)
    publish(conn, prepare={'degree': 8, 'build_list_size': 16,
                           'quantization': 'none'})
    published = status(conn)['published_config']
    assert (published['degree'], published['build_list_size'],
            published['quantization']) == (8, 16, 'none')

    # A later job that omits the overrides inherits the CREATE declaration.
    control(conn, 'index_prepare')
    job = status(conn)['current_job']
    assert (job['degree'], job['build_list_size'], job['quantization']) == (
        4, 8, 'auto')
    control(conn, 'index_cancel', {'job_id': job['job_id'],
                                   'fence': job['fence']})
    assert status(conn)['current_job'] is None
    with pytest.raises(sqlite3.OperationalError):
        control(conn, 'index_prepare', {'degree': 1})
    assert status(conn)['current_job'] is None


def test_diskann_integer_ef_knn_param_is_accepted_then_rejected_by_search(diskann):
    insert(diskann, 1, [1.0] * DIM)
    blob = vector([1.0] * DIM)
    diskann.execute('select knn_param(?, 1, ?)', (blob, 10)).fetchone()
    with pytest.raises(
        sqlite3.OperationalError,
        match='integer ef is an HNSW option; DiskANN uses JSON search_list_size',
    ):
        diskann.execute(
            'select rowid from vectors where knn_search(embedding, knn_param(?, 1, ?))',
            (blob, 10),
        ).fetchall()


def test_python_cannot_bind_native_batch_and_save_load_are_not_supported(diskann):
    insert(diskann, 1, [1.0] * DIM)
    publish(diskann)
    before = status(diskann)

    for value in (b'not a tagged pointer', 123, None):
        with pytest.raises(sqlite3.Error):
            diskann.execute(
                "insert into vectors(operation, embedding) values ('insert_batch', ?)",
                (value,)).fetchall()
    assert status(diskann) == before

    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, 'index.bin')
        for operation in ('save', 'load'):
            with pytest.raises(
                sqlite3.OperationalError,
                match='DiskANN data persists inside SQLite; use SQLite backup instead of save/load',
            ):
                diskann.execute(
                    'insert into vectors(operation, path) values (?, ?)',
                    (operation, path)).fetchall()
        assert not os.path.exists(path)
    assert status(diskann) == before


def test_file_backed_diskann_survives_reopen_and_pending_updates():
    vectors = random_vectors(np.random.default_rng(102), 3, DIM)
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, 'vectors.db')
        conn = get_connection(path)
        try:
            assert conn.execute('pragma journal_mode=wal').fetchone()[0] == 'wal'
            create(conn)
            for rowid in range(len(vectors)):
                insert(conn, rowid, vectors[rowid])
            publish(conn)
            expected = knn(conn, vectors[0], 3, {'search_list_size': 100})
            assert expected[0][0] == 0
        finally:
            conn.close()

        conn = get_connection(path)
        try:
            assert knn(conn, vectors[0], 3, {'search_list_size': 100}) == expected
            assert status(conn)['pending_count'] == 0
            updated = np.float32(np.full(DIM, 0.25))
            conn.execute('update vectors set embedding = ? where rowid = 0',
                         (updated.tobytes(),))
            state = status(conn)
            assert (state['canonical_count'], state['pending_count']) == (3, 1)
            assert knn(conn, vectors[0], 3) != expected
            publish(conn)
            nearest = knn(conn, updated, 1)
            assert nearest[0][0] == 0
            assert nearest[0][1] == pytest.approx(0.0, abs=1e-6)
        finally:
            conn.close()
