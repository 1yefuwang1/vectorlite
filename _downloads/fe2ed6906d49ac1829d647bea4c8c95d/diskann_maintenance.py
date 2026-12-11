import json
import os
import sqlite3
import tempfile

import numpy as np
import vectorlite_py

"""
Explicit DiskANN maintenance for a file-backed SQLite database.

The maintenance protocol is ordinary SQL issued by your application. This
example prints each phase and shows a per-job graph-build override, which lets
you tune DiskANN's degree/build_list_size/alpha/quantization without dropping
the table or re-ingesting canonical vectors.
"""

DIM = 8
NUM_ELEMENTS = 64
TABLE = 'vectors'
SCHEMA = 'main'
BUILD_BUDGET = 128 * 1024 * 1024


def vector(values):
    return np.float32(values).tobytes()


def status(conn):
    return json.loads(conn.execute(
        'select vectorlite_index_status(?, ?)', (SCHEMA, TABLE)).fetchone()[0])


def control(conn, operation, options=None):
    conn.execute(
        f'insert into {TABLE}(operation, path) values (?, ?)',
        (operation, json.dumps({} if options is None else options)),
    ).fetchall()


def maintain(conn, prepare=None):
    print('publish: index_prepare', prepare or {})
    control(conn, 'index_prepare', prepare)
    job = status(conn)['current_job']
    while job['phase'] == 0:
        control(conn, 'index_snapshot_step', {
            'job_id': job['job_id'], 'fence': job['fence'], 'max_records': 64,
        })
        job = status(conn)['current_job']
        print('  snapshot phase:', job['phase'])

    ids = {'job_id': job['job_id'], 'fence': job['fence']}
    control(conn, 'index_claim_build', ids)
    candidate = json.loads(conn.execute(
        'select vectorlite_index_build(?, ?, ?)',
        (SCHEMA, TABLE, json.dumps({
            **ids, 'memory_budget_bytes': BUILD_BUDGET, 'workers': 1,
        })),
    ).fetchone()[0])
    print('  built candidate:',
          {key: candidate[key] for key in
           ('population', 'node_count', 'code_row_count', 'total_units')})

    options = {**ids, 'candidate_token': candidate['candidate_token'],
               'max_records': 64}
    for phase, operation in [(2, 'index_import_step'),
                             (3, 'index_validate_step')]:
        while status(conn)['current_job']['phase'] == phase:
            control(conn, operation, options)
        print(f'  {operation} complete')

    control(conn, 'index_publish', {
        **ids, 'candidate_token': candidate['candidate_token'],
    })
    print('  published generation:', status(conn)['published_generation'])
    control(conn, 'index_cleanup_step')
    return candidate


vectorlite_path = os.environ.get("VECTORLITE_PATH", vectorlite_py.vectorlite_path())
if vectorlite_path != vectorlite_py.vectorlite_path():
    print(f"Using local vectorlite: {vectorlite_path}")

with tempfile.TemporaryDirectory() as directory:
    database = os.path.join(directory, 'vectors.db')
    conn = sqlite3.connect(database, isolation_level=None)
    try:
        conn.enable_load_extension(True)
        conn.load_extension(vectorlite_path)
        cursor = conn.cursor()
        # File-backed databases support a separate worker connection. This
        # example runs maintenance inline so it stays self-contained.
        cursor.execute(
            f'create virtual table {TABLE} using vectorlite('
            f'embedding float32[{DIM}] cosine, '
            f'diskann(degree=8, build_list_size=16))')

        data = np.float32(np.random.default_rng(11).random((NUM_ELEMENTS, DIM)))
        cursor.executemany(
            f'insert into {TABLE}(rowid, embedding) values (?, ?)',
            [(i, vector(data[i])) for i in range(NUM_ELEMENTS)])
        print('Pending rows:', status(conn)['pending_count'])

        maintain(conn)
        print('Published configuration:', status(conn)['published_config'])
        print('Nearest 3:', cursor.execute(
            f'select rowid, distance from {TABLE} '
            f'where knn_search(embedding, knn_param(?, 3, ?))',
            (vector(data[0]), json.dumps({'search_list_size': 64}))).fetchall())

        # Tune the next generation only: the CREATE declaration stays the
        # default, and this job does not re-ingest any canonical vectors.
        maintain(conn, prepare={'degree': 16, 'build_list_size': 32,
                                'quantization': 'none'})
        print('Tuned configuration:', status(conn)['published_config'])
        print('Status:', status(conn))
    finally:
        conn.close()
