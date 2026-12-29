"""Published DiskANN maintenance helpers and little-endian float32 packing.

These wrap the public SQL protocol. They do not replace
``vectorlite_index_status``, ``vectorlite_index_build``, or
``INSERT INTO <table>(operation, path)``.
"""

import json
import re
import struct

BUILD_BUDGET = 128 * 1024 * 1024
_IDENT = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')


def pack_vector(values):
    """Return a little-endian float32 BLOB for SQL vector inputs.

    Accepts a sequence of numbers or a NumPy array. Arrays are converted to
    contiguous little-endian float32, including big-endian float32 inputs.
    """
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None and isinstance(values, np.ndarray):
        array = np.asarray(values)
        if array.ndim != 1:
            array = np.reshape(array, -1)
        packed = np.ascontiguousarray(array, dtype='<f4')
        return packed.tobytes()
    sequence = list(values)
    return struct.pack(f'<{len(sequence)}f', *sequence)


def unpack_vector(payload):
    """Decode a little-endian float32 BLOB into a tuple of floats."""
    if len(payload) % 4:
        raise ValueError('vector blob length must be a multiple of 4')
    return struct.unpack(f'<{len(payload) // 4}f', payload)


# Test and example aliases kept for the historical helper names.
vector = pack_vector
read_vector = unpack_vector


def knn_param_bind(vector_blob, k, *, ef=None, search_list_size=None):
    """Return ``(sql, params)`` for a backend-correct ``knn_param`` call.

    ``ef`` binds an INTEGER third argument for HNSW. ``search_list_size``
    binds TEXT JSON for DiskANN. Passing both is an error. ``k`` is bound as
    a Python ``int`` so SQLite sees INTEGER.
    """
    if ef is not None and search_list_size is not None:
        raise ValueError('pass ef for HNSW or search_list_size for DiskANN')
    k = int(k)
    if search_list_size is not None:
        return (
            'knn_param(?, ?, ?)',
            (vector_blob, k, json.dumps({'search_list_size': int(search_list_size)})),
        )
    if ef is not None:
        return 'knn_param(?, ?, ?)', (vector_blob, k, int(ef))
    return 'knn_param(?, ?)', (vector_blob, k)


def _quote(name, kind):
    if not isinstance(name, str) or not _IDENT.match(name):
        raise ValueError(f'invalid {kind} name: {name!r}')
    return f'"{name}"'


def status(conn, table='vectors', schema='main'):
    """Return parsed ``vectorlite_index_status`` JSON for a DiskANN table."""
    value = conn.execute(
        'select vectorlite_index_status(?, ?)', (schema, table)).fetchone()[0]
    return json.loads(value)


def control(conn, operation, options=None, table='vectors', schema='main'):
    """Issue one DiskANN maintenance command in the current transaction mode."""
    quoted_table = _quote(table, 'table')
    quoted_schema = _quote(schema, 'schema')
    conn.execute(
        f'insert into {quoted_schema}.{quoted_table}(operation, path) values (?, ?)',
        (operation, json.dumps({} if options is None else options)),
    ).fetchall()


def publish(conn, table='vectors', schema='main', prepare=None, max_records=256,
            memory_budget_bytes=BUILD_BUDGET, workers=1, max_steps=1000):
    """Run the public fenced maintenance protocol for a quiescent table.

    Each control statement should run in autocommit mode. Do not wrap the
    campaign in ``BEGIN``. After publication this helper also runs one
    ``index_cleanup_step``.
    """
    control(conn, 'index_prepare', prepare, table, schema)
    job = status(conn, table, schema)['current_job']
    for _ in range(max_steps):
        if job is None or job['phase'] != 0:
            break
        control(conn, 'index_snapshot_step', {
            'job_id': job['job_id'],
            'fence': job['fence'],
            'max_records': max_records,
        }, table, schema)
        job = status(conn, table, schema)['current_job']
    else:
        raise RuntimeError('index_snapshot_step did not finish')
    if job is None or job['phase'] != 1:
        raise RuntimeError('DiskANN snapshot did not seal')

    ids = {'job_id': job['job_id'], 'fence': job['fence']}
    control(conn, 'index_claim_build', ids, table, schema)
    candidate = json.loads(conn.execute(
        'select vectorlite_index_build(?, ?, ?)',
        (schema, table, json.dumps({
            **ids,
            'memory_budget_bytes': memory_budget_bytes,
            'workers': workers,
        })),
    ).fetchone()[0])
    options = {
        **ids,
        'candidate_token': candidate['candidate_token'],
        'max_records': max_records,
    }
    for phase, operation in [(2, 'index_import_step'), (3, 'index_validate_step')]:
        for _ in range(max_steps):
            current = status(conn, table, schema)['current_job']
            if current is None or current['phase'] != phase:
                break
            control(conn, operation, options, table, schema)
        else:
            raise RuntimeError(f'{operation} did not finish')
    current = status(conn, table, schema)['current_job']
    if current is None or current['phase'] != 4:
        raise RuntimeError('DiskANN candidate was not validated')
    control(conn, 'index_publish', {
        **ids, 'candidate_token': candidate['candidate_token'],
    }, table, schema)
    if status(conn, table, schema)['current_job'] is not None:
        raise RuntimeError('index_publish left an active job')
    control(conn, 'index_cleanup_step', table=table, schema=schema)
    return candidate
