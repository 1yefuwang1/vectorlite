import json
import struct

BUILD_BUDGET = 128 * 1024 * 1024


def vector(values):
    """Return the little-endian float32 BLOB vectorlite accepts."""
    return struct.pack(f'<{len(values)}f', *values)


def read_vector(payload):
    return struct.unpack(f'<{len(payload) // 4}f', payload)


def status(conn, table='vectors', schema='main'):
    value = conn.execute(
        'select vectorlite_index_status(?, ?)', (schema, table)).fetchone()[0]
    return json.loads(value)


def control(conn, operation, options=None, table='vectors', schema='main'):
    conn.execute(
        f'insert into "{table}"(operation, path) values (?, ?)',
        (operation, json.dumps({} if options is None else options)),
    ).fetchall()


def publish(conn, table='vectors', schema='main', prepare=None, max_records=256):
    """Run the public fenced maintenance protocol for a quiescent table."""
    control(conn, 'index_prepare', prepare, table, schema)
    job = status(conn, table, schema)['current_job']
    for _ in range(1000):
        if job is None or job['phase'] != 0:
            break
        control(conn, 'index_snapshot_step', {
            'job_id': job['job_id'],
            'fence': job['fence'],
            'max_records': max_records,
        }, table, schema)
        job = status(conn, table, schema)['current_job']
    assert job is not None and job['phase'] == 1

    ids = {'job_id': job['job_id'], 'fence': job['fence']}
    control(conn, 'index_claim_build', ids, table, schema)
    candidate = json.loads(conn.execute(
        'select vectorlite_index_build(?, ?, ?)',
        (schema, table, json.dumps({
            **ids,
            'memory_budget_bytes': BUILD_BUDGET,
            'workers': 1,
        })),
    ).fetchone()[0])
    options = {
        **ids,
        'candidate_token': candidate['candidate_token'],
        'max_records': max_records,
    }
    for phase, operation in [(2, 'index_import_step'), (3, 'index_validate_step')]:
        for _ in range(1000):
            current = status(conn, table, schema)['current_job']
            if current is None or current['phase'] != phase:
                break
            control(conn, operation, options, table, schema)
        else:
            raise AssertionError(f'{operation} did not finish')
    assert status(conn, table, schema)['current_job']['phase'] == 4
    control(conn, 'index_publish', {
        **ids, 'candidate_token': candidate['candidate_token'],
    }, table, schema)
    assert status(conn, table, schema)['current_job'] is None
    control(conn, 'index_cleanup_step', table=table, schema=schema)
    return candidate
