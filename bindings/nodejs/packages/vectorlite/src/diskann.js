'use strict';

const BUILD_BUDGET = 128 * 1024 * 1024;
const IDENT = /^[A-Za-z_][A-Za-z0-9_]*$/;

function isLittleEndian() {
    return new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
}

function packVector(values) {
    const source = values instanceof Float32Array ? values : Float32Array.from(values);
    const packed = new Float32Array(source.length);
    if (isLittleEndian()) {
        packed.set(source);
        return Buffer.from(packed.buffer, packed.byteOffset, packed.byteLength);
    }
    const view = new DataView(packed.buffer);
    for (let i = 0; i < source.length; ++i) {
        view.setFloat32(i * 4, source[i], true);
    }
    return Buffer.from(packed.buffer, packed.byteOffset, packed.byteLength);
}

function quote(name, kind = 'table') {
    if (!IDENT.test(name)) {
        throw new Error(`invalid ${kind} name: ${name}`);
    }
    return `"${name}"`;
}

function asBigInt(value, label) {
    if (typeof value === 'bigint') {
        return value;
    }
    if (typeof value === 'number' && Number.isInteger(value)) {
        return BigInt(value);
    }
    throw new Error(`${label} must be an integer or BigInt`);
}

function knnParamBind(k, { ef, searchListSize } = {}) {
    if (ef !== undefined && searchListSize !== undefined) {
        throw new Error('pass ef for HNSW or searchListSize for DiskANN');
    }
    const boundK = asBigInt(k, 'k');
    if (searchListSize !== undefined) {
        return {
            sql: 'knn_param(?,?,?)',
            values: [boundK, JSON.stringify({ search_list_size: Number(searchListSize) })],
        };
    }
    if (ef !== undefined) {
        return { sql: 'knn_param(?,?,?)', values: [boundK, asBigInt(ef, 'ef')] };
    }
    return { sql: 'knn_param(?,?)', values: [boundK] };
}

function status(connection, table = 'vectors', schema = 'main') {
    return JSON.parse(connection.prepare(
        'SELECT vectorlite_index_status(?,?) AS value',
    ).get(schema, table).value);
}

function control(connection, operation, options, table = 'vectors', schema = 'main') {
    connection.prepare(
        `INSERT INTO ${quote(schema, 'schema')}.${quote(table)}(operation,path) VALUES(?,?)`,
    ).run(operation, JSON.stringify(options || {}));
}

function publish(connection, table = 'vectors', prepare = {}, {
    schema = 'main',
    maxRecords = 256,
    memoryBudgetBytes = BUILD_BUDGET,
    workers = 1,
    maxSteps = 1000,
} = {}) {
    control(connection, 'index_prepare', prepare, table, schema);
    let job = status(connection, table, schema).current_job;
    for (let i = 0; job && job.phase === 0 && i < maxSteps; ++i) {
        control(connection, 'index_snapshot_step', {
            job_id: job.job_id,
            fence: job.fence,
            max_records: maxRecords,
        }, table, schema);
        job = status(connection, table, schema).current_job;
    }
    if (!job || job.phase !== 1) {
        throw new Error('DiskANN snapshot did not seal');
    }
    const ids = { job_id: job.job_id, fence: job.fence };
    control(connection, 'index_claim_build', ids, table, schema);
    const candidate = JSON.parse(connection.prepare(
        'SELECT vectorlite_index_build(?,?,?) AS value',
    ).get(schema, table, JSON.stringify({
        ...ids,
        memory_budget_bytes: memoryBudgetBytes,
        workers,
    })).value);
    const stepOptions = {
        ...ids,
        candidate_token: candidate.candidate_token,
        max_records: maxRecords,
    };
    for (const [phase, operation] of [[2, 'index_import_step'], [3, 'index_validate_step']]) {
        for (let i = 0; status(connection, table, schema).current_job?.phase === phase && i < maxSteps; ++i) {
            control(connection, operation, stepOptions, table, schema);
        }
        if (status(connection, table, schema).current_job?.phase === phase) {
            throw new Error(`${operation} did not finish`);
        }
    }
    if (status(connection, table, schema).current_job?.phase !== 4) {
        throw new Error('DiskANN candidate was not validated');
    }
    control(connection, 'index_publish', {
        ...ids,
        candidate_token: candidate.candidate_token,
    }, table, schema);
    if (status(connection, table, schema).current_job !== null) {
        throw new Error('index_publish left an active job');
    }
    control(connection, 'index_cleanup_step', {}, table, schema);
    return candidate;
}

module.exports = {
    BUILD_BUDGET,
    control,
    knnParamBind,
    packVector,
    publish,
    status,
    vector: packVector,
};
