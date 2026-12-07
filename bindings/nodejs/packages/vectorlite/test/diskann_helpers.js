const assert = require('node:assert/strict');
const { DatabaseSync } = require('node:sqlite');
const vectorlite = require('../src/index.js');

const BUILD_BUDGET = 128 * 1024 * 1024;

function open(database) {
    const connection = new DatabaseSync(database, { allowExtension: true });
    try {
        connection.loadExtension(process.env.VECTORLITE_RUST_EXTENSION || vectorlite.vectorlitePath());
        return connection;
    } catch (error) {
        connection.close();
        throw error;
    }
}

function vector(values) {
    return Buffer.from(Float32Array.from(values).buffer);
}

function quote(name) {
    if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(name)) {
        throw new Error(`invalid table name: ${name}`);
    }
    return `"${name}"`;
}

function status(connection, table = 'vectors') {
    return JSON.parse(connection.prepare(
        'SELECT vectorlite_index_status(?,?) AS value',
    ).get('main', table).value);
}

function control(connection, operation, options, table = 'vectors') {
    connection.prepare(
        `INSERT INTO ${quote(table)}(operation,path) VALUES(?,?)`,
    ).run(operation, JSON.stringify(options || {}));
}

function publish(connection, table = 'vectors', prepare = {}) {
    control(connection, 'index_prepare', prepare, table);
    let job = status(connection, table).current_job;
    for (let i = 0; job && job.phase === 0 && i < 1000; ++i) {
        control(connection, 'index_snapshot_step', {
            job_id: job.job_id,
            fence: job.fence,
            max_records: 256,
        }, table);
        job = status(connection, table).current_job;
    }
    assert.equal(job.phase, 1);
    const ids = { job_id: job.job_id, fence: job.fence };
    control(connection, 'index_claim_build', ids, table);
    const candidate = JSON.parse(connection.prepare(
        'SELECT vectorlite_index_build(?,?,?) AS value',
    ).get('main', table, JSON.stringify({
        ...ids,
        memory_budget_bytes: BUILD_BUDGET,
        workers: 1,
    })).value);
    const stepOptions = {
        ...ids,
        candidate_token: candidate.candidate_token,
        max_records: 256,
    };
    for (const [phase, operation] of [[2, 'index_import_step'], [3, 'index_validate_step']]) {
        for (let i = 0; status(connection, table).current_job?.phase === phase && i < 1000; ++i) {
            control(connection, operation, stepOptions, table);
        }
        assert.notEqual(status(connection, table).current_job?.phase, phase);
    }
    assert.equal(status(connection, table).current_job.phase, 4);
    control(connection, 'index_publish', {
        ...ids,
        candidate_token: candidate.candidate_token,
    }, table);
    assert.equal(status(connection, table).current_job, null);
    control(connection, 'index_cleanup_step', {}, table);
    return candidate;
}

module.exports = {
    control,
    open,
    publish,
    status,
    vector,
};
