// DiskANN quickstart for the node:sqlite package.
//
// Run from bindings/nodejs/packages/vectorlite:
//   node examples/diskann.js
//
// A file-backed database is used so the vectors and published graph stay on
// disk. Ingest is transactional, but a new row becomes searchable only after
// the deferred maintenance protocol publishes a graph generation.
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { DatabaseSync } = require('node:sqlite');

let vectorlite;
try {
    vectorlite = require('vectorlite');
} catch (error) {
    vectorlite = require('../src/index.js');
}

const DIM = 8;
const COUNT = 128;
const TABLE = 'embeddings';
const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'vectorlite-diskann-example-'));
const database = path.join(directory, 'vectors.db');
const db = new DatabaseSync(database, { allowExtension: true });
db.loadExtension(process.env.VECTORLITE_RUST_EXTENSION || vectorlite.vectorlitePath());

function vector(values) {
    return Buffer.from(Float32Array.from(values).buffer);
}

function status() {
    return JSON.parse(db.prepare(
        'SELECT vectorlite_index_status(?,?) AS value',
    ).get('main', TABLE).value);
}

function control(operation, options) {
    db.prepare(`INSERT INTO ${TABLE}(operation,path) VALUES(?,?)`)
        .run(operation, JSON.stringify(options || {}));
}

function publish(prepare = {}) {
    control('index_prepare', prepare);
    let job = status().current_job;
    while (job && job.phase === 0) {
        control('index_snapshot_step', {
            job_id: job.job_id,
            fence: job.fence,
            max_records: 256,
        });
        job = status().current_job;
    }
    const ids = { job_id: job.job_id, fence: job.fence };
    control('index_claim_build', ids);
    const candidate = JSON.parse(db.prepare(
        'SELECT vectorlite_index_build(?,?,?) AS value',
    ).get('main', TABLE, JSON.stringify({
        ...ids,
        memory_budget_bytes: 128 * 1024 * 1024,
        workers: 1,
    })).value);
    const options = {
        ...ids,
        candidate_token: candidate.candidate_token,
        max_records: 256,
    };
    for (const [phase, operation] of [[2, 'index_import_step'], [3, 'index_validate_step']]) {
        while (status().current_job?.phase === phase) {
            control(operation, options);
        }
    }
    control('index_publish', {
        ...ids,
        candidate_token: candidate.candidate_token,
    });
    control('index_cleanup_step', {});
    return candidate;
}

try {
    db.exec(
        `CREATE VIRTUAL TABLE ${TABLE} USING vectorlite(` +
        `embedding float32[${DIM}] cosine,diskann(degree=16,build_list_size=32))`,
    );

    const rows = Array.from({ length: COUNT }, (_, rowid) => {
        const values = Array.from({ length: DIM }, () => Math.random());
        return [rowid, vector(values)];
    });
    const insert = db.prepare(`INSERT INTO ${TABLE}(rowid,embedding) VALUES(?,?)`);
    for (const row of rows) insert.run(...row);

    console.log('Before publication:', status());
    console.log('Search before publication:', db.prepare(
        `SELECT rowid FROM ${TABLE} WHERE knn_search(embedding,knn_param(?,5))`,
    ).all(vector(Array(DIM).fill(1))));

    const candidate = publish();
    console.log(`Published ${candidate.population} vectors in generation ${status().published_generation}.`);
    console.log('Nearest 5:', db.prepare(
        `SELECT rowid,distance FROM ${TABLE} WHERE knn_search(embedding,knn_param(?,5))`,
    ).all(vector(Array(DIM).fill(1))));

    // A maintenance job can tune graph-construction parameters without
    // re-ingesting canonical vectors. Omitted fields inherit the declaration.
    console.log('Published configuration before tuning:', status().published_config);
    publish({ quantization: 'none' });
    console.log('Published configuration:', status().published_config);

    const updated = vector(Array(DIM).fill(0.5));
    db.prepare(`UPDATE ${TABLE} SET embedding=? WHERE rowid=?`).run(updated, 0n);
    console.log('Pending after update:', status().pending_count);
    publish({ quantization: 'none' });
    console.log('Nearest row after update:', db.prepare(
        `SELECT rowid,distance FROM ${TABLE} WHERE knn_search(embedding,knn_param(?,1))`,
    ).get(updated));
} finally {
    db.close();
    fs.rmSync(directory, { recursive: true, force: true });
}
