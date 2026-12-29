const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');
const {
    control,
    open,
    publish,
    status,
    vector,
} = require('./diskann_helpers.js');

const DIM = 8;

function create(connection, { options = 'degree=4,build_list_size=8', metric = 'l2', table = 'vectors' } = {}) {
    connection.exec(
        `CREATE VIRTUAL TABLE "${table}" USING vectorlite(` +
        `embedding float32[${DIM}] ${metric},diskann(${options}))`,
    );
}

function values8(values) {
    return Array.from({ length: DIM }, (_, index) => values[index] || 0);
}

function insert(connection, rowid, values, table = 'vectors') {
    connection.prepare(
        `INSERT INTO "${table}"(rowid,embedding) VALUES(?,?)`,
    ).run(rowid, vector(values8(values)));
}

function knn(connection, query, k, options, table = 'vectors') {
    if (options === undefined) {
        return connection.prepare(
            `SELECT rowid,distance FROM "${table}" WHERE knn_search(embedding,knn_param(?,?))`,
        ).all(vector(values8(query)), BigInt(k));
    }
    return connection.prepare(
        `SELECT rowid,distance FROM "${table}" WHERE knn_search(embedding,knn_param(?,?,?))`,
    ).all(vector(values8(query)), BigInt(k), JSON.stringify(options));
}

test('DiskANN rows stay pending until an explicit publication', () => {
    const db = open(':memory:');
    try {
        create(db);
        insert(db, 1, [1, 0]);
        insert(db, 7, [0, 2]);
        insert(db, 19, [3, 4]);
        const pending = status(db);
        assert.deepEqual(
            [pending.format, pending.canonical_count, pending.eligible_count, pending.pending_count],
            [7, 3, 0, 3],
        );
        assert.equal(pending.published_generation, null);
        assert.deepEqual(knn(db, [1, 0], 3), []);
        assert.deepEqual(JSON.parse(db.prepare(
            'SELECT vector_to_json(embedding) AS value FROM vectors WHERE rowid=1',
        ).get().value), [1, 0, 0, 0, 0, 0, 0, 0]);

        publish(db);
        const published = status(db);
        assert.equal(published.eligible_count, 3);
        assert.equal(published.pending_count, 0);
        assert.ok(published.published_generation);
        assert.equal(published.published_config.degree, 4);
        assert.equal(published.published_config.build_list_size, 8);
        assert.equal(published.published_config.quantization, 'auto');
        assert.ok(Math.abs(published.published_config.alpha - 1.2) < 1e-6);

        const rows = knn(db, [1, 0], 3, { search_list_size: 100 });
        assert.deepEqual(rows.map(row => row.rowid), [1, 7, 19]);
        assert.deepEqual(rows.map(row => row.distance), [0, 5, 20]);
    } finally {
        db.close();
    }
});

test('DiskANN cosine declarations normalize vectors and search normally', () => {
    const db = open(':memory:');
    try {
        create(db, { metric: 'cosine' });
        insert(db, 1, [3, 0, 4]);
        const back = JSON.parse(db.prepare(
            'SELECT vector_to_json(embedding) AS value FROM vectors WHERE rowid=1',
        ).get().value);
        const norm = Math.hypot(...back);
        assert.ok(Math.abs(norm - 1) < 1e-5);
        assert.ok(Math.abs(back[0] - 0.6) < 1e-6);
        assert.ok(Math.abs(back[2] - 0.8) < 1e-6);

        publish(db);
        const nearest = knn(db, [3, 0, 4], 1);
        assert.equal(nearest[0].rowid, 1);
        assert.ok(Math.abs(nearest[0].distance) < 1e-6);
        assert.throws(() => db.prepare('SELECT rowid FROM vectors').all());
    } finally {
        db.close();
    }
});

test('DiskANN update, delete and insert stay pending until the next publication', () => {
    const db = open(':memory:');
    try {
        create(db);
        insert(db, 1, [1, 0]);
        insert(db, 2, [0, 1]);
        insert(db, 3, [0, 0, 1]);
        publish(db);

        db.prepare('UPDATE vectors SET embedding=? WHERE rowid=1').run(vector(values8([2, 0])));
        db.prepare('DELETE FROM vectors WHERE rowid=2').run();
        insert(db, 4, [0, 0, 0, 2]);
        const pending = status(db);
        assert.deepEqual(
            [pending.canonical_count, pending.eligible_count, pending.pending_count, pending.retired_count],
            [3, 1, 2, 2],
        );
        assert.deepEqual(JSON.parse(db.prepare(
            'SELECT vector_to_json(embedding) AS value FROM vectors WHERE rowid=1',
        ).get().value), [2, 0, 0, 0, 0, 0, 0, 0]);
        // The old version of row 1 is hidden immediately; row 2 is deleted and
        // row 4 has never been published.
        assert.deepEqual(knn(db, [1, 0], 10).map(row => row.rowid), [3]);

        publish(db);
        const nearest = knn(db, [2, 0], 1, { search_list_size: 100 });
        assert.equal(nearest[0].rowid, 1);
        assert.equal(nearest[0].distance, 0);
        assert.deepEqual(new Set(knn(db, [2, 0], 10).map(row => row.rowid)), new Set([1, 3, 4]));
    } finally {
        db.close();
    }
});

test('DiskANN DDL accepts documented options and rejects unsupported declarations', () => {
    const db = open(':memory:');
    try {
        for (const options of [
            '',
            'degree=4',
            'degree=4, build_list_size=8',
            'degree=4, build_list_size=8, search_list_size=16, alpha=1.2, cache_bytes=1048576, max_visits=128, quantization=none',
        ]) {
            const table = `valid_${options.length}`;
            create(db, { options, table });
            insert(db, 1, [1, 0], table);
            publish(db, table);
            assert.equal(knn(db, [1, 0], 1, undefined, table)[0].rowid, 1);
        }
        for (const options of [
            'degree=1',
            'degree=10001',
            'degree=4, degree=8',
            'build_list_size=0',
            'cache_bytes=4095',
            'max_visits=0',
            'alpha=0.9',
            'unknown=1',
        ]) {
            assert.throws(() => create(db, { options, table: 'bad' }), /DiskANN|Invalid index_options/);
        }
        for (const declaration of [
            `embedding float32[${DIM}] ip,diskann()`,
            `embedding float16[${DIM}],diskann()`,
            `embedding bfloat16[${DIM}],diskann()`,
        ]) {
            assert.throws(
                () => db.exec(`CREATE VIRTUAL TABLE bad USING vectorlite(${declaration})`),
                /DiskANN supports only/,
            );
        }
        assert.equal(db.prepare(
            "SELECT count(*) AS value FROM sqlite_schema WHERE name LIKE 'bad%'",
        ).get().value, 0);
    } finally {
        db.close();
    }
});

test('DiskANN query supports rowid filters and named search options', () => {
    const db = open(':memory:');
    try {
        create(db);
        for (let rowid = 0; rowid < 5; ++rowid) {
            insert(db, rowid, [rowid, 1, rowid * 0.5]);
        }
        publish(db);
        const filtered = db.prepare(
            'SELECT rowid FROM vectors WHERE knn_search(embedding,knn_param(?,?)) AND rowid IN (1,2,3)',
        ).all(vector(values8([1, 1])), 5n);
        assert.ok(filtered.length > 0);
        assert.ok(filtered.every(row => [1, 2, 3].includes(row.rowid)));

        const tuned = knn(db, [1, 1], 3, { search_list_size: 100 });
        assert.deepEqual(tuned.map(row => row.rowid), [1, 0, 2]);
        for (const bad of [20, 0, { ef: 10 }, { search_list_size: 0 }, { search_list_size: 10, extra: 1 }, 'not-json']) {
            assert.throws(() => knn(db, [1, 1], 1, bad), /DiskANN|search_list_size|JSON|ef/);
        }
    } finally {
        db.close();
    }
});

test('DiskANN status exposes format 7 and per-maintenance build configuration', () => {
    const db = open(':memory:');
    try {
        create(db);
        assert.equal(status(db).format, 7);
        assert.equal(status(db).published_generation, null);
        assert.deepEqual(knn(db, [1, 0], 3), []);

        publish(db);
        assert.equal(status(db).published_count, 0);
        assert.ok(status(db).published_generation);

        insert(db, 1, [1, 0]);
        publish(db, 'vectors', { degree: 8, build_list_size: 16, quantization: 'none' });
        const published = status(db).published_config;
        assert.deepEqual(
            [published.degree, published.build_list_size, published.quantization],
            [8, 16, 'none'],
        );

        control(db, 'index_prepare', {});
        const job = status(db).current_job;
        assert.deepEqual(
            [job.degree, job.build_list_size, job.quantization],
            [4, 8, 'auto'],
        );
        control(db, 'index_cancel', { job_id: job.job_id, fence: job.fence });
        assert.equal(status(db).current_job, null);
        assert.throws(() => control(db, 'index_prepare', { degree: 1 }), /DiskANN|degree/);
        assert.equal(status(db).current_job, null);
    } finally {
        db.close();
    }
});

test('DiskANN file-backed databases survive reopen with unpublished updates', () => {
    const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'vectorlite-diskann-'));
    const database = path.join(directory, 'vectors.db');
    let db;
    try {
        db = open(database);
        assert.equal(db.prepare('PRAGMA journal_mode=wal').get().journal_mode, 'wal');
        create(db);
        insert(db, 0, [1, 2, 3]);
        insert(db, 1, [3, 2, 1]);
        publish(db);
        const expected = knn(db, [1, 2, 3], 2, { search_list_size: 100 });
        db.close();

        db = open(database);
        assert.deepEqual(knn(db, [1, 2, 3], 2, { search_list_size: 100 }), expected);
        assert.equal(status(db).pending_count, 0);
        db.prepare('UPDATE vectors SET embedding=? WHERE rowid=0').run(vector(values8([0.25, 0.25, 0.25])));
        assert.equal(status(db).pending_count, 1);
        assert.notDeepEqual(knn(db, [1, 2, 3], 2), expected);
        publish(db);
        const nearest = knn(db, [0.25, 0.25, 0.25], 1);
        assert.equal(nearest[0].rowid, 0);
        assert.equal(nearest[0].distance, 0);
    } finally {
        if (db && db.isOpen) db.close();
        assert.equal(path.dirname(path.resolve(directory)), path.resolve(os.tmpdir()));
        assert.match(path.basename(directory), /^vectorlite-diskann-/);
        fs.rmSync(directory, { recursive: true, force: true });
    }
});

test('DiskANN rejects file commands, native batch values and rolls back late failures', () => {
    const db = open(':memory:');
    try {
        create(db);
        insert(db, 1, [1, 0]);
        insert(db, 7, [2, 0]);
        publish(db);
        const before = status(db);
        const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'vectorlite-diskann-reject-'));
        const index = path.join(directory, 'index.bin');
        try {
            for (const operation of ['save', 'load']) {
                assert.throws(
                    () => db.prepare('INSERT INTO vectors(operation,path) VALUES(?,?)').run(operation, index),
                    /DiskANN data persists inside SQLite; use SQLite backup instead of save\/load/,
                );
            }
            assert.equal(fs.existsSync(index), false);
        } finally {
            fs.rmSync(directory, { recursive: true, force: true });
        }
        for (const value of [Buffer.from('not a tagged pointer'), 123, null]) {
            assert.throws(
                () => db.prepare(
                    "INSERT INTO vectors(operation,embedding) VALUES('insert_batch',?)",
                ).run(value),
                /native batch/,
            );
        }
        assert.deepEqual(status(db), before);

        db.exec('BEGIN');
        insert(db, 42, [3, 0]);
        db.exec('DELETE FROM vectors WHERE rowid=7');
        db.exec('ROLLBACK');
        assert.deepEqual(status(db), before);
        assert.deepEqual(knn(db, [1, 0], 10).map(row => row.rowid), [1, 7]);

        db.exec(
            "CREATE TRIGGER fail_entry BEFORE INSERT ON vectors_diskann_entries " +
            "BEGIN SELECT RAISE(ABORT,'late DiskANN entry failure'); END",
        );
        assert.throws(() => insert(db, 42, [5, 0]), /late DiskANN entry failure/);
        assert.deepEqual(status(db), before);
        assert.deepEqual(knn(db, [1, 0], 10).map(row => row.rowid), [1, 7]);
    } finally {
        db.close();
    }
});
