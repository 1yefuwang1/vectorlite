const assert = require('node:assert/strict');
const test = require('node:test');
const diskann = require('../src/diskann.js');
const vectorlite = require('../src/index.js');

test('package exports DiskANN helpers beside vectorlitePath', () => {
    assert.equal(typeof vectorlite.vectorlitePath, 'function');
    for (const name of ['status', 'control', 'publish', 'packVector', 'knnParamBind']) {
        assert.equal(typeof vectorlite[name], 'function');
        assert.equal(vectorlite[name], diskann[name]);
    }
});

test('packVector emits little-endian float32 blobs', () => {
    const blob = vectorlite.packVector(Float32Array.from([1, -2.5, 3.25]));
    assert.equal(blob.length, 12);
    assert.equal(blob.readFloatLE(0), 1);
    assert.equal(blob.readFloatLE(4), -2.5);
    assert.equal(blob.readFloatLE(8), 3.25);
    assert.deepEqual(
        [...vectorlite.packVector([1, -2.5, 3.25])],
        [...blob],
    );
});

test('knnParamBind uses BigInt k and typed third arguments', () => {
    assert.deepEqual(vectorlite.knnParamBind(5), {
        sql: 'knn_param(?,?)',
        values: [5n],
    });
    assert.deepEqual(vectorlite.knnParamBind(5n, { ef: 40 }), {
        sql: 'knn_param(?,?,?)',
        values: [5n, 40n],
    });
    assert.deepEqual(vectorlite.knnParamBind(5, { searchListSize: 100 }), {
        sql: 'knn_param(?,?,?)',
        values: [5n, '{"search_list_size":100}'],
    });
    assert.throws(
        () => vectorlite.knnParamBind(5, { ef: 10, searchListSize: 100 }),
        /ef for HNSW or searchListSize/,
    );
});
