# `vectorlite` for nodejs
Vectorlite is a fast and tunable vector search extension for SQLite.
For more info, please check https://github.com/1yefuwang1/vectorlite.

Official npm releases support Linux x64, Linux arm64, Windows x64 and macOS Apple Silicon (arm64). Intel macOS is not supported.

Node.js 24 LTS or newer is required. CI tests both Node 24 (Maintenance LTS)
and Node 26 (Active LTS). The examples and tests use the built-in
[`node:sqlite`](https://nodejs.org/api/sqlite.html) module, so no third-party
SQLite driver is needed. Extension loading must be enabled with the
`allowExtension` option before `loadExtension()` is called.

# Example
Below is an example of using it with `node:sqlite`.
```javascript
const { DatabaseSync } = require('node:sqlite');
const vectorlite = require('vectorlite');

const db = new DatabaseSync(':memory:', { allowExtension: true });
db.loadExtension(vectorlite.vectorlitePath());

console.log(db.prepare('select vectorlite_info()').all());

// Create a vectorlite virtual table hosting 10-dimensional float32 vectors with hnsw index
db.exec('create virtual table test using vectorlite(vec float32[10], hnsw(max_elements=100));')

// insert a json vector
db.prepare('insert into test(rowid, vec) values (?, vector_from_json(?))').run(0, JSON.stringify(Array.from({length: 10}, () => Math.random())));
// insert a raw vector
db.prepare('insert into test(rowid, vec) values (?, ?)').run(1, Buffer.from(Float32Array.from(Array.from({length: 10}, () => Math.random())).buffer));

// a normal vector query
let result = db.prepare('select rowid from test where knn_search(vec, knn_param(?, 2))')
    .all(Buffer.from(Float32Array.from(Array.from({length: 10}, () => Math.random())).buffer));

console.log(result);

// a vector query with rowid filter
result = db.prepare('select rowid from test where knn_search(vec, knn_param(?, 2)) and rowid in (1,2,3)')
    .all(Buffer.from(Float32Array.from(Array.from({length: 10}, () => Math.random())).buffer));

console.log(result);

db.close();
```

# DiskANN (experimental)
`diskann(...)` is the SQLite-backed alternative to HNSW. Canonical vectors are
stored in SQLite and committed transactionally, while the global DiskANN graph
is built explicitly and published generation by generation. Until a generation is
published, inserted rows are readable by rowid but do not appear in `knn_search`
results.

DiskANN currently supports `float32` storage with squared L2 or cosine distance.
Use a file-backed database for disk storage. `:memory:` still works but keeps all
pages in RAM. Only SQLite 3.38 or newer is required.

```javascript
const { DatabaseSync } = require('node:sqlite');
const vectorlite = require('vectorlite');

const db = new DatabaseSync('vectors.db', { allowExtension: true });
db.loadExtension(vectorlite.vectorlitePath());
db.exec('CREATE VIRTUAL TABLE embeddings USING vectorlite(' +
    'embedding float32[8] cosine, diskann(degree=16, build_list_size=32))');

db.prepare('INSERT INTO embeddings(rowid,embedding) VALUES(?,?)')
    .run(1, Buffer.from(Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8]).buffer));

// Readable by rowid, but not searchable until the graph is published.
console.log(db.prepare('SELECT rowid FROM embeddings WHERE rowid=1').get());
console.log(db.prepare('SELECT rowid FROM embeddings WHERE ' +
    'knn_search(embedding,knn_param(?,2))').all(
    Buffer.from(Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8]).buffer)));
```

DiskANN maintenance is ordinary SQL issued by your application. This is the
complete publication loop for a quiescent bulk load; run each statement in
autocommit mode and do not wrap the campaign in `BEGIN`:

```javascript
const status = () => JSON.parse(db.prepare(
    "SELECT vectorlite_index_status('main','embeddings') AS value").get().value);
const control = (operation, options = {}) => db.prepare(
    'INSERT INTO embeddings(operation,path) VALUES(?,?)')
    .run(operation, JSON.stringify(options));

control('index_prepare');                       // optional tuning overrides here
let job = status().current_job;
while (job.phase === 0) {
    control('index_snapshot_step', { job_id: job.job_id, fence: job.fence, max_records: 256 });
    job = status().current_job;
}
const ids = { job_id: job.job_id, fence: job.fence };
control('index_claim_build', ids);
const candidate = JSON.parse(db.prepare(
    "SELECT vectorlite_index_build('main','embeddings',?) AS value")
    .get(JSON.stringify({ ...ids, memory_budget_bytes: 134217728 })).value);
const step = { ...ids, candidate_token: candidate.candidate_token, max_records: 256 };
for (const [phase, operation] of [[2, 'index_import_step'], [3, 'index_validate_step']]) {
    while (status().current_job.phase === phase) control(operation, step);
}
control('index_publish', { ...ids, candidate_token: candidate.candidate_token });
control('index_cleanup_step');
```

Now searches return the published row. Use named search options with a JSON third
argument; a numeric third argument is HNSW `ef` and is rejected by DiskANN:

```javascript
const query = Buffer.from(Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8]).buffer);
console.log(db.prepare('SELECT rowid,distance FROM embeddings WHERE ' +
    'knn_search(embedding,knn_param(?,2,?))')
    .all(query, JSON.stringify({ search_list_size: 100 })));
```

`INSERT`, `UPDATE` and `DELETE` are canonical and transactional. Updates and
deletes hide the retired version from search immediately, and new vectors remain
pending until the next publication. Query `vectorlite_index_status('main',
'embeddings')` for the published generation, pending count, and effective graph
configuration.

Graph-build parameters can be tuned for one maintenance job without re-ingesting
vectors (Format 7):

```javascript
control('index_prepare', { degree: 32, build_list_size: 64, quantization: 'none' });
```

Omitted fields inherit the `CREATE VIRTUAL TABLE` declaration. See the
[full DiskANN guide](https://github.com/1yefuwang1/vectorlite/blob/main/doc/diskann.md)
and [the complete Node example](https://github.com/1yefuwang1/vectorlite/blob/main/bindings/nodejs/packages/vectorlite/examples/diskann.js).

Notes for Node.js callers:

- The `insert_batch` control operation uses a tagged native pointer; it is not
  available from `node:sqlite`. Use ordinary multi-row `INSERT` statements.
- The HNSW `save`/`load` file commands do not apply to DiskANN. The graph is
  stored in the SQLite database and survives reconnects automatically.
- `node:sqlite` binds JavaScript numbers as SQLite REAL values. Bind rowid
  constraints and integer `knn_param` values as `BigInt` when they are
  parameters (for example, `db.prepare('... WHERE rowid=?').run(1n)`).

# License
This package is dual-licensed under `MIT OR Apache-2.0`. See `LICENSE`,
`LICENSE-MIT`, and `LICENSE-APACHE`.
