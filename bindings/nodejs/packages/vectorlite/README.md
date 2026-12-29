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
// Load once per process against a single SQLite runtime. Reinstalling the same
// API table pointer is allowed.

console.log(db.prepare('select vectorlite_info()').all());

// Create a vectorlite virtual table hosting 10-dimensional float32 vectors with hnsw index
db.exec('create virtual table test using vectorlite(vec float32[10], hnsw(max_elements=100));')

// insert a json vector
db.prepare('insert into test(rowid, vec) values (?, vector_from_json(?))').run(0, JSON.stringify(Array.from({length: 10}, () => Math.random())));
// insert a raw vector; packVector writes a little-endian float32 blob
db.prepare('insert into test(rowid, vec) values (?, ?)').run(1n, vectorlite.packVector(Array.from({length: 10}, () => Math.random())));

// a normal vector query. Bind k as BigInt: node:sqlite binds JavaScript numbers as REAL.
let result = db.prepare('select rowid from test where knn_search(vec, knn_param(?, ?))')
    .all(vectorlite.packVector(Array.from({length: 10}, () => Math.random())), 2n);

console.log(result);

// a vector query with rowid filter
result = db.prepare('select rowid from test where knn_search(vec, knn_param(?, ?)) and rowid in (1,2,3)')
    .all(vectorlite.packVector(Array.from({length: 10}, () => Math.random())), 2n);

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
HNSW also supports `float16` / `bfloat16` storage and inner-product (`ip`)
distance. JSON helpers (`vector_from_json` / `vector_to_json`) are float32;
half-precision HNSW tables still use float32 blobs. Use a file-backed database
for disk storage. `:memory:` still works but keeps all pages in RAM. Only SQLite
3.38 or newer is required for DiskANN. Load the extension once per process
against a single SQLite runtime. Reinstalling the same API table pointer is
allowed.

```javascript
const { DatabaseSync } = require('node:sqlite');
const vectorlite = require('vectorlite');

const db = new DatabaseSync('vectors.db', { allowExtension: true });
db.loadExtension(vectorlite.vectorlitePath());
db.exec('CREATE VIRTUAL TABLE embeddings USING vectorlite(' +
    'embedding float32[8] cosine, diskann(degree=16, build_list_size=32))');

db.prepare('INSERT INTO embeddings(rowid,embedding) VALUES(?,?)')
    .run(1n, vectorlite.packVector([1, 2, 3, 4, 5, 6, 7, 8]));

// Readable by rowid, but not searchable until the graph is published.
console.log(db.prepare('SELECT rowid FROM embeddings WHERE rowid=?').get(1n));
console.log(db.prepare('SELECT rowid FROM embeddings WHERE ' +
    'knn_search(embedding,knn_param(?,?))').all(
    vectorlite.packVector([1, 2, 3, 4, 5, 6, 7, 8]), 2n));
```

The package exports `status`, `control`, `publish`, `packVector` and
`knnParamBind`. `publish` runs the fenced protocol for a quiescent bulk load,
including `index_cleanup_step`. Recover a lost candidate with `index_cancel` or
`index_restart` through `control`. If `index_claim_build` commits durably but
this connection loses the in-memory session, recover with `index_cancel`
(`force`), the original connection, or a retry of `index_claim_build`. Run each
maintenance statement in autocommit mode and do not wrap the campaign in `BEGIN`:

```javascript
vectorlite.publish(db, 'embeddings');
console.log(vectorlite.status(db, 'embeddings').published_generation);
```

The equivalent SQL campaign is `index_prepare`, repeated `index_snapshot_step`,
`index_claim_build`, `vectorlite_index_build`, repeated `index_import_step` and
`index_validate_step`, `index_publish`, then `index_cleanup_step`.

Now searches return the published row. `knn_param` dispatches the third argument
by SQLite type: TEXT JSON is DiskANN `search_list_size`, INTEGER is HNSW `ef`.
Bind `k` and integer `ef` as `BigInt`. A JavaScript number is bound as REAL and
fails the INTEGER check.

```javascript
const query = vectorlite.packVector([1, 2, 3, 4, 5, 6, 7, 8]);
const knn = vectorlite.knnParamBind(2, { searchListSize: 100 });
console.log(db.prepare('SELECT rowid,distance FROM embeddings WHERE ' +
    `knn_search(embedding,${knn.sql})`)
    .all(query, ...knn.values));
```

`INSERT`, `UPDATE` and `DELETE` are canonical and transactional. Updates and
deletes hide the retired version from search immediately, and new vectors remain
pending until the next publication. Query `vectorlite_index_status('main',
'embeddings')` for the published generation, pending count, and effective graph
configuration.

Graph-build parameters can be tuned for one maintenance job without re-ingesting
vectors (Format 7):

```javascript
vectorlite.control(db, 'index_prepare', { degree: 32, build_list_size: 64, quantization: 'none' }, 'embeddings');
```

Omitted fields inherit the `CREATE VIRTUAL TABLE` declaration. See the
[full DiskANN guide](https://github.com/1yefuwang1/vectorlite/blob/main/doc/diskann.md)
and [the complete Node example](https://github.com/1yefuwang1/vectorlite/blob/main/bindings/nodejs/packages/vectorlite/examples/diskann.js).

Notes for Node.js callers:

- The `insert_batch` control operation uses a tagged native pointer; it is not
  available from `node:sqlite`. Use ordinary multi-row `INSERT` statements.
- The HNSW `save`/`load` file commands do not apply to DiskANN. Current builds
  reject them with `DiskANN data persists inside SQLite; use SQLite backup instead of save/load`.
  Persist DiskANN data with a SQLite backup; the graph is stored in the SQLite
  database and survives reconnects automatically.
- Hidden `operation` and `path` columns read as SQL NULL. DiskANN status is
  `vectorlite_index_status`. `vectorlite_atomic_write` is internal.
- Direct shadow-table and `sqlite3_blob_write` edits are not a supported API.
- HNSW INSERT/UPDATE/DELETE and `save`/`load`/`load_legacy` require autocommit
  and are rejected inside a transaction. Default HNSW `load` requires a
  versioned `VLTIDX01` envelope; raw files require `load_legacy`.
- `node:sqlite` binds JavaScript numbers as SQLite REAL values. Bind rowid
  constraints, `k`, and integer HNSW `ef` as `BigInt` when they are parameters
  (for example, `db.prepare('... WHERE rowid=?').run(1n)`). DiskANN's third
  `knn_param` argument is a JSON string.

# License
This package is dual-licensed under `MIT OR Apache-2.0`. See `LICENSE`,
`LICENSE-MIT`, and `LICENSE-APACHE`.
