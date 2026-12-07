# `vectorlite` for nodejs
Vectorlite is a fast and tunable vector search extension for SQLite.
For more info, please check https://github.com/1yefuwang1/vectorlite.

Official npm releases support Linux x64, Windows x64 and macOS Apple Silicon (arm64) only. Intel macOS is not supported.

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
