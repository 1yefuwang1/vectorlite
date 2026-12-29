# API reference
Vectorlite provides the following APIs. 
Please note vectorlite is currently in beta. There could be breaking changes.
The SQL API is implemented by the Rust extension; the public `vectorlite` module and function names are unchanged. Loading requires SQLite >= 3.20, with SQLite >= 3.38 required for rowid lookup/filtering.

## Free-standing Application Defined SQL functions
The following functions can be used in any context.
``` sql
vectorlite_info() -- prints version info and the best SIMD target chosen by Highway at runtime.
vector_from_json(json_string) -- converts a json array of type TEXT into BLOB(a c-style float32 array)
vector_to_json(vector_blob) -- converts a vector of type BLOB(c-style float32 array) into a json array of type TEXT
vector_distance(vector_blob1, vector_blob2, distance_type_str) -- calculate vector distance between two vectors, distance_type_str could be 'l2', 'cosine', 'ip'
vectorlite_index_status(schema, table) -- DiskANN status JSON: published generation, pending count, current job
```
`vector_from_json` and `vector_to_json` encode and decode little-endian **float32** blobs. Half-precision HNSW tables still accept and return float32 blobs at the SQL boundary.

`vectorlite_atomic_write` is an internal DiskANN journal helper. Application SQL should not call it.

Load the extension once per process against a single SQLite runtime. Reinstalling the same API table pointer is allowed. Loading the same library into two different SQLite copies in one process is rejected.


In fact, one can easily implement brute force searching using `vector_distance`, which returns 100% accurate search results:
```sql
-- use a normal sqlite table
create table my_table(rowid integer primary key, embedding blob);

-- insert 
insert into my_table(rowid, embedding) values (0, {your_embedding});
-- search for 10 nearest neighbors using l2 squared distance
select rowid from my_table order by vector_distance({query_vector}, embedding, 'l2') asc limit 10

```
## Virtual Table
The core of vectorlite is the [virtual table](https://www.sqlite.org/vtab.html) module, which is used to hold vector index and way faster than brute force approach at the cost of not being 100% accurate.
A vectorlite table can be created using:

SQL vector inputs and outputs are little-endian float32 blobs. The declared HNSW storage type can be `float32`, `float16` or `bfloat16`; half-precision tables quantize on insert/query and dequantize when reading the vector column. HNSW metrics are `l2` (squared L2), `ip` and `cosine`. DiskANN currently supports `float32` storage with squared L2 or cosine only.

### Backend capabilities

| | HNSW | DiskANN (experimental) |
|---|---|---|
| Storage types | `float32`, `float16`, `bfloat16` | `float32` only |
| Distance metrics | `l2`, `cosine`, `ip` | `l2`, `cosine` |
| Persistence | Explicit `save` / `load` / `load_legacy` files | SQLite database |
| Transactions | INSERT/UPDATE/DELETE/`save`/`load`/`load_legacy` require autocommit and are rejected inside a transaction | Canonical writes use SQLite transactions; each maintenance step requires autocommit |
| `knn_param` third argument | INTEGER `ef` | TEXT JSON `{"search_list_size": N}` |


```sql
-- Required fields: table_name, vector_name, dimension, max_elements
-- Optional fields:
-- 1. distance_type: defaults to l2
-- 2. ef_construction: defaults to 200
-- 3. M: defaults to 16
-- 4. random_seed: defaults to 100
-- 5. allow_replace_deleted: defaults to true
-- The index is always held in memory. Persist or restore it explicitly with the
-- operation/path commands shown below.
create virtual table {table_name} using vectorlite({vector_name} float32[{dimension}] {distance_type}, hnsw(max_elements={max_elements}, {ef_construction=200}, {M=16}, {random_seed=100}, {allow_replace_deleted=true}));
```
### Breaking change: explicit index persistence

The optional **third file-path argument to `CREATE VIRTUAL TABLE` has been removed**. Existing SQL using that argument is rejected. Indexes are no longer automatically loaded when a table is created or automatically saved when the connection closes.

To migrate, remove the path argument, then issue an explicit `load` command after creating the table when you want to restore an existing index:

```sql
-- Old API (no longer supported):
CREATE VIRTUAL TABLE my_table USING vectorlite(
    embedding float32[128], hnsw(max_elements=10000), '/path/to/index.bin'
);

-- Current API:
CREATE VIRTUAL TABLE my_table USING vectorlite(
    embedding float32[128], hnsw(max_elements=10000)
);
INSERT INTO my_table(operation, path) VALUES ('load', '/path/to/index.bin');
```

For a new index, skip `load`. **Explicitly save any changes you want to retain before closing the connection**; closing without saving loses the in-memory changes. If an existing SQLite database stores a virtual-table declaration with the old third argument, that declaration also needs migration; changing only new table-creation SQL is not sufficient. Legacy index-file compatibility is described below.

Persist an index to disk, or restore a saved index into an in-memory table:
```sql
-- Save the current in-memory index to a file (overwrites if it exists).
insert into {table_name}(operation, path) values ('save', '/path/to/index.bin');
-- Load a saved index into a freshly created table. Loading replaces the table's
-- current in-memory index; on any error the existing index is left unchanged.
insert into {table_name}(operation, path) values ('load', '/path/to/index.bin');
```
New saves write a **checksummed version-2 envelope** (`VLTIDX01`) recording the vector dimension, element type (`float32`, `float16` or `bfloat16`), distance metric, normalization policy and native word size/endianness, plus a SHA-256 digest over the header and payload. These must match the receiving table on load. Default `load` accepts envelope v1 and v2 and rejects a checksum mismatch. A successful save atomically replaces the destination; a failed load leaves the live index unchanged.

Raw/legacy HNSW files from older Vectorlite builds or hnswlib require the explicit `load_legacy` operation. Raw files are host-endian and have no Vectorlite schema descriptor, so the receiving table's declaration is authoritative only for `load_legacy`. The per-vector byte size and native layout must match, but equal-width types or dimensions with the same total byte size cannot be distinguished. Loading does not convert or re-normalize vectors or rebuild the graph: declare the intended schema. To upgrade, `load_legacy` the raw file and save again to write a versioned envelope.

```sql
INSERT INTO {table_name}(operation, path) VALUES ('load_legacy', '/path/to/legacy-hnsw.bin');
```

HNSW `save`/`load`/`load_legacy` are privileged filesystem operations. When `VECTORLITE_INDEX_DIR` is set, those commands reject `..` and paths outside that directory. Unset keeps historical unrestricted paths.

HNSW INSERT/UPDATE/DELETE and `save`/`load`/`load_legacy` require autocommit. They are rejected inside a transaction. DiskANN canonical writes remain transactional.

The receiving table's `max_elements` and `allow_replace_deleted` control capacity and deleted-slot reuse after loading. Capacity is at least the loaded element count; use a larger `max_elements` to allow growth. Other graph-construction parameters come from the saved graph.

The in-memory index is held per database connection and survives schema reparses (e.g. `VACUUM`, `ALTER TABLE`, or DDL from other connections). It is lost when the connection closes unless you explicitly save it. On SQLite **3.31 or newer**, vectorlite tables are direct-only: application SQL can access them, but views and triggers cannot.

Note: `operation`, `path`, `distance`, and `filter` are reserved column names and cannot be used as the vector column name. Hidden `operation`, `path`, and `filter` columns always read as SQL NULL. Write `operation`/`path` only through `INSERT`. Bind packed little-endian 8-byte rowids to the hidden `filter` BLOB as the faster filtered-query channel alongside `rowid IN (...)`. HNSW IN and blob filters are capped and return `SQLITE_TOOBIG` when oversized. DiskANN generation, pending count and job state are read with `vectorlite_index_status`.

### Backend × `operation` / `path`

| Command | HNSW `path` | DiskANN `path` |
|---|---|---|
| `save` / `load` / `load_legacy` | Filesystem path to a versioned envelope (`load`) or raw HNSW file (`load_legacy`) | Rejected with `DiskANN data persists inside SQLite; use SQLite backup instead of save/load`. Persist with a SQLite backup. |
| `index_prepare`, `consolidate`, `index_snapshot_step`, `index_claim_build`, `index_import_step`, `index_validate_step`, `index_publish`, `index_cancel`, `index_restart`, `index_cleanup_step` | Rejected (`unknown operation`; expected `save`, `load` or `load_legacy`) | TEXT JSON for the fenced maintenance protocol |
| `insert_batch` | Not used | Tagged native descriptor |
| `knn_param` third argument | INTEGER `ef` | TEXT JSON `{"search_list_size": N}` |


You can insert, update and delete a vectorlite table as if it's a normal sqlite table. 
```sql
-- rowid is required during insertion, because rowid is used to connect the vector to its metadata stored elsewhere. Auto-generating rowid doesn't makes sense.
insert into my_vectorlite_table(rowid, vector_name) values ({your_rowid}, {vector_blob});
-- Note: update and delete statements that uses rowid filter require sqlite3_version >= 3.38 to run.  
update my_vectorlite_table set vector_name = {new_vector_blob} where rowid = {your_rowid};
delete from my_vectorlite_table where rowid = {your_rowid};
```
The following functions should be only used when querying a vectorlite table
```sql
-- returns knn_parameter that will be passed to knn_search(). 
-- vector_blob: vector to search
-- k: how many nearest neighbors to search for; bind as INTEGER
-- third argument is dispatched by SQLite type, not by table:
--   INTEGER ef: optional positive HNSW speed/accuracy parameter. Defaults to 10.
--   TEXT JSON: DiskANN options, currently only {"search_list_size": N}
-- An HNSW ef override applies only to this query; later queries without ef use the default.
-- A type mismatch is accepted by knn_param and rejected later by knn_search.
knn_param(vector_blob, k)
knn_param(vector_blob, k, ef)                         -- HNSW
knn_param(vector_blob, k, '{"search_list_size":100}') -- DiskANN
-- Should only be used in the `where clause` in a `select` statement to tell vectorlite to speed up the query using HNSW index
-- vector_name should match the vectorlite table's definition
-- knn_parameter is usually constructed using knn_param()
knn_search(vector_name, knn_parameter)
-- An example of vector search query. `distance` is an implicit column of a vectorlite table.
select rowid, distance from my_vectorlite_table where knn_search(vector_name, knn_param({vector_blob}, {k}))
-- An example of vector search query with pushed-down metadata(rowid) filter, requires sqlite_version >= 3.38 to run.
select rowid, distance from my_vectorlite_table where knn_search(vector_name, knn_param({vector_blob}, {k})) and rowid in (1,2,3,4,5)
-- Packed hidden `filter` BLOB: little-endian 8-byte rowids.
select rowid, distance from my_vectorlite_table where knn_search(vector_name, knn_param({vector_blob}, {k})) and filter = {packed_rowid_blob}
```

## DiskANN backend (experimental)

Use `diskann(...)` instead of `hnsw(...)` to store vectors and the graph in
SQLite. DiskANN currently supports `float32` squared L2 or cosine tables and
requires SQLite >= 3.38. `CREATE VIRTUAL TABLE` takes the same vector column
syntax; all `diskann(...)` options are optional:

```sql
create virtual table embeddings using vectorlite(
    embedding float32[768] cosine,
    diskann(degree=32, build_list_size=100,
            search_list_size=64, cache_bytes=67108864)
);
-- Optional per-maintenance graph-build overrides (Format 7):
-- insert into embeddings(operation,path) values
--   ('index_prepare','{"degree":64,"build_list_size":150,"quantization":"none"}');
```

Ingest works like HNSW, but `knn_search` sees only a published generation. After
a quiescent bulk load, publish the graph with the explicit `index_prepare`,
`index_snapshot_step`, `index_claim_build`, `vectorlite_index_build`,
`index_import_step`, `index_validate_step`, `index_publish` and
`index_cleanup_step` SQL calls. Recover a lost candidate with `index_cancel` or
`index_restart`. If `index_claim_build` commits durably but this connection loses
the in-memory session, recover with `index_cancel` (`force`), the original
connection, or a retry of `index_claim_build`. Use a separate worker connection
for a file-backed database and never wrap the campaign in one transaction. Each
maintenance step requires autocommit. `select vectorlite_index_status('main','embeddings')`
reports the published generation, pending count and effective build configuration.

The Python package exports `status`, `control`, `publish` and `pack_vector`.
The Node package exports `status`, `control`, `publish` and `packVector`. Those
helpers drive the same SQL protocol.

DiskANN accepts a JSON object as the third `knn_param` argument rather than
HNSW's numeric `ef`. Dispatch is by SQLite type: TEXT JSON selects DiskANN
options, INTEGER selects HNSW `ef`.

```sql
select rowid, distance from embeddings
where knn_search(embedding, knn_param(?, 10, '{"search_list_size":100}'));
```

The native tagged-pointer batch INSERT is not available through Python's
standard-library `sqlite3`; use multi-row `INSERT`/`executemany` statements. The
HNSW `save`/`load` file commands do not apply to DiskANN; current builds reject
them with `DiskANN data persists inside SQLite; use SQLite backup instead of save/load`.
Persist the database with a SQLite backup. Direct shadow-table and
`sqlite3_blob_write` edits are not a supported API. See the
[DiskANN operational guide](<../diskann.md>) and the Python
[quickstart](<../../examples/diskann.py>) and
[maintenance example](<../../examples/diskann_maintenance.py>).
