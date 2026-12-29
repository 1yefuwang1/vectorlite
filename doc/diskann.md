# SQLite-backed DiskANN

The `diskann(...)` backend stores vectors in SQLite and builds its **global
DiskANN graph** with unmodified Microsoft DiskANN 0.60.0 Rust algorithms. It is an
alternative to HNSW, not a change to HNSW's in-memory persistence or autocommit
mutation rules.

This milestone is experimental and uses a **store-first, deferred-indexing** design:

1. **Ingest** — ordinary INSERT/UPDATE/DELETE (including the native batch
   descriptor) commit canonical vectors transactionally. No graph is built.
2. **Maintenance** — an explicit SQL job builds one global graph from a frozen
   snapshot in owned RAM, then publishes it generation by generation.

Vector search sees only a **published** generation. Until a generation is
published, ingested vectors are stored and readable by rowid but do not appear in
`knn_search` results.

Supported: `float32` storage, squared L2 and cosine distance, interactive
inserts/updates/deletes, native pointer-based batch ingestion, one native OneShot
build worker, explicit publication, and **quantized navigation with exact FP32
reranking** (`quantization=auto|none|sq8|sq4|pq`). Not included: quantized
vector storage or quantized returned distances, half-precision storage, parallel
native graph construction (`workers` must be 1), inner-product indexing,
Merged/partitioned building, or background daemons.

The DiskANN deferred layout is **experimental and has never shipped**; this
build's on-disk layout (its metadata records `format_version` 7, reported as
`"format": 7` by `vectorlite_index_status`) is the only supported one. Because no
earlier format was ever released, there is no migration path: connecting a
database created by an older experimental build - Format 1 through Format 6, or
an unreleased Format-6 development build that wrote the v1 tagged-slab layout -
fails closed at connect time with `SQLITE_CORRUPT`, before any mutation, and the
index must be recreated (drop the table and rebuild it). Format 7 marks its
descriptor with `"quantization_layout": "v2-tagless"`; a descriptor without that
marker is rejected by `DiskAnnTable::open` before any row is read or written.
Earlier Format-6 measurements later in this guide are retained as historical
performance data; the storage and query design they describe otherwise carries
forward to Format 7.

The dependency is the published crates.io `diskann` / `diskann-providers` /
`diskann-utils` / `diskann-vector` / `diskann-quantization` 0.60.0 packages,
pinned exactly in `Cargo.lock`. No algorithm source is vendored or patched in
this repository, and `DiskANNIndex::multi_insert` is not used. Quantizer training
and encoding run through the unmodified `diskann-quantization` crate
(`=0.60.0`) with `Parallelism::Sequential`: the extension is single-threaded on
that path and executes no Rayon work.

## Create a table

Use a **file-backed SQLite database** for data larger than memory. `:memory:`
and memory-backed temporary databases store their pages in RAM, and a second
connection cannot open them — see [Maintenance on a worker connection](#maintenance-on-a-worker-connection).
DiskANN requires SQLite 3.38.0 or newer; loading the extension for HNSW retains
its existing minimum-version policy.

```sql
CREATE VIRTUAL TABLE embeddings USING vectorlite(
    embedding float32[768] cosine,
    diskann(degree=32, build_list_size=100,
            search_list_size=64, cache_bytes=67108864)
);
```

All options are optional; `diskann()` uses these defaults:

| Option | Default | Meaning |
|---|---:|---|
| `degree` | 32 | Target pruned graph degree; physical lists allow the pinned algorithm's 1.3× slack. |
| `build_list_size` | 100 | Candidate window during native graph insertion. |
| `search_list_size` | 64 | Default query window; effective size is at least effective k. |
| `alpha` | 1.2 | Finite pruning factor, at least 1. |
| `cache_bytes` | 67108864 | Adapter/query workspace budget in bytes. |
| `max_visits` | 65536 | Conservative per-operation/traversal work limit. |
| `quantization` | `auto` | Navigation code policy: `auto`, `none`, `sq8`, `sq4` or `pq`. |

Duplicate and unknown options are errors. Degree must be between 2 and 10000.
List sizes must be positive and no greater than `max_visits`, which is at most
`u32::MAX`. Cache values below 4096 are rejected. These options define the
declaration descriptor; a graph built for one declaration is never published into
a table with a different one.

### Per-maintenance build parameters (Format 7)

`index_prepare` (and its `consolidate` alias, and `index_restart`) accept an
optional JSON object with any subset of `degree`, `build_list_size`, `alpha` and
`quantization`:

```sql
INSERT INTO embeddings(operation, path) VALUES (
    'index_prepare',
    '{"degree":64,"build_list_size":150,"alpha":1.2,"quantization":"sq8"}'
);
```

Omitted fields inherit the `CREATE VIRTUAL TABLE` declaration; `restart` also
resets omitted fields to those declaration defaults rather than inheriting the
cancelled job's overrides. The four values are stored on the job and the
published generation, are covered by `config_hash`, and are reported as flat
fields on `current_job` and as `published_config` in `index_status`. They change
only graph construction and navigation-code policy for that generation: canonical
vectors are not re-ingested, stored vectors and returned distances remain
canonical FP32, and a later job with no overrides still uses the declaration.
Raising `degree` or `build_list_size` is admitted only when the table's unchanged
`cache_bytes` can still serve a minimal query; otherwise `prepare` and `publish`
fail closed with `SQLITE_TOOBIG` and leave the prior publication serving.

`quantization` chooses how the build stores **navigation** codes; it never changes
stored vectors, eligibility, or the distance computed for a returned row - only
which candidates navigation reaches. The default `auto` resolves
per declaration to:

* `sq8` for `dim <= 256` (one unsigned 8-bit code per dimension, plus a 4-byte
  cosine compensation);
* `sq4` for `dim >= 257` while one 3,840-byte slab still holds one whole code -
  `dim <= 7680` for squared L2 and `dim <= 7672` for cosine;
* `pq` above those ceilings, storing one product-quantization code byte per
  4-dimensional subspace.

An explicit `sq8` accepts at most 3,840 L2 / 3,836 cosine dimensions and an
explicit `sq4` at most 7,680 / 7,672; a wider declaration is rejected when the
table is declared. An explicit `pq` is accepted at any dimension; a generation
with fewer than 256 vectors uses the smallest valid codebook and falls back to a
scalar code when one fits in a slab. `quantization=none` disables navigation codes entirely: it
traverses with exact canonical FP32 vectors and writes **zero** rows to the code
table. If a build's numeric envelope cannot represent a valid quantizer (an
extreme-norm L2 vector overflowing the scalar range, or a tiny positive cosine
scale whose reciprocal overflows), the builder emits a one-row `effective_kind = 0`
header instead of failing: the generation then traverses with exact FP32 vectors
and stores no parameter or code slabs.

There is no HNSW-style preallocated `max_elements`. Sparse public rowids are
looked up through SQLite's index, and committed version identifiers are monotonic
and never reused.

## How indexing works

| Phase | Command | Committed work |
|---|---|---|
| Prepare | `index_prepare` | Creates a fenced job with a fixed cutoff and expected population. |
| Snapshot | `index_snapshot_step` (repeat) | Records the frozen `version -> entry` map and a resumable digest chain. |
| Claim | `index_claim_build` | Marks the job as owned by one worker connection. |
| Build | `vectorlite_index_build(...)` | Materializes the snapshot into owned RAM and runs native OneShot in **no** SQLite transaction. |
| Import | `index_import_step` (repeat) | Validates and stages bounded graph chunks into a candidate generation. |
| Validate | `index_validate_step` (repeat) | Re-reads staged rows against the in-memory candidate. |
| Publish | `index_publish` | One fenced metadata transition makes the candidate the published generation. |
| Cleanup | `index_cleanup_step` (repeat) | Bounded reclamation of garbage generations, graph nodes, code slabs and retired history. |

Two invariants matter:

* **Ingest never builds a graph.** INSERT/UPDATE/DELETE only write canonical
  versioned rows, so they stay O(log N) index writes.
* **Build never borrows SQLite.** The expensive phase runs in owned memory with
  the connection's transaction state verified `NONE`; other connections can keep
  reading and writing, including WAL checkpoints, throughout the build.

Everything remains inside your database file. There is no sidecar index file, no
scratch directory, and no background thread started by the extension.

### Published generations (Format 7)

Every published graph-node row is a single-table record:
`<table>_diskann_graph_nodes` is an ordinary rowid table whose `node_key`
`INTEGER PRIMARY KEY` packs the generation and the node -
`(generation_id * 4294967296) + native_local_id` - and stores the canonical entry
id, the public rowid, the node state, the adjacency and the vector. The adjacency
column precedes the vector so expansion and identity reads never walk the payload
tail. At `degree=32` the adjacency is at most 164 bytes, so a live node row is an
identity prefix plus a small blob and stays inside one 4 KiB page; only the frozen
start point also carries a `dim * 4`-byte inline vector.

The build relabels nodes in **breadth-first order from the built medoid** in owned
RAM - appending any unreachable live node in ascending original order - and
publishes that permutation. Neighbour ids are therefore small, dense and
locality-preserving: a query expands one node with one packed 4-byte-id adjacency
blob. The permutation is part of the build's SHA-256 `topology_digest`, so staged
import/validation can prove the published numbering byte for byte. On the delivery
campaign's 10,000-node fixtures the table occupied 388-389 B-tree pages (1.59 MB)
instead of Format 5's 1,433 pages (5.87 MB).

Payload authority is split (see
[Payload authority and unsupported shadow edits](#payload-authority-and-unsupported-shadow-edits)):
the node row is authoritative for `public_rowid`, `state` and adjacency, while a
live node's vector stays canonical in `<table>_diskann_entries`. A live data node
(`state=0`) therefore carries its entry id, its public rowid and an adjacency blob,
and its vector column is SQL NULL; its vector is read from the canonical entries
row by the entry id the node row carries. Only the frozen start point (`state=2`,
native id equal to the generation's `total_count`) has no entry id or public rowid
and keeps its vector inline as a bit-copy of the built medoid.

Keeping live vectors canonical is what makes the published node rows page-local:
a row is a small identity prefix plus a packed adjacency blob, so the hot graph-route
read is a single-table point read per expanded node plus, per scored candidate,
either one canonical `entries` point read (`quantization=none`) or one
navigation-code read (quantized), instead of a per-neighbour three-table join.

The adjacency is a blob of packed little-endian 4-byte `u32` **native local ids**,
in the order the builder pruned them; it carries no entry ids. Import validates
blob length (`% 4 == 0`, at most `physical_degree * 4`), id range, duplicates and
self edges, and the query path decodes every id and returns valid targets
unchanged, so retired nodes and the frozen root stay navigation bridges. A scored
candidate's canonical entry id comes from its own node row, so eligibility is
still decided from the canonical `entries` row actually read (the retire-maintained
set plus the interval rules), never from an adjacency id.

A generation's retired versions are recorded in
`<table>_diskann_generation_retired` (WITHOUT ROWID, primary key
`(generation_id, entry_id)`), and each row also carries the retired version's
`native_local_id`. The set is loaded with one indexed join to the published graph
node on `(generation_id, entry_id)`, so a swapped or bogus stored native id fails
closed with `SQLITE_CORRUPT` instead of silently re-labelling a bridge. It is
written in the same journaled transition that decrements the generation's
`eligible_count` when a supported UPDATE/DELETE retires an already-imported
version, and by import itself when a version was already retired before it was
imported. For every staged or published generation:

```
COUNT(generation_retired rows for generation g) == total_count - eligible_count
```

Import validation and publication assert that equality for the candidate, and the
start of every graph-route query asserts it for the published generation;
count-changing tampering with either side fails closed with `SQLITE_CORRUPT`.
Bounded cleanup reclaims a garbage generation's retired rows, graph nodes and code
slabs in the same bounded steps, so the equality intentionally does not hold while
a generation is being reclaimed.

#### Quantized navigation codes

A quantized generation also stores navigation codes in its tenth shadow table,
`<table>_diskann_generation_codes` (rowid table, `slab_key INTEGER PRIMARY KEY` =
`(generation_id * 4294967296) + slab_id`, `payload BLOB` of 1-3,840 bytes). The
builder packs one generation as:

* `slab_id = 0`: one fixed 64-byte little-endian `CodeHeader` - magic `VLQ6`,
  `header_version = 2`, `effective_kind` (`0` none, `1` SQ8, `2` PQ, `3` SQ4),
  metric tag, dimension, population, code stride, vectors per slab, parameter chunk
  count, code slab count, PQ geometry, parameter byte length, the 64-bit
  `params_hash64` parameter checksum, a reserved-zero `codes_hash64`, and the
  trailing 64-bit `header_hash64`;
* `slab_id = 1..=param_chunks`: the raw serialized quantizer parameters in
  consecutive `<= 3,840`-byte chunks;
* the remaining slabs: raw packed codes, exactly `slab_vec_count * code_stride`
  bytes each, with no per-slab tag or checksum.

This v2-tagless layout keeps query-time code integrity cheap. The header and the
parameter chunks are authenticated by `vlq6_hash64`, while every code slab byte is
committed to the build digest (SHA-256 over the topology, including the BFS
permutation and every slab) and compared byte for byte against the owned candidate
during staged validation before publication. At query time each read slab is
checked for its exact expected byte length and, on the SQL routes, for
`typeof(payload) = 'blob'`; a cosine generation also re-checks its compensation
finiteness, a reduced-`K` PQ generation checks `code < K`, and every generation
runs a one-seek check that no undeclared trailing slab exists. Section
[Payload authority and unsupported shadow edits](#payload-authority-and-unsupported-shadow-edits)
states exactly which post-publication code edits a query can and cannot observe.

`quantization=none` stores no code rows at all, and a numeric-envelope fallback
stores exactly one `effective_kind = 0` header row with no parameter or code
slabs; both cases traverse with exact canonical FP32 vectors.

The deferred layout has ten shadow tables per index: `<table>_diskann_meta`,
`_entries`, `_current`, `_generations`, `_graph_nodes`,
`_generation_codes`, `_generation_retired`, `_jobs`, `_snapshot_map` and
`_txn`. Format 5 had the same layout without `_generation_codes` (nine tables).
All ten are registered shadow-table suffixes of the virtual table (the module's
`xShadowName` accepts each one), and none is an editing or import API - see
[Payload authority and unsupported shadow edits](#payload-authority-and-unsupported-shadow-edits).

### Visibility while a generation is pending

* A row inserted after the published generation was built is **canonical but not
  searchable**: `SELECT embedding ... WHERE rowid = ?` returns it, `knn_search`
  does not.
* An **UPDATE** immediately hides the old published version from search and the
  new version stays pending. The row disappears from vector search until the next
  publication rather than returning a stale vector.
* A **DELETE** removes the row from later queries according to ordinary SQLite
  snapshot visibility; it is not removed retroactively from an already-open
  cursor.
* Unchanged rows keep returning results from the published generation.

Query the current state with [`vectorlite_index_status`](#status).

## Ingest

```sql
BEGIN;
INSERT INTO documents(id, title) VALUES (123, 'Example');
INSERT INTO embeddings(rowid, embedding) VALUES (123, ?);
COMMIT;
```

Public rowids are required, nonnegative, and no greater than `i64::MAX`; UPDATE
cannot change a rowid. The vector, its immutable version record, the current
rowid mapping, the canonical/eligible counters and the published/candidate
generations' retired-entry records all change inside the ordinary journaled
statement, so a failed statement or a rolled-back transaction restores the
previous canonical state exactly.

Mutation requires a rollback-capable journal mode. `journal_mode=OFF` is rejected
rather than silently changing host configuration. `MEMORY` provides statement
rollback but no on-disk crash-recovery journal; commit/power-loss guarantees also
depend on the host's SQLite durability settings.

Initial constraint handling is ABORT-only. A duplicate/constraint failure does not
implement SQL `OR IGNORE`, `OR FAIL`, or `OR REPLACE` semantics. SQLite may roll
back an entire transaction for I/O, interruption, or other severe errors: inspect
the connection's transaction state and handle SQLite's error rather than assuming
every failure preserves earlier statements.

Virtual tables retain the existing direct-only restriction: access them from
application SQL rather than through views or triggers. Join metadata by rowid and
issue coordinated writes explicitly within your application transaction.

### Native batch INSERT

Native C/Rust callers can bind a **tagged pointer to a versioned descriptor**
containing a contiguous row-major float32 matrix and explicit int64 rowids:

```sql
INSERT INTO embeddings(operation, embedding)
VALUES ('insert_batch', ?1);

-- Optional working-chunk size; default 8, accepted range 1 through 32.
INSERT INTO embeddings(operation, embedding, path)
VALUES ('insert_batch', ?1, '{"batch_size":8}');
```

`?1` must be bound using `sqlite3_bind_pointer()` with type tag
`vectorlite.batch.f32.v1`, not as an integer address or BLOB. The standalone
[public native header](<../vectorlite/include/vectorlite_batch.h>) is installed
under `vectorlite_py/include` with the extension:

```c
#include <sqlite3.h>
#include "vectorlite_batch.h"

float vectors[] = {1.f, 0.f, 0.f, 2.f, 3.f, 4.f};
int64_t rowids[] = {123, 456, 789};
BatchF32V1 batch = {
    VECTORLITE_BATCH_F32_V1_ABI_VERSION, (uint32_t)sizeof(BatchF32V1),
    3, 2, vectors, rowids
};
sqlite3_stmt *stmt = NULL;
int rc = sqlite3_prepare_v2(db,
    "INSERT INTO embeddings(operation,embedding) VALUES('insert_batch',?1)",
    -1, &stmt, NULL);
if (rc == SQLITE_OK) {
    rc = sqlite3_bind_pointer(stmt, 1, &batch,
                             VECTORLITE_BATCH_F32_V1_TAG, NULL);
}
if (rc == SQLITE_OK) {
    do { rc = sqlite3_step(stmt); } while (rc == SQLITE_ROW);
    /* Success is SQLITE_DONE. SQLITE_ROW may come from count_changes=ON. */
}
/* Preserve any error before cleanup, and check finalize's result too. */
int finalize_rc = sqlite3_finalize(stmt);
```

The descriptor is 40 bytes on official 64-bit targets, with fields
`uint32_t abi_version`, `uint32_t struct_size`, `uint64_t count`,
`uint64_t dimension`, `const float *vectors`, and `const int64_t *rowids`.
Rust callers use an exact `#[repr(C)]` counterpart and the same static tag.
Native inputs are native IEEE-754 float32 values; stored/output BLOBs retain the
little-endian float32 format.

**The caller must keep the descriptor and both readable, aligned buffers alive
and immutable until the binding is cleared, replaced, or finalized.** Resetting
the statement does not release bindings. With a NULL destructor the caller owns
all buffers. Allocation validity and actual buffer length cannot be proved from a
pointer tag; an arbitrary address with the correct tag violates the native
contract and can cause undefined behavior. The extension checks version, layout,
dimensions, nullness/alignment, length arithmetic and rowids before accessing the
bounded input. It never interprets SQL numbers as addresses.

Only `operation`, the vector column and optional `path` may be supplied; rowids
come from the descriptor and a `distance` input is rejected. Duplicate rowids
within/across chunks or already in the table abort the operation; this is
insert-only, not upsert. Empty batches are no-ops. Numeric/range checks and cosine
normalization follow ordinary DiskANN ingestion and do not modify caller buffers.

A single INSERT may describe any number of vectors. The extension copies and
normalizes bounded working chunks (8 by default, at most 32) and commits them as
one statement: **the entire INSERT has one rollback boundary**, so a failure in a
later chunk restores earlier chunks' vectors, mappings and counters. Chunking
does not commit partial results. Callers needing separate commits can issue
several bounded INSERTs, optionally under one explicit application transaction.

Canonical ingestion performs no graph work and needs no runtime: it is available
from any SQLite callback context, including inside an application Tokio runtime.
Python's standard-library `sqlite3.execute()` cannot bind tagged native pointers;
this interface is for native C/Rust clients, not a raw-address Python workaround.

## Maintenance on a worker connection

Build steps are ordinary SQL, issued by your application. The Python package
exports `status`, `control` and `publish`; the Node package exports the same
helpers plus `packVector`. Those drivers wrap the fenced protocol below,
including `index_cleanup_step`. Recover a lost candidate with `index_cancel` or
`index_restart`. If `index_claim_build` commits durably but this connection loses
the in-memory session, recover with `index_cancel` (`force`), the original
connection, or a retry of `index_claim_build`. This worker helper runs
the whole lifecycle for a **quiescent bulk load** - the application has finished
writing before maintenance starts - and elects a no-op if the table is empty.
Writes that land on another connection after the captured cutoff are valid and
simply stay pending; see [Post-cutoff writes](#post-cutoff-writes).

```python
import json
import sqlite3

TABLE = "embeddings"          # the DiskANN virtual table
SCHEMA = "main"
PHASE_CAPTURING, PHASE_IMPORT, PHASE_VALIDATING, PHASE_VALIDATED = 0, 2, 3, 4
MAX_RECORDS = 256             # default bounded step size
BUDGET = 512 * 1024 * 1024    # admission estimate, not an RSS cap


def status(worker):
    # Read-only and bounded. Always refresh from SQL after a committed step:
    # the value you read before a step is stale once that step commits.
    return json.loads(worker.execute(
        "SELECT vectorlite_index_status(?,?)", (SCHEMA, TABLE)).fetchone()[0])


def control(worker, operation, **options):
    # One autocommit statement per step; never wrap the campaign in BEGIN.
    worker.execute(f"INSERT INTO {TABLE}(operation, path) VALUES (?, ?)",
                   (operation, json.dumps(options, separators=(",", ":"))))


def maintain(database, extension):
    worker = sqlite3.connect(database, isolation_level=None)
    try:
        worker.enable_load_extension(True)
        worker.load_extension(extension)

        # This helper elects a no-op on an empty table: a bulk loader has nothing
        # to capture. The protocol itself CAN publish an explicit empty generation
        # (a build of population 0 yields zero graph nodes); it is just pointless
        # work here.
        if status(worker)["canonical_count"] == 0:
            return status(worker)

        control(worker, "index_prepare")                 # or "consolidate"
        current = status(worker)["current_job"]
        job, fence = current["job_id"], current["fence"]

        # 1. Capture the frozen snapshot in bounded steps until it is sealed.
        while status(worker)["phase"] == PHASE_CAPTURING:
            control(worker, "index_snapshot_step",
                    job_id=job, fence=fence, max_records=MAX_RECORDS)

        # 2. Claim the job for this connection, then build in owned RAM with no
        #    SQLite transaction. The candidate token is bound to this connection.
        control(worker, "index_claim_build", job_id=job, fence=fence)
        candidate = json.loads(worker.execute(
            "SELECT vectorlite_index_build(?,?,?)",
            (SCHEMA, TABLE, json.dumps(
                {"job_id": job, "fence": fence,
                 "memory_budget_bytes": BUDGET}, separators=(",", ":"))),
        ).fetchone()[0])
        token = candidate["candidate_token"]

        # 3. Import bounded chunks, then validate every chunk. Both phases are
        #    repeated: one step can never cover a population larger than a chunk.
        while status(worker)["phase"] == PHASE_IMPORT:
            control(worker, "index_import_step", job_id=job, fence=fence,
                    candidate_token=token, max_records=MAX_RECORDS)
        while status(worker)["phase"] == PHASE_VALIDATING:
            control(worker, "index_validate_step", job_id=job, fence=fence,
                    candidate_token=token, max_records=MAX_RECORDS)

        # 4. Publish atomically, then release the retained candidate RAM only
        #    after the publishing transaction has committed.
        control(worker, "index_publish", job_id=job, fence=fence,
                candidate_token=token)

        # Publication clears the active job and makes the captured population
        # searchable. pending_count is whatever arrived after the cutoff, so it is
        # reported rather than asserted: a concurrent writer legitimately leaves a
        # backlog.
        final = status(worker)
        assert final["active_job"] is None
        assert final["published_generation"] is not None
        control(worker, "index_cleanup_step", max_records=MAX_RECORDS)
        return final
    finally:
        worker.close()   # closing the connection also drops any candidate RAM


final = maintain("vectors.db", "vectorlite.dylib")
print(final["published_generation"], final["eligible_count"])
```

The phase numbers match the durable job encoding (0 capturing, 1 sealed, 2
building/importing, 3 validating, 4 validated, 5 completed, 6 abandoned), and
`index_status` reports them with the fence and cursors. Notes:

* Capturing is phase 0 and ends when the snapshot is sealed (phase 1); the loops
  above therefore stop on the first committed step that leaves their phase.
* Every loop condition is re-read from SQL after the previous step committed, so a
  finished phase is never re-run and a partially imported generation is never
  published.
* `index_publish` only accepts a fully validated candidate, so the validation
  loop must terminate on phase 4 before publication; skipping it fails closed.
* A successful publication clears the active job, so `index_status` then reports
  `active_job: null` and a `published_generation`. `pending_count` is NOT
  necessarily 0 - it counts canonical rows the published generation does not cover,
  which includes everything written after the captured cutoff. Import and validation
  cursors count **units**, where one unit is one staged row: `node_count`
  (the captured population plus the retained frozen root) plus `code_row_count`
  (the quantization header, parameter chunks and code slabs; zero on an
  unquantized generation). Both cursors must reach `total_units` before
  `index_publish` accepts the candidate.
* A lost candidate (worker killed, connection closed, job superseded) needs
  `index_restart` with a fresh fence and a new build rather than reusing partial
  SQL progress. `index_cancel` abandons the job; `index_cleanup_step` reclaims
  garbage generations and retired history in bounded chunks.
* If `index_claim_build` commits durably but this connection loses the in-memory
  session, recover with `index_cancel` (`force`), the original connection, or a
  retry of `index_claim_build`.
* The example elects a no-op on an empty table because a bulk loader has nothing
  to index. The protocol itself supports population 0: prepare, capture (nothing to
  capture), claim, build (an explicit empty generation, no native constructor),
  import and validate (no nodes) and publish all succeed, which is how to publish
  an empty generation deliberately.

### Post-cutoff writes

Native compute holds no SQLite transaction, so it does not stop ingestion: a row
committed on another connection after the job captured its cutoff is ordinary
canonical data - readable by rowid, counted in `pending_count`, absent from
`knn_search` results of the currently published generation, and picked up by the
next maintenance cycle. The bounded capture, import, validation and publication
steps are ordinary journaled SQLite statements, so like any writer they hold the
database write lock briefly and a concurrent writer can see `SQLITE_BUSY`; that is
ordinary locking, not maintenance blocking ingestion for a whole build. Publishing a candidate built from an older cutoff is therefore still a
**success**; its post-publication status is `active_job: null`,
`published_generation` set and `pending_count` equal to the rows written after
the cutoff.

An UPDATE behaves the same way for eligibility: the previous version stops
matching the published generation's eligibility immediately, so that row is
absent from vector search until its new version is published. Rows the published
generation does cover are unaffected.

Rules that matter:

* **Do not wrap the campaign in one `BEGIN`/`COMMIT`.** Each step must commit
  before it is durable. A control call that returns inside your transaction is
  not committed until you commit, and the writer lock is held until then.
* **Use a separate worker connection for a file-backed database.** The build call
  occupies its own connection for the whole native build while holding no SQLite
  transaction; your application connection keeps working. `:memory:` and
  `TEMP` databases cannot be opened by a second connection, so run maintenance on
  the owning connection there.
* **The build call is compute-only.** While it runs, the worker connection is
  busy inside that statement, but its transaction state must be `NONE`: it is
  rejected before any native construction if the connection is in an explicit
  transaction, inside a `SAVEPOINT`, holding another cursor, or already building.
  Those rejections are deliberate, not incidental.
* **The candidate lives in worker RAM.** The opaque `candidate_token` is only
  valid for that connection, schema/table lifetime, job, fence and attempt. If the
  worker process exits, the candidate is gone: cancel or restart the job (which
  allocates a fresh fence) and run a new build; durable canonical data and the
  job's SQL progress are unaffected.
* **Publication is a bounded metadata transition.** It does not rescan the
  population; full validation happened in the bounded validation steps.
* **Loading the extension twice on one connection fails closed** rather than
  overwriting the existing Vectorlite functions.

Applications can also run these calls inline, for example once after a bulk
import, accepting that the calling connection is busy during the build.

### Control operations

`path` is a TEXT JSON object. Every identifier is a JSON integer or string, never
a pointer or address.

| Operation | JSON |
|---|---|
| `index_prepare` (or `consolidate`, which is an alias) | `{}` |
| `index_snapshot_step` | `job_id`, `fence`; optional `max_records`, `max_bytes` |
| `index_claim_build` | `job_id`, `fence` |
| `index_import_step` | `job_id`, `fence`, `candidate_token`; optional `max_records`, `max_bytes` |
| `index_validate_step` | `job_id`, `fence`, `candidate_token`; optional `max_records`, `max_bytes` |
| `index_publish` | `job_id`, `fence`, `candidate_token` |
| `index_cancel` | `job_id`, `fence`; optional `force` (default false) |
| `index_restart` | `job_id`, `fence`; optional `force` (default false) |
| `index_cleanup_step` | optional `max_records`, `max_bytes` |

`max_records` defaults to 256 and accepts 1 through 256. `max_bytes` defaults to
1 MiB and must be positive and no larger than the declared `cache_bytes`.
Only one job may be active per index. Stale fences, other connections' claims and
lost candidates are reported as conflicts (`SQLITE_BUSY`) rather than silently
reused; state-changing calls always re-read the current owner and fence inside the
journaled statement.

`consolidate` is retained as an alias for `index_prepare`: it no longer performs
a synchronous rebuild.

### Build

```sql
SELECT vectorlite_index_build('main', 'embeddings', ?);
```

The third argument is a JSON object with required positive integers `job_id` and
`fence`, required positive `memory_budget_bytes`, and optional `workers` which
must be 1. The result is bounded JSON describing the candidate:

```json
{"candidate_token":"cand:...","population":10000,"node_count":10001,"root":10000,
 "medoid_ordinal":123,"edge_count":320032,"code_row_count":340,
 "effective_quantizer":3,"total_units":10341,"input_hash":"...","config_hash":"...",
 "candidate_hash":"...","retained_bytes":409152,"stats":{...}}
```

`root` is the native frozen start point (equal to the population), and native
node IDs `0..population-1` are ordinary data. An empty population produces an
explicit empty generation with no native constructor call. `code_row_count` is
the number of `diskann_generation_codes` rows this candidate staged (header,
parameter chunks and code slabs; `0` for an unquantized generation),
`effective_quantizer` is the stored code tag (`0` none or overflow fallback, `1`
SQ8, `2` PQ, `3` SQ4), and `total_units` is `node_count + code_row_count`, the
exact number of rows the import and validation cursors consume.

### Status

```sql
SELECT vectorlite_index_status('main', 'embeddings');
```

Read-only and bounded (no corpus count, no vector scan); it performs no recovery
writes and can be called on a read-only connection:

```json
{"format":7,"index_uuid":"idx:...","canonical_count":10100,
 "pending_count":100,"eligible_count":10000,"retired_count":3,"revision":412,
 "published_generation":7,"published_count":10000,"published_source_count":10000,
 "published_source_hash":"...","published_config":{"degree":32,"build_list_size":100,"alpha":1.2,"quantization":"auto"},
 "candidate_generation":null,"active_job":null,
 "current_job":null,"phase":null,"fence":null,"failure":null,"cleanup_entry_id":0}
```

`current_job`, when present, reports `job_id`, `generation_id`,
`parent_generation`, `phase`, `fence`, `cutoff_revision`, `cutoff_entry_id`,
`expected_count`, `captured_count`, `scan_entry_id`, `import_cursor`,
`validation_cursor`, `cleanup_cursor`, `source_hash`, `config_hash`,
`candidate_hash`, `snapshot_chain` and `failure_code`, plus the effective
`degree`, `build_list_size`, `alpha` and `quantization` selected for that job.

`pending_count = canonical_count - eligible_count` is the number of stored rows
that no published generation currently covers. It is the freshness backlog.
`format` is the durable layout version (`7` for this build). The deferred layout
is experimental and has never shipped, so a database from an older experimental
build (Format 1 through Format 6, or an unreleased v1-tagged Format-6 development
build) fails closed at connect time with `SQLITE_CORRUPT` before any mutation and
must be recreated.

## Query

```sql
SELECT rowid, distance
FROM embeddings
WHERE knn_search(embedding, knn_param(?, 10));

-- DiskANN's named speed/recall setting, applied to this query only.
SELECT rowid, distance
FROM embeddings
WHERE knn_search(embedding,
                 knn_param(?, 10, '{"search_list_size":100}'));

-- Only matching rows may enter the output. Other graph nodes can still provide
-- navigation bridges; this is not filtering an already-selected global top-k.
SELECT rowid, distance
FROM embeddings
WHERE knn_search(embedding, knn_param(?, 10))
  AND rowid IN (123, 456, 789);
```

The two-argument `knn_param(vector, k)` form works with either backend. A numeric
third argument remains **HNSW `ef`**. `knn_param` dispatches by SQLite type, so
DiskANN + INTEGER `ef` and HNSW + TEXT JSON are accepted by `knn_param` and
rejected later by `knn_search`. DiskANN accepts a JSON object containing only a
positive integer `search_list_size`. Filtered queries may use `rowid IN (...)`
or the packed hidden `filter` BLOB of little-endian 8-byte rowids.

Like existing vectorlite tables, queries require a KNN or rowid equality/IN
constraint. Arbitrary SQL predicates are not automatically pushed into graph
search. Request `ORDER BY distance, rowid` when SQL-level ordering is required.

On supported data, every KNN path restricts results to the published generation
**and** to versions that are still current: pending, superseded and deleted
versions are rejected before the top-k is truncated. This includes small rowid filters, large-k
requests and underfilled filtered searches that take the exact streaming
fallback, so approximate and exact paths agree on eligibility. Navigation may
read retired immutable vectors as bridges, but they cannot appear as results. An
empty published population returns an empty result even when rows are pending.

The current format changes how the graph route proves liveness and where a scored vector
comes from. It reads the published node row (identity, state, adjacency), decides
eligibility from the per-generation retired table instead of joining `entries` and
`current` for every neighbour and every scored candidate, and reads a scored
candidate's canonical vector from `entries` by the entry id its own node row
carries.

When the generation stores navigation codes (`quantization=auto|sq8|sq4|pq`),
traversal scores the cheap quantized code and keeps only a bounded top-`R` set of
candidate local ids - `R = (2*k).max(20)` for SQ8, `(3*k).max(24)` for SQ4,
`(4*k).max(L)` for PQ, always capped at the eligible count. Exact FP32 **rerank**
then re-reads those at most `R` canonical `entries` vectors with the same Highway
kernel the exact routes use, and validates the full canonical rules (node
identity, canonical interval, retirement-set agreement and `current` membership)
on every reranked candidate before truncating to `k`; the accepted rows are
projected and validated again. Returned distances are therefore canonical FP32 with zero ULP
mismatch: a navigation code can never fabricate a rowid, return a retired row or
emit an approximate or NaN distance. `quantization=none` - and every
numeric-envelope fallback - skips codes entirely and scores canonical FP32 vectors
on the traversal route through a two-table node/entries read.

On supported data this is strictly equivalent to the join rule - same rowids,
order and distance bits, on every route and at every budget. The exact routes keep
the indexed `current` join and read the canonical `entries` payload through it;
the fallback route used when the retired set cannot be admitted still joins both
tables and keeps HEAD's `current`-based classification. Navigation codes are a
hint on every route, never payload. Without a cross-query cache - a fresh
connection, a `cache_bytes` budget with no post-reader surplus, a declined
quantizer slice, or a disabled cache - a query bulk-loads codes when they are
small, memoizes touched slabs on demand for large generations, degrades to
uncached streaming, or traverses exact canonical FP32 when the workspace cannot
fit the code slice. With the
[bounded cross-query navigation cache](#cross-query-navigation-cache) described
next, the touched slabs, 4-byte adjacency lists, parsed quantizer parameters and
frozen root codes of one published generation are reused from owned Rust buffers,
while every authoritative read still comes from SQLite. The unsupported
states in which a direct shadow edit can make those routes disagree are enumerated
in
[Payload authority and unsupported shadow edits](#payload-authority-and-unsupported-shadow-edits).

Projected vector bytes are resolved **lazily**. `xBestIndex` records whether the
statement references the vector column, so `SELECT rowid, distance` returns a
projection-free row set - no vector read, no per-row vector buffer - while a
statement that does reference `embedding` resolves each row's canonical `entries`
payload inside `x_column` from the cursor's open snapshot anchor, the same
snapshot the accepted distance came from. A later same-connection update still
cannot mix an old distance with a changed vector. See
[lazy vector projection](#lazy-vector-projection).

A query also verifies two stamps before it returns rows -
SQLite's total-change counter and a shadow-schema `(count, sum(rootpage))` stamp
over the ten shadow names - so a same-connection DML write, or a shadow-table
rename/drop/CTAS-recreation, committed while the query runs fails closed with
`SQLITE_BUSY` instead of returning a time-mixed answer. Both stamps are read by
one prepared statement that is reused across capture and verification, and that
statement binds all ten shadow names once. Because SQLite can hand a row to the
application before that post-traversal verification completes, a lazily projected
row re-checks the same evidence when it is requested; the cheap path and its
stamp fallback are described in the same section. The guarantee covers
changes observed after both stamps are captured; a write that lands before the
captures complete is absorbed into the operation's snapshot (an enumerated
unsupported-state behaviour). Cursors retain a SQLite snapshot anchor; close them
promptly to release WAL snapshots. Other connections follow ordinary SQLite
isolation and `SQLITE_BUSY_SNAPSHOT` rules.

### Cross-query navigation cache

Phase 3 adds a **bounded, connection-local, non-authoritative** navigation cache
that lives between `knn_search` calls, in owned Rust buffers on the connection's
`DiskAnnTable`. It keeps the Format 7 on-disk layout, descriptor and query
semantics exactly: no format bump, no new SQL or DDL option, no new PRAGMA for the
application, and no background thread.
The cache itself retains **zero** SQLite handles across queries - no `Statement`,
no incremental BLOB handle, no `Connection` - and never shares state between
connections. Phase 4's [retained query
statements](#retained-query-statements) are a separate, read-only pool of prepared
statements on the same table, sized from a disjoint slice of the same budget.

What a connection keeps, lazily, for the one published generation its queries
actually read:

* the immutable 64-byte `CodeHeader` of that generation;
* that generation's parsed quantizer parameters plus the frozen root's
  pre-encoded codes (`CachedQuantParams`), so a warm query builds its per-query
  scorer in RAM instead of re-reading and re-encoding the root;
* the packed code slab of each node whose navigation code the traversal scored
  (`SlabCache`);
* the 4-byte adjacency list of each node the traversal expanded, including the
  frozen root's (`AdjCache`).

What stays live, canonical and read fresh from SQLite on **every** query,
including a fully warm one:

* the `read_metadata` snapshot anchor the operation pins, and the generation the
  anchor names;
* the `MutationGuard` stamps - SQLite's `sqlite3_total_changes64` and the
  ten-table shadow `(count, sum(rootpage))` stamp - captured before and verified
  after the traversal;
* the retired count, the retired set and its published-node join validation;
* the exact canonical FP32 authority for every returned row: the top-`R`
  `RerankPoint` read (or the `NodeScore` read on `quantization=none`), the
  `entries` creation/retirement interval, agreement with `generation_retired`,
  the `current` mapping, and - only when the statement selects the vector column -
  the lazy `ExactPoint` projection.

A cached slab or adjacency list is therefore a navigation hint: it can change
which nodes the traversal reaches and scores, never a returned rowid, a liveness
decision or a distance bit. Repeating a query warm and running the same query with
the cache off return identical rows, identical order and 0-ULP identical FP32
distance bits.

**Budget.** The cache never takes budget from what a query already admitted. Its
ceiling is the post-reader surplus that remains after the owner reservation, the
admitted prepared readers, the retired set, the carry, the exact-FP32 core floor,
and - on a quantized generation - the per-query scorer scratch (its lookup table,
the top-`R` rerank buffer, and at most one lazily opened miss reader). Sizing the
graph's core allowance at that floor keeps

```text
owner + readers + core floor + per-query scratch + cached navigation bytes
    <= cache_bytes
```

true at every point of lazy growth. `nav_cap` is therefore disjoint from the
owner reservation, the retained readers, the core floor and the per-query
`query_fixed` scratch: the cache cannot crowd out any of them. A miss is admitted
only while `retained_bytes() + entry <= nav_cap`; once the cache is full, later
misses are served from the operation-local buffer and are simply not retained, so
a full cache never fails a query. Before reuse a query calls `shrink_to(nav_cap)`,
which drops most-recently-added leaf entries first - preserving the early
medoid-adjacent upper-graph hubs every traversal starts from - and drops the whole
entry when even its base no longer fits. The trim is deterministic and
non-panicking: adjacency lists go before code slabs, always most-recently-added
first, and surviving containers are rebuilt with fallible reservations rather than
`shrink_to_fit`, so a rebuild that cannot allocate drops the entry instead of
aborting the query or overspending the budget. A cache warmed by a small-`L` or
unfiltered query therefore never makes a later larger-`L` or `IN`-filtered query
exceed the budget it would have had uncached, and never fails one with
`SQLITE_TOOBIG`.

**Invalidation.** An entry is reused only while its key and stamps still match.
It is dropped or bypassed as soon as any of these is observed:

1. `instance_id`, the published generation id, `source_revision`, `source_hash`,
   `config_hash`, `total_count` or `root_local_id` changes;
2. the connection is inside an uncommitted write transaction -
   `sqlite3_txn_state(db, NULL)` reporting `SQLITE_TXN_WRITE` (or an unavailable
   state): the operation bypasses and evicts the cache and never commits one, so
   `BEGIN`/`SAVEPOINT` followed by a write, a `knn_search` and
   `ROLLBACK`/`ROLLBACK TO` cannot leave rolled-back navigation state for a
   later query;
3. this connection commits any SQL DML (`sqlite3_total_changes64` moved),
   including a direct shadow `UPDATE`/`DELETE`;
4. this connection runs DDL, `VACUUM`, or a rootpage-reusing `DROP` + `CREATE`
   (`PRAGMA <schema>.schema_version` and the shadow stamp move);
5. another connection commits a write, including a cross-connection
   `sqlite3_blob_write` or a `publish` (`PRAGMA <schema>.data_version` moves);
6. a host authorizer denies `PRAGMA <schema>.data_version` or
   `PRAGMA <schema>.schema_version` with `SQLITE_AUTH`: the query degrades
   cleanly to the uncached path instead of failing;
7. the table's own write, maintenance or lifecycle hooks run - `arm_writer`,
   `suppress_writer_retention`, `select_rowids`, `destroy`, `rename` and
   `Drop` - each evicts before it changes or releases anything. A query route
   that does not probe the entry still drops it unless it can preserve it inside
   its own budget: `graph.fallback` (the three-table route a retired set that
   cannot be admitted takes), an empty result (a query whose `k` admits no row),
   a table with no published generation, and an armed Debug
   `force_nav_cache_off()` hook each drop a retained entry before they run, so
   "off" means off for every route. The exact route (`rowid = ?`, a small `IN`
   set, or a count covering the whole eligible set) now leases the entry, keeps
   it when the key matches and it fits the exact envelope, shrinks it to that
   envelope when tight, and otherwise drops it; every error, `SQLITE_BUSY` or
   write-transaction exit still drops it;
8. the query fails for any reason, or the mutation guard's verification fails
   with `SQLITE_BUSY`: the cache is stored back on the table only after that
   verification succeeds, so a failed or time-mixed operation never commits it.

The two cache-key probes in items 4 and 5 run only on the non-fallback graph
route, only after admission, and only when the post-reader surplus is positive, so
a tight budget still prepares exactly what it prepared before; see
[query accounting](#query-accounting-debug-builds) for how they are counted. The
window that remains - a page overwrite that moves none of those stamps - is
enumerated in
[Payload authority and unsupported shadow edits](#payload-authority-and-unsupported-shadow-edits).

### P0 churn and filtered KNN acceleration

Two P0 query-path fixes keep Format 7 and the public SQL surface unchanged.

**Decoupled cached `RetiredBitmap` (H3).** A generation's retirement state is a
dense `N/8`-byte bitmap (`Box<[u64]>`, one bit per published native local id),
allocated and admitted against the post-floor head rather than the reader
allowance. It therefore no longer competes with `MAX_READER_BYTES = 256 KiB`, and
a generation with more than the old ~20.5k retired rows keeps the fast graph
route. The cold loader still runs the exact `generation_retired LEFT JOIN
graph_nodes` authentication (swapped/bogus/duplicate `native_local_id`, wrong
`state`, out-of-range ids and count mismatches fail closed with
`SQLITE_CORRUPT`). The bitmap lives in `NavCache` under `CacheKey` extended with
`retired_count`, and is leased out to the operation so slab/adjacency/RowidMap
admission can never evict it mid-query; it is returned only after
`guard.verify()`. On a warm churned query the cache entry is accepted only after
a bounded **1-row** probe re-authenticates the same four retirement columns
through the host authorizer. `SQLITE_DENY` still fails closed with
`SQLITE_AUTH` and `SQLITE_IGNORE` still masks a column and fails closed with
`SQLITE_CORRUPT`; the probe is prepared only after reserving
`TRANSIENT_PROBE_RESERVE = 32 KiB` in the post-floor head, and a probe whose
measurement exceeds that reserve declines the warm path instead of overspending.
The statement window reflects exactly that probe: a warm churned query
(`retired_count > 0`) runs **1 prepare / 1 finalize** - the bounded 1-row auth
probe, which is prepared and finalized inside the operation and so stays
balanced under the statement-conservation law - while an unchurned warm query
(`retired_count == 0`) runs **0 prepares / 0 finalizes** because it never
prepares the probe at all.
`NavRoute::Local` (cache off, unreadable txn state, tight budget, declined cold
cache) charges the bitmap through `PublishedGraph::graph_core_bytes()` exactly
once alongside the readers and `REPREPARE_HEADROOM`.

**Lazy `NavCache` `RowidMap` (H2).** A filtered quantized graph query lazily scans
`diskann_graph_nodes` once per cached generation into a dense `8 B * N` native
local id -> public rowid map. The scan projects all four integer columns through
`int_projection`, validates dense `native_local_id`, positive `entry_id`,
non-negative `public_rowid` and `state == 0`, and declines gracefully on a primary
`SQLITE_AUTH` (falling back to the legacy `NodeIdentity` reader) while propagating
every other error. Before the scan is prepared, the cache is shrunk so
`retained + ROWID_SCAN_RESERVE + map` stays inside `nav_cap` at every instant; the
map is pinned across slab bucket-growth repair for the traversal and released
afterwards. `score_vectors_batch` and `rowid()` then resolve liveness plus exact
filter membership in O(1) RAM, so a warm filtered quantized graph query executes
only the two frozen-root `NodeIdentity` checks. Every candidate that reaches the
top-`R` rerank still validates the canonical three-table `RerankPoint` and, for an
`IN` filter, its membership in the caller's set, so a stale or tampered map can
never return a non-matching rowid, a retired row or an approximate distance.

**Compact sorted `RowidSet`.** A `rowid IN (...)` filter is one compact
`Vec<u64>` (`RowidSet`) rather than a `HashSet<u64>`, so a filter slot costs `8 B`
of the owner reservation instead of `64 B` and materializing a literal list is one
append per rowid: SQLite's all-at-once `IN` ephemeral index delivers non-negative
rowids in ascending `i64` order, so the sorted fast path runs no hash and no sort.
The set is always strictly ascending and duplicate-free. An adjacent duplicate is
skipped in O(1), a decrease - which is also how a negative SQLite rowid wraps
above `i64::MAX` through `int64() as u64` - opens the unsorted window, and that
window is compacted in place every `limit * 2` rows, so a duplicate flood can
never grow past the transient bound and a legitimate list is never rejected.
Bounded growth uses `try_reserve_exact` clamped to `limit` (sorted) or `limit * 2`
(unsorted); the HNSW path stays unbounded and fallible. Membership is an O(1)
empty/min/max reject followed by one binary search, which keeps a `2,200`-candidate
graph traversal cheap at `250,000` ids. `select_rowids()` and the exact `IN` scan
iterate the set in its invariant order, so rowid probes are deterministic and
ascending instead of following SQLite's list order or a process hash seed.

**Calibrated exact cutoff and adaptive filter beam.** A filtered `rowid IN` set of
at most `FILTERED_EXACT_MAX_IDS = 512` ids takes the exact route when the eligible
population is larger than the cutoff and the visit budget covers every probe plus
its lazy projections; smaller tables keep their historical exact rule. Above the
cutoff a quantized graph query may widen its search list on very low selectivity
(`inv_sel >= 25`, i.e. `< 4%`): `1x/2x/4x/6x`, capped at `800`, and only when
`max_visits >= 16_384` and a descent-aware traversal + rerank + lazy-projection +
shortfall reserve fits inside `0.75 * max_visits`. Widening is a single-pass
decision made before the traversal - the per-operation visit counter is never
reset - so tight `max_visits` fixtures stay at `base_l`, and an explicit
`search_list_size` at or above `800` is never shrunk.

**`exact_route` cache preservation.** An exact route leases the navigation entry
too, trims stale retained statements to its own envelope, and preserves a
key-matching entry when it fits `budget.head_bytes() - envelope - REPREPARE_HEADROOM`;
it shrinks the entry when tight and drops it when even that cannot fit. The
survivor is pre-shrunk to `head_bytes - allowance - REPREPARE_HEADROOM` *before*
any reader statement is prepared, so a large-`IN` exact query's whole statement
allowance and its frozen-root read fit next to it, and it is shrunk or evicted
again after the trim, immediately before the root is read. The survivor travels
in `PublishedGraph::nav_cache`, so it is committed only after `guard.verify()`
and evicted on every error, `SQLITE_BUSY`, write transaction or
`force_nav_cache_off()` exit. This removes the cold-cache spikes that a raised
exact cutoff would otherwise introduce on mixed exact/graph workloads.

### Lazy vector projection

Phase 4 (slice 1C) makes the accepted-row vector projection lazy. It is a
query-path change only: `FORMAT_VERSION` stays `6`, and there is no new SQL
option, DDL option or PRAGMA.

`xBestIndex` tells the query whether the statement references the vector column.
When it does not - `SELECT rowid, distance`, the measured warm shape - `knn_search`
returns a projection-free row set: `x_column(COL_VECTOR)` is never invoked, no
`ExactPoint` vector read runs, and no per-row `Vec<u8>` projection buffer is
allocated. When it does - `SELECT rowid, embedding, distance`, `SELECT *` - each row
is resolved the first time SQLite asks for it, inside the cursor's open
`snapshot_anchor`, under the callback guard, with:

* **A one-row repeat cache.** A second reference to the same row's vector
  (`SELECT rowid, embedding, length(embedding)`) is served from the row buffer just
  read - zero extra SQL and zero extra owner visits - so the reader executes once
  per projected row, not once per reference.
* **Atomic `max_visits` admission before the first projected row.** The first
  `x_column(COL_VECTOR)` call for a row checks
  `remaining_visits >= results.len() - current` before the row is emitted (at row 0
  that is `results.len()`), so an exhausted budget fails with `SQLITE_TOOBIG` and
  **zero rows served** instead of a truncated result set. Post-filtered queries are
  the documented exception: SQLite calls `x_column` only for rows its `WHERE` clause
  keeps, so a post-filter that excludes every row never charges a projection and
  returns `[]` cleanly, while a post-filter that skips the leading rows admits
  exactly the rows it still projects.
* **A fast mid-cursor mutation guard.** Rows can reach the application before the
  post-traversal stamp verification completes, so each lazily projected row
  re-checks the same evidence: `sqlite3_total_changes64` first (a pure memory read,
  no SQL), then the retained `PRAGMA <schema>.schema_version`. A same-connection
  DML or shadow-table DDL between `x_filter` and `x_column` moves one of them and
  fails closed with `SQLITE_BUSY` after evicting the retained statements and the
  navigation cache. The ten-table `ShadowStamp` runs only when `schema_version`
  moved, is unavailable, or a host authorizer answered `SQLITE_AUTH`; that keeps a
  projected warm query at one cheap pragma read per row instead of a ten-table
  scan. A cross-connection WAL commit moves neither stamp on this connection and is
  isolated by the open read snapshot, exactly as for an unprojected query. The
  threat-model window is unchanged in kind: a host that writes
  `PRAGMA schema_version = N` directly to the schema cookie is performing
  documented SQLite corruption, which is outside the supported surface (see
  [Payload authority and unsupported shadow edits](#payload-authority-and-unsupported-shadow-edits)).
* **The eager path's validation, unchanged.** The read still proves generation
  identity, the reranked entry id on a quantized route, the canonical interval,
  the exact committed byte length, and vector finiteness before any byte reaches
  SQLite.

Any error from a lazily projected row - the admission check's `SQLITE_TOOBIG`, the
guard's `SQLITE_BUSY`, an identity/type/length/finiteness `SQLITE_CORRUPT`, or a
transient BLOB or I/O error - evicts the connection's retained query statements
(and `SQLITE_BUSY` from the mid-cursor mutation guard also evicts the navigation
cache). The pool has that one eviction point in the projection path, so no
`x_column(COL_VECTOR)` failure can leave retained statements describing a read set
this cursor can no longer prove; advancing the Tier-B epoch also makes `x_close`
finalize a leased anchor instead of returning it.

`select_rowids()` - the rowid-equality and `IN` path - keeps its eager projection,
so its admission math and results are unchanged.

**`quantization=none` keeps its D10 checks and its visit count.** On the unquantized
non-fallback traversal route the scored candidates come from a two-table
node/entries read that never joins `diskann_current`, so a deleted or repointed
`current` row used to be observed only while projecting. The query now proves that
membership itself before any row is emitted, with one **vector-less
`QSLOT_CURRENT_VERIFY` read** (`exact_sql(table, true, false)`) per accepted winner,
charging one owner visit each. That keeps D10's `current`-membership rows identical
on `SELECT rowid, distance` - a deleted or repointed `current` row still fails closed
with `SQLITE_CORRUPT` - and sets `current_verified_in_filter`, so a projected
`quantization=none` query does **not** charge those visits a second time in
`x_column`: the pinned total stays `expansions + 2*scored + decision + 2*k` for both
statement shapes. The small trade-off is one extra vector-less check per winner
even when the vector column is selected. The quantized, `exact_route` and
three-table `fallback` routes already validate `current` while reranking or reading,
so they run zero `QSLOT_CURRENT_VERIFY` reads.

**`ExactUnfiltered` and `NodeExpand` are lazy too.** `ExactUnfiltered` is no longer
part of the graph reader plan; it is prepared only for the exact route (`rowid = ?`,
a small `IN` set, or a count covering the eligible set) or when a traversal
shortfall actually needs the exact stream. `NodeExpand` is deferred on a warm
navigation-cache hit until a cold traversal or an adjacency miss requests
neighbours. A normal graph query therefore prepares neither, cold or warm.

### Retained query statements

Phase 4 (slice 1E) keeps a small pool of **read-only** prepared statements on the
connection's `DiskAnnTable`, so a warm query re-executes them instead of compiling
them again. It is still zero on-disk change: `FORMAT_VERSION` stays `6`, and no SQL,
DDL or PRAGMA surface is added for the application.

The pool holds thirteen slots, every one a `SELECT` or a read-only `PRAGMA` - no
DML, and no borrowed pointer survives a callback:

| Tier | Slots | Statements |
|---|---|---|
| A - per-route readers | 0-5 | `NodeExpand`, `RerankPoint`/`NodeScore`, `NodeIdentity`, `ExactUnfiltered`, `ExactPoint`, `CURRENT_VERIFY` |
| B - setup | 6-12 | metadata anchor, ten-table shadow stamp, generation, retired count, `PRAGMA data_version`, `PRAGMA schema_version`, frozen-root score |

`QSLOT_ROOT_SCORE` is the one Tier-B slot that is not a setup read: it is admitted
lazily from the exact FP32 traversal, so a warm `quantization=none` query neither
prepares nor finalizes it, and a quantized route never touches it because its root
is scored from the setup-time code distance.

**Lifecycle.** A slot's statement is taken out of the pool before it is stepped and
returned only after it drains to `DONE`; any error finalizes it instead. A cold
route reader is never admitted mid-operation: the query steps it from an
operation-local staged list that touches neither the pool nor the retained gauge,
and `commit_query_statements()` admits those staged readers - Tier-A before
Tier-B, inside `admitted_cap` - only after `MutationGuard::verify()` has proved the
snapshot did not move. A failed, demoted, disabled or never-admitted operation
finalizes every staged statement instead, so a staged statement is either committed
by a verified operation or closed by the one that staged it. The
metadata anchor is the one statement held across rows: the cursor keeps it open on
`Step::Row` while it serves rows, and `x_close`/`x_filter` return it through
`Statement::reset_read_anchor()` - a narrow reset that accepts `Ready | Row | Done`
and still rejects `Failed`. Resetting it returns `sqlite3_txn_state` to `NONE`, so
`vectorlite_index_build`'s transaction-free guard, `DROP TABLE`, `VACUUM` and
`DETACH` keep working after a cursor closes. An anchor is put back only when the
Tier-B epoch still matches the `AnchorLease { tier_b_epoch, bytes }` the cursor
holds; otherwise it is finalized and the retained gauge drops by exactly one, so a
lease can never credit bytes an eviction already reclaimed.

**Budget: two strictly disjoint tiers.** Retained statements are paid for inside
`cache_bytes` from the same post-reader surplus the navigation cache uses, and the
split happens *before* `open_navigation()` opens the cache:

```text
raw_surplus >= 2 * cursor.remaining():   tier_b_budget = cursor.remaining()
                                        nav_surplus  = raw_surplus - tier_b_budget
                                        admitted_cap = tier_a_bytes + tier_b_budget
raw_surplus <  2 * cursor.remaining():   tier_b_budget = 0
                                        nav_surplus  = raw_surplus
                                        admitted_cap = tier_a_bytes
```

On a normal budget - a 64 MiB `cache_bytes` table leaves a surplus far above
`2 * cursor.remaining()` - the setup statements get the whole remaining Tier-A
allowance reserved first (the six setup and pragma slots measured 66,704 B of
`MEMUSED` on the campaign host, well inside the 256 KiB reader reserve) and the
cache receives only what is left, so a live Tier-B slot and a cache entry can never
overlap during traversal. On a tight budget no Tier-B statement is retained:
Tier-B is evicted before the cache opens and the cache receives every surplus byte,
while Tier-A readers keep the query's ordinary reader allowance. A lazily admitted
`ExactPoint` is capped by `admitted_cap`, so it can never encroach on the reserved
Tier-B space or on the cache.

**Eviction and mutual exclusion.** The pool is finalized and its Tier-B epoch
advanced whenever the retained read set is invalidated: `arm_writer`,
`suppress_writer_retention`, `select_rowids`, `destroy`, `rename`, `Drop`, a forced
demotion, the Debug `vectorlite_test_force_query_readers_off()` hook, the routes
that never probe an entry (no published generation, an empty result,
`graph.fallback`, a zero reader allowance), and any query error including
`SQLITE_BUSY`. The pool never coexists with the write path's
`WriterStatements`: every writer arm or suppression finalizes it first, and a query
releases the writer set before it starts. Multi-cursor self-joins and
`SQLITE_TXN_WRITE` queries still work - a second cursor gets a transient anchor that
is finalized on its own `x_close`, and read-only slots can be reused inside an outer
write transaction because resetting a statement cursor neither commits nor aborts
it.

**Metering and degradation.** `MEMUSED` is sampled once per admitted statement and
re-measured only when SQLite reports a transparent reprepare (the statement's
`reprepares()` counter moved), with the largest statement demoted first - Tier-B
before Tier-A - if the envelope grew; a re-measure that cannot produce a sample
finalizes that statement. A host authorizer that denies
`PRAGMA <schema>.data_version` or `PRAGMA <schema>.schema_version` with
`SQLITE_AUTH` makes the pool drop that slot and degrade to the uncached
path instead of failing the query.

Everything authoritative is still read per query: the snapshot anchor, the mutation
stamps, the generation, the retired set, and every returned row's canonical FP32
rerank and projection all come from SQLite, and the pool retains no vector, rowid
or liveness decision of its own.

## Payload authority and unsupported shadow edits

The current format splits payload authority by field, independently of the route:

* **Query-time payload authority:** the published node row is authoritative for
  `public_rowid`, `state` and adjacency on every route (including the
  three-table fallback and the exact routes' identity checks), while **live
  vectors are authoritative in canonical `entries`** and are read by the entry id
  the node row carries on every route. Only the frozen start point keeps its
  vector inline and reads it from its node row. On `quantization=none` the
  traversal route scores a live candidate with one canonical `entries` point
  read; the exact and projection routes read canonical `e.vector` through their
  indexed join; the fallback projects `e.vector` for live rows and `n.vector` for
  the frozen start point. Authority is therefore route-independent.
* **Quantization codes are navigation hints, never payload authority.** No returned
  distance, rowid or liveness decision is derived from a code byte. On a quantized
  generation (`auto|sq8|sq4|pq`) canonical `entries`, its creation/retirement
  interval and `generation_retired` agreement - plus the `current` mapping
  (`c.entry_id == n.entry_id`) - are validated on **every top-`R` reranked
  candidate before truncation to `k`** and again on all `k` projected rows. A
  quantized query can therefore never return a retired row, fabricate a rowid, or
  emit an approximate or NaN distance.
* **Canonical `entries` and `current` are authoritative for ingest, build,
  snapshot/import validation and publication**, exactly as before. The frozen start
  point follows the same rule Format 4 already used for its frozen vector.

A practical consequence is that query-time corruption detection covers both halves
of the split: damaged published node `public_rowid`/`state`/adjacency payloads
and every canonical vector read a query actually uses fail closed inside the query
(every read keeps its type, length, role and interval guards), while canonical-row
damage the query never reads is caught by the next snapshot/build/import
validation - only for the versions that validation actually reads. On a quantized
generation the canonical half narrows to the reranked top-`R` set and the returned
`k` rows: a node that is only scored from its navigation code is never canonical
authority, so damage there is recall-only and is covered by
`quantization=none`, by the exact routes, and by the next build or validate.
Snapshot capture and import validation materialize a bounded, ordered window of
versions and stop when the expected population is reached, so a trailing retired
version can be skipped; canonical edits that satisfy those identity/window checks
are not errors, they change what a later build captures.

**Supported states are strictly equivalent within one declaration.** For every
state reachable through the supported SQL surface - INSERT/UPDATE/DELETE
(including statement and savepoint rollback), the native batch INSERT, and the
control/build/publication calls - and for a connection with no write during the
operation, every KNN query returns the same rowids, in the same order, with the
same distance bits on every route and at every budget, including tight budgets
that force the three-table fallback or decline the quantizer slice.
`quantization=none` additionally matches Format 5's results byte for byte, while a
quantized declaration returns canonical FP32 distances for the rows it selects
(never a retired or fabricated row) with recall tracked within the measured
bounds. `max_visits` outcomes are unchanged because owner visits for the same
traversal are accounted the same way.

Everything below is reachable **only** by direct shadow-table writes,
shadow-table DDL, or reentrant host callbacks. None of it is reachable through
the supported API. The previous backend observed several of these through its
per-read `entries`/`current` joins (typically by erroring or excluding a row);
the rows below state what the current format does instead and where, if anywhere, the state
is caught. Phase 3's [navigation cache](#cross-query-navigation-cache) stores
copies of navigation bytes and adds no authority of its own: it can only extend
the window in which a hint that was already read is reused, and the last two rows
enumerate where that window is not closed. Phase 4's
[retained statements](#retained-query-statements) and
[lazy projection](#lazy-vector-projection) add no authority either: a retained
statement compiles the same SQL and executes it against the same snapshot, and a
lazily projected row re-checks this connection's mutation stamps when it is
requested.

| Unsupported state | Format 6 behaviour | Limit / where caught |
|---|---|---|
| `entries.vector` damaged after publication (shadow UPDATE or `sqlite3_blob_write`) | on a quantized generation every candidate that reaches top-`R` is reranked from its canonical `entries` vector under the usual type/length/identity/interval guards, so damage on a reranked or returned row fails closed with `SQLITE_CORRUPT`; a node that is only scored from its navigation code is never read canonically. `quantization=none`, the exact and fallback routes, and the accepted-row projection read canonical `e.vector` as before | entries a query never reranks or projects are caught by the next snapshot/build/import validation, for the versions it reads; a same-length finite-byte rewrite is not detectable by type/length guards (the B1-accepted class) and is recall-only on quantized navigation |
| `entries.retired_revision` edited, with or without deleting or restoring the matching `current` row | **retire-direction** (an unbooked retirement revision on a live entry, or a booked entry whose revision is cleared): a reranked candidate fails closed with `SQLITE_CORRUPT` - interval bounds first (creation inside the snapshot, retirement after creation and no later than the anchored metadata revision), then exact agreement between the entries revision and the retire-maintained set, where a present revision outside the set and a set member with a NULL revision are both corruption. `quantization=none` keeps the Format-5 traversal rules; the exact routes keep HEAD's `retired_revision IS NULL` interval rule; the fallback keeps its classify asymmetry; a correctly booked non-current bridge stays navigable and is never returned because rerank keeps only live rows. **Un-retire variant with a restored `current` row:** a reranked candidate still fails closed, while the fallback and the exact point/small-`IN` shapes serve the stale row as HEAD's join would and the unfiltered exact shape fails its population/`eligible_count` guard exactly as HEAD does | **fail-closed on every reranked and returned row and on `quantization=none`; unobserved for a navigation-only node that never enters top-`R`**, route-divergent where HEAD is permissive, and never a wrong row for a quantized result; pinned per variant |
| `current` row deleted or repointed without retiring the version | on a quantized generation all top-`R` reranked candidates validate `c.entry_id == n.entry_id` **before truncation to `k`**, so a deleted or repointed `current` row fails closed with `SQLITE_CORRUPT` even when the affected candidate is a runner-up that would not be returned; the `k` projected rows are validated again. `quantization=none` keeps Format-5's projection-time detection; exact point/`IN` probes observe the edit and exclude the row; an unfiltered exact scan fails closed on its population/identity checks; the three-table fallback observes the edit | documented divergence: the traversal route no longer joins `current` per neighbour, which is exactly the join this format removes; quantized generations additionally observe it on the whole top-`R` set |
| Count-changing tamper with `generation_retired` or the generation counters | graph-route queries fail closed with `SQLITE_CORRUPT` at the operation-start count invariant. The cold `load_retired_bitmap` additionally joins `generation_retired` to the published node on `(generation_id, entry_id)` and fails closed on a swapped `native_local_id`, a missing node, a non-`state=0` node, a duplicate native id or an out-of-range id (this join costs nothing when `retired_count == 0`); the warm path re-runs the same four-column authentication on one row; exact routes keep their `current`/population behaviour | a **count-preserving** substitution of one retired id for another passes the count, but the substituted node's rerank validates its own set membership, so it is never returned; navigation-only misclassification of a bridge is recall-only |
| Published node row deleted, then traversed | `SQLITE_CORRUPT` on the actual adjacency/state/identity read (the start point's vector for the frozen root); on a quantized generation a deleted row that reaches top-`R` also fails the rerank node read | a deleted edge target the traversal never visits or scores can go unobserved; import validated every adjacency id. A live row's vector column is not query authority on the traversal route; the fallback's role check still requires it to be NULL |
| Reentrant same-connection write, or shadow-object-relocating DDL (rename, drop, CTAS recreation) during an operation | fails closed with `SQLITE_BUSY` and no rows, from the two stamps: SQLite's total-change counter and a shadow-schema `(count, sum(rootpage))` stamp over the ten shadow names. A lazily projected row re-checks the same evidence when SQLite requests it, so a write between `x_filter` and `x_column` also fails closed with `SQLITE_BUSY` - after any rows SQLite already emitted | the guarantee covers changes observed after both stamps are captured; a write that lands before the captures complete is absorbed (next row) |
| Write landing between the metadata anchor opening and the completed stamp captures | absorbed into the operation's snapshot: the query runs on a self-consistent post-write state instead of `SQLITE_BUSY`. The pinned fixture's outcome is the traversal route accepting a row whose accepted-row projection then fails closed | other collateral outcomes, including ordinary SQL errors, remain possible in this window |
| Root-preserving shadow-definition change (column rename, `ADD COLUMN ... GENERATED ... VIRTUAL` substitution) | the stamps do not move; routes that read the altered column serve the substituted values, while a substitution on the no-longer-query-read live vector column changes no served row - so there is **no** wrong-rows guarantee for this class. In Format 6 both `NodeScore` (two-table) and `RerankPoint` (three-table) cross-check `e.public_rowid == n.public_rowid`, so a generated substitution on `graph_nodes.public_rowid` fails closed with `SQLITE_CORRUPT` during scoring/rerank even when the query is unprojected, not only at the accepted-row projection | enumerated undetected divergence for every other substituted column; a fresh statement after the change fails closed through the schema validation |
| Permutation of shadow-table names that preserves the aggregate `rootpage` sum (for example an `entries`<->`current` swap) | for the pinned `entries`<->`current` swap the swapped `entries` name has no `vector`/`created_revision` column, so the vector-bearing exact-point, small-`IN`, unfiltered-exact and three-table fallback plans all fail closed at the collateral reprepare with an ordinary `no such column` SQL error and serve no rows (the pre-lean stale-row outcome required the inline-vector payload); a permutation that preserves every column a route reads can still compile and is not detected | enumerated undetected divergence; deterministic probes pin every documented outcome per route |
| Published adjacency or node payload rewritten in place with the same length (shadow UPDATE or `sqlite3_blob_write`) | the expansion decoder validates `length % 4 == 0`, at most `physical_degree` entries, every id `<= root`, no self edge and no duplicate, and fails closed with `SQLITE_CORRUPT` otherwise. A rewrite that stays structurally valid changes which nodes the traversal visits - recall-only, exactly like a graph edit - while identity, state and `public_rowid` are re-read per node, so a relabelled node still fails the identity/role checks and cannot fabricate a returned rowid | structurally valid same-length adjacency rewrites are not detectable and are this row's B1 class; the node row is an ordinary rowid table in Format 6, so a host `sqlite3_blob_write` can open its payload (Format 5's `WITHOUT ROWID` node table could not) |
| Reentrant `sqlite3_blob_write` or second-connection UPDATE on a scored canonical vector mid-operation | the in-flight statement keeps its SQLite snapshot (pre-mutation bytes); a fresh statement reads the rewritten bytes, and a same-length finite rewrite passes the type/length guards, so no query-time detection is promised for the second-connection case (the B1-accepted same-length-rewrite class). A same-connection write fails closed with `SQLITE_BUSY` through the change counter | pinned per class. On a quantized generation the rewrite is observed by the top-`R` rerank, which is canonical authority for every row the query can return |
| `generation_codes` header or parameter chunk edited after publication | `SQLITE_CORRUPT` at query start: the 64-byte header is authenticated by `header_hash64` and every parameter chunk by `params_hash64`, and `header_version` must be `2` with a zero reserved `codes_hash64`; magic, version, reserved byte, geometry and population/dimension/metric mismatches all fail closed | header/parameter damage is always observed by a quantized query; the generation fails closed rather than silently losing navigation codes |
| Structurally valid same-length rewrite of **code-slab bytes** after publication | **recall-only, like `entries.vector`**: a query verifies each slab's exact expected byte length, the SQL routes' `typeof(payload) = 'blob'`, cosine compensation finiteness, PQ `code < K` bounds and the one-seek trailing-slab absence, then scores navigation codes; changed bytes change only which candidates reach top-`R`, never a distance or rowid, because every returned row is reranked from canonical FP32 with the full canonical validation described above. Wrong length, non-blob storage on the SQL routes, a missing touched slab, a non-finite cosine compensation, an out-of-range PQ code or an undeclared trailing slab still fails closed with `SQLITE_CORRUPT` | same-length code-byte rewrites are explicitly not detectable (v2-tagless drops the per-slab tag); on `MemoizedBlob`/`BlobStreaming`/`SqlStreaming` a missing or short **untouched** slab is naturally unobserved until touched, and is caught on touch, on a later `InMemory` bulk load, or by the next build/validate. `quantization=none` stores no code rows and is unaffected; a slab this connection already cached as a navigation hint is not re-read until that entry is invalidated, which the next two rows cover |
| Optional `sqlite3_blob_*` internal read path | when the host exposes it, the extension opens `generation_codes.payload` **read-only** (`flags = 0`) and only for internal slab reads; `diskann_entries` is never opened this way, so canonical eligibility SQL is never bypassed. `sqlite3_blob_open` does not fire SQLite's `SQLITE_READ` authorizer callback | a pure optimization: a `SQLITE_OMIT_INCRBLOB` host, or a host that denies the open, routes to bounded SQL slab reads with identical rows and distance bits. A failed `reopen` invalidates and closes the handle; ordinary host errors (`SQLITE_INTERRUPT`, I/O, `SQLITE_NOMEM`, busy/locked/full/auth) propagate verbatim, and only an ambiguous `SQLITE_ABORT`/`SQLITE_ERROR` runs one bounded guarded probe to confirm a missing or malformed slab (`SQLITE_CORRUPT`). Pinned by Debug counters (`blob_opens == blob_closes`) and by forced-error and fallback queries |
| Same-connection `sqlite3_blob_write` on a navigation byte this connection already cached (`generation_codes.payload` slab or published adjacency) | `sqlite3_blob_write` overwrites pages through the BLOB handle without changing `sqlite3_total_changes64`, `PRAGMA <schema>.data_version` or `PRAGMA <schema>.schema_version`, so a slab or adjacency list already held by the connection can keep serving the pre-edit hint until one of the invalidation triggers fires. The write must keep the same length, and a structurally valid adjacency rewrite is the recall-only class of the row above. Changed hint bytes change only which candidates reach top-`R`: every returned rowid, its liveness and its FP32 distance are re-read from canonical `entries` + `current` on the same query | residual unsupported class, matching Format 6's classification of same-length code/adjacency rewrites: no rowid, retired row or approximate distance becomes reachable, only navigation (recall) can differ. A fresh connection, or any trigger listed under [cross-query navigation cache](#cross-query-navigation-cache), drops the hint |
| Same-connection `sqlite3_backup` into an already-open destination connection | the backup writes pages through the destination pager, so it moves none of `sqlite3_total_changes64`, `PRAGMA <schema>.data_version` or `PRAGMA <schema>.schema_version` either. An already-cached slab, adjacency list, header or quantizer parameter set can serve pre-backup navigation until invalidated; a backup that changes the schema, a rootpage or the stamp-visible shadow names is caught by `schema_version` and the shadow stamp on the next query, and a query that reads a slab the overwrite truncated fails its length/type guard with `SQLITE_CORRUPT` | same residual recall-only class. The destination connection's canonical rerank and projection still read whatever `entries`/`current` the query's snapshot holds, so it returns either validated canonical rows or an error - never an unvalidated row taken from a cached hint |

These limitations are why the application-facing rule stays unchanged: write
only through the virtual table. Direct shadow edits are not a supported API, and
the table above is the complete enumeration of what can diverge when that rule is
bypassed.

## Vector representation and numeric policy

SQL inputs and outputs remain little-endian float32 BLOBs. L2 stores float32
values unchanged and reports **squared** distance. Cosine normalizes both stored
vectors and queries once, at ingest, using the existing SIMD policy and reports
`1 - dot`; reading the vector column returns the normalized representation, not
the original unscaled input. Zero vectors retain the existing zero-normalization
behavior. A build consumes already-normalized bytes and never renormalizes them.

DiskANN rejects NaN/infinity and dimensions that do not match the declaration. To
avoid overflow in graph distances, L2 inputs require squared norm no greater than
`f32::MAX / 4`. Cosine inputs require a finite float32-compatible norm. Nonfinite
computed distances are errors. These DiskANN checks do not change HNSW's numeric
policy.

The per-vector finiteness check is an 8-wide bitwise IEEE-754 exponent test
(`EXP_MASK = 0x7f80_0000`): a value is `±Infinity` or a `NaN` exactly when every
exponent bit is set, so one AND per lane proves finiteness with no floating-point
comparison at all. It is pure safe Rust - zero `unsafe`, zero FFI - and exactly
equivalent to the previous per-element scan across every bit pattern (`±0.0`,
subnormals, normals, `±Infinity`, quiet and signaling `±NaN`).

## Memory and limits

`cache_bytes` is an **adapter/query workspace** budget: admitted result sets,
filter/projection accounting, and the bounded SQL-adapter buffers described
below. It is not a process-wide RSS cap. `max_visits` bounds traversal work per
operation across roughly shared allowances. Exceeding a limit returns an explicit
error; nothing is silently truncated.

A query admits its prepared readers from this workspace after the owner
reservation and, on the graph route, the core scratch floor, with a 256 KiB
aggregate reserve bound and 16 KiB reserved for transparent reprepare. The
`MEMUSED` sample for a retained shape is taken once at admission and is
**re-measured only when SQLite reports that the statement reprepared** (the
statement's `reprepares` counter changed), so an unreprepared reader is never
measured twice; a re-measure that cannot produce a sample finalizes the reader and
demotes that shape to its scalar path.

There are five reader shapes: **NodeExpand** (published node identity plus
adjacency, no vector), **NodeIdentity** (published node identity columns only - the
smallest prefix, used for state/role checks, carry misses and decision reads), the
two indexed exact shapes that join canonical `entries` and `current` -
**ExactUnfiltered** and the **ExactPoint** shape shared by point probes, `IN`
probes and the lazy accepted-row projection - and **Slot 1**, whose prepared form
depends on the declared policy. A sixth read is the vector-less
**CURRENT_VERIFY** variant of the point shape, used only by the unquantized
non-fallback traversal to prove `current` membership for its accepted rows (see
[lazy vector projection](#lazy-vector-projection)). With `quantization=none` Slot 1
is a 9-column two-table **NodeScore** read (published node left-joined to canonical
`entries`, no `current` join), so exact-FP32 traversal scores a candidate in one
statement.
With `quantization != none` Slot 1 is a 10-column three-table **RerankPoint** read
(node, canonical `entries`, `current`) used by the exact top-`R` rerank, and
reused without the `current` requirement when a quantized generation declines its
code slice or stores an `effective_kind = 0` fallback, so the exact-FP32 path
keeps Format 5's projection-time semantics and never costs a second prepare. Every
reader is used for the duration of one operation; unless a read-only statement is
kept by the [retained query statement](#retained-query-statements) pool after it
drains, it is finalized before the query returns. When a shape cannot be prepared
or admitted, that shape silently falls back to its scalar
prepare/step/finalize path, so admission never changes results.

The graph route admits two more operation-local shapes from the same allowance:

* **The published generation's retired-entry bitmap.** One indexed count, then a
  dense `N/8`-byte bitmap when the set is non-empty; every non-empty set is
  authenticated against the published graph nodes as described above. The bitmap
  is admitted against the post-floor head, not `MAX_READER_BYTES`, and the load and
  its validation charge no owner visits. If the set cannot be admitted, the whole
  query switches to the three-table reader, which keeps `current`-based
  eligibility, the root-only inline payload and canonical `e.vector` projection,
  so no eligibility rule weakens at any budget.
* **A fixed-capacity carry of accepted-row rowids**, at most the effective search
  list plus one entries, populated only by post-processing decision reads. It
  removes the top-k loop's duplicate identity reads without changing visits or
  results. At tight budgets the allowance can decline it - declining never closes
  admission for anything else - and the final loop performs ordinary charged
  identity reads instead; correctness and visit totals are unchanged either way.

The reader shapes and the retired set are released at operation end: no admitted
reader, BLOB handle or bound value survives the query that opened it, and no
canonical vector payload is retained between queries. A read-only statement may
outlive the query in the Phase 4
[retained query statement](#retained-query-statements) pool, but only as compiled
SQL - never with a row, a bound value or a handle lease - and that pool is
finalized at every invalidation boundary. The other cross-query state is the
[bounded navigation cache](#cross-query-navigation-cache) described below, which
holds non-authoritative code and adjacency buffers.

**The quantizer slice is admitted separately, after the readers.** The reader
bound and policy above are unchanged; a quantized generation then uses its own
post-reader surplus and admits, in order, the exact top-`R` rerank buffer, the
scorer's retained state (a scalar scorer keeps only the encoded query code and a
few floats after its temporary quantizer is dropped; a PQ scorer keeps only its
lookup table) and the operation's code store:

* **`InMemory`** - when the generation's packed codes total at most 1.5 MB, one
  sequential scan verifies every slab's storage type and exact length and copies
  all raw codes into one owned buffer.
* **`MemoizedBlob`** - for larger generations, the slabs a query touches are read
  on demand through a read-only incremental BLOB handle into one preallocated buffer,
  at most once per touched slab, so untouched slabs cost no I/O and a
  non-consecutive revisit costs no second read.
* **`BlobStreaming` / `SqlStreaming`** - when the surplus cannot hold the whole
  generation, one bounded slab scratch is reused, read either through the
  incremental BLOB handle or through one bounded SQL statement.

If even that does not fit, the generation **declines quantization and traverses
exact canonical FP32**, so a tight query never fails merely because its navigation
codes did not fit. The store choice follows only from size and budget; all four
routes produce identical rows, order and distance bits. Without the cross-query
cache these stores are strictly operation-local: their buffers are released before
exact rerank reads a canonical row.

With the cache active the traversed slabs are served from it instead, and the four
stores above remain the path whenever the cache is disabled, declined by a tight
budget, or missing. The cache is the last claim on the same surplus:

```text
quantized:          nav_cap = post_reader_core - core_floor - query_fixed
                    query_fixed = scorer lookup table + top-R buffer
                                  + one streaming miss reader
quantization=none:  nav_cap = post_reader_core - core_floor
```

`post_reader_core` is what remains of the core allowance after the owner
reservation and the admitted readers. A cold cache is admitted only when the
scorer's build peak and the cache's own base footprint plus at least one packed
code slab fit that ceiling; otherwise the generation takes the operation-local
stores above, or exact FP32, exactly as it did before. A warm entry is shrunk to
the current ceiling before it is reused. Because the cache lives strictly inside
this surplus, `cache_bytes` stays the same adapter/query workspace budget it was
in Format 6 - still not an RSS cap, and still the only knob.

Phase 4's read-only retained statements are paid for from the same post-reader
surplus, but the two slices are decided before the cache is admitted, so they can
never overlap (see [retained query statements](#retained-query-statements)):

```text
owner + readers + core floor + REPREPARE_HEADROOM + retired bitmap + carry
    + per-query scratch + Tier-B statements + cached navigation bytes
    <= cache_bytes
```

A normal budget reserves the setup/pragma slice first and hands the cache only the
remainder; a tight budget retains no statement and gives the cache the whole
surplus. A lazily admitted `ExactPoint` is bounded by the statement slice's own
`admitted_cap`, so it cannot spend a byte the cache already owns.

The build has a separate, explicit `memory_budget_bytes` covering the owned
snapshot copy, native provider storage (including the frozen dense buffer), graph
and construction scratch, extraction overlap and the retained candidate. It is an
admission estimate, not an allocator-enforced RSS cap, and it does not include the
2 MiB worker stack or the native coordinator stack, which admission accounts for
separately. Two coexistence costs are charged before the native constructor runs:
the guard's owned worker stack and any other retained candidate on the connection.

Practical consequences:

* If admission rejects the build with `SQLITE_TOOBIG`, raise
  `memory_budget_bytes` or reduce the population; the previous published
  generation and all canonical rows are untouched, and those rows stay pending.
* Native allocation failures and panics are **not** recoverable errors. This
  library is built with `panic = "abort"`, and the native builder uses infallible
  Rust allocations, so an out-of-memory condition can terminate the host process.
  Applications that cannot accept that should run maintenance in their own worker
  process. The database file is unaffected because the build holds no SQLite
  transaction.
* Cancellation is cooperative: it is checked between completed native phases and
  fenced at publication, and it does not preempt arbitrary native CPU. To stop a
  build hard, terminate the worker process.

### Query accounting (Debug builds)

Debug builds export `vectorlite_test_*` counters so the native test host can
account for one query exactly; release artifacts export none of them. On the
unchurned graph-route fixture (10,000 published rows, no filter, no projection)
the host asserts the identity

```
total statement executions == setup reads + expansions + scored candidates
                            + decision reads + rerank reads + projection reads
                            + current-membership checks + cache-key probes
```

for the route under test, where

* **setup reads** are the fixed non-traversal executions (metadata, generation,
  root node, retired count, root identity, root state, root decision, code header,
  trailing-slab probe, stamp capture, stamp verification; other routes and
  scalar-only admissions keep their own counts). A warm navigation-cache hit skips
  the root node read, so that route's setup reads count 8 instead of 9;
* **cache-key probes** are the two `PRAGMA <schema>.data_version` and
  `PRAGMA <schema>.schema_version` statements a cached navigation route runs once
  to decide whether it may reuse the connection's cache. They are 0 on the uncached
  path, on the exact routes, and whenever a tight budget leaves no post-reader
  surplus, and they are not counted as setup reads;
* **expansions** are adjacency reads, one per expanded node;
* **scored candidates** are candidate scoring reads: a canonical `entries` point
  read per scored candidate on `quantization=none`, or a navigation-code read per
  scored candidate on a quantized generation (the root is served from its node
  row, and batch scoring charges its rowid and vector visits exactly as before);
* **decision reads** are the post-processing `rowid()` resolutions, which equal
  the effective search list on that fixture;
* **rerank reads** are the exact top-`R` rerank reads on a quantized generation -
  at most `R = (2*k).max(20)` for SQ8, `(3*k).max(24)` for SQ4 and
  `(4*k).max(L)` for PQ, capped at the eligible count - and zero on
  `quantization=none`, on a declined quantizer slice and on an
  `effective_kind = 0` fallback;
* **projection reads** are the accepted-row vector projections, and they are
  lazy: `SELECT rowid, distance` never references the vector column, so this term
  is 0 and no `ExactPoint` read runs. A statement that does reference it resolves
  each distinct row once - a repeated reference on the same row costs nothing - so
  the term equals the number of rows actually projected (k for an un-filtered
  query, fewer when a post-filter drops rows);
* **current-membership checks** are the vector-less `QSLOT_CURRENT_VERIFY`
  executions of the unquantized non-fallback traversal: exactly k, one per accepted
  winner. They are 0 on the quantized, `exact_route` and three-table `fallback`
  routes, which already validate `current` while scoring or reading.

Admitting and loading the retired set, admitting the carry, admitting the
quantizer slice and loading or streaming codes charge no owner visits. The carry
resolves the final top-k loop with zero SQL while its `rowid()` calls still charge
the same owner visits; a carry miss (reachable only when a tight budget disabled
the carry) performs the ordinary charged identity read. On a quantized generation
an in-RAM liveness decision for an unfiltered query charges one decision visit and
no SQL, and a filtered query resolves the same `public_rowid` through
`NodeIdentity`, so owner-visit totals stay exact. The pinned owner-visit totals
are therefore:

```
quantization=none:  expansions + 2*scored + decision + 2*k
quantized:          expansions + 2*scored + decision + rerank_reads
                    + (project_vector ? k : 0)
```

where `scored` counts scored candidates - that owner-visit charge is unconditional,
whether the bytes came from SQLite or from the navigation cache - `decision` is the
number of post-processing decisions (`<= L` when the liveness hint is available), and
`rerank_reads` is the number of exact rerank reads. On `quantization=none` the
`2*k` term is projection-independent: the filter phase's k vector-less
current-membership checks are not charged a second time when the vector column is
selected. Every visit is checked
against `max_visits`, so a tight `max_visits` fixture still fails closed with
`SQLITE_TOOBIG`; with a lazy projection the admission check runs before the first
projected row, so an exhausted budget emits no row at all. `MEMUSED` sampling is
reprepare-gated: one sample at admission, then a re-measure only when a statement's
`reprepares()` value changes, so a cold query performs a single sample per admitted
shape (the native fixture asserts `1 <= memused_samples <= 16`) and a warm query
that reuses every retained slot samples nothing (`memused == 0`). Statement
bookkeeping is the exact conservation law
`prepares + retained_before == finalizes + retained_after` on every measured
window - cold, warm, uncached, projected, error and fallback - and over a full
connection lifetime ending at `sqlite3_close()` the totals balance
(`total prepares == total finalizes`, retained gauge back at 0).
`blob_opens == blob_closes` holds after the cursor closes, on success, on a
deterministic forced-error query and on every fallback query.

Phase 3 adds eight navigation-cache counters and one test hook, all Debug-only:
`vectorlite_test_nav_cache_hits`, `..._misses`, `..._evictions`,
`..._slab_hits`, `..._slab_misses`, `..._adj_hits`, `..._adj_misses` and
`..._bytes`, plus `vectorlite_test_force_nav_cache_off()`, which drops this
connection's live entry for one operation so a measurement takes the uncached
Format 6 path. The eight counters reset with the other query counters, so a
per-query delta starts at zero.

Phase 4 adds five more Debug-only symbols for the retained statement pool:
`vectorlite_test_query_stmt_hits` (reused retained slots),
`..._misses` (cold prepares admitted into the pool), `..._evictions` (evictions
that finalized at least one slot), `..._retained` (the live process-wide gauge of
retained statements) and `vectorlite_test_force_query_readers_off()`, which
finalizes the pool for one operation so a measurement takes the per-query
prepare/finalize path. Hits, misses and evictions reset with the other query
counters; `retained` is a live gauge and is never zeroed, which is what makes the
conservation law `prepares + retained_before == finalizes + retained_after`
checkable per window and `retained == 0` checkable after the last connection
closes. All of them are compiled out of Release builds, so a Release artifact
exports no `vectorlite_test_` symbols at all.

The P0 fixes add three more Debug-only counters:
`vectorlite_test_retired_cache_hits` (a graph query served from a warm,
authenticated `RetiredBitmap` without running `load_retired_bitmap`),
`vectorlite_test_rowid_map_loads` (a lazy `RowidMap` scan admitted into
`NavCache`) and `vectorlite_test_rowid_map_hits` (a filtered quantized query
whose per-candidate filter checks were answered from that map). They reset with
the other query counters. The native host uses them to pin: a warm churned query
with >22k retired rows runs zero retired loads and exactly the 1-row probe's one
prepare/finalize pair; and a warm filtered quantized graph query executes only the
two frozen-root `NodeIdentity` reads (`node_identity == 2`).

The native host pins the warm and cold shapes with them. A cold query on a freshly
published or freshly invalidated table records `nav_cache_misses == 1`, a
non-zero `nav_cache_adj_misses` and a non-zero `nav_cache_bytes` - plus
`nav_cache_slab_misses` and `code_slab_blob_reads` on a quantized generation -
with `setup == 9`, a balanced statement window and `blob_opens == blob_closes`.
Repeating the same query warm records
`nav_cache_hits == 1`, adjacency hits equal to the expansions, slab hits with
zero slab misses and zero code-slab reads, `node_expand == 0`,
`blob_opens == 0`, `setup == 8`, zero prepares and finalizes, `memused == 0`,
`query_stmt_hits > 0`, `retained_after == retained_before > 0`, and bit-identical
rows. The same statement shape with `embedding` selected adds `projection == k`
and, on its warm repeat, `prepares == 0` from the retained `ExactPoint`. Running
the same query under `force_nav_cache_off()` records
one eviction, a zero byte gauge and no cache hits or misses while Format 6's bulk
load, memoized BLOB and streaming paths run; `force_query_readers_off()` likewise
records zero retained statements and takes the per-query prepare path, which is how
that coverage stays pinned. Release artifacts export none of these symbols.

### Performance tuning (SQLite PRAGMAs)

SQLite pager memory is separate from both vectorlite budgets, and the extension
**never** changes an application's PRAGMAs - journal, synchronous, spill, cache or
mmap policy all stay host-owned. The Format-6 measurements in this document were
taken with host defaults (`cache_size = -2000`, i.e. 2 MiB, and `mmap_size = 0`)
precisely so they are reproducible without tuning. When the graph and code pages a
query touches exceed that default cache, the cheapest application-side improvement
is to raise one of them:

```sql
PRAGMA main.cache_size = -16384;    -- 16 MiB pager cache
-- or, for a read-mostly database, let the OS map the file instead:
PRAGMA main.mmap_size = 268435456;  -- 256 MiB mapping limit
```

Negative `cache_size` is KiB; both settings are hints, not hard RSS caps. They
affect every table in that schema on that connection, so budget concurrent
connections separately, use the attached schema name instead of `main`, and pick
one setting: a larger `mmap_size` mostly removes page copies on the read path,
while `cache_size` also helps writers and checkpoints. Keep durability settings
fixed when comparing builds.

As a sizing example from the delivery campaign at `10,000 x 768` with L=100
(k=10, WAL/`synchronous=FULL`, `quantization=auto` resolving to SQ4), the default
2 MiB cache measured **1.154 ms p50** - 4.46x faster than the frozen Format-5
baseline - and a 16 MiB `cache_size` measured **0.75 ms p50 (6.90x)**. That
supplementary measurement was diagnostic only: every gated run kept host defaults
on both sides.

## Failure, recovery and cleanup

* **Statement/transaction rollback** restores canonical rows and counters exactly,
  including inside `SAVEPOINT`s.
* **A failed build** abandons the candidate and reports the failure; the previously
  published generation keeps serving queries and canonical rows stay pending.
  Repeat computation needs an explicit fresh fence (`index_restart`), never reuse
  of a partly imported candidate.
* **A worker crash** leaves SQL progress durable but the RAM candidate lost. Reopen
  the database, read `vectorlite_index_status` to confirm the job's phase and
  fence, then continue with `index_restart` (fresh fence) followed by a new build,
  import and publish. A crashed build never exposes a partial graph.
* **SQLite rollback cannot undo RAM side effects.** If a transaction that released
  candidate memory later rolls back, the restored job cannot reuse that memory;
  cancel/restart and build again. Commit publication before calling
  `index_cleanup_step` so the retained candidate is still available for a retry.
* **Read-only connections** can open, read, query the published generation and call
  `vectorlite_index_status`; build and control operations need a writable
  connection and fail with `SQLITE_READONLY`.
* **Retired history** is reclaimed only by bounded `index_cleanup_step` calls,
  never by unbounded `DELETE`/`DROP`. Active jobs, the current mapping, published
  and staged graph references, retired-entry records and snapshot inputs are
  protected.

Data automatically reopens with the database; there is no external index
`save`/`load` command. Those HNSW file operations are rejected with
`DiskANN data persists inside SQLite; use SQLite backup instead of save/load`.
Use normal SQLite backup/checkpoint procedures — the canonical vectors, published
graph and job progress are all inside the database file. A running WAL database
can have ordinary SQLite WAL/shared-memory files; these are not separate ANN
index sidecars. The transaction guarantees above apply to DiskANN and ordinary
SQLite tables. HNSW INSERT/UPDATE/DELETE/`save`/`load`/`load_legacy` require
autocommit and are rejected inside a transaction.

The ten internal shadow tables, journal-carrier rows, the private atomic function
and the candidate token internals are **not a supported editing/import API**.
Changing them directly can invalidate the index; attempted guard corruption or
unexpected guard triggers are rejected before or within the mutation, and a
same-connection write or shadow-table relocation committed while a query runs
fails closed with `SQLITE_BUSY`. Invalid record lengths, node IDs, mappings or
formats fail closed when accessed and are never reported as missing rows. See
[Payload authority and unsupported shadow edits](#payload-authority-and-unsupported-shadow-edits)
for the complete list of behaviours reachable only by bypassing the API.

## Platforms and validation

The release targets remain Linux x64, Linux aarch64, Windows x64, and macOS arm64 ≥11. Native
macOS dependencies must be built with the pinned deployment floor, not merely
relinked into a dylib tagged 11.0. CI/package checks inspect the resulting native
artifacts and notices. Tests on a current macOS host are not evidence of execution
on an actual macOS 11 machine.

Performance is workload-dependent. Report, separately: canonical ingest latency and
lock hold time, maintenance phase times, time-to-searchable and freshness coverage
(`pending_count`), native build wall time and peak admission, query latency and
recall, and database/WAL size. Recall must be compared against unmodified native
DiskANN OneShot at matched inputs and settings; a database merely larger than the
pager cache does not establish a physical beyond-RAM benchmark. Do not interpret
the repository's historical HNSW figures as new DiskANN performance results.

### Measured query latency (Format 6, experimental, one host)

The Format-6 campaign (Apple M4, macOS arm64, Release build, file-backed
WAL/`synchronous=FULL`, **host-default** `cache_size = -2000` and `mmap_size = 0`,
100 seeded queries, k=10, degree 32, build list 100, `quantization=auto`, five
interleaved AB/BA pairs, median of per-run p50) measured SQL `knn_search` p50 in
milliseconds, with the speedup against the frozen Format-5 baseline measured in the
same session:

| Cell | L=10 | L=50 | L=100 |
|---|---:|---:|---:|
| 3,000 x 128 | 0.265 (2.05x) | 0.361 (3.86x) | 0.470 (4.60x) |
| 10,000 x 128 | 0.417 (1.90x) | 0.546 (4.11x) | 0.711 (5.23x) |
| 10,000 x 768 | 0.461 (2.17x) | 0.874 (3.58x) | 1.154 (4.46x) |

The baseline p50 was 0.794 / 2.243 / 3.721 ms at 10,000 x 128 and 1.000 / 3.126 /
5.144 ms at 10,000 x 768. Across `auto`, `sq8`, `sq4`, `pq` and `none`, in both
metrics and at all three dataset sizes, every one of 90,000 candidate distances
(108,000 including the baseline rows) matched the extension's exact canonical
FP32 route bit for bit (0 ULP). Recall@10 for the
gated modes stayed inside the per-cell `-0.015` bound and their mean deltas were
positive (`auto` +0.0023, `sq8` +0.0011, `sq4` +0.0005); `quantization=none`
returned byte-identical results to Format 5 on every cell and wrote 0 code rows.

The 128D cells keep their packed codes in memory (1.28 MB, under the bulk
threshold), while the 768D cells resolve to SQ4 (3.84 MB) and read touched slabs
on demand, which is where the L=50/L=100 cost comes from - hence the
[PRAGMA](#performance-tuning-sqlite-pragmas) note above. The exact opt-out
(`quantization=none`) runs at 0.79x-0.91x of Format 5's query speed, the accepted
two-table trade-off for a graph that is now 3.7x smaller on disk
(388-389 pages versus 1,433 at 10,000 nodes). Maintenance stays build-dominated:
at 10,000 x 768 the `auto` build took 3.08 s, import 0.17 s, validate 0.11 s and
publication under 1 ms; the 768D code payload adds about 3.8 MB of staged pages
with no overflow pages (each slab is at most one page).

### Measured query latency (Phase 3 navigation cache, experimental, one host)

The Phase-3 campaign repeated that protocol on the same host - Apple M4,
macOS arm64, Release build, file-backed WAL/`synchronous=FULL`, host-default
`cache_size = -2000` and `mmap_size = 0` with no host PRAGMA added on either
side, 100 seeded queries (seed 43), k=10, degree 32, build list 100,
`quantization=auto`, five interleaved AB/BA pairs `A1 B1 B2 A2 ...`, median of
per-run p50 - and compared the frozen Format-6 baseline (`76fd2494...`) with the
Phase-3 candidate (`cb6e7e7e...`) in the same session. Warm-connection p50 in
milliseconds, with the speedup against that baseline:

| Cell | L=10 | L=50 | L=100 |
|---|---:|---:|---:|
| 3,000 x 128 | 0.167 (1.62x) | 0.228 (1.64x) | 0.285 (1.69x) |
| 10,000 x 128 | 0.186 (2.32x) | 0.261 (2.15x) | 0.339 (2.10x) |
| 10,000 x 768 | 0.243 (2.01x) | 0.332 (2.74x) | 0.427 (2.81x) |

The baseline p50 was 0.272 / 0.374 / 0.482 ms at 3,000 x 128, 0.432 / 0.561 /
0.712 ms at 10,000 x 128 and 0.487 / 0.911 / 1.201 ms at 10,000 x 768, and all
nine cells met their pre-registered warm gates. p95 follows p50: 0.413 ms against
0.953 ms at 10,000 x 128 L=100, and 0.561 ms against 1.752 ms at 10,000 x 768
L=100.

Recall@10 was identical to Format 6 on all nine cells (0.0000 delta), and
`quantization=none` warm latency on the same five-pair AB/BA schedule stayed
inside noise - 0.99x to 1.01x across all nine cells - so the exact-FP32 route did
not regress.

Parity was measured rather than assumed: across `auto|sq8|sq4|pq|none`,
`l2|cosine`, all three datasets and L=10/50/100, **27,000 of 27,000** returned
distances matched the baseline and the extension's exact canonical FP32 route bit
for bit, with zero row mismatches and zero bit mismatches. Every AB/BA
`quantization=auto` campaign configuration also re-ran the Format-6 checks, with
670 of 670 passing.

A fresh connection still pays for its first query - at about what Format 6 charged,
or slightly less: over 25 interleaved fresh-connection samples per cell, query #1 at
10,000 x 128 measured **0.711 vs 0.923 ms (1.30x)** at L=10 and **1.107 vs
1.216 ms (1.10x)** at L=100, and at 10,000 x 768 **0.827 vs 0.819 ms (0.99x)**
at L=10 and **1.529 vs 1.479 ms (0.97x)** at L=100 - inside the 5% non-regression
bound, because the lazy warm-up no longer zero-fills the whole code region up
front.

These are single-host, warm-cache measurements on one Apple M4, not a platform,
cold-disk or beyond-RAM claim, and not evidence of execution on any other CPU, OS
or storage.

### Measured query latency (Phase 4 lazy projection & retained statements, experimental, one host)

The Phase-4 campaign repeated the same protocol on the same host - Apple M4,
macOS arm64, Release build, file-backed WAL/`synchronous=FULL`, host-default
`cache_size = -2000` and `mmap_size = 0` with no host PRAGMA added on either side,
100 seeded queries (seed 43), k=10, degree 32, build list 100,
`quantization=auto`, five interleaved AB/BA pairs `A1 B1 B2 A2 ...`, median of
per-run p50 - and compared the frozen Phase-3 artifact (`cb6e7e7e...`, artifact
SHA-256) with the Phase-4 candidate (`27e6880d...`) in the same session.
Warm-connection `SELECT rowid, distance` p50 in milliseconds, reproduced exactly
as the campaign recorded them (no zero-padding), with p95 and the speedup against
Phase 3:

| Cell | L | Phase 3 p50 | Phase 4 p50 | Speedup | Phase 3 p95 | Phase 4 p95 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3,000 x 128 | 10 | 0.166 | 0.077 | 2.14x | 0.186 | 0.095 | 0.537 |
| 3,000 x 128 | 50 | 0.226 | 0.136 | 1.67x | 0.243 | 0.16 | 0.906 |
| 3,000 x 128 | 100 | 0.284 | 0.194 | 1.47x | 0.314 | 0.211 | 0.980 |
| 10,000 x 128 | 10 | 0.184 | 0.093 | 1.98x | 0.204 | 0.108 | 0.337 |
| 10,000 x 128 | 50 | 0.257 | 0.164 | 1.57x | 0.292 | 0.184 | 0.710 |
| 10,000 x 128 | 100 | 0.339 | 0.242 | 1.4x | 0.373 | 0.284 | 0.863 |
| 10,000 x 768 | 10 | 0.241 | 0.14 | 1.72x | 0.28 | 0.164 | 0.230 |
| 10,000 x 768 | 50 | 0.331 | 0.228 | 1.45x | 0.43 | 0.266 | 0.540 |
| 10,000 x 768 | 100 | 0.429 | 0.324 | 1.32x | 0.577 | 0.379 | 0.710 |

All nine cells met their pre-registered gates (1.50x, 1.35x and 1.25x at L=10, 50
and 100) - **1.32x to 2.14x faster than Phase 3** - and Recall@10 was identical on
all nine cells (0.0000 delta).

Proving that the removed work changed no answer: across `auto|sq8|sq4|pq|none`,
`l2|cosine`, all three datasets and L=10/50/100, **54,000** returned distances and
**27,000** projected vector payloads were compared against the frozen Phase-3
artifact and the extension's exact canonical FP32 route with **0 mismatches**.

Selecting the vector column (`SELECT rowid, embedding, distance`) was measured on
its own and also improved, even though it pays one point read per row:

| Cell | L | Phase 3 p50 | Phase 4 p50 | Speedup |
|---|---:|---:|---:|---:|
| 10,000 x 128 | 10 | 0.1821 | 0.1158 | 1.572x |
| 10,000 x 128 | 100 | 0.3591 | 0.2893 | 1.242x |
| 10,000 x 768 | 10 | 0.2351 | 0.1622 | 1.449x |
| 10,000 x 768 | 100 | 0.4239 | 0.3484 | 1.217x |

`quantization=none` improved on every one of the nine cells - by **1.04x to 1.193x** -
so the exact-FP32 route, including its new vector-less current-membership pass, did
not regress:

| Cell | L=10 | L=50 | L=100 |
|---|---:|---:|---:|
| 3,000 x 128 | 0.5723 -> 0.4797 (1.193x) | 1.5148 -> 1.4031 (1.08x) | 2.2427 -> 2.106 (1.065x) |
| 10,000 x 128 | 0.8475 -> 0.7551 (1.122x) | 2.4775 -> 2.359 (1.05x) | 4.054 -> 3.8973 (1.04x) |
| 10,000 x 768 | 1.0519 -> 0.9007 (1.168x) | 3.0784 -> 2.7893 (1.104x) | 5.0525 -> 4.6071 (1.097x) |

A fresh connection still pays for its first query, and slightly less than Phase 3
did: over 25 interleaved fresh-connection samples per cell, query #1 at
10,000 x 128 measured **0.6755 vs 0.7224 ms (1.069x)** at L=10 and
**1.0767 vs 1.097 ms (1.019x)** at L=100, and at 10,000 x 768
**0.7698 vs 0.8382 ms (1.089x)** at L=10 and **1.4558 vs 1.4886 ms (1.023x)** at L=100 -
inside the 5% non-regression bound.

On the same host and artifact (`27e6880d...`, WAL/`synchronous=FULL`, default
2 MiB SQLite cache, `k=10`, L2, warm connection), Phase-4 DiskANN compares against
SQLite SIMD brute-force (`SELECT id, vector_distance(vec, ?, 'l2') AS d FROM bf
ORDER BY d LIMIT 10`), pure in-RAM NumPy brute-force, and DiskANN's own SQLite
exact-scan route (`L = N`) as follows (p50 in milliseconds):

| Dataset | SQLite SIMD BF | NumPy RAM BF | DiskANN exact (`L=N`) | Phase 4 L=10 (vs SQL BF / NumPy) | Phase 4 L=50 (vs SQL BF / NumPy) | Phase 4 L=100 (vs SQL BF / NumPy) |
|---|---:|---:|---:|---:|---:|---:|
| 3,000 x 128 | 0.220 | 0.146 | 2.082 | 0.073 (3.0x / 2.0x) | 0.132 (1.7x / 1.1x) | 0.183 (1.2x / 0.8x) |
| 10,000 x 128 | 1.220 | 0.501 | 10.652 | 0.090 (13.6x / 5.6x) | 0.168 (7.3x / 3.0x) | 0.239 (5.1x / 2.1x) |
| 10,000 x 768 | 6.180 | 3.085 | 21.267 | 0.148 (41.7x / 20.8x) | 0.274 (22.5x / 11.3x) | 0.377 (16.4x / 8.2x) |

Ingestion and deferred index-build timings from the same 5-run Phase-4 campaign
(128 rows per `COMMIT` under `synchronous=FULL`, `degree=32`,
`build_list_size=100`, `quantization=auto`, 5-run medians in seconds):

| Stage | 3,000 x 128 | 10,000 x 128 | 10,000 x 768 |
|---|---:|---:|---:|
| Canonical `INSERT` (ingest; 24 / 79 / 79 `FULL` commits) | 0.962 | 3.208 | 3.397 |
| `prepare` + `snapshot` + `claim` | 0.035 | 0.108 | 0.169 |
| `build` (owned-RAM DiskANN graph + quantizer) | 0.220 | 0.904 | 3.708 |
| `import` (stage graph + code slabs) | 0.062 | 0.207 | 0.232 |
| `validate` (SHA-256 digest verification) | 0.036 | 0.122 | 0.133 |
| `publish` (atomic metadata swap) | 0.001 | 0.001 | 0.001 |
| Total maintenance (`prepare` -> `publish`) | 0.373 | 1.416 | 4.396 |
| End-to-end (ingest + build + publish) | 1.335 | 4.652 | 7.806 |

The ingest duration in this harness is dominated by per-commit macOS `F_FULLFSYNC`
waits (~41 ms per 128-row `synchronous=FULL` commit; canonical `INSERT` performs no
graph construction); batching more rows per transaction or using
`synchronous=NORMAL` in WAL mode removes most of that commit wait, leaving the
single-threaded RAM graph build as the dominant maintenance cost.

These are single-host, warm-cache measurements on one Apple M4, not a platform,
cold-disk or beyond-RAM claim, and not evidence of execution on any other CPU, OS
or storage. No gate was relaxed and no host PRAGMA was added on either side.

The SQL surface, the supported-state eligibility rule (published generation plus
current version), `max_visits` and `cache_bytes` remain unchanged. There is no
cross-query **authoritative** vector or identity cache: metadata, the snapshot
anchor, the mutation stamps, the retired set, and every returned row's canonical
FP32 rerank and projection are read through SQLite on every query, so each query
observes its own snapshot. Two kinds of state outlive a query, and neither carries
authority: the [bounded navigation cache](#cross-query-navigation-cache) -
non-authoritative
quantizer parameters, packed code slabs and 4-byte adjacency lists, held in owned
Rust buffers per connection inside `cache_bytes` - and the
[retained query statements](#retained-query-statements) pool, which holds compiled
read-only SQL that re-executes against the current snapshot and never keeps a row,
a bound value or a handle lease between queries. Both are dropped or bypassed by
the triggers listed in their sections. When two faults coincide (for example corruption at a node
whose visit would also exhaust `max_visits`), the reported error may differ from
earlier versions. A failing query never returns rows, and on supported states
stale or superseded versions are never returned; the shadow-edit cases that can
return stale/retired rows are enumerated in
[Payload authority and unsupported shadow edits](#payload-authority-and-unsupported-shadow-edits).
