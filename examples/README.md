# Instructions
1. Run `pip3 install -r requirements.txt`. Vectorlite's metadata(rowid) filter feature requires sqlite3 version >= 3.38. Python 3.11 or newer with a recent built-in `sqlite3` module typically satisfies that floor; confirm `sqlite3.sqlite_version` if the interpreter is unusual.
2. Open HNSW connections with `sqlite3.connect(..., isolation_level=None)`. Python's default driver starts a transaction for DML, and HNSW INSERT/UPDATE/DELETE/`save`/`load` require autocommit.
3. Install vectorlite with `pip3 install vectorlite-py` (or build it from this repository).
4. Run any example from the repository root, for example `python3 examples/diskann.py`.

Python examples:

- `quickstart.py` — HNSW insert/search/filter basics.
- `hnsw_param.py` — HNSW graph-build and query parameters.
- `metadata_filter.py` — pushed-down rowid metadata filtering with HNSW.
- `index_serde.py` — explicit HNSW index save/load.
- `diskann.py` — SQLite-backed DiskANN quickstart with deferred publication.
- `diskann_maintenance.py` — explicit DiskANN maintenance phases and per-job tuning.

The Node.js DiskANN example lives in the package and requires Node.js 24 or newer:

```shell
cd bindings/nodejs/packages/vectorlite
npm install
node examples/diskann.js
```
