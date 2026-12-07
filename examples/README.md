# Instructions
1. Run `pip3 install -r requirements.txt`. Vectorlite's metadata(rowid) filter feature requires sqlite3 version >= 3.38. Python 3.14's built-in `sqlite3` module bundles SQLite 3.50.4 (>= 3.38), so no extra driver is needed.
2. Install vectorlite with `pip3 install vectorlite-py` (or build it from this repository).
3. Run any example from the repository root, for example `python3 examples/diskann.py`.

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
