import json
import os
import sqlite3
import tempfile

import numpy as np
import vectorlite_py
from vectorlite_py import pack_vector, publish, status

"""
Quick start of vectorlite's experimental SQLite-backed DiskANN backend.

DiskANN uses the same virtual-table and knn_search() API as HNSW, but stores its
vectors and graph in SQLite. Ingest is canonical and transactional; a new row
becomes searchable only after the deferred maintenance protocol publishes a
graph generation. A file-backed database is used so the graph can outlive this
connection.
"""

DIM = 8
NUM_ELEMENTS = 128
TABLE = 'embeddings'


def vector(values):
    return pack_vector(values)


vectorlite_path = os.environ.get("VECTORLITE_PATH", vectorlite_py.vectorlite_path())
if vectorlite_path != vectorlite_py.vectorlite_path():
    print(f"Using local vectorlite: {vectorlite_path}")

with tempfile.TemporaryDirectory() as directory:
    conn = sqlite3.connect(os.path.join(directory, 'vectors.db'), isolation_level=None)
    try:
        conn.enable_load_extension(True)
        conn.load_extension(vectorlite_path)
        cursor = conn.cursor()

        # DiskANN is an index option, just like hnsw(...). Only float32 l2 and
        # cosine declarations are supported today.
        cursor.execute(
            f'create virtual table {TABLE} using vectorlite('
            f'embedding float32[{DIM}], '
            f'diskann(degree=16, build_list_size=32, quantization=auto))')

        data = np.float32(np.random.default_rng(7).random((NUM_ELEMENTS, DIM)))
        cursor.executemany(
            f'insert into {TABLE}(rowid, embedding) values (?, ?)',
            [(i, vector(data[i])) for i in range(NUM_ELEMENTS)])

        print('Before publication:', status(conn, TABLE))
        print('Search before publication:', cursor.execute(
            f'select rowid from {TABLE} '
            f'where knn_search(embedding, knn_param(?, 5))',
            (vector(np.ones(DIM)),)).fetchall())

        candidate = publish(conn, TABLE)
        print(f'Published {candidate["population"]} vectors '
              f'in generation {status(conn, TABLE)["published_generation"]}')
        print('Nearest 5:', cursor.execute(
            f'select rowid, distance from {TABLE} '
            f'where knn_search(embedding, knn_param(?, 5))',
            (vector(np.ones(DIM)),)).fetchall())

        # Metadata filters are pushed into DiskANN's traversal. Other graph
        # nodes remain available as navigation bridges.
        print('Nearest 5 among rowids 10..19:', cursor.execute(
            f'select rowid, distance from {TABLE} '
            f'where knn_search(embedding, knn_param(?, 5)) '
            f'and rowid in (10,11,12,13,14,15,16,17,18,19)',
            (vector(np.ones(DIM)),)).fetchall())

        # A per-query search_list_size tunes the traversal window. A numeric
        # third knn_param argument is HNSW's ef and is rejected by DiskANN.
        print('Tuned search:', cursor.execute(
            f'select rowid, distance from {TABLE} '
            f'where knn_search(embedding, knn_param(?, 5, ?))',
            (vector(np.ones(DIM)), json.dumps({'search_list_size': 100})))
              .fetchall())

        # UPDATE/DELETE are canonical immediately but the old published version
        # is hidden from search until the next publication.
        updated = vector(np.full(DIM, 0.25))
        cursor.execute(
            f'update {TABLE} set embedding = ? where rowid = 0', (updated,))
        print('Pending rows after update:', status(conn, TABLE)['pending_count'])
        publish(conn, TABLE, prepare={'quantization': 'none'})
        print('Published configuration:', status(conn, TABLE)['published_config'])
        print('Nearest row after update:', cursor.execute(
            f'select rowid, distance from {TABLE} '
            f'where knn_search(embedding, knn_param(?, 1))',
            (updated,)).fetchone())
    finally:
        conn.close()
