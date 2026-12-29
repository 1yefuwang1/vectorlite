import struct

import numpy as np
import pytest
import vectorlite_py
from vectorlite_py import diskann


def test_package_exports_keep_loader_and_publish_helpers():
    assert callable(vectorlite_py.vectorlite_path)
    assert callable(vectorlite_py.load_vectorlite)
    for name in ('status', 'control', 'publish', 'pack_vector', 'knn_param_bind'):
        assert callable(getattr(vectorlite_py, name))
        assert getattr(vectorlite_py, name) is getattr(diskann, name)


def test_pack_vector_emits_little_endian_float32():
    expected = struct.pack('<3f', 1.0, -2.5, 3.25)
    assert vectorlite_py.pack_vector([1.0, -2.5, 3.25]) == expected
    little = np.array([1.0, -2.5, 3.25], dtype='<f4')
    big = np.array([1.0, -2.5, 3.25], dtype='>f4')
    assert vectorlite_py.pack_vector(little) == expected
    assert vectorlite_py.pack_vector(big) == expected
    assert vectorlite_py.unpack_vector(expected) == pytest.approx((1.0, -2.5, 3.25))


def test_knn_param_bind_selects_integer_ef_or_json_options():
    blob = vectorlite_py.pack_vector([1.0, 2.0])
    sql, params = vectorlite_py.knn_param_bind(blob, 5)
    assert sql == 'knn_param(?, ?)'
    assert params == (blob, 5)

    sql, params = vectorlite_py.knn_param_bind(blob, 5, ef=40)
    assert sql == 'knn_param(?, ?, ?)'
    assert params == (blob, 5, 40)
    assert isinstance(params[2], int)

    sql, params = vectorlite_py.knn_param_bind(blob, 5, search_list_size=100)
    assert sql == 'knn_param(?, ?, ?)'
    assert params[2] == '{"search_list_size": 100}'

    with pytest.raises(ValueError, match='ef for HNSW or search_list_size'):
        vectorlite_py.knn_param_bind(blob, 5, ef=10, search_list_size=100)
