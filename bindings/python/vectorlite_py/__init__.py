import os

from .diskann import (
    BUILD_BUDGET,
    control,
    knn_param_bind,
    pack_vector,
    publish,
    read_vector,
    status,
    unpack_vector,
    vector,
)

__version__ = '0.3.0'
__all__ = [
    'BUILD_BUDGET',
    'control',
    'knn_param_bind',
    'load_vectorlite',
    'pack_vector',
    'publish',
    'read_vector',
    'status',
    'unpack_vector',
    'vector',
    'vectorlite_path',
]


def vectorlite_path():
    loadable_path = os.path.join(os.path.dirname(__file__), 'vectorlite')
    return os.path.normpath(loadable_path)


def load_vectorlite(conn) -> None:
    conn.load_extension(vectorlite_path())
