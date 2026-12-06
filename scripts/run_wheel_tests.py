#!/usr/bin/env python3
"""Run SQL integration suites against an installed wheel, never the checkout."""

from importlib.metadata import distribution
import os
from pathlib import Path
import sys


def main():
    if os.environ.get("VECTORLITE_RUST_EXTENSION"):
        raise SystemExit("Wheel tests must not use VECTORLITE_RUST_EXTENSION")

    # Preload the installed package before pytest imports package parents while
    # collecting bindings/python/vectorlite_py/test. importlib mode alone does
    # not prevent pytest from importing the checkout's vectorlite_py package.
    import vectorlite_py

    installed_package = Path(
        distribution("vectorlite_py").locate_file("vectorlite_py/__init__.py")
    ).resolve()
    imported_package = Path(vectorlite_py.__file__).resolve()
    if imported_package != installed_package:
        raise SystemExit(
            f"Installed wheel is shadowed by {imported_package}; "
            f"expected {installed_package}. Remove the source-tree PYTHONPATH."
        )

    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    library = Path(vectorlite_py.vectorlite_path()).with_suffix(suffix).resolve()
    if library != installed_package.with_name(f"vectorlite{suffix}") or not library.is_file():
        raise SystemExit(f"Installed wheel's native library is missing or misplaced: {library}")
    print(f"Testing installed wheel: {imported_package}", flush=True)
    print(f"Native library: {library}", flush=True)

    import pytest

    repo_root = Path(__file__).resolve().parents[1]
    extra_args = sys.argv[1:]
    has_xdist, serial_args = _strip_xdist_args(extra_args)
    if not has_xdist:
        return pytest.main([
            "--import-mode=importlib",
            str(repo_root / "bindings/python/vectorlite_py/test"),
            str(repo_root / "vectorlite/tests"),
            *extra_args,
        ])

    # xdist spawns fresh worker subprocesses that do not run the preload above.
    # Keep bindings/python/vectorlite_py/test in-process so pytest collection
    # cannot shadow the installed wheel with the checkout package, then run the
    # much larger vectorlite/tests suite (outside bindings/python) in parallel.
    rc = pytest.main([
        "--import-mode=importlib",
        str(repo_root / "bindings/python/vectorlite_py/test"),
        *serial_args,
    ])
    if rc != 0:
        return rc
    return pytest.main([
        "--import-mode=importlib",
        str(repo_root / "vectorlite/tests"),
        *extra_args,
    ])


def _strip_xdist_args(args):
    has_xdist = False
    serial = []
    index = 0
    while index < len(args):
        arg = args[index]
        if arg in ("-n", "--numprocesses", "--dist"):
            has_xdist = True
            index += 2
            continue
        if (
            arg.startswith("-n")
            or arg.startswith("--numprocesses=")
            or arg.startswith("--dist=")
        ):
            has_xdist = True
            index += 1
            continue
        serial.append(arg)
        index += 1
    return has_xdist, serial


if __name__ == "__main__":
    raise SystemExit(main())
