"""Safety regressions for the DiskANN build-memory driver."""

from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path

import pytest

DRIVER = Path(__file__).with_name("benchmark.py")
SPEC = importlib.util.spec_from_file_location("diskann_build_memory_benchmark", DRIVER)
assert SPEC is not None and SPEC.loader is not None
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(*paths: Path) -> dict[Path, str]:
    return {path: digest(path) for path in paths}


def test_copy_db_refuses_base_alias_before_any_unlink(tmp_path: Path) -> None:
    base = tmp_path / "base.db"
    base.write_bytes(b"base database payload")
    wal = Path(str(base) + "-wal")
    wal.write_bytes(b"base wal payload")
    before = snapshot(base, wal)
    with pytest.raises(SystemExit) as error:
        benchmark.copy_db(base, base, overwrite=True)
    assert "aliases the base database" in str(error.value)
    assert snapshot(base, wal) == before
    assert not Path(str(base) + "-shm").exists()


def test_copy_db_refuses_sidecar_alias_and_keeps_the_base_database(tmp_path: Path) -> None:
    base = tmp_path / "base.db"
    base.write_bytes(b"base database payload")
    wal = Path(str(base) + "-wal")
    wal.write_bytes(b"base wal payload")
    before = snapshot(base, wal)
    with pytest.raises(SystemExit) as error:
        benchmark.copy_db(base, wal, overwrite=True)
    assert "aliases the base database" in str(error.value)
    assert snapshot(base, wal) == before


def test_copy_db_refuses_an_existing_target_without_overwrite(tmp_path: Path) -> None:
    base = tmp_path / "base.db"
    base.write_bytes(b"base database payload")
    target = tmp_path / "run.db"
    target.write_bytes(b"existing run payload")
    with pytest.raises(SystemExit) as error:
        benchmark.copy_db(base, target)
    assert "pass --overwrite" in str(error.value)
    assert target.read_bytes() == b"existing run payload"
    assert base.read_bytes() == b"base database payload"


def test_create_refuses_an_existing_database_without_overwrite(tmp_path: Path) -> None:
    class Args:
        db = str(tmp_path / "created.db")
        overwrite = False

    Path(Args.db).write_bytes(b"existing database payload")
    with pytest.raises(SystemExit) as error:
        benchmark.create(Args())
    assert "pass --overwrite" in str(error.value)
    assert Path(Args.db).read_bytes() == b"existing database payload"


def test_out_alias_is_refused_and_a_distinct_out_is_allowed(tmp_path: Path) -> None:
    base = tmp_path / "base.db"
    base.write_bytes(b"base database payload")
    before = digest(base)
    with pytest.raises(SystemExit):
        benchmark.refuse_out_alias(str(base), base)
    with pytest.raises(SystemExit):
        benchmark.refuse_out_alias(str(base) + "-wal", base)
    assert digest(base) == before
    benchmark.refuse_out_alias(str(tmp_path / "out.json"), base)


def test_hardlink_alias_is_refused(tmp_path: Path) -> None:
    base = tmp_path / "Corpus.db"
    base.write_bytes(b"base database payload")
    linked = tmp_path / "linked.db"
    os.link(base, linked)
    with pytest.raises(SystemExit):
        benchmark.refuse_out_alias(str(linked), base)
    with pytest.raises(SystemExit):
        benchmark.refuse_alias(base, linked)
    assert base.read_bytes() == b"base database payload"


def test_case_variant_alias_is_refused_when_the_filesystem_is_insensitive(tmp_path: Path) -> None:
    base = tmp_path / "Corpus.db"
    base.write_bytes(b"base database payload")
    variant = tmp_path / "corpus.db"
    if not variant.exists():
        pytest.skip("case-sensitive filesystem")
    with pytest.raises(SystemExit):
        benchmark.refuse_out_alias(str(variant), base)
    with pytest.raises(SystemExit):
        benchmark.refuse_alias(base, variant)
    assert base.read_bytes() == b"base database payload"


def test_write_output_rechecks_aliasing_before_writing(tmp_path: Path) -> None:
    base = tmp_path / "Corpus.db"
    base.write_bytes(b"base database payload")
    run = tmp_path / "run.db"
    run.write_bytes(b"run database payload")

    class Args:
        base_db = str(base)
        run_db = str(run)
        out = str(run)

    with pytest.raises(SystemExit):
        benchmark.write_output(Args(), {"x": 1})
    assert run.read_bytes() == b"run database payload"
    Args.out = str(tmp_path / "result.json")
    benchmark.write_output(Args(), {"x": 1})
    assert Path(Args.out).exists()
