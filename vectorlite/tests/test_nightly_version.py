"""Nightly version planning, stamping, and packaging compatibility."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import json
import shutil
import subprocess
import sys
import zipfile

import pytest


ROOT = Path(__file__).resolve().parents[2]
STAMP_PATHS = [
    Path("VERSION"),
    Path("pyproject.toml"),
    Path("vcpkg.json"),
    Path("bindings/python/vectorlite_py/__init__.py"),
    Path("Cargo.toml"),
    Path("vectorlite/vectorlite-sqlite-sys/Cargo.toml"),
    Path("Cargo.lock"),
    Path("bindings/nodejs/packages/vectorlite/package.json"),
    Path("bindings/nodejs/packages/vectorlite-darwin-arm64/package.json"),
    Path("bindings/nodejs/packages/vectorlite-linux-arm64/package.json"),
    Path("bindings/nodejs/packages/vectorlite-linux-x64/package.json"),
    Path("bindings/nodejs/packages/vectorlite-win32-x64/package.json"),
    Path("LICENSE"),
    Path("LICENSE-MIT"),
    Path("LICENSE-APACHE"),
    Path("bindings/nodejs/packages/vectorlite/LICENSE"),
    Path("bindings/nodejs/packages/vectorlite/LICENSE-MIT"),
    Path("bindings/nodejs/packages/vectorlite/LICENSE-APACHE"),
    Path("bindings/nodejs/packages/vectorlite-darwin-arm64/LICENSE"),
    Path("bindings/nodejs/packages/vectorlite-darwin-arm64/LICENSE-MIT"),
    Path("bindings/nodejs/packages/vectorlite-darwin-arm64/LICENSE-APACHE"),
    Path("bindings/nodejs/packages/vectorlite-linux-arm64/LICENSE"),
    Path("bindings/nodejs/packages/vectorlite-linux-arm64/LICENSE-MIT"),
    Path("bindings/nodejs/packages/vectorlite-linux-arm64/LICENSE-APACHE"),
    Path("bindings/nodejs/packages/vectorlite-linux-x64/LICENSE"),
    Path("bindings/nodejs/packages/vectorlite-linux-x64/LICENSE-MIT"),
    Path("bindings/nodejs/packages/vectorlite-linux-x64/LICENSE-APACHE"),
    Path("bindings/nodejs/packages/vectorlite-win32-x64/LICENSE"),
    Path("bindings/nodejs/packages/vectorlite-win32-x64/LICENSE-MIT"),
    Path("bindings/nodejs/packages/vectorlite-win32-x64/LICENSE-APACHE"),
]


def copy_version_tree(destination: Path) -> None:
    for relative in STAMP_PATHS:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)


def load_script(name):
    spec = spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


nightly = load_script("nightly_version")


def test_nightly_versions_are_monotonic_across_rebuilds_and_days():
    first = nightly.python_version_for("0.3.0", "20261229", 0)
    second = nightly.python_version_for("0.3.0", "20261229", 1)
    next_day = nightly.python_version_for("0.3.0", "20261230", 0)
    assert first == "0.3.0.dev2026122900"
    assert second == "0.3.0.dev2026122901"
    assert next_day == "0.3.0.dev2026123000"
    assert first < second < next_day
    assert nightly.npm_version_for("0.3.0", "20261229", 0) == "0.3.0-nightly.20261229"
    assert nightly.npm_version_for("0.3.0", "20261229", 1) == "0.3.0-nightly.20261229.1"


def test_next_rebuild_increments_when_the_days_tag_already_exists():
    tags = ["v0.3.0.dev2026122900", "v0.3.0.dev2026122800"]
    assert nightly.next_rebuild("0.3.0", "20261229", tags) == 1
    assert nightly.next_rebuild("0.3.0", "20261230", tags) == 0


def test_stamp_keeps_cmake_version_numeric_and_check_version_accepts_nightlies(tmp_path):
    copy_version_tree(tmp_path)
    stamp = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/nightly_version.py"),
            "--root",
            str(tmp_path),
            "stamp",
            "--python-version",
            "0.3.0.dev2026122900",
            "--npm-version",
            "0.3.0-nightly.20261229",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert stamp.returncode == 0, stamp.stdout + stamp.stderr
    assert (tmp_path / "VERSION").read_text(encoding="utf-8").strip() == "0.3.0"
    pyproject = (tmp_path / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "0.3.0.dev2026122900"' in pyproject
    init = (tmp_path / "bindings/python/vectorlite_py/__init__.py").read_text(encoding="utf-8")
    assert "__version__ = '0.3.0-nightly.20261229'" in init
    main_pkg = json.loads((tmp_path / "bindings/nodejs/packages/vectorlite/package.json").read_text())
    assert main_pkg["version"] == "0.3.0-nightly.20261229"
    assert set(main_pkg["optionalDependencies"].values()) == {"0.3.0-nightly.20261229"}
    assert "@1yefuwang1/vectorlite-linux-arm64" in main_pkg["optionalDependencies"]
    linux_arm64 = json.loads(
        (tmp_path / "bindings/nodejs/packages/vectorlite-linux-arm64/package.json").read_text()
    )
    assert linux_arm64["version"] == "0.3.0-nightly.20261229"
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check_version.py"), "--root", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Nightly Python version: 0.3.0.dev2026122900" in result.stdout


def test_release_check_version_still_requires_matching_base_versions():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check_version.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_extract_wheels_accepts_nightly_wheel_filenames(tmp_path):
    spec = spec_from_file_location(
        "supported_platforms", ROOT / "vectorlite/tests/test_supported_platforms.py"
    )
    platforms = module_from_spec(spec)
    spec.loader.exec_module(platforms)

    (tmp_path / "scripts").mkdir()
    shutil.copy2(ROOT / "scripts/check_macos_artifact.py", tmp_path / "scripts")
    shutil.copy2(ROOT / "LICENSE", tmp_path / "LICENSE")
    shutil.copy2(ROOT / "LICENSE-MIT", tmp_path / "LICENSE-MIT")
    shutil.copy2(ROOT / "LICENSE-APACHE", tmp_path / "LICENSE-APACHE")
    shutil.copytree(ROOT / "third_party/diskann-0.60.0", tmp_path / "third_party/diskann-0.60.0")
    shutil.copytree(ROOT / "third_party/rust-runtime", tmp_path / "third_party/rust-runtime")
    shutil.copy2(ROOT / "Cargo.lock", tmp_path / "Cargo.lock")

    for platform, (tag, package, filename) in platforms.PLATFORMS.items():
        destination = tmp_path / "bindings/nodejs/packages" / package / "src" / filename
        destination.parent.mkdir(parents=True)
        destination.write_bytes(b"not staged")
        directory = tmp_path / "wheelhouse" / f"vectorlite-wheel-{tag}"
        directory.mkdir(parents=True)
        wheel = directory / f"vectorlite_py-0.3.0.dev2026122900-py3-none-{tag}.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr(f"vectorlite_py/{filename}", platforms.platform_payload(platform))
            archive.writestr("vectorlite_py/licenses/LICENSE.txt", (ROOT / "LICENSE").read_bytes())
            archive.writestr("vectorlite_py/licenses/LICENSE-MIT.txt", (ROOT / "LICENSE-MIT").read_bytes())
            archive.writestr("vectorlite_py/licenses/LICENSE-APACHE.txt", (ROOT / "LICENSE-APACHE").read_bytes())
            for component in ("hnswlib", "highway"):
                archive.writestr(
                    f"vectorlite_py/licenses/{component}/LICENSE.txt",
                    (ROOT / "LICENSE").read_bytes(),
                )
            for notice in ("LICENSE.txt", "NOTICE.txt", "PROVENANCE.json"):
                archive.writestr(
                    f"vectorlite_py/licenses/diskann-0.60.0/{notice}",
                    (ROOT / "third_party/diskann-0.60.0" / notice).read_bytes(),
                )
            runtime = ROOT / "third_party/rust-runtime"
            for path in runtime.rglob("*"):
                if path.is_file():
                    archive.writestr(
                        f"vectorlite_py/licenses/rust-runtime/{path.relative_to(runtime).as_posix()}",
                        path.read_bytes(),
                    )

    result = platforms.extract_wheels(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr


def test_nightly_workflow_never_publishes_from_prs_or_latest():
    workflow = (ROOT / ".github/workflows/nightly.yml").read_text(encoding="utf-8")
    assert "pull_request:" not in workflow
    assert "schedule:" in workflow
    assert "workflow_dispatch:" in workflow
    assert "dry_run:" in workflow
    assert "--tag nightly" in workflow
    assert "twine upload" in workflow
    assert "--prerelease" in workflow
    assert "github.repository == '1yefuwang1/vectorlite'" in workflow
    assert "refs/heads/main" in workflow
    assert "ubuntu-24.04-arm" in workflow
    assert "aarch64-unknown-linux-gnu" in workflow
    assert "vectorlite-linux-arm64" in workflow
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "nightly" not in ci
