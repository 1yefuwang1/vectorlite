"""Nightly version planning, stamping, and packaging compatibility."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import hashlib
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
LOCK_SPEC = spec_from_file_location(
    "cargo_lock_rewrite", ROOT / "vectorlite/tests/cargo_lock_rewrite.py"
)
LOCK = module_from_spec(LOCK_SPEC)
LOCK_SPEC.loader.exec_module(LOCK)


def checkout_base_version(root: Path = ROOT) -> str:
    return LOCK.checkout_base_version(root)


def nightly_stamp_versions(root: Path = ROOT) -> tuple[str, str]:
    return LOCK.unused_nightly_versions(root, nightly.python_version_for, nightly.npm_version_for)


def test_nightly_versions_are_monotonic_across_rebuilds_and_days():
    base = checkout_base_version()
    first = nightly.python_version_for(base, "20261229", 0)
    second = nightly.python_version_for(base, "20261229", 1)
    next_day = nightly.python_version_for(base, "20261230", 0)
    assert first == f"{base}.dev2026122900"
    assert second == f"{base}.dev2026122901"
    assert next_day == f"{base}.dev2026123000"
    assert first < second < next_day
    assert nightly.npm_version_for(base, "20261229", 0) == f"{base}-nightly.20261229"
    assert nightly.npm_version_for(base, "20261229", 1) == f"{base}-nightly.20261229.1"


def test_next_rebuild_increments_when_the_days_tag_already_exists():
    base = checkout_base_version()
    tags = [f"v{base}.dev2026122900", f"v{base}.dev2026122800"]
    assert nightly.next_rebuild(base, "20261229", tags) == 1
    assert nightly.next_rebuild(base, "20261230", tags) == 0


def test_stamp_keeps_cmake_version_numeric_and_check_version_accepts_nightlies(tmp_path):
    copy_version_tree(tmp_path)
    python_version, npm_version = nightly_stamp_versions(tmp_path)
    stamp = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/nightly_version.py"),
            "--root",
            str(tmp_path),
            "stamp",
            "--python-version",
            python_version,
            "--npm-version",
            npm_version,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert stamp.returncode == 0, stamp.stdout + stamp.stderr
    base = checkout_base_version(tmp_path)
    assert (tmp_path / "VERSION").read_text(encoding="utf-8").strip() == base
    pyproject = (tmp_path / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{python_version}"' in pyproject
    init = (tmp_path / "bindings/python/vectorlite_py/__init__.py").read_text(encoding="utf-8")
    assert f"__version__ = '{npm_version}'" in init
    main_pkg = json.loads((tmp_path / "bindings/nodejs/packages/vectorlite/package.json").read_text())
    assert main_pkg["version"] == npm_version
    assert set(main_pkg["optionalDependencies"].values()) == {npm_version}
    assert "@1yefuwang1/vectorlite-linux-arm64" in main_pkg["optionalDependencies"]
    expected_repository = {
        "type": "git",
        "url": "https://github.com/1yefuwang1/vectorlite",
    }
    assert main_pkg["repository"] == expected_repository
    linux_arm64 = json.loads(
        (tmp_path / "bindings/nodejs/packages/vectorlite-linux-arm64/package.json").read_text()
    )
    assert linux_arm64["version"] == npm_version
    assert linux_arm64["repository"] == expected_repository
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check_version.py"), "--root", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"Nightly Python version: {python_version}" in result.stdout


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
    shutil.copy2(ROOT / "scripts/collect_runtime_licenses.py", tmp_path / "scripts")
    shutil.copy2(ROOT / "LICENSE", tmp_path / "LICENSE")
    shutil.copy2(ROOT / "LICENSE-MIT", tmp_path / "LICENSE-MIT")
    shutil.copy2(ROOT / "LICENSE-APACHE", tmp_path / "LICENSE-APACHE")
    shutil.copytree(ROOT / "third_party/diskann-0.60.0", tmp_path / "third_party/diskann-0.60.0")
    shutil.copytree(ROOT / "third_party/rust-runtime", tmp_path / "third_party/rust-runtime")
    shutil.copy2(ROOT / "Cargo.lock", tmp_path / "Cargo.lock")
    python_version, _ = nightly_stamp_versions(ROOT)

    for platform, (tag, package, filename) in platforms.PLATFORMS.items():
        destination = tmp_path / "bindings/nodejs/packages" / package / "src" / filename
        destination.parent.mkdir(parents=True)
        destination.write_bytes(b"not staged")
        directory = tmp_path / "wheelhouse" / f"vectorlite-wheel-{tag}"
        directory.mkdir(parents=True)
        wheel = directory / f"vectorlite_py-{python_version}-py3-none-{tag}.whl"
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


def copy_license_inventory_tree(destination: Path) -> None:
    copy_version_tree(destination)
    (destination / "scripts").mkdir(parents=True, exist_ok=True)
    for name in ("nightly_version.py", "check_macos_artifact.py", "collect_runtime_licenses.py"):
        shutil.copy2(ROOT / "scripts" / name, destination / "scripts" / name)
    shutil.copytree(ROOT / "third_party/diskann-0.60.0", destination / "third_party/diskann-0.60.0")
    shutil.copytree(ROOT / "third_party/rust-runtime", destination / "third_party/rust-runtime")


def load_artifact_checks(root: Path):
    spec = spec_from_file_location("artifact_checks", root / "scripts/check_macos_artifact.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def runtime_notices(root: Path) -> dict[str, bytes]:
    payloads = {
        "LICENSE.txt": (root / "LICENSE").read_bytes(),
        "LICENSE-MIT.txt": (root / "LICENSE-MIT").read_bytes(),
        "LICENSE-APACHE.txt": (root / "LICENSE-APACHE").read_bytes(),
    }
    for component in ("hnswlib", "highway"):
        payloads[f"{component}/LICENSE.txt"] = (root / "LICENSE").read_bytes()
    for name in ("LICENSE.txt", "NOTICE.txt", "PROVENANCE.json"):
        payloads[f"diskann-0.60.0/{name}"] = (root / "third_party/diskann-0.60.0" / name).read_bytes()
    runtime = root / "third_party/rust-runtime"
    for path in runtime.rglob("*"):
        if path.is_file():
            payloads[f"rust-runtime/{path.relative_to(runtime).as_posix()}"] = path.read_bytes()
    return payloads


def stamp_nightly(root: Path) -> tuple[str, str]:
    python_version, npm_version = nightly_stamp_versions(root)
    stamp = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/nightly_version.py"),
            "--root",
            str(root),
            "stamp",
            "--python-version",
            python_version,
            "--npm-version",
            npm_version,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert stamp.returncode == 0, stamp.stdout + stamp.stderr
    return python_version, npm_version


def test_nightly_stamp_keeps_runtime_license_inventory_valid(tmp_path):
    copy_license_inventory_tree(tmp_path)
    original_lock = (tmp_path / "Cargo.lock").read_bytes()
    original_raw = hashlib.sha256(original_lock).hexdigest()
    checks = load_artifact_checks(tmp_path)
    original_inventory = checks.cargo_lock_inventory_sha256(tmp_path / "Cargo.lock")

    _, npm_version = stamp_nightly(tmp_path)

    stamped_lock = (tmp_path / "Cargo.lock").read_bytes()
    assert stamped_lock != original_lock
    assert hashlib.sha256(stamped_lock).hexdigest() != original_raw
    assert f'version = "{npm_version}"'.encode() in stamped_lock
    assert b"\r\n" not in stamped_lock
    assert checks.cargo_lock_inventory_sha256(tmp_path / "Cargo.lock") == original_inventory
    manifest = json.loads((tmp_path / "third_party/rust-runtime/MANIFEST.json").read_text())
    assert manifest["cargo_lock_sha256"] == original_inventory
    checks.validate_runtime_notices(runtime_notices(tmp_path))

    crlf_lock = LOCK.to_crlf(stamped_lock)
    (tmp_path / "Cargo.lock").write_bytes(crlf_lock)
    assert checks.cargo_lock_inventory_sha256(tmp_path / "Cargo.lock") == original_inventory
    checks.validate_runtime_notices(runtime_notices(tmp_path))

    restamp_python, restamp_npm = nightly_stamp_versions(tmp_path)
    assert restamp_npm != npm_version
    stamp_nightly_with = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/nightly_version.py"),
            "--root",
            str(tmp_path),
            "stamp",
            "--python-version",
            restamp_python,
            "--npm-version",
            restamp_npm,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert stamp_nightly_with.returncode == 0, stamp_nightly_with.stdout + stamp_nightly_with.stderr
    restamped_lock = (tmp_path / "Cargo.lock").read_bytes()
    assert restamped_lock != crlf_lock
    assert f'version = "{restamp_npm}"'.encode() in restamped_lock
    assert checks.cargo_lock_inventory_sha256(tmp_path / "Cargo.lock") == original_inventory
    checks.validate_runtime_notices(runtime_notices(tmp_path))


def test_external_cargo_lock_change_still_requires_runtime_inventory_refresh(tmp_path):
    copy_license_inventory_tree(tmp_path)
    lock_path = tmp_path / "Cargo.lock"
    original = lock_path.read_bytes()
    changed = LOCK.rewrite_external_package_version(original)
    assert changed != original
    lock_path.write_bytes(changed)
    checks = load_artifact_checks(tmp_path)
    with pytest.raises(ValueError, match="Runtime license inventory must be refreshed after Cargo.lock changes"):
        checks.validate_runtime_notices(runtime_notices(tmp_path))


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
    assert "id-token: write" in workflow
    assert "NPM_PUBLISH_TOKEN" not in workflow
    assert "NODE_AUTH_TOKEN: ${{ secrets." not in workflow
    assert "registry-url: 'https://registry.npmjs.org'" in workflow
    assert "_authToken" in workflow
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "nightly" not in ci
    assert "NPM_PUBLISH_TOKEN" in ci
    assert "id-token: write" not in ci
