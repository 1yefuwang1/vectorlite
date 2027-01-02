#!/usr/bin/env python3
"""Verify all version strings match the VERSION file.

Usage: python scripts/check_version.py
Exit code 0 if all versions match, 1 if any mismatch.

Nightly workflow stamps rewrite packaging versions in the working tree:
Python uses PEP 440 ``X.Y.Z.devYYYYMMDDNN``, while npm, Cargo, and
``vectorlite_py.__version__`` use ``X.Y.Z-nightly.YYYYMMDD[.N]``. VERSION and
vcpkg stay on the numeric base so CMake can still parse the project version.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BASE_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
PYTHON_NIGHTLY_RE = re.compile(r"^(\d+\.\d+\.\d+)\.dev(\d{8})(\d{2})$")
NPM_NIGHTLY_RE = re.compile(r"^(\d+\.\d+\.\d+)-nightly\.(\d{8})(?:\.(\d+))?$")

NODEJS_PACKAGES = [
    "vectorlite",
    "vectorlite-darwin-arm64",
    "vectorlite-linux-arm64",
    "vectorlite-linux-x64",
    "vectorlite-win32-x64",
]


def read_expected_version() -> str:
    return (ROOT / "VERSION").read_text().strip()


def read_pyproject_version() -> str:
    text = (ROOT / "pyproject.toml").read_text()
    match = re.search(r'^version = "(.+)"', text, re.MULTILINE)
    if not match:
        raise SystemExit("pyproject.toml: version pattern not found")
    return match.group(1)


def check_file_regex(path: Path, pattern: str, expected: str, errors: list) -> None:
    text = path.read_text()
    match = re.search(pattern, text, re.MULTILINE)
    if not match:
        errors.append(f"  {path}: pattern not found")
    elif match.group(1) != expected:
        errors.append(f"  {path}: found '{match.group(1)}', expected '{expected}'")


def check_json_version(path: Path, expected: str, errors: list) -> None:
    data = json.loads(path.read_text())
    actual = data.get("version", "")
    if actual != expected:
        errors.append(f"  {path}: found '{actual}', expected '{expected}'")


def check_cargo(expected: str, errors: list) -> None:
    for manifest in [
        ROOT / "Cargo.toml",
        ROOT / "vectorlite" / "vectorlite-sqlite-sys" / "Cargo.toml",
    ]:
        check_file_regex(manifest, r'^version = "(.+)"', expected, errors)
    for crate in ["vectorlite", "vectorlite-sqlite-sys"]:
        check_file_regex(
            ROOT / "Cargo.lock",
            rf'^\[\[package\]\]\nname = "{crate}"\nversion = "([^"]+)"',
            expected,
            errors,
        )


def check_nodejs(expected: str, errors: list) -> None:
    nodejs_dir = ROOT / "bindings" / "nodejs" / "packages"
    for pkg_name in NODEJS_PACKAGES:
        check_json_version(nodejs_dir / pkg_name / "package.json", expected, errors)

    main_pkg = json.loads((nodejs_dir / "vectorlite" / "package.json").read_text())
    for dep, ver in main_pkg.get("optionalDependencies", {}).items():
        if ver != expected:
            errors.append(
                f"  {nodejs_dir / 'vectorlite' / 'package.json'}: "
                f"optionalDependencies[{dep}] = '{ver}', expected '{expected}'"
            )


def npm_version_for(base: str, date: str, rebuild: int) -> str:
    if rebuild == 0:
        return f"{base}-nightly.{date}"
    return f"{base}-nightly.{date}.{rebuild}"


def check_release_versions(expected: str, errors: list) -> None:
    check_file_regex(
        ROOT / "pyproject.toml",
        r'^version = "(.+)"',
        expected,
        errors,
    )
    check_file_regex(
        ROOT / "bindings" / "python" / "vectorlite_py" / "__init__.py",
        r"^__version__ = '(.+)'",
        expected,
        errors,
    )
    check_file_regex(
        ROOT / "vcpkg.json",
        r'"version-string": "(.+)"',
        expected,
        errors,
    )
    check_cargo(expected, errors)
    check_nodejs(expected, errors)


def check_nightly_versions(base: str, python_version: str, errors: list) -> None:
    match = PYTHON_NIGHTLY_RE.match(python_version)
    if not match or match.group(1) != base:
        errors.append(
            f"  pyproject.toml: found '{python_version}', expected a {base}.devYYYYMMDDNN nightly"
        )
        return

    date = match.group(2)
    rebuild = int(match.group(3))
    npm_version = npm_version_for(base, date, rebuild)

    check_file_regex(
        ROOT / "bindings" / "python" / "vectorlite_py" / "__init__.py",
        r"^__version__ = '(.+)'",
        npm_version,
        errors,
    )
    # CMake project(VERSION) and the vcpkg manifest stay on the numeric base.
    check_file_regex(
        ROOT / "vcpkg.json",
        r'"version-string": "(.+)"',
        base,
        errors,
    )
    check_cargo(npm_version, errors)
    check_nodejs(npm_version, errors)

    npm_match = NPM_NIGHTLY_RE.match(npm_version)
    if not npm_match:
        errors.append(f"  derived npm version '{npm_version}' is not a nightly SemVer")


def check_license_metadata(errors: list) -> None:
    cargo_license = "MIT OR Apache-2.0"
    npm_license = "(MIT OR Apache-2.0)"
    license_files = ("LICENSE", "LICENSE-MIT", "LICENSE-APACHE")

    for manifest in [
        ROOT / "Cargo.toml",
        ROOT / "vectorlite" / "vectorlite-sqlite-sys" / "Cargo.toml",
    ]:
        check_file_regex(manifest, r'^license = "(.+)"', cargo_license, errors)

    check_file_regex(
        ROOT / "pyproject.toml",
        r'^license = "(.+)"',
        cargo_license,
        errors,
    )
    check_file_regex(
        ROOT / "vcpkg.json",
        r'"license": "(.+)"',
        cargo_license,
        errors,
    )

    nodejs_dir = ROOT / "bindings" / "nodejs" / "packages"
    for pkg_name in NODEJS_PACKAGES:
        package_dir = nodejs_dir / pkg_name
        manifest = json.loads((package_dir / "package.json").read_text())
        actual = manifest.get("license", "")
        if actual != npm_license:
            errors.append(
                f"  {package_dir / 'package.json'}: license '{actual}', expected '{npm_license}'"
            )
        files = set(manifest.get("files", []))
        missing = [name for name in license_files if name not in files]
        if missing:
            errors.append(
                f"  {package_dir / 'package.json'}: files omitted {', '.join(missing)}"
            )
        for name in license_files:
            packaged = package_dir / name
            source = ROOT / name
            if not packaged.is_file():
                errors.append(f"  {packaged}: missing")
            elif packaged.read_bytes() != source.read_bytes():
                errors.append(f"  {packaged}: differs from repository root {name}")
        repository = manifest.get("repository")
        repository_url = repository.get("url") if isinstance(repository, dict) else repository
        expected_repository = "https://github.com/1yefuwang1/vectorlite"
        if repository_url != expected_repository:
            errors.append(
                f"  {package_dir / 'package.json'}: repository '{repository_url}', "
                f"expected '{expected_repository}'"
            )


def main() -> None:
    global ROOT
    if len(sys.argv) == 3 and sys.argv[1] == "--root":
        ROOT = Path(sys.argv[2]).resolve()
    elif len(sys.argv) != 1:
        print(f"Usage: {sys.argv[0]} [--root PATH]")
        sys.exit(1)

    expected = read_expected_version()
    print(f"Expected version: {expected}")

    errors: list[str] = []
    if not BASE_VERSION_RE.match(expected):
        errors.append(f"  VERSION: found '{expected}', expected a numeric X.Y.Z release")
        pyproject_version = expected
    else:
        pyproject_version = read_pyproject_version()
        if pyproject_version == expected:
            check_release_versions(expected, errors)
        else:
            print(f"Nightly Python version: {pyproject_version}")
            check_nightly_versions(expected, pyproject_version, errors)

    check_license_metadata(errors)

    if errors:
        print("Version or license mismatches found:")
        for e in errors:
            print(e)
        sys.exit(1)
    else:
        print("All versions match.")
        print("License metadata is MIT OR Apache-2.0.")


if __name__ == "__main__":
    main()
