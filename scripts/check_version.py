#!/usr/bin/env python3
"""Verify all version strings match the VERSION file.

Usage: python scripts/check_version.py
Exit code 0 if all versions match, 1 if any mismatch.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_expected_version() -> str:
    return (ROOT / "VERSION").read_text().strip()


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


def main() -> None:
    expected = read_expected_version()
    print(f"Expected version: {expected}")

    errors: list[str] = []

    # pyproject.toml
    check_file_regex(
        ROOT / "pyproject.toml",
        r'^version = "(.+)"',
        expected,
        errors,
    )

    # Python __init__.py
    check_file_regex(
        ROOT / "bindings" / "python" / "vectorlite_py" / "__init__.py",
        r"^__version__ = '(.+)'",
        expected,
        errors,
    )

    # vcpkg.json
    check_file_regex(
        ROOT / "vcpkg.json",
        r'"version-string": "(.+)"',
        expected,
        errors,
    )

    # The shipped extension reports CARGO_PKG_VERSION; include both Rust crates
    # and their workspace lockfile records in the release consistency check.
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

    # Node.js package.json files
    nodejs_dir = ROOT / "bindings" / "nodejs" / "packages"
    for pkg_name in [
        "vectorlite",
        "vectorlite-darwin-arm64",
        "vectorlite-linux-x64",
        "vectorlite-win32-x64",
    ]:
        check_json_version(nodejs_dir / pkg_name / "package.json", expected, errors)

    # Main package optionalDependencies
    main_pkg = json.loads((nodejs_dir / "vectorlite" / "package.json").read_text())
    for dep, ver in main_pkg.get("optionalDependencies", {}).items():
        if ver != expected:
            errors.append(
                f"  {nodejs_dir / 'vectorlite' / 'package.json'}: "
                f"optionalDependencies[{dep}] = '{ver}', expected '{expected}'"
            )

    check_license_metadata(errors)

    if errors:
        print("Version or license mismatches found:")
        for e in errors:
            print(e)
        sys.exit(1)
    else:
        print("All versions match.")
        print("License metadata is MIT OR Apache-2.0.")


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
    for pkg_name in [
        "vectorlite",
        "vectorlite-darwin-arm64",
        "vectorlite-linux-x64",
        "vectorlite-win32-x64",
    ]:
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


if __name__ == "__main__":
    main()
