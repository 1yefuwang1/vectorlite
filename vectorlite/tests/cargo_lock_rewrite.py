"""Rewrite Cargo.lock package versions without assuming a checkout version.

Packaging tests run on unstamped release trees, future version bumps, and
nightly-stamped working copies. Helpers here read the versions that are
actually present and rewrite them to a value that is guaranteed to differ.
"""

from __future__ import annotations

from pathlib import Path
import json
import re


WORKSPACE_PACKAGES = ("vectorlite", "vectorlite-sqlite-sys")
LOCK_PACKAGE = re.compile(
    r'^\[\[package\]\]\nname = "([^"]+)"\nversion = "([^"]+)"',
    re.MULTILINE,
)


def checkout_base_version(root: Path) -> str:
    return (root / "VERSION").read_text(encoding="utf-8").strip()


def normalize_lock_text(payload: bytes | str) -> tuple[str, str]:
    text = payload.decode("utf-8") if isinstance(payload, (bytes, bytearray)) else payload
    newline = "\r\n" if "\r\n" in text else "\n"
    return text.replace("\r\n", "\n").replace("\r", "\n"), newline


def encode_lock_text(text: str, newline: str) -> bytes:
    if newline == "\r\n":
        text = text.replace("\n", "\r\n")
    return text.encode("utf-8")


def lock_package_versions(payload: bytes | str) -> dict[str, str]:
    text, _ = normalize_lock_text(payload)
    versions = dict(LOCK_PACKAGE.findall(text))
    if not versions:
        raise AssertionError("Cargo.lock contains no package version entries")
    return versions


def rewrite_lock_package_version(payload: bytes | str, name: str, new_version: str) -> bytes:
    text, newline = normalize_lock_text(payload)
    pattern = re.compile(
        rf'(^\[\[package\]\]\nname = "{re.escape(name)}"\nversion = ")[^"]*(")',
        re.MULTILINE,
    )
    rewritten, count = pattern.subn(rf"\g<1>{new_version}\g<2>", text, count=1)
    if count != 1:
        raise AssertionError(f"Cargo.lock is missing package {name}")
    return encode_lock_text(rewritten, newline)


def distinct_version(existing: set[str], prefix: str = "0.0.0-inventory-probe") -> str:
    candidate = prefix
    index = 0
    while candidate in existing:
        index += 1
        candidate = f"{prefix}.{index}"
    return candidate


def rewrite_workspace_versions(payload: bytes | str, new_version: str | None = None) -> bytes:
    versions = lock_package_versions(payload)
    missing = [name for name in WORKSPACE_PACKAGES if name not in versions]
    if missing:
        raise AssertionError("Cargo.lock is missing workspace packages: " + ", ".join(missing))
    if new_version is None:
        new_version = distinct_version(set(versions.values()))
    rewritten = payload if isinstance(payload, (bytes, bytearray)) else payload.encode("utf-8")
    for name in WORKSPACE_PACKAGES:
        rewritten = rewrite_lock_package_version(rewritten, name, new_version)
    if rewritten == (payload if isinstance(payload, (bytes, bytearray)) else payload.encode("utf-8")):
        raise AssertionError(f"workspace rewrite to {new_version!r} did not change Cargo.lock")
    return rewritten


def rewrite_external_package_version(payload: bytes | str, name: str = "anyhow") -> bytes:
    versions = lock_package_versions(payload)
    if name not in versions:
        raise AssertionError(f"Cargo.lock is missing external package {name}")
    probe = distinct_version(set(versions.values()), prefix=f"{versions[name]}-inventory-probe")
    rewritten = rewrite_lock_package_version(payload, name, probe)
    original = payload if isinstance(payload, (bytes, bytearray)) else payload.encode("utf-8")
    if rewritten == original:
        raise AssertionError(f"external rewrite of {name} did not change Cargo.lock")
    return rewritten


def to_crlf(payload: bytes) -> bytes:
    return payload.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")


def current_packaging_versions(root: Path) -> set[str]:
    versions = {checkout_base_version(root)}
    lock_path = root / "Cargo.lock"
    if lock_path.is_file():
        versions.update(lock_package_versions(lock_path.read_bytes()).values())
    patterns = (
        (root / "pyproject.toml", re.compile(r'^version = "([^"]+)"', re.MULTILINE)),
        (root / "Cargo.toml", re.compile(r'^version = "([^"]+)"', re.MULTILINE)),
        (
            root / "vectorlite/vectorlite-sqlite-sys/Cargo.toml",
            re.compile(r'^version = "([^"]+)"', re.MULTILINE),
        ),
        (
            root / "bindings/python/vectorlite_py/__init__.py",
            re.compile(r"^__version__ = '([^']+)'", re.MULTILINE),
        ),
    )
    for path, pattern in patterns:
        if path.is_file():
            match = pattern.search(path.read_text(encoding="utf-8"))
            if match:
                versions.add(match.group(1))
    package_json = root / "bindings/nodejs/packages/vectorlite/package.json"
    if package_json.is_file():
        versions.add(json.loads(package_json.read_text(encoding="utf-8")).get("version", ""))
    versions.discard("")
    return versions


def unused_nightly_versions(root: Path, python_version_for, npm_version_for) -> tuple[str, str]:
    """Return a nightly stamp that differs from the versions currently on disk."""
    base = checkout_base_version(root)
    occupied = current_packaging_versions(root)
    for rebuild in range(100):
        python_version = python_version_for(base, "20990101", rebuild)
        npm_version = npm_version_for(base, "20990101", rebuild)
        if python_version not in occupied and npm_version not in occupied:
            return python_version, npm_version
    raise AssertionError("no unused nightly stamp remains for 20990101")
