#!/usr/bin/env python3
"""Verify the committed Rust runtime notice inventory matches Cargo.lock.

This is a lockfile-hash identity check, not an SPDX/CycloneDX SBOM. Full notice
payload verification remains in scripts/check_macos_artifact.py.
"""

import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "third_party/rust-runtime/MANIFEST.json"
LOCKFILE = ROOT / "Cargo.lock"


def main():
    digest = hashlib.sha256(LOCKFILE.read_bytes()).hexdigest()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    recorded = manifest.get("cargo_lock_sha256")
    if recorded != digest:
        raise SystemExit(
            "Runtime license inventory is stale: "
            f"third_party/rust-runtime/MANIFEST.json cargo_lock_sha256={recorded!r} "
            f"does not match Cargo.lock SHA-256 {digest}. Refresh the inventory "
            "with scripts/collect_runtime_licenses.py after Cargo.lock changes."
        )
    print(f"Runtime notice inventory matches Cargo.lock ({digest})")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise SystemExit(f"Runtime inventory check failed: {error}") from error
