#!/usr/bin/env python3
"""Checksum-compare staged npm platform binaries against validated wheel payloads."""

import hashlib
from pathlib import Path
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PLATFORMS = {
    "linux-x64": ("manylinux", "x86_64.whl", "vectorlite-linux-x64", "vectorlite.so"),
    "linux-arm64": ("manylinux", "aarch64.whl", "vectorlite-linux-arm64", "vectorlite.so"),
    "win32-x64": ("win", "amd64.whl", "vectorlite-win32-x64", "vectorlite.dll"),
    "darwin-arm64": ("macosx", "arm64.whl", "vectorlite-darwin-arm64", "vectorlite.dylib"),
}


def wheel_for(platform, wheels):
    marker, suffix, _, _ = PLATFORMS[platform]
    matches = [
        wheel for wheel in wheels
        if marker in wheel.name and wheel.name.endswith(suffix)
    ]
    if platform == "darwin-arm64":
        matches = [wheel for wheel in matches if wheel.name.endswith("-macosx_11_0_arm64.whl")]
    if len(matches) != 1:
        raise SystemExit(
            f"Expected exactly one {platform} wheel, found {[wheel.name for wheel in matches]}"
        )
    return matches[0]


def main():
    wheels = sorted((ROOT / "wheelhouse").glob("vectorlite-wheel*/*.whl"))
    if not wheels:
        wheels = sorted((ROOT / "wheelhouse").glob("*.whl"))
    if not wheels:
        raise SystemExit("No wheels found to compare against staged npm binaries")

    for platform, (_, _, package, filename) in PLATFORMS.items():
        wheel = wheel_for(platform, wheels)
        staged = ROOT / "bindings/nodejs/packages" / package / "src" / filename
        if not staged.is_file():
            raise SystemExit(f"Staged npm binary is missing: {staged}")
        with zipfile.ZipFile(wheel) as archive:
            payload = archive.read(f"vectorlite_py/{filename}")
        staged_bytes = staged.read_bytes()
        wheel_digest = hashlib.sha256(payload).hexdigest()
        staged_digest = hashlib.sha256(staged_bytes).hexdigest()
        if staged_digest != wheel_digest:
            raise SystemExit(
                f"Staged {platform} binary {staged} SHA-256 {staged_digest} "
                f"does not match {wheel.name} payload {wheel_digest}"
            )
        print(f"Checksum matched {platform}: {staged_digest} ({wheel.name})")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, zipfile.BadZipFile) as error:
        raise SystemExit(f"Staged npm binary check failed: {error}") from error
