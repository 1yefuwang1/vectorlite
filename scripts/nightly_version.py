#!/usr/bin/env python3
"""Plan and stamp 0.3.0 nightly versions without committing to main.

Python wheels use a PEP 440 developmental version. npm, Cargo, and the
Python ``__version__`` attribute use a matching SemVer prerelease so the
native extension, wheel tests, and optional npm platform packages stay
consistent. The CMake ``VERSION`` file stays numeric.

Usage:
  python scripts/nightly_version.py plan [--date YYYYMMDD] [--github-output]
  python scripts/nightly_version.py stamp --python-version VER --npm-version VER
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def version_file() -> Path:
    return ROOT / "VERSION"


def pyproject_toml() -> Path:
    return ROOT / "pyproject.toml"


def python_init() -> Path:
    return ROOT / "bindings" / "python" / "vectorlite_py" / "__init__.py"


def cargo_manifests() -> list[Path]:
    return [
        ROOT / "Cargo.toml",
        ROOT / "vectorlite" / "vectorlite-sqlite-sys" / "Cargo.toml",
    ]


def cargo_lock() -> Path:
    return ROOT / "Cargo.lock"


def nodejs_packages_dir() -> Path:
    return ROOT / "bindings" / "nodejs" / "packages"


PLATFORM_PACKAGES = [
    "vectorlite-darwin-arm64",
    "vectorlite-linux-arm64",
    "vectorlite-linux-x64",
    "vectorlite-win32-x64",
]

BASE_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
# Always include a two-digit rebuild counter so same-day republishes stay
# PEP 440-monotonic: 0.3.0.dev2026122900 < 0.3.0.dev2026122901 < 0.3.0.dev2026123000.
PYTHON_NIGHTLY_RE = re.compile(r"^(\d+\.\d+\.\d+)\.dev(\d{8})(\d{2})$")
NPM_NIGHTLY_RE = re.compile(r"^(\d+\.\d+\.\d+)-nightly\.(\d{8})(?:\.(\d+))?$")
TAG_RE = re.compile(r"^v(\d+\.\d+\.\d+)\.dev(\d{8})(\d{2})$")


def read_base_version() -> str:
    version = version_file().read_text(encoding="utf-8").strip()
    if not BASE_VERSION_RE.match(version):
        raise SystemExit(f"VERSION must stay a numeric X.Y.Z release, found {version!r}")
    return version


def parse_python_nightly(version: str) -> tuple[str, str, int]:
    match = PYTHON_NIGHTLY_RE.match(version)
    if not match:
        raise SystemExit(
            f"Python nightly version must look like 0.3.0.devYYYYMMDDNN, found {version!r}"
        )
    return match.group(1), match.group(2), int(match.group(3))


def parse_npm_nightly(version: str) -> tuple[str, str, int]:
    match = NPM_NIGHTLY_RE.match(version)
    if not match:
        raise SystemExit(
            f"npm nightly version must look like 0.3.0-nightly.YYYYMMDD[.N], found {version!r}"
        )
    rebuild = int(match.group(3) or 0)
    return match.group(1), match.group(2), rebuild


def npm_version_for(base: str, date: str, rebuild: int) -> str:
    if rebuild == 0:
        return f"{base}-nightly.{date}"
    return f"{base}-nightly.{date}.{rebuild}"


def python_version_for(base: str, date: str, rebuild: int) -> str:
    return f"{base}.dev{date}{rebuild:02d}"


def tag_for(python_version: str) -> str:
    return f"v{python_version}"


def list_nightly_tags(base: str) -> list[str]:
    result = subprocess.run(
        ["git", "tag", "-l", f"v{base}.dev*"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    tags = [line.strip() for line in result.stdout.splitlines() if TAG_RE.match(line.strip())]
    tags.sort(key=lambda tag: tag)
    return tags


def tag_commit(tag: str) -> str:
    result = subprocess.run(
        ["git", "rev-list", "-n", "1", tag],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def next_rebuild(base: str, date: str, tags: list[str]) -> int:
    used = set()
    for tag in tags:
        match = TAG_RE.match(tag)
        if match and match.group(1) == base and match.group(2) == date:
            used.add(int(match.group(3)))
    rebuild = 0
    while rebuild in used:
        rebuild += 1
    if rebuild > 99:
        raise SystemExit(f"No unused nightly rebuild index left for {date}")
    return rebuild


def write_github_output(values: dict[str, str]) -> None:
    output_path = os.environ.get("GITHUB_OUTPUT")
    if not output_path:
        raise SystemExit("GITHUB_OUTPUT is not set")
    with open(output_path, "a", encoding="utf-8") as handle:
        for key, value in values.items():
            handle.write(f"{key}={value}\n")


def plan(args: argparse.Namespace) -> dict[str, str]:
    base = read_base_version()
    date = args.date or subprocess.check_output(["date", "-u", "+%Y%m%d"], text=True).strip()
    if not re.fullmatch(r"\d{8}", date):
        raise SystemExit(f"date must be YYYYMMDD, found {date!r}")

    sha = args.sha or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    tags = list_nightly_tags(base)
    last_tag = tags[-1] if tags else ""
    last_sha = tag_commit(last_tag) if last_tag else ""

    should_run = "true"
    skip_reason = ""
    if args.event == "schedule" and last_sha and last_sha == sha:
        should_run = "false"
        skip_reason = f"main has no new commits since nightly tag {last_tag}"

    rebuild = next_rebuild(base, date, tags)
    python_version = python_version_for(base, date, rebuild)
    npm_version = npm_version_for(base, date, rebuild)
    publish = "true" if args.publish and should_run == "true" else "false"

    return {
        "base_version": base,
        "date": date,
        "sha": sha,
        "should_run": should_run,
        "skip_reason": skip_reason,
        "python_version": python_version,
        "npm_version": npm_version,
        "cargo_version": npm_version,
        "tag": tag_for(python_version),
        "rebuild": str(rebuild),
        "publish": publish,
        "last_tag": last_tag,
        "last_sha": last_sha,
    }


def update_file_regex(path: Path, pattern: str, replacement: str) -> None:
    text = path.read_text(encoding="utf-8")
    new_text, count = re.subn(pattern, replacement, text, flags=re.MULTILINE)
    if count == 0:
        raise SystemExit(f"no match for pattern in {path}")
    path.write_text(new_text, encoding="utf-8", newline="\n")


def update_json_version(path: Path, version: str) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    data["version"] = version
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def stamp(python_version: str, npm_version: str) -> None:
    base = read_base_version()
    py_base, py_date, py_rebuild = parse_python_nightly(python_version)
    npm_base, npm_date, npm_rebuild = parse_npm_nightly(npm_version)
    if (py_base, py_date, py_rebuild) != (npm_base, npm_date, npm_rebuild):
        raise SystemExit(
            f"Python version {python_version} does not match npm version {npm_version}"
        )
    if py_base != base:
        raise SystemExit(f"Nightly base {py_base} does not match VERSION {base}")

    print(f"Stamping Python package version {python_version}")
    update_file_regex(pyproject_toml(), r'^version = ".*"', f'version = "{python_version}"')

    print(f"Stamping runtime/npm/Cargo version {npm_version}")
    update_file_regex(python_init(), r"^__version__ = '.*'", f"__version__ = '{npm_version}'")
    for manifest in cargo_manifests():
        update_file_regex(manifest, r'^version = ".*"', f'version = "{npm_version}"')
    for crate in ["vectorlite", "vectorlite-sqlite-sys"]:
        update_file_regex(
            cargo_lock(),
            rf'(^\[\[package\]\]\nname = "{crate}"\nversion = ")[^"]*(")',
            rf"\g<1>{npm_version}\g<2>",
        )

    main_pkg = nodejs_packages_dir() / "vectorlite" / "package.json"
    data = json.loads(main_pkg.read_text(encoding="utf-8"))
    data["version"] = npm_version
    if "optionalDependencies" in data:
        for dep in data["optionalDependencies"]:
            data["optionalDependencies"][dep] = npm_version
    main_pkg.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")

    for pkg_name in PLATFORM_PACKAGES:
        update_json_version(nodejs_packages_dir() / pkg_name / "package.json", npm_version)

    print("Nightly versions stamped; VERSION and vcpkg.json remain at the base release.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Repository root; defaults to the checkout containing this script")
    sub = parser.add_subparsers(dest="command", required=True)

    plan_parser = sub.add_parser("plan", help="Compute skip logic and unused nightly versions")
    plan_parser.add_argument("--date", help="UTC date as YYYYMMDD; defaults to today")
    plan_parser.add_argument("--sha", help="Commit SHA being built; defaults to HEAD")
    plan_parser.add_argument(
        "--event",
        default="workflow_dispatch",
        help="GitHub event name; scheduled runs skip when HEAD already has a nightly tag",
    )
    plan_parser.add_argument(
        "--publish",
        action="store_true",
        help="Mark the plan as a publishing run",
    )
    plan_parser.add_argument(
        "--github-output",
        action="store_true",
        help="Write plan fields to GITHUB_OUTPUT",
    )

    stamp_parser = sub.add_parser("stamp", help="Rewrite working-tree versions for a nightly build")
    stamp_parser.add_argument("--python-version", required=True)
    stamp_parser.add_argument("--npm-version", required=True)
    return parser


def main() -> None:
    global ROOT
    args = build_parser().parse_args()
    if args.root is not None:
        ROOT = args.root.resolve()
    if args.command == "plan":
        result = plan(args)
        print(json.dumps(result, indent=2))
        if args.github_output:
            write_github_output(result)
        return
    stamp(args.python_version, args.npm_version)


if __name__ == "__main__":
    main()
