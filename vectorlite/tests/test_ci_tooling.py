"""Regression coverage for CI runtime and packaging warning fixes."""

import importlib.util
import io
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tomllib
import zipfile

import pytest


ROOT = Path(__file__).resolve().parents[2]
# These exact refs were audited against their published action manifests: all
# JavaScript entrypoints (including post actions) use the Node 24 runtime.
NODE24_ACTIONS = {
    "actions/checkout@v7",
    "actions/setup-python@v7",
    "actions/cache@v6",
    "actions/upload-artifact@v7",
    "actions/download-artifact@v8",
    "actions/setup-node@v7",
    "jwlawson/actions-setup-cmake@v2",
    "astral-sh/setup-uv@v8.2.0",
    "benjlevesque/short-sha@v4.0",
    "peaceiris/actions-gh-pages@v4.1.0",
}


def test_workflows_use_only_audited_node24_actions():
    for workflow in (ROOT / ".github/workflows").glob("*.yml"):
        refs = re.findall(
            r"^[ \t]*(?:-\s*)?uses:\s*(\S+)\s*$",
            workflow.read_text(encoding="utf-8"),
            re.MULTILINE,
        )
        assert refs, f"No action declarations found in {workflow}"
        assert set(refs) <= NODE24_ACTIONS, f"Unaudited action runtime in {workflow}: {set(refs) - NODE24_ACTIONS}"


def test_packaging_does_not_request_disabled_pypy_or_redundant_ninja():
    configuration = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "pp*" not in configuration["tool"]["cibuildwheel"]["skip"]
    requirements = {
        re.match(r"[\w-]+", requirement).group(0).lower()
        for requirement in configuration["build-system"]["requires"]
    }
    assert "ninja" not in requirements
    assert "scikit-build-core" in requirements


def test_native_setup_replaces_deprecated_actions_without_losing_linker_pin():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert workflow.count("run: ./scripts/setup_msvc.ps1") == 2
    assert workflow.count("run: python scripts/setup_ninja.py") == 2
    assert workflow.count("CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER=$linker") == 2
    assert (ROOT / "scripts/setup_msvc.ps1").is_file()


def test_ci_caching_and_linux_wheel_vcpkg_prerequisites():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    install_rust = (ROOT / "scripts/install_rust.sh").read_text(encoding="utf-8")
    configuration = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    linux_env = configuration["tool"]["cibuildwheel"]["linux"]["environment"]

    # Linux manylinux_2_28 must install zip so vcpkg binary cache archives save.
    assert "command -v zip" in install_rust
    assert "dnf install -y zip" in install_rust
    # Linux wheel builds use Release-only vcpkg ports and mounted cache dirs outside /project.
    # CMake selects the host -release triplet so the same container env works on x64 and aarch64.
    assert "VCPKG_TARGET_TRIPLET" not in linux_env
    cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    assert 'set(VCPKG_TARGET_TRIPLET "x64-linux-release"' in cmake
    assert 'set(VCPKG_TARGET_TRIPLET "arm64-linux-release"' in cmake
    assert linux_env["VCPKG_DEFAULT_BINARY_CACHE"] == "/vcpkg-binary-cache"
    assert linux_env["VECTORLITE_CARGO_TARGET_DIR"] == "/cargo-target"
    # CI configures Cargo caching and parallel pytest in both stages.
    assert "cargo-native-" in workflow
    assert "cargo-wheel-linux-manylinux_2_28-" in workflow
    assert "ubuntu-24.04-arm" in workflow
    assert "cargo-wheel-" in workflow
    assert "-n auto" in workflow
    assert "scripts/run_wheel_tests.py -n auto" in workflow
    assert 'CIBUILDWHEEL_VERSION: "3.3.1"' in workflow
    assert 'cibuildwheel==${CIBUILDWHEEL_VERSION}' in workflow
    assert "cibw${CIBUILDWHEEL_VERSION}" in workflow
    assert "cibuildwheel==3.3.1" not in workflow
    assert "python scripts/check_runtime_inventory.py" in workflow
    assert "python scripts/check_staged_npm_binaries.py" in workflow
    assert "Twine upload requires at least one .whl artifact" in workflow
    assert "tags:" in workflow
    assert "cargo fmt --all --check" in workflow
    assert "cargo clippy --locked --workspace --all-targets -- -D warnings" in workflow


@pytest.fixture
def ninja_setup(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("setup_ninja", ROOT / "scripts/setup_ninja.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    github_path = tmp_path / "github-path"
    github_path.write_text("existing-path\n", encoding="utf-8")
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path / "runner"))
    monkeypatch.setenv("GITHUB_PATH", str(github_path))
    return module, github_path


def mock_ninja_archive(monkeypatch, module, platform, version):
    filename = "ninja.exe" if platform == "win32" else "ninja"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(filename, b"mock Ninja binary")
    payload = buffer.getvalue()

    def download(url, timeout):
        assert url == f"https://github.com/ninja-build/ninja/releases/download/v1.13.2/{module.ninja_asset(platform)}"
        assert timeout == 60
        return io.BytesIO(payload)

    def executable_version(command, text):
        assert Path(command[0]).name == filename
        assert command[1:] == ["--version"]
        assert text is True
        return f"{version}\n"

    monkeypatch.setattr(module.urllib.request, "urlopen", download)
    monkeypatch.setattr(module.subprocess, "check_output", executable_version)


@pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
def test_ninja_installs_exact_upstream_binary_and_preserves_path(ninja_setup, monkeypatch, platform):
    module, github_path = ninja_setup
    mock_ninja_archive(monkeypatch, module, platform, module.VERSION)
    module.install_ninja(platform)
    directory = github_path.parent / "runner" / "ninja-1.13.2"
    filename = "ninja.exe" if platform == "win32" else "ninja"
    executable = directory / filename
    assert executable.read_bytes() == b"mock Ninja binary"
    assert github_path.read_text(encoding="utf-8") == f"existing-path\n{directory.resolve()}\n"
    if platform != "win32" and os.name != "nt":
        assert stat.S_IMODE(executable.stat().st_mode) == 0o755


def test_ninja_selects_linux_aarch64_release_asset(ninja_setup, monkeypatch):
    module, github_path = ninja_setup
    mock_ninja_archive(monkeypatch, module, "linux", module.VERSION)

    def download(url, timeout):
        assert url.endswith("/ninja-linux-aarch64.zip")
        assert timeout == 60
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("ninja", b"mock Ninja binary")
        return io.BytesIO(buffer.getvalue())

    monkeypatch.setattr(module.urllib.request, "urlopen", download)
    module.install_ninja("linux", "aarch64")
    executable = github_path.parent / "runner" / "ninja-1.13.2" / "ninja"
    assert executable.read_bytes() == b"mock Ninja binary"


def test_ninja_rejects_unsupported_host_before_downloading(ninja_setup):
    module, github_path = ninja_setup
    with pytest.raises(RuntimeError, match="Unsupported Ninja host"):
        module.install_ninja("unsupported")
    assert github_path.read_text(encoding="utf-8") == "existing-path\n"


def test_ninja_rejects_unsupported_linux_architecture_before_downloading(ninja_setup):
    module, github_path = ninja_setup
    with pytest.raises(RuntimeError, match="Unsupported Ninja Linux architecture"):
        module.install_ninja("linux", "ppc64le")
    assert github_path.read_text(encoding="utf-8") == "existing-path\n"


def test_bootstrap_vcpkg_fails_fast_when_submodule_is_missing(tmp_path):
    script = tmp_path / "bootstrap_vcpkg.py"
    script.write_text((ROOT / "bootstrap_vcpkg.py").read_text(encoding="utf-8"), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "git submodule update --init --recursive" in result.stderr


def test_runtime_inventory_lockfile_hash_matches_cargo_lock():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check_runtime_inventory.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "matches Cargo.lock" in result.stdout


def test_ninja_rejects_wrong_version_before_exporting_path(ninja_setup, monkeypatch):
    module, github_path = ninja_setup
    mock_ninja_archive(monkeypatch, module, "linux", "0.0.0")
    with pytest.raises(RuntimeError, match="Expected Ninja 1.13.2"):
        module.install_ninja("linux")
    assert github_path.read_text(encoding="utf-8") == "existing-path\n"
