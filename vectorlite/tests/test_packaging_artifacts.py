"""Synthetic artifact/license checks; no extension or package build is involved."""

import hashlib
import importlib.util
import io
import json
from pathlib import Path
import struct
import tomllib
import zipfile

import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("artifact_checks", ROOT / "scripts/check_macos_artifact.py")
CHECKS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECKS)
LOCK_SPEC = importlib.util.spec_from_file_location(
    "cargo_lock_rewrite", ROOT / "vectorlite/tests/cargo_lock_rewrite.py"
)
LOCK = importlib.util.module_from_spec(LOCK_SPEC)
LOCK_SPEC.loader.exec_module(LOCK)


def macho(minimum=11, *, architecture=0x0100000C, file_type=6, legacy=False):
    if legacy:
        command = struct.pack("<4I", 0x24, 16, minimum << 16, minimum << 16)
    else:
        command = struct.pack("<6I", 0x32, 24, 1, minimum << 16, minimum << 16, 0)
    return struct.pack("<IiiIIIII", 0xFEEDFACF, architecture, 0, file_type, 1, len(command), 0, 0) + command


def member(name, payload):
    header = f"{name:<16}{0:<12}{0:<6}{0:<6}{'100644':<8}{len(payload):<10}`\n".encode("ascii")
    assert len(header) == 60
    return header + payload + (b"\n" if len(payload) % 2 else b"")


def notices():
    payloads = {
        "LICENSE.txt": (ROOT / "LICENSE").read_bytes(),
        "LICENSE-MIT.txt": (ROOT / "LICENSE-MIT").read_bytes(),
        "LICENSE-APACHE.txt": (ROOT / "LICENSE-APACHE").read_bytes(),
    }
    for component in ("hnswlib", "highway"):
        payloads[f"{component}/LICENSE.txt"] = (ROOT / "LICENSE").read_bytes()
    for name in ("LICENSE.txt", "NOTICE.txt", "PROVENANCE.json"):
        payloads[f"diskann-0.60.0/{name}"] = (ROOT / "third_party/diskann-0.60.0" / name).read_bytes()
    runtime = ROOT / "third_party/rust-runtime"
    for path in runtime.rglob("*"):
        if path.is_file():
            payloads[f"rust-runtime/{path.relative_to(runtime).as_posix()}"] = path.read_bytes()
    return payloads


def zip_payloads(payloads):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in payloads.items():
            archive.writestr(CHECKS.NOTICE_PREFIX + name, payload)
    buffer.seek(0)
    return buffer


@pytest.mark.parametrize("legacy", [False, True])
def test_macos_metadata_accepts_thin_arm64_at_declared_floor(legacy):
    assert CHECKS.validate_macho(macho(legacy=legacy)) == (11, 0, 0)


@pytest.mark.parametrize("payload,message", [
    (macho(27), "exceeds 11.0"),
    (macho(architecture=0x01000007), "expected arm64"),
    (macho(file_type=1), "file type"),
    (b"\xca\xfe\xba\xbe" + bytes(64), "thin"),
    (macho()[:-1], "truncated"),
    (struct.pack("<IiiIIIII", 0xFEEDFACF, 0x0100000C, 0, 6, 0, 0, 0, 0), "missing"),
])
def test_macos_metadata_rejects_higher_floor_architecture_and_truncation(payload, message):
    with pytest.raises(ValueError, match=message):
        CHECKS.validate_macho(payload)


def test_macos_load_command_sizes_and_platform_are_validated():
    for word, value in [(9, 4), (10, 2), (13, 999)]:
        broken = bytearray(macho())
        struct.pack_into("<I", broken, word * 4, value)
        with pytest.raises(ValueError):
            CHECKS.validate_macho(broken)


def test_archive_audits_each_object_not_just_final_link_target():
    current = macho(file_type=1)
    symbols = member("__.SYMDEF/", b"not a Mach-O symbol index")
    assert CHECKS.validate_archive(b"!<arch>\n" + symbols + member("good.o/", current)) == 1
    assert CHECKS.validate_macho(macho()) == (11, 0, 0)
    with pytest.raises(ValueError, match="old.o.*exceeds 11.0"):
        CHECKS.validate_archive(b"!<arch>\n" + member("good.o/", current) + member("old.o/", macho(27, file_type=1)))


def test_archive_supports_bsd_and_gnu_long_names():
    payload = macho(file_type=1)
    name = b"long-bsd-object-name.o"
    bsd = member(f"#1/{len(name)}", name + payload)
    gnu = member("//", b"long-gnu-object-name.o/\n") + member("/0", payload)
    assert CHECKS.validate_archive(b"!<arch>\n" + bsd + gnu) == 2


@pytest.mark.parametrize("payload", [
    b"!<arch>\n", b"!<arch>\nshort", b"!<arch>\n" + member("empty.o/", b"bad"),
    b"!<arch>\n" + member("/0", macho(file_type=1)),
])
def test_archive_rejects_missing_or_unverifiable_members(payload):
    with pytest.raises(ValueError):
        CHECKS.validate_archive(payload)


def test_actual_zip_notice_members_match_pinned_text_and_provenance():
    with zipfile.ZipFile(zip_payloads(notices())) as archive:
        assert CHECKS.notice_payloads(archive) == notices()


@pytest.mark.parametrize("missing", sorted(CHECKS.REQUIRED_NOTICES))
def test_actual_zip_missing_notice_is_rejected(missing):
    payloads = notices()
    del payloads[missing]
    with zipfile.ZipFile(zip_payloads(payloads)) as archive:
        with pytest.raises(ValueError, match="Missing bundled notice"):
            CHECKS.notice_payloads(archive)


def test_actual_zip_changed_upstream_notice_is_rejected():
    payloads = notices()
    payloads["diskann-0.60.0/NOTICE.txt"] = b"MIT metadata without copyright text"
    with zipfile.ZipFile(zip_payloads(payloads)) as archive:
        with pytest.raises(ValueError, match="differs from pinned"):
            CHECKS.notice_payloads(archive)


@pytest.mark.parametrize("name,payload", [("../outside", b"bad"), ("huge.txt", b"x" * (1024 * 1024 + 1))])
def test_actual_zip_notice_paths_and_expanded_sizes_are_bounded(name, payload):
    payloads = notices()
    payloads[name] = payload
    with zipfile.ZipFile(zip_payloads(payloads)) as archive:
        with pytest.raises(ValueError):
            CHECKS.notice_payloads(archive)


def test_actual_wheel_binary_floor_is_checked_not_only_filename(tmp_path):
    wheel = tmp_path / "vectorlite_py-0.0.0-py3-none-macosx_11_0_arm64.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, payload in notices().items():
            archive.writestr(CHECKS.NOTICE_PREFIX + name, payload)
        archive.writestr("vectorlite_py/vectorlite.dylib", macho(27))
    with pytest.raises(ValueError, match="exceeds 11.0"):
        CHECKS.validate_wheel(wheel)


def test_native_overlay_precedes_project_and_tracks_cache_abi():
    source = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    overlay = (ROOT / "cmake/triplets/arm64-osx.cmake").read_text(encoding="utf-8")
    assert source.index('list(APPEND VCPKG_OVERLAY_TRIPLETS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/triplets")') < source.index("project(vectorlite")
    managed_append = 'list(APPEND VCPKG_OVERLAY_TRIPLETS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/triplets")'
    assert source.index("$ENV{VCPKG_OVERLAY_TRIPLETS}") < source.index(managed_append)
    assert source.index("list(REMOVE_ITEM VCPKG_OVERLAY_TRIPLETS") < source.index(managed_append)
    assert 'set(VCPKG_OSX_DEPLOYMENT_TARGET "11.0")' in overlay
    assert "CMAKE_OSX_DEPLOYMENT_TARGET VERSION_LESS" in source
    native = (ROOT / "vectorlite/CMakeLists.txt").read_text(encoding="utf-8")
    assert "check_macos_artifact.py" in native
    assert "MACOSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}" in native
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert workflow.count("'cmake/triplets/*.cmake'") == 2
    assert "check_macos_artifact.py wheelhouse/*.whl" in workflow
    assert "check_macos_artifact.py build/release/vectorlite/vectorlite.dylib" in workflow


def test_sdist_explicitly_includes_new_build_and_notice_inputs():
    configuration = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    includes = configuration["tool"]["scikit-build"]["sdist"]["include"]
    assert {
        "cmake/triplets/*.cmake", "scripts/check_macos_artifact.py",
        "scripts/check_generated_bindings.py", "scripts/collect_runtime_licenses.py",
        "scripts/run_batch_native_test.py",
        "scripts/run_batch_tokio_host.py", "third_party/**",
        "bindings/nodejs/packages/*/LICENSE",
        "bindings/nodejs/packages/*/LICENSE-MIT",
        "bindings/nodejs/packages/*/LICENSE-APACHE",
        "vectorlite/src/**/*.rs", "vectorlite/include/*.h", "vectorlite/tests/*.py",
        "vectorlite/tests/*.c", "vectorlite/tests/batch_tokio_host/Cargo.toml",
        "vectorlite/tests/batch_tokio_host/Cargo.lock", "vectorlite/tests/batch_tokio_host/src/*.rs",
        "doc/diskann.md", "benchmark/diskann_benchmark.py", "benchmark/test_diskann_benchmark_utils.py",
        "benchmark/diskann_batch_benchmark.c", "benchmark/diskann_batch_benchmark.py",
    } <= set(includes)
    excludes = configuration["tool"]["scikit-build"]["sdist"]["exclude"]
    assert {"build/**", "target/**", ".cache/**"} <= set(excludes)
    assert configuration["tool"]["cibuildwheel"]["macos"]["environment"]["MACOSX_DEPLOYMENT_TARGET"] == "11.0"
    assert configuration["project"]["license"] == "MIT OR Apache-2.0"
    assert configuration["project"]["license-files"] == ["LICENSE", "LICENSE-MIT", "LICENSE-APACHE"]
    assert not any(classifier.startswith("License ::") for classifier in configuration["project"]["classifiers"])


def test_upstream_provenance_and_own_npm_license_remain_distinct():
    provenance = json.loads((ROOT / "third_party/diskann-0.60.0/PROVENANCE.json").read_text())
    assert provenance["revision"] == CHECKS.DISKANN_REVISION
    assert provenance["version"] == "0.60.0"
    assert provenance["license"] == "MIT"
    assert provenance["source_git_blobs"] == CHECKS.UPSTREAM_BLOBS
    for name, expected in provenance["source_git_blobs"].items():
        payload = (ROOT / "third_party/diskann-0.60.0" / name).read_bytes()
        assert hashlib.sha1(f"blob {len(payload)}\0".encode("ascii") + payload).hexdigest() == expected
    assert set(provenance["crates"]) == {
        "diskann", "diskann-providers", "diskann-quantization",
        "diskann-utils", "diskann-vector", "diskann-wide",
    }
    assert "No algorithm/provider source vendoring" in provenance["distribution"]
    assert "local_patch" not in provenance
    cargo = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    assert "patch" not in cargo
    assert cargo["package"]["license"] == "MIT OR Apache-2.0"
    sqlite_sys = tomllib.loads((ROOT / "vectorlite/vectorlite-sqlite-sys/Cargo.toml").read_text(encoding="utf-8"))
    assert sqlite_sys["package"]["license"] == "MIT OR Apache-2.0"
    lock = tomllib.loads((ROOT / "Cargo.lock").read_text(encoding="utf-8"))
    diskann_lock = {package["name"]: package for package in lock["package"] if package["name"].startswith("diskann")}
    assert set(diskann_lock) == set(provenance["crates"])
    for package in diskann_lock.values():
        assert package["source"] == "registry+https://github.com/rust-lang/crates.io-index"
        assert package["checksum"]
        if package["name"] == "diskann":
            assert package["checksum"] == provenance["upstream_core_archive_sha256"]
    assert not (ROOT / "third_party/diskann-0.60.0/vendor").exists()
    for package in ("vectorlite", "vectorlite-linux-x64", "vectorlite-linux-arm64", "vectorlite-win32-x64", "vectorlite-darwin-arm64"):
        directory = ROOT / "bindings/nodejs/packages" / package
        manifest = json.loads((directory / "package.json").read_text())
        assert manifest["license"] == "(MIT OR Apache-2.0)"
        assert manifest["repository"] == {
            "type": "git",
            "url": "https://github.com/1yefuwang1/vectorlite",
        }
        assert {"src", "LICENSE", "LICENSE-MIT", "LICENSE-APACHE"} <= set(manifest["files"])
        for name in ("LICENSE", "LICENSE-MIT", "LICENSE-APACHE"):
            assert (directory / name).read_bytes() == (ROOT / name).read_bytes()
    manifest = json.loads((ROOT / "bindings/nodejs/packages/vectorlite/package.json").read_text())
    assert "notices.test.js" in manifest["scripts"]["test"]
    assert "test:node-sqlite" in manifest["scripts"]
    assert manifest["engines"]["node"] == ">=24.0.0"
    assert "better-sqlite3" not in manifest.get("devDependencies", {})
    smoke = (ROOT / "bindings/nodejs/packages/vectorlite/test/node_sqlite.test.js").read_text()
    assert "require('node:sqlite')" in smoke
    assert "new DatabaseSync" in smoke
    assert "hnsw(max_elements=8)" in smoke
    assert "diskann()" in smoke
    assert "late entry smoke" in smoke
    assert "assert.throws" in smoke


def test_runtime_inventory_is_registry_only_and_retains_every_exact_notice():
    bundle = ROOT / "third_party/rust-runtime"
    manifest = json.loads((bundle / "MANIFEST.json").read_text())
    spec = importlib.util.spec_from_file_location("license_collector", ROOT / "scripts/collect_runtime_licenses.py")
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    assert manifest["cargo_lock_sha256"] == collector.cargo_lock_inventory_sha256(ROOT / "Cargo.lock")
    assert CHECKS.cargo_lock_inventory_sha256(ROOT / "Cargo.lock") == manifest["cargo_lock_sha256"]
    assert manifest["unresolved_notice_gaps"] == []
    assert set(manifest["target_triples"]) == {
        "x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu",
        "x86_64-pc-windows-msvc", "aarch64-apple-darwin",
    }
    packages = {package["name"]: package for package in manifest["packages"]}
    assert len(packages) == 65
    assert len(manifest["excluded_packages"]) == 17
    lock = tomllib.loads((ROOT / "Cargo.lock").read_text(encoding="utf-8"))
    checksums = {(package["name"], package["version"]): package.get("checksum") for package in lock["package"]}
    diskann_crates = {name for name in packages if name.startswith("diskann")}
    assert diskann_crates == {
        "diskann", "diskann-providers", "diskann-quantization",
        "diskann-utils", "diskann-vector", "diskann-wide",
    }
    for package in manifest["packages"]:
        assert package["registry_source"] is not None
        assert package["registry_source"].startswith("registry+https://github.com/rust-lang/crates.io-index")
        assert "local_patch" not in package
        key = (package["name"], package["version"])
        assert package["registry_archive_sha256"] == checksums[key]
        assert package["vcs"] is not None
        assert package["files"]
        for file in package["files"]:
            assert file["path"].startswith("crates/")
            assert not file["path"].endswith((".rs", ".c", ".h"))
    for name in diskann_crates:
        package = packages[name]
        assert package["version"] == "0.60.0"
        assert package["registry_archive_sha256"]
        assert package["vcs"]["git"]["sha1"] == "97a828a500848018d8be28c3ea6d5a585b07362f"
        assert {"LICENSE.txt", "NOTICE.txt", "SOURCE_NOTICES.txt"} <= {
            file["path"].rsplit("/", 1)[-1] for file in package["files"]
        }
    assert "cc" not in packages and "bytemuck_derive" not in packages
    assert "proc-macro2" not in packages and "syn" not in packages
    assert "rayon" in packages
    assert packages["zerocopy"]["declared_spdx"] == "BSD-2-Clause OR Apache-2.0 OR MIT"
    assert packages["rustix"]["declared_spdx"] == "Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT"
    assert packages["memchr"]["declared_spdx"] == "Unlicense OR MIT"
    assert packages["windows-sys"]["targets"] == ["x86_64-pc-windows-msvc"]
    assert packages["linux-raw-sys"]["targets"] == [
        "aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu",
    ]
    assert packages["libm"]["declared_spdx"] == "MIT"
    libm_notice = (bundle / "crates/libm-0.2.16/SOURCE_NOTICES.txt").read_text()
    assert "Sun Microsystems" in libm_notice
    assert "David Schultz" in libm_notice
    assert "Alexei Sibidanov" in libm_notice
    provenance = json.loads((ROOT / "third_party/diskann-0.60.0/PROVENANCE.json").read_text())
    assert set(provenance["crates"]) == diskann_crates
    assert "No algorithm/provider source vendoring" in provenance["distribution"]
    assert "local_patch" not in provenance
    cargo = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    assert "patch" not in cargo
    assert not (ROOT / "third_party/diskann-0.60.0/vendor").exists()
    bundled = [path for path in bundle.rglob("*") if path.is_file()]
    assert all(path.suffix not in {".rs", ".c", ".h"} for path in bundled)
    payloads = notices()
    for package in packages.values():
        assert package["files"]
        for file in package["files"]:
            payload = payloads[f"rust-runtime/{file['path']}"]
            assert hashlib.sha256(payload).hexdigest() == file["sha256"]
            assert len(payload) <= 1024 * 1024


@pytest.mark.parametrize("failure", ["missing", "changed", "manifest"])
def test_runtime_notice_payload_guards_missing_or_changed_crate_text(failure):
    payloads = notices()
    name = "rust-runtime/crates/libm-0.2.16/SOURCE_NOTICES.txt"
    if failure == "missing":
        del payloads[name]
    elif failure == "changed":
        payloads[name] = b"Missing upstream copyright notices"
    else:
        manifest = json.loads(payloads["rust-runtime/MANIFEST.json"])
        manifest["packages"][0]["declared_spdx"] = "MIT"
        payloads["rust-runtime/MANIFEST.json"] = json.dumps(manifest).encode()
    with zipfile.ZipFile(zip_payloads(payloads)) as archive:
        with pytest.raises(ValueError, match="runtime"):
            CHECKS.notice_payloads(archive)


def workspace_lock_starting_versions():
    base = LOCK.checkout_base_version(ROOT)
    return [
        None,
        "0.4.0",
        "1.0.0",
        f"{base}-nightly.20261231",
        f"{base}-nightly.20261231.1",
    ]


@pytest.mark.parametrize("starting_workspace_version", workspace_lock_starting_versions())
@pytest.mark.parametrize("newline", ["lf", "crlf"])
def test_runtime_inventory_digest_ignores_workspace_versions_but_not_external_crates(
    tmp_path, starting_workspace_version, newline
):
    spec = importlib.util.spec_from_file_location("license_collector", ROOT / "scripts/collect_runtime_licenses.py")
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    original = (ROOT / "Cargo.lock").read_bytes()
    digest = collector.cargo_lock_inventory_sha256(ROOT / "Cargo.lock")
    current = original
    if starting_workspace_version is not None:
        current = original
        for name in LOCK.WORKSPACE_PACKAGES:
            current = LOCK.rewrite_lock_package_version(current, name, starting_workspace_version)
    if newline == "crlf":
        current = LOCK.to_crlf(current)
        original_for_digest = tmp_path / "Cargo.lock.current"
        original_for_digest.write_bytes(current)
        assert collector.cargo_lock_inventory_sha256(original_for_digest) == digest
    probe = LOCK.distinct_version(set(LOCK.lock_package_versions(current).values()))
    stamped = LOCK.rewrite_workspace_versions(current, probe)
    assert stamped != current
    stamped_path = tmp_path / "Cargo.lock"
    stamped_path.write_bytes(stamped)
    assert hashlib.sha256(stamped).hexdigest() != hashlib.sha256(current).hexdigest()
    assert collector.cargo_lock_inventory_sha256(stamped_path) == digest
    external = LOCK.rewrite_external_package_version(current)
    assert external != current
    external_path = tmp_path / "Cargo.lock.external"
    external_path.write_bytes(external)
    assert collector.cargo_lock_inventory_sha256(external_path) != digest
    crlf_path = tmp_path / "Cargo.lock.crlf"
    crlf_path.write_bytes(LOCK.to_crlf(stamped))
    assert collector.cargo_lock_inventory_sha256(crlf_path) == digest


def test_runtime_collector_excludes_build_dev_and_proc_macro_subtrees():
    spec = importlib.util.spec_from_file_location("license_collector", ROOT / "scripts/collect_runtime_licenses.py")
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    names = ["vectorlite", "runtime", "build", "dev", "macro", "macro-helper"]
    packages = [{"id": name, "name": name, "source": None if name == "vectorlite" else "registry", "targets": [{"kind": ["proc-macro" if name == "macro" else "lib"]}]} for name in names]
    def dependency(name, kind=None):
        return {"pkg": name, "dep_kinds": [{"kind": kind}]}
    nodes = [{"id": name, "deps": [], "features": []} for name in names]
    nodes[0]["deps"] = [dependency("runtime"), dependency("build", "build"), dependency("dev", "dev"), dependency("macro")]
    nodes[4]["deps"] = [dependency("macro-helper")]
    selected, _ = collector.selected({"packages": packages, "resolve": {"nodes": nodes}})
    assert set(selected) == {"runtime"}


def test_ci_bounded_diskann_reports_use_installed_wheel_not_source_library():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text()
    assert "Run streamed DiskANN production and storage smoke reports" in workflow
    assert "Path(vectorlite_py.vectorlite_path()).with_suffix(suffix).resolve()" in workflow
    assert "--count 128 --dim 16 --metric l2" in workflow
    assert "--count 2048 --dim 128 --metric l2" in workflow
    assert "--fixture storage-linear" in workflow
    assert "benchmark/diskann-production-smoke.json" in workflow
    assert "benchmark/diskann-storage-smoke.json" in workflow
