import os
import platform
import subprocess
import sys

vcpkg_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vcpkg")
system = platform.system().lower()
bootstrap = "bootstrap-vcpkg.bat" if system == "windows" else "bootstrap-vcpkg.sh"
bootstrap_path = os.path.join(vcpkg_dir, bootstrap)

if not os.path.isfile(bootstrap_path):
    sys.stderr.write(
        "vcpkg/ is missing or uninitialized. "
        "Run `git submodule update --init --recursive` from the repository root, "
        "then retry `python3 bootstrap_vcpkg.py`.\n"
    )
    sys.exit(1)

subprocess.run([bootstrap_path], check=True, cwd=vcpkg_dir)
