# Repository-owned overlay of the vcpkg community Release-only Linux aarch64
# triplet. The unchanged triplet name preserves Cargo's target-aware discovery
# and CI's existing VCPKG_TARGET_TRIPLET selection. Official platforms are
# unchanged.
set(VCPKG_TARGET_ARCHITECTURE arm64)
set(VCPKG_CRT_LINKAGE dynamic)
set(VCPKG_LIBRARY_LINKAGE static)
set(VCPKG_CMAKE_SYSTEM_NAME Linux)
# Only the Release half of every native dependency is ever linked: the extension
# is built --release and the C++ tests link the static Release libraries. vcpkg
# otherwise builds each port twice (dbg + rel), which doubles both the cold port
# build and every rebuild after a cache miss.
set(VCPKG_BUILD_TYPE release)
