# Keep the native dependency ABI independent of the build host's macOS version.
# The unchanged triplet name also preserves Cargo's target-aware discovery.
set(VCPKG_TARGET_ARCHITECTURE arm64)
set(VCPKG_CRT_LINKAGE dynamic)
set(VCPKG_LIBRARY_LINKAGE static)
set(VCPKG_CMAKE_SYSTEM_NAME Darwin)
set(VCPKG_OSX_ARCHITECTURES arm64)
set(VCPKG_OSX_DEPLOYMENT_TARGET "11.0")
# Only the Release half of every native dependency is ever linked: the extension
# is built --release and the C++ tests link the static Release libraries. vcpkg
# otherwise builds each port twice (dbg + rel), which doubles both the cold port
# build and every rebuild after a cache miss.
set(VCPKG_BUILD_TYPE release)
