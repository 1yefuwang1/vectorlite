# The SQLite extension is implemented in Rust. CMake supplies the native
# dependencies, stages Cargo's cdylib under the public filename, and installs it
# for scikit-build-core. The only C++ implementation retained here is SIMD ops.
if(NOT VCPKG_INSTALLED_DIR OR NOT VCPKG_TARGET_TRIPLET)
    message(FATAL_ERROR "Configure with the vcpkg toolchain to build Vectorlite")
endif()

if(VCPKG_TARGET_TRIPLET MATCHES "^x64-")
    set(_rust_arch x86_64)
elseif(VCPKG_TARGET_TRIPLET MATCHES "^arm64-")
    set(_rust_arch aarch64)
elseif(VCPKG_TARGET_TRIPLET MATCHES "^x86-")
    set(_rust_arch i686)
elseif(VCPKG_TARGET_TRIPLET MATCHES "^arm-")
    set(_rust_arch armv7)
else()
    message(FATAL_ERROR "Unsupported vcpkg architecture: ${VCPKG_TARGET_TRIPLET}")
endif()

if(APPLE)
    list(LENGTH CMAKE_OSX_ARCHITECTURES _osx_arch_count)
    if(_osx_arch_count GREATER 1)
        message(FATAL_ERROR "Build separate arm64/x86_64 artifacts; universal2 is not supported")
    endif()
    set(_rust_target "${_rust_arch}-apple-darwin")
    set(_cargo_library libvectorlite.dylib)
    # vcpkg can restore archives built on a newer host. Check every object now,
    # before linking or packaging it with a lower final deployment target.
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    set(_macos_native_archives "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/lib/libhwy.a")
    set(_macos_optional_archives debug/lib/libhwy.a)
    if(BUILD_TESTING)
        list(APPEND _macos_optional_archives lib/libgtest.a debug/lib/libgtest.a)
    endif()
    foreach(_native_archive IN LISTS _macos_optional_archives)
        set(_candidate "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/${_native_archive}")
        if(EXISTS "${_candidate}")
            list(APPEND _macos_native_archives "${_candidate}")
        endif()
    endforeach()
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/scripts/check_macos_artifact.py"
                ${_macos_native_archives}
        COMMAND_ERROR_IS_FATAL ANY)
elseif(MSVC)
    set(_rust_target "${_rust_arch}-pc-windows-msvc")
    set(_cargo_library vectorlite.dll)
elseif(MINGW)
    # Contributor mapping only. Official CI/release builds use MSVC, not MinGW.
    set(_rust_target "${_rust_arch}-pc-windows-gnu")
    set(_cargo_library vectorlite.dll)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # musl remains a contributor mapping; official wheels are manylinux GNU.
    if(VCPKG_TARGET_TRIPLET MATCHES "-linux-musl")
        set(_rust_target "${_rust_arch}-unknown-linux-musl")
    else()
        set(_rust_target "${_rust_arch}-unknown-linux-gnu")
    endif()
    set(_cargo_library libvectorlite.so)
else()
    message(FATAL_ERROR "Unsupported Vectorlite platform: ${CMAKE_SYSTEM_NAME}")
endif()

set(VECTORLITE_RUST_TARGET "${_rust_target}" CACHE STRING "Cargo target triple")
if(DEFINED ENV{VECTORLITE_CARGO_TARGET_DIR} AND
   NOT "$ENV{VECTORLITE_CARGO_TARGET_DIR}" STREQUAL "")
    set(_default_cargo_target_dir "$ENV{VECTORLITE_CARGO_TARGET_DIR}")
else()
    set(_default_cargo_target_dir "${CMAKE_CURRENT_BINARY_DIR}/cargo")
endif()
set(VECTORLITE_CARGO_TARGET_DIR "${_default_cargo_target_dir}" CACHE PATH
    "Cargo output directory for this CMake build")
set(_cargo_profile "$<IF:$<CONFIG:Debug>,debug,release>")
set(_cargo_artifact
    "${VECTORLITE_CARGO_TARGET_DIR}/${VECTORLITE_RUST_TARGET}/${_cargo_profile}/${_cargo_library}")
set(VECTORLITE_EXTENSION
    "${CMAKE_CURRENT_BINARY_DIR}/vectorlite${CMAKE_SHARED_LIBRARY_SUFFIX}")
set(_cargo_manifest "${PROJECT_SOURCE_DIR}/Cargo.toml")

# Isolated wheel build directories are not part of Cargo's normal discovery.
# Always pass the exact installation chosen by this CMake toolchain.
set(_cargo_environment
    "CARGO_TARGET_DIR=${VECTORLITE_CARGO_TARGET_DIR}"
    "VECTORLITE_VCPKG_TRIPLET_DIR=${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}"
    "CC=${CMAKE_C_COMPILER}"
    "CXX=${CMAKE_CXX_COMPILER}")
if(NOT MSVC)
    list(APPEND _cargo_environment "AR=${CMAKE_AR}")
endif()
if(CMAKE_OSX_DEPLOYMENT_TARGET)
    list(APPEND _cargo_environment
         "MACOSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}")
endif()

if(SKBUILD)
    set(_deploy_default OFF)
else()
    set(_deploy_default ON)
endif()
option(VECTORLITE_DEPLOY_TO_PYTHON "Deploy the built extension into the source Python package"
       ${_deploy_default})
set(_deploy_commands)
if(VECTORLITE_DEPLOY_TO_PYTHON)
    set(_deploy_commands
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${VECTORLITE_EXTENSION}"
                "${PROJECT_SOURCE_DIR}/bindings/python/vectorlite_py/vectorlite${CMAKE_SHARED_LIBRARY_SUFFIX}")
endif()

# Cargo performs its own incremental source/header/dependency invalidation, so
# invoke it on every requested build rather than duplicating its dependency graph.
add_custom_target(vectorlite ALL
    COMMAND "${CMAKE_COMMAND}" -E env ${_cargo_environment}
            "${CARGO_EXECUTABLE}" build --locked --manifest-path "${_cargo_manifest}"
            --target "${VECTORLITE_RUST_TARGET}" $<$<NOT:$<CONFIG:Debug>>:--release>
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${_cargo_artifact}" "${VECTORLITE_EXTENSION}"
    ${_deploy_commands}
    BYPRODUCTS "${VECTORLITE_EXTENSION}"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    COMMAND_EXPAND_LISTS
    USES_TERMINAL
    VERBATIM)

install(FILES "${VECTORLITE_EXTENSION}" DESTINATION vectorlite_py)
install(FILES "${PROJECT_SOURCE_DIR}/vectorlite/include/vectorlite_batch.h"
        DESTINATION vectorlite_py/include)

# Ship component notices with the binary, not merely SPDX package metadata.
# Use native copyrights from this exact selected triplet installation.
install(FILES "${PROJECT_SOURCE_DIR}/LICENSE"
        DESTINATION vectorlite_py/licenses RENAME LICENSE.txt)
install(FILES "${PROJECT_SOURCE_DIR}/LICENSE-MIT"
        DESTINATION vectorlite_py/licenses RENAME LICENSE-MIT.txt)
install(FILES "${PROJECT_SOURCE_DIR}/LICENSE-APACHE"
        DESTINATION vectorlite_py/licenses RENAME LICENSE-APACHE.txt)
set(_diskann_notices "${PROJECT_SOURCE_DIR}/third_party/diskann-0.60.0")
install(FILES "${_diskann_notices}/LICENSE.txt"
              "${_diskann_notices}/NOTICE.txt"
              "${_diskann_notices}/PROVENANCE.json"
        DESTINATION vectorlite_py/licenses/diskann-0.60.0)
install(DIRECTORY "${PROJECT_SOURCE_DIR}/third_party/rust-runtime/"
        DESTINATION vectorlite_py/licenses/rust-runtime)
foreach(_native_component IN ITEMS hnswlib highway)
    set(_native_copyright "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/share/${_native_component}/copyright")
    if(NOT EXISTS "${_native_copyright}")
        message(FATAL_ERROR "Missing selected ${_native_component} copyright: ${_native_copyright}")
    endif()
    install(FILES "${_native_copyright}"
            DESTINATION "vectorlite_py/licenses/${_native_component}" RENAME LICENSE.txt)
endforeach()

if(BUILD_TESTING)
    add_test(NAME rust_unit_tests
        COMMAND "${CMAKE_COMMAND}" -E env ${_cargo_environment}
                "${CARGO_EXECUTABLE}" test --locked --manifest-path "${_cargo_manifest}"
                --workspace --target "${VECTORLITE_RUST_TARGET}")
    add_test(NAME sqlite_abi
        COMMAND "${CMAKE_COMMAND}" -E env ${_cargo_environment}
                "${CARGO_EXECUTABLE}" test --locked --manifest-path "${_cargo_manifest}"
                -p vectorlite-sqlite-sys --features abi-check
                --target "${VECTORLITE_RUST_TARGET}")

    # This executable is a host application: only it links SQLite. The loaded
    # extension continues routing every call through the host API table.
    find_package(unofficial-sqlite3 CONFIG REQUIRED)
    add_executable(diskann_batch_native_test tests/diskann_batch_native.c)
    target_link_libraries(diskann_batch_native_test PRIVATE unofficial::sqlite3::sqlite3)
    target_include_directories(diskann_batch_native_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    set_target_properties(diskann_batch_native_test PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED YES)
    add_dependencies(diskann_batch_native_test vectorlite)
    add_executable(diskann_batch_benchmark EXCLUDE_FROM_ALL
        "${PROJECT_SOURCE_DIR}/benchmark/diskann_batch_benchmark.c")
    target_link_libraries(diskann_batch_benchmark PRIVATE unofficial::sqlite3::sqlite3)
    target_include_directories(diskann_batch_benchmark PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    set_target_properties(diskann_batch_benchmark PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED YES)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    add_test(NAME diskann_batch_native
        COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/scripts/run_batch_native_test.py"
                --executable "$<TARGET_FILE:diskann_batch_native_test>"
                --extension "${VECTORLITE_EXTENSION}"
                --work-root "${CMAKE_CURRENT_BINARY_DIR}")

    # C3 statement-shape gates. Each host only links SQLite, loads the extension,
    # and resolves Debug-only instrumentation after sqlite3_load_extension, so
    # these targets exist only for Debug configurations; Release exports none of
    # those symbols by design. Single-config generators name the configuration in
    # CMAKE_BUILD_TYPE; multi-config generators leave it empty and select the
    # configuration at build time, so the gates must not be registered there
    # rather than guessed from an unset build type.
    if((NOT CMAKE_BUILD_TYPE OR CMAKE_BUILD_TYPE STREQUAL "Debug")
       AND NOT CMAKE_CONFIGURATION_TYPES)
        add_executable(diskann_query_counts_test tests/diskann_query_counts.c)
        target_link_libraries(diskann_query_counts_test PRIVATE unofficial::sqlite3::sqlite3)
        if(NOT WIN32)
            # The fixtures use sin()/cos(); libm is not always transitive here.
            target_link_libraries(diskann_query_counts_test PRIVATE m)
        endif()
        target_include_directories(diskann_query_counts_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
        set_target_properties(diskann_query_counts_test PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED YES)
        add_dependencies(diskann_query_counts_test vectorlite)
        add_test(NAME diskann_query_counts
            COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/scripts/run_query_counts_test.py"
                    --executable "$<TARGET_FILE:diskann_query_counts_test>"
                    --extension "${VECTORLITE_EXTENSION}"
                    --work-root "${CMAKE_CURRENT_BINARY_DIR}")

        add_executable(diskann_write_shape_counts_test tests/diskann_write_shape_counts.c)
        target_link_libraries(diskann_write_shape_counts_test PRIVATE unofficial::sqlite3::sqlite3)
        if(NOT WIN32)
            # The deterministic fixture uses sin(); the static SQLite link does not
            # pull libm transitively on every toolchain.
            target_link_libraries(diskann_write_shape_counts_test PRIVATE m)
        endif()
        target_include_directories(diskann_write_shape_counts_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
        set_target_properties(diskann_write_shape_counts_test PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED YES)
        add_dependencies(diskann_write_shape_counts_test vectorlite)
        add_test(NAME diskann_write_shape_counts
            COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/scripts/run_write_shape_counts_test.py"
                    --executable "$<TARGET_FILE:diskann_write_shape_counts_test>"
                    --extension "${VECTORLITE_EXTENSION}"
                    --work-root "${CMAKE_CURRENT_BINARY_DIR}")
    endif()
    add_test(NAME diskann_batch_tokio_host
        COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/scripts/run_batch_tokio_host.py"
                --cargo "${CARGO_EXECUTABLE}"
                --manifest "${PROJECT_SOURCE_DIR}/vectorlite/tests/batch_tokio_host/Cargo.toml"
                --target "${VECTORLITE_RUST_TARGET}"
                --target-dir "${CMAKE_CURRENT_BINARY_DIR}/batch-tokio-host"
                --sqlite-lib-dir "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/lib"
                --extension "${VECTORLITE_EXTENSION}")
    set_tests_properties(diskann_batch_tokio_host PROPERTIES TIMEOUT 120)
endif()

if(BUILD_TESTING OR VECTORLITE_BUILD_BENCHMARKS)
    add_subdirectory(ops)
endif()
