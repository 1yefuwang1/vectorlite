find_package(hwy CONFIG REQUIRED)
find_path(HIGHWAY_INCLUDE_DIRS hwy/highway.h REQUIRED)

# This library is used only by native kernel tests/benchmarks. The shipped Rust
# extension compiles the same ops.cpp through vectorlite/build.rs and its C ABI shim.
add_library(ops STATIC ops.cpp)
target_link_libraries(ops PRIVATE hwy::hwy)
target_include_directories(ops PUBLIC ${HIGHWAY_INCLUDE_DIRS} ${CMAKE_CURRENT_LIST_DIR})
set_target_properties(ops PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(BUILD_TESTING)
    find_package(GTest CONFIG REQUIRED)
    include(GoogleTest)
    add_executable(ops_test ops_test.cpp)
    # GTest::gtest_main already carries GTest::gtest in its interface, so listing
    # both puts libgtest.a on the link line twice and Apple's ld warns.
    target_link_libraries(ops_test PRIVATE ops GTest::gtest_main)
    gtest_discover_tests(ops_test)
endif()

if(VECTORLITE_BUILD_BENCHMARKS)
    find_package(benchmark CONFIG REQUIRED)
    add_executable(ops_benchmark ops_benchmark.cpp)
    # benchmark::benchmark_main already carries benchmark::benchmark.
    target_link_libraries(ops_benchmark PRIVATE ops benchmark::benchmark_main)
endif()

if(MSVC)
    if(BUILD_TESTING)
        target_compile_options(ops_test PRIVATE /arch:AVX)
    endif()
    if(VECTORLITE_BUILD_BENCHMARKS)
        target_compile_options(ops_benchmark PRIVATE /arch:AVX)
    endif()
else()
    if(BUILD_TESTING)
        target_compile_options(ops_test PRIVATE -march=native)
    endif()
    if(VECTORLITE_BUILD_BENCHMARKS)
        target_compile_options(ops_benchmark PRIVATE -march=native)
    endif()
endif()
