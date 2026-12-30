cmake_minimum_required(VERSION 3.28)
project(VDSP VERSION 0.1.0 LANGUAGES CXX C)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED YES)
set(CMAKE_CXX_EXTENSIONS NO)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(VDSP_COMPILATION AOT CACHE STRING "Kernel compilation mode: AOT or JIT")
set_property(CACHE VDSP_COMPILATION PROPERTY STRINGS AOT JIT)
if(NOT VDSP_COMPILATION MATCHES "^(AOT|JIT)$")
    message(FATAL_ERROR "VDSP_COMPILATION must be AOT or JIT")
endif()
if(APPLE)
    set(default_gpu metal)
else()
    set(default_gpu cuda)
endif()
set(VDSP_GPU_BACKENDS "${default_gpu}" CACHE STRING "GPU backends to include: metal;cuda;opencl (empty for CPU only)")
set(VDSP_AOT_TARGETS cmake CACHE STRING "Halide CPU targets, baseline last; no GPU features")
set(VDSP_CUDA_CAPABILITY 70 CACHE STRING "CUDA compute capability baseline")
option(VDSP_BUILD_BENCHMARKS "Build performance benchmarks" OFF)
option(VDSP_BUILD_EXPERIMENTS "Build numerical/GPU experiments" OFF)
option(VDSP_BUILD_EXAMPLES "Build examples" OFF)
include(CTest)

option(WITH_SERIALIZATION "Build Halide serialization support" OFF)
option(WITH_PYTHON_BINDINGS "Build Halide Python bindings" OFF)
set(Halide_WASM_BACKEND OFF CACHE STRING "Halide WebAssembly testing backend")
block(SCOPE_FOR VARIABLES)
    if(NOT WIN32)
        # Halide compiles embedded runtime bitcode with a custom Clang command
        # that uses the C launcher but ignores normal target compile options.
        set(Halide_CCACHE_BUILD OFF CACHE BOOL "Build Halide with ccache")
        set(runtime_launcher "${CMAKE_CURRENT_BINARY_DIR}/cmake/halide_runtime_prefix_map.sh")
        configure_file(cmake/halide_runtime_prefix_map.sh "${runtime_launcher}" COPYONLY
            FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
        list(PREPEND CMAKE_C_COMPILER_LAUNCHER
            "${runtime_launcher}" "-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=."
            "-ffile-prefix-map=${CMAKE_CURRENT_BINARY_DIR}=.")
    endif()
    add_subdirectory(3rdparty/Halide EXCLUDE_FROM_ALL)
endblock()

add_library(vdsp SHARED src/core/runtime/runtime.cpp src/core/runtime/pipeline.cpp)
add_library(vdsp::vdsp ALIAS vdsp)
target_compile_features(vdsp PUBLIC cxx_std_20)
target_include_directories(vdsp PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
target_include_directories(vdsp SYSTEM PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/Halide/src/runtime>)
foreach(backend IN ITEMS metal cuda opencl)
    string(TOUPPER "${backend}" upper)
    if(backend IN_LIST VDSP_GPU_BACKENDS)
        target_compile_definitions(vdsp PRIVATE VDSP_WITH_${upper}=1)
    else()
        target_compile_definitions(vdsp PRIVATE VDSP_WITH_${upper}=0)
    endif()
endforeach()
foreach(backend IN LISTS VDSP_GPU_BACKENDS)
    if(NOT backend MATCHES "^(metal|cuda|opencl)$")
        message(FATAL_ERROR "Unknown GPU backend: ${backend}")
    endif()
    if(backend STREQUAL "metal" AND NOT APPLE)
        message(FATAL_ERROR "Metal requires an Apple target platform")
    endif()
endforeach()
if(NOT MSVC)
    target_compile_options(vdsp PRIVATE -Wall -Wextra -Wpedantic
        "-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=."
        "-ffile-prefix-map=${CMAKE_CURRENT_BINARY_DIR}=.")
endif()
include(cmake/VdspOperators.cmake)
add_subdirectory(src/core/buffer)
add_subdirectory(src/ops/biquad)
add_subdirectory(src/ops/iir)
add_subdirectory(src/ops/interp)
add_subdirectory(src/ops/fir)

if(BUILD_TESTING)
    find_package(Threads REQUIRED)
    add_subdirectory(test)
endif()
if(VDSP_BUILD_BENCHMARKS)
    add_subdirectory(benchmark)
endif()
if(VDSP_BUILD_EXPERIMENTS)
    add_subdirectory(experiments)
endif()
if(VDSP_BUILD_EXAMPLES)
    add_subdirectory(example)
endif()

# Only the AOT runtime library is a production package. Halide/compiler and
# Generator targets remain build dependencies and are never exported here.
if(VDSP_COMPILATION STREQUAL "AOT")
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)
    install(TARGETS vdsp EXPORT vdspTargets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
    install(DIRECTORY include/vdsp DESTINATION include)
    install(FILES 3rdparty/Halide/src/runtime/HalideBuffer.h 3rdparty/Halide/src/runtime/HalideRuntime.h DESTINATION include)
    install(FILES 3rdparty/Halide/LICENSE.txt
        DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/vdsp RENAME Halide-LICENSE.txt)
    install(EXPORT vdspTargets NAMESPACE vdsp:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vdsp)
    configure_package_config_file(cmake/vdspConfig.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/vdspConfig.cmake"
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vdsp)
    write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/vdspConfigVersion.cmake"
        VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
    install(FILES cmake/VdspPipelines.cmake cmake/VdspFeatureProbe.cpp
        "${CMAKE_CURRENT_BINARY_DIR}/vdspConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/vdspConfigVersion.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/vdsp)
endif()
