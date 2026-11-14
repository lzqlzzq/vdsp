cmake_minimum_required(VERSION 3.28)

project(VDSP VERSION 0.0.1 LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED YES)
set(CMAKE_CXX_EXTENSIONS NO)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_C_STANDARD_REQUIRED ON)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(WITH_SERIALIZATION "Build Halide serialization support" OFF)
option(WITH_PYTHON_BINDINGS "Build Halide Python bindings" OFF)
set(Halide_WASM_BACKEND "OFF" CACHE STRING "Halide WebAssembly testing backend")

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/Halide)

file(GLOB_RECURSE vdsp_src src/*.cpp src/*.c)

add_library(vdsp ${vdsp_src})

target_include_directories(vdsp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(vdsp PUBLIC Halide::Halide)
