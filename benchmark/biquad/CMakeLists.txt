add_executable(biquad_bench bench.cpp)
target_link_libraries(biquad_bench PRIVATE vdsp::vdsp)
add_executable(biquad_stages stages.cpp
    $<$<STREQUAL:${VDSP_COMPILATION},AOT>:${PROJECT_SOURCE_DIR}/src/ops/biquad/kernel.cpp>)
target_link_libraries(biquad_stages PRIVATE vdsp::vdsp Halide::Halide)
target_include_directories(biquad_stages PRIVATE ${PROJECT_SOURCE_DIR}/src)
target_include_directories(biquad_stages SYSTEM PRIVATE
    $<TARGET_PROPERTY:Halide::Halide,INTERFACE_INCLUDE_DIRECTORIES>)
