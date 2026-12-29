add_executable(fir_bench bench.cpp)
target_link_libraries(fir_bench PRIVATE vdsp::vdsp)
add_executable(fir_stages stages.cpp ${PROJECT_SOURCE_DIR}/src/ops/fir/kernel.cpp)
target_link_libraries(fir_stages PRIVATE Halide::Halide)
target_include_directories(fir_stages PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_include_directories(fir_stages SYSTEM PRIVATE
    $<TARGET_PROPERTY:Halide::Halide,INTERFACE_INCLUDE_DIRECTORIES>)
