add_executable(iir_bench bench.cpp)
target_link_libraries(iir_bench PRIVATE vdsp::vdsp)
