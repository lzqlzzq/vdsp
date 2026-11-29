add_executable(sinc_fixed_rate_bench bench.cpp)
target_link_libraries(sinc_fixed_rate_bench PRIVATE vdsp::vdsp)
