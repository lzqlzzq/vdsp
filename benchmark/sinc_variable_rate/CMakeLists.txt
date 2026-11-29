add_executable(sinc_variable_rate_bench bench.cpp)
target_link_libraries(sinc_variable_rate_bench PRIVATE vdsp::vdsp)
