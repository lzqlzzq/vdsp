add_executable(sinc_variable_rate_farrow farrow.cpp)
target_include_directories(sinc_variable_rate_farrow PRIVATE ${PROJECT_SOURCE_DIR}/src)

add_executable(sinc_variable_rate_profile profile.cpp)
target_link_libraries(sinc_variable_rate_profile PRIVATE vdsp::vdsp)

if(APPLE)
    add_executable(sinc_variable_rate_gpu_overhead gpu_overhead.cpp)
    target_link_libraries(sinc_variable_rate_gpu_overhead PRIVATE vdsp::vdsp Halide::Halide)
    target_include_directories(sinc_variable_rate_gpu_overhead PRIVATE ${PROJECT_SOURCE_DIR}/src)

    add_executable(sinc_variable_rate_cmd_timing cmd_timing.cpp)
    target_link_libraries(sinc_variable_rate_cmd_timing PRIVATE vdsp::vdsp "-framework Foundation" "-lobjc")
endif()
