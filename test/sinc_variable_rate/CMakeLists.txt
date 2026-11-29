add_executable(sinc_variable_rate_test test.cpp)
target_link_libraries(sinc_variable_rate_test PRIVATE vdsp::vdsp)
if(NOT MSVC)
    target_compile_options(sinc_variable_rate_test PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

add_test(NAME sinc_variable_rate_test COMMAND sinc_variable_rate_test)
add_test(NAME sinc_variable_rate_gpu_test COMMAND sinc_variable_rate_test --gpu)
set_tests_properties(sinc_variable_rate_gpu_test PROPERTIES SKIP_RETURN_CODE 77)
