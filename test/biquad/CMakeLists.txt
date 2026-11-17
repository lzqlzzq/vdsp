# vdsp test suite.
#
# std::thread is used by the concurrency test; Threads::Threads is required for
# portability (e.g. -pthread on Linux, no-op on macOS/Windows).

add_executable(biquad_test test.cpp)
target_link_libraries(biquad_test PRIVATE vdsp::vdsp Threads::Threads)
if(NOT MSVC)
    target_compile_options(biquad_test PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

add_test(NAME biquad_test COMMAND biquad_test)
add_test(NAME biquad_gpu_test COMMAND biquad_test --gpu)
set_tests_properties(biquad_gpu_test PROPERTIES SKIP_RETURN_CODE 77)
