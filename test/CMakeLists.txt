find_program(VDSP_UV uv)

function(vdsp_add_parity_test op)
    add_executable(${op}_parity_runner parity.cpp)
    target_link_libraries(${op}_parity_runner PRIVATE vdsp::vdsp)
    if(NOT MSVC)
        target_compile_options(${op}_parity_runner PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    if(VDSP_UV)
        add_test(NAME ${op}_parity_test
            COMMAND ${VDSP_UV} run --python 3.12 ${CMAKE_CURRENT_SOURCE_DIR}/parity.py
                    --runner $<TARGET_FILE:${op}_parity_runner>)
        add_test(NAME ${op}_parity_gpu_test
            COMMAND ${VDSP_UV} run --python 3.12 ${CMAKE_CURRENT_SOURCE_DIR}/parity.py
                    --runner $<TARGET_FILE:${op}_parity_runner> --gpu)
        set_tests_properties(${op}_parity_test PROPERTIES LABELS "cpu;${op}")
        set_tests_properties(${op}_parity_gpu_test PROPERTIES LABELS "gpu;${op}" SKIP_RETURN_CODE 77)
    endif()
endfunction()

add_subdirectory(buffer)
add_subdirectory(biquad)
add_subdirectory(iir)
add_subdirectory(interp)
add_subdirectory(runtime)
add_subdirectory(fir)
add_subdirectory(pipeline)
