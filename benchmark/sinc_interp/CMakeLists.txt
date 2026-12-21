add_executable(sinc_interp_bench bench.cpp)
target_link_libraries(sinc_interp_bench PRIVATE vdsp::vdsp)

# Keep libsoxr optional and private to the benchmark.
find_path(SOXR_INCLUDE_DIR soxr.h)
find_library(SOXR_LIBRARY soxr)
if(SOXR_INCLUDE_DIR AND SOXR_LIBRARY)
    target_include_directories(sinc_interp_bench PRIVATE "${SOXR_INCLUDE_DIR}")
    target_link_libraries(sinc_interp_bench PRIVATE "${SOXR_LIBRARY}")
    target_compile_definitions(sinc_interp_bench PRIVATE VDSP_BENCH_SOXR=1)
endif()
