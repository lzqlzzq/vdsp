include("${CMAKE_CURRENT_LIST_DIR}/VdspPipelines.cmake")
# Library-wide compilation/runtime policy. Operators declare only their supported variants.
target_compile_definitions(vdsp PRIVATE VDSP_USE_JIT=$<STREQUAL:${VDSP_COMPILATION},JIT>)
target_include_directories(vdsp PRIVATE "${PROJECT_SOURCE_DIR}/src")
if(VDSP_COMPILATION STREQUAL "JIT")
    target_link_libraries(vdsp PRIVATE Halide::Halide)
    target_include_directories(vdsp SYSTEM PRIVATE
        $<TARGET_PROPERTY:Halide::Halide,INTERFACE_INCLUDE_DIRECTORIES>)
else()
    target_sources(vdsp PRIVATE cmake/VdspFeatureProbe.cpp)
    add_halide_runtime(vdsp_runtime TARGETS ${VDSP_AOT_TARGETS}
        OUTPUT_DIR "${PROJECT_BINARY_DIR}/runtime"
        PARAMS runtime_prefixes.export=vdsp_rt_ runtime_prefixes.internal=vdsp_rt_internal_)
endif()

function(vdsp_add_operator name)
    target_sources(vdsp PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/${name}.cpp")
    vdsp_add_pipeline(vdsp NAME ${name} SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/kernel.cpp")
    if(VDSP_COMPILATION STREQUAL "AOT")
        target_include_directories(${name}_generator PRIVATE "${PROJECT_SOURCE_DIR}/src")
        target_include_directories(${name}_generator SYSTEM PRIVATE
            $<TARGET_PROPERTY:Halide::Halide,INTERFACE_INCLUDE_DIRECTORIES>)
    endif()
endfunction()

function(vdsp_add_variant name variant)
    vdsp_add_pipeline_variant(vdsp ${name} ${variant} ${ARGN})
endfunction()
