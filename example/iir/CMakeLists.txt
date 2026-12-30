foreach(name IN ITEMS cpu varlen gpu)
    add_executable(iir_example_${name} ${name}.cpp)
    target_link_libraries(iir_example_${name} PRIVATE vdsp::vdsp)
endforeach()
