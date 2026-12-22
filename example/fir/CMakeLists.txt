foreach(name IN ITEMS cpu varlen gpu)
    add_executable(fir_example_${name} ${name}.cpp)
    target_link_libraries(fir_example_${name} PRIVATE vdsp::vdsp)
endforeach()
