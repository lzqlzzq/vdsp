foreach(name IN ITEMS cpu varlen gpu)
    add_executable(biquad_example_${name} ${name}.cpp)
    target_link_libraries(biquad_example_${name} PRIVATE vdsp::vdsp)
endforeach()
