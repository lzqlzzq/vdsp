foreach(name IN ITEMS cpu varlen)
    add_executable(interp_example_${name} ${name}.cpp)
    target_link_libraries(interp_example_${name} PRIVATE vdsp::vdsp)
endforeach()
