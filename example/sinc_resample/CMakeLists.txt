foreach(name IN ITEMS cpu varlen)
    add_executable(sinc_resample_example_${name} ${name}.cpp)
    target_link_libraries(sinc_resample_example_${name} PRIVATE vdsp::vdsp)
endforeach()
