add_executable(pipeline_test pipeline_test.cpp)
vdsp_add_pipeline(pipeline_test NAME checked GENERATOR vdsp_fused
    SOURCES ../../example/pipeline/generator.cpp)
vdsp_add_pipeline_variant(pipeline_test checked clip CPU_TYPES float32 float64 GPU_TYPES float32)
add_test(NAME pipeline_test COMMAND pipeline_test)
add_test(NAME pipeline_gpu_test COMMAND pipeline_test --gpu)
set_tests_properties(pipeline_test PROPERTIES LABELS "cpu;pipeline")
set_tests_properties(pipeline_gpu_test PROPERTIES LABELS "gpu;pipeline" SKIP_RETURN_CODE 77)
