vdsp_add_operator(iir)
foreach(stage IN ITEMS sos iir1 pre pad turn crop)
    vdsp_add_variant(iir ${stage} CPU_TYPES float32 float64 GPU_TYPES float32
        PARAMS stage=${stage})
endforeach()
