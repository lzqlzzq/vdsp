vdsp_add_operator(sinc_resample)
foreach(mode IN ITEMS table farrow)
    vdsp_add_variant(sinc_resample ${mode} CPU_TYPES float32 float64 GPU_TYPES float32
        PARAMS mode=${mode} varlen=false)
    vdsp_add_variant(sinc_resample ${mode}_varlen CPU_TYPES float32 float64 GPU_TYPES float32
        PARAMS mode=${mode} varlen=true)
endforeach()
