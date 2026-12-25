vdsp_add_operator(interp)
foreach(mode IN ITEMS table farrow)
    vdsp_add_variant(interp ${mode} CPU_TYPES float32 float64 GPU_TYPES float32
        PARAMS mode=${mode} varlen=false)
    vdsp_add_variant(interp ${mode}_varlen CPU_TYPES float32 float64 GPU_TYPES float32
        PARAMS mode=${mode} varlen=true)
endforeach()
