vdsp_add_operator(interp)
vdsp_add_variant(interp upsample CPU_TYPES float32 float64
    PARAMS mode=upsample varlen=false)
vdsp_add_variant(interp upsample_varlen CPU_TYPES float32 float64
    PARAMS mode=upsample varlen=true)
foreach(mode IN ITEMS table farrow polynomial grid decimate)
    vdsp_add_variant(interp ${mode} CPU_TYPES float32 float64 GPU_TYPES float32
        PARAMS mode=${mode} varlen=false)
    vdsp_add_variant(interp ${mode}_varlen CPU_TYPES float32 float64 GPU_TYPES float32
        PARAMS mode=${mode} varlen=true)
endforeach()
