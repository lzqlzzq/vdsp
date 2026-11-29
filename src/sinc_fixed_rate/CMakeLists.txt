vdsp_add_operator(sinc_fixed_rate)
vdsp_add_variant(sinc_fixed_rate single CPU_TYPES float32 float64 GPU_TYPES float32
    PARAMS varlen=false)
vdsp_add_variant(sinc_fixed_rate varlen CPU_TYPES float32 float64 GPU_TYPES float32
    PARAMS varlen=true)
