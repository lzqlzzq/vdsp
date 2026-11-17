vdsp_add_operator(biquad)
vdsp_add_variant(biquad direct CPU_TYPES float32 float64 GPU_TYPES float32
    PARAMS varlen=false gather=false)
vdsp_add_variant(biquad gather CPU_TYPES float32 float64 GPU_TYPES float32
    PARAMS varlen=false gather=true)
vdsp_add_variant(biquad varlen CPU_TYPES float32 float64 GPU_TYPES float32
    PARAMS varlen=true gather=true)
