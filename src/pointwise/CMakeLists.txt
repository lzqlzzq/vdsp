vdsp_add_operator(pointwise)
vdsp_add_variant(pointwise unary TYPED_DISPATCH CPU_TYPES float32 float64 GPU_TYPES float32
    PARAMS binary=false)
vdsp_add_variant(pointwise binary TYPED_DISPATCH CPU_TYPES float32 float64 GPU_TYPES float32
    PARAMS binary=true)
