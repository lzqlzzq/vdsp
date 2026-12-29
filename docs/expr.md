# Pipeline migration

The direct FIR, biquad and interpolation functions replace the expression
API. Use the [pipeline guide](pipelines.md) to build fused Halide functions
and invoke them on buffers. See [ADR 0002](adr/0002-expression-template-pipeline-graphs.md)
for the reason for the change.
