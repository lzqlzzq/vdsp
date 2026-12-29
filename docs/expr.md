# Pipeline migration

Use [direct operators](README.md) for separate DSP calls. To fuse operations,
follow the [pipeline guide](pipelines.md). Include `<vdsp/pipeline.hpp>` and
pass a `vdsp::kernels` selector to `vdsp::run_pipeline`.
[ADR 0002](adr/0002-expression-template-pipeline-graphs.md) records the change.
