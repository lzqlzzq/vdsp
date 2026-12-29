# Custom Halide pipelines

Use [direct operators](README.md) for separate DSP calls. To fuse operations,
declare a Halide Generator. Build it with [VdspPipelines.cmake](../cmake/VdspPipelines.cmake).
Call the generated selector through [vdsp::invoke](../include/vdsp/invoke.hpp).
The [example](../example/pipeline/) windows a signal, applies gain and computes
`z / (1 + abs(z))` in one scheduled function.

## Build the example

Enable `VDSP_BUILD_EXAMPLES`. Build `pipeline_example_fused`. Run
`example/pipeline/pipeline_example_fused` under the build directory. The
program compares the result with independent double arithmetic.
The [test](../test/pipeline/pipeline_test.cpp) also checks error recovery,
alias rejection, dirty flags and GPU residency.

## Build an external target

Install the AOT package. Make the matching Halide compiler package available
to CMake. Copy [generator.cpp](../example/pipeline/generator.cpp) and
[fused.cpp](../example/pipeline/fused.cpp) to the client source directory.

```cmake
cmake_minimum_required(VERSION 3.28)
project(external LANGUAGES CXX C)
find_package(vdsp CONFIG REQUIRED)
find_package(Halide CONFIG REQUIRED)
include("${vdsp_DIR}/VdspPipelines.cmake")
add_executable(client fused.cpp)
vdsp_add_pipeline(client NAME fused SOURCES generator.cpp)
vdsp_add_pipeline_variant(client fused clip CPU_TYPES float32 float64 GPU_TYPES float32)
```

Supply an existing target. Give each pipeline a unique name. The first source
must register the Generator. The default registry name is `vdsp_<name>`.
Use `GENERATOR <registry_name>` to override it. Each variant specifies
`CPU_TYPES`, optional `GPU_TYPES` and optional `PARAMS key=value ...`.
The Generator must accept the `sample_type` parameter. Use the same input
order and scalar types for each sample type of a variant.

- AOT is the default. Each kernel imports the prefixed runtime. The generated
  `<name>_kernels.hpp` supplies both a typed selector and a selector that
  takes `(Backend, halide_type_t)`.
- Set `VDSP_COMPILATION=JIT` to compile the registered Generator on first use.
  The wrapper exports a registration anchor. Each typed selector caches its
  callable per backend. An external JIT client linked to the installed AOT
  library supports CPU only because the two runtimes own distinct device
  interfaces. Use a JIT build of the whole project for GPU JIT pipelines.

## Invoke a pipeline

Pass the backend, typed selector, destination, first input and remaining
Generator arguments in declaration order. For the example, use
`vdsp::invoke(vdsp::Backend::Cpu, vdsp::generated::fused_clip<float>, y, x, window, 2.0f)`.
The selector binds the kernel to the validated backend. The function appends
the output descriptor and returns the destination by reference.

Use one preallocated output and one or more disjoint input buffers. Inputs
can share storage with each other. Use a `vdsp::Buffer<T>` for each buffer
argument. Match the declared scalar types exactly. Follow the
[residency rules](runtime.md) for every signal and destination. A GPU call
retains descriptors and error contexts through synchronization. A successful
call marks the output range current on the selected backend.

## Compiler-only building blocks

Include the headers below only in compiler targets. The umbrella header
`<vdsp/vdsp.hpp>` contains the runtime API.

| Header | Functions in `vdsp::halide` |
|---|---|
| [ir.hpp](../include/vdsp/halide/ir.hpp) | `mul_high_u32`, `fast_div_u32`, `periodic_remainder`, `schedule_1d` |
| [fir.hpp](../include/vdsp/halide/fir.hpp) | `fir::pipeline` binds the coefficient table and per-wave plan to a scheduled Func. |
| [biquad.hpp](../include/vdsp/halide/biquad.hpp) | `biquad::buildAlgorithm` constructs the scan and recurrence. `biquad::buildPipeline` applies the target schedule. |
| [interp.hpp](../include/vdsp/halide/interp.hpp) | `interp::buildAlgorithm` accepts `PipelineInputs`. `interp::buildPipeline` constrains buffers and schedules the result. |

These low-level builders require the same validated metadata as their
Generators. Keep positive divisors and the matching multiplier and shift.
Use the bounded remainder only for a positive period and a distance less
than the period plus 8192. Preserve per-sequence boundaries and state resets.
