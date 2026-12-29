# Custom Halide pipelines

Use [direct operators](README.md) for separate DSP calls. To fuse operations,
declare a Halide Generator. Build it with [VdspPipelines.cmake](../cmake/VdspPipelines.cmake).
Call the generated selector through [vdsp::run_pipeline](../include/vdsp/pipeline.hpp).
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
  Each typed selector caches its
  callable per backend. An external JIT client linked to the installed AOT
  library supports CPU only because the two runtimes own distinct device
  interfaces. Use a JIT build of the whole project for GPU JIT pipelines.

## Run a pipeline

Include the selector header and the opt-in runtime header. Pass the backend,
typed selector, destination, first input and remaining Generator arguments
in declaration order.

```cpp
#include "fused_kernels.hpp"
#include <vdsp/pipeline.hpp>

void process(vdsp::Buffer<float> &y, const vdsp::Buffer<float> &x,
             const vdsp::Buffer<float> &window) {
    vdsp::run_pipeline(vdsp::Backend::Cpu, vdsp::kernels::fused_clip<float>, y, x, window, 2.0f);
}
```

The selector binds the kernel to the validated backend. The function appends
the output descriptor and returns the destination by reference.

Use one preallocated output and one or more disjoint input buffers. Inputs
can share storage with each other. Use a `vdsp::Buffer<T>` for each buffer
argument. Match the declared scalar types exactly. Follow the
[residency rules](runtime.md) for every signal and destination. A GPU call
retains descriptors and error contexts through synchronization. A successful
call marks the output range current on the selected backend.

## Build boundaries

Include `<Halide.h>` in the Generator source. CMake writes the selectors and
JIT support header into the target's build directory. Executables, modules
and shared libraries compile the Generator source directly. Their JIT builds
define an anchor in a separate translation unit. For a static JIT library,
CMake combines the first source and the anchor in one archive member.
The selector calls the anchor in `vdsp::kernels::detail` so the linker retains
the Generator registration.

The umbrella header `<vdsp/vdsp.hpp>` provides direct operators without
Halide headers. The built-in algorithms and schedules in
`src/ops/<operator>/kernel.cpp` and [IR helpers](../src/core/runtime/halide_ir.hpp)
are private to the library build.
