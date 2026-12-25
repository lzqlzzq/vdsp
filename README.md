# vdsp

`vdsp` is a portable C++20 DSP library built on Halide. Operators run on CPU
(`float` and `double`) and GPU (`float` on Metal, CUDA, and OpenCL), supporting
both single sequences (`vdsp::Buffer<T>`) and packed variable-length batches
(`vdsp::PackedBuffer<T>`) through composable C++20 expression templates.

Use AOT compilation for production packages and JIT compilation for development.
Both modes expose the same C++20 API and the same CMake target, `vdsp::vdsp`.
GPU builds always include CPU support. Public headers hide `<HalideBuffer.h>`
completely behind `vdsp::Buffer<T>` and `vdsp::PackedBuffer<T>`.

## Build and Test

Install CMake 3.28 or later, Ninja, a C++20 toolchain, and the LLVM development
packages required by the pinned Halide submodule. On Linux x86-64, build and
test the CPU-only Release configuration with:

```sh
git submodule update --init 3rdparty/Halide
cmake --preset linux-x64-release -DVDSP_GPU_BACKENDS=
cmake --build --preset linux-x64-release -j
ctest --test-dir build/linux-x64-release --output-on-failure
```

Run `cmake --list-presets` to inspect macOS and Linux presets for `x86-64` and
`arm64`. Debug and Release presets maintain separate AOT and JIT build trees
(for example `osx-arm64-release` for AOT on Apple Silicon and
`osx-arm64-jit-release` for JIT). Relink consumers when switching between AOT
and JIT builds.

| CMake option | Behavior |
|---|---|
| `VDSP_COMPILATION` | Defaults to `AOT`. Set `JIT` for development. |
| `VDSP_GPU_BACKENDS` | Defaults to `metal` on macOS and `cuda` elsewhere. Accepts a semicolon-separated list or an empty value for CPU-only builds. |
| `VDSP_AOT_TARGETS` | Defaults to `cmake`. Put the baseline ISA target last in a CPU multi-target list. |
| `VDSP_CUDA_CAPABILITY` | Defaults to `70`. Verify generated PTX against the deployment driver. |
| `BUILD_TESTING` | Enables CTest targets (on by default). |
| `VDSP_BUILD_EXAMPLES`, `VDSP_BUILD_BENCHMARKS` | Off by default; enabled by the development presets. |
| `VDSP_BUILD_EXPERIMENTS` | Off in all standard presets; requires a local `experiments/` directory. |

The `x86-64` AOT presets for Linux and macOS compile `AVX2+FMA` and `SSE2` CPU
kernels (`SSE2` last as the baseline) and select a compatible kernel at run
time, while Linux host C++ keeps `-march=x86-64`. Both `arm64` presets compile
NEON kernels. GPU backends bind their host wrappers to the final baseline CPU
target.

`vdsp::backend_enabled()` reports compiled backend support. Configured GPU
tests require a working device and driver at run time; excluded GPU backends
are skipped in CTest (`exit 77`).

## Usage and Documentation

Include `<vdsp/vdsp.hpp>` (or individual headers from [`include/vdsp/`](include/vdsp/)).
Expressions infer the execution `vdsp::Backend` from input buffer residency on
`.eval()`, `.eval_into(dst)`, `operator=`, `|=`, and compound arithmetic, or
enforce a specific backend via `.eval(backend)` / `.eval_into(dst, backend)`.
Callers own external host-device transfers explicitly; see [`docs/`](docs/) for
full specifications:

- [Documentation index](docs/README.md)
- [Runtime, backend residency, and device transfers](docs/runtime.md)
- [Buffer and PackedBuffer storage, packing, and zero-copy views](docs/buffer.md)
- [Expression-template pipelines and arithmetic](docs/expr.md)
- [Operator contracts, accuracy limits, and benchmarks](docs/operators/)
- [Runnable CPU, GPU, and batch examples](example/)
- [Architecture, verification, and Git workflow](CONTRIBUTING.md)

```cpp
#include <vdsp/vdsp.hpp>

vdsp::Buffer<float> x(48000, 0.1f);
vdsp::Buffer<float> cut(48000, 2000.0f);

// Lazy expression-template pipeline with explicit evaluation.
auto y = ((x | vdsp::fir::lowpass(cut, 48000.0, 63, 256)
             | vdsp::biquad::lowpass(cut, 48000.0, 0.707, 256)) + 0.25f * x).eval();

// For GPU execution, upload inputs explicitly and evaluate with one terminal sync.
const auto backend = vdsp::Backend::Cuda;
if (vdsp::backend_enabled(backend)) {
    x.copy_to_device(backend);
    auto gpuOut = (x | vdsp::fir::lowpass(cut, 48000.0, 63, 256)
                     | vdsp::biquad::lowpass(cut, 48000.0, 0.707, 256)).eval();
    gpuOut.copy_to_host();
}
```

## Install and Consume

Install an AOT build and compile the standalone consumer test. Use a C++20
compiler with a matching ABI (including constrained template name mangling; the
Linux `x86-64` presets use Clang):

```sh
cmake --install build/linux-x64-release --prefix /tmp/vdsp-install
cmake -S test/consumer -B /tmp/vdsp-consumer -DCMAKE_PREFIX_PATH=/tmp/vdsp-install \
    -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_CXX_SCAN_FOR_MODULES=OFF
cmake --build /tmp/vdsp-consumer
/tmp/vdsp-consumer/consumer
```

Downstream projects locate the package with `find_package(vdsp CONFIG REQUIRED)`
and link against `vdsp::vdsp`. Installed packages ship the shared library,
public headers, `HalideRuntime.h` and Halide's license, and CMake config
files—no `<HalideBuffer.h>`, Halide compiler, or LLVM dependency is required.
The CMake package exports `vdsp_GPU_BACKENDS`, `vdsp_AOT_TARGETS`,
`vdsp_CMAKE_TARGET`, and `vdsp_CUDA_CAPABILITY`.
