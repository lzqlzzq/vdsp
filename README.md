# vdsp

[![CI](https://github.com/lzqlzzq/vdsp/actions/workflows/ci.yml/badge.svg?branch=main&event=push)](https://github.com/lzqlzzq/vdsp/actions/workflows/ci.yml)

`vdsp` is a portable C++20 DSP library built on Halide. Operators run on CPU
(`float` and `double`) and GPU (`float` on Metal, CUDA, and OpenCL), supporting
both single sequences (`vdsp::Buffer<T>`) and packed variable-length batches
(`vdsp::PackedBuffer<T>`) through direct function calls.

Use AOT compilation for production packages and JIT compilation for development.
Both modes expose the same C++20 API and the same CMake target, `vdsp::vdsp`.
GPU builds always include CPU support. The umbrella header includes no Halide headers.
For custom pipelines, include [`<vdsp/pipeline.hpp>`](include/vdsp/pipeline.hpp).
Pass a selector from `vdsp::kernels` to `vdsp::run_pipeline`.

## Build and Test

Install CMake 3.28 or later, Ninja, a C++20 toolchain, and the LLVM development
packages required by the pinned Halide submodule. On Linux x86-64, build and
test the CPU-only Release configuration with:

```sh
git submodule update --init 3rdparty/Halide
cmake --preset linux-x64-release -UCMAKE_SYSTEM_NAME -DCMAKE_CXX_SCAN_FOR_MODULES=OFF -DVDSP_GPU_BACKENDS=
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

### Continuous Integration

The [CI workflow](.github/workflows/ci.yml) runs AOT Release builds on pushes
to `main` and pull requests targeting `main`. Select **Run workflow** to run
Release, Debug, or both configurations (the default).

| Runner | Preset prefix | CTest labels |
|---|---|---|
| Ubuntu 24.04 x86-64 | `linux-x64` | `cpu` |
| Ubuntu 24.04 arm64 | `linux-arm64` | `cpu` |
| macOS 26 arm64 | `osx-arm64` | `cpu`, `gpu` (Metal) |

CI checks the backend and module labels of every registered test. Each
selected suite must run all its tests without skips. Linux x86-64 also checks the
saved SciPy and NumPy references with `uv run test/numerical.py --check`.
Run `uv run test/numerical.py` to regenerate them. Download the
`reports-<preset>` artifact for the build logs, CTest inventory, test logs,
and JUnit reports.

Use `-L` to select a backend. Add a second `-L` to select a module
(`buffer`, `runtime`, `biquad`, `fir`, `iir`, `interp`, or `pipeline`).

```sh
ctest --test-dir build/linux-x64-release -L '^cpu$' --no-tests=error --output-on-failure
ctest --test-dir build/osx-arm64-release -L '^gpu$' -L '^fir$' --no-tests=error --output-on-failure
```

## Usage and Documentation

Include `<vdsp/vdsp.hpp>` (or individual headers from [`include/vdsp/`](include/vdsp/)).
The [buffer concepts](docs/buffer.md) describe the supported combinations.
Use a `Signal` for the input and a `CompatibleBuffer` for each control.
Each direct operator infers the backend from the signal. Pass a final `vdsp::Backend`
to select it explicitly. Upload GPU signals before use. Keep cutoff and ratio
buffers current on the host.

- [Documentation index](docs/README.md)
- [Runtime, backend residency, and device transfers](docs/runtime.md)
- [Buffer and PackedBuffer storage, packing, and zero-copy views](docs/buffer.md)
- [Build and run fused Halide pipelines](docs/pipelines.md)
- [Operator contracts, accuracy limits, and benchmarks](docs/operators/)
- [Runnable CPU, GPU, and batch examples](example/)
- [Architecture, verification, and Git workflow](CONTRIBUTING.md)

```cpp
#include <vdsp/vdsp.hpp>

vdsp::Buffer<float> x(48000, 0.1f);
vdsp::Buffer<float> cut(48000, 2000.0f);

auto y = vdsp::fir::lowpass(x, cut, 48000.0, 63, 256);
vdsp::biquad::lowpass_(y, cut, 48000.0, 0.707, 256);
auto z = vdsp::interp::sinc(y, 44100.0 / 48000, 64);

const auto backend = vdsp::Backend::Cuda;
if (vdsp::backend_enabled(backend)) {
    x.copy_to_device(backend);
    auto gpuOut = vdsp::fir::lowpass(x, cut, 48000.0, 63, 256);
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
public headers, `HalideRuntime.h`, `HalideBuffer.h`, the Halide license and CMake
files. Only projects that build custom pipelines need a Halide compiler.
The CMake package exports `vdsp_GPU_BACKENDS`, `vdsp_AOT_TARGETS`,
`vdsp_CMAKE_TARGET`, and `vdsp_CUDA_CAPABILITY`.
