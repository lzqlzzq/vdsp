# vdsp

A C++20 DSP library built on Halide. It provides blockwise RBJ biquad filters
and sinc resampling at fixed or variable rates.
All operators support CPU float and double, GPU float, and variable-length
blocks. Biquad also supports in-place execution and per-sample cutoff inputs.

Use AOT for production packages and JIT for development. Both modes expose
the same API and CMake target. GPU builds also include the CPU variants.

## Build and test

Install CMake 3.28 or later, Ninja, a C++20 toolchain and the LLVM development
packages required by the pinned Halide revision. On Linux x86-64, build the
CPU-only production configuration with these commands.

```sh
git submodule update --init 3rdparty/Halide
cmake --preset linux-x64-release -DVDSP_GPU_BACKENDS=
cmake --build --preset linux-x64-release -j
ctest --test-dir build/linux-x64-release --output-on-failure
```

Use `cmake --list-presets` to find macOS and Linux configurations for x86-64
and arm64. Debug and Release configurations have separate AOT and JIT build
directories. For example, select `osx-arm64-release` for AOT on Apple Silicon
or `osx-arm64-jit-release` for JIT. Relink consumers when changing modes.

| CMake option | Behavior |
|---|---|
| `VDSP_COMPILATION` | Defaults to `AOT`. Select `JIT` for development. |
| `VDSP_GPU_BACKENDS` | Defaults to `metal` on macOS and `cuda` elsewhere. Accepts a semicolon-separated list or an empty value for CPU-only builds. |
| `VDSP_AOT_TARGETS` | Defaults to `cmake`. Put the baseline last in a CPU multi-target list. |
| `VDSP_CUDA_CAPABILITY` | Defaults to `70`. Verify generated PTX with the deployment driver. |
| `BUILD_TESTING` | Enables CTest by default. |
| `VDSP_BUILD_EXAMPLES`, `VDSP_BUILD_BENCHMARKS` | Off by default and enabled by the development presets. |
| `VDSP_BUILD_EXPERIMENTS` | Off in all standard presets. Requires the local experiment directory. |

The x86-64 AOT presets for Linux and macOS generate AVX2+FMA and SSE2
CPU kernels. The Halide runtime selects a compatible kernel at run time.
The final target is the SSE2 baseline. Linux host C++ retains
`-march=x86-64`. Both arm64 presets use the CMake target with NEON.
Each GPU backend uses only the last CPU target for its host code.
Without a preset, `VDSP_AOT_TARGETS` defaults to `cmake`.

`backend_enabled()` reports compiled capabilities. GPU tests skip a backend
that was excluded at build time. A configured backend needs a working device
and driver to pass its tests.

## Use the operators

```cpp
#include <vdsp/biquad.hpp>

Halide::Runtime::Buffer<float> x(48000), cutoff(48000);
x.fill(0.1f);
cutoff.fill(1000.0f);
auto y = vdsp::biquad(x, cutoff, 48000.0, 0.707, 256, vdsp::LowPass);
vdsp::biquad_(x, cutoff, 48000.0, 0.707, 256, vdsp::LowPass);
```

For GPU execution, upload the signal and keep the cutoff current on the host.
The following calls keep their intermediate output on the GPU. Include
`<stdexcept>` for transfer errors.

```cpp
const auto backend = vdsp::Backend::Metal;
if (x.copy_to_device(vdsp::device_interface(backend)))
    throw std::runtime_error("upload failed");
auto low = vdsp::biquad(x, cutoff, 48000.0, 0.707, 256, vdsp::LowPass, backend);
auto high = vdsp::biquad(low, cutoff, 48000.0, 0.707, 256, vdsp::HighPass, backend);
if (high.copy_to_host()) throw std::runtime_error("download failed");
```

See the [biquad contract](docs/operators/biquad.md) and the
[runnable examples](example/biquad/).

Include the operator headers under `<vdsp/…>`. Select the device with
`vdsp::Backend`. Arbitrary Halide targets are available through internal
pipelines for experiments.

## Sinc resampling

Pass the output/input ratio as a `double` for a fixed rate or as a buffer
of ratios for a rate that changes at each input. Use
`sinc_resample_output_length` and `sinc_resample_input_length` to plan
lengths. Use `sinc_resample_varlen` with packed signals. See the
[contract and benchmark](docs/operators/sinc_resample.md) and
[examples](example/sinc_resample/).

Table mode uses a normalized polyphase table for exact compact rational
rates with at most 4,000,000 table entries. Farrow mode handles all other
fixed rates and all variable rates. It builds a host grid of centers and
phases for each call. Changing the tap count preserves the clock.

```cpp
#include <vdsp/sinc_resample.hpp>

Halide::Runtime::Buffer<float> x(48000), ratios(48000);
x.fill(0.1f);
for (int i = 0; i < ratios.width(); ++i) {
    ratios(i) = i < 24000 ? 0.75f : 1.25f;
}
auto fixed = vdsp::sinc_resample(x, 44100.0 / 48000, 63);  // 44100 outputs
auto variable = vdsp::sinc_resample(x, ratios, 64, vdsp::ReflectPad);
auto [packed, starts] = vdsp::sinc_resample_varlen(x, ratios, 64, {0, 24000});
```

## Varlen utilities

`<vdsp/varlen.hpp>` provides packing and unpacking on the input backend.
The four overloads are explicitly instantiated for `float`, `double`,
`std::int32_t`, `std::uint32_t`, `std::int64_t`, and `std::uint64_t`.
The `VarlenSample` concept rejects all other types at compile time.

```cpp
#include <vdsp/varlen.hpp>

std::vector<Halide::Runtime::Buffer<float>> sequences = /* nonempty sequences */;
auto [x, indices] = vdsp::pack_varlen(sequences);
auto restored = vdsp::unpack_varlen(x, indices);
auto moved = vdsp::unpack_varlen(std::move(x), indices);
auto repacked = vdsp::pack_varlen(std::move(moved));
```

Inputs must be nonempty, contiguous, zero-based 1D buffers. An input with a
device allocation must have a current device copy; otherwise it must have a
current host copy. Outputs stay on that backend. All pack inputs must use the
same backend. GPU copies run device-to-device and complete before return,
without uploading inputs or downloading outputs. Refresh stale GPU inputs
explicitly before calling these utilities.

Inputs must satisfy their element type's natural alignment. Views preserve
that alignment but do not promise the original allocation's SIMD alignment.
The supported 4- and 8-byte element sizes satisfy macOS Metal's 4-byte copy
offset/length requirement. Backend-specific view requirements remain the
caller's responsibility: OpenCL kernel binding can require a stricter sub-buffer
offset alignment even for these types. No additional runtime alignment or
backend restrictions are checked by these utilities.

The `const &` overloads create independent storage. Rvalue `unpack_varlen`
transfers a single sequence directly or returns disjoint, zero-based views for
multiple sequences, without copying samples. Views retain the original host and
device allocations, including when the parent buffer is destroyed. Even a small
view can keep the full original allocation alive. Device cropping failures throw
instead of falling back to copies or host memory.

Existing aliases see writes through a view. Halide dirty flags are per buffer;
callers must coordinate flags and access across overlapping aliases. A parent
alias must not upload stale host data over device writes made through its views.
Externally owned storage must outlive all views. Rvalue `pack_varlen` transfers
a single sequence directly; multiple sequences still require a contiguous copy.
Successful rvalue calls empty the input batch or reset the input buffer. Failed
calls preserve the inputs.

`indices` contains strictly increasing sequence starts, beginning at zero,
without an end sentinel. This matches `biquad_varlen`. Empty batches/sequences,
invalid layouts/indices, mixed backends, stale copies, and packed lengths above
`INT32_MAX` throw `std::invalid_argument`. Device operation failures throw
`std::runtime_error`. See [the varlen example](example/biquad/varlen.cpp).

## Install and consume

Install an AOT build and compile the independent consumer. Use a C++ compiler
with the same ABI as the library, including C++20 constrained template name
mangling. The Linux x86-64 preset uses Clang.

```sh
cmake --install build/linux-x64-release --prefix /tmp/vdsp-install
cmake -S test/consumer -B /tmp/vdsp-consumer -DCMAKE_PREFIX_PATH=/tmp/vdsp-install \
    -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_CXX_SCAN_FOR_MODULES=OFF
cmake --build /tmp/vdsp-consumer
/tmp/vdsp-consumer/consumer
```

Use `find_package(vdsp CONFIG REQUIRED)` and link `vdsp::vdsp`. The package
includes the shared library, public headers, Halide runtime headers and license,
and the CMake configuration. Consumers do not need the Halide or LLVM compiler.
The package records `vdsp_GPU_BACKENDS`, `vdsp_AOT_TARGETS`, `vdsp_CMAKE_TARGET`
and `vdsp_CUDA_CAPABILITY`.
