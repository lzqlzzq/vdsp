// Minimal example: resample a mono signal at arbitrary positions.
//
// Build/run with the release preset:
//   cmake --build --preset osx-arm64-release
//   ./build/osx-arm64-release/example/sinc_variable_rate/sinc_variable_rate_example_cpu

#include "vdsp/sinc_variable_rate.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    constexpr int kHalf = 31;
    constexpr int kSamples = 48000;
    constexpr int kOutputs = 36000;  // 0.75 s out of 1 s in (time compression)

    // The caller pads x so every window fits; positions refer to padded x.
    std::vector<float> input(static_cast<size_t>(kSamples + 2 * kHalf));
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = 0.5f * std::sin(0.05f * static_cast<float>(i));
    }
    std::vector<double> grid(static_cast<size_t>(kOutputs));
    for (int o = 0; o < kOutputs; ++o) {
        grid[static_cast<size_t>(o)] =
            kHalf + static_cast<double>(o) * (48000.0 / 36000.0);
    }

    Halide::Runtime::Buffer<float> x(input.data(), static_cast<int>(input.size()));
    Halide::Runtime::Buffer<double> positions(static_cast<int>(grid.size()));
    for (int o = 0; o < kOutputs; ++o) {
        positions(o) = grid[static_cast<size_t>(o)];
    }

    auto y = vdsp::sinc_resample_variable_rate(x, positions, kHalf);
    std::printf("in=%d out=%d y[0]=%.6f y[last]=%.6f\n", static_cast<int>(input.size()),
                y.dim(0).extent(), static_cast<double>(y(0)),
                static_cast<double>(y(y.dim(0).extent() - 1)));
    return 0;
}
