// Profiling harness: build one input, then call the public API repeatedly so
// sampling tools (sample / Instruments) see mostly the operator, not setup.
//
//   ./sinc_variable_rate_profile --gpu 5000
//   sample $(pgrep -n sinc_variable_rate_profile) 3 1 -file /tmp/profile.txt

#include "vdsp/sinc_variable_rate.hpp"

#include <chrono>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    const bool gpu = argc > 1 && std::string(argv[1]) == "--gpu";
    const int calls = argc > 2 ? std::stoi(argv[2]) : 5000;
    const int half = 255;
    const int taps = 2 * half + 1;
    const int m = 48000;
    const int n = static_cast<int>(m * 0.93) + 2 * taps + 64;
    std::mt19937 rng(3);
    std::normal_distribution<double> dist(0.0, 0.25);
    std::vector<float> x(static_cast<size_t>(n));
    for (auto &v : x) {
        v = static_cast<float>(dist(rng));
    }
    std::vector<double> grid(static_cast<size_t>(m));
    for (int o = 0; o < m; ++o) {
        grid[static_cast<size_t>(o)] = half + taps + o * 0.93 + 20.0 * std::sin(o / 97.0);
    }
    Halide::Runtime::Buffer<float> xb(static_cast<int>(x.size()));
    for (size_t i = 0; i < x.size(); ++i) {
        xb(static_cast<int>(i)) = x[i];
    }
    Halide::Runtime::Buffer<double> gb(m);
    for (int o = 0; o < m; ++o) {
        gb(o) = grid[static_cast<size_t>(o)];
    }
    const auto backend = gpu ? vdsp::Backend::Metal : vdsp::Backend::Cpu;
    if (gpu) {
        if (xb.copy_to_device(vdsp::device_interface(backend))) {
            std::printf("upload failed\n");
            return 1;
        }
    }
    {
        auto warm = vdsp::sinc_resample_variable_rate(xb, gb, static_cast<size_t>(half), backend);
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < calls; ++i) {
        auto y = vdsp::sinc_resample_variable_rate(xb, gb, static_cast<size_t>(half), backend);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double>(t1 - t0).count() * 1e3 / calls;
    std::printf("%s calls=%d  %.3f ms/call\n", gpu ? "metal" : "cpu", calls, ms);
    return 0;
}
