// End-to-end benchmark of vdsp::sinc_resample_variable_rate.  Report per-call wall time and
// output-sample throughput for mono 48 kHz material.  Timings include the
// per-call phase-table build (float); the returned buffer is not read.
//
// Build with the release preset and run manually:
//   cmake --build --preset osx-arm64-release
//   ./build/osx-arm64-release/benchmark/sinc_variable_rate/sinc_variable_rate_bench
//   ./build/osx-arm64-release/benchmark/sinc_variable_rate/sinc_variable_rate_bench --gpu

#include "vdsp/sinc_variable_rate.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

template<typename T>
Halide::Runtime::Buffer<T> toBuffer(const std::vector<T> &v) {
    Halide::Runtime::Buffer<T> buffer(static_cast<int>(v.size()));
    for (size_t i = 0; i < v.size(); ++i) {
        buffer(static_cast<int>(i)) = v[i];
    }
    return buffer;
}

struct Case {
    const char *name;
    int halfWidth;
    int outputs;
    double rate;
};

template<typename T>
void run(const Case &c, vdsp::Backend backend) {
    const int taps = 2 * c.halfWidth + 1;
    const int n = static_cast<int>(c.outputs * c.rate) + 2 * taps + 64;
    std::mt19937 rng(3);
    std::normal_distribution<double> dist(0.0, 0.25);
    std::vector<T> x(static_cast<size_t>(n));
    for (auto &v : x) {
        v = static_cast<T>(dist(rng));
    }
    std::vector<double> grid(static_cast<size_t>(c.outputs));
    for (int o = 0; o < c.outputs; ++o) {
        grid[static_cast<size_t>(o)] =
            c.halfWidth + taps + o * c.rate + 20.0 * std::sin(o / 97.0);
    }
    auto xb = toBuffer(x);
    auto gb = toBuffer(grid);
    if (backend != vdsp::Backend::Cpu) {
        if (xb.copy_to_device(vdsp::device_interface(backend))) {
            throw std::runtime_error("benchmark upload failed");
        }
    }
    {
        auto warm = vdsp::sinc_resample_variable_rate(xb, gb, static_cast<size_t>(c.halfWidth), backend);
    }
    double best = 1e9;
    for (int rep = 0; rep < 10; ++rep) {
        const auto begin = Clock::now();
        auto y = vdsp::sinc_resample_variable_rate(xb, gb, static_cast<size_t>(c.halfWidth), backend);
        const auto end = Clock::now();
        best = std::min(best, std::chrono::duration<double>(end - begin).count());
    }
    const double seconds = static_cast<double>(c.outputs) / 48000.0;
    const double realtime = seconds / best;
    const char *backend_name = backend == vdsp::Backend::Cpu    ? "cpu" :
                               backend == vdsp::Backend::Metal  ? "metal" :
                               backend == vdsp::Backend::Cuda   ? "cuda" :
                                                                  "opencl";
    std::printf("%-14s %-5s %-6s taps=%4d M=%6d  %8.2f ms  %8.1f Ms/s  %7.1fx realtime\n",
                c.name, sizeof(T) == 8 ? "f64" : "f32", backend_name, taps, c.outputs,
                best * 1e3, c.outputs / best / 1e6, realtime);
}

}  // namespace

int main(int argc, char **argv) {
    bool gpu = false;
    int loops = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--gpu") {
            gpu = true;
        } else if (arg == "--loops" && i + 1 < argc) {
            loops = std::max(1, std::stoi(argv[++i]));
        }
    }
    const Case cases[] = {
        {"speech", 31, 48000, 0.93},
        {"quality", 127, 48000, 0.93},
        {"long", 255, 48000, 0.93},
        {"latency", 255, 4000, 0.93},
    };
    try {
        for (int loop = 0; loop < loops; ++loop) {
            if (gpu) {
                int tested = 0;
                for (auto backend : {vdsp::Backend::Metal, vdsp::Backend::Cuda,
                                     vdsp::Backend::OpenCL}) {
                    if (!vdsp::backend_enabled(backend)) {
                        continue;
                    }
                    ++tested;
                    for (const auto &c : cases) {
                        run<float>(c, backend);
                    }
                }
                if (!tested) {
                    std::printf("SKIP: no GPU backend built\n");
                }
            } else {
                for (const auto &c : cases) {
                    run<float>(c, vdsp::Backend::Cpu);
                    run<double>(c, vdsp::Backend::Cpu);
                }
            }
        }
    } catch (const std::exception &e) {
        std::printf("benchmark failed: %s\n", e.what());
        return 1;
    }
    return 0;
}
