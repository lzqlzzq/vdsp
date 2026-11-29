// End-to-end comparison of the constant-rate fast path (sinc_resample_fixed_rate)
// with the grid-driven path (sinc_resample_variable_rate) on the same positions.
//
//   ./sinc_fixed_rate_bench          CPU float/double
//   ./sinc_fixed_rate_bench --gpu    every GPU backend included in the build

#include "vdsp/sinc_variable_rate.hpp"
#include "vdsp/sinc_fixed_rate.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

struct Case {
    const char *name;
    int num, den;
    int half;
    int outputs;
};

template<typename T>
Halide::Runtime::Buffer<T> toBuffer(const std::vector<T> &v) {
    Halide::Runtime::Buffer<T> b(static_cast<int>(v.size()));
    for (std::size_t i = 0; i < v.size(); ++i) {
        b(static_cast<int>(i)) = v[i];
    }
    return b;
}

template<typename Fn>
double bestMs(Fn &&fn, int reps) {
    double best = 1e9;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = Clock::now();
        fn();
        const auto t1 = Clock::now();
        best = std::min(best, std::chrono::duration<double>(t1 - t0).count());
    }
    return best * 1e3;
}

template<typename T>
void run(const Case &c, vdsp::Backend backend) {
    const int start = c.half + 16;
    const long long last = start + (static_cast<long long>(c.outputs) - 1) * c.num / c.den;
    const int n = static_cast<int>(last + c.half + 2);
    std::mt19937 rng(3);
    std::normal_distribution<double> dist(0.0, 0.25);
    std::vector<T> x(static_cast<std::size_t>(n));
    for (auto &v : x) {
        v = static_cast<T>(dist(rng));
    }
    std::vector<double> grid(static_cast<std::size_t>(c.outputs));
    for (int o = 0; o < c.outputs; ++o) {
        grid[static_cast<std::size_t>(o)] =
            start + static_cast<double>(o) * c.num / c.den;
    }
    auto xb = toBuffer(x);
    auto gb = toBuffer(grid);
    if (backend != vdsp::Backend::Cpu) {
        if (xb.copy_to_device(vdsp::device_interface(backend))) {
            std::printf("upload failed\n");
            return;
        }
    }
    const auto m = static_cast<std::size_t>(c.outputs);
    const int reps = c.outputs > 200000 ? 3 : 8;
    {
        auto warm = vdsp::sinc_resample_fixed_rate(xb, c.num, c.den, start, m, c.half, backend);
    }
    {
        auto warm = vdsp::sinc_resample_variable_rate(xb, gb, c.half, backend);
    }
    const double grid_ms = bestMs([&] {
        auto y = vdsp::sinc_resample_variable_rate(xb, gb, c.half, backend);
    }, reps);
    const double rate_ms = bestMs([&] {
        auto y = vdsp::sinc_resample_fixed_rate(xb, c.num, c.den, start, m, c.half, backend);
    }, reps);
    const char *backend_name = backend == vdsp::Backend::Cpu    ? "cpu" :
                               backend == vdsp::Backend::Metal  ? "metal" :
                               backend == vdsp::Backend::Cuda   ? "cuda" :
                                                                  "opencl";
    std::printf("%-10s %-4s %-6s taps=%4d M=%7d  grid %7.2f ms  rate %7.2f ms  "
                "speedup %5.2fx  (%6.1f Ms/s)\n",
                c.name, sizeof(T) == 8 ? "f64" : "f32", backend_name, 2 * c.half + 1,
                c.outputs, grid_ms, rate_ms, grid_ms / rate_ms,
                c.outputs / (rate_ms * 1e3));
}
template<typename T>
void runVarlen(int blocks, int blockOut, int half, vdsp::Backend backend) {
    const int num = 160, den = 147;
    const int start0 = half + 16;
    const long long span = (static_cast<long long>(blockOut) - 1) * num / den;
    const int spacing = static_cast<int>(span + 64);
    const int n = start0 + (blocks - 1) * spacing + static_cast<int>(span) + half + 16;
    std::mt19937 rng(5);
    std::normal_distribution<double> dist(0.0, 0.25);
    std::vector<T> x(static_cast<std::size_t>(n));
    for (auto &v : x) {
        v = static_cast<T>(dist(rng));
    }
    auto xb = toBuffer(x);
    Halide::Runtime::Buffer<int32_t> starts(blocks), lengths(blocks);
    for (int c = 0; c < blocks; ++c) {
        starts(c) = start0 + c * spacing;
        lengths(c) = blockOut;
    }
    if (backend != vdsp::Backend::Cpu) {
        if (xb.copy_to_device(vdsp::device_interface(backend))) {
            std::printf("upload failed\n");
            return;
        }
    }
    const int reps = blocks >= 64 ? 3 : 8;
    const auto total = static_cast<std::size_t>(blocks) * blockOut;
    {
        auto warm = vdsp::sinc_resample_fixed_rate_varlen(xb, num, den, starts, lengths, half, backend);
    }
    const double varlenMs = bestMs([&] {
        auto y = vdsp::sinc_resample_fixed_rate_varlen(xb, num, den, starts, lengths, half, backend);
    }, reps);
    const double perBlockMs = bestMs([&] {
        for (int c = 0; c < blocks; ++c) {
            auto y = vdsp::sinc_resample_fixed_rate(xb, num, den, starts(c),
                                              static_cast<std::size_t>(blockOut), half, backend);
        }
    }, reps);
    const char *backend_name = backend == vdsp::Backend::Cpu    ? "cpu" :
                               backend == vdsp::Backend::Metal  ? "metal" :
                               backend == vdsp::Backend::Cuda   ? "cuda" :
                                                                  "opencl";
    std::printf("varlen     %-4s %-6s taps=%4d blocks=%3d x %5d = %7zu  varlen %7.3f ms  "
                "per-block %7.3f ms  speedup %5.2fx\n",
                sizeof(T) == 8 ? "f64" : "f32", backend_name, 2 * half + 1, blocks, blockOut,
                total, varlenMs, perBlockMs, perBlockMs / varlenMs);
}
}  // namespace

int main(int argc, char **argv) {
    const bool gpu = argc > 1 && std::string(argv[1]) == "--gpu";
    const Case cases[] = {
        {"speech", 160, 147, 31, 48000},
        {"quality", 160, 147, 127, 48000},
        {"long", 160, 147, 255, 48000},
        {"chunk", 160, 147, 63, 1024000},
        {"chunk-long", 160, 147, 255, 1024000},
    };
    try {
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
                runVarlen<float>(256, 4096, 31, backend);
                runVarlen<float>(256, 4096, 127, backend);
            }
            if (!tested) {
                std::printf("SKIP: no GPU backend built\n");
            }
        } else {
            for (const auto &c : cases) {
                run<float>(c, vdsp::Backend::Cpu);
                run<double>(c, vdsp::Backend::Cpu);
            }
            runVarlen<float>(1, 4096, 31, vdsp::Backend::Cpu);
            runVarlen<float>(64, 4096, 31, vdsp::Backend::Cpu);
            runVarlen<float>(256, 4096, 31, vdsp::Backend::Cpu);
            runVarlen<float>(256, 4096, 127, vdsp::Backend::Cpu);
            runVarlen<double>(256, 4096, 255, vdsp::Backend::Cpu);
        }
    } catch (const std::exception &e) {
        std::printf("benchmark failed: %s\n", e.what());
        return 1;
    }
    return 0;
}
