// End-to-end benchmarks for fixed-rate and variable-rate sinc interpolation (single and packed).
//
//   ./interp_bench          CPU float/double
//   ./interp_bench --gpu    every GPU backend included in the build

#include "vdsp/interp.hpp"

#ifdef VDSP_BENCH_SOXR
#include <soxr.h>
#include <memory>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using vdsp::Backend;
using vdsp::Buffer;
using vdsp::PackedBuffer;
using vdsp::interp::Padding;
using std::numbers::pi;

struct Case {
    const char *name;
    int taps;
    int inputLen;
};

template<typename Fn>
double bestMs(Fn &&fn, int reps) {
    double best = 1e9;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = Clock::now();
        fn();
        const auto t1 = Clock::now();
        best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return best;
}

const char *backendName(Backend backend) {
    switch (backend) {
    case Backend::Cpu: return "cpu";
    case Backend::Metal: return "metal";
    case Backend::Cuda: return "cuda";
    case Backend::OpenCL: return "opencl";
    }
    return "unknown";
}

template<typename T>
void upload(Buffer<T> &x, Backend backend) {
    if (backend != Backend::Cpu) x.copy_to_device(backend);
}

constexpr double audioRate = 147.0 / 160;

template<typename T>
void runFixed(const Case &c, Backend backend, double rate = audioRate) {
    std::mt19937 rng(3);
    std::normal_distribution<double> dist(0.0, 0.25);
    Buffer<T> x(static_cast<std::size_t>(c.inputLen));
    for (int i = 0; i < c.inputLen; ++i) x[i] = static_cast<T>(dist(rng));
    upload(x, backend);
    const auto run = [&] {
        return vdsp::interp::sinc(x, rate, static_cast<std::size_t>(c.taps), Padding::ZeroPad).eval(backend);
    };
    const auto outputs = run().size();
    const double ms = bestMs(run, outputs > 200000 ? 3 : 8);
    std::printf("%-10s %-4s %-6s taps=%4d N=%7d M=%7zu  %7.3f ms  (%6.1f Ms/s)\n", c.name,
                sizeof(T) == 8 ? "f64" : "f32", backendName(backend), c.taps, c.inputLen, outputs, ms,
                static_cast<double>(outputs) / (ms * 1e3));
}

template<typename T>
void runFixedCases(Backend backend) {
    const auto n = [](int m) {
        return static_cast<int>(vdsp::interp::calc_input_length(static_cast<std::size_t>(m), audioRate));
    };
    for (int taps : {63, 64, 255, 256, 511, 512}) {
        runFixed<T>({"fixed", taps, n(48000)}, backend);
    }
    for (int taps : {127, 128, 511, 512}) {
        runFixed<T>({"fixed-long", taps, n(1024000)}, backend);
    }
    runFixed<T>({"irrational", 64, 48000}, backend, std::sqrt(2.0));
}

template<typename T>
void runSingle(const Case &c, Backend backend) {
    std::mt19937 rng(7);
    std::normal_distribution<double> dist(0.0, 0.25);
    Buffer<T> x(static_cast<std::size_t>(c.inputLen)), ratios(static_cast<std::size_t>(c.inputLen));
    for (int i = 0; i < c.inputLen; ++i) {
        x[i] = static_cast<T>(dist(rng));
        ratios[i] = static_cast<T>(1.0 + 0.15 * std::sin(2.0 * pi * i / c.inputLen));
    }
    upload(x, backend);
    const auto run = [&] {
        return vdsp::interp::sinc(x, ratios, static_cast<std::size_t>(c.taps), Padding::ZeroPad).eval(backend);
    };
    const auto outLen = run().size();
    const double ms = bestMs(run, c.inputLen > 200000 ? 3 : 8);
    std::printf("%-10s %-4s %-6s taps=%4d N=%7d M=%7zu  %7.3f ms  (%6.1f Ms/s)\n", c.name,
                sizeof(T) == 8 ? "f64" : "f32", backendName(backend), c.taps, c.inputLen, outLen, ms,
                static_cast<double>(outLen) / (ms * 1e3));
}

template<typename T>
void runVarlen(int blocks, int blockLen, int taps, Backend backend, bool fixed = false) {
    std::mt19937 rng(fixed ? 5 : 11);
    std::normal_distribution<double> dist(0.0, 0.25);
    std::vector<Buffer<T>> xs, rs;
    xs.reserve(static_cast<std::size_t>(blocks));
    rs.reserve(static_cast<std::size_t>(blocks));
    for (int c = 0; c < blocks; ++c) {
        Buffer<T> x(static_cast<std::size_t>(blockLen));
        const double base = 0.85 + 0.075 * (c % 5);
        for (int i = 0; i < blockLen; ++i) x[i] = static_cast<T>(dist(rng));
        upload(x, backend);
        xs.push_back(std::move(x));
        if (!fixed) {
            Buffer<T> r(static_cast<std::size_t>(blockLen));
            for (int i = 0; i < blockLen; ++i) r[i] = static_cast<T>(base + 0.05 * std::sin(0.01 * i));
            rs.push_back(std::move(r));
        }
    }
    PackedBuffer<T> xb(xs);
    std::optional<PackedBuffer<T>> rb;
    if (!fixed) rb.emplace(rs);

    const auto batch = [&] {
        if (fixed) {
            return (xb | vdsp::interp::sinc(audioRate, static_cast<std::size_t>(taps))).eval(backend);
        }
        return (xb | vdsp::interp::sinc(*rb, static_cast<std::size_t>(taps), Padding::ZeroPad)).eval(backend);
    };
    const auto totalOut = batch().size();
    const int reps = blocks >= 64 ? 3 : 8;
    const double varlenMs = bestMs(batch, reps);
    const double perBlockMs = bestMs(
        [&] {
            for (int c = 0; c < blocks; ++c) {
                if (fixed)
                    (void)vdsp::interp::sinc(xs[c], audioRate, static_cast<std::size_t>(taps),
                                             Padding::ZeroPad).eval(backend);
                else
                    (void)vdsp::interp::sinc(xs[c], rs[c], static_cast<std::size_t>(taps),
                                             Padding::ZeroPad).eval(backend);
            }
        },
        reps);
    std::printf("%-10s %-4s %-6s taps=%4d blocks=%3d x %5d -> %7zu  varlen %7.3f ms  "
                "per-block %7.3f ms  speedup %5.2fx\n",
                fixed ? "fixed-pack" : "varlen", sizeof(T) == 8 ? "f64" : "f32", backendName(backend),
                taps, blocks, blockLen, totalOut, varlenMs, perBlockMs, perBlockMs / varlenMs);
}

#ifdef VDSP_BENCH_SOXR
void checkSoxr(soxr_error_t error) {
    if (error) throw std::runtime_error(error);
}

template<typename T>
void compareFixedSoxr() {
    constexpr int n = 48000, m = 44100;
    constexpr auto type = std::is_same_v<T, float> ? SOXR_FLOAT32_I : SOXR_FLOAT64_I;
    const auto tone = [](double t) { return 0.5 * std::sin(2 * pi * t / 64); };
    Buffer<T> x(n);
    for (int i = 0; i < n; ++i) x[i] = static_cast<T>(tone(i));
    const auto io = soxr_io_spec(type, type);
    const auto quality = soxr_quality_spec(SOXR_HQ, 0);
    const auto runtime = soxr_runtime_spec(1);
    soxr_error_t status = nullptr;
    std::unique_ptr<soxr, decltype(&soxr_delete)> probe(
        soxr_create(n, m, 1, &status, &io, &quality, &runtime), soxr_delete);
    checkSoxr(status);
    const auto runVdsp = [&] { return vdsp::interp::sinc(x, audioRate, 64).eval(); };
    const auto runSoxr = [&] {
        Buffer<T> y(m);
        std::size_t used = 0, made = 0;
        checkSoxr(
            soxr_oneshot(n, m, 1, x.data(), n, &used, y.data(), m, &made, &io, &quality, &runtime));
        if (used != n || made != m) throw std::runtime_error("unexpected libsoxr length");
        return y;
    };
    const auto error = [&](const Buffer<T> &y) {
        if (y.size() != m) throw std::runtime_error("unexpected comparison length");
        double signal = 0, residual = 0, power = 0;
        for (int j = 480; j < m - 480; ++j) {
            const double ref = tone(j / audioRate);
            const double sample = y[j];
            const double diff = sample - ref;
            signal += ref * ref;
            residual += diff * diff;
            power += sample * sample;
        }
        return std::pair{std::sqrt(residual / signal), std::abs(std::sqrt(power / signal) - 1)};
    };
    const auto [vdspError, vdspGain] = error(runVdsp());
    const auto [soxrError, soxrGain] = error(runSoxr());
    const double vdspMs = bestMs(runVdsp, 8);
    const double soxrMs = bestMs(runSoxr, 8);
    std::printf("%s HQ oneshot engine=%s threads=1 rate=147/160 f%zu N=%d M=%d taps=64 "
                "vdsp=%.3f ms rawRMS=%.3e gainErr=%.3e soxr=%.3f ms rawRMS=%.3e gainErr=%.3e\n",
                soxr_version(), soxr_engine(probe.get()), sizeof(T) * 8, n, m, vdspMs, vdspError,
                vdspGain, soxrMs, soxrError, soxrGain);
}

template<typename T>
void compareSoxr() {
    constexpr int block = 4096, blocks = 12, n = block * blocks;
    constexpr double rates[] = {0.75, 1.25};
    constexpr auto type = std::is_same_v<T, float> ? SOXR_FLOAT32_I : SOXR_FLOAT64_I;
    const auto tone = [](double t) { return 0.5 * std::sin(2 * pi * t / 64); };
    Buffer<T> x(n), ratios(n);
    for (int i = 0; i < n; ++i) {
        x[i] = static_cast<T>(tone(i));
        ratios[i] = static_cast<T>(rates[(i / block) % 2]);
    }
    const auto runVdsp = [&] { return vdsp::interp::sinc(x, ratios, 64).eval(); };
    const auto runSoxr = [&](bool report = false) {
        const auto io = soxr_io_spec(type, type);
        const auto quality = soxr_quality_spec(SOXR_HQ, SOXR_VR);
        const auto runtime = soxr_runtime_spec(1);
        soxr_error_t error = nullptr;
        std::unique_ptr<soxr, decltype(&soxr_delete)> stream(
            soxr_create(1 / rates[0], 1, 1, &error, &io, &quality, &runtime), soxr_delete);
        checkSoxr(error);
        if (report) {
            std::printf("%s HQ+VR engine=%s threads=1 block=%d inputs slew=0 ", soxr_version(),
                        soxr_engine(stream.get()), block);
        }
        Buffer<T> y(n);
        std::size_t in = 0, out = 0;
        for (int b = 0; b < blocks; ++b) {
            const double rate = rates[b % 2];
            checkSoxr(soxr_set_io_ratio(stream.get(), 1 / rate, 0));
            const auto end = out + static_cast<std::size_t>(block * rate);
            while (out < end) {
                std::size_t used = 0, made = 0;
                checkSoxr(soxr_process(stream.get(), in < n ? x.data() + in : nullptr, n - in, &used,
                                       y.data() + out, end - out, &made));
                if (!used && !made) throw std::runtime_error("short libsoxr output");
                in += used;
                out += made;
            }
        }
        return y;
    };
    const auto error = [&](const Buffer<T> &y) {
        if (y.size() != n) throw std::runtime_error("unexpected comparison length");
        double signal = 0, residual = 0, worstGain = 0;
        int offset = 0;
        for (int b = 0; b < blocks; ++b) {
            const double rate = rates[b % 2];
            const int count = static_cast<int>(block * rate);
            double power = 0;
            for (int j = 480; j < count - 480; ++j) {
                const double ref = tone(b * block + j / rate);
                const double sample = y[offset + j];
                power += sample * sample;
                const double diff = sample - ref;
                signal += ref * ref;
                residual += diff * diff;
            }
            const double gain = std::sqrt(8 * power / (count - 960));
            worstGain = std::max(worstGain, std::abs(gain - 1));
            offset += count;
        }
        return std::pair{std::sqrt(residual / signal), worstGain};
    };
    const auto [vdspError, vdspGain] = error(runVdsp());
    const auto [soxrError, soxrGain] = error(runSoxr(true));
    const double vdspMs = bestMs(runVdsp, 8);
    const double soxrMs = bestMs(runSoxr, 8);
    std::printf("f%d N=M=%d taps=64 vdsp=%.3f ms rawRMS=%.3e gainErr=%.3e "
                "soxr=%.3f ms rawRMS=%.3e gainErr=%.3e\n",
                type == SOXR_FLOAT32_I ? 32 : 64, n, vdspMs, vdspError, vdspGain, soxrMs, soxrError,
                soxrGain);
}
#endif
}  // namespace

int main(int argc, char **argv) {
    const bool gpu = argc > 1 && std::string_view(argv[1]) == "--gpu";
    const Case cases[] = {
        {"speech-e", 64, 48000},
        {"speech-o", 63, 48000},
        {"quality", 256, 48000},
        {"chunk", 128, 1024000},
    };
    const int fixedLen = static_cast<int>(vdsp::interp::calc_input_length(4096, audioRate));
    try {
        if (gpu) {
            int tested = 0;
            for (auto backend : {Backend::Metal, Backend::Cuda, Backend::OpenCL}) {
                if (!vdsp::backend_enabled(backend)) continue;
                ++tested;
                runFixedCases<float>(backend);
                runVarlen<float>(64, fixedLen, 64, backend, true);
                for (const auto &c : cases) runSingle<float>(c, backend);
                runVarlen<float>(256, 4096, 64, backend);
            }
            if (!tested) std::printf("SKIP: no GPU backend built\n");
        } else {
            runFixedCases<float>(Backend::Cpu);
            runFixedCases<double>(Backend::Cpu);
            for (int blocks : {1, 64, 256}) runVarlen<float>(blocks, fixedLen, 63, Backend::Cpu, true);
            for (int taps : {64, 255, 256}) runVarlen<float>(256, fixedLen, taps, Backend::Cpu, true);
            for (int taps : {511, 512}) runVarlen<double>(256, fixedLen, taps, Backend::Cpu, true);
            for (const auto &c : cases) {
                runSingle<float>(c, Backend::Cpu);
                runSingle<double>(c, Backend::Cpu);
            }
            runVarlen<float>(64, 4096, 64, Backend::Cpu);
            runVarlen<double>(64, 4096, 128, Backend::Cpu);
#ifdef VDSP_BENCH_SOXR
            compareFixedSoxr<float>();
            compareFixedSoxr<double>();
            compareSoxr<float>();
            compareSoxr<double>();
#else
            std::puts("SKIP: libsoxr development files unavailable at configure time");
#endif
        }
    } catch (const std::exception &e) {
        std::printf("benchmark failed: %s\n", e.what());
        return 1;
    }
    return 0;
}
