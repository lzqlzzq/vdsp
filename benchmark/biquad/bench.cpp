// Compare the CPU kernels with a serial biquad. Use --gpu for device timings.
#include "vdsp/biquad.hpp"
#include "common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using benchmark::Clock;
using benchmark::elapsedMs;
using benchmark::toBuffer;

// Time the serial recurrence with one geometric mean cutoff per chunk.
double serialReference(const std::vector<double> &x, const std::vector<double> &cutOff, double sf,
                       double Q, size_t chunkSize) {
    const size_t n = x.size();
    double d1 = 0.0, d2 = 0.0, sink = 0.0;
    for (size_t pos = 0; pos < n; pos += chunkSize) {
        const size_t len = std::min(chunkSize, n - pos);
        double logSum = 0.0;
        for (size_t i = 0; i < len; ++i) {
            logSum += std::log(cutOff[pos + i]);
        }
        const double fc = std::exp(logSum / static_cast<double>(len));
        const double w0 = 2.0 * std::numbers::pi * fc / sf;
        const double cw = std::cos(w0), sw = std::sin(w0);
        const double alpha = sw / (2.0 * Q);
        const double a0 = 1.0 + alpha;
        const double b0 = (1.0 - cw) / 2.0 / a0;
        const double b1 = (1.0 - cw) / a0;
        const double a1 = (-2.0 * cw) / a0;
        const double a2 = (1.0 - alpha) / a0;
        for (size_t i = 0; i < len; ++i) {
            const double xx = x[pos + i];
            const double yy = b0 * xx + d1;
            sink += yy;
            const double n1 = b1 * xx - a1 * yy + d2;
            const double n2 = b0 * xx - a2 * yy;
            d1 = n1;
            d2 = n2;
        }
    }
    return sink;
}

}  // namespace

int main(int argc, char **argv) {
    try {
        const double sf = 48000.0;
        const double Q = 1.0 / std::sqrt(2.0);
        const size_t n = static_cast<size_t>(sf) * 60;  // one minute, mono

        std::mt19937 rng(3);
        std::normal_distribution<double> dist(0.0, 0.25);
        std::vector<double> x(n), cutOff(n);
        std::vector<float> xf(n), cutOfff(n);
        for (size_t i = 0; i < n; ++i) {
            x[i] = dist(rng);
            cutOff[i] = 20.0 * std::pow(2000.0 / 20.0, static_cast<double>(i) / (n - 1));
            xf[i] = static_cast<float>(x[i]);
            cutOfff[i] = static_cast<float>(cutOff[i]);
        }
        auto bx = toBuffer(x), bc = toBuffer(cutOff);
        auto bxf = toBuffer(xf), bcf = toBuffer(cutOfff);

        if (argc == 2 && std::string_view(argv[1]) == "--gpu") {
            vdsp::Backend backend = vdsp::Backend::Cpu;
            for (auto candidate : {vdsp::Backend::Metal, vdsp::Backend::Cuda, vdsp::Backend::OpenCL}) {
                if (vdsp::backend_enabled(candidate)) {
                    backend = candidate;
                    break;
                }
            }
            if (backend == vdsp::Backend::Cpu) throw std::runtime_error("no GPU backend built");
            auto a = Clock::now();
            const auto *device = vdsp::device_interface(backend);
            if (bxf.copy_to_device(device)) throw std::runtime_error("upload failed");
            auto b = Clock::now();
            auto first = vdsp::biquad(bxf, bcf, sf, Q, 1024, vdsp::LowPass, backend);
            auto c = Clock::now();
            if (first.copy_to_host()) throw std::runtime_error("download failed");
            std::printf("GPU f32, allocating, N=%zu L=1024: setup/upload %.2f ms, first call %.2f ms, "
                        "download %.2f ms\n",
                        n, elapsedMs(a, b), elapsedMs(b, c), elapsedMs(c, Clock::now()));
            for (bool transfers : {false, true}) {
                std::vector<double> times;
                for (int r = 0; r < 30; ++r) {
                    auto begin = Clock::now();
                    if (transfers) {
                        bxf.set_host_dirty();
                        if (bxf.copy_to_device(device)) throw std::runtime_error("upload failed");
                    }
                    auto y = vdsp::biquad(bxf, bcf, sf, Q, 1024, vdsp::LowPass, backend);
                    if (transfers && y.copy_to_host()) throw std::runtime_error("download failed");
                    times.push_back(elapsedMs(begin, Clock::now()));
                }
                std::sort(times.begin(), times.end());
                std::printf("GPU median/30 %s: %.2f ms\n",
                            transfers ? "upload + call + download" : "device-resident call",
                            times[times.size() / 2]);
            }
            return 0;
        }
        // Cold calls include JIT compilation only in a JIT build.
        auto cold = Clock::now();
        (void)vdsp::biquad<double>(bx, bc, sf, Q, 1024, vdsp::LowPass);
        auto coldFloat = Clock::now();
        (void)vdsp::biquad<float>(bxf, bcf, sf, Q, 1024, vdsp::LowPass);
        std::printf("CPU first call: f64 %.2f ms, f32 %.2f ms\n", elapsedMs(cold, coldFloat),
                    elapsedMs(coldFloat, Clock::now()));

        auto t0 = Clock::now();
        const double sink = serialReference(x, cutOff, sf, Q, 1024);
        auto t1 = Clock::now();
        const double serialMs = elapsedMs(t0, t1);
        std::printf("serial reference (double, one thread): %.1f ms  (sink %.3g)\n", serialMs, sink);
        std::printf("%zu samples = %.0f s mono @ %.0f Hz\n\n", n, static_cast<double>(n) / sf, sf);

        std::printf("%8s %12s %12s %12s\n", "chunk", "f64 [ms]", "f32 [ms]", "speedup f64");
        for (size_t chunk : {size_t(64), size_t(128), size_t(256), size_t(512), size_t(1024),
                             size_t(2048), size_t(4096)}) {
            auto a = Clock::now();
            auto yd = vdsp::biquad<double>(bx, bc, sf, Q, chunk, vdsp::LowPass);
            auto b = Clock::now();
            auto yf = vdsp::biquad<float>(bxf, bcf, sf, Q, chunk, vdsp::LowPass);
            auto c = Clock::now();
            (void)yd;
            (void)yf;
            const double msd = elapsedMs(a, b);
            const double msf = elapsedMs(b, c);
            std::printf("%8zu %12.1f %12.1f %11.1fx\n", chunk, msd, msf, serialMs / msd);
        }
        // In-place vs allocating entry points.  Restoring the input between
        // repetitions is timed separately and excluded.
        std::printf("\nin-place vs allocating, f64, 60 s mono\n");
        Halide::Runtime::Buffer<double> work(static_cast<int>(n));
        auto restore = [&]() {
            std::copy(x.begin(), x.end(), work.data());
            work.set_host_dirty();
        };
        for (size_t chunk : {size_t(256), size_t(1024)}) {
            const int reps = 30;
            auto measure = [&](auto &&fn) {
                auto a = Clock::now();
                for (int r = 0; r < reps; ++r) {
                    fn();
                }
                auto b = Clock::now();
                return elapsedMs(a, b) / reps;
            };
            restore();
            auto check = vdsp::biquad<double>(work, bc, sf, Q, chunk, vdsp::LowPass);
            const double allocMs = measure([&] {
                auto y = vdsp::biquad<double>(work, bc, sf, Q, chunk, vdsp::LowPass);
                (void)y;
            });
            vdsp::biquad_<double>(work, bc, sf, Q, chunk, vdsp::LowPass);
            double maxDiff = 0.0;
            for (size_t i = 0; i < n; ++i) {
                maxDiff =
                    std::max(maxDiff, std::fabs(work(static_cast<int>(i)) - check(static_cast<int>(i))));
            }
            const double copyOnlyMs = measure([&] { restore(); });
            const double withCopyMs = measure([&] {
                restore();
                vdsp::biquad_<double>(work, bc, sf, Q, chunk, vdsp::LowPass);
            });
            std::printf("L=%4zu  allocating %6.2f ms   in-place %6.2f ms (copy %.2f ms excluded, "
                        "max diff %.2g)\n",
                        chunk, allocMs, withCopyMs - copyOnlyMs, copyOnlyMs, maxDiff);
        }

        // varlen: 256 sequences of 4 s each (state resets at every sequence start).
        const size_t seqLen = static_cast<size_t>(sf) * 4;
        const int numSeq = 256;
        std::vector<size_t> indices(static_cast<size_t>(numSeq));
        std::vector<double> vx(seqLen * numSeq), vc(seqLen * numSeq);
        for (int s = 0; s < numSeq; ++s) {
            indices[static_cast<size_t>(s)] = static_cast<size_t>(s) * seqLen;
            for (size_t i = 0; i < seqLen; ++i) {
                const size_t at = static_cast<size_t>(s) * seqLen + i;
                vx[at] = x[i % n];
                vc[at] = cutOff[i % n];
            }
        }
        auto bvx = toBuffer(vx), bvc = toBuffer(vc);
        (void)vdsp::biquad_varlen<double>(bvx, bvc, sf, Q, indices, 512, vdsp::LowPass);
        std::printf("\nvarlen %d x %.0f s (%.0f s total), f64\n", numSeq,
                    static_cast<double>(seqLen) / sf, static_cast<double>(vx.size()) / sf);
        std::printf("%8s %12s %16s\n", "chunk", "f64 [ms]", "x realtime");
        for (size_t chunk : {size_t(128), size_t(256), size_t(512), size_t(1024)}) {
            auto a = Clock::now();
            auto y = vdsp::biquad_varlen<double>(bvx, bvc, sf, Q, indices, chunk, vdsp::LowPass);
            auto b = Clock::now();
            (void)y;
            const double ms = elapsedMs(a, b);
            const double audioMs = 1000.0 * static_cast<double>(vx.size()) / sf;
            std::printf("%8zu %12.1f %15.0fx\n", chunk, ms, audioMs / ms);
        }
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
