// Deterministic per-stage timing of the blockwise biquad pipeline.
//
// Build/run with the release preset:
//   ./build/osx-arm64-release/benchmark/biquad/biquad_stages
//
// It reuses the exact pipeline graph from src/biquad/pipeline.hpp and compiles
// several pipelines that stop at successive stages, so the difference of the
// wall times attributes time to:
//
//   meanLog            : SIMD mantissa products and exponent sums plus a scalar tail
//   coefficient design : coef (RBJ, one trig pass/chunk)
//   stage 1 chunk map  : chunkQ + chunkM (terminal state q, M = A^len)
//   stage 2 scan       : chunkState (serial affine scan across chunks)
//   stage 3 rerun      : yc (serial filter per chunk from the exact state)
//   gather             : out (chunk-major -> sample order)
//
// These are differences of independently timed cumulative pipelines.
// Noise and different output layouts can produce negative differences.

#include "vdsp/biquad.hpp"
#include "biquad/pipeline.hpp"
#include "biquad/parameters.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

constexpr double kSf = 48000.0;
constexpr size_t kNumSamples = static_cast<size_t>(kSf) * 60;  // 60 s mono

template<typename T>
Halide::Runtime::Buffer<T> toBuffer(const std::vector<T> &v) {
    Halide::Runtime::Buffer<T> buffer(static_cast<int>(v.size()));
    for (size_t i = 0; i < v.size(); ++i) {
        buffer(static_cast<int>(i)) = v[i];
    }
    return buffer;
}

double elapsedMs(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

struct StageTimes {
    double coefficientDesign = 0.0;
    double chunkMap = 0.0;
    double scan = 0.0;
    double rerun = 0.0;
    double gather = 0.0;
    double total = 0.0;
};

}  // namespace

int main() {
    std::mt19937 rng(7);
    std::normal_distribution<double> dist(0.0, 0.25);
    std::vector<double> x(kNumSamples), cut(kNumSamples);
    for (size_t i = 0; i < kNumSamples; ++i) {
        x[i] = dist(rng);
        cut[i] = 20.0 * std::pow(2000.0 / 20.0, static_cast<double>(i) / (kNumSamples - 1));
    }
    auto bx = toBuffer(x), bc = toBuffer(cut);

    // Build the exact same graph the library uses, then compile cumulative
    // variants of it.
    vdsp::detail::PipelineGraph graph = vdsp::detail::buildPipelineGraph<double, false>();
    const std::vector<Halide::Argument> &args = graph.args;

    Halide::Var c("c");
    Halide::Func coefSink("coefSink");
    coefSink(c) = graph.coef(c)[0] + graph.coef(c)[1] + graph.coef(c)[2] +
                  graph.coef(c)[3] + graph.coef(c)[4];
    Halide::Func chunkMapSink("chunkMapSink");
    chunkMapSink(c) = coefSink(c) + graph.chunkQ(c)[0] + graph.chunkQ(c)[1] +
                      graph.chunkM(c)[0] + graph.chunkM(c)[1] + graph.chunkM(c)[2] +
                      graph.chunkM(c)[3];
    Halide::Func scanSink("scanSink");
    scanSink(c) = chunkMapSink(c) + graph.chunkState(c)[0] + graph.chunkState(c)[1];

    const auto vMeanLog = graph.meanLog.compile_to_callable(args);
    const auto vCoef = coefSink.compile_to_callable(args);
    const auto vChunkMap = chunkMapSink.compile_to_callable(args);
    const auto vScan = scanSink.compile_to_callable(args);
    const auto vYc = graph.yc.compile_to_callable(args);
    const auto vOut = graph.out.compile_to_callable(args);

    const int reps = 60;
    auto timeVariant = [&](const Halide::Callable &variant, Halide::Runtime::Buffer<double> &out,
                           int32_t chunkSize, int32_t numChunks,
                           const Halide::Runtime::Buffer<int32_t> &start,
                           const Halide::Runtime::Buffer<int32_t> &len) {
        const auto divider = vdsp::detail::chunkDivider(chunkSize);
        Halide::Runtime::Buffer<uint8_t> reset(numChunks);
        reset.fill(0);
        reset.set_host_dirty();
        auto call = [&]() {
            const int status = variant(bx, bc, start, len, reset, kSf, 1.0 / std::sqrt(2.0),
                                       chunkSize, divider.magic, divider.shift, numChunks,
                                       static_cast<int32_t>(vdsp::LowPass), out);
            if (status != 0) throw std::runtime_error("biquad stage execution failed");
        };
        call();  // warm up
        const auto a = Clock::now();
        for (int r = 0; r < reps; ++r) {
            call();
        }
        const auto b = Clock::now();
        return elapsedMs(a, b) / reps;
    };

    std::printf("60 s mono @ 48 kHz, cutoff sweep 20 Hz -> 2 kHz, Q = 0.707, "
                "mean of %d runs, differences of cumulative variants\n\n", reps);
    std::printf("%8s %8s %8s %8s %8s %8s %8s %8s | %8s %8s %8s\n", "chunk", "meanLog", "coef", "stage1",
                "scan", "stage3", "gather", "sum", "stagesum", "library", "valid.");
    for (size_t chunkSizeRequest : {size_t(128), size_t(256), size_t(1024), size_t(4096)}) {
        const int32_t chunkSize = static_cast<int32_t>(
            std::min(chunkSizeRequest, static_cast<size_t>(kNumSamples)));
        const int32_t N = static_cast<int32_t>(kNumSamples);
        const int32_t numChunks = (N + chunkSize - 1) / chunkSize;

        Halide::Runtime::Buffer<int32_t> start(numChunks), len(numChunks);
        for (int32_t k = 0; k < numChunks; ++k) {
            const int32_t begin = k * chunkSize;
            start(k) = begin;
            len(k) = std::min<int32_t>(chunkSize, N - begin);
        }

        start.set_host_dirty();
        len.set_host_dirty();
        Halide::Runtime::Buffer<double> cOut(numChunks);
        Halide::Runtime::Buffer<double> ycOut(chunkSize, numChunks);
        Halide::Runtime::Buffer<double> nOut(N);

        const double tMeanLog =
            timeVariant(vMeanLog, cOut, chunkSize, numChunks, start, len);
        const double tCoef =
            timeVariant(vCoef, cOut, chunkSize, numChunks, start, len);
        const double tChunkMap =
            timeVariant(vChunkMap, cOut, chunkSize, numChunks, start, len);
        const double tScan =
            timeVariant(vScan, cOut, chunkSize, numChunks, start, len);
        const double tYc = timeVariant(vYc, ycOut, chunkSize, numChunks, start, len);
        const double tOut = timeVariant(vOut, nOut, chunkSize, numChunks, start, len);

        if (!std::equal(nOut.data(), nOut.data() + N, ycOut.data())) {
            throw std::runtime_error("biquad gather changed the chunk output");
        }

        StageTimes times;
        times.coefficientDesign = tCoef - tMeanLog;
        times.chunkMap = tChunkMap - tCoef;
        times.scan = tScan - tChunkMap;
        times.rerun = tYc - tScan;
        times.gather = tOut - tYc;
        times.total = tOut;
        const double stageSum = times.coefficientDesign + times.chunkMap + times.scan +
                                times.rerun + times.gather;

        // Full library call, for the per-call overhead (host validation,
        // metadata, output buffer allocation, callable dispatch) that the
        // reusable-buffer stage variants do not include.
        auto libraryCall = [&]() {
            auto y = vdsp::biquad<double>(bx, bc, kSf, 1.0 / std::sqrt(2.0),
                                          chunkSizeRequest, vdsp::LowPass);
            return y.dim(0).extent();
        };
        libraryCall();
        const auto la = Clock::now();
        for (int r = 0; r < reps; ++r) {
            (void)libraryCall();
        }
        const auto lb = Clock::now();
        const double tLibrary = elapsedMs(la, lb) / reps;

        // Host-side cutOff validation scan alone (finite && > 0), to size the
        // O(N) validation cost that happens outside the Halide pipeline.
        auto validationScan = [&]() {
            return vdsp::detail::invalidCutOffCount(bc.data(), N);
        };
        volatile int sink = validationScan();
        const auto va = Clock::now();
        for (int r = 0; r < reps; ++r) {
            sink = validationScan();
        }
        (void)sink;
        const auto vb = Clock::now();
        const double tValidation = elapsedMs(va, vb) / reps;

        const double pct = 100.0 / std::max(times.total, 1e-9);
        std::printf("%8d %8.2f %8.2f(%4.1f%%) %7.2f %7.2f %7.2f %7.2f %7.2f | %6.2f %6.2f %6.2f\n",
                    static_cast<int>(chunkSizeRequest), tMeanLog,
                    times.coefficientDesign, times.coefficientDesign * pct, times.chunkMap,
                    times.scan, times.rerun, times.gather, times.total, stageSum, tLibrary,
                    tValidation);
    }
    return 0;
}
