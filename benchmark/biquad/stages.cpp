// Time cumulative stages of the library graph. Noise and output layout
// differences can make the estimated time for one stage negative.
#include "vdsp/biquad.hpp"
#include "common.hpp"
#include "core/runtime/halide_ir.hpp"
#include "core/utils/validation.hpp"
#include "core/utils/divider.hpp"

#include <HalideBuffer.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using benchmark::Clock;
using benchmark::elapsedMs;

constexpr auto kType = vdsp::biquad::Type::Peaking;
constexpr double kGainDb = 6.0;
constexpr double kSf = 48000.0;
constexpr size_t kNumSamples = static_cast<size_t>(kSf) * 60;  // 60 s mono

template<typename T>
Halide::Runtime::Buffer<T> to_halide_buffer(const std::vector<T> &v) {
    Halide::Runtime::Buffer<T> buffer(static_cast<int>(v.size()));
    std::copy(v.begin(), v.end(), buffer.data());
    if (!v.empty()) buffer.set_host_dirty();
    return buffer;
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
    auto bx = to_halide_buffer(x), bc = to_halide_buffer(cut);
    auto vx = benchmark::toBuffer(x), vc = benchmark::toBuffer(cut);

    auto graph = vdsp::halide_ir::biquad::build_biquad_stage_graph();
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
    auto time_variant = [&](const Halide::Callable &variant, Halide::Runtime::Buffer<double> &out,
                           int32_t chunkSize, int32_t numChunks,
                           const Halide::Runtime::Buffer<int32_t> &start,
                           const Halide::Runtime::Buffer<int32_t> &len) {
        const auto divider = vdsp::detail::make_divider(chunkSize);
        Halide::Runtime::Buffer<uint8_t> reset(numChunks);
        reset.fill(0);
        reset.set_host_dirty();
        auto call = [&]() {
            const int status = variant(bx, bc, start, len, reset, kSf, 1.0 / std::sqrt(2.0),
                                       chunkSize, divider.magic, divider.shift, numChunks,
                                       static_cast<int32_t>(kType), kGainDb, out);
            if (status != 0) throw std::runtime_error("biquad stage execution failed");
        };
        call();
        const auto a = Clock::now();
        for (int r = 0; r < reps; ++r) call();
        const auto b = Clock::now();
        return elapsedMs(a, b) / reps;
    };

    std::printf("Peaking %+.1f dB, 60 s mono @ 48 kHz, cutoff sweep 20 Hz -> 2 kHz, Q = 0.707, "
                "mean of %d runs, differences of cumulative variants\n\n", kGainDb, reps);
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

        const double tMeanLog = time_variant(vMeanLog, cOut, chunkSize, numChunks, start, len);
        const double tCoef = time_variant(vCoef, cOut, chunkSize, numChunks, start, len);
        const double tChunkMap = time_variant(vChunkMap, cOut, chunkSize, numChunks, start, len);
        const double tScan = time_variant(vScan, cOut, chunkSize, numChunks, start, len);
        const double tYc = time_variant(vYc, ycOut, chunkSize, numChunks, start, len);
        const double tOut = time_variant(vOut, nOut, chunkSize, numChunks, start, len);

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

        auto library_call = [&]() {
            auto y = vdsp::biquad::filter(vx, vc, kSf, 1.0 / std::sqrt(2.0), chunkSizeRequest,
                                          kType, kGainDb);
            return y.size();
        };
        library_call();
        const auto la = Clock::now();
        for (int r = 0; r < reps; ++r) (void)library_call();
        const auto lb = Clock::now();
        const double tLibrary = elapsedMs(la, lb) / reps;

        auto validation_scan = [&]() { return vdsp::detail::has_invalid_cutoff(bc.data(), N); };
        volatile int sink = validation_scan();
        const auto va = Clock::now();
        for (int r = 0; r < reps; ++r) sink = validation_scan();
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
