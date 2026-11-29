// Standalone Metal (GPU) benchmark for the blockwise biquad.
//
// Benchmark only: it does not change the portable library, but it reuses the
// *same* algorithm graph as the library (src/biquad/pipeline.hpp) and only
// swaps the schedule:
//
//   vdsp::detail::compilePipeline<float, float, false, false>(metalTarget)
//
// builds the algorithm once, applies scheduleGpu() and compiles a single mixed
// host/device pipeline: coefficient design and the serial chunk scan run on the
// host in double, the per-chunk filters run on the Metal device in float.
// Halide inserts the (small) host<->device copies around the staging Funcs, so
// there is exactly one callable and no host-side scan/loop in this benchmark.
//
// The CPU pipeline (same algorithm, scheduleCpu) and the library's f32/f64
// entry points are timed on the same signal for comparison.  Metal timings
// include the host->device upload of the input and the device->host download of
// the output.

#include "vdsp/biquad.hpp"

#include "biquad/pipeline.hpp"

#include "Halide.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>

namespace {

double bestOf(int reps, const std::function<void()> &fn) {
    double best = 1e30;
    for (int i = 0; i < reps; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return best;
}

double relRmsDb(const std::vector<float> &got, const std::vector<double> &ref) {
    double err = 0.0, sig = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = static_cast<double>(got[i]) - ref[i];
        err += e * e;
        sig += ref[i] * ref[i];
    }
    return sig > 0.0 ? 10.0 * std::log10(err / sig + 1e-300) : 0.0;
}

}  // namespace

int main() {
    const double sf = 48000.0;
    const double Q = 1.0 / std::sqrt(2.0);
    const int n = 60 * 48000;  // 60 s mono
    const int reps = 20;

    std::printf("Metal bench (shared algorithm + GPU schedule), %.0f s mono @ %.0f Hz\n",
                n / sf, sf);

    const Halide::Target host = Halide::get_host_target();
    Halide::Target metal = host.with_feature(Halide::Target::Metal);
    std::printf("host target : %s\n", host.to_string().c_str());
    std::printf("metal target: %s\n", metal.to_string().c_str());
    if (!metal.has_feature(Halide::Target::Metal)) {
        std::printf("Metal is not available in this Halide build\n");
        return 1;
    }

    // ---- inputs -----------------------------------------------------------
    std::mt19937 rng(7);
    std::normal_distribution<double> dist(0.0, 0.25);
    Halide::Runtime::Buffer<float> xF(n), cutoffF(n);
    Halide::Runtime::Buffer<double> xD(n), cutoffD(n);
    for (int i = 0; i < n; ++i) {
        const double v = dist(rng);
        const double fc = 200.0 * std::pow(15.0, static_cast<double>(i) / (n - 1));
        xD(i) = v;
        cutoffD(i) = fc;
        xF(i) = static_cast<float>(v);
        cutoffF(i) = static_cast<float>(fc);
    }

    // ---- pipelines --------------------------------------------------------
    Halide::Callable gpuCall =
        vdsp::detail::compilePipeline<float, float, false, false>(metal);
    Halide::Callable cpuCall =
        vdsp::detail::compilePipeline<float, double, false, false>(host);
    // Partial pipelines (same algorithm + GPU schedule) to attribute the cost
    // of the single mixed pipeline: host coefficient design, stage 1 (q on the
    // device), host scan, and stage 3 + output download.
    auto compileGpuVariant = [&](auto pick) {
        auto graph = vdsp::detail::buildAlgorithm<float, float, false, false>();
        vdsp::detail::scheduleGpu<float, float, false, false>(graph);
        return pick(graph).compile_to_callable(graph.args, metal);
    };
    Halide::Callable designCall = compileGpuVariant([](auto &g) { return g.coef; });
    Halide::Callable stage1Call = compileGpuVariant([](auto &g) { return g.chunkQ; });
    Halide::Callable scanCall = compileGpuVariant([](auto &g) { return g.chunkState; });

    std::printf("\nchunk   design    stage1      scan     stage3+out   metal total"
                "   cpu pipeline   cpu f32 lib   cpu f64 lib   xRT   accuracy\n");

    for (int chunk : {256, 1024, 4096}) {
        const int numChunks = (n + chunk - 1) / chunk;
        Halide::Runtime::Buffer<int32_t> chunkStart(numChunks), chunkLen(numChunks);
        for (int c = 0; c < numChunks; ++c) {
            const int start = c * chunk;
            chunkStart(c) = start;
            chunkLen(c) = std::min(chunk, n - start);
        }
        // Inputs + output in sample order (index = j + c*chunkSize = n).
        Halide::Runtime::Buffer<float> outGPU(chunk, numChunks);
        Halide::Runtime::Buffer<float> outCPU(chunk, numChunks);
        Halide::Runtime::Buffer<double> dc0(numChunks), dc1(numChunks);
        Halide::Runtime::Buffer<double> dc2(numChunks), dc3(numChunks), dc4(numChunks);
        Halide::Runtime::Buffer<float> q0(numChunks), q1(numChunks);
        Halide::Runtime::Buffer<double> st0(numChunks), st1(numChunks);

        auto runDesign = [&]() {
            designCall(xF, cutoffF, chunkStart, chunkLen, sf, Q, chunk, numChunks,
                       static_cast<int32_t>(vdsp::LowPass), dc0, dc1, dc2, dc3, dc4);
        };
        auto runStage1 = [&]() {
            stage1Call(xF, cutoffF, chunkStart, chunkLen, sf, Q, chunk, numChunks,
                       static_cast<int32_t>(vdsp::LowPass), q0, q1);
            q0.copy_to_host();
            q1.copy_to_host();
        };
        auto runScan = [&]() {
            scanCall(xF, cutoffF, chunkStart, chunkLen, sf, Q, chunk, numChunks,
                     static_cast<int32_t>(vdsp::LowPass), st0, st1);
        };
        auto runGpu = [&]() {
            gpuCall(xF, cutoffF, chunkStart, chunkLen, sf, Q, chunk, numChunks,
                    static_cast<int32_t>(vdsp::LowPass), outGPU);
            outGPU.copy_to_host();
        };
        auto runCpu = [&]() {
            cpuCall(xF, cutoffF, chunkStart, chunkLen, sf, Q, chunk, numChunks,
                    static_cast<int32_t>(vdsp::LowPass), outCPU);
        };
        runDesign();
        runStage1();
        runScan();
        runGpu();
        runCpu();

        const double tDesign = bestOf(reps, runDesign);
        const double tStage1 = bestOf(reps, runStage1);
        const double tScan = bestOf(reps, runScan);
        const double tGpu = bestOf(reps, runGpu);
        const double tCpuPipe = bestOf(reps, runCpu);
        const double tStage1Kernel = std::max(0.0, tStage1 - tDesign);
        const double tScanKernel = std::max(0.0, tScan - tStage1);
        const double tStage3 = std::max(0.0, tGpu - tScan);
        const double tCpuF32 = bestOf(std::max(3, reps / 4), [&]() {
            const auto out = vdsp::biquad<float>(xF, cutoffF, sf, Q,
                                                 static_cast<size_t>(chunk), vdsp::LowPass);
            (void)out;
        });
        const double tCpuF64 = bestOf(std::max(3, reps / 4), [&]() {
            const auto out = vdsp::biquad<double>(xD, cutoffD, sf, Q,
                                                  static_cast<size_t>(chunk), vdsp::LowPass);
            (void)out;
        });

        const auto ref = vdsp::biquad<double>(xD, cutoffD, sf, Q,
                                              static_cast<size_t>(chunk), vdsp::LowPass);
        std::vector<float> got(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            got[static_cast<size_t>(i)] = outGPU(i % chunk, i / chunk);
        }
        std::vector<double> refV(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            refV[static_cast<size_t>(i)] = ref(i);
        }
        std::printf("%5d  %8.3f  %8.3f  %8.3f  %10.3f  %10.3f  %11.3f  %11.3f  %11.3f  %6.0fx  %7.1f dB\n",
                    chunk, tDesign, tStage1Kernel, tScanKernel, tStage3, tGpu, tCpuPipe,
                    tCpuF32, tCpuF64, (n / sf) * 1000.0 / tGpu, relRmsDb(got, refV));
    }
    return 0;
}
