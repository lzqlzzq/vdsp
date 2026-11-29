// Break down Metal command-buffer waits for vdsp::sinc_resample_variable_rate.
//
// Instruments' Metal System Trace template is not installed in this Xcode, so
// this harness swizzles -[_MTLCommandBuffer waitUntilCompleted] and prints, for
// every wait, the host wall time plus the command buffer's GPU interval
// (GPUStartTime/GPUEndTime) and kernel interval (kernelStartTime/kernelEndTime).
//
//   wall   : host time inside waitUntilCompleted
//   gpu    : GPU execution interval of the command buffer
//   kernel : GPU time of the last kernel in the command buffer
//   wall-gpu        = queue wait + completion/wake-up latency
//   gpu-kernel      = blit/encoder overhead inside the command buffer
//
// Build/run with the release preset:
//   ./build/osx-arm64-release/experiments/sinc_variable_rate/sinc_variable_rate_cmd_timing

#include "vdsp/sinc_variable_rate.hpp"

#include <objc/message.h>
#include <objc/runtime.h>

#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using MsgSendD = double (*)(id, SEL);
using MsgSendB = signed char (*)(id, SEL, SEL);
using MsgSendV = void (*)(id, SEL);

struct Wait {
    double wall;
    double gpu;
    double kernel;
};
constexpr int kMaxWaits = 4096;
Wait g_waits[kMaxWaits];
int g_nwaits = 0;
IMP g_orig = nullptr;

void waitHook(id self, SEL cmd) {
    const auto t0 = Clock::now();
    reinterpret_cast<MsgSendV>(g_orig)(self, cmd);
    const auto t1 = Clock::now();
    const double wall = std::chrono::duration<double>(t1 - t0).count() * 1e3;
    double gpu = -1.0, kernel = -1.0;
    const SEL responds = sel_registerName("respondsToSelector:");
    auto respondsTo = [&](const char *name) {
        return reinterpret_cast<MsgSendB>(objc_msgSend)(self, responds, sel_registerName(name)) != 0;
    };
    if (respondsTo("GPUStartTime") && respondsTo("GPUEndTime")) {
        const double a = reinterpret_cast<MsgSendD>(objc_msgSend)(self, sel_registerName("GPUStartTime"));
        const double b = reinterpret_cast<MsgSendD>(objc_msgSend)(self, sel_registerName("GPUEndTime"));
        gpu = (b - a) * 1e3;
    }
    if (respondsTo("kernelStartTime") && respondsTo("kernelEndTime")) {
        const double a =
            reinterpret_cast<MsgSendD>(objc_msgSend)(self, sel_registerName("kernelStartTime"));
        const double b =
            reinterpret_cast<MsgSendD>(objc_msgSend)(self, sel_registerName("kernelEndTime"));
        kernel = (b - a) * 1e3;
    }
    if (g_nwaits < kMaxWaits) {
        g_waits[g_nwaits++] = {wall, gpu, kernel};
    }
}

void installHook() {
    Class cls = objc_getClass("_MTLCommandBuffer");
    if (!cls) {
        std::fprintf(stderr, "no _MTLCommandBuffer class\n");
        return;
    }
    Method m = class_getInstanceMethod(cls, sel_registerName("waitUntilCompleted"));
    if (!m) {
        std::fprintf(stderr, "no waitUntilCompleted method\n");
        return;
    }
    g_orig = method_setImplementation(m, reinterpret_cast<IMP>(waitHook));
}

}  // namespace

int main(int argc, char **argv) {
    bool gpu = false;
    int calls = 50;
    int half = 255;
    int m = 48000;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--gpu") gpu = true;
        else if (a == "--calls" && i + 1 < argc) calls = std::stoi(argv[++i]);
        else if (a == "--half" && i + 1 < argc) half = std::stoi(argv[++i]);
        else if (a == "--outputs" && i + 1 < argc) m = std::stoi(argv[++i]);
    }
    const int taps = 2 * half + 1;
    const int n = static_cast<int>(m * 0.93) + 2 * taps + 64;
    std::mt19937 rng(3);
    std::normal_distribution<double> dist(0.0, 0.25);
    std::vector<float> x(static_cast<size_t>(n));
    for (auto &v : x) v = static_cast<float>(dist(rng));
    std::vector<double> grid(static_cast<size_t>(m));
    for (int o = 0; o < m; ++o)
        grid[static_cast<size_t>(o)] = half + taps + o * 0.93 + 20.0 * std::sin(o / 97.0);
    Halide::Runtime::Buffer<float> xb(static_cast<int>(x.size()));
    for (size_t i = 0; i < x.size(); ++i) xb(static_cast<int>(i)) = x[i];
    Halide::Runtime::Buffer<double> gb(m);
    for (int o = 0; o < m; ++o) gb(o) = grid[static_cast<size_t>(o)];
    const auto backend = gpu ? vdsp::Backend::Metal : vdsp::Backend::Cpu;
    if (gpu && xb.copy_to_device(vdsp::device_interface(backend))) {
        std::printf("upload failed\n");
        return 1;
    }
    { auto warm = vdsp::sinc_resample_variable_rate(xb, gb, static_cast<size_t>(half), backend); }
    if (gpu) installHook();
    const auto t0 = Clock::now();
    for (int i = 0; i < calls; ++i) {
        auto y = vdsp::sinc_resample_variable_rate(xb, gb, static_cast<size_t>(half), backend);
    }
    const auto t1 = Clock::now();
    const double total = std::chrono::duration<double>(t1 - t0).count() * 1e3;
    // Main waits are the per-call device_sync; the copy blits are much shorter.
    double main = 0.0, main_max = 0.0, main_gpu = 0.0, main_kernel = 0.0, copies = 0.0,
           copy_gpu = 0.0;
    int nmain = 0, ncopy = 0;
    for (int i = 0; i < g_nwaits; ++i) {
        if (g_waits[i].wall > 0.1) {
            main += g_waits[i].wall;
            main_gpu += g_waits[i].gpu;
            main_kernel += g_waits[i].kernel;
            main_max = std::max(main_max, g_waits[i].wall);
            ++nmain;
        } else {
            copies += g_waits[i].wall;
            copy_gpu += g_waits[i].gpu;
            ++ncopy;
        }
    }
    std::printf("half=%3d taps=%3d M=%6d calls=%d total/call=%6.3f  main/wall=%.3f "
                "main/gpu=%.3f main/kernel=%.3f (max %.3f, n=%d)  copy/wall=%.3f "
                "copy/gpu=%.3f (n=%d)\n",
                half, taps, m, calls, total / calls, nmain ? main / nmain : 0.0,
                nmain ? main_gpu / nmain : 0.0, nmain ? main_kernel / nmain : 0.0, main_max,
                nmain, ncopy ? copies / ncopy : 0.0, ncopy ? copy_gpu / ncopy : 0.0, ncopy);
    return 0;
}
