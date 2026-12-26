// Exercise the shared error boundary with real kernels, not the public argument validator.
#include "runtime/runtime.hpp"
#include "expr/execution_frame.hpp"
#include "vdsp/biquad.hpp"
#include "utils/divider.hpp"
#if VDSP_USE_JIT
#include "runtime/jit.hpp"
#include "biquad/pipeline.hpp"
#else
#include "biquad_kernels.hpp"
extern "C" void vdsp_rt_error(void *, const char *);
#endif
#include <atomic>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
struct Probe {
    int syncs = 0;
    int releases = 0;
    bool premature = false;
    void *firstContext = nullptr;
    halide_buffer_t *metadata = nullptr;
};

bool frameFailure(int failAt) {
    Probe probe;
    halide_device_interface_t device{};
    device.device_sync = [](void *, halide_buffer_t *buf) {
        auto &state = *reinterpret_cast<Probe *>(buf->device);
        ++state.syncs;
        if (state.metadata->device != buf->device) state.premature = true;
#if VDSP_USE_JIT
        auto *ctx = static_cast<Halide::JITUserContext *>(state.firstContext);
        ctx->handlers.custom_error(ctx, "delayed completion");
#else
        vdsp_rt_error(state.firstContext, "delayed completion");
#endif
        return 0;
    };
    device.device_free = [](void *, halide_buffer_t *buf) {
        auto &state = *reinterpret_cast<Probe *>(buf->device);
        if (!state.syncs) state.premature = true;
        ++state.releases;
        buf->device = 0;
        return 0;
    };
    Halide::Runtime::Buffer<float> input(1), output(1);
    input.raw_buffer()->device = reinterpret_cast<std::uintptr_t>(&probe);
    input.raw_buffer()->device_interface = &device;
    try {
        vdsp::detail::ExecutionFrame frame(vdsp::Backend::Metal);
        for (int i = 0; i <= failAt; ++i) {
            Halide::Runtime::Buffer<int> metadata(1);
            auto *arg = frame.metadata(metadata);
            frame.submit(output, input, [&](auto &context) {
                if (i == 0) {
                    probe.metadata = arg;
#if VDSP_USE_JIT
                    probe.firstContext = static_cast<Halide::JITUserContext *>(&context);
#else
                    probe.firstContext = &context;
#endif
                }
                arg->device = input.raw_buffer()->device;
                arg->device_interface = &device;
                if (i == failAt) throw std::runtime_error("injected submission failure");
                output.raw_buffer()->device = input.raw_buffer()->device;
                output.raw_buffer()->device_interface = &device;
            });
        }
    } catch (const std::runtime_error &) {
        return probe.syncs == 1 && probe.releases == failAt + 1 && !probe.premature;
    }
    return false;
}
}  // namespace

int main() {
    if (!frameFailure(0) || !frameFailure(16)) return 1;
    std::atomic<int> failures{0};
#if VDSP_USE_JIT
    vdsp::runtime::JitCache<int> cache;
    std::atomic<int> compilations{0};
#endif
    std::vector<std::thread> threads;
    for (int worker = 0; worker < 4; ++worker) {
        threads.emplace_back([&, worker] {
            try {
                const auto marker = "device call " + std::to_string(worker);
                bool device_error = false;
                try {
                    vdsp::runtime::invoke_device("copy_test", vdsp::Backend::Cpu, [&](void *context) {
#if VDSP_USE_JIT
                        auto *ctx = static_cast<Halide::JITUserContext *>(context);
                        ctx->handlers.custom_error(ctx, marker.c_str());
#else
                        vdsp_rt_error(context, marker.c_str());
#endif
                        return -1;
                    });
                } catch (const std::runtime_error &error) {
                    device_error = std::string(error.what()).find(marker) != std::string::npos;
                }
                if (!device_error) ++failures;
                vdsp::runtime::invoke_device("copy_test", vdsp::Backend::Cpu, [](void *) { return 0; });
                Halide::Runtime::Buffer<float> x(8), cut(8), wrongOutput(1);
                Halide::Runtime::Buffer<int32_t> start(2), len(2), unused(1);
                Halide::Runtime::Buffer<uint8_t> reset(2);
                x.fill(0.1f); cut.fill(1000.0f); len.fill(4); unused.fill(0); reset.fill(0);
                start(0) = 0; start(1) = 4;
                const auto divider = vdsp::detail::makeDivider(4);
                bool caught = false;
                try {
#if VDSP_USE_JIT
                    auto fn = cache.get("biquad", vdsp::Backend::Cpu, 0, [&](const Halide::Target &target) {
                        ++compilations;
                        return vdsp::detail::compilePipeline<float, double, false, false>(target);
                    });
                    vdsp::runtime::invoke("biquad", vdsp::Backend::Cpu, wrongOutput, fn,
                        x, cut, start, len, reset, 48000.0, 0.707, 4, divider.magic,
                        divider.shift, 2, 0);
#else
                    using vdsp::runtime::raw;
                    auto fn = vdsp::generated::biquad_direct(vdsp::Backend::Cpu, x.type());
                    vdsp::runtime::invoke("biquad", vdsp::Backend::Cpu, wrongOutput, fn,
                        raw(x), raw(cut), raw(start), raw(len), raw(reset),
                        raw(unused), raw(unused), raw(unused), raw(unused), raw(unused),
                        raw(unused), 48000.0, 0.707, 4, divider.magic, divider.shift, 2, 0, 0, 0);
#endif
                } catch (const std::runtime_error &error) {
                    const std::string message = error.what();
                    caught = message.find("vdsp::biquad:") != std::string::npos &&
                             message.find("CPU") != std::string::npos &&
                             message.find("Output buffer ") != std::string::npos &&
                             message.find("2 dimensions") != std::string::npos;
                }
                if (!caught) ++failures;
                vdsp::Buffer<float> bx(8, 0.1f), bcut(8, 1000.0f);
                auto out = vdsp::biquad::lowpass(bx, bcut, 48000, 0.707, 4).eval();
                if (out.size() != 8) ++failures;
            } catch (...) { ++failures; }
        });
    }
    for (auto &thread : threads) thread.join();
#if VDSP_USE_JIT
    if (compilations != 1) ++failures;
    vdsp::runtime::JitCache<int> first, second;
    for (int value : {1, 2}) {
        auto fn = (value == 1 ? first : second).get("cache_test", vdsp::Backend::Cpu, 0,
            [&](const Halide::Target &target) {
                Halide::Func f; Halide::Var i;
                f(i) = value;
                return f.compile_to_callable({}, target);
            });
        Halide::Runtime::Buffer<int32_t> out(1);
        vdsp::runtime::invoke("cache_test", vdsp::Backend::Cpu, out, fn);
        if (out(0) != value) ++failures;
    }
#endif
    std::printf("runtime error/recovery/cache tests: %d failure(s)\n", failures.load());
    return failures ? 1 : 0;
}
