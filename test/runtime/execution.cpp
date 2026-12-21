// Exercise the shared error boundary with real kernels, not the public argument validator.
#include "runtime/runtime.hpp"
#include "vdsp/biquad.hpp"
#include "biquad/parameters.hpp"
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

int main() {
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
                const auto divider = vdsp::detail::chunkDivider(4);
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
                auto out = vdsp::biquad(x, cut, 48000, 0.707, 4, vdsp::LowPass);
                if (out.dim(0).extent() != 8) ++failures;
            } catch (...) { ++failures; }
        });
    }
    for (auto &thread : threads) thread.join();
#if VDSP_USE_JIT
    if (compilations != 1) ++failures;
    // Same key in separate operators must not share compiled code.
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
