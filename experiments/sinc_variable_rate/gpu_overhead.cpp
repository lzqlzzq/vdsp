// GPU per-call overhead study for vdsp::sinc_resample_variable_rate.
//
// The operator never moves x: the public API's caller uploads x once.  What the
// GPU call adds per invocation is (a) the host-side metadata buffers
// (idx/dev/coef/den) which Halide uploads and allocates device memory for,
// (b) the device allocation of the output, (c) the kernel launch and the
// completion sync.  This study separates those:
//
//   dev/dev       : metadata and output device-resident (kernel+launch+sync)
//   dev/fresh_out : metadata device-resident, fresh host output per call
//   fresh_meta/dev: fresh host metadata per call, output device-resident
//   api_like      : fresh host metadata + fresh host output per call
//
// Build/run with the release preset:
//   ./build/osx-arm64-release/experiments/sinc_variable_rate/sinc_variable_rate_gpu_overhead

#include "sinc_variable_rate/pipeline.hpp"

#include "vdsp/backend.hpp"

#include <Halide.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace Halide;
using Clock = std::chrono::steady_clock;

template<typename Fn>
double bestMs(int reps, Fn &&fn) {
    double best = 1e9;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = Clock::now();
        fn();
        const auto t1 = Clock::now();
        best = std::min(best, std::chrono::duration<double>(t1 - t0).count());
    }
    return best * 1e3;
}

void run(int taps, int outputs) {
    using namespace vdsp::detail::sinc_variable_rate;
    const int n = 48000 + 2 * taps + 64;

    auto in = makeJitInputs<float>();
    auto graph = buildAlgorithm<float, true>(in);
    scheduleGpu<float>(graph);
    auto target = get_host_target();
    target.set_feature(Target::Metal);
    const Callable fn = graph.out.compile_to_callable(in.args, target);
    const auto *device = vdsp::device_interface(vdsp::Backend::Metal);

    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> xd(static_cast<size_t>(n));
    for (auto &v : xd) v = nd(rng);
    std::vector<int32_t> idxd(static_cast<size_t>(outputs));
    std::vector<float> devd(static_cast<size_t>(outputs));
    std::vector<float> coefd(static_cast<size_t>(taps) * (kFarrowOrder + 1));
    std::vector<float> dend(static_cast<size_t>(kFarrowOrder + 1));
    for (int o = 0; o < outputs; ++o) {
        const double p = taps + 31.0 + o * 0.93;
        const long long id = std::llrint(p);
        idxd[static_cast<size_t>(o)] = static_cast<int32_t>(id);
        devd[static_cast<size_t>(o)] = static_cast<float>(p - static_cast<double>(id));
    }
    for (int j = 0; j <= kFarrowOrder; ++j) {
        dend[static_cast<size_t>(j)] = (j == 0) ? 1.0f : 0.0f;
        for (int t = 0; t < taps; ++t) {
            coefd[static_cast<size_t>(j) * taps + t] = 0.01f * (j + 1);
        }
    }

    // Caller-owned x: uploaded once and kept on the device.
    Runtime::Buffer<float> x(n);
    std::memcpy(x.data(), xd.data(), sizeof(float) * xd.size());
    if (x.copy_to_device(device)) {
        std::printf("x upload failed\n");
    }

    // Persistent device-resident metadata and output.
    Runtime::Buffer<int32_t> idx(outputs);
    Runtime::Buffer<float> dv(outputs), cf(taps, kFarrowOrder + 1), dn(kFarrowOrder + 1),
        out(outputs);
    std::memcpy(idx.data(), idxd.data(), sizeof(int32_t) * idxd.size());
    std::memcpy(dv.data(), devd.data(), sizeof(float) * devd.size());
    std::memcpy(cf.data(), coefd.data(), sizeof(float) * coefd.size());
    std::memcpy(dn.data(), dend.data(), sizeof(float) * dend.size());
    if (idx.copy_to_device(device) || dv.copy_to_device(device) || cf.copy_to_device(device) ||
        dn.copy_to_device(device) || out.copy_to_device(device)) {
        std::printf("metadata upload failed\n");
    }

    auto syncOut = [&](Runtime::Buffer<float> &o) { device->device_sync(nullptr, o.raw_buffer()); };

    const double dev_dev = bestMs(10, [&] {
        fn(x.raw_buffer(), idx.raw_buffer(), dv.raw_buffer(), cf.raw_buffer(), dn.raw_buffer(),
           out.raw_buffer());
        syncOut(out);
    });

    const double dev_fresh_out = bestMs(10, [&] {
        Runtime::Buffer<float> o(outputs);
        fn(x.raw_buffer(), idx.raw_buffer(), dv.raw_buffer(), cf.raw_buffer(), dn.raw_buffer(),
           o.raw_buffer());
        syncOut(o);
    });

    const double fresh_meta_dev = bestMs(10, [&] {
        Runtime::Buffer<int32_t> i2(outputs);
        Runtime::Buffer<float> d2(outputs), c2(taps, kFarrowOrder + 1), n2(kFarrowOrder + 1);
        std::memcpy(i2.data(), idxd.data(), sizeof(int32_t) * idxd.size());
        std::memcpy(d2.data(), devd.data(), sizeof(float) * devd.size());
        std::memcpy(c2.data(), coefd.data(), sizeof(float) * coefd.size());
        std::memcpy(n2.data(), dend.data(), sizeof(float) * dend.size());
        fn(x.raw_buffer(), i2.raw_buffer(), d2.raw_buffer(), c2.raw_buffer(), n2.raw_buffer(),
           out.raw_buffer());
        syncOut(out);
    });

    const double api_like = bestMs(10, [&] {
        Runtime::Buffer<int32_t> i2(outputs);
        Runtime::Buffer<float> d2(outputs), c2(taps, kFarrowOrder + 1), n2(kFarrowOrder + 1);
        Runtime::Buffer<float> o(outputs);
        std::memcpy(i2.data(), idxd.data(), sizeof(int32_t) * idxd.size());
        std::memcpy(d2.data(), devd.data(), sizeof(float) * devd.size());
        std::memcpy(c2.data(), coefd.data(), sizeof(float) * coefd.size());
        std::memcpy(n2.data(), dend.data(), sizeof(float) * dend.size());
        fn(x.raw_buffer(), i2.raw_buffer(), d2.raw_buffer(), c2.raw_buffer(), n2.raw_buffer(),
           o.raw_buffer());
        syncOut(o);
    });

    std::printf("taps=%4d outputs=%6d : dev/dev %6.2f  dev/fresh_out %6.2f  "
                "fresh_meta/dev %6.2f  api_like %6.2f ms\n",
                taps, outputs, dev_dev, dev_fresh_out, fresh_meta_dev, api_like);
}

}  // namespace

int main() {
    run(511, 48000);
    run(511, 1);
    run(63, 48000);
    return 0;
}
