#include "checked_kernels.hpp"
#include <vdsp/pipeline.hpp>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using vdsp::Backend;
using vdsp::Buffer;

void check(bool condition) {
    if (!condition) throw std::runtime_error("pipeline check failed");
}

void reject(const auto &call) {
    try { call(); }
    catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("expected invalid_argument");
}

template<vdsp::Sample T>
void exercise(Backend backend) {
    constexpr int n = 8201;
    Buffer<T> x(n), w(n), y(n, T(0));
    for (int i = 0; i < n; ++i) {
        x[i] = static_cast<T>(std::cos(0.01 * i) * 3.0);
        w[i] = static_cast<T>(0.5 - 0.5 * std::cos(0.034 * i));
    }
    auto run = [&](Buffer<T> &dst) -> auto & {
        return vdsp::run_pipeline(backend, vdsp::kernels::checked_clip<T>, dst, x, w, 1.75f);
    };
    std::vector<T> data(n + 1, T(1));
    Buffer<T> head(data.data(), n, true), tail(data.data() + 1, n, true);
    if (backend != Backend::Cpu) {
        reject([&] { run(y); });
        x.copy_to_device(backend);
        w.copy_to_device(backend);
        reject([&] { run(y); });
        y.copy_to_device(backend);
        head.copy_to_device(backend);
        tail.copy_to_device(backend);
        Buffer<double> wide(n, 1.);
        wide.copy_to_device(backend);
        const auto clip = vdsp::kernels::checked_clip<float>;
        reject([&] { vdsp::run_pipeline(backend, clip, y, wide, w, 1.75f); });
        reject([&] { vdsp::run_pipeline(backend, clip, wide, x, w, 1.75f); });
        x.set_host_dirty(true);
        reject([&] { run(y); });
        x.copy_to_device(backend);
    } else {
        y.set_host_dirty(false);
        Buffer<T> shortOutput(n - 1);
        bool caught = false;
        try { run(shortOutput); }
        catch (const std::runtime_error &) { caught = true; }
        check(caught);
    }
    reject([&] {
        vdsp::run_pipeline(backend, vdsp::kernels::checked_clip<T>, tail, head, w, 1.75f);
    });
    reject([&] { run(x); });
    reject([&] { run(w); });
    const auto *ptr = y.data();
    check(&run(y) == &y && y.data() == ptr);
    check(y.host_dirty() == (backend == Backend::Cpu));
    check(y.device_dirty() == (backend != Backend::Cpu));
    if (backend != Backend::Cpu) {
        reject([&] {
            vdsp::run_pipeline(Backend::Cpu, vdsp::kernels::checked_clip<T>, y, x, w, 1.75f);
        });
        y.copy_to_host();
    }
    for (int i = 0; i < n; ++i) {
        const double z = 1.75 * x[i] * w[i];
        check(std::abs(y[i] - z / (1 + std::abs(z))) < (sizeof(T) == 4 ? 1e-6 : 1e-12));
    }
}
}  // namespace

int main(int argc, char **argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--gpu") {
        bool tested = false;
        for (auto backend : {Backend::Metal, Backend::Cuda, Backend::OpenCL}) {
            if (!vdsp::backend_enabled(backend)) continue;
            exercise<float>(backend);
            tested = true;
        }
        if (!tested) {
            std::cout << "SKIP: no GPU backend built\n";
            return 77;
        }
    } else {
        exercise<float>(Backend::Cpu);
        exercise<double>(Backend::Cpu);
    }
}
