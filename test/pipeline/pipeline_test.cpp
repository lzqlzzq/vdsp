#include "checked_kernels.hpp"
#include <vdsp/pipeline.hpp>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using vdsp::Backend;
using vdsp::Buffer;

void check(bool condition) {
    if (!condition) throw std::runtime_error("pipeline check failed");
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
    auto reject = [&](Buffer<T> &dst) {
        try { run(dst); }
        catch (const std::invalid_argument &) { return; }
        throw std::runtime_error("expected invalid_argument");
    };
    if (backend != Backend::Cpu) {
        reject(y);
        x.copy_to_device(backend);
        w.copy_to_device(backend);
        reject(y);
        y.copy_to_device(backend);
    } else {
        y.set_host_dirty(false);
        Buffer<T> shortOutput(n - 1);
        bool caught = false;
        try { run(shortOutput); }
        catch (const std::runtime_error &) { caught = true; }
        check(caught);
    }
    reject(x);
    reject(w);
    const auto *ptr = y.data();
    check(&run(y) == &y && y.data() == ptr);
    check(y.host_dirty() == (backend == Backend::Cpu));
    check(y.device_dirty() == (backend != Backend::Cpu));
    if (backend != Backend::Cpu) y.copy_to_host();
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
