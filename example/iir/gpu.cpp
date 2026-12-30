#include <vdsp/vdsp.hpp>

#include <cmath>
#include <cstdio>

int main() {
    using vdsp::Backend;
    for (auto device : {Backend::Cuda, Backend::Metal, Backend::OpenCL}) {
        if (!vdsp::backend_enabled(device)) continue;
        vdsp::Buffer<float> x(8192, 1.0f);
        x.copy_to_device(device);
        auto y = vdsp::iir::dc_blocker(x);
        if (!y.device_dirty()) return 1;
        y.copy_to_host();
        std::printf("DC response: %.6f to %.6f\n", y[0], y[8191]);
        return y[0] == 1 && std::abs(y[8191]) < 1e-4f ? 0 : 1;
    }
    std::puts("No GPU backend was built.");
    return 77;
}
