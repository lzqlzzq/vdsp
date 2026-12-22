#include <vdsp/fir.hpp>
#include <iostream>

int main() {
    using namespace vdsp::fir;
    using vdsp::Backend;
    for (auto backend : {Backend::Cuda, Backend::Metal, Backend::OpenCL}) {
        if (!vdsp::backend_enabled(backend))
            continue;
        Halide::Runtime::Buffer<float> low(256), high(256);
        low.fill(300);
        high.fill(3400);
        Halide::Runtime::Buffer<float> x(256);
        x.fill(1);
        x.set_host_dirty();
        if (x.copy_to_device(vdsp::device_interface(backend)))
            return 1;
        bandpass_(x, low, high, 16000, 65, 32, Window::Hann, Boundary::Causal, backend);
        if (x.copy_to_host())
            return 1;
        std::cout << "First result = " << x(0) << '\n';
        return 0;
    }
    return 77;
}
