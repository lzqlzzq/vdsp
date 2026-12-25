#include <vdsp/fir.hpp>
#include <iostream>

int main() {
    using namespace vdsp::fir;
    using vdsp::Backend;
    for (auto backend : {Backend::Cuda, Backend::Metal, Backend::OpenCL}) {
        if (!vdsp::backend_enabled(backend))
            continue;
        vdsp::Buffer<float> low(256, 300.0f), high(256, 3400.0f);
        vdsp::Buffer<float> x(256, 1.0f);
        x.copy_to_device(backend);
        x |= bandpass(low, high, 16000, 65, 32, Window::Hann, Boundary::Causal);
        x.copy_to_host();
        std::cout << "First result = " << x[0] << '\n';
        return 0;
    }
    return 77;
}
