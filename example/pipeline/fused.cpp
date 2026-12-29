#include "fused_kernels.hpp"
#include <vdsp/pipeline.hpp>

#include <cmath>
#include <iostream>

int main() {
    constexpr int n = 4099;
    vdsp::Buffer<float> x(n), window(n), y(n);
    for (int i = 0; i < n; ++i) {
        x[i] = std::sin(0.07 * i);
        window[i] = static_cast<float>(i) / (n - 1);
    }
    vdsp::run_pipeline(vdsp::Backend::Cpu, vdsp::kernels::fused_clip<float>, y, x, window, 2.0f);
    for (int i = 0; i < n; ++i) {
        const double value = 2.0 * x[i] * window[i];
        if (!(std::abs(y[i] - value / (1 + std::abs(value))) < 1e-6)) return 1;
    }
    std::cout << "Verified " << n << " windowed and clipped samples.\n";
}
