#include <vdsp/vdsp.hpp>

#include <cmath>
#include <cstdio>

int main() {
    vdsp::Buffer<double> x(1025, 0.0);
    x[512] = 1.0;
    constexpr double lowpass[]{0.25, 0.5, 0.25, 1, 0, 0};
    auto causal = vdsp::iir::sosfilt(x, lowpass);
    auto zeroPhase = vdsp::iir::filtfilt(x, lowpass);
    std::printf("Center samples: causal %.3f, zero phase %.3f\n", causal[512], zeroPhase[512]);
    return std::abs(zeroPhase[512] - 0.375) < 1e-12 && causal[512] == 0.25 ? 0 : 1;
}
