#include <vdsp/vdsp.hpp>
#include <iostream>

int main() {
    vdsp::Buffer<double> x(256, 1.0), cut(256);
    for (std::size_t i = 0; i < 256; ++i)
        cut[i] = 1000.0 + 4.0 * static_cast<double>(i);
    auto y = (x | vdsp::fir::lowpass(cut, 48000, 63, 32) |
              vdsp::biquad::lowpass(cut, 48000, 0.707, 32)).eval();
    std::cout << y[255] << '\n';
}
