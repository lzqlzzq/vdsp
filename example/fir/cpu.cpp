#include <vdsp/fir.hpp>
#include <iostream>
int main() {
    Halide::Runtime::Buffer<double> x(256), cut(256);
    x.fill(1);
    for (int i = 0; i < 256; ++i)
        cut(i) = 1000 + 4 * i;
    auto y = vdsp::fir::lowpass(x, cut, 48000, 63, 32);
    std::cout << y(255) << '\n';
}
