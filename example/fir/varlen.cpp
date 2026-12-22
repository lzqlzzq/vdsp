#include <vdsp/fir.hpp>
#include <iostream>
int main() {
    Halide::Runtime::Buffer<float> x(256), cut(256);
    x.fill(1);
    cut.fill(4000);
    vdsp::fir::highpass_varlen_(x, cut, 48000, 31, 64, {0, 123});
    std::cout << x(123) << '\n';
}
