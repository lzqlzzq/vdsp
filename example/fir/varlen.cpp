#include <vdsp/fir.hpp>
#include <iostream>

int main() {
    vdsp::PackedBuffer<float> x(vdsp::Buffer<float>(256, 1.0f), {0, 123});
    vdsp::Buffer<float> cut(256, 4000.0f);
    x |= vdsp::fir::highpass(cut, 48000, 31, 64);
    std::cout << x.buffer()[123] << '\n';
}
