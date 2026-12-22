#include "reference.hpp"
#include <vdsp/fir.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <future>
#include <iostream>
#include <numbers>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {
using namespace vdsp::fir;
using Halide::Runtime::Buffer;
using vdsp::Backend;
void check(bool ok) {
    if (!ok)
        throw std::runtime_error("FIR assertion failed");
}
void rejects(auto fn) {
    try {
        fn();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("expected invalid_argument");
}
template <class T>
void near(T actual, long double expected) {
    if (!(std::abs(actual - expected) < (sizeof(T) == 4 ? 1e-5L : 1e-12L))) {
        std::cerr << "got " << actual << " expected " << expected << " error " << actual - expected
                  << "\n";
        throw std::runtime_error("reference mismatch");
    }
}
void upload(auto &x, Backend backend) {
    x.set_host_dirty();
    if (backend != Backend::Cpu)
        check(!x.copy_to_device(vdsp::device_interface(backend)));
}
template <class T>
void exercise(Backend backend, int response, int taps, Window window, Boundary boundary, int n,
              int chunk, const std::vector<size_t> &idx) {
    Buffer<T> x(n), a(n), b(n);
    for (int i = 0; i < n; ++i) {
        x(i) = T(.75 * std::sin(i * .23 + .2));
        a(i) = T(1300 + i % 17 * 120);
        b(i) = T(7000 + i % 13 * 372);
    }
    bool packed = idx.size() > 1;
    auto expected = reference::filter(x, a, b, response, taps, chunk, window, boundary, idx);
    upload(x, backend);
    auto host = x.data();
    auto device = x.raw_buffer()->device;
    Buffer<T> y;
    if (response == 0) {
        if (packed) {
            y = lowpass_varlen(x, a, 48000, taps, chunk, window, boundary, idx, backend);
            check(&lowpass_varlen_(x, a, 48000, taps, chunk, window, boundary, idx, backend) == &x);
        } else {
            y = lowpass(x, a, 48000, taps, chunk, window, boundary, backend);
            check(&lowpass_(x, a, 48000, taps, chunk, window, boundary, backend) == &x);
        }
    }
    if (response == 1) {
        if (packed) {
            y = highpass_varlen(x, a, 48000, taps, chunk, window, boundary, idx, backend);
            check(&highpass_varlen_(x, a, 48000, taps, chunk, window, boundary, idx, backend) == &x);
        } else {
            y = highpass(x, a, 48000, taps, chunk, window, boundary, backend);
            check(&highpass_(x, a, 48000, taps, chunk, window, boundary, backend) == &x);
        }
    }
    if (response == 2) {
        if (packed) {
            y = bandpass_varlen(x, a, b, 48000, taps, chunk, window, boundary, idx, backend);
            check(&bandpass_varlen_(x, a, b, 48000, taps, chunk, window, boundary, idx, backend) == &x);
        } else {
            y = bandpass(x, a, b, 48000, taps, chunk, window, boundary, backend);
            check(&bandpass_(x, a, b, 48000, taps, chunk, window, boundary, backend) == &x);
        }
    }
    if (response == 3) {
        if (packed) {
            y = bandstop_varlen(x, a, b, 48000, taps, chunk, window, boundary, idx, backend);
            check(&bandstop_varlen_(x, a, b, 48000, taps, chunk, window, boundary, idx, backend) == &x);
        } else {
            y = bandstop(x, a, b, 48000, taps, chunk, window, boundary, backend);
            check(&bandstop_(x, a, b, 48000, taps, chunk, window, boundary, backend) == &x);
        }
    }
    check(host == x.data() && device == x.raw_buffer()->device);
    if (backend != Backend::Cpu) {
        check(y.device_dirty() && x.device_dirty());
        check(!x.copy_to_host() && !y.copy_to_host());
    }
    for (int i = 0; i < n; ++i) {
        near(y(i), expected[i]);
        near(x(i), expected[i]);
    }
}
template <class T>
void matrix(Backend backend) {
    for (int r = 0; r < 4; ++r)
        for (int w = 0; w < 4; ++w)
            for (int p = 0; p < 5; ++p) {
                for (int k : {3, 4, 15, 63, 64, 127, 512, 4096, 16383, 16384}) {
                    if (r % 2 && k % 2 == 0)
                        continue;
                    int n = k > 127 ? 1 : 151;
                    exercise<T>(backend, r, k, Window(w), Boundary(p), n, 79, {0});
                    if (k <= 127)
                        exercise<T>(backend, r, k, Window(w), Boundary(p), n, 37, {0, 3, 37, 148});
                    else
                        exercise<T>(backend, r, k, Window(w), Boundary(p), 3, 2, {0, 1, 2});
                }
            }
    exercise<T>(backend, 1, 63, Window::Blackman, Boundary::ClampPad, 256, 64, {0, 128});
    exercise<T>(backend, 2, 512, Window::Kaiser, Boundary::ReflectPad, 601, 300, {0, 530});
    exercise<T>(backend, 0, 4096, Window::Hann, Boundary::CircularPad, 19, 64, {0, 1, 6});
}
void waves() {
    // One more distinct row than the 16 MiB double table can hold.
    Buffer<double> x(257), cut(257);
    for (int i = 0; i < 257; ++i) {
        x(i) = std::sin(.31 * i);
        cut(i) = 2000 + i;
    }
    auto y = lowpass(x, cut, 48000, 16384, 1, Window::Kaiser, Boundary::ZeroPad);
    auto packed = lowpass_varlen(x, cut, 48000, 16384, 1, Window::Kaiser, Boundary::ZeroPad, {0, 128});
    cut.fill(2256);
    near(y(256), lowpass(x, cut, 48000, 16384, 257, Window::Kaiser, Boundary::ZeroPad)(256));
    near(packed(256),
         lowpass_varlen(x, cut, 48000, 16384, 257, Window::Kaiser, Boundary::ZeroPad, {0, 128})(256));
}
void validation() {
    Buffer<double> x(11), a(11), b(11);
    x.fill(2);
    a.fill(3);
    b.fill(5);
    for (int k : {0, 1, 2, 16385})
        rejects([&] { lowpass(x, a, 10, k, 4); });
    rejects([&] { highpass(x, a, 10, 4, 4); });
    rejects([&] { bandstop(x, a, b, 10, 4, 4); });
    rejects([&] { bandpass(x, a, a, 10, 4, 4); });
    rejects([&] { bandpass(x, b, a, 10, 4, 4); });
    rejects([&] { lowpass(x, a, 10, 5, 0); });
    rejects([&] { lowpass(x, a, 0, 5, 1); });
    rejects([&] { lowpass(x, a, 10, 5, 1, Window(5)); });
    rejects([&] { lowpass(x, a, 10, 5, 1, Window::Hann, Boundary(5)); });
    rejects([&] { lowpass_varlen(x, a, 10, 5, 1, {0, 0}); });
    rejects([&] { lowpass(x, Buffer<double>(1), 10, 5, 1); });
    rejects([&] { lowpass(x, a, 10, 5, 1, Window::Hann, Boundary::Causal, Backend::Cuda); });
    for (double v :
         {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        a(10) = v;
        rejects([&] { lowpass(x, a, 10, 5, 2); });
    }
    a.fill(1);
    a.set_host_dirty(false);
    a.set_device_dirty();
    rejects([&] { lowpass(x, a, 10, 5, 2); });
    a.set_device_dirty(false);
    for (double lo : {1e-40, 1e8}) {
        a.fill(lo);
        b.fill(2 * lo);
        auto result = bandpass(x, a, b, 10, 31, 4, Window::Hann, Boundary::ReflectPad);
        auto expected =
            reference::filter(x, a, b, 2, 31, 4, Window::Hann, Boundary::ReflectPad, {0}, 10);
        for (int i = 0; i < 11; ++i)
            near(result(i), expected[i]);
    }
    auto y = lowpass(x, x, 10, 9, 3);
    lowpass_(x, x, 10, 9, 3);
    for (int i = 0; i < 11; ++i)
        near(x(i), y(i));
}
} // namespace
int main(int argc, char **argv) {
    if (argc > 1 && std::string_view(argv[1]) == "--gpu") {
        bool ran = false;
        for (auto b : {Backend::Cuda, Backend::Metal, Backend::OpenCL})
            if (vdsp::backend_enabled(b)) {
                Buffer<float> host(5);
                host.fill(1);
                rejects([&] { lowpass(host, host, 10, 5, 2, Window::Hann, Boundary::Causal, b); });
                matrix<float>(b);
                ran = true;
            }
        return ran ? 0 : 77;
    }
    validation();
    waves();
    auto future = std::async(std::launch::async, [] { matrix<float>(Backend::Cpu); });
    matrix<double>(Backend::Cpu);
    future.get();
}
