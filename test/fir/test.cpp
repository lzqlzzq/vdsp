#include "reference.hpp"
#include "../../src/fir/wave.hpp"
#include <vdsp/fir.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <future>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string_view>

namespace {
using namespace vdsp::fir;
using vdsp::Backend;
using vdsp::Buffer;
using vdsp::PackedBuffer;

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
template <class T>
void exercise(Backend backend, int response, int taps, Window window, Boundary boundary, int n,
              int chunk, const std::vector<size_t> &idx) {
    Buffer<T> x(static_cast<std::size_t>(n)), a(static_cast<std::size_t>(n)),
        b(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        x[i] = T(.75 * std::sin(i * .23 + .2));
        a[i] = T(1300 + i % 17 * 120);
        b[i] = T(7000 + i % 13 * 372);
    }
    const bool packed = idx.size() > 1;
    const auto expected = reference::filter(x, a, b, response, taps, chunk, window, boundary, idx);
    if (backend != Backend::Cpu) x.copy_to_device(backend);

    auto runCase = [&](auto allocate, auto update) {
        if (packed) {
            PackedBuffer<T> px(std::move(x), idx);
            auto *hostPtr = px.buffer().data();
            auto py = allocate(px);
            check(&update(px) == &px);
            check(hostPtr == px.buffer().data());
            if (backend != Backend::Cpu) {
                check(py.buffer().device_dirty() && px.buffer().device_dirty());
                py.copy_to_host();
                px.copy_to_host();
            }
            for (int i = 0; i < n; ++i) {
                near(py.buffer()[i], expected[i]);
                near(px.buffer()[i], expected[i]);
            }
        } else {
            auto *hostPtr = x.data();
            auto y = allocate(x);
            check(&update(x) == &x);
            check(hostPtr == x.data());
            if (backend != Backend::Cpu) {
                check(y.device_dirty() && x.device_dirty());
                y.copy_to_host();
                x.copy_to_host();
            }
            for (int i = 0; i < n; ++i) {
                near(y[i], expected[i]);
                near(x[i], expected[i]);
            }
        }
    };

    if (response == 0) runCase([&](const auto &v) { return lowpass(v, a, 48000, taps, chunk, window, boundary, backend); },
                [&](auto &v) -> auto & { return lowpass_(v, a, 48000, taps, chunk, window, boundary); });
    if (response == 1) runCase([&](const auto &v) { return highpass(v, a, 48000, taps, chunk, window, boundary, backend); },
                [&](auto &v) -> auto & { return highpass_(v, a, 48000, taps, chunk, window, boundary); });
    if (response == 2) runCase([&](const auto &v) { return bandpass(v, a, b, 48000, taps, chunk, window, boundary, backend); },
                [&](auto &v) -> auto & { return bandpass_(v, a, b, 48000, taps, chunk, window, boundary); });
    if (response == 3) runCase([&](const auto &v) { return bandstop(v, a, b, 48000, taps, chunk, window, boundary, backend); },
                [&](auto &v) -> auto & { return bandstop_(v, a, b, 48000, taps, chunk, window, boundary); });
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
static_assert(vdsp::detail::max_wave_samples(true) == 715827883 - 1);
static_assert(vdsp::detail::max_wave_samples(false) == std::numeric_limits<int>::max());

void gpuWaves(Backend backend) {
    // Four full float tables reach 64 MiB. Wave five must run after the drain.
    constexpr int n = 2049;
    PackedBuffer<float> px(Buffer<float>(n, 1.f), {0, 1024});
    Buffer<float> cut(n);
    for (int i = 0; i < n; ++i) cut[i] = 2000.f + i;
    px.copy_to_device(backend);
    auto y = lowpass(px, cut, 48000, 16384, 1, Window::Kaiser, Boundary::ClampPad);
    y.copy_to_host();
    for (int i : {0, 511, 512, 1023, 1024, 2047, 2048}) near(y.buffer()[i], 1.0);
}

void waves() {
    // One more distinct row than the 16 MiB double table can hold.
    Buffer<double> x(257), cut(257);
    for (int i = 0; i < 257; ++i) {
        x[i] = std::sin(.31 * i);
        cut[i] = 2000 + i;
    }
    auto y = lowpass(x, cut, 48000, 16384, 1, Window::Kaiser, Boundary::ZeroPad);
    PackedBuffer<double> px(x, {0, 128});
    auto packed = lowpass(px, cut, 48000, 16384, 1, Window::Kaiser, Boundary::ZeroPad);
    cut.fill(2256);
    near(y[256], lowpass(x, cut, 48000, 16384, 257, Window::Kaiser, Boundary::ZeroPad)[256]);
    near(packed.buffer()[256],
         lowpass(px, cut, 48000, 16384, 257, Window::Kaiser, Boundary::ZeroPad).buffer()[256]);
}
void validation() {
    Buffer<double> x(11, 2.0), a(11, 3.0), b(11, 5.0);
    for (int k : {0, 1, 2, 16385})
        rejects([&] { (void)lowpass(x, a, 10, k, 4); });
    rejects([&] { (void)highpass(x, a, 10, 4, 4); });
    rejects([&] { (void)bandstop(x, a, b, 10, 4, 4); });
    rejects([&] { (void)bandpass(x, a, a, 10, 4, 4); });
    rejects([&] { (void)bandpass(x, b, a, 10, 4, 4); });
    rejects([&] { (void)lowpass(x, a, 10, 5, 0); });
    rejects([&] { (void)lowpass(x, a, 0, 5, 1); });
    for (int value : {5, 256, 257, -1, -256}) {
        rejects([&] { (void)lowpass(x, a, 10, 5, 1, Window(value)); });
        rejects([&] { (void)lowpass(x, a, 10, 5, 1, Window::Hann, Boundary(value)); });
    }
    rejects([&] { (void)PackedBuffer<double>(x, {0, 0}); });
    rejects([&] { (void)lowpass(x, Buffer<double>(1, 3.0), 10, 5, 1); });
    rejects([&] { (void)lowpass(x, a, 10, 5, 1, Window::Hann, Boundary::Causal, Backend::Cuda); });
    for (double v :
         {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        a[10] = v;
        rejects([&] { (void)lowpass(x, a, 10, 5, 2); });
    }
    a.fill(1);
    for (double lo : {1e-40, 1e8}) {
        a.fill(lo);
        b.fill(2 * lo);
        auto result = bandpass(x, a, b, 10, 31, 4, Window::Hann, Boundary::ReflectPad);
        auto expected =
            reference::filter(x, a, b, 2, 31, 4, Window::Hann, Boundary::ReflectPad, {0}, 10);
        for (int i = 0; i < 11; ++i)
            near(result[i], expected[i]);
    }
    PackedBuffer<double> batch(x, {0, 4}), top(Buffer<double>(11, 4.), {0, 4});
    PackedBuffer<double> bad(x, {0, 5});
    rejects([&] { (void)bandpass(batch, bad, top, 10, 9, 3); });
    rejects([&] { (void)bandstop_(batch, batch.buffer(), bad, 10, 9, 3); });
    auto expected = bandpass(batch, batch.buffer(), top, 10, 9, 3);
    auto *data = batch.buffer().data();
    check(&bandpass_(batch, batch, top, 10, 9, 3) == &batch);
    check(batch.buffer().data() == data);
    for (int i = 0; i < 11; ++i) near(batch.buffer()[i], expected.buffer()[i]);
    auto views = top.unpack(true);
    for (auto &v : views) v.set_host_dirty(false);
    auto single = lowpass(views[0], views[0], 10, 9, 3);
    lowpass_(views[0], views[0], 10, 9, 3);
    check(views[0].host_dirty() && !views[1].host_dirty());
    for (int i = 0; i < 4; ++i) near(top.buffer()[i], single[i]);
    auto y = lowpass(x, x, 10, 9, 3);
    lowpass_(x, x, 10, 9, 3);
    for (int i = 0; i < 11; ++i)
        near(x[i], y[i]);
}
} // namespace
int main(int argc, char **argv) {
    if (argc > 1 && std::string_view(argv[1]) == "--gpu") {
        bool ran = false;
        for (auto b : {Backend::Cuda, Backend::Metal, Backend::OpenCL})
            if (vdsp::backend_enabled(b)) {
                Buffer<float> host(5, 1.0f);
                rejects([&] { (void)lowpass(host, host, 10, 5, 2, Window::Hann, Boundary::Causal, b); });
                host.copy_to_device(b);
                auto cpu = lowpass(host, host, 10, 5, 2, Window::Hann, Boundary::Causal, Backend::Cpu);
                check(!cpu.has_device_allocation());
                rejects([&] { lowpass_(host, host, 10, 5, 2, Window::Hann, Boundary::Causal, Backend::Cpu); });
                matrix<float>(b);
                gpuWaves(b);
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
