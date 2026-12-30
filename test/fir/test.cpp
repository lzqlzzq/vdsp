#include "reference.hpp"
#include "../fixtures.hpp"
#include "numerical.hpp"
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
            check(py.size() == expected.size() && px.size() == expected.size());
            check(py.indices() == idx && px.indices() == idx);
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
            check(y.size() == expected.size() && x.size() == expected.size());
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
void long_filter(Backend backend, int taps, Boundary pad, const std::array<double, 6> &expected) {
    const int n = taps + 33;
    Buffer<T> x(n), cut(n, T(3000));
    for (int i = 0; i < n; ++i) x[i] = T((i * 37 % 67 - 33) / 64.);
    if (backend != Backend::Cpu) x.copy_to_device(backend);
    auto y = lowpass(x, cut, 48000, taps, n, Window::Hamming, pad);
    check(y.size() == x.size());
    if (backend != Backend::Cpu) {
        check(y.device_dirty());
        y.copy_to_host();
    }
    const int first = pad == Boundary::Causal ? taps - 1 : taps / 2;
    const int positions[] = {0, first - 1, first, first + 17, first + 33, n - 1};
    for (std::size_t j = 0; j < expected.size(); ++j) near(y[positions[j]], expected[j]);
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
    long_filter<T>(backend, 16383, Boundary::ReflectPad, numerical::long_odd);
    long_filter<T>(backend, 16384, Boundary::CircularPad, numerical::long_even);
    long_filter<T>(backend, 16383, Boundary::Causal, numerical::long_causal);
    long_filter<T>(backend, 16384, Boundary::ZeroPad, numerical::long_zero);
    for (int k : {16383, 16384}) {
        for (auto pad : {Boundary::Causal, Boundary::ZeroPad, Boundary::ReflectPad, Boundary::CircularPad})
            exercise<T>(backend, 0, k, Window::Hamming, pad, 22, 32, {0, 2, 5});
    }
    exercise<T>(backend, 1, 63, Window::Blackman, Boundary::ClampPad, 256, 64, {0, 128});
    exercise<T>(backend, 2, 512, Window::Kaiser, Boundary::ReflectPad, 601, 300, {0, 530});
    exercise<T>(backend, 0, 4096, Window::Hann, Boundary::CircularPad, 19, 64, {0, 1, 6});
}

template <class T>
const Buffer<T> &verify_output(auto &y, Backend backend, const std::vector<std::size_t> &indices,
                               const auto &expected) {
    auto &data = [&]() -> Buffer<T> & {
        if constexpr (requires { y.buffer(); }) {
            check(y.indices() == indices);
            return y.buffer();
        } else {
            return y;
        }
    }();
    check(data.size() == expected.size());
    if (backend != Backend::Cpu) {
        check(data.device_dirty());
        data.copy_to_host();
    }
    for (std::size_t i = 0; i < data.size(); ++i) near(data[i], expected[i]);
    return data;
}

template <class T>
void waves(Backend backend, int rows, bool packed, const std::array<double, 3> &samples) {
    // A 16 MiB table holds 256 double or 512 float rows. Four full GPU tables
    // force a drain. Leave six distinct two-sample chunks after the rollover.
    constexpr int taps = 16384;
    const int n = (rows + 6) * 2;
    Buffer<T> x(n), cut(n);
    for (int i = 0; i < n; ++i) {
        x[i] = T((i * 37 % 67 - 33) / 64.);
        cut[i] = T(500 + (i * 251) % 16001);
    }
    std::vector<std::size_t> starts{0};
    if (packed) starts.push_back(rows);
    const auto expected = reference::filter(x, cut, cut, 0, taps, 2, Window::Kaiser,
                                            Boundary::ZeroPad, starts);
    if (backend != Backend::Cpu) x.copy_to_device(backend);
    auto run = [&](auto &input) {
        auto out = lowpass(input, cut, 48000, taps, 2, Window::Kaiser, Boundary::ZeroPad);
        lowpass_(input, cut, 48000, taps, 2, Window::Kaiser, Boundary::ZeroPad);
        const auto &data = verify_output<T>(out, backend, starts, expected);
        verify_output<T>(input, backend, starts, expected);
        near(data[2 * rows - 1], samples[0]);
        near(data[2 * rows], samples[1]);
        near(data[n - 1], samples[2]);
    };
    if (packed) {
        PackedBuffer<T> px(std::move(x), starts);
        run(px);
    } else {
        run(x);
    }
}

template <class T>
void scipy_bandpass(Backend backend) {
    Buffer<T> constant(11, T(2)), impulse(11, T(0));
    impulse[3] = T(1);
    if (backend != Backend::Cpu) {
        constant.copy_to_device(backend);
        impulse.copy_to_device(backend);
    }
    auto run = [&](double lo, double hi, const auto &expected) {
        Buffer<T> low(11, T(lo)), high(11, T(hi));
        auto dc = bandpass(constant, low, high, 10, 31, 4, Window::Hann, Boundary::ReflectPad);
        auto response = bandpass(impulse, low, high, 10, 31, 4, Window::Hann, Boundary::ReflectPad);
        check(dc.size() == 11 && response.size() == 11);
        if (backend != Backend::Cpu) {
            check(dc.device_dirty() && response.device_dirty());
            dc.copy_to_host();
            response.copy_to_host();
        }
        for (std::size_t i = 0; i < response.size(); ++i) {
            near(dc[i], expected[0]);
            near(response[i], expected[i + 1]);
        }
    };
    run(1e-40, 2e-40, numerical::band_floor);
    run(1e-35, 2e-35, numerical::band_floor);
    run(1, 2, numerical::band_ordinary);
    run(1e8, 2e8, numerical::band_ceiling);
    run(1, 1.0000005, numerical::band_close);
}

template <class T>
void scipy_packed(Backend backend) {
    using namespace numerical;
    PackedBuffer<T> a(input<T>(low), starts), b(input<T>(high), starts);
    auto run = [&](const auto &expected, auto allocate, auto update) {
        PackedBuffer<T> x(input<T>(samples), starts);
        if (backend != Backend::Cpu) x.copy_to_device(backend);
        auto y = allocate(x);
        check(&update(x) == &x);
        verify_output<T>(y, backend, starts, expected);
        verify_output<T>(x, backend, starts, expected);
    };
    run(fir_low,
        [&](auto &x) { return lowpass(x, a, 48000, 64, 4, Window::Kaiser, Boundary::CircularPad); },
        [&](auto &x) -> auto & {
            return lowpass_(x, a, 48000, 64, 4, Window::Kaiser, Boundary::CircularPad);
        });
    run(fir_high, [&](auto &x) { return highpass(x, a, 48000, 15, 4, Window::Hamming); },
        [&](auto &x) -> auto & { return highpass_(x, a, 48000, 15, 4, Window::Hamming); });
    auto bands = [&](const auto &lo, const auto &hi) {
        run(fir_pass,
            [&](auto &x) {
                return bandpass(x, lo, hi, 48000, 4, 4, Window::Blackman, Boundary::ZeroPad);
            },
            [&](auto &x) -> auto & {
                return bandpass_(x, lo, hi, 48000, 4, 4, Window::Blackman, Boundary::ZeroPad);
            });
        run(fir_stop,
            [&](auto &x) {
                return bandstop(x, lo, hi, 48000, 31, 4, Window::Hann, Boundary::ClampPad);
            },
            [&](auto &x) -> auto & {
                return bandstop_(x, lo, hi, 48000, 31, 4, Window::Hann, Boundary::ClampPad);
            });
    };
    bands(a, b);
    bands(a.buffer(), b);
    bands(a, b.buffer());
    bands(a.buffer(), b.buffer());

    PackedBuffer<T> x(input<T>(samples), starts);
    if (backend != Backend::Cpu) x.copy_to_device(backend);
    const Buffer<T> huge(x.size(), T(1e8)), upper(x.size(), T(2e8)), tiny(x.size(), T(1e-35));
    auto lp = lowpass(x, huge, 48000, 15, 4, Window::Hann, Boundary::ReflectPad);
    auto hp = highpass(x, tiny, 48000, 15, 4, Window::Hann, Boundary::ReflectPad);
    auto stop = bandstop(x, huge, upper, 48000, 15, 4, Window::Hann, Boundary::ReflectPad);
    verify_output<T>(lp, backend, starts, fir_low_max);
    verify_output<T>(hp, backend, starts, fir_high_min);
    verify_output<T>(stop, backend, starts, fir_stop_max);
}

template <class T>
void overlap(Backend backend) {
    std::vector<T> storage(34);
    for (int i = 0; i < 34; ++i) storage[i] = T(1 + i % 7);
    Buffer<T> x(storage.data(), 33, true), cut(storage.data() + 1, 33, true);
    const auto expected = reference::filter(x, cut, cut, 0, 15, 4, Window::Hann,
                                            Boundary::ReflectPad, {0}, 32);
    if (backend != Backend::Cpu) x.copy_to_device(backend);
    lowpass_(x, cut, 32, 15, 4, Window::Hann, Boundary::ReflectPad);
    verify_output<T>(x, backend, {}, expected);
}

void residency(Backend backend) {
    Buffer<double> wide(5, 1.);
    wide.copy_to_device(backend);
    rejects([&] { (void)lowpass(wide, wide, 10, 5, 2, Window::Hann, Boundary::Causal, backend); });
    Buffer<float> x(5, 1.f), cut(5, 2.f);
    x.copy_to_device(backend);
    auto y = lowpass(x, cut, 10, 5, 2, Window::Hann, Boundary::ClampPad);
    check(y.device_dirty());
    rejects([&] { (void)lowpass(y, cut, 10, 5, 2, Window::Hann, Boundary::Causal, Backend::Cpu); });
    rejects([&] { (void)lowpass(x, y, 10, 5, 2); });
    auto twice = lowpass(y, cut, 10, 5, 2, Window::Hann, Boundary::ClampPad);
    verify_output<float>(twice, backend, {}, std::array{1., 1., 1., 1., 1.});
}

template <class T>
void validation() {
    Buffer<T> x(11, 2.0), a(11, 3.0), b(11, 5.0);
    for (int k : {0, 1, 2, 16385})
        rejects([&] { (void)lowpass(x, a, 10, k, 4); });
    rejects([&] { (void)highpass(x, a, 10, 4, 4); });
    rejects([&] { (void)bandstop(x, a, b, 10, 4, 4); });
    rejects([&] { (void)bandpass(x, a, a, 10, 4, 4); });
    rejects([&] { (void)bandpass(x, b, a, 10, 4, 4); });
    rejects([&] { (void)lowpass(x, a, 10, 5, 0); });
    rejects([&] { (void)lowpass(x, a, 10, 5, std::size_t(INT32_MAX) + 1); });
    for (double sf : {0., -1., std::numeric_limits<double>::denorm_min(),
                      std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        rejects([&] { (void)lowpass(x, a, sf, 5, 1); });
    for (int value : {5, 256, 257, -1, -256}) {
        rejects([&] { (void)lowpass(x, a, 10, 5, 1, Window(value)); });
        rejects([&] { (void)lowpass(x, a, 10, 5, 1, Window::Hann, Boundary(value)); });
    }
    rejects([&] { (void)PackedBuffer<T>(x, {0, 0}); });
    rejects([&] { (void)lowpass(x, Buffer<T>(1, 3.0), 10, 5, 1); });
    rejects([&] { (void)lowpass(x, a, 10, 5, 1, Window::Hann, Boundary::Causal, Backend::Cuda); });
    for (double v :
         {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        b[10] = T(v);
        rejects([&] { (void)bandpass(x, a, b, 10, 5, 2); });
        a[10] = T(v);
        rejects([&] { (void)lowpass(x, a, 10, 5, 2); });
        a[10] = T(3);
    }
    for (T v : {T(2), T(3)}) {
        b[10] = v;
        rejects([&] { (void)bandstop(x, a, b, 10, 5, 2); });
    }
    PackedBuffer<T> batch(x, {0, 4}), top(Buffer<T>(11, 4.), {0, 4});
    PackedBuffer<T> bad(x, {0, 5});
    rejects([&] { (void)bandpass(batch, bad, top, 10, 9, 3); });
    rejects([&] { (void)bandstop_(batch, batch.buffer(), bad, 10, 9, 3); });
    auto expected = bandpass(batch, batch.buffer(), top, 10, 9, 3);
    auto *data = batch.buffer().data();
    check(&bandpass_(batch, batch, top, 10, 9, 3) == &batch);
    check(batch.buffer().data() == data);
    check(expected.size() == 11 && batch.size() == 11 && expected.indices() == batch.indices());
    for (int i = 0; i < 11; ++i) near(batch.buffer()[i], expected.buffer()[i]);
    auto views = top.unpack(true);
    for (auto &v : views) v.set_host_dirty(false);
    auto single = lowpass(views[0], views[0], 10, 9, 3);
    lowpass_(views[0], views[0], 10, 9, 3);
    check(views[0].host_dirty() && !views[1].host_dirty());
    check(single.size() == 4);
    for (int i = 0; i < 4; ++i) near(top.buffer()[i], single[i]);
    auto y = lowpass(x, x, 10, 9, 3);
    lowpass_(x, x, 10, 9, 3);
    check(y.size() == x.size() && x.size() == 11);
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
                residency(b);
                overlap<float>(b);
                scipy_bandpass<float>(b);
                scipy_packed<float>(b);
                waves<float>(b, 2048, true, numerical::wave_2048);
                ran = true;
            }
        return ran ? 0 : 77;
    }
    validation<float>();
    validation<double>();
    overlap<float>(Backend::Cpu);
    overlap<double>(Backend::Cpu);
    scipy_bandpass<float>(Backend::Cpu);
    scipy_bandpass<double>(Backend::Cpu);
    scipy_packed<float>(Backend::Cpu);
    scipy_packed<double>(Backend::Cpu);
    waves<double>(Backend::Cpu, 256, false, numerical::wave_256);
    waves<double>(Backend::Cpu, 256, true, numerical::wave_256_packed);
    waves<float>(Backend::Cpu, 512, true, numerical::wave_512);
    auto future = std::async(std::launch::async, [] { matrix<float>(Backend::Cpu); });
    matrix<double>(Backend::Cpu);
    future.get();
}
