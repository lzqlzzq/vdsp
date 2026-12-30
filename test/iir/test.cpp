#include "reference.hpp"
#include "../fixtures.hpp"
#include "numerical.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace {
using namespace vdsp::iir;
using vdsp::Backend;
using vdsp::Buffer;
using vdsp::PackedBuffer;
using reference::Samples;
using Starts = std::vector<std::size_t>;

void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

void rejects(auto call) {
    try {
        call();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("expected invalid_argument");
}

template<typename S> decltype(auto) data(S &v) {
    if constexpr (requires { v.buffer(); }) return v.buffer();
    else return (v);
}

template<typename T>
Buffer<T> signal(int n) {
    Buffer<T> x(n);
    std::mt19937 gen(789);
    std::uniform_real_distribution<double> noise(-0.25, 0.25);
    for (int i = 0; i < n; ++i)
        x[i] = static_cast<T>(noise(gen) + 0.4 * std::sin(0.028 * i) + 0.1);
    return x;
}

Samples each(const auto &x, auto filter) {
    Starts starts{0};
    if constexpr (requires { x.indices(); }) starts = x.indices();
    starts.push_back(x.size());
    Samples expected;
    for (std::size_t i = 1; i < starts.size(); ++i) {
        Samples part(data(x).begin() + starts[i - 1], data(x).begin() + starts[i]);
        filter(part);
        expected.insert(expected.end(), part.begin(), part.end());
    }
    return expected;
}

double error(const auto &got, const Samples &expected) {
    check(got.size() == expected.size(), "wrong length");
    double diff = 0, power = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - expected[i];
        diff += d * d;
        power += expected[i] * expected[i];
    }
    return std::sqrt(diff / std::max(power, 1e-300));
}

enum Metric { Sos, Extreme, Phase, Pre, De, Block, Count };
constexpr std::array names{"sos", "extreme", "filtfilt", "pre", "de", "block"};
constexpr std::array thresholds{1e-12, 1e-10, 1e-11, 1e-13, 1e-13, 1e-13};

template<typename T>
struct Suite {
    Backend backend;
    std::array<double, Count> worst{};
    bool cpu() const { return backend == Backend::Cpu; }

    void compare(Metric metric, const auto &result, const Samples &ref) {
        const double err = error(data(result), ref);
        const double limit = !cpu() ? 1e-4 : std::same_as<T, float> ? 1e-6 : thresholds[metric];
        if (!(err < limit)) {
            std::fprintf(stderr, "%s f%zu n=%zu relative RMS %.12g >= %.4g\n",
                         names[metric], sizeof(T) * 8, ref.size(), err, limit);
            throw std::runtime_error("accuracy gate");
        }
        worst[metric] = std::max(worst[metric], err);
    }

    template<typename S>
    void both(Metric metric, S x, const Samples &ref, auto allocate, auto update) {
        Starts starts;
        if constexpr (requires { x.indices(); }) starts = x.indices();
        if (!cpu()) x.copy_to_device(backend);
        const auto *original = data(x).data();
        auto y = allocate(x);
        check(&update(x) == &x && data(x).data() == original, "in-place identity");
        for (auto *v : {&x, &y}) {
            if constexpr (requires { x.indices(); }) check(v->indices() == starts, "indices");
            check(v->backend() == backend && data(*v).device_dirty() == !cpu() &&
                      data(*v).host_dirty() == cpu(), "residency or dirty flags");
            if (!cpu()) v->copy_to_host();
            compare(metric, *v, ref);
        }
    }

    void causal(const auto &input, const Samples &rows, Metric metric = Sos) {
        const auto ref = each(input, [&](auto &v) { reference::serial(v, rows, false); });
        both(metric, input, ref, [&](auto &x) { return sosfilt(x, rows, backend); },
             [&](auto &x) -> auto & { return sosfilt_(x, rows); });
    }

    void phase(const auto &input, const Samples &rows, Padding mode, std::size_t referencePad,
               std::optional<std::size_t> pad = {}) {
        const auto ref = each(input, [&](auto &v) {
            v = reference::zero_phase(v, rows, mode, referencePad);
        });
        both(Phase, input, ref, [&](auto &x) { return filtfilt(x, rows, mode, pad); },
             [&](auto &x) -> auto & { return filtfilt_(x, rows, mode, pad, backend); });
    }

    void sections() {
        const auto x = signal<T>(8193);
        const Samples first{0.5, 0, 0, 2, -1.5, 0};
        const Samples multi{0.25, 0.5, 0.25, 1, -0.5, 0.25, -0.5, 0.25, 0, -1, 0.5, 0};
        causal(x, first);
        causal(x, multi);
        for (int n : {1, 2, 3, 255, 256, 257, 512, 513}) causal(signal<T>(n), multi);
        // Exercise a full SIMD group, a residual full chunk, and a partial
        // chunk. A reset in the last pair of slots must clear both states.
        causal(PackedBuffer<T>(signal<T>(1681), {0, 118, 119, 120, 359, 480, 1680}), multi);
        causal(PackedBuffer<T>(signal<T>(3840), {0, 120, 1920, 3600}), multi);
        const PackedBuffer<T> packed(x, {0, 1, 2, 17, 256, 257, 510, 511, 1024, 4955, 8192});
        causal(packed, multi);
        causal(packed, {1, 0, 0, 1, -1, 0});
        causal(packed, {1, 0, 0, 1, 0, 1});
        for (int order : {2, 4, 8, 12, 16}) {
            for (bool cheby : {false, true}) {
                const auto rows = reference::lowpass(order, 0.33, cheby);
                causal(x, rows);
                causal(packed, rows);
            }
        }
        // This first gain rounds to zero in binary32. The complete filter has unit DC gain.
        const Samples scaled{1e-51, 0, 0, 1, 0, 0, 1e25, 0, 0, 1, 0, 0, 1e26, 0, 0, 1, 0, 0};
        causal(packed, scaled);
        if (cpu()) {
            causal(x, reference::lowpass(20, 0.002, false), Extreme);
            causal(x, reference::lowpass(16, 0.04, true), Extreme);
            causal(x, {1e-5, 0, 0, 1, -0.99999, 0}, Extreme);
        }
        const PackedBuffer<T> batch(x, {0, 32, 255, 256 + 71, 1024, 7777});
        for (auto mode : {Padding::Odd, Padding::Even, Padding::Constant, Padding::None}) {
            phase(x, multi, mode, mode == Padding::None ? 0 : 12);
            phase(batch, multi, mode, mode == Padding::None ? 0 : 7, mode == Padding::None ? 0 : 7);
            phase(packed, first, mode, 0, 0);
        }
        phase(packed, first, Padding::Constant, 19, 19);
        phase(batch, first, Padding::Odd, 6);
        phase(batch, {1, -1, 0, 1, -0.875, 0}, Padding::None, 0);
        phase(x, reference::lowpass(8, 0.33, true), Padding::Odd, 27);
        const auto lp = reference::lowpass(4, 0.27, false);
        Buffer<T> impulse(1025, T(0));
        impulse[512] = 1;
        phase(impulse, lp, Padding::Odd, 15);
        if (!cpu()) impulse.copy_to_device(backend);
        auto symmetric = filtfilt(impulse, lp);
        if (!cpu()) symmetric.copy_to_host();
        const double tol = cpu() ? (sizeof(T) == 4 ? 1e-6 : 1e-11) : 1e-4;
        for (int i = 0; i < 512; ++i)
            check(std::abs(symmetric[i] - symmetric[1024 - i]) < tol, "impulse symmetry");
        Buffer<T> trend(4097, T(1));
        phase(trend, lp, Padding::None, 0);
        for (int i = 0; i < 4097; ++i) trend[i] = T(1 + i / 4096.0 + 0.2 * std::sin(0.01 * i));
        phase(trend, lp, Padding::Odd, 15);
        if (!cpu()) trend.copy_to_device(backend);
        auto smooth = filtfilt(trend, lp);
        if (!cpu()) smooth.copy_to_host();
        for (int i = 128; i < 3969; ++i)
            check(std::abs(smooth[i] - trend[i]) < tol, "passband trend");
    }

    void first_order(const auto &input) {
        for (double coef : {0.0, 0.97, 0.999, 1.0, -0.5}) {
            auto pre = each(input, [&](Samples &v) {
                for (std::size_t i = v.size() - 1; i; --i) v[i] -= coef * v[i - 1];
            });
            auto de = each(input, [&](Samples &v) {
                for (std::size_t i = 1; i < v.size(); ++i) v[i] += coef * v[i - 1];
            });
            both(Pre, input, pre, [&](auto &x) { return preemphasis(x, coef); },
                 [&](auto &x) -> auto & { return preemphasis_(x, coef); });
            both(De, input, de, [&](auto &x) { return deemphasis(x, coef); },
                 [&](auto &x) -> auto & { return deemphasis_(x, coef); });
            auto source = input;
            if (!cpu()) source.copy_to_device(backend);
            auto restored = deemphasis(preemphasis(source, coef), coef);
            if (!cpu()) restored.copy_to_host();
            compare(De, restored, Samples(data(input).begin(), data(input).end()));
        }
        for (double r : {0.0, 0.95, 0.995, 0.999}) {
            const auto ref = each(input, [&](Samples &v) {
                double prev = 0, y = 0;
                for (auto &sample : v) {
                    y = sample - prev + r * y;
                    prev = sample;
                    sample = y;
                }
            });
            both(Block, input, ref, [&](auto &x) { return dc_blocker(x, r); },
                 [&](auto &x) -> auto & { return dc_blocker_(x, r); });
        }
    }

    void dc_response() {
        for (double r : {0.0, 0.95, 0.995, 0.999}) {
            Buffer<T> constant(16384, T(1));
            if (!cpu()) constant.copy_to_device(backend);
            auto tail = dc_blocker(constant, r);
            if (!cpu()) tail.copy_to_host();
            check(tail[0] == 1 && std::abs(tail[16383]) < 1e-4, "DC rejection");

            // At Nyquist the steady-state gain is 2/(1+r). Include the transient.
            Buffer<T> ac(4096);
            Samples expected(ac.size());
            const double gain = 2 / (1 + r);
            for (std::size_t i = 0; i < ac.size(); ++i) {
                ac[i] = i % 2 ? -1 : 1;
                expected[i] = gain * ac[i] + (1 - gain) * std::pow(r, i);
            }
            if (!cpu()) ac.copy_to_device(backend);
            auto filtered = dc_blocker(ac, r);
            if (!cpu()) filtered.copy_to_host();
            compare(Block, filtered, expected);
        }
    }

    void scipy() {
        using namespace numerical;
        const auto single = input<T>(samples);
        const PackedBuffer<T> packed(single, starts);
        const PackedBuffer<T> ffPacked(single, {0, 6, 12});
        auto refOf = [](const auto &arr) { return Samples(arr.begin(), arr.end()); };
        auto runSos = [&](const auto &sos, const auto &expected) {
            both(Sos, packed, refOf(expected), [&](auto &x) { return sosfilt(x, sos, backend); },
                 [&](auto &x) -> auto & { return sosfilt_(x, sos, backend); });
        };
        runSos(sos_butter4, iir_sos_butter4);
        runSos(sos_cheby6, iir_sos_cheby6);
        runSos(sos_ellip6, iir_sos_ellip6);

        auto runPhase = [&](const auto &sig, const auto &sos, Padding mode,
                            std::optional<std::size_t> pad, const auto &expected) {
            both(Phase, sig, refOf(expected),
                 [&](auto &x) { return filtfilt(x, sos, mode, pad, backend); },
                 [&](auto &x) -> auto & { return filtfilt_(x, sos, mode, pad, backend); });
        };
        runPhase(single, sos_butter4, Padding::Odd, std::nullopt, iir_filtfilt_odd);
        runPhase(single, sos_butter2, Padding::Even, std::nullopt, iir_filtfilt_even);
        runPhase(single, sos_butter4, Padding::Constant, 5, iir_filtfilt_const);
        runPhase(single, sos_butter4, Padding::None, 0, iir_filtfilt_none);
        runPhase(ffPacked, sos_butter2, Padding::Odd, 4, iir_filtfilt_packed_odd);
        runPhase(ffPacked, sos_butter2, Padding::Constant, 4, iir_filtfilt_packed_const);
        runPhase(packed, sos_butter2, Padding::None, 0, iir_filtfilt_packed_none);

        both(Pre, packed, refOf(iir_preemphasis),
             [&](auto &x) { return preemphasis(x, 0.97, backend); },
             [&](auto &x) -> auto & { return preemphasis_(x, 0.97, backend); });
        both(De, packed, refOf(iir_deemphasis),
             [&](auto &x) { return deemphasis(x, 0.97, backend); },
             [&](auto &x) -> auto & { return deemphasis_(x, 0.97, backend); });
        both(Block, packed, refOf(iir_dc_blocker),
             [&](auto &x) { return dc_blocker(x, 0.995, backend); },
             [&](auto &x) -> auto & { return dc_blocker_(x, 0.995, backend); });
    }

    void run() {
        scipy();
        sections();
        dc_response();
        for (int n : {1, 2, 7, 8, 9, 1021, 2049, 4096, 4098})
            first_order(signal<T>(n));
        first_order(PackedBuffer<T>(signal<T>(4097), {0, 1, 3, 256, 700, 704, 2055, 4096}));
        first_order(PackedBuffer<T>(signal<T>(33), {0}));
        std::printf("Backend %d f%zu max relative RMS", int(backend), sizeof(T) * 8);
        for (int i = 0; i < Count; ++i) std::printf(" %s=%.6g", names[i], worst[i]);
        std::puts("");
    }
};

void validation() {
    Buffer<double> x(9, 1.0);
    const Samples one{1, 0, 0, 1, -0.5, 0};
    const double inf = std::numeric_limits<double>::infinity();
    for (auto rows : std::vector<Samples>{{}, {1}, {1, 2, 3, 4, 5, 6, 7}, {1, 0, 0, 0, 0, 0},
            {1, 0, 0, 1, 0, 1.1}, {1, 0, 0, 1, -1.1, 0}, {1, 0, 0, 1, 0.8, -0.5},
            {inf, 0, 0, 1, 0, 0}, {1, 0, 0, 1, NAN, 0}, {1, 0, 0, 1e-320, 0, 0}}) {
        rejects([&] { sosfilt_(x, rows); });
        rejects([&] { filtfilt(x, rows, Padding::None); });
    }
    for (auto rows : std::vector<Samples>{{1, 0, 0, 1, -1, 0}, {1, 0, 0, 1, 1, 0},
                                         {1, 0, 0, 1, 0, 1}, {1e308, 1e308, 0, 1, 0, 0}})
        rejects([&] { filtfilt(x, rows, Padding::None); });
    rejects([&] { filtfilt(x, one, static_cast<Padding>(-1)); });
    rejects([&] { filtfilt(x, one, Padding::None, 1); });
    rejects([&] { filtfilt(x, one, Padding::Constant, std::size_t(-1)); });
    // The padded signal fits in int32_t. Rounding up to full SOS rows must fail.
    const auto maxPad = (std::numeric_limits<std::int32_t>::max() - x.size()) / 2;
    rejects([&] { filtfilt(x, one, Padding::Constant, maxPad); });
    rejects([&] { filtfilt(x, one, Padding::Odd, 9); });
    rejects([&] { filtfilt(PackedBuffer<double>(x, {0, 7}), one, Padding::Even); });
    rejects([&] { dc_blocker(x, -0.1); });
    rejects([&] { dc_blocker(x, 1); });
    rejects([&] { deemphasis(x, -1.01); });
    rejects([&] { deemphasis(x, 1.01); });
    rejects([&] { preemphasis(x, inf); });
    rejects([&] { dc_blocker(x, NAN); });
    rejects([&] { deemphasis(x, NAN); });
    rejects([&] { sosfilt(x, one, Backend::Cuda); });
    rejects([&] { preemphasis(signal<float>(1), 1, Backend::OpenCL); });
    check(preemphasis(x, -2)[1] == 3 && x[0] == 1, "finite coefficient or validation write");
}

void concurrent(Backend backend) {
    std::atomic<bool> ok{true};
    std::vector<std::thread> threads;
    for (int i = 0; i < 4; ++i) {
        threads.emplace_back([&, i] {
            try {
                Suite<float> suite{backend};
                const auto rows = reference::lowpass(4, 0.2 + i * 0.1, false);
                for (int n : {512, 1025, 8195}) {
                    auto x = signal<float>(n + i);
                    suite.causal(x, rows);
                    suite.phase(x, rows, Padding::Even, 15);
                }
            } catch (const std::exception &e) {
                std::fprintf(stderr, "concurrent: %s\n", e.what());
                ok = false;
            }
        });
    }
    for (auto &thread : threads) thread.join();
    check(ok, "concurrent filter calls");
}
}  // namespace

int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--gpu") {
            bool ran = false;
            for (Backend b : {Backend::Cuda, Backend::OpenCL, Backend::Metal}) {
                if (!vdsp::backend_enabled(b)) continue;
                concurrent(b);
                Suite<float>{b}.run();
                ran = true;
            }
            return ran ? 0 : 77;
        }
        concurrent(Backend::Cpu);
        validation();
        Suite<double>{Backend::Cpu}.run();
        Suite<float>{Backend::Cpu}.run();
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
