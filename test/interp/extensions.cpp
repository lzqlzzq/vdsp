#include "vdsp/interp.hpp"
#include "../fixtures.hpp"
#include "numerical.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace vdsp::interp;
using vdsp::Backend;
using vdsp::Buffer;
using vdsp::PackedBuffer;
using std::numbers::pi;
constexpr Padding pads[]{Padding::ZeroPad, Padding::ClampPad, Padding::ReflectPad, Padding::CircularPad};

void check(bool ok, const char *what) {
    if (!ok) throw std::runtime_error(what);
}

void invalid(auto fn) {
    try {
        fn();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("expected invalid_argument");
}

void validation() {
    constexpr std::size_t max = INT32_MAX;
    check(calc_decimate_output_length(525, 75) == 7 && calc_decimate_output_length(4097, 4097) == 1 &&
          calc_decimate_output_length(max, max) == 1 && calc_decimate_output_length(max, 1) == max,
          "exact decimation length");
    check(calc_upsample_output_length(525, 75) == 39375 &&
          calc_upsample_output_length(4097, 4097) == 16785409 &&
          calc_upsample_output_length(1, max) == max, "exact upsampling length");
    const auto [n, starts] = calc_decimate_output_length(1051, 75, {0, 525, 526});
    check(n == 15 && starts == std::vector<std::size_t>{0, 7, 8}, "packed rounding");
    const auto [m, offsets] = calc_upsample_output_length(525, 75, {0, 1, 500});
    check(m == 39375 && offsets == std::vector<std::size_t>{0, 75, 37500}, "packed products");
    invalid([&] { calc_upsample_output_length(max, 2); });
    invalid([&] { calc_upsample_output_length(max, 2, {0, max / 2}); });
    for (auto v : {std::size_t(0), max + 1}) {
        invalid([&] { calc_upsample_output_length(v, 1); });
        invalid([&] { calc_decimate_output_length(v, 1); });
        invalid([&] { calc_upsample_output_length(1, v); });
        invalid([&] { calc_decimate_output_length(1, v); });
    }
    for (auto indices : std::vector<std::vector<std::size_t>>{{}, {1}, {0, 2, 2}, {0, 4}}) {
        invalid([&] { calc_upsample_output_length(4, 2, indices); });
        invalid([&] { calc_decimate_output_length(4, 2, indices); });
    }
    Buffer<float> x(4, 1), shortDst(3);
    PackedBuffer<float> p(x, {0, 1}), wrong(x, {0, 2});
    invalid([&] { decimate(x, 0); });
    invalid([&] { upsample(x, 0); });
    invalid([&] { decimate(x, 2, 8193); });
    invalid([&] { decimate(x, max, 16384); });
    invalid([&] { upsample(x, 62501, 64); });
    invalid([&] { upsample(x, max, 2); });
    for (auto t : {1, 16385}) {
        invalid([&] { decimate(x, 1, t); });
        invalid([&] { upsample(x, 1, t); });
    }
    const auto bad = static_cast<Padding>(4);
    invalid([&] { decimate(x, 1, 64, bad); });
    invalid([&] { upsample(x, 1, 64, bad); });
    invalid([&] { linear(x, 1.0, bad); });
    invalid([&] { cubic(x, 1.0, bad); });
    invalid([&] { linear(x, 0.0); });
    invalid([&] { cubic(x, std::numeric_limits<double>::infinity()); });
    invalid([&] { linear(p, wrong); });
    invalid([&] { cubic(x, shortDst); });
    invalid([&] { decimate_into(shortDst, x, 1); });
    invalid([&] { upsample_into(shortDst, x, 1); });
    invalid([&] { decimate_into(wrong, p, 1); });
    invalid([&] { upsample_into(wrong, p, 1); });
    invalid([&] { linear_into(wrong, p, 1.0); });
    invalid([&] { cubic_into(shortDst, x, 1.0); });
    x[1] = -1;
    invalid([&] { linear(x, x); });
    invalid([&] { cubic(x, x); });
}

template<typename T> double sample(std::span<const T> x, int i, Padding pad) {
    const int n = static_cast<int>(x.size());
    if (i >= 0 && i < n) return x[i];
    if (pad == Padding::ZeroPad) return 0;
    if (pad == Padding::ClampPad || n == 1) return x[std::clamp(i, 0, n - 1)];
    const int period = pad == Padding::CircularPad ? n : 2 * n - 2;
    const int j = (i % period + period) % period;
    return x[j < n ? j : period - j];
}

// Integrate I0 with the midpoint rule. This reference uses no production coefficients.
double window(double r, int taps) {
    const double arg = std::clamp(0.15 * taps - 0.5, 3.0, 14.5) * std::sqrt(1 - r * r);
    double sum = 0;
    constexpr int intervals = 32;
    for (int i = 0; i < intervals; ++i)
        sum += std::exp(arg * std::cos(pi * (i + 0.5) / intervals));
    return sum / intervals;
}

// Evaluate the entire two-sided convolution in double precision.
template<typename T>
std::vector<double> fir(std::span<const T> x, int factor, int taps, bool up, Padding pad) {
    std::vector<double> y;
    if (factor == 1) return {x.begin(), x.end()};
    const int extent = up ? taps : ((taps * factor - (taps % 2 == 0 ? 1 : 0)) | 1);
    const int left = (extent - 1) / 2;
    const int stride = up ? 1 : factor;
    const double radius = std::ceil(taps / 2.0) * stride;
    const int phases = up ? factor : 1;
    for (int r = 0; r < phases; ++r) {
        std::vector<double> weights(extent);
        double sum = 0;
        for (int j = 0; j < extent; ++j) {
            const double d = j - left - double(r) / phases;
            const double a = pi * d / stride;
            weights[j] = window(d / radius, taps) * (a == 0 ? 1 : std::sin(a) / a);
            sum += weights[j];
        }
        for (int c = 0; c < static_cast<int>(x.size()); c += stride) {
            double acc = 0;
            for (int j = 0; j < extent; ++j) acc += weights[j] * sample(x, c + j - left, pad);
            const auto o = (c / stride) * phases + r;
            if (r == 0) y.resize(y.size() + phases);
            y[o] = up && r == 0 ? x[c] : acc / sum;
        }
    }
    return y;
}

// Integrate the input clock directly. Use the cubic Hermite basis with centered slopes.
template<typename T>
std::vector<double> polynomial(std::span<const T> x, std::span<const T> ratios, double fixed,
                               bool hermite, Padding pad) {
    std::vector<double> y;
    double base = 0;
    for (int c = 0; c < static_cast<int>(x.size()); ++c) {
        const double rate = ratios.empty() ? fixed : ratios[c];
        const double end = ratios.empty() ? (c + 1) * fixed : base + rate;
        while (y.size() < end) {
            const double t = (y.size() - base) / rate;
            const double u = 1 - t;
            const double a = x[c], b = sample(x, c + 1, pad);
            if (hermite) {
                const double da = (b - sample(x, c - 1, pad)) / 2;
                const double db = (sample(x, c + 2, pad) - a) / 2;
                y.push_back((1 + 2 * t) * u * u * a + t * u * u * da +
                            (1 + 2 * u) * t * t * b - u * t * t * db);
            } else {
                y.push_back(std::lerp(a, b, t));
            }
        }
        base = end;
    }
    return y;
}

template<typename S> void upload(S &x, Backend b) {
    if (b != Backend::Cpu) x.copy_to_device(b);
}

template<typename S> void download(S &x, Backend b) {
    if (b != Backend::Cpu) {
        check(x.backend() == b, "GPU residency");
        x.copy_to_host();
    }
}

template<typename T> bool same(T a, T b) {
    return std::memcmp(&a, &b, sizeof(T)) == 0;
}

template<typename T>
double compare(Buffer<T> &y, std::span<const double> ref, Backend b) {
    download(y, b);
    check(y.size() == ref.size(), "reference output count");
    double peak = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const auto err = std::abs(y[i] - ref[i]);
        check(std::isfinite(err), "non-finite error");
        peak = std::max(peak, err);
    }
    check(peak <= (b != Backend::Cpu ? 1e-4 : sizeof(T) == 8 ? 1e-12 : 1e-5), "accuracy threshold");
    return peak;
}

template<typename T> void accuracy(Backend b) {
    const std::vector<std::size_t> starts{0, 1, 3, 8};
    Buffer<T> input(273), rates(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = T(0.66 * std::sin(i * 1.044) + 0.2 * std::cos(i * 0.019));
        rates[i] = T(0.5 + (i % 7) * 0.25);
    }
    for (auto start : starts) input[start] = -T(0);
    PackedBuffer<T> packed(input, starts), controls(rates, starts);
    Buffer<T> single(input);
    upload(single, b);
    upload(packed, b);
    double worst[4]{};
    const auto verify = [&](int index, auto reference, auto run, auto into, int step) {
        const auto update = [&](Buffer<T> &y, const auto &expected) {
            worst[index] = std::max(worst[index], compare(y, expected, b));
        };
        auto one = run(single);
        update(one, reference(0, input.size()));
        auto batch = run(packed);
        std::vector<double> expected;
        std::vector<std::size_t> offsets;
        for (std::size_t i = 0; i < starts.size(); ++i) {
            offsets.push_back(expected.size());
            const auto result = reference(starts[i], packed.sequence_length(i));
            expected.insert(expected.end(), result.begin(), result.end());
        }
        check(batch.indices() == offsets, "packed reference starts");
        update(batch.buffer(), expected);
        PackedBuffer<T> dst(Buffer<T>(expected.size(), T(0)), offsets);
        upload(dst, b);
        const auto storage = dst.buffer().storage();
        check(&into(dst) == &dst && storage == dst.buffer().storage(), "destination ownership");
        update(dst.buffer(), expected);
        if (step) {
            for (std::size_t c = 0; c < starts.size(); ++c) {
                const std::size_t stride = index < 2 ? 2 : 1;
                for (std::size_t i = 0; i < packed.sequence_length(c); i += stride) {
                    const T actual = batch.buffer()[offsets[c] + (i / stride) * step];
                    const T original = input[starts[c] + i];
                    if (!same(actual, original)) {
                        std::printf("method=%d step=%d seq=%zu i=%zu actual=%a original=%a\n",
                                    index, step, c, i, double(actual), double(original));
                        throw std::runtime_error("phase-zero bit copy");
                    }
                }
            }
        }
    };
    for (auto pad : pads) {
        for (bool hermite : {false, true}) {
            const auto exercise = [&](double fixed, const auto &rate, const auto &packedRate) {
                verify(hermite, [&](std::size_t start, std::size_t len) {
                    const auto r = fixed ? std::span<const T>{} : rates.span().subspan(start, len);
                    return polynomial<T>(input.span().subspan(start, len), r, fixed, hermite, pad);
                }, [&](const auto &x) {
                    if constexpr (requires { x.indices(); }) {
                        return hermite ? cubic(x, packedRate, pad) : linear(x, packedRate, pad);
                    } else {
                        return hermite ? cubic(x, rate, pad) : linear(x, rate, pad);
                    }
                }, [&](auto &dst) -> auto & {
                    return hermite ? cubic_into(dst, packed, packedRate, pad)
                                   : linear_into(dst, packed, packedRate, pad);
                }, fixed == 1.5 ? 3 : 0);
            };
            for (double ratio : {1.5, std::sqrt(2.0), 0.75}) exercise(ratio, ratio, ratio);
            exercise(0, rates, controls);
        }
        for (int f : {1, 2, 3, 4, 8}) {
            for (int taps : {16, 17, 32, 64}) {
                for (bool up : {false, true}) {
                    verify(up ? 3 : 2, [&](std::size_t start, std::size_t len) {
                        return fir<T>(input.span().subspan(start, len), f, taps, up, pad);
                    }, [&](const auto &x) {
                        return up ? upsample(x, f, taps, pad) : decimate(x, f, taps, pad);
                    }, [&](auto &dst) -> auto & {
                        return up ? upsample_into(dst, packed, f, taps, pad)
                                  : decimate_into(dst, packed, f, taps, pad);
                    }, up || f == 1 ? f : 0);
                }
            }
        }
    }
    std::printf("f%zu maxAbs linear=%.4e cubic=%.4e decimate=%.4e upsample=%.4e\n",
                sizeof(T) * 8, worst[0], worst[1], worst[2], worst[3]);
}

template<typename T> void invariants(Backend b) {
    Buffer<T> x{T(-0.0), T(1), T(-2), T(3)};
    Buffer<T> rates{T(1.5), T(0.5), T(1.5), T(0.5)};
    auto device = x;
    upload(device, b);
    if (b != Backend::Cpu) {
        invalid([&] { upsample_into(x, device, 1); });
        invalid([&] { decimate_into(x, device, 1); });
        auto uploaded = rates;
        upload(uploaded, b);
        const auto stale = upsample(uploaded, 1);
        check(stale.device_dirty(), "GPU output dirty flag");
        invalid([&] { linear(device, stale); });
        invalid([&] { cubic(device, stale); });
    }
    auto longClock = upsample(device, 4097, 2);
    download(longClock, b);
    check(longClock.size() == 4097 * x.size(), "large integer factor");
    for (std::size_t i = 0; i < x.size(); ++i)
        check(same(longClock[4097 * i], x[i]), "large factor phase-zero copy");
    for (bool hermite : {false, true}) {
        auto expected = hermite ? cubic(device, rates) : linear(device, rates);
        auto alias = device;
        auto *storage = alias.storage();
        if (hermite) cubic_into(alias, alias, rates);
        else linear_into(alias, alias, rates);
        download(expected, b);
        download(alias, b);
        check(alias.storage() == storage, "aliased destination ownership");
        check(same(alias[0], x[0]) && same(alias[2], x[2]), "variable phase-zero bit copy");
        check(std::equal(alias.begin(), alias.end(), expected.begin()), "signal alias");
        if (b == Backend::Cpu) {
            auto control = rates;
            if (hermite) cubic_into(control, x, control);
            else linear_into(control, x, control);
            check(std::equal(control.begin(), control.end(), expected.begin()), "ratio alias");
        }
    }
    Buffer<T> bits{T(-0.0), std::numeric_limits<T>::quiet_NaN(), T(1),
                   -std::numeric_limits<T>::infinity()};
    auto special = bits;
    upload(special, b);
    for (auto y : {linear(special, 2.0), cubic(special, 2.0), upsample(special, 2)}) {
        download(y, b);
        for (std::size_t i = 0; i < bits.size(); ++i)
            check(same(y[2 * i], bits[i]), "phase-zero special values");
    }
    if (b == Backend::Cpu) {
        // The two descriptors have different extents and share the same allocation.
        Buffer<T> storage(3 * x.size(), T(0));
        Buffer<T> view(storage.data(), x.size(), true);
        std::copy(x.begin(), x.end(), view.begin());
        const auto high = upsample(x, 3);
        upsample_into(storage, view, 3);
        check(std::equal(storage.begin(), storage.end(), high.begin()), "upsample overlap");
        const auto low = decimate(high, 3);
        decimate_into(view, storage, 3);
        check(std::equal(view.begin(), view.end(), low.begin()), "decimate overlap");
    }
    auto identity = device;
    upsample_into(identity, identity, 1, 16384);
    decimate_into(identity, identity, 1, 2);
    download(identity, b);
    check(std::memcmp(x.data(), identity.data(), x.size() * sizeof(T)) == 0, "factor-one identity");
    for (int degree = 0; degree <= 2; ++degree) {
        Buffer<T> p(32);
        const auto value = [=](double i) { return std::pow(i / 32, degree); };
        for (std::size_t i = 0; i < p.size(); ++i) p[i] = T(value(i));
        upload(p, b);
        auto y = cubic(p, 4.0);
        download(y, b);
        for (std::size_t i = 4; i < 120; ++i)
            check(std::abs(y[i] - value(i / 4.0)) <= (sizeof(T) == 8 ? 1e-12 : 1e-5),
                  "cubic polynomial reproduction");
    }
    for (int f : {2, 3, 4, 8}) {
        Buffer<T> dc(71, T(1));
        upload(dc, b);
        for (auto pad : {Padding::ClampPad, Padding::ReflectPad, Padding::CircularPad}) {
            auto up = upsample(dc, f, 64, pad);
            auto down = decimate(dc, f, 64, pad);
            compare(up, std::vector<double>(up.size(), 1), b);
            compare(down, std::vector<double>(down.size(), 1), b);
        }
    }
}

template<typename T> void upsample_boundaries() {
    // Three 64-wide rows need 192 slots. At 96 inputs the dense path
    // is allowed. At 95 inputs the same rows must use the table path.
    // One impulse per row keeps every dot product exact in either order.
    const auto impulses = [](std::size_t n) {
        Buffer<T> input(n, T(0));
        input[0] = T(-0.0);
        input[32] = T(1);
        input[66] = T(-1);
        input[87] = T(0.5);
        return PackedBuffer<T>(std::move(input), {0, 64, 80});
    };
    const auto dense = upsample(impulses(96), 3, 17);
    const auto skew = upsample(impulses(95), 3, 17);
    check(dense.indices() == std::vector<std::size_t>{0, 192, 240} &&
          skew.indices() == dense.indices(), "packed upsample starts at skew threshold");
    check(dense.size() == 288 && skew.size() == 285, "packed upsample lengths at skew threshold");
    check(std::memcmp(dense.buffer().data(), skew.buffer().data(), skew.size() * sizeof(T)) == 0,
          "packed upsample impulse bits across skew threshold");
    // Exercise dense rows with a non-vector tail, both FIR remainders
    // and all boundary modes. Include a nonzero value at each endpoint.
    Buffer<T> samples(149);
    for (std::size_t i = 0; i < samples.size(); ++i) samples[i] = T(std::cos(i * 0.15));
    const PackedBuffer<T> batch(samples, {0, 49, 100});
    for (auto pad : pads) {
        for (int taps : {2, 3, 17, 64}) {
            auto y = upsample(batch, 3, taps, pad);
            std::vector<double> expected;
            for (std::size_t c = 0; c < batch.num_sequences(); ++c) {
                const auto row = samples.span().subspan(batch.indices()[c], batch.sequence_length(c));
                const auto ref = fir<T>(row, 3, taps, true, pad);
                expected.insert(expected.end(), ref.begin(), ref.end());
            }
            compare(y.buffer(), expected, Backend::Cpu);
        }
    }
    constexpr int tileSamples = 2048;
    for (int n : {tileSamples, tileSamples + 1}) {
        Buffer<T> input(n);
        for (int i = 0; i < n; ++i) input[i] = T(std::cos(i * 0.2));
        auto y = upsample(input, 3, 17, Padding::ReflectPad);
        compare(y, fir<T>(input.span(), 3, 17, true, Padding::ReflectPad), Backend::Cpu);
    }
}

template<typename T> void spectrum(Backend b) {
    constexpr int n = 2048;
    constexpr double tone = 0.125;
    constexpr double minimumDb = 90;
    constexpr auto pad = Padding::CircularPad;
    for (int f : {2, 3, 4, 8}) {
        Buffer<T> x(n), stop(n * f);
        for (int i = 0; i < n; ++i) x[i] = T(std::sin(2 * pi * tone * i));
        for (int i = 0; i < n * f; ++i) stop[i] = T(std::sin(2 * pi * (1 - tone) * i / f));
        upload(x, b);
        upload(stop, b);
        auto up = upsample(x, f, 64, pad);
        auto back = decimate(up, f, 64, pad);
        auto alias = decimate(stop, f, 64, pad);
        download(up, b);
        download(back, b);
        download(alias, b);
        double residual = 0, power = 0, image = 0;
        for (int i = 0; i < n; ++i) {
            const double err = back[i] - std::sin(2 * pi * tone * i);
            residual += err * err;
            power += double(alias[i]) * alias[i];
        }
        for (int k = 1; k < f; ++k) {
            double re = 0, im = 0;
            for (int i = 0; i < n * f; ++i) {
                const double a = 2 * pi * (k + tone) * i / f;
                re += up[i] * std::cos(a);
                im += up[i] * std::sin(a);
            }
            image = std::max(image, 2 * std::hypot(re, im) / (n * f));
        }
        const double snr = -10 * std::log10(2 * residual / n);
        const double rejection = -10 * std::log10(2 * power / n);
        const double imaging = -20 * std::log10(image);
        std::printf("f%zu factor=%d alias=%.3f dB image=%.3f dB roundtrip=%.3f dB\n",
                    sizeof(T) * 8, f, rejection, imaging, snr);
        check(rejection >= minimumDb && imaging >= minimumDb && snr >= minimumDb,
              "spectral threshold");
    }
}

template<typename T> void scipy(Backend b) {
    using namespace numerical;
    auto single = input<T>(samples);
    const auto rates = input<T>(ratios);
    PackedBuffer<T> packed(single, starts);
    const PackedBuffer<T> packedRates(rates, starts);
    upload(single, b);
    upload(packed, b);

    auto checkSingle = [&](const auto &expected, auto allocate, auto into) {
        auto y = allocate(single);
        compare(y, expected, b);
        Buffer<T> dst(expected.size(), T(0));
        upload(dst, b);
        const auto *storage = dst.storage();
        check(&into(dst) == &dst && dst.storage() == storage, "SciPy single destination");
        compare(dst, expected, b);
    };
    auto checkPacked = [&](const auto &expected, const std::vector<std::size_t> &outStarts,
                           auto allocate, auto into) {
        auto y = allocate(packed);
        check(y.indices() == outStarts, "SciPy packed starts");
        compare(y.buffer(), expected, b);
        PackedBuffer<T> dst(Buffer<T>(expected.size(), T(0)), outStarts);
        upload(dst, b);
        const auto *storage = dst.buffer().storage();
        check(&into(dst) == &dst && dst.buffer().storage() == storage, "SciPy packed destination");
        compare(dst.buffer(), expected, b);
    };

    const auto [linFixedLen, linFixedStarts] =
        calc_output_length(samples.size(), 1.25, starts);
    check(linFixedLen == linear_packed_fixed.size(), "linear packed fixed length");
    const auto [linVarLen, linVarStarts] = calc_output_length(packedRates);
    check(linVarLen == linear_packed_var.size(), "linear packed var length");
    const auto [decLen, decStarts] = calc_decimate_output_length(samples.size(), 3, starts);
    check(decLen == decimate_packed.size(), "decimate packed length");
    const auto [upLen, upStarts] = calc_upsample_output_length(samples.size(), 3, starts);
    check(upLen == upsample_packed.size(), "upsample packed length");

    checkSingle(linear_fixed,
                [&](const auto &x) { return linear(x, 1.25, Padding::ReflectPad, b); },
                [&](auto &d) -> auto & { return linear_into(d, single, 1.25, Padding::ReflectPad, b); });
    checkSingle(linear_irrational,
                [&](const auto &x) { return linear(x, std::sqrt(2.0), Padding::ClampPad, b); },
                [&](auto &d) -> auto & { return linear_into(d, single, std::sqrt(2.0), Padding::ClampPad, b); });
    checkSingle(linear_variable,
                [&](const auto &x) { return linear(x, rates, Padding::ZeroPad, b); },
                [&](auto &d) -> auto & { return linear_into(d, single, rates, Padding::ZeroPad, b); });
    checkPacked(linear_packed_fixed, linFixedStarts,
                [&](const auto &x) { return linear(x, 1.25, Padding::CircularPad, b); },
                [&](auto &d) -> auto & { return linear_into(d, packed, 1.25, Padding::CircularPad, b); });
    checkPacked(linear_packed_var, linVarStarts,
                [&](const auto &x) { return linear(x, packedRates, Padding::ReflectPad, b); },
                [&](auto &d) -> auto & { return linear_into(d, packed, packedRates, Padding::ReflectPad, b); });

    checkSingle(cubic_fixed,
                [&](const auto &x) { return cubic(x, 1.25, Padding::ReflectPad, b); },
                [&](auto &d) -> auto & { return cubic_into(d, single, 1.25, Padding::ReflectPad, b); });
    checkSingle(cubic_irrational,
                [&](const auto &x) { return cubic(x, std::sqrt(2.0), Padding::ClampPad, b); },
                [&](auto &d) -> auto & { return cubic_into(d, single, std::sqrt(2.0), Padding::ClampPad, b); });
    checkSingle(cubic_variable,
                [&](const auto &x) { return cubic(x, rates, Padding::ZeroPad, b); },
                [&](auto &d) -> auto & { return cubic_into(d, single, rates, Padding::ZeroPad, b); });
    checkPacked(cubic_packed_fixed, linFixedStarts,
                [&](const auto &x) { return cubic(x, 1.25, Padding::CircularPad, b); },
                [&](auto &d) -> auto & { return cubic_into(d, packed, 1.25, Padding::CircularPad, b); });
    checkPacked(cubic_packed_var, linVarStarts,
                [&](const auto &x) { return cubic(x, packedRates, Padding::ReflectPad, b); },
                [&](auto &d) -> auto & { return cubic_into(d, packed, packedRates, Padding::ReflectPad, b); });

    checkSingle(decimate_even,
                [&](const auto &x) { return decimate(x, 3, 16, Padding::ReflectPad, b); },
                [&](auto &d) -> auto & { return decimate_into(d, single, 3, 16, Padding::ReflectPad, b); });
    checkSingle(decimate_odd,
                [&](const auto &x) { return decimate(x, 3, 17, Padding::ZeroPad, b); },
                [&](auto &d) -> auto & { return decimate_into(d, single, 3, 17, Padding::ZeroPad, b); });
    checkPacked(decimate_packed, decStarts,
                [&](const auto &x) { return decimate(x, 3, 16, Padding::CircularPad, b); },
                [&](auto &d) -> auto & { return decimate_into(d, packed, 3, 16, Padding::CircularPad, b); });

    checkSingle(upsample_even,
                [&](const auto &x) { return upsample(x, 3, 16, Padding::ReflectPad, b); },
                [&](auto &d) -> auto & { return upsample_into(d, single, 3, 16, Padding::ReflectPad, b); });
    checkSingle(upsample_odd,
                [&](const auto &x) { return upsample(x, 3, 17, Padding::ClampPad, b); },
                [&](auto &d) -> auto & { return upsample_into(d, single, 3, 17, Padding::ClampPad, b); });
    checkPacked(upsample_packed, upStarts,
                [&](const auto &x) { return upsample(x, 3, 16, Padding::ZeroPad, b); },
                [&](auto &d) -> auto & { return upsample_into(d, packed, 3, 16, Padding::ZeroPad, b); });
}

template<typename T> void run(Backend b) {
    scipy<T>(b);
    accuracy<T>(b);
    invariants<T>(b);
    spectrum<T>(b);
}
}  // namespace

int main(int argc, char **argv) {
    try {
        if (argc > 1 && std::string_view(argv[1]) == "--gpu") {
            bool tested = false;
            for (auto b : {Backend::Metal, Backend::Cuda, Backend::OpenCL}) {
                if (!vdsp::backend_enabled(b)) continue;
                run<float>(b);
                tested = true;
            }
            return tested ? 0 : 77;
        }
        validation();
        upsample_boundaries<float>();
        upsample_boundaries<double>();
        run<float>(Backend::Cpu);
        run<double>(Backend::Cpu);
    } catch (const std::exception &e) {
        std::printf("FAIL %s\n", e.what());
        return 1;
    }
}
