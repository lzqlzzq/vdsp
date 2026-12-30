// Compare the affine scan with an independent serial double-precision RBJ filter.
#include "vdsp/biquad.hpp"
#include "../fixtures.hpp"
#include "numerical.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using vdsp::Backend;
using vdsp::Buffer;
using vdsp::PackedBuffer;
using vdsp::biquad::Type;

int g_failures = 0;

void check(bool condition, const std::string &message) {
    if (!condition) {
        std::printf("FAIL: %s\n", message.c_str());
        ++g_failures;
    }
}

struct Coeffs {
    double b0, b1, b2, a1, a2;
};

Coeffs designCoeffs(double fc, double sf, double Q, Type type, double gainDb) {
    fc = std::clamp(fc, sf * 1e-9, sf * 0.5 * (1.0 - 1e-6));
    const double w0 = 2.0 * std::numbers::pi * fc / sf;
    const double cw = std::cos(w0);
    const double sw = std::sin(w0);
    const double alpha = sw / (2.0 * Q);
    const double A = std::pow(10.0, gainDb / 40.0);
    const double beta = 2.0 * std::sqrt(A) * alpha;
    auto normalize = [](double b0, double b1, double b2, double a0, double a1, double a2) {
        return Coeffs{b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0};
    };
    switch (type) {
    case Type::LowPass:
        return normalize((1 - cw) / 2, 1 - cw, (1 - cw) / 2, 1 + alpha, -2 * cw, 1 - alpha);
    case Type::HighPass:
        return normalize((1 + cw) / 2, -(1 + cw), (1 + cw) / 2, 1 + alpha, -2 * cw, 1 - alpha);
    case Type::BandPass:
        return normalize(alpha, 0, -alpha, 1 + alpha, -2 * cw, 1 - alpha);
    case Type::Notch:
        return normalize(1, -2 * cw, 1, 1 + alpha, -2 * cw, 1 - alpha);
    case Type::AllPass:
        return normalize(1 - alpha, -2 * cw, 1 + alpha, 1 + alpha, -2 * cw, 1 - alpha);
    case Type::Peaking:
        return normalize(1 + alpha * A, -2 * cw, 1 - alpha * A,
                         1 + alpha / A, -2 * cw, 1 - alpha / A);
    case Type::LowShelf:
        return normalize(A * ((A + 1) - (A - 1) * cw + beta), 2 * A * ((A - 1) - (A + 1) * cw),
                         A * ((A + 1) - (A - 1) * cw - beta), (A + 1) + (A - 1) * cw + beta,
                         -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - beta);
    case Type::HighShelf:
        return normalize(A * ((A + 1) + (A - 1) * cw + beta), -2 * A * ((A - 1) + (A + 1) * cw),
                         A * ((A + 1) + (A - 1) * cw - beta), (A + 1) - (A - 1) * cw + beta,
                         2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - beta);
    }
    throw std::invalid_argument("unknown reference filter");
}

std::vector<double> reference(const std::vector<double> &x,
                              const std::vector<double> &cutOff,
                              double sf, double Q, size_t chunkSize,
                              Type type,
                              const std::vector<size_t> &indices = {}, double gainDb = 0.0) {
    const size_t n = x.size();
    std::vector<double> y(n, 0.0);
    double d1 = 0.0, d2 = 0.0;
    size_t nextBoundary = 0;
    auto run_subchunk = [&](size_t begin, size_t end) {
        const size_t len = end - begin;
        double logSum = 0.0;
        for (size_t i = 0; i < len; ++i) {
            logSum += std::log(std::max(cutOff[begin + i], 1e-30));
        }
        const Coeffs c = designCoeffs(std::exp(logSum / static_cast<double>(len)), sf, Q, type, gainDb);
        for (size_t i = 0; i < len; ++i) {
            const double xx = x[begin + i];
            const double yy = c.b0 * xx + d1;
            y[begin + i] = yy;
            const double n1 = c.b1 * xx - c.a1 * yy + d2;
            const double n2 = c.b2 * xx - c.a2 * yy;
            d1 = n1;
            d2 = n2;
        }
    };
    for (size_t pos = 0; pos < n; pos += chunkSize) {
        const size_t len = std::min(chunkSize, n - pos);
        if (nextBoundary < indices.size() && indices[nextBoundary] == pos) {
            d1 = 0.0;
            d2 = 0.0;
            ++nextBoundary;
        }
        size_t prev = 0;
        while (nextBoundary < indices.size() && indices[nextBoundary] < pos + len) {
            const size_t rel = indices[nextBoundary] - pos;
            run_subchunk(pos + prev, pos + rel);
            d1 = 0.0;
            d2 = 0.0;
            prev = rel;
            ++nextBoundary;
        }
        run_subchunk(pos + prev, pos + len);
    }
    return y;
}

template<typename T>
std::vector<T> toVector(const Buffer<T> &buffer) {
    return std::vector<T>(buffer.begin(), buffer.end());
}

template<typename T>
Buffer<T> toBuffer(const std::vector<T> &v) {
    return Buffer<T>(std::span<const T>(v));
}

template<typename T>
std::vector<double> toDouble(const std::vector<T> &v) {
    return std::vector<double>(v.begin(), v.end());
}

template<typename T>
double relativeRms(const std::vector<double> &ref, const std::vector<T> &got) {
    if (got.size() != ref.size() || ref.empty()) return std::numeric_limits<double>::infinity();
    double signal = 0.0, error = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        signal += ref[i] * ref[i];
        const double d = ref[i] - static_cast<double>(got[i]);
        error += d * d;
    }
    return std::sqrt(error / std::max(signal, 1e-300));
}

template<typename T>
std::vector<T> makeSignal(size_t n, double amplitude, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> dist(0.0, amplitude);
    std::vector<T> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = static_cast<T>(dist(rng));
    }
    return v;
}

template<typename T>
std::vector<T> makeCutoff(size_t n, double f0, double f1, bool sweep) {
    std::vector<T> v(n);
    for (size_t i = 0; i < n; ++i) {
        const double t = n > 1 ? static_cast<double>(i) / static_cast<double>(n - 1) : 0.0;
        v[i] = static_cast<T>(sweep ? f0 * std::pow(f1 / f0, t) : f0);
    }
    return v;
}

// Exercise direct, gather and split-chunk execution against the serial recurrence.
template<vdsp::Sample T>
void testRbj(Backend backend, double tolerance) {
    using namespace vdsp::biquad;
    constexpr size_t chunk = 127;
    constexpr double sf = 48000, Q = 0.707;
    const auto signal = makeSignal<T>(8193, 0.25, 98);
    const auto cutoff = makeCutoff<T>(signal.size(), 200, 3000, true);
    const std::vector<size_t> starts{0, 1, 37, 254, 615, 616, 7229};
    const auto cut = toBuffer(cutoff);
    double worst = 0;
    auto exercise = [&]<class S, class C>(S x, const C &control, const std::vector<size_t> &indices) {
        if (backend != Backend::Cpu) x.copy_to_device(backend);
        auto samples = [](S &v) -> Buffer<T> & {
            if constexpr (std::same_as<S, PackedBuffer<T>>) return v.buffer();
            else return v;
        };
        auto run = [&](Type type, auto allocate, auto update, auto... gain) {
            const double gainDb = (0.0 + ... + gain);
            const auto expected = reference(toDouble(signal), toDouble(cutoff), sf, Q, chunk,
                                            type, indices, gainDb);
            auto verify = [&](S &out) {
                if constexpr (std::same_as<S, PackedBuffer<T>>)
                    check(out.indices() == indices, "RBJ preserves packed indices");
                if (backend != Backend::Cpu) {
                    check(samples(out).device_dirty(), "RBJ output stays on the GPU");
                    out.copy_to_host();
                }
                const auto error = relativeRms(expected, toVector(samples(out)));
                check(error < tolerance, "RBJ vs serial, type " + std::to_string(static_cast<int>(type)));
                worst = std::max(worst, error);
            };
            auto out = allocate(x, control, sf, Q, gain..., chunk, backend);
            verify(out);
            auto work = x;
            auto *data = samples(work).data();
            auto &result = update(work, control, sf, Q, gain..., chunk, backend);
            check(&result == &work && samples(result).data() == data, "RBJ keeps in-place allocation");
            verify(result);
        };
        run(Type::LowPass, lowpass<S, C>, lowpass_<S, C>);
        run(Type::HighPass, highpass<S, C>, highpass_<S, C>);
        run(Type::BandPass, bandpass<S, C>, bandpass_<S, C>);
        run(Type::Notch, notch<S, C>, notch_<S, C>);
        run(Type::AllPass, allpass<S, C>, allpass_<S, C>);
        run(Type::Peaking, peaking<S, C>, peaking_<S, C>, 6.0);
        run(Type::LowShelf, lowshelf<S, C>, lowshelf_<S, C>, -6.0);
        run(Type::HighShelf, highshelf<S, C>, highshelf_<S, C>, 6.0);
    };
    exercise(toBuffer(signal), cut, {});
    exercise(PackedBuffer<T>(toBuffer(signal), starts), cut, starts);
    exercise(PackedBuffer<T>(toBuffer(signal), starts), PackedBuffer<T>(cut, starts), starts);
    std::printf("RBJ f%zu max relative RMS %.8e\n", sizeof(T) * 8, worst);
}

void testOverloads() {
    using namespace vdsp::biquad;
    const auto x = toBuffer(makeSignal<double>(1025, 0.25, 85));
    const auto cut = toBuffer(makeCutoff<double>(x.size(), 350, 6000, true));
    for (Type type : {Type::LowPass, Type::HighPass, Type::BandPass, Type::Notch, Type::AllPass,
                      Type::Peaking, Type::LowShelf, Type::HighShelf}) {
        const bool eq = type == Type::Peaking || type == Type::LowShelf || type == Type::HighShelf;
        const double gain = eq ? 0.0 : 200.0;
        const auto a = filter(x, cut, 48000, 1.5, 64, type, Backend::Cpu);
        const auto b = filter(x, cut, 48000, 1.5, 64, type, gain, Backend::Cpu);
        auto c = x, d = x;
        filter_(c, cut, 48000, 1.5, 64, type, Backend::Cpu);
        filter_(d, cut, 48000, 1.5, 64, type, gain, Backend::Cpu);
        check(toVector(a) == toVector(b) && toVector(c) == toVector(d), "gain overload parity");
        if (eq) {
            check(relativeRms(toVector(x), toVector(a)) < 1e-12 &&
                      relativeRms(toVector(x), toVector(c)) < 1e-12, "zero dB identity");
        }
    }
}

// Evaluate the measured impulse response without using the reference coefficients.
void testFrequencyResponse() {
    constexpr double sf = 48000, fc = 6000, Q = 1.25;
    Buffer<double> impulse(1024, 0.0), cut(1024, fc);
    impulse[0] = 1.0;
    double worst = 0;
    for (double gainDb : {-12.0, 12.0}) {
        const double gain = std::pow(10.0, gainDb / 20);
        auto test = [&](Type type, double dc, double center, double nyquist) {
            const auto h = vdsp::biquad::filter(impulse, cut, sf, Q, 64, type, gainDb);
            auto measure = [&](double hz, double expected) {
                std::complex<double> response{};
                for (size_t i = 0; i < h.size(); ++i)
                    response += std::polar(1.0, -2 * std::numbers::pi * hz * i / sf) * h[i];
                const double error = std::abs(std::abs(response) - expected);
                check(error < 1e-12, "RBJ magnitude at " + std::to_string(hz) + " Hz");
                worst = std::max(worst, error);
            };
            measure(0, dc);
            measure(fc, center);
            measure(sf / 2, nyquist);
            if (type == Type::AllPass)
                for (int bin = 1; bin < 64; ++bin) measure(bin * sf / 128, 1);
        };
        test(Type::LowPass, 1, Q, 0);
        test(Type::HighPass, 0, Q, 1);
        test(Type::BandPass, 0, 1, 0);
        test(Type::Notch, 1, 0, 1);
        test(Type::AllPass, 1, 1, 1);
        test(Type::Peaking, 1, gain, 1);
        test(Type::LowShelf, gain, std::sqrt(gain), 1);
        test(Type::HighShelf, 1, std::sqrt(gain), gain);
    }
    std::printf("RBJ max magnitude error %.8e\n", worst);
}

void testStress() {
    const auto signal = makeSignal<double>(2049, 0.25, 39);
    const auto cutoff = makeCutoff<double>(signal.size(), 6000, 12000, true);
    double worst = 0;
    auto test = [&](Type type, double Q, double gainDb) {
        const auto got = vdsp::biquad::filter(toBuffer(signal), toBuffer(cutoff), 48000, Q,
                                              128, type, gainDb);
        const auto expected = reference(signal, cutoff, 48000, Q, 128, type, {}, gainDb);
        const double error = relativeRms(expected, toVector(got));
        if (!(error < 1e-10))
            std::printf("stress type %d Q %g gain %g error %.8e\n", static_cast<int>(type),
                        Q, gainDb, error);
        check(error < 1e-10, "high Q or extreme gain vs serial");
        worst = std::max(worst, error);
    };
    for (Type type : {Type::LowPass, Type::HighPass, Type::BandPass, Type::Notch, Type::AllPass,
                      Type::Peaking, Type::LowShelf, Type::HighShelf})
        test(type, 100.0, 12);
    for (Type type : {Type::Peaking, Type::LowShelf, Type::HighShelf})
        for (double gainDb : {-200.0, 200.0}) test(type, 0.707, gainDb);
    std::printf("RBJ f64 stress max relative RMS %.8e\n", worst);
}

template<typename T>
void testConstantCutoff(double sf, double tolerance, const char *label) {
    const size_t n = 48000;
    const double Q = 1.0 / std::sqrt(2.0);
    auto signal = makeSignal<T>(n, 0.25, 42);
    auto cutoff = makeCutoff<T>(n, 1000.0, 20000.0, false);

    for (size_t chunk : {size_t(1), size_t(7), size_t(64), size_t(128), size_t(256),
                         size_t(1024), size_t(48000), size_t(50000)}) {
        const auto high = vdsp::biquad::highpass(toBuffer(signal), toBuffer(cutoff), sf, Q, chunk);
        const auto highRef = reference(toDouble(signal), toDouble(cutoff), sf, Q, chunk, Type::HighPass);
        check(relativeRms(highRef, toVector(high)) < tolerance, "constant highpass vs serial");
        auto out = vdsp::biquad::lowpass(toBuffer(signal), toBuffer(cutoff), sf, Q, chunk);
        auto ref = reference(toDouble(signal), toDouble(cutoff), sf, Q, chunk, Type::LowPass);
        const double rel = relativeRms(ref, toVector(out));
        check(rel < tolerance, std::string(label) + " LowPass constant cutoff chunk=" +
                                   std::to_string(chunk) + " rel=" + std::to_string(rel));
    }
}

template<typename T>
void testChunkSizeInvariance(double sf, double tolerance, const char *label) {
    const size_t n = 20000;
    const double Q = 1.0 / std::sqrt(2.0);
    auto signal = makeSignal<T>(n, 0.25, 7);
    auto cutoff = makeCutoff<T>(n, 500.0, 20000.0, false);
    auto base = toVector(vdsp::biquad::lowpass(toBuffer(signal), toBuffer(cutoff), sf, Q, 64));
    for (size_t chunk : {size_t(1), size_t(16), size_t(128), size_t(512), size_t(1024)}) {
        auto out = toVector(vdsp::biquad::lowpass(toBuffer(signal), toBuffer(cutoff), sf, Q, chunk));
        const double rel = relativeRms(toDouble(base), out);
        check(rel < tolerance, std::string(label) + " chunkSize invariance chunk=" +
                                   std::to_string(chunk) + " rel=" + std::to_string(rel));
    }
}

template<typename T>
void testSweepCutoff(double sf, double tolerance, const char *label) {
    const size_t n = 48000 * 2;
    const double Q = 1.0 / std::sqrt(2.0);
    auto signal = makeSignal<T>(n, 0.25, 11);
    auto cutoff = makeCutoff<T>(n, 20.0, 2000.0, true);
    for (size_t chunk : {size_t(64), size_t(128), size_t(256), size_t(1024)}) {
        auto out = vdsp::biquad::lowpass(toBuffer(signal), toBuffer(cutoff), sf, Q, chunk);
        auto ref = reference(toDouble(signal), toDouble(cutoff), sf, Q, chunk, Type::LowPass);
        const double rel = relativeRms(ref, toVector(out));
        check(rel < tolerance, std::string(label) + " LowPass sweep chunk=" +
                                   std::to_string(chunk) + " rel=" + std::to_string(rel));
    }
    for (size_t chunk : {size_t(128), size_t(256)}) {
        auto out = vdsp::biquad::highpass(toBuffer(signal), toBuffer(cutoff), sf, Q, chunk);
        auto ref = reference(toDouble(signal), toDouble(cutoff), sf, Q, chunk, Type::HighPass);
        const double rel = relativeRms(ref, toVector(out));
        check(rel < tolerance, std::string(label) + " HighPass sweep chunk=" +
                                   std::to_string(chunk) + " rel=" + std::to_string(rel));
    }
}

template<typename T>
void testVarlen(double sf, double tolerance, const char *label) {
    const double Q = 1.0 / std::sqrt(2.0);
    std::vector<size_t> indices = {0, 137, 137 + 7000, 137 + 7000 + 1, 137 + 7000 + 1 + 50000};
    const size_t n = indices.back() + 9000;
    auto signal = makeSignal<T>(n, 0.25, 23);
    auto cutoff = makeCutoff<T>(n, 200.0, 3000.0, true);
    PackedBuffer<T> px(toBuffer(signal), indices);
    auto cut = toBuffer(cutoff);
    for (size_t chunk : {size_t(64), size_t(256), size_t(1024)}) {
        auto out = vdsp::biquad::lowpass(px, cut, sf, Q, chunk);
        auto ref = reference(toDouble(signal), toDouble(cutoff), sf, Q, chunk, Type::LowPass, indices);
        const double rel = relativeRms(ref, toVector(out.buffer()));
        check(rel < tolerance, std::string(label) + " varlen chunk=" +
                                   std::to_string(chunk) + " rel=" + std::to_string(rel));
    }
}

template<typename T>
void testVarlenManyResets(double sf, double tolerance, const char *label) {
    const double Q = 1.0 / std::sqrt(2.0);
    std::vector<size_t> indices = {0};
    size_t pos = 0;
    for (size_t len : {size_t(1), size_t(2), size_t(3), size_t(1), size_t(5), size_t(7),
                       size_t(1), size_t(1), size_t(2), size_t(3), size_t(11), size_t(4)}) {
        pos += len;
        indices.push_back(pos);
    }
    const size_t n = pos + 2000;
    auto signal = makeSignal<T>(n, 0.25, 51);
    auto cutoff = makeCutoff<T>(n, 80.0, 4000.0, true);
    PackedBuffer<T> px(toBuffer(signal), indices);
    auto cut = toBuffer(cutoff);
    for (size_t chunk : {size_t(4), size_t(16), size_t(64), size_t(256)}) {
        auto out = vdsp::biquad::lowpass(px, cut, sf, Q, chunk);
        auto ref = reference(toDouble(signal), toDouble(cutoff), sf, Q, chunk, Type::LowPass, indices);
        const double rel = relativeRms(ref, toVector(out.buffer()));
        check(rel < tolerance, std::string(label) + " many resets chunk=" +
                                   std::to_string(chunk) + " rel=" + std::to_string(rel));
    }
}

template<typename T>
void testVarlenMatchesPerSequence(double sf, double tolerance, const char *label) {
    const double Q = 1.0 / std::sqrt(2.0);
    std::vector<size_t> indices = {0, 1024, 3072};
    const size_t n = 3072 + 5120;
    auto signal = makeSignal<T>(n, 0.25, 31);
    auto cutoff = makeCutoff<T>(n, 100.0, 1500.0, true);
    const size_t chunk = 256;
    PackedBuffer<T> px(toBuffer(signal), indices);
    auto concatenated =
        toVector(vdsp::biquad::lowpass(px, toBuffer(cutoff), sf, Q, chunk).buffer());

    check(concatenated.size() == n, "packed concatenated length");
    if (concatenated.size() != n) return;
    for (size_t s = 0; s < indices.size(); ++s) {
        const size_t begin = indices[s];
        const size_t end = (s + 1 < indices.size()) ? indices[s + 1] : n;
        std::vector<T> xs(signal.begin() + static_cast<long>(begin),
                          signal.begin() + static_cast<long>(end));
        std::vector<T> cs(cutoff.begin() + static_cast<long>(begin),
                          cutoff.begin() + static_cast<long>(end));
        auto isolated =
            toVector(vdsp::biquad::lowpass(toBuffer(xs), toBuffer(cs), sf, Q, chunk));
        const double rel = relativeRms(toDouble(isolated),
                                       std::vector<T>(concatenated.begin() + static_cast<long>(begin),
                                                      concatenated.begin() + static_cast<long>(end)));
        check(rel < tolerance, std::string(label) + " varlen sequence " + std::to_string(s) +
                                   " rel=" + std::to_string(rel));
    }
}

template<typename T>
void testInPlace(double sf, const char *label) {
    const double Q = 1.0 / std::sqrt(2.0);
    const size_t n = 20000;
    auto signal = makeSignal<T>(n, 0.25, 5);
    auto cutoff = makeCutoff<T>(n, 80.0, 4000.0, true);
    auto cutoffBuffer = toBuffer(cutoff);
    for (size_t chunk : {size_t(1), size_t(128), size_t(1024)}) {
        auto expected = toVector(vdsp::biquad::highpass(toBuffer(signal), cutoffBuffer, sf, Q, chunk));
        auto buffer = toBuffer(signal);
        auto *origPtr = buffer.data();
        vdsp::biquad::highpass_(buffer, cutoffBuffer, sf, Q, chunk);
        check(expected.size() == n && buffer.size() == n && buffer.data() == origPtr &&
                  std::memcmp(buffer.data(), expected.data(), n * sizeof(T)) == 0,
              std::string(label) + " in-place fixed chunk=" + std::to_string(chunk));
    }

    std::vector<size_t> indices = {0, 500, 5000};
    PackedBuffer<T> px(toBuffer(signal), indices);
    auto expectedVar = toVector(vdsp::biquad::lowpass(px, cutoffBuffer, sf, Q, 256).buffer());
    auto *varPtr = px.buffer().data();
    vdsp::biquad::lowpass_(px, cutoffBuffer, sf, Q, 256);
    check(expectedVar.size() == n && px.size() == n && px.buffer().data() == varPtr &&
              std::memcmp(px.buffer().data(), expectedVar.data(), n * sizeof(T)) == 0,
          std::string(label) + " in-place varlen");

    const std::vector<size_t> aligned = {0, 1024, 3072};
    PackedBuffer<T> alignedBuf(toBuffer(signal), aligned);
    auto expectedAligned =
        toVector(vdsp::biquad::lowpass(alignedBuf, cutoffBuffer, sf, Q, 256).buffer());
    auto *data = alignedBuf.buffer().data();
    auto &result = (vdsp::biquad::lowpass_(alignedBuf, cutoffBuffer, sf, Q, 256));
    check(expectedAligned.size() == n && result.size() == n && &result == &alignedBuf &&
              result.buffer().data() == data &&
              std::memcmp(data, expectedAligned.data(), n * sizeof(T)) == 0,
          std::string(label) + " in-place varlen aligned (no split chunks)");
}

template<typename T>
void testDcGain(double sf, const char *label) {
    const size_t n = 48000;
    const double Q = 1.0 / std::sqrt(2.0);
    Buffer<T> ones(n, static_cast<T>(1.0));
    auto cutoff = toBuffer(makeCutoff<T>(n, 500.0, 20000.0, false));

    auto low = vdsp::biquad::lowpass(ones, cutoff, sf, Q, 256);
    check(low.size() == n, "lowpass DC length");
    if (low.size() != n) return;
    double lowTail = 0.0;
    for (size_t i = n - 1000; i < n; ++i) lowTail += static_cast<double>(low[i]);
    lowTail /= 1000.0;
    check(std::fabs(lowTail - 1.0) < 1e-6,
          std::string(label) + " lowpass DC gain=" + std::to_string(lowTail));

    auto high = vdsp::biquad::highpass(ones, cutoff, sf, Q, 256);
    check(high.size() == n, "highpass DC length");
    if (high.size() != n) return;
    double highTail = 0.0;
    for (size_t i = n - 1000; i < n; ++i) highTail += std::fabs(static_cast<double>(high[i]));
    highTail /= 1000.0;
    check(highTail < 1e-9, std::string(label) + " highpass DC leakage=" + std::to_string(highTail));
}

template<typename T>
void testPackedFilter(Backend backend, double tolerance, const std::vector<T> &signal,
                      const std::vector<T> &cutoff, const std::vector<size_t> &indices,
                      size_t chunk, double q, Type type, const std::vector<double> &expected,
                      double gainDb = 0.0) {
    PackedBuffer<T> x(toBuffer(signal), indices), cut(toBuffer(cutoff), indices);
    if (backend != Backend::Cpu) x.copy_to_device(backend);
    auto verify = [&](PackedBuffer<T> &out) {
        check(out.indices() == indices, "packed reset positions");
        if (backend != Backend::Cpu) {
            check(out.buffer().device_dirty(), "packed result stays on device");
            out.copy_to_host();
        }
        const auto values = toVector(out.buffer());
        check(relativeRms(expected, values) < tolerance, "packed filter relative RMS");
        if (values.size() != expected.size()) return;
        for (size_t i = 0; i < values.size(); ++i) {
            const double limit = tolerance * std::max(1.0, std::abs(expected[i]));
            if (!(std::abs(values[i] - expected[i]) < limit)) {
                check(false, "packed filter sample " + std::to_string(i));
                break;
            }
        }
    };
    auto out = [&] {
        switch (type) {
        case Type::LowPass: return vdsp::biquad::lowpass(x, cut, 48000, q, chunk);
        case Type::HighPass: return vdsp::biquad::highpass(x, cut, 48000, q, chunk);
        case Type::BandPass: return vdsp::biquad::bandpass(x, cut, 48000, q, chunk);
        case Type::Notch: return vdsp::biquad::notch(x, cut, 48000, q, chunk);
        case Type::AllPass: return vdsp::biquad::allpass(x, cut, 48000, q, chunk);
        case Type::Peaking: return vdsp::biquad::peaking(x, cut, 48000, q, gainDb, chunk);
        case Type::LowShelf: return vdsp::biquad::lowshelf(x, cut, 48000, q, gainDb, chunk);
        case Type::HighShelf: return vdsp::biquad::highshelf(x, cut, 48000, q, gainDb, chunk);
        }
        throw std::runtime_error("unreachable");
    }();
    verify(out);
    auto generic = vdsp::biquad::filter(x, cut, 48000, q, chunk, type, gainDb);
    verify(generic);
    auto *data = x.buffer().data();
    auto &updated = vdsp::biquad::filter_(x, cut, 48000, q, chunk, type, gainDb);
    check(&updated == &x && data == x.buffer().data(), "packed filter preserves storage");
    verify(x);
}

template<typename T>
void testNumerical(Backend backend, double tolerance) {
    using namespace numerical;
    auto run = [&](Type type, double q, const auto &expected, const std::vector<T> &cutoff,
                   double gainDb = 0.0, double tol = 0.0) {
        testPackedFilter(backend, tol > 0.0 ? tol : tolerance,
                         std::vector<T>(samples.begin(), samples.end()), cutoff, starts, 4, q,
                         type, {expected.begin(), expected.end()}, gainDb);
    };
    const std::vector<T> cutoff(low.begin(), low.end());
    run(Type::LowPass, 0.707, bq_low, cutoff);
    run(Type::HighPass, 0.707, bq_high, cutoff);
    run(Type::BandPass, 0.707, bq_bandpass, cutoff);
    run(Type::Notch, 0.707, bq_notch, cutoff);
    run(Type::AllPass, 0.707, bq_allpass, cutoff);
    run(Type::Peaking, 0.707, bq_peaking, cutoff, 6.0);
    run(Type::LowShelf, 0.707, bq_lowshelf, cutoff, -6.0);
    run(Type::HighShelf, 0.707, bq_highshelf, cutoff, 6.0);
    if (backend == Backend::Cpu) {
        const double stressTol = std::same_as<T, double> ? 1e-10 : tolerance;
        run(Type::LowPass, 50, bq_resonant, cutoff);
        run(Type::HighPass, 0.1, bq_damped, cutoff);
        run(Type::Peaking, 20.0, bq_peaking_extreme, cutoff, 24.0, stressTol);
        run(Type::LowShelf, 2.0, bq_lowshelf_extreme, cutoff, -24.0, stressTol);
        const std::vector<T> huge(samples.size(), T(1e8)), tiny(samples.size(), T(1e-35));
        run(Type::LowPass, 0.707, bq_max, huge);
        run(Type::HighPass, 0.707, bq_min, tiny);
        run(Type::HighShelf, 0.707, bq_highshelf_max, huge, 12.0);
        run(Type::Notch, 0.707, bq_notch_min, tiny);
    }

    // Exercise more than 64 aligned resets or split chunks, including a short tail.
    constexpr size_t chunk = 16, n = 80 * chunk + 3;
    const auto signal = makeSignal<T>(n, 0.25, 73);
    const auto sweep = makeCutoff<T>(n, 200, 3000, true);
    for (size_t offset : {0, 5}) {
        std::vector<size_t> indices{0};
        for (size_t i = chunk + offset; i < n; i += chunk) indices.push_back(i);
        for (auto type : {Type::LowPass, Type::HighPass}) {
            const auto ref = reference(toDouble(signal), toDouble(sweep), 48000, 0.707, chunk,
                                       type, indices);
            testPackedFilter(backend, tolerance, signal, sweep, indices, chunk, 0.707, type, ref);
        }
    }
}

template<typename T>
void testDegenerateShapes(double sf, double tolerance, const char *label) {
    const double Q = 1.0 / std::sqrt(2.0);
    for (auto type : {Type::LowPass, Type::HighPass}) {
        const std::vector<T> signal{T(0.5)}, cutoff{T(1000)};
        auto x = toBuffer(signal), cut = toBuffer(cutoff);
        const auto ref = reference(toDouble(signal), toDouble(cutoff), sf, Q, 1, type);
        auto out = type == Type::LowPass ? vdsp::biquad::lowpass(x, cut, sf, Q, 1)
                                         : vdsp::biquad::highpass(x, cut, sf, Q, 1);
        if (type == Type::LowPass) vdsp::biquad::lowpass_(x, cut, sf, Q, 1);
        else vdsp::biquad::highpass_(x, cut, sf, Q, 1);
        check(relativeRms(ref, toVector(out)) < tolerance && relativeRms(ref, toVector(x)) < tolerance,
              std::string(label) + " single sample vs serial");

        const std::vector<T> values{T(0.5), T(-0.25), T(0.75)}, freqs(3, T(1000));
        const std::vector<size_t> indices{0, 1, 2};
        const auto expected = reference(toDouble(values), toDouble(freqs), sf, Q, 2, type, indices);
        testPackedFilter(Backend::Cpu, tolerance, values, freqs, indices, 2, Q, type, expected);
    }
}

template<typename T>
void testChunkTails(double sf, double tolerance) {
    const auto shortSignal = makeSignal<T>(257, 0.25, 12);
    const auto shortCut = makeCutoff<T>(257, 350.0, 5000.0, true);
    const auto out = vdsp::biquad::lowpass(toBuffer(shortSignal), toBuffer(shortCut), sf, 0.707, 256);
    const auto ref = reference(toDouble(shortSignal), toDouble(shortCut), sf, 0.707, 256, Type::LowPass);
    check(relativeRms(ref, toVector(out)) < tolerance, "one-sample final chunk vs serial");

    std::vector<T> wide(256);
    for (size_t i = 0; i < wide.size(); ++i)
        wide[i] = static_cast<T>(i % 64 < 32 ? 1e36 : 1e-35);
    const auto wideSignal = makeSignal<T>(wide.size(), 0.25, 12);
    const auto wideOut = vdsp::biquad::lowpass(toBuffer(wideSignal), toBuffer(wide), sf, 0.707, 128);
    const auto wideRef = reference(toDouble(wideSignal), toDouble(wide), sf, 0.707, 128, Type::LowPass);
    check(relativeRms(wideRef, toVector(wideOut)) < tolerance, "wide cutoff range vs serial");

    const auto signal = makeSignal<T>(259, 0.25, 12);
    const auto cutoff = makeCutoff<T>(signal.size(), 350.0, 5000.0, true);
    const auto cut = toBuffer(cutoff);
    const std::vector<size_t> indices{0, 1, 2, 6, 7, 10, 13, 113, 255, 257, 258};
    for (size_t chunk : {1, 2, 3, 4, 5, 6, 7, 9, 13, 31, 128, 258, 259}) {
        auto x = toBuffer(signal);
        const auto fixed = vdsp::biquad::highpass(x, cut, sf, 0.707, chunk);
        const auto highRef = reference(toDouble(signal), toDouble(cutoff), sf, 0.707, chunk,
                                       Type::HighPass);
        check(relativeRms(highRef, toVector(fixed)) < tolerance, "highpass chunk tail vs serial");
        vdsp::biquad::highpass_(x, cut, sf, 0.707, chunk);
        check(toVector(x) == toVector(fixed), "fixed chunk tail in-place parity");

        PackedBuffer<T> px(toBuffer(signal), indices);
        const auto packed = vdsp::biquad::lowpass(px, cut, sf, 0.707, chunk);
        vdsp::biquad::lowpass_(px, cut, sf, 0.707, chunk);
        check(toVector(px.buffer()) == toVector(packed.buffer()), "packed chunk tail in-place parity");
        const auto expected =
            reference(toDouble(signal), toDouble(cutoff), sf, 0.707, chunk, Type::LowPass, indices);
        check(relativeRms(expected, toVector(px.buffer())) < tolerance, "packed chunk tail vs serial");
    }
}

template<typename T>
void testInvalidArguments() {
    const double sf = 48000.0;
    const double Q = 1.0 / std::sqrt(2.0);
    auto signal = toBuffer(makeSignal<T>(100, 0.25, 1));
    auto cutoff = toBuffer(makeCutoff<T>(100, 1000.0, 2000.0, false));

    auto throwsInvalid = [](auto &&fn) {
        try {
            fn();
        } catch (const std::invalid_argument &) {
            return true;
        } catch (...) {
            return false;
        }
        return false;
    };

    check(throwsInvalid([&] {
              Buffer<T> bad(99, static_cast<T>(1000));
              (void)vdsp::biquad::lowpass(signal, bad, sf, Q, 64);
          }),
          "mismatched cutOff length throws");
    check(throwsInvalid([&] { (void)vdsp::biquad::lowpass(signal, cutoff, sf, Q, 0); }),
          "chunkSize 0 throws");
    for (double v : {0., -1., std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()}) {
        check(throwsInvalid([&] { (void)vdsp::biquad::lowpass(signal, cutoff, v, Q, 64); }),
              "invalid sample rate throws");
        check(throwsInvalid([&] { (void)vdsp::biquad::lowpass(signal, cutoff, sf, v, 64); }),
              "invalid Q throws");
    }
    const double inf = std::numeric_limits<double>::infinity();
    for (double gain : {std::nextafter(200.0, inf), std::nextafter(-200.0, -inf),
                        std::nan(""), inf, -inf}) {
        check(throwsInvalid([&] {
                  (void)vdsp::biquad::filter(signal, cutoff, sf, Q, 64, Type::Notch, gain);
              }), "invalid gain rejected even for non-gain types");
        check(throwsInvalid([&] {
                  vdsp::biquad::peaking_(signal, cutoff, sf, Q, gain, 64);
              }), "invalid gain rejected in place");
    }
    for (int value : {8, 256, 257, -1, -256}) {
        check(throwsInvalid([&] {
                  (void)vdsp::biquad::filter(signal, cutoff, sf, Q, 64, static_cast<Type>(value));
              }),
              "invalid type throws");
    }
    check(throwsInvalid([&] {
              Buffer<T> bad(cutoff);
              bad[3] = static_cast<T>(-1.0);
              (void)vdsp::biquad::lowpass(signal, bad, sf, Q, 64);
          }),
          "negative cutOff throws");
    check(throwsInvalid([&] {
              Buffer<T> bad(cutoff);
              bad[3] = static_cast<T>(std::nan(""));
              (void)vdsp::biquad::lowpass(signal, bad, sf, Q, 64);
          }),
          "NaN cutOff throws");
    check(throwsInvalid([&] {
              Buffer<T> bad(cutoff);
              bad[99] = std::numeric_limits<T>::infinity();
              (void)vdsp::biquad::lowpass(signal, bad, sf, Q, 64);
          }),
          "infinite cutOff at the end throws");
    check(throwsInvalid([&] {
              (void)vdsp::biquad::lowpass(signal, cutoff, sf, Q, 64, static_cast<Backend>(-1));
          }),
          "invalid backend rejected");
    check(throwsInvalid([&] {
              (void)vdsp::biquad::lowpass(signal, cutoff, sf, Q,
                                          static_cast<std::size_t>(std::numeric_limits<int32_t>::max()));
          }),
          "oversized chunk rejected");
}

void testThreadSafety() {
    const double sf = 48000.0;
    const double Q = 1.0 / std::sqrt(2.0);
    const size_t n = 12000;
    const size_t chunk = 128;

    struct Job {
        std::vector<float> signal;
        std::vector<float> cutoff;
        std::vector<double> expected;
    };
    std::vector<Job> jobs;
    for (int t = 0; t < 8; ++t) {
        Job job;
        job.signal = makeSignal<float>(n, 0.25, static_cast<unsigned>(100 + t));
        job.cutoff = makeCutoff<float>(n, 100.0 + 50.0 * t, 3000.0, true);
        job.expected = reference(toDouble(job.signal), toDouble(job.cutoff), sf, Q, chunk, Type::LowPass);
        jobs.push_back(std::move(job));
    }

    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&, t] {
            try {
                for (int iter = 0; iter < 3; ++iter) {
                    auto out = vdsp::biquad::lowpass(toBuffer(jobs[t].signal),
                                                     toBuffer(jobs[t].cutoff), sf, Q, chunk);
                    const double rel = relativeRms(jobs[t].expected, toVector(out));
                    if (!(rel < 1e-6)) ++failures;
                }
            } catch (const std::exception &e) {
                std::printf("THREAD FAILURE: %s\n", e.what());
                ++failures;
            }
        });
    }
    for (auto &thread : threads) thread.join();
    check(failures.load() == 0, "concurrent calls from multiple threads");
}

template<vdsp::Sample T>
void testInputAliases(Backend backend) {
    for (int offset : {0, 1}) {
        for (bool varlen : {false, true}) {
            std::vector<T> storage(74);
            for (int i = 0; i < 74; ++i) storage[static_cast<std::size_t>(i)] = static_cast<T>(200 + i);
            Buffer<T> x(storage.data(), 73, true);
            Buffer<T> cut(storage.data() + offset, 73, true);
            const std::vector<std::size_t> indices =
                varlen ? std::vector<std::size_t>{0, 3, 32} : std::vector<std::size_t>{};
            auto expected =
                reference(toDouble(toVector(x)), toDouble(toVector(cut)), 48000, 0.707, 16,
                          Type::LowPass, indices);
            if (backend != Backend::Cpu) x.copy_to_device(backend);
            if (varlen) {
                PackedBuffer<T> px(std::move(x), indices);
                vdsp::biquad::lowpass_(px, cut, 48000, 0.707, 16);
                if (backend != Backend::Cpu) px.copy_to_host();
                const double tol = backend != Backend::Cpu ? 1e-4 : (sizeof(T) == 8 ? 1e-12 : 1e-6);
                check(relativeRms(expected, toVector(px.buffer())) < tol,
                      "in-place varlen x/cutoff overlap vs serial");
            } else {
                vdsp::biquad::lowpass_(x, cut, 48000, 0.707, 16);
                if (backend != Backend::Cpu) x.copy_to_host();
                const double tol = backend != Backend::Cpu ? 1e-4 : (sizeof(T) == 8 ? 1e-12 : 1e-6);
                check(relativeRms(expected, toVector(x)) < tol,
                      "in-place x/cutoff overlap vs serial");
            }
        }
    }
}

template<typename F>
void checkInvalid(F &&fn, const char *message) {
    bool threw = false;
    try { fn(); } catch (const std::invalid_argument &) { threw = true; }
    check(threw, message);
}

template<typename T>
void testCutoffLimits(double tolerance) {
    using Limits = std::numeric_limits<T>;
    const double sf = 48000.0, Q = 0.707;
    // Exercise each position in an odd-length validation scan.
    const std::vector<T> values{Limits::denorm_min(), Limits::min(), T{1000}, Limits::max(),
                                Limits::denorm_min(), std::nextafter(Limits::min(), T{0}), Limits::max()};
    const auto samples = makeSignal<T>(values.size(), 0.25, 18);
    const auto signal = toBuffer(samples);
    auto cutoff = toBuffer(values);
    const auto expected = reference(toDouble(samples), toDouble(values), sf, Q, 1, Type::LowPass);
    const auto output = vdsp::biquad::lowpass(signal, cutoff, sf, Q, 1);
    check(relativeRms(expected, toVector(output)) < tolerance, "positive cutoff limits vs serial");

    for (T value : {T{-0.0}, T{+0.0}, -Limits::denorm_min(), T{-1}, Limits::quiet_NaN(),
                    -Limits::infinity(), Limits::infinity()}) {
        for (size_t i = 0; i < values.size(); ++i) {
            cutoff[i] = value;
            checkInvalid([&] { (void)vdsp::biquad::lowpass(signal, cutoff, sf, Q, 1); },
                         "reject nonpositive or nonfinite cutoff");
            cutoff[i] = values[i];
        }
    }
}

void testPackedWaves() {
    const double sf = 48000.0, Q = 0.707;
    auto checkWaves = [&](const char *label, const std::vector<size_t> &lengths, size_t chunk) {
        std::vector<size_t> indices;
        indices.reserve(lengths.size());
        size_t n = 0;
        for (size_t length : lengths) {
            indices.push_back(n);
            n += length;
        }
        const auto signal = makeSignal<double>(n, 0.25, 77);
        const auto cutoff = makeCutoff<double>(n, 200.0, 3000.0, true);
        PackedBuffer<double> px(toBuffer(signal), indices);
        const auto out = vdsp::biquad::lowpass(px, toBuffer(cutoff), sf, Q, chunk);
        check(out.indices() == indices, std::string(label) + " preserves packed indices");
        const auto expected = reference(signal, cutoff, sf, Q, chunk, Type::LowPass, indices);
        check(relativeRms(expected, toVector(out.buffer())) < 1e-12,
              std::string(label) + " wave parity vs serial");
    };
    // The aligned batch has 196,608 chunks. The mixed batch has a wave boundary at 800,000.
    checkWaves("aligned", std::vector<size_t>(8, 196608), 8);
    checkWaves("split mixed", {500000, 300000, 500000, 300017}, 256);

    // At the wave threshold, only the first wave has a constant cutoff.
    // Equal endpoints must not hide a change or a NaN in an interior task.
    {
        constexpr size_t count = 65536 * 16;
        const std::vector<size_t> indices{0, 384000, 768000, 960000};
        const auto x = makeSignal<double>(count, 0.25, 31);
        PackedBuffer<double> batch(toBuffer(x), indices);
        std::vector<double> cutoff(count, 1500.0);
        cutoff[900000] = 3000.0;
        auto control = toBuffer(cutoff);
        const auto out = vdsp::biquad::lowpass(batch, control, sf, Q, 16);
        const auto expected = reference(x, cutoff, sf, Q, 16, Type::LowPass, indices);
        check(relativeRms(expected, toVector(out.buffer())) < 1e-12, "constant and varying waves");
        control[900000] = std::numeric_limits<double>::quiet_NaN();
        checkInvalid([&] { (void)vdsp::biquad::lowpass(batch, control, sf, Q, 16); },
                     "rejects invalid cutoff inside a wave with equal endpoints");
    }

    constexpr size_t n = 23 * 192000;
    std::vector<size_t> starts;
    for (size_t i = 0; i < n; i += 192000) starts.push_back(i);
    PackedBuffer<double> px(Buffer<double>(n, 0.25), starts);
    Buffer<double> badCutoff(n, 1500.0);
    badCutoff[n - 1] = std::numeric_limits<double>::quiet_NaN();
    checkInvalid([&] { (void)vdsp::biquad::lowpass(px, badCutoff, sf, Q, 32); },
                 "rejects invalid cutoff in the last wave");
}

int testGpu() {
    int tested = 0;
    const double sf = 48000, Q = 1.0 / std::sqrt(2.0);
    for (auto backend : {Backend::Metal, Backend::Cuda, Backend::OpenCL}) {
        if (!vdsp::backend_enabled(backend)) continue;
        ++tested;
        testNumerical<float>(backend, 1e-4);
        testInputAliases<float>(backend);
        testRbj<float>(backend, 1e-4);
        for (int n : {1, 17, 4099}) {
            const auto signal = makeSignal<float>(n, 0.25, 91);
            const auto cutoff = makeCutoff<float>(n, 200.0, 3000.0, true);
            for (std::size_t chunk : {std::size_t(1), std::size_t(64), std::size_t(1024)}) {
                for (auto type : {Type::LowPass, Type::HighPass}) {
                    auto x = toBuffer(signal), cut = toBuffer(cutoff);
                    checkInvalid([&] { (void)vdsp::biquad::filter(x, cut, sf, Q, chunk, type, backend); },
                                 "GPU rejects implicit upload");
                    x.copy_to_device(backend);
                    auto cpu = vdsp::biquad::filter(x, cut, sf, Q, chunk, type, Backend::Cpu);
                    check(!cpu.has_device_allocation(), "CPU override returns host storage");
                    checkInvalid([&] { vdsp::biquad::filter_(x, cut, sf, Q, chunk, type, Backend::Cpu); },
                                 "CPU override rejects uploaded destinations");
                    const auto expected = reference(toDouble(signal), toDouble(cutoff), sf, Q, chunk, type);
                    auto out = vdsp::biquad::filter(x, cut, sf, Q, chunk, type, backend);
                    check(out.size() == static_cast<std::size_t>(n) && out.device_dirty() &&
                              out.has_device_allocation(), "GPU direct output remains device-resident");
                    checkInvalid([&] { (void)vdsp::biquad::filter(out, cut, sf, Q, chunk, type, Backend::Cpu); },
                                 "CPU rejects stale host input");
                    checkInvalid([&] { (void)vdsp::biquad::filter(x, out, sf, Q, chunk, type, backend); },
                                 "cutoff validation rejects stale host copy");
                    auto twice = vdsp::biquad::filter(out, cut, sf, Q, chunk, type, backend);
                    check(twice.device_dirty(), "GPU chain stays device-resident");
                    out.copy_to_host();
                    twice.copy_to_host();
                    check(relativeRms(expected, toVector(out)) < 1e-4, "GPU fixed vs serial");
                    const auto expectedTwice =
                        reference(toDouble(toVector(out)), toDouble(cutoff), sf, Q, chunk, type);
                    check(relativeRms(expectedTwice, toVector(twice)) < 1e-4, "GPU chain vs serial");

                    auto inplace = toBuffer(signal);
                    inplace.copy_to_device(backend);
                    auto *host = inplace.data();
                    vdsp::biquad::filter_(inplace, cut, sf, Q, chunk, type);
                    check(inplace.data() == host && inplace.device_dirty(), "GPU in-place preserves storage");
                    inplace.copy_to_host();
                    check(relativeRms(expected, toVector(inplace)) < 1e-4, "GPU in-place vs serial");
                }
            }
        }
        auto xd = Buffer<double>(8, 0.1), cd = Buffer<double>(8, 1000.0);
        xd.copy_to_device(backend);
        checkInvalid([&] { (void)vdsp::biquad::lowpass(xd, cd, sf, Q, 4, backend); },
                     "double GPU rejects implicit CPU fallback");
    }
    if (!tested) { std::printf("SKIP: no GPU backend built\n"); return 77; }
    std::printf("GPU tests: %d backend(s), %d failure(s)\n", tested, g_failures);
    return g_failures ? 1 : 0;
}

}  // namespace

int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--gpu") return testGpu();
        std::printf("vdsp::biquad tests\n");
        testThreadSafety();
        const double sf = 48000.0;
        auto run = [](const char *name, auto &&fn) {
            std::printf("[%s]\n", name);
            fn();
        };

        run("RBJ accuracy", [] {
            testRbj<double>(Backend::Cpu, 1e-12);
            testRbj<float>(Backend::Cpu, 1e-6);
        });
        run("RBJ overloads", testOverloads);
        run("RBJ magnitude", testFrequencyResponse);
        run("RBJ stress", testStress);
        run("SciPy and packed resets", [&] {
            testNumerical<double>(Backend::Cpu, 1e-12);
            testNumerical<float>(Backend::Cpu, 1e-6);
        });
        run("f64 constant cutoff", [&] { testConstantCutoff<double>(sf, 1e-12, "f64"); });
        run("f64 chunk size invariance", [&] { testChunkSizeInvariance<double>(sf, 1e-12, "f64"); });
        run("f64 cutoff sweep", [&] { testSweepCutoff<double>(sf, 1e-12, "f64"); });
        run("f64 varlen", [&] { testVarlen<double>(sf, 1e-12, "f64"); });
        run("f64 varlen many resets", [&] { testVarlenManyResets<double>(sf, 1e-12, "f64"); });
        run("f64 varlen per sequence", [&] { testVarlenMatchesPerSequence<double>(sf, 1e-12, "f64"); });
        run("f64 in place", [&] { testInPlace<double>(sf, "f64"); });
        run("f64 chunk tails", [&] { testChunkTails<double>(sf, 1e-12); });
        run("f64 dc gain", [&] { testDcGain<double>(sf, "f64"); });
        run("f64 degenerate shapes", [&] { testDegenerateShapes<double>(sf, 1e-12, "f64"); });

        run("f32 constant cutoff", [&] { testConstantCutoff<float>(sf, 1e-6, "f32"); });
        run("f32 chunk size invariance", [&] { testChunkSizeInvariance<float>(sf, 1e-6, "f32"); });
        run("f32 cutoff sweep", [&] { testSweepCutoff<float>(sf, 1e-6, "f32"); });
        run("f32 varlen", [&] { testVarlen<float>(sf, 1e-6, "f32"); });
        run("f32 varlen many resets", [&] { testVarlenManyResets<float>(sf, 1e-6, "f32"); });
        run("f32 varlen per sequence", [&] { testVarlenMatchesPerSequence<float>(sf, 1e-6, "f32"); });
        run("f32 in place", [&] { testInPlace<float>(sf, "f32"); });
        run("f32 chunk tails", [&] { testChunkTails<float>(sf, 1e-6); });
        run("f32 dc gain", [&] { testDcGain<float>(sf, "f32"); });
        run("f32 degenerate shapes", [&] { testDegenerateShapes<float>(sf, 1e-6, "f32"); });

        run("f64 cutoff limits", [] { testCutoffLimits<double>(1e-12); });
        run("f32 cutoff limits", [] { testCutoffLimits<float>(1e-6); });
        run("f64 packed waves", testPackedWaves);
        run("invalid arguments", [&] {
            testInvalidArguments<double>();
            testInvalidArguments<float>();
        });
        run("input aliases", [&] {
            PackedBuffer<float> samples(Buffer<float>(17, 1.f), {0, 5});
            PackedBuffer<float> controls(Buffer<float>(17, 1000.f), {0, 5});
            PackedBuffer<float> bad(Buffer<float>(17, 1000.f), {0, 6});
            auto y = vdsp::biquad::lowpass(samples, controls, 48000, 0.707, 4);
            vdsp::biquad::lowpass_(samples, controls, 48000, 0.707, 4);
            check(toVector(y.buffer()) == toVector(samples.buffer()), "packed cutoff alignment");
            checkInvalid([&] { vdsp::biquad::highpass_(samples, bad, 48000, 0.707, 4); },
                         "reject mismatched cutoff indices");
            testInputAliases<float>(Backend::Cpu);
            testInputAliases<double>(Backend::Cpu);
        });

        if (g_failures != 0) {
            std::printf("%d FAILURE(S)\n", g_failures);
            return 1;
        }
        std::printf("all tests passed\n");
        return 0;
    } catch (const std::exception &e) {
        std::printf("FATAL: %s\n", e.what());
        return 1;
    }
}
