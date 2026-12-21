// Compare the affine scan with an independent serial double-precision RBJ filter.
#include "vdsp/biquad.hpp"
#include "benchmark/biquad/common.hpp"
#include "example/biquad/common.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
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

using vdsp::BiquadType;
using vdsp::HighPass;
using vdsp::LowPass;

int g_failures = 0;

void check(bool condition, const std::string &message) {
    if (!condition) {
        std::printf("FAIL: %s\n", message.c_str());
        ++g_failures;
    }
}

void testHelperUploads() {
    halide_device_interface_t device{};
    device.copy_to_device = [](void *context, halide_buffer_t *, const halide_device_interface_t *) -> int {
        ++*static_cast<int *>(context);
        return halide_error_code_copy_to_device_failed;
    };
    const auto probe = [&](Halide::Runtime::Buffer<float> buffer, const std::string &name) {
        int calls = 0;
        check(buffer.host_dirty(), name + " marks host data dirty");
        const int status = buffer.copy_to_device(&device, &calls);
        check(calls == 1 && status == halide_error_code_copy_to_device_failed,
              name + " attempts the initial device upload");
    };
    const std::vector<float> samples{0.5f, -0.25f, 0.125f};
    probe(example::toBuffer(samples), "example::toBuffer");
    probe(benchmark::toBuffer(samples), "benchmark::toBuffer");
}

struct Coeffs {
    double b0, b1, b2, a1, a2;
};

Coeffs designCoeffs(double fc, double sf, double Q, BiquadType type) {
    fc = std::clamp(fc, sf * 1e-9, sf * 0.5 * (1.0 - 1e-6));
    const double w0 = 2.0 * std::numbers::pi * fc / sf;
    const double cw = std::cos(w0);
    const double sw = std::sin(w0);
    const double alpha = sw / (2.0 * Q);
    const double a0 = 1.0 + alpha;
    Coeffs c{};
    if (type == LowPass) {
        c.b0 = (1.0 - cw) / 2.0 / a0;
        c.b1 = (1.0 - cw) / a0;
        c.b2 = c.b0;
    } else {
        c.b0 = (1.0 + cw) / 2.0 / a0;
        c.b1 = -(1.0 + cw) / a0;
        c.b2 = c.b0;
    }
    c.a1 = (-2.0 * cw) / a0;
    c.a2 = (1.0 - alpha) / a0;
    return c;
}

// Serial reference.  `indices` empty means one sequence spanning all samples.
//
// Semantics: the chunk grid is global (chunks start at multiples of chunkSize),
// and every chunk is split at the sequence starts that fall inside it.  Each
// piece gets its own coefficients from the logmeanexp of just its own samples;
// a sequence start resets the filter state at exactly that sample.
std::vector<double> reference(const std::vector<double> &x,
                              const std::vector<double> &cutOff,
                              double sf, double Q, size_t chunkSize,
                              BiquadType type,
                              const std::vector<size_t> &indices = {}) {
    const size_t n = x.size();
    std::vector<double> y(n, 0.0);
    double d1 = 0.0, d2 = 0.0;
    size_t nextBoundary = 0;
    auto runPiece = [&](size_t begin, size_t end) {
        const size_t len = end - begin;
        double logSum = 0.0;
        for (size_t i = 0; i < len; ++i) {
            logSum += std::log(std::max(cutOff[begin + i], 1e-30));
        }
        const Coeffs c = designCoeffs(std::exp(logSum / static_cast<double>(len)), sf, Q, type);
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
        // A sequence start exactly on the chunk boundary resets the state.
        if (nextBoundary < indices.size() && indices[nextBoundary] == pos) {
            d1 = 0.0;
            d2 = 0.0;
            ++nextBoundary;
        }
        size_t prev = 0;
        while (nextBoundary < indices.size() && indices[nextBoundary] < pos + len) {
            const size_t rel = indices[nextBoundary] - pos;
            runPiece(pos + prev, pos + rel);
            d1 = 0.0;
            d2 = 0.0;
            prev = rel;
            ++nextBoundary;
        }
        runPiece(pos + prev, pos + len);
    }
    return y;
}

template<typename T>
std::vector<T> toVector(const Halide::Runtime::Buffer<T> &buffer) {
    std::vector<T> v(static_cast<size_t>(buffer.dim(0).extent()));
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = buffer(static_cast<int>(i));
    }
    return v;
}

template<typename T>
Halide::Runtime::Buffer<T> toBuffer(const std::vector<T> &v) {
    Halide::Runtime::Buffer<T> buffer(static_cast<int>(v.size()));
    for (size_t i = 0; i < v.size(); ++i) {
        buffer(static_cast<int>(i)) = v[i];
    }
    return buffer;
}

template<typename T>
std::vector<double> toDouble(const std::vector<T> &v) {
    return std::vector<double>(v.begin(), v.end());
}

// Relative RMS error between reference and (possibly single precision) output.
template<typename T>
double relativeRms(const std::vector<double> &ref, const std::vector<T> &got) {
    double signal = 0.0, error = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        signal += ref[i] * ref[i];
        const double d = ref[i] - static_cast<double>(got[i]);
        error += d * d;
    }
    return std::sqrt(error / std::max(signal, 1e-300));
}

template<typename T>
double maxAbsDiff(const std::vector<double> &ref, const std::vector<T> &got) {
    double m = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        m = std::max(m, std::fabs(ref[i] - static_cast<double>(got[i])));
    }
    return m;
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
    // Explicit automation curve: constant or exponential sweep.
    std::vector<T> v(n);
    for (size_t i = 0; i < n; ++i) {
        const double t = n > 1 ? static_cast<double>(i) / static_cast<double>(n - 1) : 0.0;
        v[i] = static_cast<T>(sweep ? f0 * std::pow(f1 / f0, t) : f0);
    }
    return v;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

// Blockwise vs the serial reference for a fixed (constant) cutoff, across many
// chunk sizes.  With a constant cutoff the coefficients do not depend on the
// chunking, so all chunk sizes must produce the same filter.
template<typename T>
void testConstantCutoff(double sf, double tolerance, const char *label) {
    const size_t n = 48000;
    const double Q = 1.0 / std::sqrt(2.0);
    auto signal = makeSignal<T>(n, 0.25, 42);
    auto cutoff = makeCutoff<T>(n, 1000.0, 20000.0, false);

    for (size_t chunk : {size_t(1), size_t(7), size_t(64), size_t(128), size_t(256),
                         size_t(1024), size_t(48000), size_t(50000)}) {
        auto out = vdsp::biquad<T>(toBuffer(signal), toBuffer(cutoff), sf, Q, chunk, LowPass);
        auto ref = reference(toDouble(signal), toDouble(cutoff), sf, Q, chunk, LowPass);
        auto got = toVector(out);
        const double rel = relativeRms(ref, got);
        check(rel < tolerance, std::string(label) + " LowPass constant cutoff chunk=" +
                                   std::to_string(chunk) + " rel=" +
                                   std::to_string(rel));
    }
}

// Chunk-size invariance: with a constant cutoff the output must not depend on
// chunkSize (the coefficients are identical, only parallel decomposition changes).
template<typename T>
void testChunkSizeInvariance(double sf, double tolerance, const char *label) {
    const size_t n = 20000;
    const double Q = 1.0 / std::sqrt(2.0);
    auto signal = makeSignal<T>(n, 0.25, 7);
    auto cutoff = makeCutoff<T>(n, 500.0, 20000.0, false);
    auto base = toVector(vdsp::biquad<T>(toBuffer(signal), toBuffer(cutoff), sf, Q, 64, LowPass));
    for (size_t chunk : {size_t(1), size_t(16), size_t(128), size_t(512), size_t(1024)}) {
        auto out = toVector(vdsp::biquad<T>(toBuffer(signal), toBuffer(cutoff), sf, Q, chunk, LowPass));
        const double rel = relativeRms(toDouble(base), out);
        check(rel < tolerance, std::string(label) + " chunkSize invariance chunk=" +
                                   std::to_string(chunk) + " rel=" + std::to_string(rel));
    }
}

// Time-varying cutoff (log sweep) vs the serial reference.  Here the chunk
// length really matters: the coefficients are the logmeanexp over each chunk.
template<typename T>
void testSweepCutoff(double sf, double tolerance, const char *label) {
    const size_t n = 48000 * 2;
    const double Q = 1.0 / std::sqrt(2.0);
    auto signal = makeSignal<T>(n, 0.25, 11);
    auto cutoff = makeCutoff<T>(n, 20.0, 2000.0, true);
    for (size_t chunk : {size_t(64), size_t(128), size_t(256), size_t(1024)}) {
        auto out = vdsp::biquad<T>(toBuffer(signal), toBuffer(cutoff), sf, Q, chunk, LowPass);
        auto ref = reference(toDouble(signal), toDouble(cutoff), sf, Q, chunk, LowPass);
        const double rel = relativeRms(ref, toVector(out));
        check(rel < tolerance, std::string(label) + " LowPass sweep chunk=" +
                                   std::to_string(chunk) + " rel=" + std::to_string(rel));
    }
    for (size_t chunk : {size_t(128), size_t(256)}) {
        auto out = vdsp::biquad<T>(toBuffer(signal), toBuffer(cutoff), sf, Q, chunk, HighPass);
        auto ref = reference(toDouble(signal), toDouble(cutoff), sf, Q, chunk, HighPass);
        const double rel = relativeRms(ref, toVector(out));
        check(rel < tolerance, std::string(label) + " HighPass sweep chunk=" +
                                   std::to_string(chunk) + " rel=" + std::to_string(rel));
    }
}

// varlen: sequences are filtered independently from zero state, and the chunk
// grid stays aligned to the start of the packed signal.
template<typename T>
void testVarlen(double sf, double tolerance, const char *label) {
    const double Q = 1.0 / std::sqrt(2.0);
    std::vector<size_t> indices = {0, 137, 137 + 7000, 137 + 7000 + 1, 137 + 7000 + 1 + 50000};
    const size_t n = indices.back() + 9000;
    auto signal = makeSignal<T>(n, 0.25, 23);
    auto cutoff = makeCutoff<T>(n, 200.0, 3000.0, true);
    for (size_t chunk : {size_t(64), size_t(256), size_t(1024)}) {
        auto out = vdsp::biquad_varlen<T>(toBuffer(signal), toBuffer(cutoff), sf, Q,
                                          indices, chunk, LowPass);
        auto ref = reference(toDouble(signal), toDouble(cutoff), sf, Q, chunk, LowPass, indices);
        const double rel = relativeRms(ref, toVector(out));
        check(rel < tolerance, std::string(label) + " varlen chunk=" +
                                   std::to_string(chunk) + " rel=" + std::to_string(rel));
    }
}

// Packed sequences with several very short sequences inside one chunk: most
// chunks contain more than one reset, which exercises overlapping per-sample
// resets and the M = 0 chunk maps.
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
    for (size_t chunk : {size_t(4), size_t(16), size_t(64), size_t(256)}) {
        auto out = vdsp::biquad_varlen<T>(toBuffer(signal), toBuffer(cutoff), sf, Q,
                                          indices, chunk, LowPass);
        auto ref = reference(toDouble(signal), toDouble(cutoff), sf, Q, chunk, LowPass, indices);
        const double rel = relativeRms(ref, toVector(out));
        check(rel < tolerance, std::string(label) + " many resets chunk=" +
                                   std::to_string(chunk) + " rel=" + std::to_string(rel));
    }
}

// Filtering the concatenation with varlen must equal filtering each sequence
// on its own when every sequence boundary is aligned to the chunk grid (with
// unaligned boundaries the global chunk grid mixes the two sequences'
// coefficient windows, so equality no longer holds; that case is covered by
// the reference comparison above).
template<typename T>
void testVarlenMatchesPerSequence(double sf, double tolerance, const char *label) {
    const double Q = 1.0 / std::sqrt(2.0);
    std::vector<size_t> indices = {0, 1024, 3072};
    const size_t n = 3072 + 5120;
    auto signal = makeSignal<T>(n, 0.25, 31);
    auto cutoff = makeCutoff<T>(n, 100.0, 1500.0, true);
    const size_t chunk = 256;
    auto concatenated = toVector(vdsp::biquad_varlen<T>(
        toBuffer(signal), toBuffer(cutoff), sf, Q, indices, chunk, LowPass));

    for (size_t s = 0; s < indices.size(); ++s) {
        const size_t begin = indices[s];
        const size_t end = (s + 1 < indices.size()) ? indices[s + 1] : n;
        std::vector<T> xs(signal.begin() + static_cast<long>(begin),
                          signal.begin() + static_cast<long>(end));
        std::vector<T> cs(cutoff.begin() + static_cast<long>(begin),
                          cutoff.begin() + static_cast<long>(end));
        auto isolated = toVector(vdsp::biquad<T>(toBuffer(xs), toBuffer(cs), sf, Q, chunk, LowPass));
        const double rel = relativeRms(toDouble(isolated),
                                       std::vector<T>(concatenated.begin() + static_cast<long>(begin),
                                                      concatenated.begin() + static_cast<long>(end)));
        check(rel < tolerance, std::string(label) + " varlen sequence " + std::to_string(s) +
                                   " rel=" + std::to_string(rel));
    }
}

// The in-place entry points must produce exactly the same samples as the
// allocating ones.
template<typename T>
void testInPlace(double sf, const char *label) {
    const double Q = 1.0 / std::sqrt(2.0);
    const size_t n = 20000;
    auto signal = makeSignal<T>(n, 0.25, 5);
    auto cutoff = makeCutoff<T>(n, 80.0, 4000.0, true);
    for (size_t chunk : {size_t(1), size_t(128), size_t(1024)}) {
        auto expected = toVector(vdsp::biquad<T>(toBuffer(signal), toBuffer(cutoff), sf, Q,
                                                 chunk, HighPass));
        auto buffer = toBuffer(signal);
        auto cutoffBuffer = toBuffer(cutoff);
        vdsp::biquad_<T>(buffer, cutoffBuffer, sf, Q, chunk, HighPass);
        const auto got = toVector(buffer);
        check(std::memcmp(got.data(), expected.data(), n * sizeof(T)) == 0,
              std::string(label) + " in-place fixed chunk=" +
                                   std::to_string(chunk));
    }

    std::vector<size_t> indices = {0, 500, 5000};
    auto expectedVar = toVector(vdsp::biquad_varlen<T>(toBuffer(signal), toBuffer(cutoff), sf, Q,
                                                       indices, 256, LowPass));
    auto buffer = toBuffer(signal);
    auto cutoffBuffer = toBuffer(cutoff);
    vdsp::biquad_varlen_<T>(buffer, cutoffBuffer, sf, Q, indices, 256, LowPass);
    check(std::memcmp(buffer.data(), expectedVar.data(), n * sizeof(T)) == 0,
          std::string(label) + " in-place varlen");

    // Chunk-aligned sequence starts (numCross == 0) exercise the direct/gather
    // fast path in both allocating and in-place entry points.
    const std::vector<size_t> aligned = {0, 1024, 3072};
    auto expectedAligned = toVector(vdsp::biquad_varlen<T>(toBuffer(signal), toBuffer(cutoff), sf,
                                                           Q, aligned, 256, LowPass));
    auto alignedBuffer = toBuffer(signal);
    auto *data = alignedBuffer.data();
    auto &result = vdsp::biquad_varlen_<T>(alignedBuffer, cutoffBuffer, sf, Q, aligned, 256, LowPass);
    check(&result == &alignedBuffer && result.data() == data &&
          std::memcmp(data, expectedAligned.data(), n * sizeof(T)) == 0,
          std::string(label) + " in-place varlen aligned (numCross == 0)");
}

// Static response sanity checks: a lowpass keeps DC, a highpass removes it.
template<typename T>
void testDcGain(double sf, const char *label) {
    const size_t n = 48000;
    const double Q = 1.0 / std::sqrt(2.0);
    std::vector<T> ones(n, static_cast<T>(1.0));
    auto cutoff = makeCutoff<T>(n, 500.0, 20000.0, false);

    auto low = toVector(vdsp::biquad<T>(toBuffer(ones), toBuffer(cutoff), sf, Q, 256, LowPass));
    double lowTail = 0.0;
    for (size_t i = n - 1000; i < n; ++i) {
        lowTail += static_cast<double>(low[i]);
    }
    lowTail /= 1000.0;
    check(std::fabs(lowTail - 1.0) < 1e-6,
          std::string(label) + " lowpass DC gain=" + std::to_string(lowTail));

    auto high = toVector(vdsp::biquad<T>(toBuffer(ones), toBuffer(cutoff), sf, Q, 256, HighPass));
    double highTail = 0.0;
    for (size_t i = n - 1000; i < n; ++i) {
        highTail += std::fabs(static_cast<double>(high[i]));
    }
    highTail /= 1000.0;
    check(highTail < 1e-9, std::string(label) + " highpass DC leakage=" + std::to_string(highTail));
}

// A single-sample sequence (chunk of length 1) and other degenerate layouts.
template<typename T>
void testDegenerateShapes(double sf, const char *label) {
    const double Q = 1.0 / std::sqrt(2.0);
    {
        auto signal = makeSignal<T>(1, 0.25, 3);
        auto cutoff = makeCutoff<T>(1, 1000.0, 20000.0, false);
        auto out = toVector(vdsp::biquad<T>(toBuffer(signal), toBuffer(cutoff), sf, Q, 1, LowPass));
        check(out.size() == 1, std::string(label) + " single sample length");
    }
    {
        // varlen with a one-sample sequence in the middle
        std::vector<T> signal = {static_cast<T>(0.5), static_cast<T>(-0.25), static_cast<T>(0.75)};
        std::vector<T> cutoff = {static_cast<T>(1000.0), static_cast<T>(1000.0),
                                 static_cast<T>(1000.0)};
        std::vector<size_t> indices = {0, 1, 2};
        auto out = toVector(vdsp::biquad_varlen<T>(
            toBuffer(signal), toBuffer(cutoff), sf, Q, indices, 2, LowPass));
        auto ref = reference(toDouble(signal), toDouble(cutoff), sf, Q, 2, LowPass, indices);
        const double rel = relativeRms(ref, out);
        check(rel < 1e-6, std::string(label) + " varlen one-sample sequences rel=" +
                              std::to_string(rel));
    }
}

// Exercise every short recurrence tail, non-power-of-two chunk lookup,
// consecutive resets and a crossing in the final partial chunk.
template<typename T>
void testChunkTails(double sf, double tolerance) {
    // Four complete log tiles followed by one valid sample.
    const auto shortSignal = makeSignal<T>(257, 0.25, 12);
    const auto shortCut = makeCutoff<T>(257, 350.0, 5000.0, true);
    const auto out = vdsp::biquad(toBuffer(shortSignal), toBuffer(shortCut), sf, 0.707, 256, LowPass);
    const auto ref = reference(toDouble(shortSignal), toDouble(shortCut), sf, 0.707, 256, LowPass);
    check(relativeRms(ref, toVector(out)) < tolerance, "one-sample final chunk vs serial");

    // Multiplying the raw controls would overflow before reaching the small
    // values. The floor and exponent sum give a geometric mean of 1 kHz.
    std::vector<T> wide(256);
    for (size_t i = 0; i < wide.size(); ++i)
        wide[i] = static_cast<T>(i % 64 < 32 ? 1e36 : 1e-35);
    const auto wideSignal = makeSignal<T>(wide.size(), 0.25, 12);
    const auto wideOut = vdsp::biquad(toBuffer(wideSignal), toBuffer(wide), sf, 0.707, 128, LowPass);
    const auto wideRef = reference(toDouble(wideSignal), toDouble(wide), sf, 0.707, 128, LowPass);
    check(relativeRms(wideRef, toVector(wideOut)) < tolerance, "wide cutoff range vs serial");

    const auto signal = makeSignal<T>(259, 0.25, 12);
    const auto cutoff = makeCutoff<T>(signal.size(), 350.0, 5000.0, true);
    const auto cut = toBuffer(cutoff);
    const std::vector<size_t> indices{0, 1, 2, 6, 7, 10, 13, 113, 255, 257, 258};
    for (size_t chunk : {1, 2, 3, 4, 5, 6, 7, 9, 13, 31, 128, 258, 259}) {
        auto x = toBuffer(signal);
        const auto fixed = vdsp::biquad(x, cut, sf, 0.707, chunk, HighPass);
        vdsp::biquad_(x, cut, sf, 0.707, chunk, HighPass);
        check(toVector(x) == toVector(fixed), "fixed chunk tail in-place parity");

        x = toBuffer(signal);
        const auto packed = vdsp::biquad_varlen(x, cut, sf, 0.707, indices, chunk, LowPass);
        vdsp::biquad_varlen_(x, cut, sf, 0.707, indices, chunk, LowPass);
        check(toVector(x) == toVector(packed), "packed chunk tail in-place parity");
        const auto expected = reference(toDouble(signal), toDouble(cutoff), sf, 0.707,
                                        chunk, LowPass, indices);
        check(relativeRms(expected, toVector(x)) < tolerance, "packed chunk tail vs serial");
    }
}

// Argument validation.
template<typename T>
void testInvalidArguments() {
    const double sf = 48000.0;
    const double Q = 1.0 / std::sqrt(2.0);
    auto signal = makeSignal<T>(100, 0.25, 1);
    auto cutoff = makeCutoff<T>(100, 1000.0, 2000.0, false);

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
              auto bad = toBuffer(std::vector<T>(99, static_cast<T>(0)));
              vdsp::biquad<T>(toBuffer(signal), bad, sf, Q, 64, LowPass);
          }),
          "mismatched cutOff length throws");

    check(throwsInvalid([&] { vdsp::biquad<T>(toBuffer(signal), toBuffer(cutoff), sf, Q, 0, LowPass); }),
          "chunkSize 0 throws");
    check(throwsInvalid([&] { vdsp::biquad<T>(toBuffer(signal), toBuffer(cutoff), 0.0, Q, 64, LowPass); }),
          "sf 0 throws");
    check(throwsInvalid([&] { vdsp::biquad<T>(toBuffer(signal), toBuffer(cutoff), sf, 0.0, 64, LowPass); }),
          "Q 0 throws");
    check(throwsInvalid([&] {
              vdsp::biquad<T>(toBuffer(signal), toBuffer(cutoff), sf, Q, 64,
                              static_cast<BiquadType>(7));
          }),
          "invalid type throws");

    check(throwsInvalid([&] {
              auto bad = toBuffer(cutoff);
              bad(3) = static_cast<T>(-1.0);
              vdsp::biquad<T>(toBuffer(signal), bad, sf, Q, 64, LowPass);
          }),
          "negative cutOff throws");
    check(throwsInvalid([&] {
              auto bad = toBuffer(cutoff);
              bad(3) = static_cast<T>(std::nan(""));
              vdsp::biquad<T>(toBuffer(signal), bad, sf, Q, 64, LowPass);
          }),
          "NaN cutOff throws");

    check(throwsInvalid([&] {
              auto bad = toBuffer(cutoff);
              bad(99) = std::numeric_limits<T>::infinity();
              vdsp::biquad<T>(toBuffer(signal), bad, sf, Q, 64, LowPass);
          }),
          "infinite cutOff at the end throws");

    std::vector<size_t> badFirst = {1, 50};
    check(throwsInvalid([&] {
              vdsp::biquad_varlen<T>(toBuffer(signal), toBuffer(cutoff), sf, Q, badFirst, 64, LowPass);
          }),
          "indices front != 0 throws");
    std::vector<size_t> unsorted = {0, 50, 20};
    check(throwsInvalid([&] {
              vdsp::biquad_varlen<T>(toBuffer(signal), toBuffer(cutoff), sf, Q, unsorted, 64, LowPass);
          }),
          "unsorted indices throws");
    std::vector<size_t> outside = {0, 100};
    check(throwsInvalid([&] {
              vdsp::biquad_varlen<T>(toBuffer(signal), toBuffer(cutoff), sf, Q, outside, 64, LowPass);
          }),
          "indices outside x throws");
}

// Concurrent calls from several threads: the JIT pipeline must be compiled
// exactly once and must be safe to call from multiple threads.
void testThreadSafety() {
    const double sf = 48000.0;
    const double Q = 1.0 / std::sqrt(2.0);
    const size_t n = 12000;
    const size_t chunk = 128;

    // Build per-thread inputs and their serial references up front.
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
        job.expected = reference(toDouble(job.signal), toDouble(job.cutoff), sf, Q, chunk, LowPass);
        jobs.push_back(std::move(job));
    }

    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&, t] {
            try {
                for (int iter = 0; iter < 3; ++iter) {
                    auto out = vdsp::biquad<float>(toBuffer(jobs[t].signal), toBuffer(jobs[t].cutoff),
                                                   sf, Q, chunk, LowPass);
                    const double rel = relativeRms(jobs[t].expected, toVector(out));
                    if (!(rel < 1e-5)) {
                        ++failures;
                    }
                }
            } catch (const std::exception &e) {
                std::printf("THREAD FAILURE: %s\n", e.what());
                ++failures;
            }
        });
    }
    for (auto &thread : threads) {
        thread.join();
    }
    check(failures.load() == 0, "concurrent calls from multiple threads");
}

template<typename F>
void checkInvalid(F &&fn, const char *message) {
    bool threw = false;
    try { fn(); } catch (const std::invalid_argument &) { threw = true; }
    check(threw, message);
}

void testBufferContract() {
    Halide::Runtime::Buffer<float> x(8), cut(8);
    x.fill(0.1f); cut.fill(1000.0f);
    const auto filter = [&](const auto &signal) {
        return vdsp::biquad(signal, cut, 48000, 0.707, 4, LowPass);
    };
    checkInvalid([&] { filter(Halide::Runtime::Buffer<float>{}); }, "undefined buffer rejected");
    checkInvalid([&] { filter(Halide::Runtime::Buffer<float>(0)); }, "empty buffer rejected");
    auto shifted = x;
    shifted.set_min(1);
    checkInvalid([&] { filter(shifted); }, "nonzero buffer min rejected");
    Halide::Runtime::Buffer<float> storage(2, 8);
    auto strided = storage.sliced(0, 0);
    checkInvalid([&] { filter(strided); }, "strided buffer rejected");
    x.raw_buffer()->type = halide_type_of<double>();
    checkInvalid([&] { filter(x); }, "mismatched raw sample type rejected");
    x.raw_buffer()->type = halide_type_of<float>();
    checkInvalid([&] { vdsp::biquad(x, cut, 48000, 0.707, 4, LowPass,
                                 static_cast<vdsp::Backend>(-1)); }, "invalid backend rejected");
    checkInvalid([&] { vdsp::biquad_varlen(x, cut, 48000, 0.707, {}, 4, LowPass); },
                 "empty indices rejected");
    checkInvalid([&] { vdsp::biquad_varlen(x, cut, 48000, 0.707, {0, 2, 2}, 4, LowPass); },
                 "duplicate indices rejected");
    checkInvalid([&] { vdsp::biquad(x, cut, 48000, 0.707,
        static_cast<std::size_t>(std::numeric_limits<int32_t>::max()), LowPass); },
        "oversized chunk rejected");
}

template<vdsp::BiquadSample T>
void testInputAliases(vdsp::Backend backend) {
    for (int offset : {0, 1}) {
        for (bool varlen : {false, true}) {
            Halide::Runtime::Buffer<T> storage(74);
            for (int i = 0; i < 74; ++i) storage(i) = static_cast<T>(200 + i);
            Halide::Runtime::Buffer<T> x(storage.data(), 73), cut(storage.data() + offset, 73);
            const std::vector<std::size_t> indices = varlen ? std::vector<std::size_t>{0, 3, 32} :
                                                            std::vector<std::size_t>{};
            auto expected = reference(toDouble(toVector(x)), toDouble(toVector(cut)),
                                      48000, 0.707, 16, LowPass, indices);
            x.set_host_dirty(); // Data was written through storage, a separate descriptor.
            if (backend != vdsp::Backend::Cpu && x.copy_to_device(vdsp::device_interface(backend)))
                throw std::runtime_error("alias input upload failed");
            if (varlen) vdsp::biquad_varlen_(x, cut, 48000, 0.707, indices, 16, LowPass, backend);
            else vdsp::biquad_(x, cut, 48000, 0.707, 16, LowPass, backend);
            if (x.copy_to_host()) throw std::runtime_error("alias output download failed");
            const double tolerance = backend != vdsp::Backend::Cpu ? 1e-4 :
                                     (sizeof(T) == 8 ? 1e-12 : 1e-6);
            check(relativeRms(expected, toVector(x)) < tolerance, "in-place x/cutoff overlap vs serial");
        }
    }
}

int testGpu() {
    int tested = 0;
    const double sf = 48000, Q = 1.0 / std::sqrt(2.0);
    for (auto backend : {vdsp::Backend::Metal, vdsp::Backend::Cuda, vdsp::Backend::OpenCL}) {
        if (!vdsp::backend_enabled(backend)) continue;
        ++tested;
        testInputAliases<float>(backend);
        const auto *device = vdsp::device_interface(backend);
        for (int n : {1, 17, 4099}) {
            const auto signal = makeSignal<float>(n, 0.25, 91);
            const auto cutoff = makeCutoff<float>(n, 200.0, 3000.0, true);
            for (std::size_t chunk : {std::size_t(1), std::size_t(64), std::size_t(1024)}) {
                for (auto type : {LowPass, HighPass}) {
                    auto x = toBuffer(signal), cut = toBuffer(cutoff);
                    checkInvalid([&] { vdsp::biquad(x, cut, sf, Q, chunk, type, backend); },
                                 "GPU rejects implicit upload");
                    if (x.copy_to_device(device)) throw std::runtime_error("GPU upload failed");
                    const auto expected = reference(toDouble(signal), toDouble(cutoff), sf, Q, chunk, type);
                    auto out = vdsp::biquad(x, cut, sf, Q, chunk, type, backend);
                    check(out.dimensions() == 1 && out.dim(0).extent() == n &&
                          out.dim(0).stride() == 1, "GPU direct output shape");
                    check(out.device_dirty() && out.raw_buffer()->device != 0,
                          "GPU direct output remains device-resident");
                    checkInvalid([&] { vdsp::biquad(out, cut, sf, Q, chunk, type); },
                                 "CPU rejects stale host input");
                    checkInvalid([&] { vdsp::biquad(x, out, sf, Q, chunk, type, backend); },
                                 "cutoff validation rejects stale host copy");

                    // The returned one-dimensional view must retain device ownership
                    // after its original owner is destroyed, and feed another GPU call.
                    auto retained = out;
                    out = {};
                    auto twice = vdsp::biquad(retained, cut, sf, Q, chunk, type, backend);
                    check(twice.device_dirty(), "GPU chain stays device-resident");
                    if (retained.copy_to_host() || twice.copy_to_host())
                        throw std::runtime_error("GPU download failed");
                    check(relativeRms(expected, toVector(retained)) < 1e-4, "GPU fixed vs serial");
                    const auto expectedTwice = reference(toDouble(toVector(retained)),
                        toDouble(cutoff), sf, Q, chunk, type);
                    check(relativeRms(expectedTwice, toVector(twice)) < 1e-4, "GPU chain vs serial");

                    auto inplace = toBuffer(signal);
                    if (inplace.copy_to_device(device)) throw std::runtime_error("GPU upload failed");
                    const auto handle = inplace.raw_buffer()->device;
                    const auto host = inplace.raw_buffer()->host;
                    vdsp::biquad_(inplace, cut, sf, Q, chunk, type, backend);
                    check(inplace.raw_buffer()->device == handle && inplace.raw_buffer()->host == host &&
                          inplace.device_dirty(), "GPU in-place preserves storage");
                    if (inplace.copy_to_host()) throw std::runtime_error("GPU download failed");
                    check(relativeRms(expected, toVector(inplace)) < 1e-4, "GPU in-place vs serial");
                }
            }
        }
        const auto signal = makeSignal<float>(4099, 0.25, 92);
        const auto cutoff = makeCutoff<float>(4099, 200.0, 3000.0, true);
        for (const auto &indices : {std::vector<std::size_t>{0},
                std::vector<std::size_t>{0, 64, 1024, 4096},
                std::vector<std::size_t>{0, 1, 2, 31, 64, 65, 1024, 4098}}) {
            auto x = toBuffer(signal), cut = toBuffer(cutoff);
            if (x.copy_to_device(device)) throw std::runtime_error("GPU upload failed");
            auto out = vdsp::biquad_varlen(x, cut, sf, Q, indices, 64, LowPass, backend);
            check(out.device_dirty() && out.raw_buffer()->device != 0 &&
                  out.dimensions() == 1 && out.dim(0).extent() == 4099 &&
                  out.dim(0).stride() == 1, "GPU varlen resident output shape");
            if (out.copy_to_host()) throw std::runtime_error("GPU download failed");
            auto expected = reference(toDouble(signal), toDouble(cutoff), sf, Q, 64, LowPass, indices);
            check(relativeRms(expected, toVector(out)) < 1e-4, "GPU varlen vs serial");
            const auto handle = x.raw_buffer()->device;
            vdsp::biquad_varlen_(x, cut, sf, Q, indices, 64, LowPass, backend);
            check(x.raw_buffer()->device == handle && x.device_dirty(), "GPU varlen in-place storage");
            if (x.copy_to_host()) throw std::runtime_error("GPU download failed");
            check(relativeRms(expected, toVector(x)) < 1e-4, "GPU varlen in-place vs serial");
        }
        auto xd = toBuffer(std::vector<double>(8, 0.1));
        auto cd = toBuffer(std::vector<double>(8, 1000.0));
        checkInvalid([&] { vdsp::biquad(xd, cd, sf, Q, 4, LowPass, backend); },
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

        // Run the concurrent test first so that it races on the very first JIT
        // compilation of the float pipeline.
        testThreadSafety();

        const double sf = 48000.0;
        auto run = [](const char *name, auto &&fn) {
            std::printf("[%s]\n", name);
            fn();
        };

        run("helper uploads", testHelperUploads);
        run("f64 constant cutoff", [&] { testConstantCutoff<double>(sf, 1e-12, "f64"); });
        run("f64 chunk size invariance", [&] { testChunkSizeInvariance<double>(sf, 1e-12, "f64"); });
        run("f64 cutoff sweep", [&] { testSweepCutoff<double>(sf, 1e-12, "f64"); });
        run("f64 varlen", [&] { testVarlen<double>(sf, 1e-12, "f64"); });
        run("f64 varlen many resets", [&] { testVarlenManyResets<double>(sf, 1e-12, "f64"); });
        run("f64 varlen per sequence", [&] { testVarlenMatchesPerSequence<double>(sf, 1e-12, "f64"); });
        run("f64 in place", [&] { testInPlace<double>(sf, "f64"); });
        run("f64 chunk tails", [&] { testChunkTails<double>(sf, 1e-12); });
        run("f64 dc gain", [&] { testDcGain<double>(sf, "f64"); });
        run("f64 degenerate shapes", [&] { testDegenerateShapes<double>(sf, "f64"); });

        run("f32 constant cutoff", [&] { testConstantCutoff<float>(sf, 1e-6, "f32"); });
        run("f32 chunk size invariance", [&] { testChunkSizeInvariance<float>(sf, 1e-6, "f32"); });
        run("f32 cutoff sweep", [&] { testSweepCutoff<float>(sf, 1e-6, "f32"); });
        run("f32 varlen", [&] { testVarlen<float>(sf, 1e-6, "f32"); });
        run("f32 varlen many resets", [&] { testVarlenManyResets<float>(sf, 1e-6, "f32"); });
        run("f32 varlen per sequence", [&] { testVarlenMatchesPerSequence<float>(sf, 1e-6, "f32"); });
        run("f32 in place", [&] { testInPlace<float>(sf, "f32"); });
        run("f32 chunk tails", [&] { testChunkTails<float>(sf, 1e-6); });
        run("f32 dc gain", [&] { testDcGain<float>(sf, "f32"); });
        run("f32 degenerate shapes", [&] { testDegenerateShapes<float>(sf, "f32"); });

        run("invalid arguments", [&] {
            testBufferContract();
            testInvalidArguments<double>();
            testInvalidArguments<float>();
        });
        run("input aliases", [&] {
            testInputAliases<float>(vdsp::Backend::Cpu);
            testInputAliases<double>(vdsp::Backend::Cpu);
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
