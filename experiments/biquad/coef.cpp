// Coefficient-design comparison for the blockwise biquad:
//
//   * direct design in double (reference)
//   * direct design in float (all math f32, as a naive device path)
//   * direct design in double, rounded to float
//   * LUT + normalized (log-frequency) interpolation, double and float
//   * LUT + linear-frequency interpolation (for comparison)
//   * float logmeanexp in unscaled vs scaled (reference-frequency) form
//
// Accuracy is measured on the filtered output (double recursion state, so the
// reported error is caused only by the coefficient design), and the cost of the
// design stage itself is timed.

#include "vdsp/biquad.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kSf = 48000.0;
constexpr double kQ = 0.70710678118654752440;

struct Coeffs {
    double b0, b1, b2, a1, a2;
};

struct CoeffsF {
    float b0, b1, b2, a1, a2;
};

Coeffs designDouble(double fc, double sf, double Q) {
    fc = std::clamp(fc, sf * 1e-9, sf * 0.5 * (1.0 - 1e-6));
    const double w0 = 2.0 * kPi * fc / sf;
    const double cw = std::cos(w0);
    const double sw = std::sin(w0);
    const double alpha = sw / (2.0 * Q);
    const double a0 = 1.0 + alpha;
    Coeffs c;
    c.b0 = (1.0 - cw) / 2.0 / a0;
    c.b1 = (1.0 - cw) / a0;
    c.b2 = c.b0;
    c.a1 = (-2.0 * cw) / a0;
    c.a2 = (1.0 - alpha) / a0;
    return c;
}

// Naive float design: every step in float, like a device-side implementation.
Coeffs designFloat(double fcIn, double sfIn, double QIn) {
    float fc = static_cast<float>(fcIn);
    const float sf = static_cast<float>(sfIn);
    const float Q = static_cast<float>(QIn);
    fc = std::clamp(fc, sf * 1e-9f, sf * 0.5f * (1.0f - 1e-6f));
    const float w0 = 2.0f * static_cast<float>(kPi) * fc / sf;
    const float cw = std::cos(w0);
    const float sw = std::sin(w0);
    const float alpha = sw / (2.0f * Q);
    const float a0 = 1.0f + alpha;
    CoeffsF c;
    c.b0 = (1.0f - cw) / 2.0f / a0;
    c.b1 = (1.0f - cw) / a0;
    c.b2 = c.b0;
    c.a1 = (-2.0f * cw) / a0;
    c.a2 = (1.0f - alpha) / a0;
    return {c.b0, c.b1, c.b2, c.a1, c.a2};
}

// LUT over normalized frequency.  `Log` mode indexes by log2(fc/sf) (the
// "normalized" coordinate, which is also what the logmeanexp produces, so no
// exp/trig is needed at run time); `linear` mode indexes by fc/sf.
struct Lut {
    int n = 0;
    bool logMode = true;
    double lo = 0.0, hi = 0.0;  // log2(fc/sf) range, or fc/sf range
    std::vector<double> tabD;   // 5 doubles per node
    std::vector<float> tabF;    // 5 floats per node

    static Lut build(int n, bool logMode, double sf, double Q) {
        Lut lut;
        lut.n = n;
        lut.logMode = logMode;
        if (logMode) {
            lut.lo = std::log2(1e-4);
            lut.hi = std::log2(0.45);
        } else {
            lut.lo = 1e-4;
            lut.hi = 0.45;
        }
        lut.tabD.resize(static_cast<size_t>(n) * 5);
        lut.tabF.resize(static_cast<size_t>(n) * 5);
        for (int i = 0; i < n; ++i) {
            const double t = static_cast<double>(i) / (n - 1);
            const double coord = lut.lo + t * (lut.hi - lut.lo);
            const double fc = logMode ? sf * std::exp2(coord) : sf * coord;
            const Coeffs c = designDouble(fc, sf, Q);
            const double v[5] = {c.b0, c.b1, c.b2, c.a1, c.a2};
            for (int k = 0; k < 5; ++k) {
                lut.tabD[static_cast<size_t>(i) * 5 + k] = v[k];
                lut.tabF[static_cast<size_t>(i) * 5 + k] = static_cast<float>(v[k]);
            }
        }
        return lut;
    }

    // Index from a log-mean cutoff (natural log of the geometric-mean fc).
    double coordFromLogMean(double meanLogNat) const {
        return logMode ? (meanLogNat - std::log(kSf)) / std::log(2.0) : std::exp(meanLogNat) / kSf;
    }
    double coordFromFc(double fc) const {
        return logMode ? std::log2(fc / kSf) : fc / kSf;
    }

    Coeffs lookupD(double coord) const {
        const double p = std::clamp((coord - lo) / (hi - lo), 0.0, 1.0) * (n - 1);
        const int i = std::min(static_cast<int>(p), n - 2);
        const double f = p - i;
        Coeffs c;
        double *o = const_cast<double *>(&tabD[static_cast<size_t>(i) * 5]);
        double out[5];
        for (int k = 0; k < 5; ++k) {
            out[k] = tabD[static_cast<size_t>(i) * 5 + k] +
                     f * (tabD[static_cast<size_t>(i + 1) * 5 + k] -
                          tabD[static_cast<size_t>(i) * 5 + k]);
        }
        (void)o;
        c = {out[0], out[1], out[2], out[3], out[4]};
        return c;
    }

    Coeffs lookupF(double coord) const {
        const float cl = static_cast<float>(coord);
        const float loF = static_cast<float>(lo), hiF = static_cast<float>(hi);
        const float p = std::clamp((cl - loF) / (hiF - loF), 0.0f, 1.0f) *
                        static_cast<float>(n - 1);
        const int i = std::min(static_cast<int>(p), n - 2);
        const float f = p - static_cast<float>(i);
        float out[5];
        for (int k = 0; k < 5; ++k) {
            out[k] = tabF[static_cast<size_t>(i) * 5 + k] +
                     f * (tabF[static_cast<size_t>(i + 1) * 5 + k] -
                          tabF[static_cast<size_t>(i) * 5 + k]);
        }
        return {out[0], out[1], out[2], out[3], out[4]};
    }
};

// Polar LUT: store the pole angle theta and radius r instead of the five raw
// coefficients.  For the RBJ lowpass (unity DC gain) the coefficients are fully
// determined by (theta, r):
//
//   a1 = -2 r cos(theta),  a2 = r^2
//   b0 = b2 = (1 - 2 r cos(theta) + r^2) / 4,  b1 = 2 b0
//
// At low frequencies theta is proportional to fc and (1 - r) is proportional to
// alpha, i.e. both are almost linear in the *linear* normalized frequency, so a
// linear-frequency index works well here (unlike the raw coefficient LUT).
struct PolarLut {
    int n = 0;
    bool logMode = true;
    bool drMode = false;     // store 1-r instead of r
    double lo = 0.0, hi = 0.0;
    std::vector<double> th;  // pole angle
    std::vector<double> rr;  // pole radius (or 1-r in drMode)
    std::vector<float> thF, rrF;

    static PolarLut build(int n, bool logMode, double sf, double Q, bool drMode = false) {
        PolarLut lut;
        lut.n = n;
        lut.logMode = logMode;
        lut.drMode = drMode;
        lut.lo = logMode ? std::log2(1e-4) : 1e-4;
        lut.hi = logMode ? std::log2(0.45) : 0.45;
        lut.th.resize(static_cast<size_t>(n));
        lut.rr.resize(static_cast<size_t>(n));
        lut.thF.resize(static_cast<size_t>(n));
        lut.rrF.resize(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            const double t = static_cast<double>(i) / (n - 1);
            const double coord = lut.lo + t * (lut.hi - lut.lo);
            const double fc = logMode ? sf * std::exp2(coord) : sf * coord;
            const Coeffs c = designDouble(fc, sf, Q);
            const double r = std::sqrt(c.a2);
            const double costh = std::clamp(-c.a1 / (2.0 * r), -1.0, 1.0);
            lut.th[static_cast<size_t>(i)] = std::acos(costh);
            lut.rr[static_cast<size_t>(i)] = drMode ? (1.0 - r) : r;
            lut.thF[static_cast<size_t>(i)] = static_cast<float>(lut.th[static_cast<size_t>(i)]);
            lut.rrF[static_cast<size_t>(i)] = static_cast<float>(lut.rr[static_cast<size_t>(i)]);
        }
        return lut;
    }

    double coordFromLogMean(double meanLogNat) const {
        return logMode ? (meanLogNat - std::log(kSf)) / std::log(2.0)
                       : std::exp(meanLogNat) / kSf;
    }

    Coeffs lookup(double coord) const {
        const double p = std::clamp((coord - lo) / (hi - lo), 0.0, 1.0) * (n - 1);
        const int i = std::min(static_cast<int>(p), n - 2);
        const double f = p - i;
        const double theta =
            th[static_cast<size_t>(i)] +
            f * (th[static_cast<size_t>(i + 1)] - th[static_cast<size_t>(i)]);
        double r = rr[static_cast<size_t>(i)] +
                   f * (rr[static_cast<size_t>(i + 1)] - rr[static_cast<size_t>(i)]);
        if (drMode) {
            r = 1.0 - r;
        }
        const double costh = std::cos(theta);
        Coeffs c;
        c.a1 = -2.0 * r * costh;
        c.a2 = r * r;
        c.b0 = (1.0 - 2.0 * r * costh + r * r) / 4.0;
        c.b1 = 2.0 * c.b0;
        c.b2 = c.b0;
        return c;
    }

    // float interpolation + float cos, as a device-side implementation would do
    Coeffs lookupF32(double coord) const {
        const float cl = static_cast<float>(coord);
        const float loF = static_cast<float>(lo), hiF = static_cast<float>(hi);
        const float p = std::clamp((cl - loF) / (hiF - loF), 0.0f, 1.0f) *
                        static_cast<float>(n - 1);
        const int i = std::min(static_cast<int>(p), n - 2);
        const float f = p - static_cast<float>(i);
        const float theta = thF[static_cast<size_t>(i)] +
                            f * (thF[static_cast<size_t>(i + 1)] - thF[static_cast<size_t>(i)]);
        float r = rrF[static_cast<size_t>(i)] +
                  f * (rrF[static_cast<size_t>(i + 1)] - rrF[static_cast<size_t>(i)]);
        if (drMode) {
            r = 1.0f - r;
        }
        const float costh = std::cos(theta);
        Coeffs c;
        c.a1 = -2.0f * r * costh;
        c.a2 = r * r;
        c.b0 = (1.0f - 2.0f * r * costh + r * r) / 4.0f;
        c.b1 = 2.0f * c.b0;
        c.b2 = c.b0;
        return c;
    }
};

double logMeanChunkD(const std::vector<double> &cut, size_t begin, size_t len) {
    double s = 0.0;
    for (size_t i = 0; i < len; ++i) {
        s += std::log(std::max(cut[begin + i], 1e-30));
    }
    return s / static_cast<double>(len);
}

double logMeanChunkF_unscaled(const std::vector<double> &cut, size_t begin, size_t len) {
    float s = 0.0f;
    for (size_t i = 0; i < len; ++i) {
        s += std::log(static_cast<float>(cut[begin + i]));
    }
    return static_cast<double>(s / static_cast<float>(len));
}

// Scaled logmeanexp: subtract a reference log before accumulating in float, so
// the float sum is a sum of small numbers instead of a sum around L*log(fc).
double logMeanChunkF_scaled(const std::vector<double> &cut, size_t begin, size_t len,
                            double refFc) {
    const float logRef = std::log(static_cast<float>(refFc));
    float s = 0.0f;
    for (size_t i = 0; i < len; ++i) {
        s += std::log(static_cast<float>(cut[begin + i])) - logRef;
    }
    return static_cast<double>(logRef + s / static_cast<float>(len));
}

std::vector<double> filterChunks(const std::vector<double> &x,
                                 const std::vector<Coeffs> &coefs, size_t chunkSize) {
    std::vector<double> y(x.size(), 0.0);
    double d1 = 0.0, d2 = 0.0;
    size_t n = x.size();
    for (size_t pos = 0; pos < n; pos += chunkSize) {
        const size_t len = std::min(chunkSize, n - pos);
        const Coeffs &c = coefs[pos / chunkSize];
        for (size_t i = 0; i < len; ++i) {
            const double xx = x[pos + i];
            const double yy = c.b0 * xx + d1;
            y[pos + i] = yy;
            const double n1 = c.b1 * xx - c.a1 * yy + d2;
            const double n2 = c.b2 * xx - c.a2 * yy;
            d1 = n1;
            d2 = n2;
        }
    }
    return y;
}

// All-float recursion state (for the "f32 state floor" reference).
std::vector<float> filterChunksF32State(const std::vector<double> &x,
                                        const std::vector<Coeffs> &coefs,
                                        size_t chunkSize) {
    std::vector<float> y(x.size(), 0.0f);
    float d1 = 0.0f, d2 = 0.0f;
    size_t n = x.size();
    for (size_t pos = 0; pos < n; pos += chunkSize) {
        const size_t len = std::min(chunkSize, n - pos);
        const Coeffs &cD = coefs[pos / chunkSize];
        const float b0 = static_cast<float>(cD.b0), b1 = static_cast<float>(cD.b1);
        const float b2 = static_cast<float>(cD.b2), a1 = static_cast<float>(cD.a1);
        const float a2 = static_cast<float>(cD.a2);
        for (size_t i = 0; i < len; ++i) {
            const float xx = static_cast<float>(x[pos + i]);
            const float yy = b0 * xx + d1;
            y[pos + i] = yy;
            const float n1 = b1 * xx - a1 * yy + d2;
            const float n2 = b2 * xx - a2 * yy;
            d1 = n1;
            d2 = n2;
        }
    }
    return y;
}

double relRmsDb(const std::vector<double> &got, const std::vector<double> &ref) {
    double err = 0.0, sig = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = got[i] - ref[i];
        err += e * e;
        sig += ref[i] * ref[i];
    }
    return 10.0 * std::log10(err / sig + 1e-300);
}

double relRmsDbF(const std::vector<float> &got, const std::vector<double> &ref) {
    std::vector<double> g(got.begin(), got.end());
    return relRmsDb(g, ref);
}

double bestOf(int reps, const std::function<void()> &fn) {
    double best = 1e30;
    for (int i = 0; i < reps; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return best;
}

}  // namespace

int main() {
    const int n = 10 * 48000;
    const double refFc = 1000.0;
    std::mt19937 rng(3);
    std::normal_distribution<double> dist(0.0, 0.25);
    std::vector<double> x(static_cast<size_t>(n)), cut(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        x[static_cast<size_t>(i)] = dist(rng);
        // 50 Hz -> 3 kHz log sweep: stresses low-frequency coefficient accuracy.
        cut[static_cast<size_t>(i)] =
            50.0 * std::pow(60.0, static_cast<double>(i) / (n - 1));
    }

    for (size_t chunkSize : {size_t(256), size_t(1024)}) {
        const size_t numChunks = (n + chunkSize - 1) / chunkSize;

        std::vector<Coeffs> refC(numChunks);
        for (size_t c = 0; c < numChunks; ++c) {
            const size_t begin = c * chunkSize;
            const size_t len = std::min(chunkSize, n - begin);
            refC[c] = designDouble(std::exp(logMeanChunkD(cut, begin, len)), kSf, kQ);
        }
        const std::vector<double> ref = filterChunks(x, refC, chunkSize);

        auto run = [&](auto design) {
            std::vector<Coeffs> coefs(numChunks);
            for (size_t c = 0; c < numChunks; ++c) {
                const size_t begin = c * chunkSize;
                const size_t len = std::min(chunkSize, n - begin);
                coefs[c] = design(begin, len);
            }
            return coefs;
        };

        // ---- variants -----------------------------------------------------
        auto makeF32Unscaled = [&](size_t begin, size_t len) {
            return designFloat(std::exp(logMeanChunkF_unscaled(cut, begin, len)), kSf, kQ);
        };
        auto makeF32Scaled = [&](size_t begin, size_t len) {
            return designFloat(std::exp(logMeanChunkF_scaled(cut, begin, len, refFc)), kSf, kQ);
        };
        auto makeRound = [&](size_t begin, size_t len) {
            Coeffs c = designDouble(std::exp(logMeanChunkD(cut, begin, len)), kSf, kQ);
            Coeffs out;
            out.b0 = static_cast<float>(c.b0);
            out.b1 = static_cast<float>(c.b1);
            out.b2 = static_cast<float>(c.b2);
            out.a1 = static_cast<float>(c.a1);
            out.a2 = static_cast<float>(c.a2);
            out.b0 = static_cast<float>(out.b0);
            out.b1 = static_cast<float>(out.b1);
            out.b2 = static_cast<float>(out.b2);
            out.a1 = static_cast<float>(out.a1);
            out.a2 = static_cast<float>(out.a2);
            return out;
        };

        const int kLut = 4096;
        const Lut lutLogD = Lut::build(kLut, true, kSf, kQ);
        const Lut lutLinD = Lut::build(kLut, false, kSf, kQ);
        auto makeLutLogD = [&](size_t begin, size_t len) {
            return lutLogD.lookupD(lutLogD.coordFromLogMean(logMeanChunkD(cut, begin, len)));
        };
        auto makeLutLinD = [&](size_t begin, size_t len) {
            return lutLinD.lookupD(
                lutLinD.coordFromFc(std::exp(logMeanChunkD(cut, begin, len))));
        };
        auto makeLutLogF = [&](size_t begin, size_t len) {
            const double meanLog = logMeanChunkF_scaled(cut, begin, len, refFc);
            const double coord = (meanLog - std::log(kSf)) / std::log(2.0);
            return lutLogD.lookupF(coord);
        };

        std::printf("\n=== chunkSize %zu (%zu chunks), cutoff 50 Hz -> 3 kHz ===\n", chunkSize,
                    numChunks);
        std::printf("%-46s %10s\n", "coefficient source (double recursion state)",
                    "error dB");

        struct Variant {
            const char *name;
            std::function<Coeffs(size_t, size_t)> make;
        };
        for (const Variant &v : std::vector<Variant>{
                 {"float direct design, unscaled f32 logmean", makeF32Unscaled},
                 {"float direct design, scaled f32 logmean", makeF32Scaled},
                 {"double design rounded to float", makeRound},
                 {"LUT 4096 log-normalized, f64 interpolation", makeLutLogD},
                 {"LUT 4096 log-normalized, f32 interpolation", makeLutLogF},
                 {"LUT 4096 linear-normalized, f64 interpolation", makeLutLinD}}) {
            const std::vector<Coeffs> coefs = run(v.make);
            const std::vector<double> out = filterChunks(x, coefs, chunkSize);
            std::printf("%-46s %10.1f\n", v.name, relRmsDb(out, ref));
        }
        auto makeLutScaledF64 = [&](size_t begin, size_t len) {
            const double meanLog = logMeanChunkF_scaled(cut, begin, len, refFc);
            const double coord = (meanLog - std::log(kSf)) / std::log(2.0);
            return lutLogD.lookupD(coord);
        };
        auto makeLutScaledF32 = [&](size_t begin, size_t len) {
            const double meanLog = logMeanChunkF_scaled(cut, begin, len, refFc);
            const double coord = (meanLog - std::log(kSf)) / std::log(2.0);
            return lutLogD.lookupF(coord);
        };
        for (const Variant &v : std::vector<Variant>{
                 {"LUT 4096 log-normalized, f64 lerp + scaled f32 logmean", makeLutScaledF64},
                 {"LUT 4096 log-normalized, f32 lerp + scaled f32 logmean", makeLutScaledF32}}) {
            const std::vector<Coeffs> coefs = run(v.make);
            const std::vector<double> out = filterChunks(x, coefs, chunkSize);
            std::printf("%-46s %10.1f\n", v.name, relRmsDb(out, ref));
        }
        const PolarLut polLog = PolarLut::build(4096, true, kSf, kQ);
        const PolarLut polLin = PolarLut::build(4096, false, kSf, kQ);
        auto makePolarLog = [&](size_t begin, size_t len) {
            return polLog.lookup(polLog.coordFromLogMean(logMeanChunkD(cut, begin, len)));
        };
        auto makePolarLin = [&](size_t begin, size_t len) {
            return polLin.lookup(polLin.coordFromLogMean(logMeanChunkD(cut, begin, len)));
        };
        const PolarLut polLinDr = PolarLut::build(4096, false, kSf, kQ, true);
        auto makePolarDrLin = [&](size_t begin, size_t len) {
            return polLinDr.lookup(polLinDr.coordFromLogMean(logMeanChunkD(cut, begin, len)));
        };
        auto makePolarLinF32 = [&](size_t begin, size_t len) {
            return polLin.lookupF32(polLin.coordFromLogMean(logMeanChunkD(cut, begin, len)));
        };
        for (const Variant &v : std::vector<Variant>{
                 {"LUT polar (theta,r) 4096, log-normalized index", makePolarLog},
                 {"LUT polar (theta,r) 4096, linear-normalized index", makePolarLin},
                 {"LUT polar (theta,1-r) 4096, linear-normalized index", makePolarDrLin},
                 {"LUT polar (theta,r) 4096, linear index, f32 lerp", makePolarLinF32}}) {
            const std::vector<Coeffs> coefs = run(v.make);
            const std::vector<double> out = filterChunks(x, coefs, chunkSize);
            std::printf("%-46s %10.1f\n", v.name, relRmsDb(out, ref));
        }
        {
            const std::vector<float> out = filterChunksF32State(x, refC, chunkSize);
            std::printf("%-46s %10.1f\n", "f32 recursion state floor (exact coefs)",
                        relRmsDbF(out, ref));
        }

        // Table-size sweep for the log-normalized f64 LUT.
        std::printf("polar LUT size sweep (theta,r f64 lerp):\n");
        for (bool logMode : {false, true}) {
            std::printf("  %s index:", logMode ? "log2(fc/sf)" : "fc/sf      ");
            for (int lutSize : {128, 256, 512, 1024, 4096}) {
                const PolarLut lut = PolarLut::build(lutSize, logMode, kSf, kQ);
                std::vector<Coeffs> coefs(numChunks);
                for (size_t c = 0; c < numChunks; ++c) {
                    const size_t begin = c * chunkSize;
                    const size_t len = std::min(chunkSize, n - begin);
                    coefs[c] = lut.lookup(
                        lut.coordFromLogMean(logMeanChunkD(cut, begin, len)));
                }
                const std::vector<double> out = filterChunks(x, coefs, chunkSize);
                std::printf("  %5d: %.1f dB", lutSize, relRmsDb(out, ref));
            }
            std::printf("\n");
        }
        std::printf("raw LUT size sweep (f64 lerp, log-normalized):");
        for (int lutSize : {256, 1024, 4096, 16384}) {
            const Lut lut = Lut::build(lutSize, true, kSf, kQ);
            std::vector<Coeffs> coefs(numChunks);
            for (size_t c = 0; c < numChunks; ++c) {
                const size_t begin = c * chunkSize;
                const size_t len = std::min(chunkSize, n - begin);
                coefs[c] = lut.lookupD(
                    lut.coordFromLogMean(logMeanChunkD(cut, begin, len)));
            }
            const std::vector<double> out = filterChunks(x, coefs, chunkSize);
            std::printf("  %5d -> %.1f dB (%zu KB float / %zu KB double)", lutSize,
                        relRmsDb(out, ref), static_cast<size_t>(lutSize) * 20 / 1024,
                        static_cast<size_t>(lutSize) * 40 / 1024);
        }
        std::printf("\n");

        // ---- coefficient / logmean error of the scaling trick ---------------
        double maxF32Unscaled = 0.0, maxF32Scaled = 0.0;
        for (size_t c = 0; c < numChunks; ++c) {
            const size_t begin = c * chunkSize;
            const size_t len = std::min(chunkSize, n - begin);
            const double mD = logMeanChunkD(cut, begin, len);
            maxF32Unscaled = std::max(maxF32Unscaled,
                                      std::fabs(logMeanChunkF_unscaled(cut, begin, len) - mD));
            maxF32Scaled = std::max(maxF32Scaled,
                                    std::fabs(logMeanChunkF_scaled(cut, begin, len, refFc) - mD));
        }
        std::printf("max |logmean - double|: unscaled f32 %.3e   scaled f32 %.3e\n",
                    maxF32Unscaled, maxF32Scaled);

        // ---- design-stage timing -------------------------------------------
        const int reps = 20;
        auto timeDesign = [&](auto design) {
            std::vector<Coeffs> coefs(numChunks);
            return bestOf(reps, [&]() {
                for (size_t c = 0; c < numChunks; ++c) {
                    const size_t begin = c * chunkSize;
                    const size_t len = std::min(chunkSize, n - begin);
                    coefs[c] = design(begin, len);
                }
                volatile double sink = coefs[numChunks - 1].b0;
                (void)sink;
            });
        };
        auto makeMeanOnly = [&](size_t begin, size_t len) {
            return Coeffs{logMeanChunkD(cut, begin, len), 0, 0, 0, 0};
        };
        auto makeD = [&](size_t begin, size_t len) {
            return designDouble(std::exp(logMeanChunkD(cut, begin, len)), kSf, kQ);
        };
        auto makePolar = [&](size_t begin, size_t len) {
            return polLin.lookup(polLin.coordFromLogMean(logMeanChunkD(cut, begin, len)));
        };
        std::printf("design time: logmean only %.3f ms | f64 direct %.3f ms | f32 direct %.3f ms"
                    " | f64 raw LUT %.3f ms | f64 polar LUT %.3f ms | f32 scaled LUT %.3f ms\n",
                    timeDesign(makeMeanOnly), timeDesign(makeD), timeDesign(makeF32Unscaled),
                    timeDesign(makeLutLogD), timeDesign(makePolar), timeDesign(makeLutLogF));
    }
    return 0;
}
