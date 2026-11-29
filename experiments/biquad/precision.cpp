// Precision matrix: float32 state carry (Metal-style blockwise) against a
// float64 serial reference, over a grid of cutoff frequency x Q.
//
// Build/run with the release preset:
//   ./build/osx-arm64-release/experiments/biquad/biquad_precision
//
// Coefficients are designed per chunk on the host in double (RBJ + logmeanexp)
// and then rounded to float, which is what a GPU backend would normally do:
// the transcendental work stays on the host, only the filter/scan arithmetic
// runs on the device.  The candidates are:
//
//   - "all f32"      : float coefficients, float chunk map, float state scan,
//                      float rerun (what Metal would do, no fp64 anywhere in
//                      the recursion).
//   - "f32 serial"   : same coefficients, plain serial float32 filtering; the
//                      difference to "all f32" isolates the float state carry.
//   - "library"      : vdsp::biquad<float> as implemented today (float audio
//                      path, double state carry).
//
// Error metric: power ratio of (reference - candidate) to the reference, dB.

#include "vdsp/biquad.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

using vdsp::BiquadType;
using vdsp::LowPass;

constexpr double kPi = 3.14159265358979323846;
constexpr double kSf = 48000.0;
constexpr size_t kNumSamples = static_cast<size_t>(kSf) * 10;  // 10 s
constexpr size_t kChunk = 1024;

template<typename T>
Halide::Runtime::Buffer<T> toBuffer(const std::vector<T> &v) {
    Halide::Runtime::Buffer<T> buffer(static_cast<int>(v.size()));
    for (size_t i = 0; i < v.size(); ++i) {
        buffer(static_cast<int>(i)) = v[i];
    }
    return buffer;
}

struct Coeffs {
    double b0, b1, b2, a1, a2;
};

struct CoeffsF {
    float b0, b1, b2, a1, a2;
};

Coeffs designD(double fc, double sf, double Q, BiquadType type) {
    fc = std::clamp(fc, sf * 1e-9, sf * 0.5 * (1.0 - 1e-6));
    const double w0 = 2.0 * kPi * fc / sf;
    const double cw = std::cos(w0), sw = std::sin(w0);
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

// Host-side per-chunk coefficient design (double), rounded to float.
std::vector<CoeffsF> designChunks(const std::vector<float> &cutOff, double sf, double Q,
                                  size_t chunkSize, BiquadType type) {
    const size_t n = cutOff.size();
    const size_t numChunks = (n + chunkSize - 1) / chunkSize;
    std::vector<CoeffsF> coefs(numChunks);
    for (size_t k = 0; k < numChunks; ++k) {
        const size_t lo = k * chunkSize;
        const size_t len = std::min(chunkSize, n - lo);
        double logSum = 0.0;
        for (size_t i = 0; i < len; ++i) {
            logSum += std::log(std::max(static_cast<double>(cutOff[lo + i]), 1e-30));
        }
        const Coeffs c = designD(std::exp(logSum / static_cast<double>(len)), sf, Q, type);
        coefs[k] = CoeffsF{static_cast<float>(c.b0), static_cast<float>(c.b1),
                           static_cast<float>(c.b2), static_cast<float>(c.a1),
                           static_cast<float>(c.a2)};
    }
    return coefs;
}

// float64 serial reference: per-chunk logmeanexp coefficients, TDF2.
std::vector<double> reference(const std::vector<float> &x,
                              const std::vector<float> &cutOff, double sf, double Q,
                              size_t chunkSize, BiquadType type) {
    const size_t n = x.size();
    std::vector<double> y(n, 0.0);
    double d1 = 0.0, d2 = 0.0;
    for (size_t pos = 0; pos < n; pos += chunkSize) {
        const size_t len = std::min(chunkSize, n - pos);
        double logSum = 0.0;
        for (size_t i = 0; i < len; ++i) {
            logSum += std::log(std::max(static_cast<double>(cutOff[pos + i]), 1e-30));
        }
        const Coeffs c = designD(std::exp(logSum / static_cast<double>(len)), sf, Q, type);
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

// All-float32 blockwise (Metal-style): float coefficients, float chunk map,
// float state scan, float rerun.
std::vector<float> blockwiseF32(const std::vector<float> &x,
                                const std::vector<CoeffsF> &coefs, size_t chunkSize) {
    const size_t n = x.size();
    const size_t numChunks = coefs.size();
    std::vector<float> y(n, 0.0f);

    struct ChunkMap {
        float mc, md;  // M = A^len = mc A + md I
        float q0, q1;  // zero-state terminal state
    };
    std::vector<ChunkMap> maps(numChunks);

    // Stage 1: per-chunk q (float recursion) and M (float fast exponentiation).
    for (size_t k = 0; k < numChunks; ++k) {
        const size_t lo = k * chunkSize;
        const size_t len = std::min(chunkSize, n - lo);
        const CoeffsF &c = coefs[k];

        float d1 = 0.0f, d2 = 0.0f;
        for (size_t i = 0; i < len; ++i) {
            const float xx = x[lo + i];
            const float yy = c.b0 * xx + d1;
            const float n1 = c.b1 * xx - c.a1 * yy + d2;
            const float n2 = c.b2 * xx - c.a2 * yy;
            d1 = n1;
            d2 = n2;
        }

        float mC = 0.0f, mD = 1.0f;  // A^0 = I
        float pC = 1.0f, pD = 0.0f;  // A^1 = A
        for (int b = 0; b < 31; ++b) {
            if (((static_cast<int>(len) >> b) & 1) != 0) {
                const float nC = pC * mD + pD * mC - c.a1 * pC * mC;
                const float nD = pD * mD - c.a2 * pC * mC;
                mC = nC;
                mD = nD;
            }
            const float nPc = pC * (2.0f * pD - c.a1 * pC);
            const float nPd = pD * pD - c.a2 * pC * pC;
            pC = nPc;
            pD = nPd;
        }
        maps[k] = ChunkMap{mC, mD, d1, d2};
    }

    // Stage 2: affine scan (float).
    std::vector<float> s0(numChunks + 1, 0.0f), s1(numChunks + 1, 0.0f);
    for (size_t k = 0; k < numChunks; ++k) {
        const CoeffsF &c = coefs[k];
        const ChunkMap &m = maps[k];
        s0[k + 1] = (-c.a1 * m.mc + m.md) * s0[k] + m.mc * s1[k] + m.q0;
        s1[k + 1] = (-c.a2 * m.mc) * s0[k] + m.md * s1[k] + m.q1;
    }

    // Stage 3: rerun each chunk from the exact boundary state (float).
    for (size_t k = 0; k < numChunks; ++k) {
        const size_t lo = k * chunkSize;
        const size_t len = std::min(chunkSize, n - lo);
        const CoeffsF &c = coefs[k];
        float d1 = s0[k], d2 = s1[k];
        for (size_t i = 0; i < len; ++i) {
            const float xx = x[lo + i];
            const float yy = c.b0 * xx + d1;
            y[lo + i] = yy;
            const float n1 = c.b1 * xx - c.a1 * yy + d2;
            const float n2 = c.b2 * xx - c.a2 * yy;
            d1 = n1;
            d2 = n2;
        }
    }
    return y;
}

// Plain all-float32 serial filtering with the same coefficients (no scan).
// The difference to blockwiseF32 isolates the float state carry.
std::vector<float> serialF32(const std::vector<float> &x, const std::vector<CoeffsF> &coefs,
                             size_t chunkSize) {
    const size_t n = x.size();
    std::vector<float> y(n, 0.0f);
    float d1 = 0.0f, d2 = 0.0f;
    for (size_t k = 0; k < coefs.size(); ++k) {
        const size_t lo = k * chunkSize;
        const size_t len = std::min(chunkSize, n - lo);
        const CoeffsF &c = coefs[k];
        for (size_t i = 0; i < len; ++i) {
            const float xx = x[lo + i];
            const float yy = c.b0 * xx + d1;
            y[lo + i] = yy;
            const float n1 = c.b1 * xx - c.a1 * yy + d2;
            const float n2 = c.b2 * xx - c.a2 * yy;
            d1 = n1;
            d2 = n2;
        }
    }
    return y;
}

struct SVFCoeffsD {
    double a1, a2, a3;
};

struct SVFCoeffsF {
    float a1, a2, a3;
};

// TPT state variable filter (Zavalishin / trapezoidal integrators), lowpass
// output v2.  Same bilinear design as the RBJ biquad, different recursion.
SVFCoeffsD designSVFD(double fc, double sf, double Q) {
    fc = std::clamp(fc, sf * 1e-9, sf * 0.5 * (1.0 - 1e-6));
    const double g = std::tan(kPi * fc / sf);
    const double k = 1.0 / Q;
    const double a1 = 1.0 / (1.0 + g * (g + k));
    const double a2 = g * a1;
    const double a3 = g * a2;
    return SVFCoeffsD{a1, a2, a3};
}

// Per-chunk SVF coefficients: double logmeanexp design, rounded to float.
std::vector<SVFCoeffsF> designSVFChunks(const std::vector<float> &cutOff, double sf, double Q,
                                        size_t chunkSize) {
    const size_t n = cutOff.size();
    const size_t numChunks = (n + chunkSize - 1) / chunkSize;
    std::vector<SVFCoeffsF> coefs(numChunks);
    for (size_t k = 0; k < numChunks; ++k) {
        const size_t lo = k * chunkSize;
        const size_t len = std::min(chunkSize, n - lo);
        double logSum = 0.0;
        for (size_t i = 0; i < len; ++i) {
            logSum += std::log(std::max(static_cast<double>(cutOff[lo + i]), 1e-30));
        }
        const SVFCoeffsD c = designSVFD(std::exp(logSum / static_cast<double>(len)), sf, Q);
        coefs[k] = SVFCoeffsF{static_cast<float>(c.a1), static_cast<float>(c.a2),
                              static_cast<float>(c.a3)};
    }
    return coefs;
}

// A^n = mc A + md I for an arbitrary 2x2 matrix with trace t and determinant
// det, via repeated squaring in the Cayley-Hamilton basis.
template<typename F>
void matPow2x2(F t, F det, int n, F &mc, F &md) {
    F ac = 0, ad = 1;  // A^0
    F bc = 1, bd = 0;  // A^1
    for (int b = 0; b < 31; ++b) {
        if (((n >> b) & 1) != 0) {
            const F nc = ac * bd + ad * bc + t * ac * bc;
            const F nd = ad * bd - det * ac * bc;
            ac = nc;
            ad = nd;
        }
        const F nbc = F(2) * bc * bd + t * bc * bc;
        const F nbd = bd * bd - det * bc * bc;
        bc = nbc;
        bd = nbd;
    }
    mc = ac;
    md = ad;
}

// Blockwise TPT SVF in precision F (float or double).  Coeffs are already in F.
template<typename F>
std::vector<F> blockwiseSVF(const std::vector<float> &x, const std::vector<SVFCoeffsF> &coefsF,
                            size_t chunkSize) {
    const size_t n = x.size();
    const size_t numChunks = coefsF.size();
    std::vector<F> y(n, F(0));
    std::vector<SVFCoeffsF> ignored;  // keeps the template signature symmetrical
    (void)ignored;

    std::vector<F> a1s(numChunks), a2s(numChunks), a3s(numChunks);
    for (size_t k = 0; k < numChunks; ++k) {
        a1s[k] = static_cast<F>(coefsF[k].a1);
        a2s[k] = static_cast<F>(coefsF[k].a2);
        a3s[k] = static_cast<F>(coefsF[k].a3);
    }

    struct Map {
        F mc, md;
        F q0, q1;
    };
    std::vector<Map> maps(numChunks);
    for (size_t k = 0; k < numChunks; ++k) {
        const size_t lo = k * chunkSize;
        const size_t len = std::min(chunkSize, n - lo);
        const F a1 = a1s[k], a2 = a2s[k], a3 = a3s[k];
        const F A00 = F(2) * a1 - F(1), A01 = F(-2) * a2;
        const F A10 = F(2) * a2, A11 = F(1) - F(2) * a3;
        const F B0 = F(2) * a2, B1 = F(2) * a3;

        F s0 = F(0), s1 = F(0);
        for (size_t i = 0; i < len; ++i) {
            const F u = static_cast<F>(x[lo + i]);
            const F v2 = a2 * s0 + (F(1) - a3) * s1 + a3 * u;
            const F n0 = A00 * s0 + A01 * s1 + B0 * u;
            const F n1 = A10 * s0 + A11 * s1 + B1 * u;
            (void)v2;
            s0 = n0;
            s1 = n1;
        }
        const F tr = A00 + A11;
        const F det = A00 * A11 - A01 * A10;
        F mc, md;
        matPow2x2<F>(tr, det, static_cast<int>(len), mc, md);
        maps[k] = Map{mc, md, s0, s1};
    }

    std::vector<F> s0v(numChunks + 1, F(0)), s1v(numChunks + 1, F(0));
    for (size_t k = 0; k < numChunks; ++k) {
        const F a1 = a1s[k], a2 = a2s[k], a3 = a3s[k];
        const F A00 = F(2) * a1 - F(1), A01 = F(-2) * a2;
        const F A10 = F(2) * a2, A11 = F(1) - F(2) * a3;
        const Map &m = maps[k];
        const F M00 = m.mc * A00 + m.md, M01 = m.mc * A01;
        const F M10 = m.mc * A10, M11 = m.mc * A11 + m.md;
        s0v[k + 1] = M00 * s0v[k] + M01 * s1v[k] + m.q0;
        s1v[k + 1] = M10 * s0v[k] + M11 * s1v[k] + m.q1;
    }

    for (size_t k = 0; k < numChunks; ++k) {
        const size_t lo = k * chunkSize;
        const size_t len = std::min(chunkSize, n - lo);
        const F a1 = a1s[k], a2 = a2s[k], a3 = a3s[k];
        const F A00 = F(2) * a1 - F(1), A01 = F(-2) * a2;
        const F A10 = F(2) * a2, A11 = F(1) - F(2) * a3;
        const F B0 = F(2) * a2, B1 = F(2) * a3;
        F s0 = s0v[k], s1 = s1v[k];
        for (size_t i = 0; i < len; ++i) {
            const F u = static_cast<F>(x[lo + i]);
            y[lo + i] = a2 * s0 + (F(1) - a3) * s1 + a3 * u;
            const F n0 = A00 * s0 + A01 * s1 + B0 * u;
            const F n1 = A10 * s0 + A11 * s1 + B1 * u;
            s0 = n0;
            s1 = n1;
        }
    }
    return y;
}

// Serial TPT SVF in precision F (for isolating blockwise vs recursion error).
template<typename F>
std::vector<F> serialSVF(const std::vector<float> &x, const std::vector<SVFCoeffsF> &coefsF,
                         size_t chunkSize) {
    const size_t n = x.size();
    std::vector<F> y(n, F(0));
    F s0 = F(0), s1 = F(0);
    for (size_t k = 0; k < coefsF.size(); ++k) {
        const size_t lo = k * chunkSize;
        const size_t len = std::min(chunkSize, n - lo);
        const F a1 = static_cast<F>(coefsF[k].a1);
        const F a2 = static_cast<F>(coefsF[k].a2);
        const F a3 = static_cast<F>(coefsF[k].a3);
        const F A00 = F(2) * a1 - F(1), A01 = F(-2) * a2;
        const F A10 = F(2) * a2, A11 = F(1) - F(2) * a3;
        const F B0 = F(2) * a2, B1 = F(2) * a3;
        for (size_t i = 0; i < len; ++i) {
            const F u = static_cast<F>(x[lo + i]);
            y[lo + i] = a2 * s0 + (F(1) - a3) * s1 + a3 * u;
            const F n0 = A00 * s0 + A01 * s1 + B0 * u;
            const F n1 = A10 * s0 + A11 * s1 + B1 * u;
            s0 = n0;
            s1 = n1;
        }
    }
    return y;
}

template<typename T>
double relErrorDb(const std::vector<double> &ref, const std::vector<T> &got) {
    double error = 0.0, signal = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        signal += ref[i] * ref[i];
        const double d = ref[i] - static_cast<double>(got[i]);
        error += d * d;
    }
    return 10.0 * std::log10(std::max(error, 1e-300) / std::max(signal, 1e-300));
}

template<typename T>
double relErrorDbAny(const std::vector<T> &ref, const std::vector<T> &got) {
    double error = 0.0, signal = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = static_cast<double>(ref[i]);
        const double g = static_cast<double>(got[i]);
        signal += r * r;
        const double d = r - g;
        error += d * d;
    }
    return 10.0 * std::log10(std::max(error, 1e-300) / std::max(signal, 1e-300));
}

}  // namespace

int main() {
    std::mt19937 rng(1234);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> x(kNumSamples);
    for (size_t i = 0; i < kNumSamples; ++i) {
        x[i] = dist(rng);
    }
    auto bx = toBuffer(x);

    const double qs[] = {0.5, 0.707, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0};
    const double fcs[] = {10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0};
    const int nq = static_cast<int>(sizeof(qs) / sizeof(qs[0]));
    const int nf = static_cast<int>(sizeof(fcs) / sizeof(fcs[0]));

    std::vector<double> errAll(static_cast<size_t>(nq) * nf), errLib(errAll.size()),
        errSerial(errAll.size()), errSvf32(errAll.size()), errSvf64(errAll.size());
    for (int i = 0; i < nf; ++i) {
        std::vector<float> cut(kNumSamples, static_cast<float>(fcs[i]));
        auto bcut = toBuffer(cut);
        for (int j = 0; j < nq; ++j) {
            const auto ref = reference(x, cut, kSf, qs[j], kChunk, LowPass);
            const auto coefs = designChunks(cut, kSf, qs[j], kChunk, LowPass);
            const size_t at = static_cast<size_t>(i) * nq + j;

            errAll[at] = relErrorDb(ref, blockwiseF32(x, coefs, kChunk));
            errSerial[at] = relErrorDb(ref, serialF32(x, coefs, kChunk));

            const auto lib = vdsp::biquad<float>(bx, bcut, static_cast<float>(kSf),
                                                 static_cast<float>(qs[j]), kChunk, LowPass);
            std::vector<float> gotLib(static_cast<size_t>(lib.dim(0).extent()));
            for (size_t s = 0; s < gotLib.size(); ++s) {
                gotLib[s] = lib(static_cast<int>(s));
            }
            errLib[at] = relErrorDb(ref, gotLib);

            const auto svfCoefs = designSVFChunks(cut, kSf, qs[j], kChunk);
            errSvf32[at] = relErrorDb(ref, blockwiseSVF<float>(x, svfCoefs, kChunk));
            errSvf64[at] = relErrorDb(ref, blockwiseSVF<double>(x, svfCoefs, kChunk));
        }
    }

    auto printTable = [&](const char *title, const std::vector<double> &err) {
        std::printf("\n%s\n", title);
        std::printf("%8s", "fc\\Q");
        for (int j = 0; j < nq; ++j) {
            std::printf("%10.3g", qs[j]);
        }
        std::printf("\n");
        for (int i = 0; i < nf; ++i) {
            std::printf("%8.4g", fcs[i]);
            for (int j = 0; j < nq; ++j) {
                std::printf("%10.1f", err[static_cast<size_t>(i) * nq + j]);
            }
            std::printf("\n");
        }
    };

    std::printf("10 s white noise, 48 kHz, chunk 1024; coefficients designed in double "
                "on host, rounded to float\n");
    printTable("all-float32 blockwise (Metal-style) vs float64 reference [dB]", errAll);
    printTable("float32 serial filter (same coefficients) vs float64 reference [dB]",
               errSerial);
    printTable("all-float32 TPT SVF blockwise vs float64 RBJ reference [dB]", errSvf32);
    printTable("TPT SVF blockwise with double recursion but float-rounded coefficients [dB]",
               errSvf64);
    printTable("vdsp::biquad<float> (f32 audio, f64 state) vs float64 reference [dB]",
               errLib);

    std::printf("\nSVF diagnostics (blockwise vs serial, and serial vs reference) [dB]\n");
    std::printf("%8s %8s %16s %16s %16s %16s\n", "fc", "Q", "svf64 bw-vs-ser",
                "svf64 ser-vs-ref", "svf32 bw-vs-ser", "svf32 ser-vs-ref");
    for (int i = 0; i < nf; ++i) {
        for (int j = 0; j < nq; ++j) {
            const double fc = fcs[i], Q = qs[j];
            if (!((fc == 10.0 && Q == 32.0) || (fc == 20.0 && Q == 0.707) ||
                  (fc == 100.0 && Q == 0.707) || (fc == 1000.0 && Q == 0.707) ||
                  (fc == 100.0 && Q == 16.0) || (fc == 5000.0 && Q == 0.5))) {
                continue;
            }
            std::vector<float> cut(kNumSamples, static_cast<float>(fc));
            const auto ref = reference(x, cut, kSf, Q, kChunk, LowPass);
            const auto coefs = designSVFChunks(cut, kSf, Q, kChunk);
            const auto b64 = blockwiseSVF<double>(x, coefs, kChunk);
            const auto s64 = serialSVF<double>(x, coefs, kChunk);
            const auto b32 = blockwiseSVF<float>(x, coefs, kChunk);
            const auto s32 = serialSVF<float>(x, coefs, kChunk);
            std::printf("%8.4g %8.4g %16.1f %16.1f %16.1f %16.1f\n", fc, Q,
                        relErrorDbAny(s64, b64), relErrorDb(ref, s64),
                        relErrorDbAny(s32, b32), relErrorDb(ref, s32));
        }
    }

    std::printf("\nstate time constant tau = Q/(pi*fc) [ms]\n");
    std::printf("%8s", "fc\\Q");
    for (int j = 0; j < nq; ++j) {
        std::printf("%10.3g", qs[j]);
    }
    std::printf("\n");
    for (int i = 0; i < nf; ++i) {
        std::printf("%8.4g", fcs[i]);
        for (int j = 0; j < nq; ++j) {
            std::printf("%10.1f", 1000.0 * qs[j] / (kPi * fcs[i]));
        }
        std::printf("\n");
    }
    return 0;
}
