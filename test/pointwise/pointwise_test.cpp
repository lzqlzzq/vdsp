#include "vdsp/expr.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using vdsp::Backend;
using vdsp::Buffer;
using vdsp::PackedBuffer;

void check(bool ok, const char *msg) {
    if (!ok) throw std::runtime_error(msg);
}

template<typename T>
std::uint64_t ulp_distance(T a, T b) {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<std::uint64_t>::max();
    if (a == b) return 0;
    if constexpr (std::is_same_v<T, float>) {
        auto ua = std::bit_cast<std::int32_t>(a);
        auto ub = std::bit_cast<std::int32_t>(b);
        if (ua < 0) ua = std::numeric_limits<std::int32_t>::min() - ua;
        if (ub < 0) ub = std::numeric_limits<std::int32_t>::min() - ub;
        return static_cast<std::uint64_t>(std::abs(static_cast<std::int64_t>(ua) -
                                                   static_cast<std::int64_t>(ub)));
    } else {
        auto ua = std::bit_cast<std::int64_t>(a);
        auto ub = std::bit_cast<std::int64_t>(b);
        auto toOrdered = [](std::int64_t v) -> std::uint64_t {
            return v < 0 ? static_cast<std::uint64_t>(~v) : (static_cast<std::uint64_t>(v) | (1ULL << 63));
        };
        const auto oa = toOrdered(ua);
        const auto ob = toOrdered(ub);
        return oa > ob ? oa - ob : ob - oa;
    }
}

template<typename T>
void checkBufferUlp(const Buffer<T> &got, const std::vector<long double> &ref,
                    std::uint64_t maxUlp, const char *label) {
    check(got.size() == ref.size(), label);
    for (std::size_t i = 0; i < got.size(); ++i) {
        const T expected = static_cast<T>(ref[i]);
        const auto d = ulp_distance(got[i], expected);
        if (d > maxUlp) {
            std::fprintf(stderr, "%s mismatch at %zu: got=%.17g ref=%.17g ulp=%llu\n",
                         label, i, static_cast<double>(got[i]), static_cast<double>(expected),
                         static_cast<unsigned long long>(d));
            throw std::runtime_error(label);
        }
    }
}

template<typename T>
void checkBufferAffine(const Buffer<T> &got, const Buffer<T> &a, const Buffer<T> &b,
                       double alpha, double beta, double gamma, const char *label) {
    check(got.size() == a.size() && got.size() == b.size(), label);
    const long double al = static_cast<long double>(static_cast<T>(alpha));
    const long double bl = static_cast<long double>(static_cast<T>(beta));
    const long double gl = static_cast<long double>(static_cast<T>(gamma));
    const long double eps = static_cast<long double>(std::numeric_limits<T>::epsilon());
    for (std::size_t i = 0; i < got.size(); ++i) {
        const long double ax = al * static_cast<long double>(a[i]);
        const long double by = bl * static_cast<long double>(b[i]);
        const long double ref = ax + by + gl;
        const long double diff = std::abs(static_cast<long double>(got[i]) - ref);
        const long double bound = 2.0L * eps * (std::abs(ax) + std::abs(by) + std::abs(gl) + std::abs(ref));
        if (!std::isfinite(diff) || !(diff <= bound)) {
            std::fprintf(stderr, "%s mismatch at %zu: got=%.17g ref=%.17Lg diff=%.3Le bound=%.3Le\n",
                         label, i, static_cast<double>(got[i]), ref, diff, bound);
            throw std::runtime_error(label);
        }
    }
}

template<vdsp::Sample T>
void testPointwiseAccuracy() {
    for (std::size_t n : {std::size_t{1}, std::size_t{7}, std::size_t{63},
                          std::size_t{4097}, std::size_t{10000}}) {
        Buffer<T> a(n), b(n), ap(n), bp(n);
        for (std::size_t i = 0; i < n; ++i) {
            a[i] = static_cast<T>(0.25 + 1.75 * std::sin(0.13 * static_cast<double>(i) + 0.4));
            b[i] = static_cast<T>((i % 2 == 0 ? 1.0 : -1.0) *
                                  (0.5 + 0.4 * std::cos(0.07 * static_cast<double>(i))));
            ap[i] = static_cast<T>(0.5 + std::abs(static_cast<double>(a[i])));
            bp[i] = static_cast<T>(0.5 + std::abs(static_cast<double>(b[i])));
        }

        auto ref = [&](auto fn) {
            std::vector<long double> r(n);
            for (std::size_t i = 0; i < n; ++i) {
                r[i] = fn(static_cast<long double>(a[i]), static_cast<long double>(b[i]));
            }
            return r;
        };

        checkBufferUlp((+a).eval(), ref([](auto x, auto) { return x; }), 0, "unary +");
        checkBufferUlp((-a).eval(), ref([](auto x, auto) { return -x; }), 0, "unary -");
        checkBufferUlp((a + 2.5).eval(), ref([](auto x, auto) { return x + 2.5L; }), 2, "a + s");
        checkBufferUlp((2.5 + a).eval(), ref([](auto x, auto) { return 2.5L + x; }), 2, "s + a");
        checkBufferUlp((a - 1.25).eval(), ref([](auto x, auto) { return x - 1.25L; }), 2, "a - s");
        checkBufferUlp((1.25 - a).eval(), ref([](auto x, auto) { return 1.25L - x; }), 2, "s - a");
        checkBufferUlp((a * 3.125).eval(), ref([](auto x, auto) { return x * 3.125L; }), 2, "a * s");
        checkBufferUlp((3.125 * a).eval(), ref([](auto x, auto) { return 3.125L * x; }), 2, "s * a");
        auto quotient = (a / 3.0).eval();
        for (std::size_t i = 0; i < n; ++i) {
            check(ulp_distance(quotient[i], T(a[i]) / T(3.0)) == 0, "direct scalar division");
        }
        checkBufferUlp((3.0 / b).eval(), ref([](auto, auto y) { return 3.0L / y; }), 2, "s / b");

        checkBufferUlp((a + b).eval(), ref([](auto x, auto y) { return x + y; }), 2, "a + b");
        checkBufferUlp((a - b).eval(), ref([](auto x, auto y) { return x - y; }), 2, "a - b");
        checkBufferUlp((a * b).eval(), ref([](auto x, auto y) { return x * y; }), 2, "a * b");
        checkBufferUlp((a / b).eval(), ref([](auto x, auto y) { return x / y; }), 2, "a / b");

        // Folded affine combinations: <= 2 ULP on positive non-cancelling signals and
        // <= 2*eps backward error bound on signed signals.
        std::vector<long double> refPos(n);
        for (std::size_t i = 0; i < n; ++i) {
            refPos[i] = static_cast<long double>(static_cast<T>(0.7)) * static_cast<long double>(ap[i]) +
                        static_cast<long double>(static_cast<T>(0.3)) * static_cast<long double>(bp[i]);
        }
        checkBufferUlp((0.7 * ap + 0.3 * bp).eval(), refPos, 2, "0.7*ap + 0.3*bp <= 2 ULP");
        checkBufferAffine((0.7 * a + 0.3 * b).eval(), a, b, 0.7, 0.3, 0.0, "0.7*a + 0.3*b");
        checkBufferAffine((-a * 2.0 + 1.5).eval(), a, b, -2.0, 0.0, 1.5, "-a*2 + 1.5");
        checkBufferAffine((2.0 * (a + b) - 0.5).eval(), a, b, 2.0, 2.0, -0.5, "2*(a+b)-0.5");
        checkBufferUlp((0.5 * (a * b)).eval(),
                       ref([](auto x, auto y) { return 0.5L * x * y; }), 2, "0.5*(a*b)");
        checkBufferUlp(((2.0 * a) / b).eval(),
                       ref([](auto x, auto y) { return (2.0L * x) / y; }), 2, "(2*a)/b");
    }
}

void testInPlaceLargeSizes() {
    // In-place aliasing must stay single-write for non-multiple-of-lanes and
    // non-multiple-of-4096 sizes.
    for (std::size_t n : {std::size_t{48003}, std::size_t{240007}, std::size_t{65537},
                          std::size_t{49152}, std::size_t{48000}, std::size_t{8192}}) {
        // Unary in-place scalar multiply (x *= 0.5f), exact for power-of-two.
        Buffer<float> x(n);
        for (std::size_t i = 0; i < n; ++i) x[i] = std::sin(0.13f * static_cast<float>(i)) + 0.5f;
        std::vector<float> ref(n);
        for (std::size_t i = 0; i < n; ++i) ref[i] = 0.5f * x[i];
        x *= 0.5f;
        for (std::size_t i = 0; i < n; ++i) {
            if (x[i] != ref[i]) {
                std::fprintf(stderr, "in-place x*=0.5f mismatch at n=%zu i=%zu got=%.9g ref=%.9g\n",
                             n, i, x[i], ref[i]);
                throw std::runtime_error("in-place unary multiply");
            }
        }

        // Unary in-place division (x /= 2.0f), exact for power-of-two.
        Buffer<float> d(n);
        for (std::size_t i = 0; i < n; ++i) d[i] = std::cos(0.07f * static_cast<float>(i)) + 2.0f;
        for (std::size_t i = 0; i < n; ++i) ref[i] = d[i] / 2.0f;
        d /= 2.0f;
        for (std::size_t i = 0; i < n; ++i) {
            if (d[i] != ref[i]) {
                std::fprintf(stderr, "in-place x/=2.0f mismatch at n=%zu i=%zu\n", n, i);
                throw std::runtime_error("in-place unary division");
            }
        }

        // Binary in-place add (x += y, out aliases the left operand).
        Buffer<float> a(n), b(n);
        for (std::size_t i = 0; i < n; ++i) {
            a[i] = std::sin(0.11f * static_cast<float>(i));
            b[i] = std::cos(0.09f * static_cast<float>(i));
            ref[i] = a[i] + b[i];
        }
        a += b;
        for (std::size_t i = 0; i < n; ++i) {
            if (a[i] != ref[i]) {
                std::fprintf(stderr, "in-place a+=b mismatch at n=%zu i=%zu got=%.9g ref=%.9g\n",
                             n, i, a[i], ref[i]);
                throw std::runtime_error("in-place binary add");
            }
        }
    }

    // Double precision spot checks at non-multiple-of-lanes sizes.
    for (std::size_t n : {std::size_t{48003}, std::size_t{240007}}) {
        Buffer<double> x(n);
        for (std::size_t i = 0; i < n; ++i) x[i] = std::sin(0.05 * static_cast<double>(i)) + 1.0;
        std::vector<double> ref(n);
        for (std::size_t i = 0; i < n; ++i) ref[i] = 0.5 * x[i];
        x *= 0.5;
        for (std::size_t i = 0; i < n; ++i) {
            if (x[i] != ref[i]) {
                std::fprintf(stderr, "double in-place x*=0.5 mismatch at n=%zu i=%zu\n", n, i);
                throw std::runtime_error("double in-place unary multiply");
            }
        }
    }
}

void testSubnormalGuard() {
    Buffer<double> large(16, 0x1p800);
    auto scaled = ((large * 0x1p-600) * 0x1p-600).eval();
    auto staged = ((large * 0x1p-600).eval() * 0x1p-600).eval();
    check(scaled[0] == 0x1p-400 && scaled[0] == staged[0], "double scale underflow");
    Buffer<double> huge(16, 0x1p1023), divisor(16, 2.0), quarter(16, 0.25);
    auto quotient = ((huge / divisor) * 2.0).eval();
    auto product = (huge * (quarter * 2.0)).eval();
    check(quotient[0] == huge[0] && quotient[0] == ((huge / divisor).eval() * 2.0).eval()[0],
          "post-division gain preserves range");
    check(product[0] == 0x1p1022 && product[0] == (huge * (quarter * 2.0).eval()).eval()[0],
          "right product gain preserves range");
    bool rejected = false;
    try {
        Buffer<double> bad(16, std::numeric_limits<double>::quiet_NaN());
        checkBufferAffine(bad, divisor, quarter, 1, 1, 0, "injected NaN");
    } catch (const std::runtime_error &) { rejected = true; }
    check(rejected, "affine comparison rejects NaN");

    // (x * 1e-25f) * 1e-25f would underflow folded product to 0.0f in float, whereas
    // unfused (1e30f * 1e-25f) * 1e-25f = 1e5f * 1e-25f = 1e-20f!
    Buffer<float> x(16, 1e30f);
    auto y = ((x * 1e-25f) * 1e-25f).eval();
    for (std::size_t i = 0; i < y.size(); ++i) {
        check(std::isfinite(y[i]) && std::abs(y[i] - 1e-20f) < 1e-25f,
              "subnormal/underflow guard prevents invalid affine fold");
    }

    // Overflow guard: (x * 1e25f) * 1e25f on x = 1e-30f -> 1e-5f * 1e25f = 1e20f!
    Buffer<float> small(16, 1e-30f);
    auto z = ((small * 1e25f) * 1e25f).eval();
    for (std::size_t i = 0; i < z.size(); ++i) {
        check(std::isfinite(z[i]) && std::abs(z[i] - 1e20f) / 1e20f < 1e-5f,
              "overflow guard prevents inf affine fold");
    }
}

void testPackedPointwise() {
    PackedBuffer<double> a{{1.0, 2.0, 3.0}, {4.0, 5.0}};
    PackedBuffer<double> b{{10.0, 20.0, 30.0}, {40.0, 50.0}};
    auto c = (0.5 * a + 0.1 * b).eval();
    check(c.indices() == a.indices() && c.size() == 5, "packed pointwise preserves indices");
    for (std::size_t i = 0; i < 5; ++i) {
        check(std::abs(c.buffer()[i] - (0.5 * a.buffer()[i] + 0.1 * b.buffer()[i])) < 1e-12,
              "packed pointwise values");
    }

    // Mismatched packed indices rejected.
    PackedBuffer<double> mismatch{{1.0, 2.0}, {3.0, 4.0, 5.0}};
    bool threw = false;
    try {
        (void)(a + mismatch).eval();
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    check(threw, "mismatched packed indices rejected");
}

int testGpu() {
    bool tested = false;
    for (auto backend : {Backend::Metal, Backend::Cuda, Backend::OpenCL}) {
        if (!vdsp::backend_enabled(backend)) continue;
        tested = true;
        Buffer<float> a{1.f, 2.f, 3.f, 4.f}, b{2.f, 4.f, 6.f, 8.f};
        a.copy_to_device(backend);
        b.copy_to_device(backend);
        auto divided = (a / 3.0).eval().copy_to_host();
        for (std::size_t i = 0; i < a.size(); ++i) {
            check(ulp_distance(divided[i], a[i] / 3.f) <= 1, "GPU scalar division");
        }
        auto y = (0.7f * a + 0.3f * b).eval();
        check(y.device_dirty() && y.backend() == backend, "GPU pointwise stays on device");
        y.copy_to_host();
        for (std::size_t i = 0; i < 4; ++i) {
            const float expected = 0.7f * static_cast<float>(i + 1) + 0.3f * static_cast<float>(2 * (i + 1));
            check(ulp_distance(y[i], expected) <= 2, "GPU pointwise accuracy");
        }
    }
    if (!tested) {
        std::puts("SKIP: no GPU backend built");
        return 77;
    }
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    try {
        if (argc > 1 && std::string(argv[1]) == "--gpu") return testGpu();
        testPointwiseAccuracy<float>();
        testPointwiseAccuracy<double>();
        testSubnormalGuard();
        testPackedPointwise();
        testInPlaceLargeSizes();
        std::puts("pointwise tests passed");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
