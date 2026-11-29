#include "vdsp/sinc_variable_rate.hpp"
#include "runtime/runtime.hpp"
#if VDSP_USE_JIT
#include "runtime/jit.hpp"
#include "pipeline.hpp"
#else
#include "farrow.hpp"
#include "sinc_variable_rate_kernels.hpp"
#endif
#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace vdsp {
namespace {
// Farrow coefficients depend only on taps.  The design takes a few hundred
// microseconds, so the host keeps a small bounded cache instead of rebuilding
// it per call.  The cache is pure data (no per-call state) and thread safe.
detail::sinc_variable_rate::FarrowDesign farrowDesign(int taps) {
    static std::mutex mutex;
    static std::map<int, detail::sinc_variable_rate::FarrowDesign> cache;
    std::lock_guard<std::mutex> lock(mutex);
    const auto it = cache.find(taps);
    if (it != cache.end()) {
        return it->second;
    }
    if (cache.size() >= 4) {
        cache.clear();
    }
    return cache.emplace(taps, detail::sinc_variable_rate::designFarrow(taps)).first->second;
}

struct Prepared {
    Halide::Runtime::Buffer<int32_t> idx;
    Halide::Runtime::Buffer<float> devF;
    Halide::Runtime::Buffer<double> devD;
    Halide::Runtime::Buffer<float> coefF, denF;
    Halide::Runtime::Buffer<double> coefD, denD;
    int32_t outputs = 0;
};

template<typename T>
const Halide::Runtime::Buffer<T> &deviceDev(const Prepared &p) {
    if constexpr (std::is_same_v<T, float>) {
        return p.devF;
    } else {
        return p.devD;
    }
}

template<typename T>
const Halide::Runtime::Buffer<T> &deviceCoef(const Prepared &p) {
    if constexpr (std::is_same_v<T, float>) {
        return p.coefF;
    } else {
        return p.coefD;
    }
}

template<typename T>
const Halide::Runtime::Buffer<T> &deviceDen(const Prepared &p) {
    if constexpr (std::is_same_v<T, float>) {
        return p.denF;
    } else {
        return p.denD;
    }
}

template<typename T>
Prepared prepare(const Halide::Runtime::Buffer<T> &x,
                 const Halide::Runtime::Buffer<double> &grid,
                 std::size_t halfWidth, Backend backend) {
    if (x.type() != halide_type_of<T>()) {
        throw std::invalid_argument("vdsp::sinc_resample_variable_rate: x has an invalid sample type");
    }
    if (grid.type() != halide_type_of<double>()) {
        throw std::invalid_argument("vdsp::sinc_resample_variable_rate: grid must be float64");
    }
    if (x.dimensions() != 1 || (x.raw_buffer()->host == nullptr && x.raw_buffer()->device == 0)) {
        throw std::invalid_argument("vdsp::sinc_resample_variable_rate: x must be a defined one-dimensional buffer");
    }
    if (grid.dimensions() != 1 ||
        (grid.raw_buffer()->host == nullptr && grid.raw_buffer()->device == 0)) {
        throw std::invalid_argument("vdsp::sinc_resample_variable_rate: grid must be a defined one-dimensional buffer");
    }
    if (x.dim(0).stride() != 1 || grid.dim(0).stride() != 1) {
        throw std::invalid_argument("vdsp::sinc_resample_variable_rate: x and grid must be contiguous (stride 1)");
    }
    if (x.dim(0).min() != 0 || grid.dim(0).min() != 0) {
        throw std::invalid_argument("vdsp::sinc_resample_variable_rate: x and grid must start at index 0");
    }
    const int64_t n = x.dim(0).extent();
    const int64_t m = grid.dim(0).extent();
    if (n <= 0 || m <= 0) {
        throw std::invalid_argument("vdsp::sinc_resample_variable_rate: x and grid must be non-empty");
    }
    if (n > std::numeric_limits<int32_t>::max() || m > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("vdsp::sinc_resample_variable_rate: signal is too long for the int32 index space");
    }
    if (halfWidth == 0) {
        throw std::invalid_argument("vdsp::sinc_resample_variable_rate: halfWidth must be positive");
    }
    constexpr std::size_t kMaxHalf = (static_cast<std::size_t>(std::numeric_limits<int32_t>::max()) - 1) / 2;
    if (halfWidth > kMaxHalf) {
        throw std::invalid_argument("vdsp::sinc_resample_variable_rate: halfWidth is too large");
    }
    const int64_t taps = 2 * static_cast<int64_t>(halfWidth) + 1;
    if (taps > n) {
        throw std::invalid_argument("vdsp::sinc_resample_variable_rate: the window is longer than x");
    }
    if (backend != Backend::Cpu && !std::is_same_v<T, float>) {
        throw std::invalid_argument("vdsp::sinc_resample_variable_rate: GPU supports float only; select CPU for double");
    }
    runtime::require_input("sinc_resample_variable_rate", backend, *x.raw_buffer());
    runtime::require_host("sinc_resample_variable_rate", "grid (position table)", *grid.raw_buffer());

    Prepared p;
    p.outputs = static_cast<int32_t>(m);
    p.idx = Halide::Runtime::Buffer<int32_t>(p.outputs);
    if constexpr (std::is_same_v<T, float>) {
        p.devF = Halide::Runtime::Buffer<float>(p.outputs);
    } else {
        p.devD = Halide::Runtime::Buffer<double>(p.outputs);
    }
    for (int32_t o = 0; o < p.outputs; ++o) {
        const double pos = grid(o);
        if (!std::isfinite(pos)) {
            throw std::invalid_argument("vdsp::sinc_resample_variable_rate: grid values must be finite");
        }
        if (pos < -0.5 || pos > static_cast<double>(n) - 0.5) {
            throw std::invalid_argument("vdsp::sinc_resample_variable_rate: grid position outside x");
        }
        // Ties to even, matching torch.round.
        const long long id = std::llrint(pos);
        if (id - static_cast<long long>(halfWidth) < 0 ||
            id + static_cast<long long>(halfWidth) > static_cast<long long>(n) - 1) {
            throw std::invalid_argument(
                "vdsp::sinc_resample_variable_rate: every window must fit inside x; pad x by halfWidth "
                "samples on both sides of the used positions");
        }
        p.idx(o) = static_cast<int32_t>(id);
        if constexpr (std::is_same_v<T, float>) {
            p.devF(o) = static_cast<float>(pos - static_cast<double>(id));
        } else {
            p.devD(o) = pos - static_cast<double>(id);
        }
    }

    const int taps32 = static_cast<int>(taps);
    const int np = detail::sinc_variable_rate::kFarrowOrder + 1;
    const auto design = farrowDesign(taps32);
    if constexpr (std::is_same_v<T, float>) {
        p.coefF = Halide::Runtime::Buffer<float>(taps32, np);
        p.denF = Halide::Runtime::Buffer<float>(np);
        for (int j = 0; j < np; ++j) {
            p.denF(j) = static_cast<float>(design.s[static_cast<size_t>(j)]);
            for (int t = 0; t < taps32; ++t) {
                p.coefF(t, j) = static_cast<float>(design.c[static_cast<size_t>(j) * taps32 + t]);
            }
        }
    } else {
        p.coefD = Halide::Runtime::Buffer<double>(taps32, np);
        p.denD = Halide::Runtime::Buffer<double>(np);
        for (int j = 0; j < np; ++j) {
            p.denD(j) = design.s[static_cast<size_t>(j)];
            for (int t = 0; t < taps32; ++t) {
                p.coefD(t, j) = design.c[static_cast<size_t>(j) * taps32 + t];
            }
        }
    }
    return p;
}

template<typename T>
void run(const Prepared &p, const Halide::Runtime::Buffer<T> &x,
         Halide::Runtime::Buffer<T> &out, Backend backend) {
    const auto &dev = deviceDev<T>(p);
    const auto &coef = deviceCoef<T>(p);
    const auto &den = deviceDen<T>(p);
#if VDSP_USE_JIT
    static runtime::JitCache<int> cache;
    auto fn = cache.get("sinc_resample_variable_rate", backend, 0, [&](const Halide::Target &target) {
        return detail::sinc_variable_rate::compilePipeline<T>(target);
    });
    runtime::invoke("sinc_resample_variable_rate", backend, out, fn, x, p.idx, dev, coef, den);
#else
    auto fn = generated::sinc_variable_rate_grid(backend, x.type());
    using runtime::raw;
    runtime::invoke("sinc_resample_variable_rate", backend, out, fn, raw(x), raw(p.idx), raw(dev),
                    raw(coef), raw(den));
#endif
}
}  // namespace

template<SincSample T>
Halide::Runtime::Buffer<T> sinc_resample_variable_rate(
    const Halide::Runtime::Buffer<T> &x, const Halide::Runtime::Buffer<double> &grid,
    std::size_t halfWidth, Backend backend) {
    const auto p = prepare(x, grid, halfWidth, backend);
    Halide::Runtime::Buffer<T> out(p.outputs);
    run(p, x, out, backend);
    return out;
}

template Halide::Runtime::Buffer<float> sinc_resample_variable_rate<float>(
    const Halide::Runtime::Buffer<float> &, const Halide::Runtime::Buffer<double> &,
    std::size_t, Backend);
template Halide::Runtime::Buffer<double> sinc_resample_variable_rate<double>(
    const Halide::Runtime::Buffer<double> &, const Halide::Runtime::Buffer<double> &,
    std::size_t, Backend);

}  // namespace vdsp
