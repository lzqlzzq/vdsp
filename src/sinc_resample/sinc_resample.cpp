#include "vdsp/sinc_resample.hpp"
#include "runtime/runtime.hpp"
#include "farrow.hpp"
#include "polyphase.hpp"
#if VDSP_USE_JIT
#include "runtime/jit.hpp"
#include "pipeline.hpp"
#else
#include "sinc_resample_kernels.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace vdsp {
namespace {
using Halide::Runtime::Buffer;

constexpr int32_t kMaxIndex = std::numeric_limits<int32_t>::max();
constexpr int32_t kMaxRetainedOutputs = 4 * 1024 * 1024;
constexpr const char *kSingleOp = "sinc_resample";
constexpr const char *kVarlenOp = "sinc_resample_varlen";
constexpr const char *kOutLenOp = "sinc_resample_output_length";
constexpr const char *kInLenOp = "sinc_resample_input_length";

[[noreturn]] void invalid(const char *op, const std::string &reason) {
    throw std::invalid_argument(std::string("vdsp::") + op + ": " + reason);
}

int32_t validatePadding(const char *op, SincPadding padding) {
    switch (padding) {
    case ZeroPad:
        return 0;
    case ClampPad:
        return 1;
    case ReflectPad:
        return 2;
    case CircularPad:
        return 3;
    }
    invalid(op, "invalid padding mode");
}

int32_t validateTaps(const char *op, std::size_t taps) {
    if (taps < detail::sinc_resample::kMinTaps || taps > detail::sinc_resample::kMaxTaps) {
        invalid(op, "taps must be in [2, 16384]");
    }
    return static_cast<int32_t>(taps);
}

template<typename T> int32_t require1DBuffer(const char *op, const Buffer<T> &buf, const char *name) {
    if (buf.type() != halide_type_of<T>()) {
        invalid(op, std::string(name) + " has an invalid sample type");
    }
    if (buf.dimensions() != 1 || (buf.raw_buffer()->host == nullptr && buf.raw_buffer()->device == 0)) {
        invalid(op, std::string(name) + " must be a defined one-dimensional buffer");
    }
    if (buf.dim(0).stride() != 1 || buf.dim(0).min() != 0) {
        invalid(op, std::string(name) + " must be contiguous and start at index 0");
    }
    const int32_t n = buf.dim(0).extent();
    if (n <= 0) {
        invalid(op, std::string(name) + " must be non-empty");
    }
    return n;
}

template<typename T> int32_t requireHostRatios(const char *op, const Buffer<T> &ratios) {
    const int32_t n = require1DBuffer(op, ratios, "ratios");
    runtime::require_host(op, "ratios", *ratios.raw_buffer());
    return n;
}

namespace resample = detail::sinc_resample;

struct FixedClock {
    double ratio;
    int32_t p = 0, q = 0;

    FixedClock(const char *op, double rate) : ratio(rate) {
        if (!(rate > 0 && std::isfinite(rate))) invalid(op, "ratio must be finite and positive");
        // Only accept a convergent whose double quotient reproduces the input.
        // The factor bound also ensures (p - 1) * q fits int32.
        int32_t prevP = 0, prevQ = 1, num = 1, den = 0;
        while (rate < resample::kMaxFactor + 1) {
            const int32_t a = static_cast<int32_t>(rate);
            const int32_t nextP = a * num + prevP, nextQ = a * den + prevQ;
            if (nextP > resample::kMaxFactor || nextQ > resample::kMaxFactor) break;
            if (static_cast<double>(nextP) / nextQ == ratio) {
                p = nextP;
                q = nextQ;
                break;
            }
            if (rate == a) break;
            rate = 1.0 / (rate - a);
            prevP = num;
            prevQ = den;
            num = nextP;
            den = nextQ;
        }
    }

    int32_t count(const char *op, std::size_t n) const {
        if (!n || n > kMaxIndex) invalid(op, "input length must be in [1, INT32_MAX]");
        if (p) {
            const auto m = (static_cast<int64_t>(n) * p + q - 1) / q;
            if (m > kMaxIndex) invalid(op, "output length exceeds INT32_MAX");
            return static_cast<int32_t>(m);
        }
        const double length = static_cast<double>(n);
        if (std::fma(length, ratio, -double(kMaxIndex)) > 0)
            invalid(op, "output length exceeds INT32_MAX");
        // Rounded multiplication can land exactly on an integer from either side.
        const double k = std::floor(length * ratio);
        return static_cast<int32_t>(k) + (std::fma(length, ratio, -k) > 0);
    }

    std::size_t prefix(std::size_t m) const {
        if (!m || m > kMaxIndex) invalid(kInLenOp, "outputs must be in [1, INT32_MAX]");
        if (p) {
            const auto n = (static_cast<int64_t>(m) - 1) * q / p + 1;
            if (n > kMaxIndex) invalid(kInLenOp, "input length exceeds INT32_MAX");
            return static_cast<std::size_t>(n);
        }
        const double target = static_cast<double>(m - 1);
        if (std::fma(double(kMaxIndex), ratio, -target) <= 0)
            invalid(kInLenOp, "input length exceeds INT32_MAX");
        const double k = std::floor(target / ratio);
        return static_cast<std::size_t>(k) + (std::fma(k, ratio, -target) <= 0);
    }

    bool usesTable(int32_t taps) const {
        return p && int64_t(p) * taps <= resample::kMaxTableValues;
    }
};

// Planning and grid generation must use identical, monotone prefix sums.
struct NeumaierAcc {
    double sum = 0.0;
    double comp = 0.0;
    double cur = 0.0;

    double advance(double r) noexcept {
        const double t = sum + r;
        if (sum >= r) {
            comp += (sum - t) + r;
        } else {
            comp += (r - t) + sum;
        }
        sum = t;
        cur = std::max(cur, sum + comp);
        return cur;
    }

    double checkedAdvance(const char *op, double r) {
        if (!std::isfinite(r) || r <= 0.0 || r > kMaxIndex) {
            invalid(op, "ratios must be finite, positive and at most INT32_MAX");
        }
        return advance(r);
    }

    int32_t count(const char *op) const {
        if (!(cur > 0.0 && cur <= kMaxIndex)) {
            invalid(op, "output length exceeds INT32_MAX");
        }
        return static_cast<int32_t>(std::ceil(cur));
    }
};

template<typename T> int32_t outputCount(const char *op, const T *ratios, int32_t n) {
    NeumaierAcc acc;
    for (int32_t i = 0; i < n; ++i) {
        acc.checkedAdvance(op, ratios[i]);
    }
    return acc.count(op);
}

template<typename T> struct HostScratch {
    std::vector<int32_t> idx;
    std::vector<T> phase;
    std::vector<int32_t> seqId;
    std::vector<int32_t> seqStart;
    std::vector<int32_t> seqLen;
    std::vector<int32_t> outStart;

    void resize(int32_t outputs, std::size_t blocks, bool table) {
        // Prevent geometric vector growth from retaining more than the cap.
        const auto resizeTo = [](auto &buffer, std::size_t size) {
            if (size > buffer.capacity()) buffer.reserve(size);
            buffer.resize(size);
        };
        if (table) {
            resizeTo(outStart, blocks);
        } else {
            resizeTo(idx, outputs);
            resizeTo(phase, outputs);
        }
        if (blocks) {
            resizeTo(seqId, outputs);
            resizeTo(seqStart, blocks);
            resizeTo(seqLen, blocks);
        }
    }
};

// Use call-local storage for large grids so exceptions cannot retain them.
template<typename T>
HostScratch<T> &scratchFor(HostScratch<T> &local, int32_t outputs, std::size_t blocks = 0,
                           bool table = false) {
    thread_local HostScratch<T> reusable;
    auto &scratch = outputs > kMaxRetainedOutputs ? local : reusable;
    scratch.resize(outputs, blocks, table);
    return scratch;
}

template<typename T>
void fillFixedGrid(HostScratch<T> &grid, const FixedClock &clock, int32_t start, int32_t len,
                   int32_t offset, int32_t count) {
    const double lastPhase = std::nextafter(T(1), T(0));
    for (int32_t o = 0; o < count; ++o) {
        int32_t center;
        double phase;
        if (clock.p) {
            const int64_t pos = int64_t(o) * clock.q;
            center = static_cast<int32_t>(pos / clock.p);
            phase = (pos % clock.p) / static_cast<double>(clock.p);
        } else {
            center = std::min(static_cast<int32_t>(o / clock.ratio), len - 1);
            const auto residual = [&](int32_t i) {
                return std::fma(-static_cast<double>(i), clock.ratio, static_cast<double>(o));
            };
            // A rounded quotient can land on the next integer. Test the
            // fused residual at that boundary before changing intervals.
            double rem = residual(center);
            if (rem < 0) {
                rem = residual(--center);
            } else if (rem >= clock.ratio && center + 1 < len && residual(center + 1) >= 0) {
                rem = residual(++center);
            }
            phase = std::clamp(rem / clock.ratio, 0.0, lastPhase);
        }
        grid.idx[offset + o] = start + center;
        grid.phase[offset + o] = static_cast<T>(phase);
    }
}

// The first pass validated all ratios and the total before any grid allocation.
template<bool Varlen, typename T>
void fillGrid(HostScratch<T> &grid, const T *ratios, int32_t start, int32_t len, int32_t seq = 0,
              int32_t offset = 0) {
    // The last representable phase below one, computed outside the hot loop.
    const double lastPhase = std::nextafter(1.0, 0.0);
    NeumaierAcc acc;
    int32_t o = 0;
    for (int32_t i = 0; i < len; ++i) {
        const double r = ratios[start + i];
        const double base = acc.cur;
        const double end = acc.advance(r);
        if (o >= end) continue;

        const double invR = 1.0 / r;
        do {
            const double phase = o <= base ? 0.0 : (o - base) * invR;
            grid.idx[offset + o] = start + i;
            grid.phase[offset + o] = static_cast<T>(std::min(phase, lastPhase));
            if constexpr (Varlen) grid.seqId[offset + o] = seq;
        } while (++o < end);
    }
}

template<typename T> Buffer<T> makeArgBuffer(std::vector<T> &data, Backend backend) {
    const auto extent = static_cast<int32_t>(data.size());
    if (backend == Backend::Cpu) {
        // CPU execution consumes the view synchronously before scratch reuse.
        Buffer<T> view(data.data(), extent);
        view.set_host_dirty();
        return view;
    }
    Buffer<T> owned(extent);
    std::memcpy(owned.data(), data.data(), data.size() * sizeof(T));
    owned.set_host_dirty();
    return owned;
}

void validateIndices(const char *op, const std::vector<std::size_t> &indices, int32_t totalLen) {
    if (indices.empty() || indices.front() != 0 ||
        indices.back() >= static_cast<std::size_t>(totalLen)) {
        invalid(op, "indices must be non-empty, start at 0 and end below x.length()");
    }
    for (std::size_t c = 1; c < indices.size(); ++c) {
        if (indices[c] <= indices[c - 1]) {
            invalid(op, "indices must be strictly increasing");
        }
    }
}

struct Parameters {
    int32_t n, taps, padMode;
};

template<typename T>
Parameters prepare(const char *op, const Buffer<T> &x, std::size_t taps, SincPadding padding,
                   Backend backend) {
    const int32_t n = require1DBuffer(op, x, "x");
    if (backend != Backend::Cpu && !std::is_same_v<T, float>) {
        invalid(op, "GPU supports float only; select CPU for double");
    }
    runtime::require_input(op, backend, *x.raw_buffer());
    return {n, validateTaps(op, taps), validatePadding(op, padding)};
}

using resample::Mode;

#if VDSP_USE_JIT
runtime::JitCache<std::tuple<Mode, bool, int>> cache;
#endif

template<Mode Kind, bool Varlen, typename T>
Buffer<T> run(const Buffer<T> &x, const Parameters &params, int32_t count, HostScratch<T> &grid,
              Backend backend, const FixedClock *clock = nullptr) {
    constexpr const char *op = Varlen ? kVarlenOp : kSingleOp;
#if VDSP_USE_JIT
    const auto fn = cache.get(op, backend, {Kind, Varlen, x.type().bits}, [](const auto &target) {
        return resample::compilePipeline(target, Halide::type_of<T>(), Kind, Varlen);
    });
#else
    const auto fn = [&] {
        if constexpr (Kind == Mode::Table) {
            if constexpr (Varlen)
                return generated::sinc_resample_table_varlen(backend, x.type());
            else
                return generated::sinc_resample_table(backend, x.type());
        } else {
            if constexpr (Varlen)
                return generated::sinc_resample_farrow_varlen(backend, x.type());
            else
                return generated::sinc_resample_farrow(backend, x.type());
        }
    }();
#endif
    Buffer<T> out(count);
    const auto invoke = [&](const Buffer<T> &weights, auto... args) {
        const auto call = [&](auto... metadata) {
            runtime::invoke(op, backend, out, fn, runtime::raw(x), runtime::raw(weights), params.padMode,
                            args..., metadata...);
        };
        if constexpr (Varlen) {
            auto starts = makeArgBuffer(grid.seqStart, backend);
            auto lengths = makeArgBuffer(grid.seqLen, backend);
            auto ids = makeArgBuffer(grid.seqId, backend);
            if constexpr (Kind == Mode::Farrow) {
                call(runtime::raw(starts), runtime::raw(lengths), runtime::raw(ids));
            } else {
                auto offsets = makeArgBuffer(grid.outStart, backend);
                call(runtime::raw(starts), runtime::raw(lengths), runtime::raw(ids),
                     runtime::raw(offsets));
            }
        } else {
            call();
        }
    };
    // Only call-local descriptors can acquire device state during an upload.
    if constexpr (Kind == Mode::Table) {
        auto table = resample::cachedTable<T>(params.taps, clock->p);
        const auto divider = resample::tableDivider(clock->p);
        invoke(table, count, clock->q, divider.magic, divider.shift);
    } else {
        auto farrow = resample::cachedFarrowBuffers<T>(params.taps);
        auto idx = makeArgBuffer(grid.idx, backend);
        auto phase = makeArgBuffer(grid.phase, backend);
        invoke(farrow.coef, runtime::raw(farrow.den), runtime::raw(idx), runtime::raw(phase));
    }
    return out;
}

template<typename T, typename Rate>
std::pair<Buffer<T>, std::vector<std::size_t>>
runPacked(const Buffer<T> &x, const Rate &rate, std::size_t taps, SincPadding padding,
          const std::vector<std::size_t> &indices, Backend backend) {
    constexpr bool fixed = std::is_same_v<Rate, FixedClock>;
    const auto params = prepare(kVarlenOp, x, taps, padding, backend);
    if constexpr (!fixed) {
        if (requireHostRatios(kVarlenOp, rate) != params.n)
            invalid(kVarlenOp, "x and ratios must have the same length");
    }
    validateIndices(kVarlenOp, indices, params.n);
    const auto blocks = indices.size();
    const auto length = [&](std::size_t c) {
        const auto end = c + 1 < blocks ? indices[c + 1] : static_cast<std::size_t>(params.n);
        return static_cast<int32_t>(end - indices[c]);
    };
    std::vector<std::size_t> outIndices(blocks);
    int64_t total = 0;
    for (std::size_t c = 0; c < blocks; ++c) {
        outIndices[c] = static_cast<std::size_t>(total);
        if constexpr (fixed)
            total += rate.count(kVarlenOp, length(c));
        else
            total += outputCount(kVarlenOp, rate.data() + indices[c], length(c));
        if (total > kMaxIndex) invalid(kVarlenOp, "total outputs exceed INT32_MAX");
    }
    const auto count = static_cast<int32_t>(total);
    HostScratch<T> local;
    bool table = false;
    if constexpr (fixed) table = rate.usesTable(params.taps);
    auto &grid = scratchFor(local, count, blocks, table);
    for (std::size_t c = 0; c < blocks; ++c) {
        grid.seqStart[c] = static_cast<int32_t>(indices[c]);
        grid.seqLen[c] = length(c);
        const auto offset = static_cast<int32_t>(outIndices[c]);
        if constexpr (fixed) {
            const auto end = c + 1 < blocks ? static_cast<int32_t>(outIndices[c + 1]) : count;
            if (table)
                grid.outStart[c] = offset;
            else
                fillFixedGrid(grid, rate, grid.seqStart[c], grid.seqLen[c], offset, end - offset);
            std::fill(grid.seqId.begin() + offset, grid.seqId.begin() + end, static_cast<int32_t>(c));
        } else {
            fillGrid<true>(grid, rate.data(), grid.seqStart[c], grid.seqLen[c], static_cast<int32_t>(c),
                           offset);
        }
    }
    if constexpr (fixed) {
        if (table)
            return {run<Mode::Table, true>(x, params, count, grid, backend, &rate), std::move(outIndices)};
    }
    return {run<Mode::Farrow, true>(x, params, count, grid, backend), std::move(outIndices)};
}
}  // namespace

std::size_t sinc_resample_output_length(std::size_t inputLength, double ratio) {
    return FixedClock(kOutLenOp, ratio).count(kOutLenOp, inputLength);
}

std::size_t sinc_resample_input_length(std::size_t outputs, double ratio) {
    return FixedClock(kInLenOp, ratio).prefix(outputs);
}

template<SincSample T>
Buffer<T> sinc_resample(const Buffer<T> &x, double ratio, std::size_t taps, SincPadding padding,
                        Backend backend) {
    const auto params = prepare(kSingleOp, x, taps, padding, backend);
    const FixedClock clock(kSingleOp, ratio);
    const auto count = clock.count(kSingleOp, params.n);
    HostScratch<T> local;
    if (clock.usesTable(params.taps))
        return run<Mode::Table, false>(x, params, count, local, backend, &clock);
    auto &grid = scratchFor(local, count);
    fillFixedGrid(grid, clock, 0, params.n, 0, count);
    return run<Mode::Farrow, false>(x, params, count, grid, backend);
}

template<SincSample T> std::size_t sinc_resample_output_length(const Buffer<T> &ratios) {
    const auto n = requireHostRatios(kOutLenOp, ratios);
    return outputCount(kOutLenOp, ratios.data(), n);
}

template<SincSample T>
std::size_t sinc_resample_input_length(const Buffer<T> &ratios, std::size_t outputs) {
    const auto n = requireHostRatios(kInLenOp, ratios);
    if (outputs == 0 || outputs > kMaxIndex) {
        invalid(kInLenOp, "outputs must be in [1, INT32_MAX]");
    }
    const double needed = static_cast<double>(outputs - 1);
    NeumaierAcc acc;
    std::size_t found = 0;
    // Validate the entire buffer even if the requested prefix is short.
    for (int32_t i = 0; i < n; ++i) {
        const double cur = acc.checkedAdvance(kInLenOp, ratios.data()[i]);
        if (!found && cur > needed) found = i + 1;
    }
    acc.count(kInLenOp);
    if (!found) invalid(kInLenOp, "ratios do not produce enough outputs");
    return found;
}

template<SincSample T>
Buffer<T> sinc_resample(const Buffer<T> &x, const Buffer<T> &ratios, std::size_t taps,
                        SincPadding padding, Backend backend) {
    const auto params = prepare(kSingleOp, x, taps, padding, backend);
    if (requireHostRatios(kSingleOp, ratios) != params.n)
        invalid(kSingleOp, "x and ratios must have the same length");
    const auto count = outputCount(kSingleOp, ratios.data(), params.n);
    HostScratch<T> local;
    auto &grid = scratchFor(local, count);
    fillGrid<false>(grid, ratios.data(), 0, params.n);
    return run<Mode::Farrow, false>(x, params, count, grid, backend);
}

template<SincSample T>
std::pair<Buffer<T>, std::vector<std::size_t>>
sinc_resample_varlen(const Buffer<T> &x, double ratio, std::size_t taps, SincPadding padding,
                     const std::vector<std::size_t> &indices, Backend backend) {
    return runPacked(x, FixedClock(kVarlenOp, ratio), taps, padding, indices, backend);
}

template<SincSample T>
std::pair<Buffer<T>, std::vector<std::size_t>>
sinc_resample_varlen(const Buffer<T> &x, double ratio, std::size_t taps,
                     const std::vector<std::size_t> &indices, Backend backend) {
    return sinc_resample_varlen(x, ratio, taps, ZeroPad, indices, backend);
}

template<SincSample T>
std::pair<Buffer<T>, std::vector<std::size_t>>
sinc_resample_varlen(const Buffer<T> &x, const Buffer<T> &ratios, std::size_t taps, SincPadding padding,
                     const std::vector<std::size_t> &indices, Backend backend) {
    return runPacked(x, ratios, taps, padding, indices, backend);
}

template<SincSample T>
std::pair<Buffer<T>, std::vector<std::size_t>>
sinc_resample_varlen(const Buffer<T> &x, const Buffer<T> &ratios, std::size_t taps,
                     const std::vector<std::size_t> &indices, Backend backend) {
    return sinc_resample_varlen(x, ratios, taps, ZeroPad, indices, backend);
}

template Buffer<float> sinc_resample<float>(const Buffer<float> &, double, std::size_t, SincPadding,
                                            Backend);
template Buffer<double> sinc_resample<double>(const Buffer<double> &, double, std::size_t, SincPadding,
                                              Backend);
template Buffer<float> sinc_resample<float>(const Buffer<float> &, const Buffer<float> &, std::size_t,
                                            SincPadding, Backend);
template Buffer<double> sinc_resample<double>(const Buffer<double> &, const Buffer<double> &,
                                              std::size_t, SincPadding, Backend);
template std::pair<Buffer<float>, std::vector<std::size_t>>
sinc_resample_varlen<float>(const Buffer<float> &, double, std::size_t, SincPadding,
                            const std::vector<std::size_t> &, Backend);
template std::pair<Buffer<double>, std::vector<std::size_t>>
sinc_resample_varlen<double>(const Buffer<double> &, double, std::size_t, SincPadding,
                             const std::vector<std::size_t> &, Backend);
template std::pair<Buffer<float>, std::vector<std::size_t>>
sinc_resample_varlen<float>(const Buffer<float> &, double, std::size_t, const std::vector<std::size_t> &,
                            Backend);
template std::pair<Buffer<double>, std::vector<std::size_t>>
sinc_resample_varlen<double>(const Buffer<double> &, double, std::size_t,
                             const std::vector<std::size_t> &, Backend);
template std::pair<Buffer<float>, std::vector<std::size_t>>
sinc_resample_varlen<float>(const Buffer<float> &, const Buffer<float> &, std::size_t, SincPadding,
                            const std::vector<std::size_t> &, Backend);
template std::pair<Buffer<double>, std::vector<std::size_t>>
sinc_resample_varlen<double>(const Buffer<double> &, const Buffer<double> &, std::size_t, SincPadding,
                             const std::vector<std::size_t> &, Backend);
template std::pair<Buffer<float>, std::vector<std::size_t>>
sinc_resample_varlen<float>(const Buffer<float> &, const Buffer<float> &, std::size_t,
                            const std::vector<std::size_t> &, Backend);
template std::pair<Buffer<double>, std::vector<std::size_t>>
sinc_resample_varlen<double>(const Buffer<double> &, const Buffer<double> &, std::size_t,
                             const std::vector<std::size_t> &, Backend);
template std::size_t sinc_resample_output_length<float>(const Buffer<float> &);
template std::size_t sinc_resample_output_length<double>(const Buffer<double> &);
template std::size_t sinc_resample_input_length<float>(const Buffer<float> &, std::size_t);
template std::size_t sinc_resample_input_length<double>(const Buffer<double> &, std::size_t);

}  // namespace vdsp
