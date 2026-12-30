#include "vdsp/iir.hpp"
#include "core/runtime/operator.hpp"
#include "iir_kernels.hpp"
#include "chunk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <utility>
#include <vector>

namespace vdsp::iir {
namespace {
using detail::invalid;
using runtime::host_metadata;
template<typename T> using Array = Halide::Runtime::Buffer<T>;
constexpr int32_t maxExtent = std::numeric_limits<int32_t>::max();
constexpr std::size_t sosRowSize = 6;

struct Matrix {
    double m00, m01, m10, m11;
};

Matrix companion_power(double a1, double a2, int32_t length) {
    // Successive companion powers share a column. Avoid squaring nearly
    // cancelling matrix entries when both poles approach the unit root.
    double prev = 0, current = 1;
    for (int i = 1; i < length; ++i) {
        const double next = std::fma(-a1, current, -a2 * prev);
        prev = current;
        current = next;
    }
    const Matrix m{std::fma(-a1, current, -a2 * prev), current, -a2 * current, -a2 * prev};
    if (!std::isfinite(m.m00) || !std::isfinite(m.m01) || !std::isfinite(m.m10) || !std::isfinite(m.m11))
        invalid("iir", "non-finite companion power");
    return m;
}

struct Section {
    double b0, b1, b2, a1, a2;
    Matrix transition;

    double norm() const { return std::max({std::abs(b0), std::abs(b1), std::abs(b2)}); }
};

// Equalize numerator norms before converting the coefficients to device float.
// Divide first so even a subnormal first-section gain needs no large multiplier.
void balance(std::vector<Section> &sections) {
    if (sections.size() == 1) return;
    double sum = 0;
    for (const auto &s : sections) {
        if (s.norm() == 0) return;
        sum += std::log(s.norm());
    }
    const double mean = std::exp(sum / sections.size());
    for (auto &s : sections) {
        const double norm = s.norm();
        s.b0 = (s.b0 / norm) * mean;
        s.b1 = (s.b1 / norm) * mean;
        s.b2 = (s.b2 / norm) * mean;
    }
}

struct Cascade {
    std::vector<Section> sections;
    double gain = 1;
    std::size_t bZeros = 0, aZeros = 0;

    Cascade(std::span<const double> sos, bool twoPass) {
        if (sos.empty() || sos.size() % sosRowSize)
            invalid("iir", "expected one or more six-value SOS rows");
        sections.reserve(sos.size() / sosRowSize);
        for (; !sos.empty(); sos = sos.subspan(sosRowSize)) {
            for (double v : sos.first(sosRowSize))
                if (!std::isfinite(v)) invalid("iir", "SOS values must be finite");
            const double a0 = sos[3];
            if (a0 == 0) invalid("iir", "a0 must be nonzero");
            Section s{sos[0] / a0, sos[1] / a0, sos[2] / a0, sos[4] / a0, sos[5] / a0, {}};
            if (!std::isfinite(s.norm()) || std::abs(s.a2) > 1 || std::abs(s.a1) > 1 + s.a2)
                invalid("iir", "non-finite or unstable normalized SOS");
            if (twoPass) {
                const double dc = 1 + s.a1 + s.a2;
                if (std::abs(s.a2) >= 1 || std::abs(s.a1) >= 1 + s.a2 || dc == 0)
                    invalid("iir::filtfilt", "each section must be strictly stable");
                gain *= (s.b0 + s.b1 + s.b2) / dc;
                if (!std::isfinite(gain)) invalid("iir::filtfilt", "non-finite DC gain");
                bZeros += sos[2] == 0;
                aZeros += sos[5] == 0;
            }
            sections.push_back(s);
        }
    }
};

int32_t padding_size(Padding mode, std::optional<std::size_t> requested, const Cascade &filter,
                     int32_t size, std::span<const std::size_t> starts) {
    if (mode == Padding::None) {
        if (requested.value_or(0)) invalid("iir::filtfilt", "None requires zero padlen");
        return 0;
    }
    if (mode != Padding::Odd && mode != Padding::Even && mode != Padding::Constant)
        invalid("iir::filtfilt", "unknown padding mode");
    const auto taps = 2 * filter.sections.size() + 1 - std::min(filter.bZeros, filter.aZeros);
    const auto pad = requested.value_or(3 * taps);
    const auto count = std::max<std::size_t>(starts.size(), 1);
    if (pad > (maxExtent - size) / count / 2)
        invalid("iir::filtfilt", "padded length exceeds INT32_MAX");
    if (mode != Padding::Constant) {
        for (std::size_t i = 0; i < count; ++i) {
            const auto lo = i ? starts[i] : 0;
            const auto end = i + 1 < count ? starts[i + 1] : size;
            if (end - lo <= pad) invalid("iir::filtfilt", "sequence length must exceed padlen");
        }
    }
    return static_cast<int32_t>(pad);
}

struct Plan {
    int32_t size, length, chunks;
    int32_t regular = 0;
    Array<uint8_t> reset;
    Array<int32_t> flags;

    Plan(int32_t n, std::span<const std::size_t> starts, int32_t pad, int32_t chunk) {
        size = n + 2 * pad * static_cast<int32_t>(std::max<std::size_t>(1, starts.size()));
        // Reserve two state slots even for a single sample. Discard the extra slot.
        length = std::clamp(size, 2, chunk);
        chunks = 1 + (size - 1) / chunk;
        if (chunks > maxExtent / length) invalid("iir", "chunk grid exceeds INT32_MAX");
        reset = host_metadata<uint8_t>(starts.size() > 1 ? size : 1);
        flags = host_metadata<int32_t>(chunks);
        reset.fill(0);
        flags.fill(0);
        for (std::size_t i = 1; i < starts.size(); ++i) {
            const int32_t start = static_cast<int32_t>(starts[i] + 2 * pad * i);
            reset(start) = 1;
            flags(start / chunk) |= start % chunk == 0 ? resetAtStart : resetInside;
        }
        // Put full chunks without internal resets first. Fill the suffix in reverse order.
        int32_t tail = chunks;
        for (int32_t c = 0; c < chunks; ++c) {
            const bool full = c < size / chunk && !(flags(c) & resetInside);
            flags(full ? regular++ : --tail) |= c << chunkIndexShift;
        }
    }
};

// Share the device allocation across submissions. Otherwise each retained
// copy of a host-only descriptor would upload the same table again.
template<typename U>
void upload_shared(Array<U> &table, Backend backend) {
    if (backend == Backend::Cpu) return;
    runtime::invoke_device("iir", backend, [&](void *context) {
        return table.copy_to_device(device_interface(backend), context);
    });
}

template<typename A>
Array<A> coefficients(std::initializer_list<double> values) {
    auto result = host_metadata<A>(static_cast<int>(values.size()));
    std::copy(values.begin(), values.end(), result.data());
    return result;
}

template<typename A, Sample T>
Array<A> scratch(runtime::CallContext<T> &ctx, const Plan &p) {
    if (!ctx.is_cpu()) return Array<A>(p.size);
    return ctx.template scratch_buffer<A>(p.length, p.chunks);
}

// Reshape a descriptor copy so the next stage can still reuse the original rows.
template<typename A>
Array<A> flat(Array<A> rows, const Plan &p) {
    if (rows.dimensions() == 2) runtime::flatten_rows(rows, p.size);
    return rows;
}

// Alternate two buffers for the whole cascade. An empty source selects the caller's input.
template<typename A, Sample T>
Array<A> cascade(runtime::CallContext<T> &ctx, const Plan &p, const Cascade &filter,
                 Array<A> src, bool final, Array<A> *spare = nullptr) {
    Array<A> dst;
    for (const auto &s : filter.sections) {
        const bool last = final && &s == &filter.sections.back();
        if constexpr (std::same_as<A, T>) {
            if (last) dst = ctx.is_cpu() ? ctx.alloc_2d_output(p.length, p.chunks, p.size)
                                         : ctx.ensure_output(p.size);
        }
        if (!dst.dimensions()) dst = scratch<A>(ctx, p);
        auto coef = coefficients<A>({s.b0, s.b1, s.b2, s.a1, s.a2});
        auto reset = p.reset;
        auto flags = p.flags;
        const auto &m = s.transition;
        if (src.dimensions())
            ctx.enqueue_from(flat(src, p), dst, kernels::iir_sos<A>, reset, coef, flags, p.regular, p.length,
                             m.m00, m.m01, m.m10, m.m11);
        else
            ctx.enqueue(dst, kernels::iir_sos<T>, reset, coef, flags, p.regular, p.length,
                        m.m00, m.m01, m.m10, m.m11);
        if (last) {
            auto &out = ctx.ensure_output(p.size);
            if constexpr (std::same_as<A, T>)
                out = dst;
            else
                std::copy_n(dst.data(), p.size, out.data());
        }
        std::swap(src, dst);
    }
    if (spare) *spare = std::move(dst);
    return flat(src, p);
}

template<typename A, Sample T>
void forward_backward(runtime::CallContext<T> &ctx, const Plan &p, const Cascade &filter,
                      int32_t pad, int32_t mode) {
    const auto starts = ctx.indices();
    const int32_t count = static_cast<int32_t>(std::max<std::size_t>(1, starts.size()));
    auto bounds = host_metadata<int32_t>(2, count);
    auto paddedIds = host_metadata<int32_t>(count > 1 ? p.size : 1);
    auto ids = host_metadata<int32_t>(count > 1 ? ctx.input_size() : 1);
    for (int32_t i = 0; i < count; ++i) {
        const int32_t lo = i ? static_cast<int32_t>(starts[i]) : 0;
        const int32_t end = i + 1 < count ? static_cast<int32_t>(starts[i + 1]) : ctx.input_size();
        bounds(0, i) = lo;
        bounds(1, i) = end - 1;
        std::fill_n(ids.data() + lo, count > 1 ? end - lo : 1, i);
        std::fill_n(paddedIds.data() + lo + 2 * pad * i, count > 1 ? end - lo + 2 * pad : 1, i);
    }

    upload_shared(bounds, ctx.backend());
    upload_shared(paddedIds, ctx.backend());
    auto shifted = scratch<A>(ctx, p);
    auto padOut = flat(shifted, p);
    ctx.enqueue(padOut, kernels::iir_pad<T>, Array<int32_t>(bounds), Array<int32_t>(paddedIds),
                pad, mode, p.size);
    if (!ctx.is_cpu()) shifted = padOut;
    // Preserve the forward endpoints for crop. Turn into the idle cascade buffer.
    Array<A> reversed;
    auto forward = cascade(ctx, p, filter, std::move(shifted), false, &reversed);
    auto turnOut = flat(reversed, p);
    ctx.enqueue_from(forward, turnOut, kernels::iir_turn<T>, Array<int32_t>(bounds), paddedIds,
                     pad, mode, p.size);
    if (!ctx.is_cpu()) reversed = turnOut;
    auto backward = cascade(ctx, p, filter, std::move(reversed), false);
    auto gain = coefficients<A>({filter.gain});
    ctx.enqueue(ctx.ensure_output(ctx.input_size()), kernels::iir_crop<T>, bounds, ids, pad, mode,
                ctx.input_size(), forward, backward, gain);
}

template<Signal S, typename Dst>
decltype(auto) apply_sos(const S &x, Dst dst, std::span<const double> sos, std::optional<Padding> mode,
                         std::optional<std::size_t> requested, std::optional<Backend> backend) {
    // A double output row holds temporary state. Preserve aliased inputs until completion.
    constexpr bool direct = std::same_as<typename S::value_type, float>;
    return runtime::run_same_length<S>("iir", x, dst, backend, direct && !mode, [&](auto &ctx) {
        Cascade filter(sos, mode.has_value());
        const auto pad = mode ? padding_size(*mode, requested, filter, ctx.input_size(), ctx.indices()) : 0;
        Plan plan(ctx.input_size(), ctx.indices(), pad, chunk_size(!ctx.is_cpu(), false));
        for (auto &s : filter.sections) s.transition = companion_power(s.a1, s.a2, plan.length);
        if (!ctx.is_cpu()) {
            balance(filter.sections);
            if (mode || filter.sections.size() > 1) upload_shared(plan.reset, ctx.backend());
        }
        auto run = [&]<typename A>() {
            if (mode)
                forward_backward<A>(ctx, plan, filter, pad, static_cast<int32_t>(*mode));
            else
                cascade<A>(ctx, plan, filter, {}, true);
        };
        if (ctx.is_cpu()) run.template operator()<double>();
        else run.template operator()<float>();
    });
}

enum class First { Pre, De, Block };

template<Signal S, typename Dst>
decltype(auto) apply_first(const S &x, Dst dst, double value, First kind, std::optional<Backend> backend) {
    using T = typename S::value_type;
    if (!std::isfinite(value) || (kind == First::De && std::abs(value) > 1) ||
        (kind == First::Block && (value < 0 || value >= 1)))
        invalid("iir", "invalid first-order coefficient");
    const bool direct = kind != First::Pre && std::same_as<T, float>;
    return runtime::run_same_length<S>("iir", x, dst, backend, direct, [&](auto &ctx) {
        auto run = [&]<typename A>() {
            if (kind == First::Pre) {
                auto reset = host_metadata<uint8_t>(ctx.is_multi_sequence() ? ctx.input_size() : 1);
                reset.fill(0);
                for (auto i : ctx.indices())
                    if (i) reset(static_cast<int32_t>(i)) = 1;
                auto coef = coefficients<A>({value});
                ctx.enqueue(ctx.ensure_output(ctx.input_size()), kernels::iir_pre<T>, reset, coef);
                return;
            }
            Plan p(ctx.input_size(), ctx.indices(), 0, chunk_size(!ctx.is_cpu(), true));
            auto coef = coefficients<A>({1, kind == First::Block ? -1.0 : 0.0, 0, -value});
            auto &out = std::same_as<T, double> ? ctx.alloc_2d_output(p.length, p.chunks, p.size)
                                                : ctx.ensure_output(p.size);
            ctx.enqueue(out, kernels::iir_iir1<T>, p.reset, coef, p.flags, p.regular,
                        p.length, std::pow(value, p.length));
        };
        if (ctx.is_cpu()) run.template operator()<double>();
        else run.template operator()<float>();
    });
}
}  // namespace

template<Signal S>
S sosfilt(const S &x, std::span<const double> sos, std::optional<Backend> backend) {
    return apply_sos(x, nullptr, sos, {}, {}, backend);
}

template<Signal S>
S &sosfilt_(S &x, std::span<const double> sos, std::optional<Backend> backend) {
    return apply_sos(x, &x, sos, {}, {}, backend);
}

template<Signal S>
S filtfilt(const S &x, std::span<const double> sos, Padding padding, std::optional<std::size_t> padlen,
           std::optional<Backend> backend) {
    return apply_sos(x, nullptr, sos, padding, padlen, backend);
}

template<Signal S>
S &filtfilt_(S &x, std::span<const double> sos, Padding padding, std::optional<std::size_t> padlen,
             std::optional<Backend> backend) {
    return apply_sos(x, &x, sos, padding, padlen, backend);
}

template<Signal S>
S preemphasis(const S &x, double value, std::optional<Backend> backend) {
    return apply_first(x, nullptr, value, First::Pre, backend);
}

template<Signal S>
S &preemphasis_(S &x, double value, std::optional<Backend> backend) {
    return apply_first(x, &x, value, First::Pre, backend);
}

template<Signal S>
S deemphasis(const S &x, double value, std::optional<Backend> backend) {
    return apply_first(x, nullptr, value, First::De, backend);
}

template<Signal S>
S &deemphasis_(S &x, double value, std::optional<Backend> backend) {
    return apply_first(x, &x, value, First::De, backend);
}

template<Signal S>
S dc_blocker(const S &x, double value, std::optional<Backend> backend) {
    return apply_first(x, nullptr, value, First::Block, backend);
}

template<Signal S>
S &dc_blocker_(S &x, double value, std::optional<Backend> backend) {
    return apply_first(x, &x, value, First::Block, backend);
}

VDSP_INSTANTIATE_SIGNAL(sosfilt);
VDSP_INSTANTIATE_SIGNAL(sosfilt_);
VDSP_INSTANTIATE_SIGNAL(filtfilt);
VDSP_INSTANTIATE_SIGNAL(filtfilt_);
VDSP_INSTANTIATE_SIGNAL(preemphasis);
VDSP_INSTANTIATE_SIGNAL(preemphasis_);
VDSP_INSTANTIATE_SIGNAL(deemphasis);
VDSP_INSTANTIATE_SIGNAL(deemphasis_);
VDSP_INSTANTIATE_SIGNAL(dc_blocker);
VDSP_INSTANTIATE_SIGNAL(dc_blocker_);

}  // namespace vdsp::iir
