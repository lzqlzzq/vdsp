#include "vdsp/sinc_fixed_rate.hpp"
#include "runtime/runtime.hpp"
#include "table_cache.hpp"
#if VDSP_USE_JIT
#include "runtime/jit.hpp"
#include "pipeline.hpp"
#else
#include "sinc_fixed_rate_kernels.hpp"
#endif

#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace vdsp {
namespace {
using Halide::Runtime::Buffer;

constexpr auto kMaxIndex = std::numeric_limits<int32_t>::max();
constexpr const char *kSingleOp = "sinc_resample_fixed_rate";
constexpr const char *kVarlenOp = "sinc_resample_fixed_rate_varlen";

struct Rate {
    int32_t num, phases, taps;
};

[[noreturn]] void invalid(const char *op, const char *reason) {
    throw std::invalid_argument(std::string("vdsp::") + op + ": " + reason);
}

template<typename T>
Rate prepareRate(const char *op, const Buffer<T> &x, int64_t num, int64_t den,
                 std::size_t halfWidth, Backend backend) {
    if (x.type() != halide_type_of<T>()) {
        invalid(op, "x has an invalid sample type");
    }
    if (x.dimensions() != 1 || (x.raw_buffer()->host == nullptr && x.raw_buffer()->device == 0)) {
        invalid(op, "x must be a defined one-dimensional buffer");
    }
    if (x.dim(0).stride() != 1 || x.dim(0).min() != 0) {
        invalid(op, "x must be contiguous and start at index 0");
    }
    const int32_t n = x.dim(0).extent();
    if (n <= 0) {
        invalid(op, "x must be non-empty");
    }
    if (num <= 0 || den <= 0) {
        invalid(op, "num and den must be positive");
    }
    const int64_t divisor = std::gcd(num, den);
    num /= divisor;
    den /= divisor;
    if (den > detail::sinc_fixed_rate::kMaxPhaseCount) {
        invalid(op, "den is too large for the phase table (max 4096)");
    }
    if (halfWidth == 0) {
        invalid(op, "halfWidth must be positive");
    }
    if (halfWidth > static_cast<std::size_t>((n - 1) / 2)) {
        invalid(op, "the window is longer than x");
    }
    const auto taps = 2 * static_cast<int32_t>(halfWidth) + 1;
    if (den * taps > static_cast<int64_t>(detail::sinc_fixed_rate::kMaxTableValues)) {
        invalid(op, "den * taps is too large for the phase table");
    }
    if (num > kMaxIndex || (den - 1) * num > kMaxIndex) {
        invalid(op, "num and (den-1)*num must fit int32 index arithmetic");
    }
    if (backend != Backend::Cpu && !std::is_same_v<T, float>) {
        invalid(op, "GPU supports float only; select CPU for double");
    }
    return {static_cast<int32_t>(num), static_cast<int32_t>(den), taps};
}

void requireWindow(const char *op, const Rate &rate, int32_t start, int32_t outputs, int32_t n) {
    const int64_t halfWidth = (rate.taps - 1) / 2;
    if (start < halfWidth) {
        invalid(op, "the first window must fit inside x; pad by halfWidth");
    }
    const int64_t last = start + (int64_t{outputs} - 1) * rate.num / rate.phases;
    if (last + halfWidth >= n) {
        invalid(op, "every window must fit inside x; pad by halfWidth");
    }
}

void requireBlockArray(const Buffer<int32_t> &array, const char *name) {
    if (array.type() != halide_type_of<int32_t>() || array.dimensions() != 1 ||
        array.dim(0).stride() != 1 || array.dim(0).min() != 0) {
        invalid(kVarlenOp, "starts and outputs must be contiguous one-dimensional int32 arrays starting at index 0");
    }
    runtime::require_host(kVarlenOp, name, *array.raw_buffer());
}

template<bool Varlen, typename T, typename... Args>
Buffer<T> run(const Buffer<T> &x, const Rate &rate, int32_t outputs, Backend backend, Args... args) {
    constexpr const char *op = Varlen ? kVarlenOp : kSingleOp;
    const auto table = detail::sinc_fixed_rate::cachedTableBuffer<T>(rate.taps, rate.phases);
    Buffer<T> out(outputs);
#if VDSP_USE_JIT
    static runtime::JitCache<int> cache;
    auto fn = cache.get(op, backend, 0, detail::sinc_fixed_rate::compilePipeline<T, Varlen>);
#else
    const auto fn = [&] {
        if constexpr (Varlen) return generated::sinc_fixed_rate_varlen(backend, x.type());
        else return generated::sinc_fixed_rate_single(backend, x.type());
    }();
#endif
    runtime::invoke(op, backend, out, fn, runtime::raw(x), runtime::raw(table), args...);
    return out;
}
}  // namespace

template<SincSample T>
Buffer<T> sinc_resample_fixed_rate(const Buffer<T> &x, int64_t num, int64_t den,
                             int64_t start, std::size_t outputs, std::size_t halfWidth,
                             Backend backend) {
    const auto rate = prepareRate(kSingleOp, x, num, den, halfWidth, backend);
    if (outputs == 0 || outputs > static_cast<std::size_t>(kMaxIndex)) {
        invalid(kSingleOp, "outputs must be in [1, INT32_MAX]");
    }
    if (start < 0 || start > kMaxIndex) {
        invalid(kSingleOp, "start does not fit a non-negative int32");
    }
    const auto count = static_cast<int32_t>(outputs);
    const auto first = static_cast<int32_t>(start);
    requireWindow(kSingleOp, rate, first, count, x.dim(0).extent());
    runtime::require_input(kSingleOp, backend, *x.raw_buffer());
    return run<false>(x, rate, count, backend, rate.num, first, count);
}

template<SincSample T>
Buffer<T> sinc_resample_fixed_rate_varlen(const Buffer<T> &x, int64_t num, int64_t den,
                                    const Buffer<int32_t> &starts, const Buffer<int32_t> &outputs,
                                    std::size_t halfWidth, Backend backend) {
    const auto rate = prepareRate(kVarlenOp, x, num, den, halfWidth, backend);
    requireBlockArray(starts, "starts");
    requireBlockArray(outputs, "outputs");
    const int32_t blocks = starts.dim(0).extent();
    if (blocks <= 0 || outputs.dim(0).extent() != blocks) {
        invalid(kVarlenOp, "starts and outputs must have the same non-zero length");
    }
    const int32_t n = x.dim(0).extent();
    int64_t total = 0;
    for (int32_t c = 0; c < blocks; ++c) {
        const int32_t start = starts(c);
        const int32_t count = outputs(c);
        if (start < 0) {
            invalid(kVarlenOp, "block start must be non-negative");
        }
        if (count < 0) {
            invalid(kVarlenOp, "block outputs must be non-negative");
        }
        if (count == 0) {
            continue;
        }
        requireWindow(kVarlenOp, rate, start, count, n);
        total += count;
        if (total > kMaxIndex) {
            invalid(kVarlenOp, "total outputs do not fit int32");
        }
    }
    runtime::require_input(kVarlenOp, backend, *x.raw_buffer());

    Buffer<int32_t> blockStart(blocks), blockOutStart(blocks), blockId(static_cast<int32_t>(total));
    int32_t begin = 0;
    for (int32_t c = 0; c < blocks; ++c) {
        blockStart(c) = starts(c);
        blockOutStart(c) = begin;
        const int32_t end = begin + outputs(c);
        for (int32_t j = begin; j < end; ++j) {
            blockId(j) = c;
        }
        begin = end;
    }
    return run<true>(x, rate, static_cast<int32_t>(total), backend, runtime::raw(blockStart),
                     runtime::raw(blockOutStart), runtime::raw(blockId), rate.num);
}

template Halide::Runtime::Buffer<float> sinc_resample_fixed_rate<float>(
    const Halide::Runtime::Buffer<float> &, std::int64_t, std::int64_t, std::int64_t,
    std::size_t, std::size_t, Backend);
template Halide::Runtime::Buffer<double> sinc_resample_fixed_rate<double>(
    const Halide::Runtime::Buffer<double> &, std::int64_t, std::int64_t, std::int64_t,
    std::size_t, std::size_t, Backend);

template Halide::Runtime::Buffer<float> sinc_resample_fixed_rate_varlen<float>(
    const Halide::Runtime::Buffer<float> &, std::int64_t, std::int64_t,
    const Halide::Runtime::Buffer<std::int32_t> &,
    const Halide::Runtime::Buffer<std::int32_t> &, std::size_t, Backend);
template Halide::Runtime::Buffer<double> sinc_resample_fixed_rate_varlen<double>(
    const Halide::Runtime::Buffer<double> &, std::int64_t, std::int64_t,
    const Halide::Runtime::Buffer<std::int32_t> &,
    const Halide::Runtime::Buffer<std::int32_t> &, std::size_t, Backend);

}  // namespace vdsp
