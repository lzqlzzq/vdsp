#pragma once

#include "core/buffer/buffer_storage.hpp"
#include "core/runtime/execution_scope.hpp"
#include "core/utils/validation.hpp"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <new>
#include <optional>
#include <span>
#include <utility>
#include <vector>

// Shared host-side operator execution framework for src/ops/.
// Encapsulates BufferStorage access, residency validation, thread-local CPU scratch
// slots, GPU descriptor retention, output aliasing/cropping, and layout instantiations
// so operator implementations focus strictly on DSP planning and kernel dispatch.
namespace vdsp::runtime {

// Infer or validate the execution backend from the primary input buffer.
template<Sample T>
Backend resolve(const char *op, const Buffer<T> &x, std::optional<Backend> requested) {
    if (!x.storage()) detail::invalid(op, "missing input buffer");
    const auto raw = x.storage()->descriptor();
    detail::require_1d_buffer(op, "input", raw, halide_type_of<T>());
    const auto active = requested ? *requested : buffer_backend(op, raw);
    if (requested) require_input(op, active, raw);
    if (active != Backend::Cpu && std::same_as<T, double>)
        detail::invalid(op, "GPU supports float samples only");
    return active;
}

inline void require_destination(const char *op, Backend backend, const detail::BufferStorage *dst) {
    if (!dst) detail::invalid(op, "missing destination");
    const auto raw = dst->descriptor();
    if (backend == Backend::Cpu) {
        if (!raw.host || raw.device || raw.device_dirty())
            detail::invalid(op, "CPU destination must be host-only");
    } else if (!raw.device || raw.device_interface != device_interface(backend)) {
        detail::invalid(op, "destination must reside on the selected GPU");
    }
}

template<Signal S> decltype(auto) samples(S &x) {
    if constexpr (requires { x.buffer(); })
        return x.buffer();
    else
        return (x);
}

template<Signal S> std::span<const std::size_t> sequence_starts(const S &x) {
    if constexpr (requires { x.indices(); })
        return x.indices();
    else
        return {};
}

template<Sample T>
std::span<const T> require_host_span(const char *op, const char *name, const Buffer<T> &x) {
    if (!x.storage()) detail::invalid(op, std::string("missing ") + name + " buffer");
    const auto raw = x.storage()->descriptor();
    const auto size = detail::require_1d_buffer(op, name, raw, halide_type_of<T>());
    require_host(op, name, raw);
    return {x.data(), static_cast<std::size_t>(size)};
}

// Validated 1D host-resident control buffer (such as cutoff frequencies or per-sample ratios).
template<Sample T> class HostInput {
public:
    explicit HostInput(const Buffer<T> &x) : buffer_(x.storage()->template to_typed<T>()) {}

    const T *data() const noexcept { return buffer_.data(); }
    std::int32_t size() const noexcept { return buffer_.dim(0).extent(); }
    std::span<const T> span() const noexcept { return {data(), static_cast<std::size_t>(size())}; }
    Halide::Runtime::Buffer<T> &buffer() noexcept { return buffer_; }

private:
    Halide::Runtime::Buffer<T> buffer_;
};

// Allocate a host-populated metadata buffer marked host_dirty so GPU backends upload it on first use.
template<typename U, typename... Dims> Halide::Runtime::Buffer<U> host_metadata(Dims... dims) {
    Halide::Runtime::Buffer<U> result(dims...);
    result.set_host_dirty(true);
    return result;
}

// Expose the valid samples of contiguous chunk rows. Keep the original allocation.
template<typename U>
void flatten_rows(Halide::Runtime::Buffer<U> &rows, std::int32_t samples) {
    auto *raw = rows.raw_buffer();
    raw->dimensions = 1;
    raw->dim[0].extent = samples;
}

// Per-invocation operator context managing input validation, metadata lifetime, output binding,
// wave synchronization, and final host/device dirty-state commitment.
template<Sample T> class CallContext {
    using Output = Halide::Runtime::Buffer<T>;

public:
    template<Signal S>
    CallContext(const char *op, const S &x, S *dst, std::optional<Backend> requested,
                bool allowDirectInPlace, const Buffer<T> *alias)
        : op_(op), indices_(sequence_starts(x)), scope_(resolve(op, samples(x), requested)) {
        const auto *source = samples(x).storage();
        inputHalide_ = source->template to_typed<T>();
        if constexpr (std::same_as<S, PackedBuffer<T>>)
            detail::require_indices(op, indices_, input_size());
        if (dst) {
            dst_ = &samples(*dst);
            require_destination(op, backend(), dst_->storage());
            dstIndices_ = sequence_starts(*dst);
            direct_ = (allowDirectInPlace || !detail::buffers_alias(dst_->storage(), source)) &&
                      !(alias && detail::buffers_alias(dst_->storage(), alias->storage()));
        }
    }

    Backend backend() const noexcept { return scope_.backend(); }
    bool is_cpu() const noexcept { return backend() == Backend::Cpu; }
    std::int32_t input_size() const noexcept { return inputHalide_.dim(0).extent(); }
    std::span<const std::size_t> indices() const noexcept { return indices_; }
    bool is_multi_sequence() const noexcept { return indices_.size() > 1; }

    template<Signal C> HostInput<T> require_host_input(const C &param, const char *name) const {
        if constexpr (std::same_as<C, PackedBuffer<T>>) {
            if (!std::ranges::equal(indices_, param.indices()))
                detail::invalid(op_, std::string(name) + " indices must match x");
        }
        const auto &values = samples(param);
        if (require_host_span(op_, name, values).size() != static_cast<std::size_t>(input_size()))
            detail::invalid(op_, std::string(name) + " must have the same length as x");
        return HostInput<T>(values);
    }

    // Return a zero-based host view of a contiguous input sub-range for multi-wave CPU execution.
    Output input_view(std::int32_t start, std::int32_t length) const {
        return Output(inputHalide_.data() + start, length);
    }

    // Each CPU view borrows a separate slot until sync_wave().
    template<typename U> Halide::Runtime::Buffer<U> scratch_buffer(int width, int height = 1) {
        static_assert(alignof(U) <= alignof(std::uint64_t));
        static_assert(std::is_arithmetic_v<U>);
        const auto count = static_cast<std::size_t>(width) * height;
        if (!is_cpu() || count > 4 * 1024 * 1024) return host_metadata<U>(width, height);
        constexpr auto word = sizeof(std::uint64_t);
        const auto words = (count * sizeof(U) + word - 1) / word;
        auto &slot = scratch_slot();
        if (slot.size() < words) std::vector<std::uint64_t>(words).swap(slot);
        auto *data = ::new (slot.data()) U[count];
        return host_metadata<U>(data, width, height);
    }

    // Borrow std::vector storage directly on CPU; allocate an owned host_dirty copy for GPU upload.
    template<typename U> Halide::Runtime::Buffer<U> host_buffer(std::vector<U> &values) const {
        const auto extent = static_cast<int>(values.size());
        if (is_cpu()) return host_metadata<U>(values.data(), extent);
        auto owned = host_metadata<U>(extent);
        std::copy(values.begin(), values.end(), owned.data());
        return owned;
    }

    bool can_alloc_2d_output() const noexcept { return !dst_; }

    // Allocate a 2D chunk-major output buffer that commit() reshapes to 1D flatSize in O(1).
    Output &alloc_2d_output(std::int32_t width, std::int32_t height, std::int32_t flatSize) {
        outHalide_ = Output(width, height);
        flatSize_ = flatSize;
        return outHalide_;
    }

    // Check the planned layout before any kernel can write to a caller's destination.
    std::span<const std::size_t> set_output_indices(std::vector<std::size_t> starts) {
        if (dst_ && !std::ranges::equal(dstIndices_, starts))
            detail::invalid(op_, "destination indices do not match the output clock");
        outputIndices_ = std::move(starts);
        return outputIndices_;
    }

    // Bind directly to dst when non-aliasing (or direct in-place is safe); otherwise allocate a temporary.
    Output &ensure_output(std::int32_t outSize) {
        if (dst_ && dst_->size() != static_cast<std::size_t>(outSize))
            detail::invalid(op_, "destination size does not match the output length");
        if (!outHalide_.dimensions())
            outHalide_ = direct_ ? dst_->storage()->template to_typed<T>() : Output(outSize);
        return outHalide_;
    }

    // Return a 1D sub-range view [start, start + length) of the output for multi-wave execution.
    Output crop_output(std::int32_t start, std::int32_t length) {
        auto &out = ensure_output(input_size());
        if (!is_cpu() && !out.has_device_allocation()) {
            invoke_device(op_, backend(), [&](void *ctx) {
                return out.device_malloc(device_interface(backend()), ctx);
            });
        }
        return Output(detail::crop_varlen_buffer(out, backend(), start, length));
    }

    // Resolve the variant kernel for backend(), retain buffer descriptors on GPU, and submit work.
    template<typename OutBuf, typename Selector, typename... Args>
    void enqueue(OutBuf &out, Selector selector, Args &&...args) {
        enqueue_from(inputHalide_, out, selector, std::forward<Args>(args)...);
    }

    // Chain stages without converting intermediate samples to the public signal type.
    template<typename InBuf, typename OutBuf, typename Selector, typename... Args>
    void enqueue_from(const InBuf &input, OutBuf &out, Selector selector, Args &&...args) {
        auto kernel = selector(backend());
        scope_.enqueue(op_, out, kernel, input, stage(args)...);
    }

    template<typename OutBuf, typename Selector, typename... Args>
    void enqueue_view(OutBuf &out, const Halide::Runtime::Buffer<T> &input, Selector selector,
                      Args &&...args) {
        enqueue_from(input, out, selector, std::forward<Args>(args)...);
    }

    // Drain pending GPU kernels and recycle CPU scratch slots before starting another wave.
    void sync_wave() {
        scope_.sync(op_, outHalide_.raw_buffer());
        scratchSlot_ = 0;
    }

    // A literal nullptr requests a new signal. A typed pointer returns the same object by reference.
    template<Signal S> decltype(auto) commit(auto dst) {
        sync_wave();
        if (flatSize_) flatten_rows(outHalide_, flatSize_);
        outHalide_.set_host_dirty(is_cpu());
        outHalide_.set_device_dirty(!is_cpu());
        if constexpr (std::same_as<decltype(dst), std::nullptr_t>) {
            auto result = detail::BufferStorage::adopt_halide(std::move(outHalide_));
            if constexpr (std::same_as<S, PackedBuffer<T>>)
                return S(std::move(result), std::move(outputIndices_));
            else
                return result;
        } else {
            auto *storage = dst_->storage();
            if (direct_) {
                storage->update_from(outHalide_);
            } else {
                detail::copy_varlen_buffer(op_, backend(), *outHalide_.raw_buffer(), 0,
                                           *storage->halide.raw_buffer(), 0, outHalide_.width());
                storage->mark_written(!is_cpu());
            }
            return *dst;
        }
    }

private:
    template<typename U> halide_buffer_t *stage(Halide::Runtime::Buffer<U> &arg) {
        return scope_.metadata(arg);
    }

    template<typename U>
        requires std::is_arithmetic_v<U>
    U stage(U arg) const noexcept {
        return arg;
    }

    std::vector<std::uint64_t> &scratch_slot() {
        thread_local std::deque<std::vector<std::uint64_t>> pool;
        if (scratchSlot_ == pool.size()) pool.emplace_back();
        return pool[scratchSlot_++];
    }

    std::size_t scratchSlot_ = 0;
    const char *op_;
    std::span<const std::size_t> indices_, dstIndices_;
    Buffer<T> *dst_ = nullptr;
    bool direct_ = false;
    std::int32_t flatSize_ = 0;
    std::vector<std::size_t> outputIndices_;
    Output inputHalide_, outHalide_;
    // Drain pending work before releasing the input and output on exception.
    ExecutionScope scope_;
};

// Execute a length- and layout-preserving operator (allocating when dst is nullptr, in-place otherwise).
template<Signal S, typename Dst, typename Fn>
decltype(auto) run_same_length(const char *op, const S &x, Dst dst, std::optional<Backend> backend,
                               bool allowDirectInPlace, Fn &&fn) {
    CallContext<typename S::value_type> ctx(op, x, static_cast<S *>(dst), backend, allowDirectInPlace,
                                            nullptr);
    if constexpr (std::same_as<Dst, std::nullptr_t> && requires { x.indices(); })
        ctx.set_output_indices(x.indices());
    fn(ctx);
    return ctx.template commit<S>(dst);
}

// Execute a resizing operator whose output length and packed sequence starts depend on rate parameters.
template<Signal S, typename Dst, typename Fn>
decltype(auto) run_resizing(const char *op, const S &x, Dst dst, std::optional<Backend> backend,
                            const Buffer<typename S::value_type> *alias, Fn &&fn) {
    CallContext<typename S::value_type> ctx(op, x, static_cast<S *>(dst), backend, false, alias);
    fn(ctx);
    return ctx.template commit<S>(dst);
}
}  // namespace vdsp::runtime

// Derive each signature from the declaration. Instantiate only compatible layouts.
#define VDSP_INSTANTIATE(F, ...) template decltype(F<__VA_ARGS__>) F<__VA_ARGS__>
#define VDSP_INSTANTIATE_SIGNAL(F)                                                                     \
    VDSP_INSTANTIATE(F, Buffer<float>);                                                                \
    VDSP_INSTANTIATE(F, Buffer<double>);                                                               \
    VDSP_INSTANTIATE(F, PackedBuffer<float>);                                                          \
    VDSP_INSTANTIATE(F, PackedBuffer<double>)
#define VDSP_CONTROL_TYPES(F, T)                                                                       \
    VDSP_INSTANTIATE(F, Buffer<T>, Buffer<T>);                                                         \
    VDSP_INSTANTIATE(F, PackedBuffer<T>, Buffer<T>);                                                   \
    VDSP_INSTANTIATE(F, PackedBuffer<T>, PackedBuffer<T>)
#define VDSP_INSTANTIATE_CONTROL(F)                                                                    \
    VDSP_CONTROL_TYPES(F, float);                                                                      \
    VDSP_CONTROL_TYPES(F, double)
#define VDSP_BAND_TYPES(F, T)                                                                          \
    VDSP_INSTANTIATE(F, Buffer<T>, Buffer<T>, Buffer<T>);                                              \
    VDSP_INSTANTIATE(F, PackedBuffer<T>, Buffer<T>, Buffer<T>);                                        \
    VDSP_INSTANTIATE(F, PackedBuffer<T>, Buffer<T>, PackedBuffer<T>);                                  \
    VDSP_INSTANTIATE(F, PackedBuffer<T>, PackedBuffer<T>, Buffer<T>);                                  \
    VDSP_INSTANTIATE(F, PackedBuffer<T>, PackedBuffer<T>, PackedBuffer<T>)
#define VDSP_INSTANTIATE_BAND(F)                                                                       \
    VDSP_BAND_TYPES(F, float);                                                                         \
    VDSP_BAND_TYPES(F, double)
