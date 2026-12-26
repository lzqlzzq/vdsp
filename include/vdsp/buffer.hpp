#pragma once

#include "vdsp/backend.hpp"

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace vdsp {

template<typename T>
concept BufferElement = std::same_as<T, float> || std::same_as<T, double> ||
                        std::same_as<T, std::int32_t> || std::same_as<T, std::uint32_t> ||
                        std::same_as<T, std::int64_t> || std::same_as<T, std::uint64_t>;

template<typename T>
concept Sample = std::same_as<T, float> || std::same_as<T, double>;

template<typename S>
concept ArithmeticScalar = std::is_arithmetic_v<std::remove_cv_t<S>> &&
                           !std::same_as<std::remove_cv_t<S>, bool>;

template<typename T, bool Packed>
class BasicExpr;

template<Sample T>
using Expr = BasicExpr<T, false>;

template<Sample T>
using PackedExpr = BasicExpr<T, true>;

template<BufferElement T> class Buffer;
template<BufferElement T> class PackedBuffer;

namespace detail {
template<Sample T>
void apply_scalar_inplace(Buffer<T> &dst, double value, std::uint8_t op);
template<Sample T>
void apply_packed_scalar_inplace(PackedBuffer<T> &dst, double value, std::uint8_t op);

struct StageTag {};
struct BufferStorage;
void release_storage(BufferStorage *p) noexcept;
}  // namespace detail

template<typename S>
concept PipeStage = std::derived_from<std::remove_cvref_t<S>, detail::StageTag>;

// Nonempty, 1D, contiguous, zero-based buffer (size in [1, INT32_MAX]).
template<BufferElement T>
class Buffer {
public:
    using value_type = T;

    explicit Buffer(std::size_t size);
    Buffer(std::size_t size, T fillValue);
    Buffer(std::initializer_list<T> values);
    explicit Buffer(std::span<const T> values);

    // Zero-copy rvalue vector adoption.
    explicit Buffer(std::vector<T> &&values);

    // Copy by default (inplace = false); zero-copy external aligned view when inplace = true.
    Buffer(const T *data, std::size_t size);
    Buffer(T *data, std::size_t size, bool inplace = false);
    Buffer(std::span<T> values, bool inplace);

    // Deep copy on active backend; O(1) move.
    Buffer(const Buffer &other);
    Buffer &operator=(const Buffer &other);
    Buffer(Buffer &&other) noexcept;
    Buffer &operator=(Buffer &&other) noexcept;
    ~Buffer() = default;

    // Value assignment from single-sequence lazy expression (no implicit converting constructor).
    Buffer &operator=(const BasicExpr<T, false> &expr) requires Sample<T>;

    // Explicit in-place pipe chain (compile-time restricted to length-preserving stages; zero reallocation).
    template<PipeStage Stage>
        requires Sample<T> && std::remove_cvref_t<Stage>::preserves_length &&
                 std::invocable<Stage, Buffer &>
    Buffer &operator|=(Stage &&stage);

    // Explicit in-place compound arithmetic (zero reallocation).
    template<ArithmeticScalar S>
    Buffer &operator+=(S s) requires Sample<T> {
        detail::apply_scalar_inplace(*this, static_cast<double>(s), 0);
        return *this;
    }
    template<ArithmeticScalar S>
    Buffer &operator-=(S s) requires Sample<T> {
        detail::apply_scalar_inplace(*this, static_cast<double>(s), 1);
        return *this;
    }
    template<ArithmeticScalar S>
    Buffer &operator*=(S s) requires Sample<T> {
        detail::apply_scalar_inplace(*this, static_cast<double>(s), 2);
        return *this;
    }
    template<ArithmeticScalar S>
    Buffer &operator/=(S s) requires Sample<T> {
        detail::apply_scalar_inplace(*this, static_cast<double>(s), 3);
        return *this;
    }

    Buffer &operator+=(const Buffer &rhs) requires Sample<T>;
    Buffer &operator-=(const Buffer &rhs) requires Sample<T>;
    Buffer &operator*=(const Buffer &rhs) requires Sample<T>;
    Buffer &operator/=(const Buffer &rhs) requires Sample<T>;

    Buffer &operator+=(const BasicExpr<T, false> &rhs) requires Sample<T>;
    Buffer &operator-=(const BasicExpr<T, false> &rhs) requires Sample<T>;
    Buffer &operator*=(const BasicExpr<T, false> &rhs) requires Sample<T>;
    Buffer &operator/=(const BasicExpr<T, false> &rhs) requires Sample<T>;

    std::size_t size() const noexcept { return size_; }
    T *data() noexcept { return data_; }
    const T *data() const noexcept { return data_; }
    std::span<T> span() noexcept { return {data_, size_}; }
    std::span<const T> span() const noexcept { return {data_, size_}; }

    T &operator[](std::size_t i) noexcept { return data_[i]; }
    const T &operator[](std::size_t i) const noexcept { return data_[i]; }
    T &operator()(std::size_t i) noexcept { return data_[i]; }
    const T &operator()(std::size_t i) const noexcept { return data_[i]; }

    T *begin() noexcept { return data_; }
    T *end() noexcept { return data_ + size_; }
    const T *begin() const noexcept { return data_; }
    const T *end() const noexcept { return data_ + size_; }

    void fill(T value);

    Backend backend() const;
    bool has_device_allocation() const noexcept;
    bool host_dirty() const;
    bool device_dirty() const;
    void set_host_dirty(bool dirty = true);

    Buffer &copy_to_device(Backend backend) &;
    Buffer copy_to_device(Backend backend) &&;
    Buffer &copy_to_host() &;
    Buffer copy_to_host() &&;
    void device_free();

    detail::BufferStorage *storage() const noexcept { return storage_.get(); }

private:
    friend struct detail::BufferStorage;
    Buffer(T *data, std::size_t size, detail::BufferStorage *storage) noexcept;
    T *data_ = nullptr;
    std::size_t size_ = 0;
    std::unique_ptr<detail::BufferStorage, void (*)(detail::BufferStorage *)> storage_{
        nullptr, &detail::release_storage};
};

// Packed variable-length 1D batch: contiguous Buffer<T> + strictly increasing
// zero-based sequence starts (indices[0] == 0, indices.back() < size(), no end sentinel).
template<BufferElement T>
class PackedBuffer {
public:
    using value_type = T;

    // Sequence-list packing: copy by default; zero-copy when inplace = true and slices are adjacent.
    explicit PackedBuffer(std::span<const Buffer<T>> sequences, bool inplace = false);
    PackedBuffer(std::initializer_list<Buffer<T>> sequences, bool inplace = false);
    PackedBuffer(std::initializer_list<std::initializer_list<T>> sequences);
    explicit PackedBuffer(std::vector<Buffer<T>> &&sequences, bool inplace = false);

    // Contiguous buffer + indices: copy lvalue, zero-copy move rvalue, or inplace external pointer.
    PackedBuffer(const Buffer<T> &contiguous, std::vector<std::size_t> indices);
    PackedBuffer(const Buffer<T> &contiguous, std::initializer_list<std::size_t> indices);
    PackedBuffer(Buffer<T> &&contiguous, std::vector<std::size_t> indices);
    PackedBuffer(Buffer<T> &&contiguous, std::initializer_list<std::size_t> indices);
    PackedBuffer(const T *contiguousData, std::size_t totalSize, std::vector<std::size_t> indices);
    PackedBuffer(T *contiguousData, std::size_t totalSize, std::vector<std::size_t> indices,
                 bool inplace = false);

    PackedBuffer(const PackedBuffer &) = default;
    PackedBuffer &operator=(const PackedBuffer &) = default;
    PackedBuffer(PackedBuffer &&) noexcept = default;
    PackedBuffer &operator=(PackedBuffer &&other) noexcept {
        if (this == &other) return *this;
        buffer_ = std::move(other.buffer_);
        indices_ = std::move(other.indices_);
        return *this;
    }

    // Value assignment from packed lazy expression.
    PackedBuffer &operator=(const BasicExpr<T, true> &expr) requires Sample<T>;

    // Explicit in-place pipe chain (compile-time restricted to length-preserving stages; zero reallocation).
    template<PipeStage Stage>
        requires Sample<T> && std::remove_cvref_t<Stage>::preserves_length &&
                 std::invocable<Stage, PackedBuffer &>
    PackedBuffer &operator|=(Stage &&stage);

    // Explicit in-place compound arithmetic (zero reallocation; validates matching indices).
    template<ArithmeticScalar S>
    PackedBuffer &operator+=(S s) requires Sample<T> {
        detail::apply_packed_scalar_inplace(*this, static_cast<double>(s), 0);
        return *this;
    }
    template<ArithmeticScalar S>
    PackedBuffer &operator-=(S s) requires Sample<T> {
        detail::apply_packed_scalar_inplace(*this, static_cast<double>(s), 1);
        return *this;
    }
    template<ArithmeticScalar S>
    PackedBuffer &operator*=(S s) requires Sample<T> {
        detail::apply_packed_scalar_inplace(*this, static_cast<double>(s), 2);
        return *this;
    }
    template<ArithmeticScalar S>
    PackedBuffer &operator/=(S s) requires Sample<T> {
        detail::apply_packed_scalar_inplace(*this, static_cast<double>(s), 3);
        return *this;
    }

    PackedBuffer &operator+=(const PackedBuffer &rhs) requires Sample<T>;
    PackedBuffer &operator-=(const PackedBuffer &rhs) requires Sample<T>;
    PackedBuffer &operator*=(const PackedBuffer &rhs) requires Sample<T>;
    PackedBuffer &operator/=(const PackedBuffer &rhs) requires Sample<T>;

    PackedBuffer &operator+=(const BasicExpr<T, true> &rhs) requires Sample<T>;
    PackedBuffer &operator-=(const BasicExpr<T, true> &rhs) requires Sample<T>;
    PackedBuffer &operator*=(const BasicExpr<T, true> &rhs) requires Sample<T>;
    PackedBuffer &operator/=(const BasicExpr<T, true> &rhs) requires Sample<T>;

    // Unpack sequences: copy independent zero-based buffers when inplace = false (default);
    // return zero-copy cropped sub-buffer views sharing storage when inplace = true.
    std::vector<Buffer<T>> unpack(bool inplace = false) const &;
    std::vector<Buffer<T>> unpack(bool inplace = false) &&;

    Buffer<T> &buffer() & noexcept { return buffer_; }
    const Buffer<T> &buffer() const & noexcept { return buffer_; }
    Buffer<T> buffer() && noexcept { return std::move(buffer_); }
    Buffer<T> buffer() const && { return buffer_; }
    const std::vector<std::size_t> &indices() const & noexcept { return indices_; }
    std::vector<std::size_t> indices() && noexcept { return std::move(indices_); }
    std::vector<std::size_t> indices() const && { return indices_; }

    std::size_t size() const noexcept { return buffer_.size(); }
    std::size_t num_sequences() const noexcept { return indices_.size(); }
    std::size_t sequence_length(std::size_t seq) const;

    Backend backend() const { return buffer_.backend(); }
    PackedBuffer &copy_to_device(Backend backend) & { buffer_.copy_to_device(backend); return *this; }
    PackedBuffer copy_to_device(Backend backend) && {
        buffer_.copy_to_device(backend);
        return std::move(*this);
    }
    PackedBuffer copy_to_host() && {
        buffer_.copy_to_host();
        return std::move(*this);
    }
    PackedBuffer &copy_to_host() & { buffer_.copy_to_host(); return *this; }

    template<std::size_t I>
        requires (I < 2)
    decltype(auto) get() & noexcept {
        if constexpr (I == 0) return (buffer_);
        else return std::as_const(indices_);
    }
    template<std::size_t I>
        requires (I < 2)
    decltype(auto) get() const & noexcept {
        if constexpr (I == 0) return (buffer_);
        else return (indices_);
    }
    template<std::size_t I>
        requires (I < 2)
    decltype(auto) get() && noexcept {
        if constexpr (I == 0) return std::move(buffer_);
        else return std::move(indices_);
    }
    template<std::size_t I>
        requires (I < 2)
    auto get() const && {
        if constexpr (I == 0) return buffer_;
        else return indices_;
    }

private:
    friend struct detail::BufferStorage;
    Buffer<T> buffer_;
    std::vector<std::size_t> indices_;
};

}  // namespace vdsp

namespace std {
template<vdsp::BufferElement T>
struct tuple_size<vdsp::PackedBuffer<T>> : std::integral_constant<std::size_t, 2> {};
template<vdsp::BufferElement T>
struct tuple_element<0, vdsp::PackedBuffer<T>> { using type = vdsp::Buffer<T>; };
template<vdsp::BufferElement T>
struct tuple_element<1, vdsp::PackedBuffer<T>> { using type = const std::vector<std::size_t>; };
}  // namespace std
