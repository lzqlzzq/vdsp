#pragma once

#include "vdsp/buffer.hpp"

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace vdsp {

namespace detail {

struct ExprTag {};

template<typename T>
struct DagNode;

}  // namespace detail

template<typename T, bool Packed>
class BasicExpr : public detail::ExprTag {
    static_assert(Sample<T>, "vdsp::BasicExpr requires Sample<T> (float or double)");

public:
    using sample_type = T;
    static constexpr bool is_packed = Packed;
    using output_type = std::conditional_t<Packed, PackedBuffer<T>, Buffer<T>>;

    explicit BasicExpr(const output_type &leaf);
    explicit BasicExpr(output_type &&leaf);
    explicit BasicExpr(const output_type &&leaf);
    explicit BasicExpr(std::shared_ptr<const detail::DagNode<T>> node) noexcept
        : node_(std::move(node)) {}

    BasicExpr(const BasicExpr &) = default;
    BasicExpr &operator=(const BasicExpr &) = default;
    BasicExpr(BasicExpr &&) noexcept = default;
    BasicExpr &operator=(BasicExpr &&) noexcept = default;
    ~BasicExpr() = default;

    output_type eval() const;
    output_type eval(Backend backend) const;
    Buffer<T> &eval_into(Buffer<T> &dst) const;
    Buffer<T> &eval_into(Buffer<T> &dst, Backend backend) const;
    PackedBuffer<T> &eval_into(PackedBuffer<T> &dst) const requires Packed;
    PackedBuffer<T> &eval_into(PackedBuffer<T> &dst, Backend backend) const requires Packed;

    const std::shared_ptr<const detail::DagNode<T>> &node() const noexcept { return node_; }

private:
    std::shared_ptr<const detail::DagNode<T>> node_;
};

template<typename E>
concept ExprNode = std::derived_from<std::remove_cvref_t<E>, detail::ExprTag>;

namespace detail {

template<typename X> struct SignalTraits {};
template<Sample T> struct SignalTraits<Buffer<T>> {
    using sample_type = T; static constexpr bool packed = false;
};
template<Sample T> struct SignalTraits<PackedBuffer<T>> {
    using sample_type = T; static constexpr bool packed = true;
};
template<ExprNode E> struct SignalTraits<E> {
    using sample_type = typename E::sample_type;
    static constexpr bool packed = E::is_packed;
};

template<typename C> struct ControlTraits {};
template<Sample T> struct ControlTraits<Buffer<T>> {
    using sample_type = T; static constexpr bool packed = false;
};
template<Sample T> struct ControlTraits<PackedBuffer<T>> {
    using sample_type = T; static constexpr bool packed = true;
};

template<PipeStage S1, PipeStage S2>
struct ComposedStage : StageTag {
    static constexpr bool preserves_length = S1::preserves_length && S2::preserves_length;
    S1 first;
    S2 second;
    template<typename In>
        requires std::invocable<const S1 &, In> &&
                 std::invocable<const S2 &, std::invoke_result_t<const S1 &, In>>
    auto operator()(In &&in) const {
        return second(first(std::forward<In>(in)));
    }
};

}  // namespace detail

template<typename X>
concept SignalInput = requires {
    typename detail::SignalTraits<std::remove_cvref_t<X>>::sample_type;
};
template<typename X>
using signal_sample_t = typename detail::SignalTraits<std::remove_cvref_t<X>>::sample_type;
template<typename X>
inline constexpr bool signal_is_packed_v = detail::SignalTraits<std::remove_cvref_t<X>>::packed;

template<typename C>
concept ControlInput = requires {
    typename detail::ControlTraits<std::remove_cvref_t<C>>::sample_type;
};
template<typename C>
using control_sample_t = typename detail::ControlTraits<std::remove_cvref_t<C>>::sample_type;
template<typename C>
inline constexpr bool control_is_packed_v = detail::ControlTraits<std::remove_cvref_t<C>>::packed;

template<typename In, typename C>
concept CompatibleControl = SignalInput<In> && ControlInput<C> &&
    std::same_as<signal_sample_t<In>, control_sample_t<C>> &&
    (signal_is_packed_v<In> || !control_is_packed_v<C>);

namespace detail {

template<Sample T>
class ControlRef {
public:
    template<ControlInput C>
        requires std::same_as<T, control_sample_t<C>>
    explicit ControlRef(C &&control) {
        if constexpr (std::is_lvalue_reference_v<C>) {
            ref_ = std::addressof(control);
        } else {
            ref_ = std::make_shared<const std::remove_cvref_t<C>>(std::forward<C>(control));
        }
    }

    const BufferStorage *storage() const noexcept {
        if (is_packed()) {
            const auto *p = get<PackedBuffer<T>>();
            return p ? p->buffer().storage() : nullptr;
        }
        const auto *p = get<Buffer<T>>();
        return p ? p->storage() : nullptr;
    }

    const std::vector<std::size_t> *indices() const noexcept {
        const auto *p = get<PackedBuffer<T>>();
        return p ? &p->indices() : nullptr;
    }

    bool is_packed() const noexcept {
        return std::holds_alternative<const PackedBuffer<T> *>(ref_) ||
               std::holds_alternative<std::shared_ptr<const PackedBuffer<T>>>(ref_);
    }

private:
    template<typename B>
    const B *get() const noexcept {
        if (auto p = std::get_if<const B *>(&ref_)) return *p;
        if (auto p = std::get_if<std::shared_ptr<const B>>(&ref_)) return p->get();
        return nullptr;
    }

    std::variant<const Buffer<T> *, const PackedBuffer<T> *,
                 std::shared_ptr<const Buffer<T>>, std::shared_ptr<const PackedBuffer<T>>> ref_;
};

template<SignalInput X>
auto as_expr(X &&x) {
    if constexpr (ExprNode<std::remove_cvref_t<X>>) {
        return std::forward<X>(x);
    } else {
        return BasicExpr<signal_sample_t<X>, signal_is_packed_v<X>>(std::forward<X>(x));
    }
}

template<Sample T, bool Packed>
BasicExpr<T, Packed> make_unary_expr(BasicExpr<T, Packed> in, double alpha, double gamma,
                                    std::uint8_t op);

template<Sample T, bool Packed>
BasicExpr<T, Packed> make_binary_expr(BasicExpr<T, Packed> lhs, BasicExpr<T, Packed> rhs,
                                     double alpha, double beta, double gamma, std::uint8_t op);

struct DagStats {
    std::size_t totalNodes = 0;
    std::size_t leafNodes = 0;
    std::size_t activeAfterFold = 0;
};

template<Sample T, bool Packed>
DagStats inspect_dag(const BasicExpr<T, Packed> &expr);

template<Sample T>
Buffer<T> &assign_single(const Expr<T> &expr, Buffer<T> &dst);
template<Sample T>
PackedBuffer<T> &assign_packed(const PackedExpr<T> &expr, PackedBuffer<T> &dst);

}  // namespace detail

template<SignalInput In, PipeStage Stage>
    requires std::invocable<Stage, In>
auto operator|(In &&in, Stage &&stage) {
    return std::forward<Stage>(stage)(std::forward<In>(in));
}

template<PipeStage S1, PipeStage S2>
auto operator|(S1 &&s1, S2 &&s2) {
    return detail::ComposedStage<std::remove_cvref_t<S1>, std::remove_cvref_t<S2>>{
        {}, std::forward<S1>(s1), std::forward<S2>(s2)};
}

// 1D Arithmetic Overloads (+, -, *, /)
template<SignalInput A>
auto operator+(A &&a) {
    return detail::make_unary_expr(detail::as_expr(std::forward<A>(a)), 1.0, 0.0, 0);
}

template<SignalInput A>
auto operator-(A &&a) {
    return detail::make_unary_expr(detail::as_expr(std::forward<A>(a)), -1.0, 0.0, 0);
}

template<SignalInput A, SignalInput B>
    requires std::same_as<signal_sample_t<A>, signal_sample_t<B>> &&
             (signal_is_packed_v<A> == signal_is_packed_v<B>)
auto operator+(A &&a, B &&b) {
    auto lhs = detail::as_expr(std::forward<A>(a));
    auto rhs = detail::as_expr(std::forward<B>(b));
    return detail::make_binary_expr(std::move(lhs), std::move(rhs), 1.0, 1.0, 0.0, 0);
}

template<SignalInput A, SignalInput B>
    requires std::same_as<signal_sample_t<A>, signal_sample_t<B>> &&
             (signal_is_packed_v<A> == signal_is_packed_v<B>)
auto operator-(A &&a, B &&b) {
    auto lhs = detail::as_expr(std::forward<A>(a));
    auto rhs = detail::as_expr(std::forward<B>(b));
    return detail::make_binary_expr(std::move(lhs), std::move(rhs), 1.0, -1.0, 0.0, 0);
}

template<SignalInput A, SignalInput B>
    requires std::same_as<signal_sample_t<A>, signal_sample_t<B>> &&
             (signal_is_packed_v<A> == signal_is_packed_v<B>)
auto operator*(A &&a, B &&b) {
    auto lhs = detail::as_expr(std::forward<A>(a));
    auto rhs = detail::as_expr(std::forward<B>(b));
    return detail::make_binary_expr(std::move(lhs), std::move(rhs), 1.0, 0.0, 0.0, 1);
}

template<SignalInput A, SignalInput B>
    requires std::same_as<signal_sample_t<A>, signal_sample_t<B>> &&
             (signal_is_packed_v<A> == signal_is_packed_v<B>)
auto operator/(A &&a, B &&b) {
    auto lhs = detail::as_expr(std::forward<A>(a));
    auto rhs = detail::as_expr(std::forward<B>(b));
    return detail::make_binary_expr(std::move(lhs), std::move(rhs), 1.0, 0.0, 0.0, 2);
}

template<SignalInput A, ArithmeticScalar S>
auto operator+(A &&a, S s) {
    return detail::make_unary_expr(detail::as_expr(std::forward<A>(a)), 1.0, static_cast<double>(s), 0);
}

template<ArithmeticScalar S, SignalInput A>
auto operator+(S s, A &&a) {
    return detail::make_unary_expr(detail::as_expr(std::forward<A>(a)), 1.0, static_cast<double>(s), 0);
}

template<SignalInput A, ArithmeticScalar S>
auto operator-(A &&a, S s) {
    return detail::make_unary_expr(detail::as_expr(std::forward<A>(a)), 1.0, -static_cast<double>(s), 0);
}

template<ArithmeticScalar S, SignalInput A>
auto operator-(S s, A &&a) {
    return detail::make_unary_expr(detail::as_expr(std::forward<A>(a)), -1.0, static_cast<double>(s), 0);
}

template<SignalInput A, ArithmeticScalar S>
auto operator*(A &&a, S s) {
    return detail::make_unary_expr(detail::as_expr(std::forward<A>(a)), static_cast<double>(s), 0.0, 0);
}

template<ArithmeticScalar S, SignalInput A>
auto operator*(S s, A &&a) {
    return detail::make_unary_expr(detail::as_expr(std::forward<A>(a)), static_cast<double>(s), 0.0, 0);
}

template<SignalInput A, ArithmeticScalar S>
auto operator/(A &&a, S s) {
    return detail::make_unary_expr(detail::as_expr(std::forward<A>(a)), static_cast<double>(s), 0.0, 2);
}

template<ArithmeticScalar S, SignalInput A>
auto operator/(S s, A &&a) {
    return detail::make_unary_expr(detail::as_expr(std::forward<A>(a)), static_cast<double>(s), 0.0, 1);
}

// Out-of-line Buffer expression & in-place definitions.
template<BufferElement T>
Buffer<T> &Buffer<T>::operator=(const BasicExpr<T, false> &expr) requires Sample<T> {
    return detail::assign_single<T>(expr, *this);
}

template<BufferElement T>
template<PipeStage Stage>
    requires Sample<T> && std::remove_cvref_t<Stage>::preserves_length &&
             std::invocable<Stage, Buffer<T> &>
Buffer<T> &Buffer<T>::operator|=(Stage &&stage) {
    std::forward<Stage>(stage)(*this).eval_into(*this);
    return *this;
}

template<BufferElement T>
template<ArithmeticScalar S>
Buffer<T> &Buffer<T>::operator+=(S s) requires Sample<T> {
    (*this + s).eval_into(*this);
    return *this;
}

template<BufferElement T>
template<ArithmeticScalar S>
Buffer<T> &Buffer<T>::operator-=(S s) requires Sample<T> {
    (*this - s).eval_into(*this);
    return *this;
}

template<BufferElement T>
template<ArithmeticScalar S>
Buffer<T> &Buffer<T>::operator*=(S s) requires Sample<T> {
    (*this * s).eval_into(*this);
    return *this;
}

template<BufferElement T>
template<ArithmeticScalar S>
Buffer<T> &Buffer<T>::operator/=(S s) requires Sample<T> {
    (*this / s).eval_into(*this);
    return *this;
}

template<BufferElement T>
Buffer<T> &Buffer<T>::operator+=(const Buffer &rhs) requires Sample<T> {
    (*this + rhs).eval_into(*this);
    return *this;
}

template<BufferElement T>
Buffer<T> &Buffer<T>::operator-=(const Buffer &rhs) requires Sample<T> {
    (*this - rhs).eval_into(*this);
    return *this;
}

template<BufferElement T>
Buffer<T> &Buffer<T>::operator*=(const Buffer &rhs) requires Sample<T> {
    (*this * rhs).eval_into(*this);
    return *this;
}

template<BufferElement T>
Buffer<T> &Buffer<T>::operator/=(const Buffer &rhs) requires Sample<T> {
    (*this / rhs).eval_into(*this);
    return *this;
}

template<BufferElement T>
Buffer<T> &Buffer<T>::operator+=(const BasicExpr<T, false> &rhs) requires Sample<T> {
    (*this + rhs).eval_into(*this);
    return *this;
}

template<BufferElement T>
Buffer<T> &Buffer<T>::operator-=(const BasicExpr<T, false> &rhs) requires Sample<T> {
    (*this - rhs).eval_into(*this);
    return *this;
}

template<BufferElement T>
Buffer<T> &Buffer<T>::operator*=(const BasicExpr<T, false> &rhs) requires Sample<T> {
    (*this * rhs).eval_into(*this);
    return *this;
}

template<BufferElement T>
Buffer<T> &Buffer<T>::operator/=(const BasicExpr<T, false> &rhs) requires Sample<T> {
    (*this / rhs).eval_into(*this);
    return *this;
}

// Out-of-line PackedBuffer expression & in-place definitions.
template<BufferElement T>
PackedBuffer<T> &PackedBuffer<T>::operator=(const BasicExpr<T, true> &expr) requires Sample<T> {
    return detail::assign_packed<T>(expr, *this);
}

template<BufferElement T>
template<PipeStage Stage>
    requires Sample<T> && std::remove_cvref_t<Stage>::preserves_length &&
             std::invocable<Stage, PackedBuffer<T> &>
PackedBuffer<T> &PackedBuffer<T>::operator|=(Stage &&stage) {
    std::forward<Stage>(stage)(*this).eval_into(*this);
    return *this;
}

template<BufferElement T>
template<ArithmeticScalar S>
PackedBuffer<T> &PackedBuffer<T>::operator+=(S s) requires Sample<T> {
    (*this + s).eval_into(*this);
    return *this;
}

template<BufferElement T>
template<ArithmeticScalar S>
PackedBuffer<T> &PackedBuffer<T>::operator-=(S s) requires Sample<T> {
    (*this - s).eval_into(*this);
    return *this;
}

template<BufferElement T>
template<ArithmeticScalar S>
PackedBuffer<T> &PackedBuffer<T>::operator*=(S s) requires Sample<T> {
    (*this * s).eval_into(*this);
    return *this;
}

template<BufferElement T>
template<ArithmeticScalar S>
PackedBuffer<T> &PackedBuffer<T>::operator/=(S s) requires Sample<T> {
    (*this / s).eval_into(*this);
    return *this;
}

template<BufferElement T>
PackedBuffer<T> &PackedBuffer<T>::operator+=(const PackedBuffer &rhs) requires Sample<T> {
    (*this + rhs).eval_into(*this);
    return *this;
}

template<BufferElement T>
PackedBuffer<T> &PackedBuffer<T>::operator-=(const PackedBuffer &rhs) requires Sample<T> {
    (*this - rhs).eval_into(*this);
    return *this;
}

template<BufferElement T>
PackedBuffer<T> &PackedBuffer<T>::operator*=(const PackedBuffer &rhs) requires Sample<T> {
    (*this * rhs).eval_into(*this);
    return *this;
}

template<BufferElement T>
PackedBuffer<T> &PackedBuffer<T>::operator/=(const PackedBuffer &rhs) requires Sample<T> {
    (*this / rhs).eval_into(*this);
    return *this;
}

template<BufferElement T>
PackedBuffer<T> &PackedBuffer<T>::operator+=(const BasicExpr<T, true> &rhs) requires Sample<T> {
    (*this + rhs).eval_into(*this);
    return *this;
}

template<BufferElement T>
PackedBuffer<T> &PackedBuffer<T>::operator-=(const BasicExpr<T, true> &rhs) requires Sample<T> {
    (*this - rhs).eval_into(*this);
    return *this;
}

template<BufferElement T>
PackedBuffer<T> &PackedBuffer<T>::operator*=(const BasicExpr<T, true> &rhs) requires Sample<T> {
    (*this * rhs).eval_into(*this);
    return *this;
}

template<BufferElement T>
PackedBuffer<T> &PackedBuffer<T>::operator/=(const BasicExpr<T, true> &rhs) requires Sample<T> {
    (*this / rhs).eval_into(*this);
    return *this;
}

}  // namespace vdsp
