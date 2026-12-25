#pragma once

#include "vdsp/buffer.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace vdsp {

namespace detail {

std::uint64_t next_expr_id() noexcept;

struct ExprTag {};

enum class OpKind : std::uint8_t {
    Leaf,
    PointwiseUnary,
    PointwiseBinary,
    Fir,
    Biquad,
    InterpSinc,
};

struct FlatNode {
    std::uint64_t exprId = 0;
    OpKind kind = OpKind::Leaf;
    std::int32_t in0 = -1;
    std::int32_t in1 = -1;
    const BufferStorage *leafStorage = nullptr;
    const std::vector<std::size_t> *leafIndices = nullptr;
    const BufferStorage *ctrl0 = nullptr;
    const std::vector<std::size_t> *ctrl0Indices = nullptr;
    const BufferStorage *ctrl1 = nullptr;
    const std::vector<std::size_t> *ctrl1Indices = nullptr;
    double p0 = 0.0;
    double p1 = 0.0;
    double p2 = 0.0;
    std::size_t s0 = 0;
    std::size_t s1 = 0;
    std::uint8_t e0 = 0;
    std::uint8_t e1 = 0;
    std::uint8_t e2 = 0;
    bool packed = false;
};

struct FlatGraph {
    static constexpr std::size_t kInlineCapacity = 16;

    std::array<FlatNode, kInlineCapacity> inlineNodes{};
    std::vector<FlatNode> overflowNodes;
    std::size_t count = 0;
    std::int32_t root = -1;

    std::size_t size() const noexcept { return count; }

    const FlatNode &at(std::size_t i) const noexcept {
        return i < kInlineCapacity ? inlineNodes[i] : overflowNodes[i - kInlineCapacity];
    }

    FlatNode &at(std::size_t i) noexcept {
        return i < kInlineCapacity ? inlineNodes[i] : overflowNodes[i - kInlineCapacity];
    }

    std::int32_t find_expr(std::uint64_t id) const noexcept {
        if (id == 0) return -1;
        for (std::size_t i = 0; i < count; ++i) {
            if (at(i).exprId == id) return static_cast<std::int32_t>(i);
        }
        return -1;
    }

    std::int32_t find_leaf(const BufferStorage *storage,
                           const std::vector<std::size_t> *indices,
                           bool packed) const noexcept {
        if (!storage) return -1;
        for (std::size_t i = 0; i < count; ++i) {
            const auto &n = at(i);
            if (n.kind == OpKind::Leaf && n.leafStorage == storage &&
                n.leafIndices == indices && n.packed == packed) {
                return static_cast<std::int32_t>(i);
            }
        }
        return -1;
    }

    std::int32_t add_node(const FlatNode &node) {
        const auto idx = static_cast<std::int32_t>(count);
        if (count < kInlineCapacity) {
            inlineNodes[count++] = node;
        } else {
            overflowNodes.push_back(node);
            ++count;
        }
        return idx;
    }
};

template<Sample T>
Buffer<T> eval_single(const FlatGraph &graph, std::optional<Backend> backend);
template<Sample T>
Buffer<T> &eval_single_into(const FlatGraph &graph, Buffer<T> &dst, std::optional<Backend> backend);
template<Sample T>
Buffer<T> &assign_single(const FlatGraph &graph, Buffer<T> &dst);
template<Sample T>
PackedBuffer<T> eval_packed(const FlatGraph &graph, std::optional<Backend> backend);
template<Sample T>
PackedBuffer<T> &eval_packed_into(const FlatGraph &graph, PackedBuffer<T> &dst, std::optional<Backend> backend);
template<Sample T>
Buffer<T> &eval_packed_into_buffer(const FlatGraph &graph, Buffer<T> &dst, std::optional<Backend> backend);
template<Sample T>
PackedBuffer<T> &assign_packed(const FlatGraph &graph, PackedBuffer<T> &dst);

template<typename B>
struct BorrowedRef {
    using value_object = B;
    const B *ptr;
    const B &get() const noexcept { return *ptr; }
};

template<typename B>
struct OwnedRef {
    using value_object = B;
    std::shared_ptr<const B> ptr;
    const B &get() const noexcept { return *ptr; }
};

template<typename X>
auto capture_object(X &&x) {
    using Raw = std::remove_cvref_t<X>;
    if constexpr (std::is_lvalue_reference_v<X>) {
        return BorrowedRef<Raw>{std::addressof(x)};
    } else {
        return OwnedRef<Raw>{std::make_shared<const Raw>(std::move(x))};
    }
}

template<typename Cap>
const BufferStorage *control_storage(const Cap &cap) noexcept {
    using Obj = typename Cap::value_object;
    if constexpr (requires(const Obj &o) { o.buffer(); }) {
        return cap.get().buffer().storage();
    } else {
        return cap.get().storage();
    }
}

template<typename Cap>
const std::vector<std::size_t> *control_indices(const Cap &cap) noexcept {
    using Obj = typename Cap::value_object;
    if constexpr (requires(const Obj &o) { o.indices(); }) {
        return std::addressof(cap.get().indices());
    } else {
        return nullptr;
    }
}

}  // namespace detail

template<typename Derived, Sample T, bool Packed>
class ExprBase : public detail::ExprTag {
public:
    using sample_type = T;
    static constexpr bool is_packed = Packed;
    using output_type = std::conditional_t<Packed, PackedBuffer<T>, Buffer<T>>;

    std::uint64_t id() const noexcept { return id_; }
    const Derived &derived() const noexcept { return static_cast<const Derived &>(*this); }

    // Infer Backend from signal leaves, or explicitly enforce Backend.
    output_type eval() const {
        const auto graph = build_graph();
        if constexpr (Packed) return detail::eval_packed<T>(graph, std::nullopt);
        else return detail::eval_single<T>(graph, std::nullopt);
    }

    output_type eval(Backend backend) const {
        const auto graph = build_graph();
        if constexpr (Packed) return detail::eval_packed<T>(graph, backend);
        else return detail::eval_single<T>(graph, backend);
    }

    // Strict zero-reallocation destination writeback.
    Buffer<T> &eval_into(Buffer<T> &dst) const {
        const auto graph = build_graph();
        if constexpr (Packed) return detail::eval_packed_into_buffer<T>(graph, dst, std::nullopt);
        else return detail::eval_single_into<T>(graph, dst, std::nullopt);
    }

    Buffer<T> &eval_into(Buffer<T> &dst, Backend backend) const {
        const auto graph = build_graph();
        if constexpr (Packed) return detail::eval_packed_into_buffer<T>(graph, dst, backend);
        else return detail::eval_single_into<T>(graph, dst, backend);
    }

    PackedBuffer<T> &eval_into(PackedBuffer<T> &dst) const requires Packed {
        return detail::eval_packed_into<T>(build_graph(), dst, std::nullopt);
    }

    PackedBuffer<T> &eval_into(PackedBuffer<T> &dst, Backend backend) const requires Packed {
        return detail::eval_packed_into<T>(build_graph(), dst, backend);
    }

protected:
    ExprBase() noexcept : id_(detail::next_expr_id()) {}
    ExprBase(const ExprBase &) = default;
    ExprBase(ExprBase &&) noexcept = default;

private:
    template<BufferElement U> friend class Buffer;
    template<BufferElement U> friend class PackedBuffer;

    detail::FlatGraph build_graph() const {
        detail::FlatGraph graph;
        graph.root = derived().lower(graph);
        return graph;
    }

    std::uint64_t id_;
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

template<typename Cap, Sample T, bool Packed>
struct LeafExpr : ExprBase<LeafExpr<Cap, T, Packed>, T, Packed> {
    Cap ref;

    explicit LeafExpr(Cap c) noexcept(std::is_nothrow_move_constructible_v<Cap>)
        : ref(std::move(c)) {}

    std::int32_t lower(FlatGraph &graph) const {
        const BufferStorage *storage = nullptr;
        const std::vector<std::size_t> *indices = nullptr;
        if constexpr (Packed) {
            storage = ref.get().buffer().storage();
            indices = std::addressof(ref.get().indices());
        } else {
            storage = ref.get().storage();
        }
        if (const auto existing = graph.find_leaf(storage, indices, Packed); existing >= 0) {
            return existing;
        }
        FlatNode node;
        node.exprId = this->id();
        node.kind = OpKind::Leaf;
        node.leafStorage = storage;
        node.leafIndices = indices;
        node.packed = Packed;
        return graph.add_node(node);
    }
};

template<typename X>
auto capture_signal(X &&x) {
    using Raw = std::remove_cvref_t<X>;
    if constexpr (ExprNode<Raw>) {
        return std::forward<X>(x);
    } else {
        using T = typename SignalTraits<Raw>::sample_type;
        constexpr bool Packed = SignalTraits<Raw>::packed;
        auto cap = capture_object(std::forward<X>(x));
        return LeafExpr<decltype(cap), T, Packed>(std::move(cap));
    }
}

template<typename InExpr, Sample T, bool Packed>
struct UnaryExpr : ExprBase<UnaryExpr<InExpr, T, Packed>, T, Packed> {
    InExpr input;
    double alpha;
    double gamma;
    std::uint8_t op;

    UnaryExpr(InExpr in, double a, double g, std::uint8_t opCode)
        : input(std::move(in)), alpha(a), gamma(g), op(opCode) {}

    std::int32_t lower(FlatGraph &graph) const {
        if (const auto existing = graph.find_expr(this->id()); existing >= 0) return existing;
        const auto inIdx = input.lower(graph);
        FlatNode node;
        node.exprId = this->id();
        node.kind = OpKind::PointwiseUnary;
        node.in0 = inIdx;
        node.p0 = alpha;
        node.p2 = gamma;
        node.e0 = op;
        node.packed = Packed;
        return graph.add_node(node);
    }
};

template<typename LhsExpr, typename RhsExpr, Sample T, bool Packed>
struct BinaryExpr : ExprBase<BinaryExpr<LhsExpr, RhsExpr, T, Packed>, T, Packed> {
    LhsExpr lhs;
    RhsExpr rhs;
    double alpha;
    double beta;
    double gamma;
    std::uint8_t op;

    BinaryExpr(LhsExpr l, RhsExpr r, double a, double b, double g, std::uint8_t opCode)
        : lhs(std::move(l)), rhs(std::move(r)), alpha(a), beta(b), gamma(g), op(opCode) {}

    std::int32_t lower(FlatGraph &graph) const {
        if (const auto existing = graph.find_expr(this->id()); existing >= 0) return existing;
        const auto lhsIdx = lhs.lower(graph);
        const auto rhsIdx = rhs.lower(graph);
        FlatNode node;
        node.exprId = this->id();
        node.kind = OpKind::PointwiseBinary;
        node.in0 = lhsIdx;
        node.in1 = rhsIdx;
        node.p0 = alpha;
        node.p1 = beta;
        node.p2 = gamma;
        node.e0 = op;
        node.packed = Packed;
        return graph.add_node(node);
    }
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
    auto in = detail::capture_signal(std::forward<A>(a));
    return detail::UnaryExpr<decltype(in), signal_sample_t<A>, signal_is_packed_v<A>>(
        std::move(in), 1.0, 0.0, 0);
}

template<SignalInput A>
auto operator-(A &&a) {
    auto in = detail::capture_signal(std::forward<A>(a));
    return detail::UnaryExpr<decltype(in), signal_sample_t<A>, signal_is_packed_v<A>>(
        std::move(in), -1.0, 0.0, 0);
}

template<SignalInput A, SignalInput B>
    requires std::same_as<signal_sample_t<A>, signal_sample_t<B>> &&
             (signal_is_packed_v<A> == signal_is_packed_v<B>)
auto operator+(A &&a, B &&b) {
    auto lhs = detail::capture_signal(std::forward<A>(a));
    auto rhs = detail::capture_signal(std::forward<B>(b));
    return detail::BinaryExpr<decltype(lhs), decltype(rhs), signal_sample_t<A>, signal_is_packed_v<A>>(
        std::move(lhs), std::move(rhs), 1.0, 1.0, 0.0, 0);
}

template<SignalInput A, SignalInput B>
    requires std::same_as<signal_sample_t<A>, signal_sample_t<B>> &&
             (signal_is_packed_v<A> == signal_is_packed_v<B>)
auto operator-(A &&a, B &&b) {
    auto lhs = detail::capture_signal(std::forward<A>(a));
    auto rhs = detail::capture_signal(std::forward<B>(b));
    return detail::BinaryExpr<decltype(lhs), decltype(rhs), signal_sample_t<A>, signal_is_packed_v<A>>(
        std::move(lhs), std::move(rhs), 1.0, -1.0, 0.0, 0);
}

template<SignalInput A, SignalInput B>
    requires std::same_as<signal_sample_t<A>, signal_sample_t<B>> &&
             (signal_is_packed_v<A> == signal_is_packed_v<B>)
auto operator*(A &&a, B &&b) {
    auto lhs = detail::capture_signal(std::forward<A>(a));
    auto rhs = detail::capture_signal(std::forward<B>(b));
    return detail::BinaryExpr<decltype(lhs), decltype(rhs), signal_sample_t<A>, signal_is_packed_v<A>>(
        std::move(lhs), std::move(rhs), 1.0, 0.0, 0.0, 1);
}

template<SignalInput A, SignalInput B>
    requires std::same_as<signal_sample_t<A>, signal_sample_t<B>> &&
             (signal_is_packed_v<A> == signal_is_packed_v<B>)
auto operator/(A &&a, B &&b) {
    auto lhs = detail::capture_signal(std::forward<A>(a));
    auto rhs = detail::capture_signal(std::forward<B>(b));
    return detail::BinaryExpr<decltype(lhs), decltype(rhs), signal_sample_t<A>, signal_is_packed_v<A>>(
        std::move(lhs), std::move(rhs), 1.0, 0.0, 0.0, 2);
}

template<SignalInput A, ArithmeticScalar S>
auto operator+(A &&a, S s) {
    auto in = detail::capture_signal(std::forward<A>(a));
    return detail::UnaryExpr<decltype(in), signal_sample_t<A>, signal_is_packed_v<A>>(
        std::move(in), 1.0, static_cast<double>(s), 0);
}

template<ArithmeticScalar S, SignalInput A>
auto operator+(S s, A &&a) {
    auto in = detail::capture_signal(std::forward<A>(a));
    return detail::UnaryExpr<decltype(in), signal_sample_t<A>, signal_is_packed_v<A>>(
        std::move(in), 1.0, static_cast<double>(s), 0);
}

template<SignalInput A, ArithmeticScalar S>
auto operator-(A &&a, S s) {
    auto in = detail::capture_signal(std::forward<A>(a));
    return detail::UnaryExpr<decltype(in), signal_sample_t<A>, signal_is_packed_v<A>>(
        std::move(in), 1.0, -static_cast<double>(s), 0);
}

template<ArithmeticScalar S, SignalInput A>
auto operator-(S s, A &&a) {
    auto in = detail::capture_signal(std::forward<A>(a));
    return detail::UnaryExpr<decltype(in), signal_sample_t<A>, signal_is_packed_v<A>>(
        std::move(in), -1.0, static_cast<double>(s), 0);
}

template<SignalInput A, ArithmeticScalar S>
auto operator*(A &&a, S s) {
    auto in = detail::capture_signal(std::forward<A>(a));
    return detail::UnaryExpr<decltype(in), signal_sample_t<A>, signal_is_packed_v<A>>(
        std::move(in), static_cast<double>(s), 0.0, 0);
}

template<ArithmeticScalar S, SignalInput A>
auto operator*(S s, A &&a) {
    auto in = detail::capture_signal(std::forward<A>(a));
    return detail::UnaryExpr<decltype(in), signal_sample_t<A>, signal_is_packed_v<A>>(
        std::move(in), static_cast<double>(s), 0.0, 0);
}

template<SignalInput A, ArithmeticScalar S>
auto operator/(A &&a, S s) {
    auto in = detail::capture_signal(std::forward<A>(a));
    return detail::UnaryExpr<decltype(in), signal_sample_t<A>, signal_is_packed_v<A>>(
        std::move(in), static_cast<double>(s), 0.0, 2);
}

template<ArithmeticScalar S, SignalInput A>
auto operator/(S s, A &&a) {
    auto in = detail::capture_signal(std::forward<A>(a));
    return detail::UnaryExpr<decltype(in), signal_sample_t<A>, signal_is_packed_v<A>>(
        std::move(in), static_cast<double>(s), 0.0, 1);
}

// Out-of-line Buffer expression & in-place definitions.
template<BufferElement T>
template<typename Derived>
Buffer<T> &Buffer<T>::operator=(const ExprBase<Derived, T, false> &expr) requires Sample<T> {
    return detail::assign_single<T>(expr.build_graph(), *this);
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
template<typename Derived>
Buffer<T> &Buffer<T>::operator+=(const ExprBase<Derived, T, false> &rhs) requires Sample<T> {
    (*this + rhs.derived()).eval_into(*this);
    return *this;
}

template<BufferElement T>
template<typename Derived>
Buffer<T> &Buffer<T>::operator-=(const ExprBase<Derived, T, false> &rhs) requires Sample<T> {
    (*this - rhs.derived()).eval_into(*this);
    return *this;
}

template<BufferElement T>
template<typename Derived>
Buffer<T> &Buffer<T>::operator*=(const ExprBase<Derived, T, false> &rhs) requires Sample<T> {
    (*this * rhs.derived()).eval_into(*this);
    return *this;
}

template<BufferElement T>
template<typename Derived>
Buffer<T> &Buffer<T>::operator/=(const ExprBase<Derived, T, false> &rhs) requires Sample<T> {
    (*this / rhs.derived()).eval_into(*this);
    return *this;
}

// Out-of-line PackedBuffer expression & in-place definitions.
template<BufferElement T>
template<typename Derived>
PackedBuffer<T> &PackedBuffer<T>::operator=(const ExprBase<Derived, T, true> &expr) requires Sample<T> {
    return detail::assign_packed<T>(expr.build_graph(), *this);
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
template<typename Derived>
PackedBuffer<T> &PackedBuffer<T>::operator+=(const ExprBase<Derived, T, true> &rhs) requires Sample<T> {
    (*this + rhs.derived()).eval_into(*this);
    return *this;
}

template<BufferElement T>
template<typename Derived>
PackedBuffer<T> &PackedBuffer<T>::operator-=(const ExprBase<Derived, T, true> &rhs) requires Sample<T> {
    (*this - rhs.derived()).eval_into(*this);
    return *this;
}

template<BufferElement T>
template<typename Derived>
PackedBuffer<T> &PackedBuffer<T>::operator*=(const ExprBase<Derived, T, true> &rhs) requires Sample<T> {
    (*this * rhs.derived()).eval_into(*this);
    return *this;
}

template<BufferElement T>
template<typename Derived>
PackedBuffer<T> &PackedBuffer<T>::operator/=(const ExprBase<Derived, T, true> &rhs) requires Sample<T> {
    (*this / rhs.derived()).eval_into(*this);
    return *this;
}

}  // namespace vdsp
