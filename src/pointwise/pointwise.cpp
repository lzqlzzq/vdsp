#if VDSP_USE_JIT
#include "pipeline.hpp"
#include "runtime/jit.hpp"
#endif
#include "op.hpp"
#include "buffer/buffer_storage.hpp"
#include "runtime/runtime.hpp"
#include "utils/validation.hpp"

#include <cmath>
#if !VDSP_USE_JIT
#include "pointwise_kernels.hpp"
#endif

namespace vdsp::detail {
namespace {

template<Sample T>
void execute_pointwise(Backend backend, Buffer<T> &out, const Buffer<T> &in,
                             const PointwiseUnaryParams &params, ExecutionFrame &frame) {
    const auto n = static_cast<std::int32_t>(in.size());
    const bool allocateOut = (out.storage() == nullptr);
    auto inHalide = in.storage()->template to_typed<T>();
    Halide::Runtime::Buffer<T> outHalide =
        allocateOut ? Halide::Runtime::Buffer<T>(n) : out.storage()->template to_typed<T>();
    const T alpha = static_cast<T>(params.alpha);
    const T gamma = static_cast<T>(params.gamma);

#if VDSP_USE_JIT
    static runtime::JitCache<int> cache;
    const auto fn = cache.get("pointwise", backend, 0, [](const Halide::Target &target) {
        return pointwise::compileUnary<T>(target);
    });
    auto runSlice = [&](Halide::Runtime::Buffer<T> &xBuf, Halide::Runtime::Buffer<T> &yBuf) {
        runtime::enqueue("pointwise", backend, yBuf, fn, xBuf, alpha, gamma, params.op);
    };
#else
    const auto fn = generated::pointwise_unary<T>(backend);
    auto runSlice = [&](Halide::Runtime::Buffer<T> &xBuf, Halide::Runtime::Buffer<T> &yBuf) {
        runtime::enqueue("pointwise", backend, yBuf, fn, runtime::raw(xBuf), alpha, gamma,
                         params.op);
    };
#endif

    if (backend == Backend::Cpu && n > 4096 && (n % 4096) != 0) {
        const std::int32_t full = (n / 4096) * 4096;
        const std::int32_t rem = n - full;
        Halide::Runtime::Buffer<T> xFull(inHalide.data(), full);
        Halide::Runtime::Buffer<T> yFull(outHalide.data(), full);
        xFull.set_host_dirty(true);
        runSlice(xFull, yFull);
        Halide::Runtime::Buffer<T> xRem(inHalide.data() + full, rem);
        Halide::Runtime::Buffer<T> yRem(outHalide.data() + full, rem);
        xRem.set_host_dirty(true);
        runSlice(xRem, yRem);
    } else {
        runSlice(inHalide, outHalide);
    }

    if (backend == Backend::Cpu) {
        outHalide.set_device_dirty(false);
        outHalide.set_host_dirty(true);
    } else {
        outHalide.set_host_dirty(false);
        outHalide.set_device_dirty(true);
        frame.record_output(outHalide);
    }
    if (allocateOut) {
        out = BufferStorage::adopt_halide(std::move(outHalide));
    } else {
        out.storage()->update_from(outHalide);
    }
}

template<Sample T>
void execute_pointwise(Backend backend, Buffer<T> &out, const Buffer<T> &a,
                             const Buffer<T> &b, const PointwiseBinaryParams &params,
                             ExecutionFrame &frame) {
    const auto n = static_cast<std::int32_t>(a.size());
    const bool allocateOut = (out.storage() == nullptr);
    auto aHalide = a.storage()->template to_typed<T>();
    auto bHalide = b.storage()->template to_typed<T>();
    Halide::Runtime::Buffer<T> outHalide =
        allocateOut ? Halide::Runtime::Buffer<T>(n) : out.storage()->template to_typed<T>();
    const T alpha = static_cast<T>(params.alpha);
    const T beta = static_cast<T>(params.beta);
    const T gamma = static_cast<T>(params.gamma);

#if VDSP_USE_JIT
    static runtime::JitCache<int> cache;
    const auto fn = cache.get("pointwise", backend, 1, [](const Halide::Target &target) {
        return pointwise::compileBinary<T>(target);
    });
    auto runSlice = [&](Halide::Runtime::Buffer<T> &aBuf, Halide::Runtime::Buffer<T> &bBuf,
                        Halide::Runtime::Buffer<T> &yBuf) {
        runtime::enqueue("pointwise", backend, yBuf, fn, aBuf, bBuf, alpha, beta, gamma, params.op);
    };
#else
    const auto fn = generated::pointwise_binary<T>(backend);
    auto runSlice = [&](Halide::Runtime::Buffer<T> &aBuf, Halide::Runtime::Buffer<T> &bBuf,
                        Halide::Runtime::Buffer<T> &yBuf) {
        runtime::enqueue("pointwise", backend, yBuf, fn, runtime::raw(aBuf), runtime::raw(bBuf),
                         alpha, beta, gamma, params.op);
    };
#endif

    if (backend == Backend::Cpu && n > 4096 && (n % 4096) != 0) {
        const std::int32_t full = (n / 4096) * 4096;
        const std::int32_t rem = n - full;
        Halide::Runtime::Buffer<T> aFull(aHalide.data(), full);
        Halide::Runtime::Buffer<T> bFull(bHalide.data(), full);
        Halide::Runtime::Buffer<T> yFull(outHalide.data(), full);
        aFull.set_host_dirty(true);
        bFull.set_host_dirty(true);
        runSlice(aFull, bFull, yFull);
        Halide::Runtime::Buffer<T> aRem(aHalide.data() + full, rem);
        Halide::Runtime::Buffer<T> bRem(bHalide.data() + full, rem);
        Halide::Runtime::Buffer<T> yRem(outHalide.data() + full, rem);
        aRem.set_host_dirty(true);
        bRem.set_host_dirty(true);
        runSlice(aRem, bRem, yRem);
    } else {
        runSlice(aHalide, bHalide, outHalide);
    }

    if (backend == Backend::Cpu) {
        outHalide.set_device_dirty(false);
        outHalide.set_host_dirty(true);
    } else {
        outHalide.set_host_dirty(false);
        outHalide.set_device_dirty(true);
        frame.record_output(outHalide);
    }
    if (allocateOut) {
        out = BufferStorage::adopt_halide(std::move(outHalide));
    } else {
        out.storage()->update_from(outHalide);
    }
}

static constexpr char kPointwiseTag = 0;

template<Sample T>
bool is_safe_coeff(double c) noexcept {
    return std::isfinite(c) && (c == 0.0 || std::isnormal(static_cast<T>(c)));
}

template<Sample T>
class PointwisePrimitive : public Primitive<T> {
public:
    const void *type_tag() const noexcept final { return &kPointwiseTag; }
    bool can_alias_io() const noexcept final { return true; }
    bool can_steal_temp_input() const noexcept final { return true; }

protected:
    static bool foldable(const PlanNodeView<T> &node) noexcept {
        return node.useCount == 1 && node.primitive && node.primitive->type_tag() == &kPointwiseTag;
    }

    // The same contiguous kernel covers all sequences after domain validation.
    void eval_packed(Backend backend, SignalBuffers<T> inputs, std::span<const ClockDomain>,
                     const NodePlan &plan, Buffer<T> &out, ExecutionFrame &frame) const final {
        this->eval_single(backend, inputs, plan, out, frame);
    }
};

template<Sample T>
class PointwiseUnaryPrimitive final : public PointwisePrimitive<T> {
public:
    explicit PointwiseUnaryPrimitive(PointwiseUnaryParams p) : params(p) {}
    const PointwiseUnaryParams params;

    NodePlan plan(Backend, std::span<const ClockDomain> inputs) const override {
        return preserve_domain(inputs.front());
    }

    std::optional<FoldResult<T>> try_fold(std::span<const std::size_t> inputs,
                                         std::span<const PlanNodeView<T>> nodes) const override;

private:
    void eval_single(Backend backend, SignalBuffers<T> inputs, const NodePlan &,
                     Buffer<T> &out, ExecutionFrame &frame) const override {
        execute_pointwise(backend, out, *inputs[0], params, frame);
    }
};

template<Sample T>
class PointwiseBinaryPrimitive final : public PointwisePrimitive<T> {
public:
    explicit PointwiseBinaryPrimitive(PointwiseBinaryParams p) : params(p) {}
    const PointwiseBinaryParams params;

    NodePlan plan(Backend, std::span<const ClockDomain> inputs) const override {
        if (inputs[0].length != inputs[1].length) {
            invalid("expr", "binary operands must have matching length");
        }
        if (inputs[0].packed && !std::ranges::equal(inputs[0].indices, inputs[1].indices)) {
            invalid("expr", "packed binary operands must have matching sequence indices");
        }
        return preserve_domain(inputs[0]);
    }

    std::optional<FoldResult<T>> try_fold(std::span<const std::size_t> inputs,
                                         std::span<const PlanNodeView<T>> nodes) const override {
        auto p = params;
        std::size_t edges[] = {inputs[0], inputs[1]};
        bool changed = false;
        for (std::size_t side = 0; side < 2; ++side) {
            // Never turn a denominator scale into a reciprocal multiplication.
            if (p.op == 2 && side == 1) break;
            const auto &child = nodes[inputs[side]];
            if (!this->foldable(child) || child.inputs.size() != 1) continue;
            const auto &u = static_cast<const PointwiseUnaryPrimitive<T> *>(child.primitive)->params;
            if (u.op != 0 || (p.op != 0 && u.gamma != 0.0)) continue;

            // Linear combinations have a scale per operand. Products and
            // quotients have a single output scale and no bias.
            auto &scale = (p.op == 0 && side == 1) ? p.beta : p.alpha;
            const double alpha = scale * u.alpha;
            const double gamma = p.op == 0 ? p.gamma + scale * u.gamma : 0.0;
            if (!is_safe_coeff<T>(alpha) || !is_safe_coeff<T>(gamma)) continue;
            scale = alpha;
            p.gamma = gamma;
            edges[side] = child.inputs[0];
            changed = true;
        }
        if (p.op == 0 && edges[0] == edges[1] && is_safe_coeff<T>(p.alpha + p.beta)) {
            PointwiseUnaryParams u{p.alpha + p.beta, p.gamma, 0};
            return FoldResult<T>{std::make_unique<PointwiseUnaryPrimitive<T>>(u), {edges[0]}};
        }
        if (!changed) return std::nullopt;
        return FoldResult<T>{std::make_unique<PointwiseBinaryPrimitive>(p), {edges[0], edges[1]}};
    }

private:
    void eval_single(Backend backend, SignalBuffers<T> inputs, const NodePlan &,
                     Buffer<T> &out, ExecutionFrame &frame) const override {
        execute_pointwise(backend, out, *inputs[0], *inputs[1], params, frame);
    }
};

template<Sample T>
std::optional<FoldResult<T>> PointwiseUnaryPrimitive<T>::try_fold(
    std::span<const std::size_t> inputs, std::span<const PlanNodeView<T>> nodes) const {
    const auto &child = nodes[inputs[0]];
    if (params.op != 0 || !this->foldable(child)) return std::nullopt;
    // The module tag and arity identify the concrete pointwise primitive.
    if (child.inputs.size() == 1) {
        const auto &u = static_cast<const PointwiseUnaryPrimitive *>(child.primitive)->params;
        if (u.op != 0) return std::nullopt;
        PointwiseUnaryParams p{params.alpha * u.alpha, params.alpha * u.gamma + params.gamma, 0};
        if (!is_safe_coeff<T>(p.alpha) || !is_safe_coeff<T>(p.gamma)) return std::nullopt;
        return FoldResult<T>{std::make_unique<PointwiseUnaryPrimitive>(p), {child.inputs[0]}};
    }

    auto p = static_cast<const PointwiseBinaryPrimitive<T> *>(child.primitive)->params;
    if (p.op != 0 && params.gamma != 0.0) return std::nullopt;
    p.alpha *= params.alpha;
    if (p.op == 0) {
        p.beta *= params.alpha;
        p.gamma = params.alpha * p.gamma + params.gamma;
    }
    if (!is_safe_coeff<T>(p.alpha) || !is_safe_coeff<T>(p.beta) || !is_safe_coeff<T>(p.gamma)) {
        return std::nullopt;
    }
    return FoldResult<T>{std::make_unique<PointwiseBinaryPrimitive<T>>(p),
                         {child.inputs[0], child.inputs[1]}};
}

}  // namespace

template<Sample T, bool Packed>
BasicExpr<T, Packed> make_unary_expr(BasicExpr<T, Packed> in, double alpha, double gamma,
                                    std::uint8_t op) {
    return make_prim_node<T, Packed>(PointwiseUnaryPrimitive<T>({alpha, gamma, op}), in);
}

template<Sample T, bool Packed>
BasicExpr<T, Packed> make_binary_expr(BasicExpr<T, Packed> lhs, BasicExpr<T, Packed> rhs,
                                     double alpha, double beta, double gamma, std::uint8_t op) {
    return make_prim_node<T, Packed>(PointwiseBinaryPrimitive<T>({alpha, beta, gamma, op}), lhs, rhs);
}

#define VDSP_INSTANTIATE_POINTWISE(T, P)                                                      \
    template BasicExpr<T, P> make_unary_expr(BasicExpr<T, P>, double, double, std::uint8_t);   \
    template BasicExpr<T, P> make_binary_expr(BasicExpr<T, P>, BasicExpr<T, P>,                \
                                              double, double, double, std::uint8_t);

VDSP_INSTANTIATE_POINTWISE(float, false)
VDSP_INSTANTIATE_POINTWISE(float, true)
VDSP_INSTANTIATE_POINTWISE(double, false)
VDSP_INSTANTIATE_POINTWISE(double, true)

#undef VDSP_INSTANTIATE_POINTWISE

}  // namespace vdsp::detail
