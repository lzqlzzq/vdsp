#pragma once

#include "expr/execution_frame.hpp"
#include "vdsp/expr.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace vdsp::detail {

struct ClockDomain {
    std::int32_t length = 0;
    std::span<const std::size_t> indices{};
    bool packed = false;
};

struct NodePlan {
    std::int32_t outLen = 0;
    std::vector<std::size_t> outIndices{};
    std::uint64_t aux = 0;
    std::shared_ptr<const void> opaque{};

    // Leaves and upstream plans outlive dispatch. Copy unchanged indices
    // only when the caller needs to own a new packed result.
    std::span<const std::size_t> borrowedIndices{};

    std::span<const std::size_t> indices() const noexcept {
        return borrowedIndices.empty() ? std::span<const std::size_t>(outIndices) : borrowedIndices;
    }

    void own_indices() {
        if (borrowedIndices.empty()) return;
        outIndices.assign(borrowedIndices.begin(), borrowedIndices.end());
        borrowedIndices = {};
    }
};

inline NodePlan preserve_domain(const ClockDomain &domain) {
    NodePlan plan;
    plan.outLen = domain.length;
    if (domain.packed) plan.borrowedIndices = domain.indices;
    return plan;
}

template<Sample T>
class Primitive;

template<Sample T>
struct PlanNodeView {
    const Primitive<T> *primitive = nullptr;
    std::span<const std::size_t> inputs{};
    std::int32_t useCount = 0;
};

template<Sample T>
struct FoldResult {
    std::unique_ptr<Primitive<T>> primitive;
    std::vector<std::size_t> inputs;
};

template<Sample T>
using SignalBuffers = std::span<const Buffer<T> *const>;

template<Sample T>
class Primitive {
public:
    virtual ~Primitive() = default;
    virtual const void *type_tag() const noexcept { return nullptr; }
    virtual bool can_alias_io() const noexcept { return false; }
    virtual bool can_steal_temp_input() const noexcept { return false; }
    virtual bool prefers_own_allocation() const noexcept { return false; }
    virtual bool aliases_control(const BufferStorage *) const noexcept { return false; }

    virtual std::optional<FoldResult<T>> try_fold(
        std::span<const std::size_t>, std::span<const PlanNodeView<T>>) const {
        return std::nullopt;
    }

    virtual NodePlan plan(Backend backend, std::span<const ClockDomain> inputDomains) const = 0;

    void dispatch(Backend backend, SignalBuffers<T> inputs, std::span<const ClockDomain> inputDomains,
                  const NodePlan &nodePlan, Buffer<T> &out, ExecutionFrame &frame) const {
        if (nodePlan.indices().size() <= 1 &&
            std::ranges::all_of(inputDomains, [](const auto &d) { return d.indices.size() <= 1; })) {
            eval_single(backend, inputs, nodePlan, out, frame);
        } else {
            eval_packed(backend, inputs, inputDomains, nodePlan, out, frame);
        }
    }

protected:
    virtual void eval_single(Backend, SignalBuffers<T>, const NodePlan &, Buffer<T> &,
                             ExecutionFrame &) const = 0;
    virtual void eval_packed(Backend, SignalBuffers<T>, std::span<const ClockDomain>,
                             const NodePlan &, Buffer<T> &, ExecutionFrame &) const = 0;
};

template<typename T>
struct DagNode {
    using Ptr = std::shared_ptr<const DagNode>;
    virtual const Primitive<T> *primitive() const noexcept { return nullptr; }
    bool is_leaf() const noexcept { return primitive() == nullptr; }

    std::vector<Ptr> inputs;
    bool packed = false;
    const Buffer<T> *borrowedSingle = nullptr;
    const PackedBuffer<T> *borrowedPacked = nullptr;
    std::optional<Buffer<T>> ownedSingle;
    std::optional<PackedBuffer<T>> ownedPacked;

    virtual ~DagNode() {
        if (inputs.empty()) return;
        // A child destructor appends its edges to the current drain. Only the
        // last owner can enter that destructor, even if other threads release
        // their references concurrently. Never mutate a live shared child.
        static thread_local std::vector<Ptr> *drain = nullptr;
        if (drain) {
            for (auto &input : inputs) drain->push_back(std::move(input));
            return;
        }
        auto work = std::move(inputs);
        drain = &work;
        while (!work.empty()) {
            auto child = std::move(work.back());
            work.pop_back();
            child.reset();
        }
        drain = nullptr;
    }
};

template<Sample T, typename Prim>
struct PrimDagNode final : DagNode<T> {
    template<typename P>
    explicit PrimDagNode(P &&prim) : op(std::forward<P>(prim)) {}

    const Primitive<T> *primitive() const noexcept override { return &op; }
    Prim op;
};

template<Sample T, bool Packed, typename Prim, typename... Rest>
BasicExpr<T, Packed> make_prim_node(Prim &&prim, const BasicExpr<T, Packed> &first,
                                    const Rest &...rest) {
    auto node = std::make_shared<PrimDagNode<T, std::remove_cvref_t<Prim>>>(std::forward<Prim>(prim));
    node->packed = Packed;
    node->inputs.reserve(1 + sizeof...(rest));
    node->inputs.push_back(first.node());
    (node->inputs.push_back(rest.node()), ...);
    return BasicExpr<T, Packed>(std::move(node));
}

}  // namespace vdsp::detail
