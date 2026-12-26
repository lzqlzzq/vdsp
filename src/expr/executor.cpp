#include "buffer/buffer_storage.hpp"
#include "expr/primitive.hpp"
#include "runtime/runtime.hpp"
#include "utils/validation.hpp"

#include <algorithm>
#include <cstring>
#include <functional>
#include <unordered_map>

namespace vdsp::detail {
namespace {

template<Sample T, bool Packed, typename B>
auto make_leaf(B &&leaf) {
    auto node = std::make_shared<DagNode<T>>();
    node->packed = Packed;
    if constexpr (std::is_lvalue_reference_v<B>) {
        if constexpr (Packed) node->borrowedPacked = &leaf;
        else node->borrowedSingle = &leaf;
    } else {
        if constexpr (Packed) node->ownedPacked.emplace(std::forward<B>(leaf));
        else node->ownedSingle.emplace(std::forward<B>(leaf));
    }
    return node;
}

struct LeafKey {
    const BufferStorage *storage;
    const std::vector<std::size_t> *indices;
    bool packed;

    bool operator==(const LeafKey &) const = default;
};

struct LeafHash {
    std::size_t operator()(const LeafKey &key) const noexcept {
        const std::hash<const void *> hash;
        return hash(key.storage) ^ (hash(key.indices) << 1) ^ key.packed;
    }
};

template<Sample T>
LeafKey resolve_leaf(const DagNode<T> &node) {
    if (node.packed) {
        const auto *p = node.ownedPacked ? &*node.ownedPacked : node.borrowedPacked;
        return {p->buffer().storage(), &p->indices(), true};
    }
    const auto *p = node.ownedSingle ? &*node.ownedSingle : node.borrowedSingle;
    return {p->storage(), nullptr, false};
}

template<Sample T>
ClockDomain validate_leaf(LeafKey key, std::optional<Backend> &backend, bool enforceBackend) {
    if (!key.storage) invalid("expr", "cannot evaluate an expression referencing a moved-from buffer");
    const auto raw = key.storage->descriptor();
    ClockDomain domain;
    domain.length = require_1d_buffer("expr", "input", raw, halide_type_of<T>());
    if (enforceBackend) {
        runtime::require_input("expr", *backend, raw);
    } else {
        const auto active = runtime::buffer_backend("expr", raw);
        if (backend && *backend != active) invalid("expr", "mixed backends across signal leaves");
        backend = active;
    }
    if (key.packed) {
        require_indices("expr", *key.indices, domain.length);
        domain.indices = *key.indices;
        domain.packed = true;
    }
    return domain;
}

template<Sample T>
Backend active_backend(std::optional<Backend> backend) {
    if (!backend) invalid("expr", "expression contains no signal leaves");
    if (*backend != Backend::Cpu && !std::is_same_v<T, float>) {
        invalid("expr", "GPU supports float only; select CPU for double");
    }
    return *backend;
}

template<Sample T>
struct Entry {
    const Primitive<T> *primitive = nullptr;
    std::unique_ptr<Primitive<T>> folded;
    std::vector<std::size_t> inputs;
    const BufferStorage *leafStorage = nullptr;
    NodePlan output;
    bool packed = false;
    bool active = false;
    std::size_t lastUse = 0;

    bool is_leaf() const noexcept { return !primitive; }
    ClockDomain domain() const noexcept { return {output.outLen, output.indices(), packed}; }
};

template<Sample T>
struct CompiledPlan {
    std::vector<Entry<T>> nodes;
    Backend backend = Backend::Cpu;

    std::size_t root() const noexcept { return nodes.size() - 1; }
    NodePlan &output() noexcept { return nodes.back().output; }
    const NodePlan &output() const noexcept { return nodes.back().output; }

    void input_domains(const Entry<T> &node, std::vector<ClockDomain> &domains) const {
        domains.clear();
        for (auto i : node.inputs) domains.push_back(nodes[i].domain());
    }
};

template<Sample T>
void fold_and_mark(std::vector<Entry<T>> &nodes) {
    std::vector<PlanNodeView<T>> views(nodes.size());
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        views[i].primitive = nodes[i].primitive;
        views[i].inputs = nodes[i].inputs;
        for (auto input : nodes[i].inputs) ++views[input].useCount;
    }

    std::vector<std::size_t> removed;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        auto &node = nodes[i];
        if (node.is_leaf()) continue;
        auto fold = node.primitive->try_fold(node.inputs, views);
        if (!fold) continue;

        // Add bypass edges first. Drop incoming edges of a child only when
        // the rewrite has removed its final consumer.
        for (auto input : fold->inputs) ++views[input].useCount;
        removed.assign(node.inputs.begin(), node.inputs.end());
        while (!removed.empty()) {
            auto &child = views[removed.back()];
            removed.pop_back();
            if (--child.useCount == 0) {
                removed.insert(removed.end(), child.inputs.begin(), child.inputs.end());
            }
        }
        node.folded = std::move(fold->primitive);
        node.primitive = node.folded.get();
        node.inputs = std::move(fold->inputs);
        views[i].primitive = node.primitive;
        views[i].inputs = node.inputs;
    }

    nodes.back().active = true;
    nodes.back().lastUse = nodes.size();
    for (std::size_t i = nodes.size(); i-- > 0;) {
        if (!nodes[i].active) continue;
        for (auto input : nodes[i].inputs) {
            auto &child = nodes[input];
            if (!child.active) child.lastUse = i;
            child.active = true;
        }
    }
}

template<Sample T, bool Packed>
const DagNode<T> &checked_root(const BasicExpr<T, Packed> &expr, std::optional<Backend> backend) {
    if (!expr.node()) invalid("expr", "cannot evaluate a moved-from expression");
    if (expr.node()->packed != Packed) invalid("expr", "packed mode mismatch");
    if (backend && !backend_enabled(*backend)) invalid("expr", "backend not included in this build");
    return *expr.node();
}

template<Sample T>
CompiledPlan<T> compile_and_validate(const DagNode<T> &root, std::optional<Backend> backend) {
    CompiledPlan<T> plan;
    std::unordered_map<const DagNode<T> *, std::size_t> visited;
    std::unordered_map<LeafKey, std::size_t, LeafHash> leaves;
    struct Visit {
        const DagNode<T> *node;
        std::size_t next;
    };
    std::vector<Visit> stack{{&root, 0}};
    const bool enforceBackend = backend.has_value();
    while (!stack.empty()) {
        auto &[node, next] = stack.back();
        if (next < node->inputs.size()) {
            const auto *child = node->inputs[next++].get();
            if (!child) invalid("expr", "cannot evaluate a moved-from expression");
            if (!visited.contains(child)) stack.push_back({child, 0});
            continue;
        }

        const auto index = plan.nodes.size();
        Entry<T> entry;
        entry.packed = node->packed;
        entry.primitive = node->primitive();
        if (entry.is_leaf()) {
            const auto key = resolve_leaf(*node);
            auto [it, inserted] = leaves.emplace(key, index);
            if (!inserted) {
                visited.emplace(node, it->second);
                stack.pop_back();
                continue;
            }
            entry.leafStorage = key.storage;
            entry.output = preserve_domain(validate_leaf<T>(key, backend, enforceBackend));
        } else {
            entry.inputs.reserve(node->inputs.size());
            for (const auto &input : node->inputs) entry.inputs.push_back(visited.at(input.get()));
        }
        visited.emplace(node, index);
        plan.nodes.push_back(std::move(entry));
        stack.pop_back();
    }
    plan.backend = active_backend<T>(backend);

    fold_and_mark(plan.nodes);
    std::vector<ClockDomain> domains;
    for (auto &node : plan.nodes) {
        if (!node.active || node.is_leaf()) continue;
        plan.input_domains(node, domains);
        node.output = node.primitive->plan(plan.backend, domains);
    }
    return plan;
}

template<Sample T>
struct SingleStagePlan {
    Backend backend;
    const Primitive<T> *primitive;
    std::span<const LeafKey> leaves;
    std::span<const ClockDomain> domains;
    NodePlan result;

    NodePlan &output() noexcept { return result; }
    const NodePlan &output() const noexcept { return result; }
};

template<Sample T>
std::size_t resolve_single_stage(const DagNode<T> &root, LeafKey (&leaves)[2]) {
    if (root.is_leaf()) {
        leaves[0] = resolve_leaf(root);
        return 1;
    }
    const auto count = root.inputs.size();
    if (count != 1 && count != 2) return 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto &input = root.inputs[i];
        if (!input || !input->is_leaf()) return 0;
        leaves[i] = resolve_leaf(*input);
    }
    // The full planner deduplicates shared leaves before it folds x + x.
    return count == 2 && leaves[0] == leaves[1] ? 0 : count;
}

template<Sample T, bool Packed, typename Fn>
auto with_plan(const BasicExpr<T, Packed> &expr, std::optional<Backend> backend, Fn &&run) {
    const auto &root = checked_root(expr, backend);
    LeafKey leaves[2];
    const auto count = resolve_single_stage(root, leaves);
    if (!count) {
        auto plan = compile_and_validate(root, backend);
        return run(plan);
    }
    const auto *prim = root.primitive();
    const bool enforceBackend = backend.has_value();
    ClockDomain domains[2];
    for (std::size_t i = 0; i < count; ++i) {
        domains[i] = validate_leaf<T>(leaves[i], backend, enforceBackend);
    }
    SingleStagePlan<T> plan{active_backend<T>(backend), prim, {leaves, count}, {domains, count}, {}};
    plan.result = prim ? prim->plan(plan.backend, plan.domains) : preserve_domain(domains[0]);
    return run(plan);
}

template<Sample T>
void validate_dst(Backend backend, const Buffer<T> &dst, std::int32_t expectedLen) {
    if (!dst.storage()) invalid("expr", "cannot evaluate into a moved-from buffer");
    const auto raw = dst.storage()->descriptor();
    const auto len = require_1d_buffer("expr", "dst", raw, halide_type_of<T>());
    if (len != expectedLen) invalid("expr", "destination buffer length mismatch");
    if (backend == Backend::Cpu) {
        if (raw.device || raw.device_dirty() || !raw.host) {
            invalid("expr", "CPU destination buffer must be host-resident without device allocation");
        }
    } else {
        if (!raw.device || raw.device_interface != device_interface(backend)) {
            invalid("expr", "GPU destination buffer must already be allocated on the active backend");
        }
    }
}

template<Sample T>
void enqueue_buffer_copy(Backend backend, const Buffer<T> &src, Buffer<T> &dst,
                         ExecutionFrame &frame) {
    if (backend == Backend::Cpu) {
        std::memmove(dst.data(), src.data(), src.size() * sizeof(T));
        dst.storage()->mark_written(false);
        return;
    }
    auto &out = dst.storage()->halide;
    out.set_host_dirty(false);
    frame.copy("expr", out, src.storage()->halide, src.storage()->descriptor());
    dst.storage()->mark_written(true);
}

template<Sample T>
bool can_write_root_directly(const CompiledPlan<T> &plan, const BufferStorage *dst) noexcept {
    const auto &root = plan.nodes.back();
    if (root.is_leaf() || root.primitive->aliases_control(dst)) return false;
    for (const auto &leaf : plan.nodes) {
        if (!leaf.active || !leaf.is_leaf() || leaf.lastUse < plan.root()) continue;
        if (!buffers_alias(leaf.leafStorage, dst)) continue;
        if (leaf.lastUse != plan.root() || leaf.leafStorage != dst || !root.primitive->can_alias_io()) {
            return false;
        }
    }
    return true;
}

template<Sample T>
bool can_write_root_directly(const SingleStagePlan<T> &plan, const BufferStorage *dst) noexcept {
    if (!plan.primitive || plan.primitive->aliases_control(dst)) return false;
    for (auto leaf : plan.leaves) {
        if (buffers_alias(leaf.storage, dst) && (leaf.storage != dst || !plan.primitive->can_alias_io())) {
            return false;
        }
    }
    return true;
}

template<Sample T>
Buffer<T> execute_plan(const SingleStagePlan<T> &plan, Buffer<T> *dst = nullptr) {
    auto temp = BufferStorage::make_empty<T>();
    ExecutionFrame frame(plan.backend);
    auto first = BufferStorage::wrap_borrowed<T>(plan.leaves[0].storage);
    if (!plan.primitive) {
        if (!dst) {
            temp = Buffer<T>(first.size());
            enqueue_buffer_copy(plan.backend, first, temp, frame);
            frame.sync("expr", temp.storage()->halide.raw_buffer());
            return temp;
        }
        if (dst->storage() != first.storage()) {
            if (plan.backend != Backend::Cpu && buffers_alias(first.storage(), dst->storage())) {
                temp = first;
                enqueue_buffer_copy(plan.backend, temp, *dst, frame);
            } else {
                enqueue_buffer_copy(plan.backend, first, *dst, frame);
            }
            frame.sync("expr", dst->storage()->halide.raw_buffer());
        }
        return BufferStorage::make_empty<T>();
    }

    auto second = BufferStorage::wrap_borrowed<T>(
        plan.leaves.size() == 2 ? plan.leaves[1].storage : nullptr);
    const Buffer<T> *inputs[] = {&first, &second};
    const bool direct = dst && can_write_root_directly(plan, dst->storage());
    plan.primitive->dispatch(plan.backend, {inputs, plan.leaves.size()}, plan.domains,
                             plan.result, direct ? *dst : temp, frame);
    if (dst && !direct) enqueue_buffer_copy(plan.backend, temp, *dst, frame);
    frame.sync("expr", (dst ? dst : &temp)->storage()->halide.raw_buffer());
    if (dst) return BufferStorage::make_empty<T>();
    return temp;
}

template<Sample T>
std::optional<std::size_t> stealable_input(const CompiledPlan<T> &plan, std::size_t i) {
    const auto &node = plan.nodes[i];
    if (!node.primitive->can_steal_temp_input()) return std::nullopt;
    for (auto input : node.inputs) {
        const auto &child = plan.nodes[input];
        if (!child.is_leaf() && child.lastUse == i && child.output.outLen == node.output.outLen &&
            std::ranges::count(node.inputs, input) == 1) {
            return input;
        }
    }
    return std::nullopt;
}

template<Sample T>
Buffer<T> execute_plan(const CompiledPlan<T> &plan, Buffer<T> *dst = nullptr) {
    const bool direct = dst && can_write_root_directly(plan, dst->storage());
    // Count requests by extent once. Decrement before retiring inputs so
    // only later requests can keep a dead temporary alive.
    struct Pool {
        std::size_t remaining = 0;
        std::vector<Buffer<T>> available;
    };
    std::unordered_map<std::size_t, Pool> pools;
    for (std::size_t i = 0; i < plan.nodes.size(); ++i) {
        const auto &node = plan.nodes[i];
        if (node.active && !node.is_leaf() && !(i == plan.root() && direct) &&
            !node.primitive->prefers_own_allocation() && !stealable_input(plan, i)) {
            ++pools[static_cast<std::size_t>(node.output.outLen)].remaining;
        }
    }

    // The frame drains before live slots and pooled buffers on error.
    std::vector<Buffer<T>> slots;
    ExecutionFrame frame(plan.backend);
    slots.reserve(plan.nodes.size());
    std::vector<const Buffer<T> *> inputs;
    std::vector<ClockDomain> domains;
    for (std::size_t i = 0; i < plan.nodes.size(); ++i) {
        slots.push_back(BufferStorage::make_empty<T>());
        const auto &node = plan.nodes[i];
        if (!node.active) continue;
        if (node.is_leaf()) {
            slots[i] = BufferStorage::wrap_borrowed<T>(node.leafStorage);
            continue;
        }
        inputs.clear();
        for (auto input : node.inputs) inputs.push_back(&slots[input]);
        plan.input_domains(node, domains);

        // Dispatch into the dying slot itself. Move its ownership only after
        // dispatch so each input pointer remains valid throughout the call.
        auto *out = &slots[i];
        if (i == plan.root() && direct) {
            out = dst;
        } else if (auto input = stealable_input(plan, i)) {
            auto &slot = slots[*input];
            if (slot.size() == static_cast<std::size_t>(node.output.outLen)) out = &slot;
        } else if (!node.primitive->prefers_own_allocation()) {
            auto &pool = pools.at(static_cast<std::size_t>(node.output.outLen));
            --pool.remaining;
            if (!pool.available.empty()) {
                slots[i] = std::move(pool.available.back());
                pool.available.pop_back();
            }
        }

        node.primitive->dispatch(plan.backend, inputs, domains, node.output, *out, frame);
        if (out != dst && out != &slots[i]) slots[i] = std::move(*out);
        for (auto input : node.inputs) {
            const auto &child = plan.nodes[input];
            if (!child.is_leaf() && child.lastUse == i && slots[input].storage()) {
                auto &slot = slots[input];
                auto it = pools.find(slot.size());
                if (it != pools.end() && it->second.available.size() < it->second.remaining) {
                    it->second.available.push_back(std::move(slot));
                } else {
                    if (plan.backend != Backend::Cpu) frame.retain(slot.storage()->halide);
                    slot = BufferStorage::make_empty<T>();
                }
            }
        }
    }

    if (dst && !direct) enqueue_buffer_copy(plan.backend, slots.back(), *dst, frame);
    frame.sync("expr", (dst ? dst : &slots.back())->storage()->halide.raw_buffer());
    if (dst) return BufferStorage::make_empty<T>();
    return std::move(slots.back());
}

template<Sample T, bool Packed>
auto evaluate(const BasicExpr<T, Packed> &expr, std::optional<Backend> backend) {
    return with_plan(expr, backend, [](auto &plan) {
        if constexpr (Packed) plan.output().own_indices();
        auto out = execute_plan(plan);
        if constexpr (Packed) {
            return BufferStorage::make_packed(std::move(out), std::move(plan.output().outIndices));
        } else {
            return out;
        }
    });
}

template<Sample T, bool Packed, typename Dst>
Dst &evaluate_into(const BasicExpr<T, Packed> &expr, Dst &dst, std::optional<Backend> backend) {
    with_plan(expr, backend, [&](const auto &plan) {
        if constexpr (std::same_as<Dst, PackedBuffer<T>>) {
            validate_dst(plan.backend, dst.buffer(), plan.output().outLen);
            if (!std::ranges::equal(dst.indices(), plan.output().indices())) {
                invalid("expr", "destination PackedBuffer indices mismatch");
            }
            execute_plan(plan, &dst.buffer());
        } else {
            validate_dst(plan.backend, dst, plan.output().outLen);
            execute_plan(plan, &dst);
        }
    });
    return dst;
}

template<Sample T>
bool can_reuse_for_assign(const auto &plan, const Buffer<T> &dst) {
    if (!dst.storage() || !dst.storage()->is_uniquely_owned()) return false;
    if (static_cast<std::int32_t>(dst.size()) != plan.output().outLen) return false;
    const auto raw = dst.storage()->descriptor();
    if (plan.backend == Backend::Cpu) {
        if (raw.device || raw.device_dirty() || !raw.host) return false;
    } else {
        if (!raw.device || raw.device_interface != device_interface(plan.backend)) return false;
    }
    return can_write_root_directly(plan, dst.storage());
}

}  // namespace

template<Sample T, bool Packed>
DagStats inspect_dag(const BasicExpr<T, Packed> &expr) {
    const auto plan = compile_and_validate(checked_root(expr, std::nullopt), std::nullopt);
    DagStats stats;
    stats.totalNodes = plan.nodes.size();
    for (const auto &node : plan.nodes) {
        stats.leafNodes += node.is_leaf();
        stats.activeAfterFold += node.active;
    }
    return stats;
}

template<Sample T>
Buffer<T> &assign_single(const Expr<T> &expr, Buffer<T> &dst) {
    with_plan(expr, std::nullopt, [&](const auto &plan) {
        if (can_reuse_for_assign(plan, dst)) execute_plan(plan, &dst);
        else dst = execute_plan(plan);
    });
    return dst;
}

template<Sample T>
PackedBuffer<T> &assign_packed(const PackedExpr<T> &expr, PackedBuffer<T> &dst) {
    with_plan(expr, std::nullopt, [&](auto &plan) {
        if (can_reuse_for_assign(plan, dst.buffer())) {
            const bool replaceIndices = !std::ranges::equal(dst.indices(), plan.output().indices());
            if (replaceIndices) plan.output().own_indices();
            execute_plan(plan, &dst.buffer());
            if (replaceIndices) BufferStorage::set_packed_indices(dst, std::move(plan.output().outIndices));
        } else {
            plan.output().own_indices();
            auto out = execute_plan(plan);
            dst = BufferStorage::make_packed(std::move(out), std::move(plan.output().outIndices));
        }
    });
    return dst;
}

template<typename B>
void apply_scalar(B &dst, double value, std::uint8_t op) {
    switch (op) {
    case 0: (dst + value).eval_into(dst); break;
    case 1: (dst - value).eval_into(dst); break;
    case 2: (dst * value).eval_into(dst); break;
    case 3: (dst / value).eval_into(dst); break;
    default: invalid("expr", "unknown scalar operation");
    }
}

template<Sample T>
void apply_scalar_inplace(Buffer<T> &dst, double value, std::uint8_t op) {
    apply_scalar(dst, value, op);
}

template<Sample T>
void apply_packed_scalar_inplace(PackedBuffer<T> &dst, double value, std::uint8_t op) {
    apply_scalar(dst, value, op);
}

template void apply_scalar_inplace(Buffer<float> &, double, std::uint8_t);
template void apply_scalar_inplace(Buffer<double> &, double, std::uint8_t);
template void apply_packed_scalar_inplace(PackedBuffer<float> &, double, std::uint8_t);
template void apply_packed_scalar_inplace(PackedBuffer<double> &, double, std::uint8_t);

template Buffer<float> &assign_single(const Expr<float> &, Buffer<float> &);
template Buffer<double> &assign_single(const Expr<double> &, Buffer<double> &);
template PackedBuffer<float> &assign_packed(const PackedExpr<float> &, PackedBuffer<float> &);
template PackedBuffer<double> &assign_packed(const PackedExpr<double> &, PackedBuffer<double> &);

}  // namespace vdsp::detail

namespace vdsp {

template<typename T, bool Packed>
BasicExpr<T, Packed>::BasicExpr(const output_type &leaf)
    : node_(detail::make_leaf<T, Packed>(leaf)) {}

template<typename T, bool Packed>
BasicExpr<T, Packed>::BasicExpr(output_type &&leaf)
    : node_(detail::make_leaf<T, Packed>(std::move(leaf))) {}

template<typename T, bool Packed>
BasicExpr<T, Packed>::BasicExpr(const output_type &&leaf)
    : node_(detail::make_leaf<T, Packed>(std::move(leaf))) {}

template<typename T, bool Packed>
auto BasicExpr<T, Packed>::eval() const -> output_type {
    return detail::evaluate(*this, std::nullopt);
}

template<typename T, bool Packed>
auto BasicExpr<T, Packed>::eval(Backend backend) const -> output_type {
    return detail::evaluate(*this, backend);
}

template<typename T, bool Packed>
Buffer<T> &BasicExpr<T, Packed>::eval_into(Buffer<T> &dst) const {
    return detail::evaluate_into(*this, dst, std::nullopt);
}

template<typename T, bool Packed>
Buffer<T> &BasicExpr<T, Packed>::eval_into(Buffer<T> &dst, Backend backend) const {
    return detail::evaluate_into(*this, dst, backend);
}

template<typename T, bool Packed>
PackedBuffer<T> &BasicExpr<T, Packed>::eval_into(PackedBuffer<T> &dst) const requires Packed {
    return detail::evaluate_into(*this, dst, std::nullopt);
}

template<typename T, bool Packed>
PackedBuffer<T> &BasicExpr<T, Packed>::eval_into(PackedBuffer<T> &dst, Backend backend) const requires Packed {
    return detail::evaluate_into(*this, dst, backend);
}

// Copy assignment is already instantiated with the buffer classes in buffer.cpp.
#define VDSP_INSTANTIATE_EXPR(T, Packed, B)                                                    \
    template class BasicExpr<T, Packed>;                                                       \
    template detail::DagStats detail::inspect_dag(const BasicExpr<T, Packed> &);               \
    template B<T> &B<T>::operator=(const BasicExpr<T, Packed> &);                              \
    template B<T> &B<T>::operator+=(const BasicExpr<T, Packed> &);                             \
    template B<T> &B<T>::operator-=(const BasicExpr<T, Packed> &);                             \
    template B<T> &B<T>::operator*=(const BasicExpr<T, Packed> &);                             \
    template B<T> &B<T>::operator/=(const BasicExpr<T, Packed> &);                             \
    template B<T> &B<T>::operator+=(const B<T> &);                                             \
    template B<T> &B<T>::operator-=(const B<T> &);                                             \
    template B<T> &B<T>::operator*=(const B<T> &);                                             \
    template B<T> &B<T>::operator/=(const B<T> &);

VDSP_INSTANTIATE_EXPR(float, false, Buffer)
VDSP_INSTANTIATE_EXPR(double, false, Buffer)
VDSP_INSTANTIATE_EXPR(float, true, PackedBuffer)
VDSP_INSTANTIATE_EXPR(double, true, PackedBuffer)

#undef VDSP_INSTANTIATE_EXPR

}  // namespace vdsp
