#include "biquad/op.hpp"
#include "buffer/buffer_storage.hpp"
#include "expr/execution_frame.hpp"
#include "fir/op.hpp"
#include "interp/op.hpp"
#include "pointwise/op.hpp"
#include "runtime/runtime.hpp"
#include "utils/validation.hpp"
#include "vdsp/expr.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vdsp::detail {

std::uint64_t next_expr_id() noexcept {
    static std::atomic<std::uint64_t> counter{1};
    return counter.fetch_add(1, std::memory_order_relaxed);
}

namespace {

// Stack-inline vector for the small-graph fast path (n <= kInlineCapacity).
// Avoids per-eval heap churn for single-sequence expressions while keeping
// full generality for larger graphs via an overflow vector.
template<typename T, std::size_t N = FlatGraph::kInlineCapacity>
class SmallVec {
public:
    void resize(std::size_t n) {
        size_ = n;
        for (std::size_t i = 0; i < n && i < N; ++i) inline_[i] = T{};
        if (n > N) overflow_.resize(n - N);
        else overflow_.clear();
    }
    void assign(std::size_t n, const T &v) {
        size_ = n;
        for (std::size_t i = 0; i < n && i < N; ++i) inline_[i] = v;
        if (n > N) overflow_.assign(n - N, v);
        else overflow_.clear();
    }
    std::size_t size() const noexcept { return size_; }

    T &operator[](std::size_t i) noexcept { return i < N ? inline_[i] : overflow_[i - N]; }
    const T &operator[](std::size_t i) const noexcept {
        return i < N ? inline_[i] : overflow_[i - N];
    }

private:
    std::array<T, N> inline_{};
    std::vector<T> overflow_;
    std::size_t size_ = 0;
};

template<Sample T, std::size_t N, std::size_t... Is>
std::array<Buffer<T>, N> make_empty_buffer_array(std::index_sequence<Is...>) noexcept {
    return {((void)Is, BufferStorage::make_empty<T>())...};
}

// Stack-inline move-only buffer container for execute_plan slots and freePool
// (n <= kInlineCapacity), overflowing seamlessly to std::vector for larger graphs.
template<Sample T, std::size_t N = FlatGraph::kInlineCapacity>
class SmallBufferVec {
public:
    SmallBufferVec() noexcept
        : inline_(make_empty_buffer_array<T, N>(std::make_index_sequence<N>{})) {}

    void resize(std::size_t n) {
        for (std::size_t i = n; i < size_ && i < N; ++i) {
            inline_[i] = BufferStorage::make_empty<T>();
        }
        size_ = n;
        if (n > N) {
            const std::size_t target = n - N;
            if (overflow_.size() < target) {
                overflow_.reserve(target);
                while (overflow_.size() < target) {
                    overflow_.push_back(BufferStorage::make_empty<T>());
                }
            } else {
                overflow_.erase(overflow_.begin() + static_cast<std::ptrdiff_t>(target),
                                overflow_.end());
            }
        } else {
            overflow_.clear();
        }
    }

    void push_back(Buffer<T> &&buf) {
        if (size_ < N) {
            inline_[size_++] = std::move(buf);
        } else {
            overflow_.push_back(std::move(buf));
            ++size_;
        }
    }

    Buffer<T> take_swap_pop(std::size_t idx) noexcept {
        Buffer<T> out = std::move((*this)[idx]);
        --size_;
        if (idx < size_) {
            (*this)[idx] = std::move((*this)[size_]);
        }
        if (size_ >= N) {
            overflow_.pop_back();
        } else {
            inline_[size_] = BufferStorage::make_empty<T>();
        }
        return out;
    }

    std::size_t size() const noexcept { return size_; }

    Buffer<T> &operator[](std::size_t i) noexcept { return i < N ? inline_[i] : overflow_[i - N]; }
    const Buffer<T> &operator[](std::size_t i) const noexcept {
        return i < N ? inline_[i] : overflow_[i - N];
    }

private:
    std::array<Buffer<T>, N> inline_;
    std::vector<Buffer<T>> overflow_;
    std::size_t size_ = 0;
};

template<Sample T>
bool is_safe_coeff(double c) noexcept {
    if (!std::isfinite(c)) return false;
    if (c == 0.0) return true;
    return std::isnormal(static_cast<T>(c));
}

bool can_alias_io(OpKind kind) noexcept {
    return kind == OpKind::PointwiseUnary || kind == OpKind::PointwiseBinary ||
           kind == OpKind::Biquad;
}

template<Sample T>
Buffer<T> borrow_leaf_buffer(const BufferStorage *storage) noexcept {
    // Non-owning lightweight view around an existing BufferStorage for dispatch.
    // Avoids per-leaf heap allocation while keeping lifetimes bounded by execute_plan.
    return BufferStorage::wrap_borrowed<T>(storage);
}

template<Sample T>
void enqueue_buffer_copy(Backend backend, const Buffer<T> &src, Buffer<T> &dst,
                         ExecutionFrame &frame) {
    auto *dstRaw = dst.storage()->halide.raw_buffer();
    const auto *srcRaw = src.storage()->halide.raw_buffer();
    if (backend == Backend::Cpu) {
        std::memcpy(dst.data(), src.data(), src.size() * sizeof(T));
        dstRaw->set_device_dirty(false);
        dstRaw->set_host_dirty(true);
        return;
    }
    const auto *device = device_interface(backend);
    runtime::invoke_device("expr", backend, [&](void *ctx) {
        return device->buffer_copy(ctx, const_cast<halide_buffer_t *>(srcRaw), device, dstRaw);
    });
    dstRaw->set_host_dirty(false);
    dstRaw->set_device_dirty(true);
    frame.retain(src.storage()->halide);
    frame.record_output(dst.storage()->halide);
    dst.storage()->sync_root_device();
}

template<Sample T>
struct CompiledPlan {
    SmallVec<FlatNode> nodes;
    SmallVec<std::uint8_t> active;
    SmallVec<std::int32_t> lastUse;
    SmallVec<std::int32_t> outLen;
    SmallVec<std::uint8_t> nodeFlags;
    SmallVec<std::vector<std::size_t>> outIndices;
    std::int32_t root = -1;
    Backend backend = Backend::Cpu;
};

template<Sample T>
CompiledPlan<T> compile_and_validate(const FlatGraph &graph, bool expectPacked,
                                     std::optional<Backend> explicitBackend) {
    if (graph.root < 0 || static_cast<std::size_t>(graph.root) >= graph.size()) {
        invalid("expr", "invalid expression graph root");
    }
    const std::size_t n = graph.size();
    CompiledPlan<T> plan;
    plan.root = graph.root;
    plan.nodes.resize(n);
    for (std::size_t i = 0; i < n; ++i) plan.nodes[i] = graph.at(i);

    if (plan.nodes[plan.root].packed != expectPacked) {
        invalid("expr", "packed mode mismatch");
    }

    // 1. Mark reachable nodes, initial lastUse, and use counts.
    SmallVec<std::int32_t> useCount;
    useCount.assign(n, 0);
    plan.active.assign(n, 0);
    plan.lastUse.assign(n, -1);
    plan.active[plan.root] = 1;
    plan.lastUse[plan.root] = static_cast<std::int32_t>(n);
    useCount[plan.root] = 1;
    bool hasPointwise = false;
    for (std::size_t idx = n; idx-- > 0;) {
        if (!plan.active[idx]) continue;
        const auto &node = plan.nodes[idx];
        if (node.kind == OpKind::PointwiseUnary || node.kind == OpKind::PointwiseBinary) {
            hasPointwise = true;
        }
        if (node.in0 >= 0) {
            plan.active[node.in0] = 1;
            plan.lastUse[node.in0] = std::max(plan.lastUse[node.in0], static_cast<std::int32_t>(idx));
            ++useCount[node.in0];
        }
        if (node.in1 >= 0) {
            plan.active[node.in1] = 1;
            plan.lastUse[node.in1] = std::max(plan.lastUse[node.in1], static_cast<std::int32_t>(idx));
            ++useCount[node.in1];
        }
    }

    // 2. Validate leaves and infer/check backend upfront.
    bool haveBackend = false;
    Backend activeBackend = Backend::Cpu;
    if (explicitBackend.has_value()) {
        if (!backend_enabled(*explicitBackend)) {
            invalid("expr", "backend not included in this build");
        }
        activeBackend = *explicitBackend;
        haveBackend = true;
    }

    for (std::size_t i = 0; i < n; ++i) {
        if (!plan.active[i]) continue;
        const auto &node = plan.nodes[i];
        if (node.kind != OpKind::Leaf) continue;
        if (!node.leafStorage) invalid("expr", "cannot evaluate an expression referencing a moved-from buffer");
        const auto *raw = node.leafStorage->halide.raw_buffer();
        const std::int32_t len = require_1d_buffer("expr", "input", *raw, halide_type_of<T>());
        if (explicitBackend.has_value()) {
            runtime::require_input("expr", *explicitBackend, *raw);
        } else {
            const Backend leafBackend = runtime::buffer_backend("expr", *raw);
            if (!haveBackend) {
                activeBackend = leafBackend;
                haveBackend = true;
            } else if (leafBackend != activeBackend) {
                invalid("expr", "mixed backends across signal leaves");
            }
        }
        if (node.packed) {
            if (!node.leafIndices) invalid("expr", "missing packed indices");
            require_indices("expr", *node.leafIndices, len);
        }
    }
    if (!haveBackend) invalid("expr", "expression contains no signal leaves");
    if (activeBackend != Backend::Cpu && !std::is_same_v<T, float>) {
        invalid("expr", "GPU supports float only; select CPU for double");
    }
    plan.backend = activeBackend;

    // 3. Affine linear-combination folding pass (useCount == 1, guarded by is_safe_coeff<T>).
    bool folded = false;
    if (hasPointwise) {
        for (std::size_t i = 0; i < n; ++i) {
            if (!plan.active[i]) continue;
            auto &node = plan.nodes[i];
            if (node.kind == OpKind::PointwiseUnary && node.e0 == 0) {
                const std::int32_t c = node.in0;
                if (c >= 0 && useCount[c] == 1) {
                    const auto &child = plan.nodes[c];
                    if (child.kind == OpKind::PointwiseUnary && child.e0 == 0) {
                        const double na = node.p0 * child.p0;
                        const double ng = node.p0 * child.p2 + node.p2;
                        if (is_safe_coeff<T>(na) && is_safe_coeff<T>(ng)) {
                            node.in0 = child.in0;
                            node.p0 = na;
                            node.p2 = ng;
                            --useCount[c];
                            folded = true;
                        }
                    } else if (child.kind == OpKind::PointwiseBinary && child.e0 == 0) {
                        const double na = node.p0 * child.p0;
                        const double nb = node.p0 * child.p1;
                        const double ng = node.p0 * child.p2 + node.p2;
                        if (is_safe_coeff<T>(na) && is_safe_coeff<T>(nb) && is_safe_coeff<T>(ng)) {
                            node.kind = OpKind::PointwiseBinary;
                            node.in0 = child.in0;
                            node.in1 = child.in1;
                            node.p0 = na;
                            node.p1 = nb;
                            node.p2 = ng;
                            node.e0 = 0;
                            --useCount[c];
                            folded = true;
                        }
                    } else if (child.kind == OpKind::PointwiseBinary &&
                               (child.e0 == 1 || child.e0 == 2) && node.p2 == 0.0) {
                        const double na = node.p0 * child.p0;
                        if (is_safe_coeff<T>(na)) {
                            node.kind = OpKind::PointwiseBinary;
                            node.in0 = child.in0;
                            node.in1 = child.in1;
                            node.p0 = na;
                            node.p1 = 0.0;
                            node.p2 = 0.0;
                            node.e0 = child.e0;
                            --useCount[c];
                            folded = true;
                        }
                    }
                }
            } else if (node.kind == OpKind::PointwiseBinary && node.e0 == 0) {
                // Try folding left child.
                if (node.in0 >= 0 && useCount[node.in0] == 1) {
                    const auto &l = plan.nodes[node.in0];
                    if (l.kind == OpKind::PointwiseUnary && l.e0 == 0) {
                        const double na = node.p0 * l.p0;
                        const double ng = node.p2 + node.p0 * l.p2;
                        if (is_safe_coeff<T>(na) && is_safe_coeff<T>(ng)) {
                            --useCount[node.in0];
                            node.in0 = l.in0;
                            node.p0 = na;
                            node.p2 = ng;
                            folded = true;
                        }
                    }
                }
                // Try folding right child.
                if (node.in1 >= 0 && useCount[node.in1] == 1) {
                    const auto &r = plan.nodes[node.in1];
                    if (r.kind == OpKind::PointwiseUnary && r.e0 == 0) {
                        const double nb = node.p1 * r.p0;
                        const double ng = node.p2 + node.p1 * r.p2;
                        if (is_safe_coeff<T>(nb) && is_safe_coeff<T>(ng)) {
                            --useCount[node.in1];
                            node.in1 = r.in0;
                            node.p1 = nb;
                            node.p2 = ng;
                            folded = true;
                        }
                    }
                }
                // Fold identical operands in linear combination into Unary.
                if (node.in0 == node.in1) {
                    const double na = node.p0 + node.p1;
                    if (is_safe_coeff<T>(na)) {
                        node.kind = OpKind::PointwiseUnary;
                        node.in1 = -1;
                        node.p0 = na;
                        node.p1 = 0.0;
                        node.e0 = 0;
                        folded = true;
                    }
                }
            } else if (node.kind == OpKind::PointwiseBinary && node.e0 == 1) {
                if (node.in0 >= 0 && useCount[node.in0] == 1) {
                    const auto &l = plan.nodes[node.in0];
                    if (l.kind == OpKind::PointwiseUnary && l.e0 == 0 && l.p2 == 0.0) {
                        const double na = node.p0 * l.p0;
                        if (is_safe_coeff<T>(na)) {
                            --useCount[node.in0];
                            node.in0 = l.in0;
                            node.p0 = na;
                            folded = true;
                        }
                    }
                }
                if (node.in1 >= 0 && useCount[node.in1] == 1) {
                    const auto &r = plan.nodes[node.in1];
                    if (r.kind == OpKind::PointwiseUnary && r.e0 == 0 && r.p2 == 0.0) {
                        const double na = node.p0 * r.p0;
                        if (is_safe_coeff<T>(na)) {
                            --useCount[node.in1];
                            node.in1 = r.in0;
                            node.p0 = na;
                            folded = true;
                        }
                    }
                }
            } else if (node.kind == OpKind::PointwiseBinary && node.e0 == 2) {
                if (node.in0 >= 0 && useCount[node.in0] == 1) {
                    const auto &l = plan.nodes[node.in0];
                    if (l.kind == OpKind::PointwiseUnary && l.e0 == 0 && l.p2 == 0.0) {
                        const double na = node.p0 * l.p0;
                        if (is_safe_coeff<T>(na)) {
                            --useCount[node.in0];
                            node.in0 = l.in0;
                            node.p0 = na;
                            folded = true;
                        }
                    }
                }
            }
        }
    }

    // 4. Recompute active set and lastUse after folding.
    if (folded) {
        plan.active.assign(n, 0);
        plan.lastUse.assign(n, -1);
        plan.active[plan.root] = 1;
        plan.lastUse[plan.root] = static_cast<std::int32_t>(n);
        for (std::size_t idx = n; idx-- > 0;) {
            if (!plan.active[idx]) continue;
            const auto &node = plan.nodes[idx];
            if (node.in0 >= 0) {
                plan.active[node.in0] = 1;
                plan.lastUse[node.in0] =
                    std::max(plan.lastUse[node.in0], static_cast<std::int32_t>(idx));
            }
            if (node.in1 >= 0) {
                plan.active[node.in1] = 1;
                plan.lastUse[node.in1] =
                    std::max(plan.lastUse[node.in1], static_cast<std::int32_t>(idx));
            }
        }
    }

    // 5. Upfront shape, clock-domain, and operator parameter validation.
    plan.outLen.assign(n, 0);
    plan.nodeFlags.assign(n, 0);
    plan.outIndices.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (!plan.active[i]) continue;
        const auto &node = plan.nodes[i];
        switch (node.kind) {
        case OpKind::Leaf: {
            plan.outLen[i] = node.leafStorage->halide.dim(0).extent();
            if (node.packed) plan.outIndices[i] = *node.leafIndices;
            break;
        }
        case OpKind::PointwiseUnary: {
            plan.outLen[i] = plan.outLen[node.in0];
            if (node.packed) plan.outIndices[i] = plan.outIndices[node.in0];
            break;
        }
        case OpKind::PointwiseBinary: {
            if (plan.outLen[node.in0] != plan.outLen[node.in1]) {
                invalid("expr", "binary operands must have matching length");
            }
            if (node.packed && plan.outIndices[node.in0] != plan.outIndices[node.in1]) {
                invalid("expr", "packed binary operands must have matching sequence indices");
            }
            plan.outLen[i] = plan.outLen[node.in0];
            if (node.packed) plan.outIndices[i] = plan.outIndices[node.in0];
            break;
        }
        case OpKind::Fir: {
            const auto inLen = plan.outLen[node.in0];
            const auto &inIdx = plan.outIndices[node.in0];
            if (node.packed) {
                if (node.ctrl0Indices && *node.ctrl0Indices != inIdx) {
                    invalid("fir", "packed cutoff indices must match signal indices");
                }
                if (node.ctrl1Indices && *node.ctrl1Indices != inIdx) {
                    invalid("fir", "packed high cutoff indices must match signal indices");
                }
            }
            FirParams params{node.ctrl0, node.ctrl1, node.p0, node.s0, node.s1,
                             node.e0, node.e1, node.e2};
            plan.nodeFlags[i] = FirOp::validate<T>(plan.backend, inLen, inIdx, params) ? 1 : 0;
            plan.outLen[i] = inLen;
            if (node.packed) plan.outIndices[i] = inIdx;
            break;
        }
        case OpKind::Biquad: {
            const auto inLen = plan.outLen[node.in0];
            const auto &inIdx = plan.outIndices[node.in0];
            if (node.packed && node.ctrl0Indices && *node.ctrl0Indices != inIdx) {
                invalid("biquad", "packed cutoff indices must match signal indices");
            }
            BiquadParams params{node.ctrl0, node.p0, node.p1, node.s0, node.e0};
            BiquadOp::validate<T>(plan.backend, inLen, inIdx, params);
            plan.outLen[i] = inLen;
            if (node.packed) plan.outIndices[i] = inIdx;
            break;
        }
        case OpKind::InterpSinc: {
            const auto inLen = plan.outLen[node.in0];
            const auto &inIdx = plan.outIndices[node.in0];
            if (node.packed && node.e1 != 0 && node.ctrl0Indices && *node.ctrl0Indices != inIdx) {
                invalid("interp", "packed ratios indices must match signal indices");
            }
            InterpSincParams params{node.p0, node.ctrl0, node.s0, node.e0, node.e1 != 0};
            if (node.packed && inIdx.size() > 1) {
                plan.outLen[i] =
                    InterpSincOp::plan_packed<T>(plan.backend, inLen, inIdx, params, plan.outIndices[i]);
            } else {
                plan.outLen[i] = InterpSincOp::plan_single<T>(plan.backend, inLen, params);
                if (node.packed) plan.outIndices[i] = {0};
            }
            break;
        }
        }
    }
    return plan;
}

template<Sample T>
void validate_dst(Backend backend, const Buffer<T> &dst, std::int32_t expectedLen) {
    if (!dst.storage()) invalid("expr", "cannot evaluate into a moved-from buffer");
    const auto *raw = dst.storage()->halide.raw_buffer();
    const auto len = require_1d_buffer("expr", "dst", *raw, halide_type_of<T>());
    if (len != expectedLen) invalid("expr", "destination buffer length mismatch");
    if (backend == Backend::Cpu) {
        if (raw->device || raw->device_dirty() || !raw->host) {
            invalid("expr", "CPU destination buffer must be host-resident without device allocation");
        }
    } else {
        if (!raw->device || raw->device_interface != device_interface(backend)) {
            invalid("expr", "GPU destination buffer must already be allocated on the active backend");
        }
    }
}

template<Sample T>
bool can_write_root_directly(const CompiledPlan<T> &plan, const BufferStorage *dstStorage) noexcept {
    const auto &rootNode = plan.nodes[plan.root];
    if (rootNode.kind == OpKind::Leaf) return false;
    // Check control buffer aliasing on root stage.
    if (rootNode.ctrl0 && buffers_alias(rootNode.ctrl0, dstStorage)) return false;
    if (rootNode.ctrl1 && buffers_alias(rootNode.ctrl1, dstStorage)) return false;

    for (std::size_t i = 0; i < plan.nodes.size(); ++i) {
        if (!plan.active[i]) continue;
        const auto &node = plan.nodes[i];
        if (node.kind != OpKind::Leaf) continue;
        if (!buffers_alias(node.leafStorage, dstStorage)) continue;
        if (plan.lastUse[i] < plan.root) continue;
        // Root still reads this leaf. Only safe if root supports exact in-place I/O aliasing
        // and the leaf storage is identical (not a shifted overlapping sub-view).
        if (plan.lastUse[i] == plan.root && can_alias_io(rootNode.kind) &&
            node.leafStorage == dstStorage) {
            continue;
        }
        return false;
    }
    return true;
}

template<Sample T>
Buffer<T> execute_plan(const CompiledPlan<T> &plan, Buffer<T> *dstOpt) {
    const std::size_t n = plan.nodes.size();
    ExecutionFrame frame(plan.backend);

    // Handle degenerate leaf-only graph cleanly.
    if (plan.nodes[plan.root].kind == OpKind::Leaf) {
        Buffer<T> leaf = borrow_leaf_buffer<T>(plan.nodes[plan.root].leafStorage);
        if (dstOpt) {
            if (dstOpt->storage() != plan.nodes[plan.root].leafStorage) {
                enqueue_buffer_copy<T>(plan.backend, leaf, *dstOpt, frame);
                frame.sync("expr", dstOpt->storage()->halide.raw_buffer());
            }
            return BufferStorage::make_empty<T>();
        }
        return Buffer<T>(leaf);
    }

    const bool writeDirectlyToDst =
        dstOpt != nullptr && can_write_root_directly(plan, dstOpt->storage());

    SmallBufferVec<T> slots;
    slots.resize(n);

    // Free pool of released temporary buffers for length-matched slot reuse.
    SmallBufferVec<T> freePool;

    auto acquire_temp = [&](std::int32_t len, OpKind kind) -> Buffer<T> {
        // Let Biquad allocate its own 2D flattened buffer when not writing to dst so
        // biquad_direct can run when chunkSize does not divide samples.
        if (kind == OpKind::Biquad) return BufferStorage::make_empty<T>();
        for (std::size_t idx = 0; idx < freePool.size(); ++idx) {
            if (static_cast<std::int32_t>(freePool[idx].size()) == len) {
                return freePool.take_swap_pop(idx);
            }
        }
        return BufferStorage::make_empty<T>();
    };

    auto release_if_dead = [&](std::int32_t idx, std::int32_t consumer) {
        if (idx < 0 || plan.nodes[idx].kind == OpKind::Leaf) return;
        if (plan.lastUse[idx] == consumer && slots[idx].storage() != nullptr) {
            freePool.push_back(std::move(slots[idx]));
        }
    };

    const FirOp firOp;
    const BiquadOp biquadOp;
    const InterpSincOp interpOp;
    const PointwiseOp pointwiseOp;

    for (std::size_t i = 0; i < n; ++i) {
        if (!plan.active[i]) continue;
        const auto &node = plan.nodes[i];
        const auto cur = static_cast<std::int32_t>(i);
        if (node.kind == OpKind::Leaf) {
            slots[i] = borrow_leaf_buffer<T>(node.leafStorage);
            continue;
        }

        const bool isRoot = (cur == plan.root);
        Buffer<T> localOut = BufferStorage::make_empty<T>();
        Buffer<T> *outPtr = &localOut;
        std::int32_t stolenInputIdx = -1;

        if (isRoot && writeDirectlyToDst) {
            outPtr = dstOpt;
        } else if (!isRoot && (node.kind == OpKind::PointwiseUnary ||
                               node.kind == OpKind::PointwiseBinary)) {
            // Direct in-place reuse of dying temporary input for pointwise ops.
            if (node.in0 >= 0 && plan.nodes[node.in0].kind != OpKind::Leaf &&
                plan.lastUse[node.in0] == cur &&
                (node.kind == OpKind::PointwiseUnary || node.in1 != node.in0)) {
                localOut = std::move(slots[node.in0]);
                slots[node.in0] = borrow_leaf_buffer<T>(localOut.storage());
                stolenInputIdx = node.in0;
            } else if (node.kind == OpKind::PointwiseBinary && node.in1 >= 0 &&
                       plan.nodes[node.in1].kind != OpKind::Leaf &&
                       plan.lastUse[node.in1] == cur) {
                localOut = std::move(slots[node.in1]);
                slots[node.in1] = borrow_leaf_buffer<T>(localOut.storage());
                stolenInputIdx = node.in1;
            } else {
                localOut = acquire_temp(plan.outLen[i], node.kind);
            }
        } else {
            localOut = acquire_temp(plan.outLen[i], node.kind);
        }

        switch (node.kind) {
        case OpKind::Leaf:
            break;
        case OpKind::PointwiseUnary: {
            PointwiseUnaryParams p{node.p0, node.p2, static_cast<std::int32_t>(node.e0)};
            if (node.packed) {
                pointwiseOp.dispatch(plan.backend, *outPtr, slots[node.in0],
                                     std::span<const std::size_t>(plan.outIndices[node.in0]), p, frame);
            } else {
                pointwiseOp.dispatch(plan.backend, *outPtr, slots[node.in0], p, frame);
            }
            break;
        }
        case OpKind::PointwiseBinary: {
            PointwiseBinaryParams p{node.p0, node.p1, node.p2, static_cast<std::int32_t>(node.e0)};
            if (node.packed) {
                pointwiseOp.dispatch(plan.backend, *outPtr, slots[node.in0],
                                     std::span<const std::size_t>(plan.outIndices[node.in0]),
                                     slots[node.in1], p, frame);
            } else {
                pointwiseOp.dispatch(plan.backend, *outPtr, slots[node.in0], slots[node.in1], p, frame);
            }
            break;
        }
        case OpKind::Fir: {
            FirParams p{node.ctrl0, node.ctrl1, node.p0, node.s0, node.s1,
                        node.e0, node.e1, node.e2, static_cast<std::int8_t>(plan.nodeFlags[i])};
            if (node.packed) {
                firOp.dispatch(plan.backend, *outPtr, slots[node.in0],
                               std::span<const std::size_t>(plan.outIndices[node.in0]), p, frame);
            } else {
                firOp.dispatch(plan.backend, *outPtr, slots[node.in0], p, frame);
            }
            break;
        }
        case OpKind::Biquad: {
            BiquadParams p{node.ctrl0, node.p0, node.p1, node.s0, node.e0};
            if (node.packed) {
                biquadOp.dispatch(plan.backend, *outPtr, slots[node.in0],
                                  std::span<const std::size_t>(plan.outIndices[node.in0]), p, frame);
            } else {
                biquadOp.dispatch(plan.backend, *outPtr, slots[node.in0], p, frame);
            }
            break;
        }
        case OpKind::InterpSinc: {
            InterpSincParams p{node.p0, node.ctrl0, node.s0, node.e0, node.e1 != 0,
                               std::span<const std::size_t>(plan.outIndices[i]), plan.outLen[i]};
            if (node.packed) {
                interpOp.dispatch(plan.backend, *outPtr, slots[node.in0],
                                  std::span<const std::size_t>(plan.outIndices[node.in0]), p, frame);
            } else {
                interpOp.dispatch(plan.backend, *outPtr, slots[node.in0], p, frame);
            }
            break;
        }
        }

        if (stolenInputIdx >= 0) {
            slots[stolenInputIdx] = BufferStorage::make_empty<T>();
        }
        if (node.in0 != stolenInputIdx) release_if_dead(node.in0, cur);
        if (node.in1 != node.in0 && node.in1 != stolenInputIdx) release_if_dead(node.in1, cur);

        if (!isRoot || !writeDirectlyToDst) {
            slots[i] = std::move(localOut);
        }
    }

    // Retain all pooled temporary device buffers until terminal device_sync finishes.
    for (std::size_t idx = 0; idx < freePool.size(); ++idx) {
        if (freePool[idx].storage()) frame.retain(freePool[idx].storage()->halide);
    }

    if (dstOpt) {
        if (!writeDirectlyToDst) {
            enqueue_buffer_copy<T>(plan.backend, slots[plan.root], *dstOpt, frame);
        }
        frame.sync("expr", dstOpt->storage()->halide.raw_buffer());
        return BufferStorage::make_empty<T>();
    }

    Buffer<T> result = std::move(slots[plan.root]);
    frame.sync("expr", result.storage()->halide.raw_buffer());
    return result;
}

template<Sample T>
bool can_reuse_for_assign(const CompiledPlan<T> &plan, const Buffer<T> &dst) noexcept {
    if (!dst.storage() || !dst.storage()->is_uniquely_owned()) return false;
    if (static_cast<std::int32_t>(dst.size()) != plan.outLen[plan.root]) return false;
    const auto *raw = dst.storage()->halide.raw_buffer();
    if (plan.backend == Backend::Cpu) {
        if (raw->device || raw->device_dirty() || !raw->host) return false;
    } else {
        if (!raw->device || raw->device_interface != device_interface(plan.backend)) return false;
    }
    return can_write_root_directly(plan, dst.storage());
}

}  // namespace

template<Sample T>
Buffer<T> eval_single(const FlatGraph &graph, std::optional<Backend> backend) {
    const auto plan = compile_and_validate<T>(graph, false, backend);
    return execute_plan<T>(plan, nullptr);
}

template<Sample T>
Buffer<T> &eval_single_into(const FlatGraph &graph, Buffer<T> &dst, std::optional<Backend> backend) {
    const auto plan = compile_and_validate<T>(graph, false, backend);
    validate_dst<T>(plan.backend, dst, plan.outLen[plan.root]);
    execute_plan<T>(plan, &dst);
    return dst;
}

template<Sample T>
Buffer<T> &assign_single(const FlatGraph &graph, Buffer<T> &dst) {
    const auto plan = compile_and_validate<T>(graph, false, std::nullopt);
    if (can_reuse_for_assign<T>(plan, dst)) {
        execute_plan<T>(plan, &dst);
        return dst;
    }
    dst = execute_plan<T>(plan, nullptr);
    return dst;
}

template<Sample T>
PackedBuffer<T> eval_packed(const FlatGraph &graph, std::optional<Backend> backend) {
    auto plan = compile_and_validate<T>(graph, true, backend);
    Buffer<T> out = execute_plan<T>(plan, nullptr);
    return BufferStorage::make_packed<T>(std::move(out), std::move(plan.outIndices[plan.root]));
}

template<Sample T>
PackedBuffer<T> &eval_packed_into(const FlatGraph &graph, PackedBuffer<T> &dst,
                                  std::optional<Backend> backend) {
    const auto plan = compile_and_validate<T>(graph, true, backend);
    validate_dst<T>(plan.backend, dst.buffer(), plan.outLen[plan.root]);
    if (dst.indices() != plan.outIndices[plan.root]) {
        invalid("expr", "destination PackedBuffer indices mismatch");
    }
    execute_plan<T>(plan, &dst.buffer());
    return dst;
}

template<Sample T>
Buffer<T> &eval_packed_into_buffer(const FlatGraph &graph, Buffer<T> &dst,
                                   std::optional<Backend> backend) {
    const auto plan = compile_and_validate<T>(graph, true, backend);
    validate_dst<T>(plan.backend, dst, plan.outLen[plan.root]);
    execute_plan<T>(plan, &dst);
    return dst;
}

template<Sample T>
PackedBuffer<T> &assign_packed(const FlatGraph &graph, PackedBuffer<T> &dst) {
    auto plan = compile_and_validate<T>(graph, true, std::nullopt);
    if (can_reuse_for_assign<T>(plan, dst.buffer())) {
        execute_plan<T>(plan, &dst.buffer());
        BufferStorage::set_packed_indices(dst, std::move(plan.outIndices[plan.root]));
        return dst;
    }
    Buffer<T> out = execute_plan<T>(plan, nullptr);
    dst = BufferStorage::make_packed<T>(std::move(out), std::move(plan.outIndices[plan.root]));
    return dst;
}

#define VDSP_INSTANTIATE_EXPR(T)                                                                        \
    template Buffer<T> eval_single<T>(const FlatGraph &, std::optional<Backend>);                       \
    template Buffer<T> &eval_single_into<T>(const FlatGraph &, Buffer<T> &, std::optional<Backend>);    \
    template Buffer<T> &assign_single<T>(const FlatGraph &, Buffer<T> &);                               \
    template PackedBuffer<T> eval_packed<T>(const FlatGraph &, std::optional<Backend>);                 \
    template PackedBuffer<T> &eval_packed_into<T>(const FlatGraph &, PackedBuffer<T> &,                 \
                                                  std::optional<Backend>);                              \
    template Buffer<T> &eval_packed_into_buffer<T>(const FlatGraph &, Buffer<T> &,                      \
                                                   std::optional<Backend>);                             \
    template PackedBuffer<T> &assign_packed<T>(const FlatGraph &, PackedBuffer<T> &);

VDSP_INSTANTIATE_EXPR(float)
VDSP_INSTANTIATE_EXPR(double)

#undef VDSP_INSTANTIATE_EXPR

}  // namespace vdsp::detail
