#pragma once

#include "Halide.h"

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace vdsp::detail::sinc_fixed_rate {

using namespace Halide;

constexpr int kLanes = 4;

struct PipelineInputs {
    ImageParam x, table;
    Expr num, start, outputs;
    ImageParam blockStart, blockOutStart, blockId;
};

struct PipelineGraph {
    Func part, tail, acc, out;
    Var o{"o"}, l8{"l8"};
    RVar rt;
    Expr m;
};

template<bool Varlen>
PipelineGraph buildAlgorithm(const PipelineInputs &in, Type sampleType, bool gpu) {
    PipelineGraph g;
    const Var &o = g.o;
    const Var &l8 = g.l8;
    const Expr taps32 = in.table.dim(0).extent();
    const Expr phases = in.table.dim(1).extent();
    const Expr N = in.x.dim(0).extent();
    const Expr h32 = (taps32 - 1) / 2;

    Expr start, offset;
    if constexpr (Varlen) {
        g.m = in.blockId.dim(0).extent();
        const Expr blocks = in.blockStart.dim(0).extent();
        const Expr c = clamp(in.blockId(o), 0, blocks - 1);
        start = in.blockStart(c);
        offset = max(o - in.blockOutStart(c), 0);
    } else {
        g.m = in.outputs;
        start = in.start;
        offset = cast<int32_t>(o);
    }

    // Split the output index before multiplying to keep phase arithmetic in int32.
    const Expr qd = offset / phases;
    const Expr rd = offset % phases;
    const Expr rn = rd * in.num;
    const Expr idx = start + qd * in.num + rn / phases;
    const Expr q = clamp(rn % phases, 0, phases - 1);
    // The host rejects positions whose window does not fit; the clamp makes
    // the load provably in bounds and is a no-op at run time.
    const Expr base = clamp(idx - h32, 0, max(N - taps32, 0));

    auto weight = [&](const Expr &tt) -> Expr {
        return in.table(tt, q);
    };

    if (gpu) {
        g.acc = Func("acc");
        g.acc(o) = cast(sampleType, 0.0f);
        RDom rt(0, taps32);
        g.rt = rt;
        g.acc(o) += weight(rt) * in.x(base + rt);
        g.out = Func("out");
        g.out(o) = g.acc(o);
    } else {
        const Expr full = taps32 / kLanes;
        const Expr rem = taps32 - full * kLanes;
        g.part = Func("part");
        g.part(l8, o) = cast(sampleType, 0.0f);
        RDom rr(0, full);
        g.part(l8, o) += weight(rr * kLanes + l8) * in.x(base + rr * kLanes + l8);

        g.tail = Func("tail");
        g.tail(o) = cast(sampleType, 0.0f);
        RDom trt(0, max(rem, 1));
        const Expr tTail = full * kLanes + trt;
        const Expr tSafe = min(tTail, taps32 - 1);
        g.tail(o) += select(trt < rem, weight(tSafe) * in.x(base + tSafe), cast(sampleType, 0.0f));

        g.out = Func("out");
        Expr total = g.part(0, o);
        for (int j = 1; j < kLanes; ++j) {
            total += g.part(j, o);
        }
        g.out(o) = total + g.tail(o);
    }

    return g;
}

void scheduleCpu(PipelineGraph &g) {
    const Expr task = max(256, g.m / 256);
    g.out.compute_root().parallel(g.o, task, TailStrategy::GuardWithIf);
    g.part.compute_at(g.out, g.o);
    g.part.update(0).vectorize(g.l8, kLanes);
    g.tail.compute_at(g.out, g.o);
}

void scheduleGpu(PipelineGraph &g) {
    Var bo("o_b"), to("o_t");
    g.out.compute_root()
        .bound(g.o, 0, g.m)
        .gpu_tile(g.o, bo, to, 128, TailStrategy::GuardWithIf);
    g.acc.compute_at(g.out, to);
    g.acc.update(0).unroll(g.rt, 4, TailStrategy::GuardWithIf);
}

template<bool Varlen>
Func buildPipeline(const PipelineInputs &in, Type sampleType, const Target &target) {
    const bool gpu = target.has_gpu_feature();
    if (sampleType != Float(32) && sampleType != Float(64)) {
        throw std::invalid_argument("sinc_fixed_rate supports float/double only");
    }
    if (gpu && sampleType != Float(32)) {
        throw std::invalid_argument("GPU sinc_fixed_rate supports float only");
    }
    auto graph = buildAlgorithm<Varlen>(in, sampleType, gpu);
    if (gpu) scheduleGpu(graph);
    else scheduleCpu(graph);
    return graph.out;
}

template<typename T, bool Varlen>
Callable compilePipeline(const Target &target) {
    PipelineInputs in;
    const Type sampleType = type_of<T>();
    in.x = ImageParam(sampleType, 1, "x");
    in.table = ImageParam(sampleType, 2, "table");
    Param<int32_t> num("num");
    in.num = num;
    std::vector<Argument> args;
    if constexpr (Varlen) {
        in.blockStart = ImageParam(Int(32), 1, "blockStart");
        in.blockOutStart = ImageParam(Int(32), 1, "blockOutStart");
        in.blockId = ImageParam(Int(32), 1, "blockId");
        args = {in.x, in.table, in.blockStart, in.blockOutStart, in.blockId, num};
    } else {
        Param<int32_t> start("start"), outputs("outputs");
        in.start = start;
        in.outputs = outputs;
        args = {in.x, in.table, num, start, outputs};
    }
    return buildPipeline<Varlen>(in, sampleType, target).compile_to_callable(args, target);
}

}  // namespace vdsp::detail::sinc_fixed_rate
