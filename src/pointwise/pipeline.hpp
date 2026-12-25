#pragma once

#include <Halide.h>
#include <stdexcept>

namespace vdsp::detail::pointwise {

using namespace Halide;

inline Func buildUnary(const Target &target, Type type, ImageParam x, Expr alpha, Expr gamma, Expr op) {
    const bool gpu = target.has_gpu_feature();
    if (type != Float(32) && type != Float(64)) {
        throw std::invalid_argument("pointwise supports float/double only");
    }
    if (gpu && type != Float(32)) {
        throw std::invalid_argument("GPU pointwise supports float only");
    }
    x.dim(0).set_min(0);
    Var o("o"), oo("oo"), oi("oi");
    Func out("out");
    const Expr xv = x(o);
    out(o) = select(op == 0, alpha * xv + gamma,
                    op == 1, alpha / xv,
                    xv / alpha);
    const Expr n = x.dim(0).extent();
    out.compute_root().bound(o, 0, n);
    if (gpu) {
        out.gpu_tile(o, oo, oi, 256, TailStrategy::GuardWithIf);
        out.specialize(op == 0);
        out.specialize(op == 1);
    } else {
        const int lanes = target.natural_vector_size(type);
        auto s4096 = out.specialize(n % 4096 == 0);
        s4096.split(o, oo, oi, 4096, TailStrategy::RoundUp)
             .vectorize(oi, lanes)
             .parallel(oo);
        s4096.specialize(op == 0);
        s4096.specialize(op == 1);

        out.split(o, oo, oi, lanes, TailStrategy::GuardWithIf)
           .vectorize(oi);
        out.specialize(op == 0);
        out.specialize(op == 1);
    }
    return out;
}

inline Func buildBinary(const Target &target, Type type, ImageParam a, ImageParam b,
                        Expr alpha, Expr beta, Expr gamma, Expr op) {
    const bool gpu = target.has_gpu_feature();
    if (type != Float(32) && type != Float(64)) {
        throw std::invalid_argument("pointwise supports float/double only");
    }
    if (gpu && type != Float(32)) {
        throw std::invalid_argument("GPU pointwise supports float only");
    }
    a.dim(0).set_min(0);
    b.dim(0).set_min(0);
    Var o("o"), oo("oo"), oi("oi");
    Func out("out");
    const Expr av = a(o);
    const Expr bv = b(o);
    out(o) = select(op == 0, alpha * av + beta * bv + gamma,
                    op == 1, alpha * av * bv,
                    alpha * av / bv);
    const Expr n = a.dim(0).extent();
    out.compute_root().bound(o, 0, n);
    if (gpu) {
        out.gpu_tile(o, oo, oi, 256, TailStrategy::GuardWithIf);
        out.specialize(op == 0);
        out.specialize(op == 1);
    } else {
        const int lanes = target.natural_vector_size(type);
        auto s4096 = out.specialize(n % 4096 == 0);
        s4096.split(o, oo, oi, 4096, TailStrategy::RoundUp)
             .vectorize(oi, lanes)
             .parallel(oo);
        s4096.specialize(op == 0);
        s4096.specialize(op == 1);

        out.split(o, oo, oi, lanes, TailStrategy::GuardWithIf)
           .vectorize(oi);
        out.specialize(op == 0);
        out.specialize(op == 1);
    }
    return out;
}

template<typename T>
inline Callable compileUnary(const Target &target) {
    const Type type = Halide::type_of<T>();
    ImageParam x(type, 1, "x");
    Param<T> alpha("alpha"), gamma("gamma");
    Param<int32_t> op("op");
    return buildUnary(target, type, x, alpha, gamma, op)
        .compile_to_callable({x, alpha, gamma, op}, target);
}

template<typename T>
inline Callable compileBinary(const Target &target) {
    const Type type = Halide::type_of<T>();
    ImageParam a(type, 1, "a"), b(type, 1, "b");
    Param<T> alpha("alpha"), beta("beta"), gamma("gamma");
    Param<int32_t> op("op");
    return buildBinary(target, type, a, b, alpha, beta, gamma, op)
        .compile_to_callable({a, b, alpha, beta, gamma, op}, target);
}

}  // namespace vdsp::detail::pointwise
