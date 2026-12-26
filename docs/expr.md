# Expression-Template Pipelines

Include [`<vdsp/expr.hpp>`](../include/vdsp/expr.hpp) or the umbrella header
[`<vdsp/vdsp.hpp>`](../include/vdsp/vdsp.hpp).
Use `vdsp::Expr<T>` for a single signal and `vdsp::PackedExpr<T>` for a
[packed batch](buffer.md). These aliases select `vdsp::BasicExpr<T, false>`
and `vdsp::BasicExpr<T, true>`. Both accept `float` or `double` samples.

## Build a Pipeline at Runtime

An expression holds a shared reference to the root of a lazy directed acyclic
graph (DAG). Each stage returns the same expression type for a given sample
type and packing mode. Use a loop to set the number of stages. Use a condition
to select a branch. Evaluation reads the current borrowed samples.

```cpp
#include <vdsp/vdsp.hpp>

vdsp::Buffer<double> cascade(const vdsp::Buffer<double> &x,
                             const vdsp::Buffer<double> &cut,
                             int stages, bool addFir) {
    vdsp::Expr<double> y(x);
    for (int s = 0; s < stages; ++s) {
        y = y | vdsp::biquad::lowpass(cut, 48000.0, 0.707, 256);
    }
    if (addFir) y = y | vdsp::fir::lowpass(cut, 48000.0, 63, 256);
    return y.eval();
}
```

For a packed signal `px`, start with `vdsp::PackedExpr<double> y(px)`.
A packed control must have the same sequence starts as the input to its
stage. A contiguous control must match the total input length. After
[`interp::sinc`](operators/interp.md), use the new output length and
sequence starts for subsequent controls.

## Pipe Chaining and DAG Arithmetic

```cpp
#include <vdsp/vdsp.hpp>

vdsp::Buffer<float> x(4096, 0.25f), cut(4096, 1500.0f);

// Compose reusable stages with operator|.
auto chain = vdsp::fir::lowpass(cut, 48000.0, 63, 256)
           | vdsp::biquad::lowpass(cut, 48000.0, 0.707, 256);

// Diamond DAG: shared upstream node `filtered` executes once.
auto filtered = x | vdsp::fir::lowpass(cut, 48000.0, 63, 256);
auto mixed = (0.7f * (filtered | vdsp::biquad::lowpass(cut, 48000.0, 0.707, 256))
            + 0.3f * filtered).eval();
```

Unary `+` and `-` and binary `+`, `-`, `*`, and `/` accept buffers and expressions.
Two signals must have the same sample type and packing mode. Evaluation
checks their lengths and packed sequence starts. Binary operators also
accept an `ArithmeticScalar` on either side.

### Ownership and Sharing

- Keep each borrowed lvalue signal and control alive through evaluation.
  Graph nodes borrow these objects without copying samples. Evaluation
  resolves their current storage. A moved-from buffer or expression causes
  `std::invalid_argument` at evaluation.
- A node owns a signal passed as a non-const rvalue by move. A stage shares
  ownership of a moved control. A const rvalue requires a copy. Copying an
  expression shares the graph and its owned objects.
- The executor identifies shared nodes by pointer identity. In the example,
  it runs `filtered` once. Independent references to a leaf share a slot when
  their storage pointer, indices object pointer, and packing mode match.
  For example, `x + x` has one signal leaf.
- Each evaluation has a private plan. Concurrent calls can share an expression
  when inputs and controls remain unchanged and destinations do not overlap.
  Changes to host buffers between calls take effect on the next evaluation.

## Evaluation, Assignment, and Explicit In-Place Entry Points

| Syntax | Allocation Behavior | Length-Changing Stages (`interp::sinc`) |
|---|---|---|
| `expr.eval()` / `expr.eval(backend)` | Allocates fresh output on inferred or asserted backend | Allowed |
| `expr.eval_into(dst)` / `expr.eval_into(dst, backend)` | Keeps the destination allocation and permits alias-safe temporaries | Allowed if `dst.size() == M` |
| `y = expr;` | Reuses an eligible direct-write destination or replaces it | Allowed |
| `x \|= stage_chain;` | Keeps the destination allocation | Rejected at compile time (`!Stage::preserves_length`) |
| `x += rhs; -= *= /=` | Keeps the destination allocation | N/A |

Explicit CPU evaluation accepts an uploaded signal with a current host copy.
It produces a host-only result, including for a bare leaf. Strict writeback
requires a host-only CPU destination or an existing allocation on the selected
GPU. The length must match. A packed destination must also have exactly the
planned sequence starts. A flat destination accepts the contiguous samples.

Value assignment reuses only a uniquely owned full allocation with matching
length and residency when the root can write directly. The root must be an
operator and its controls must be disjoint from the destination. Overlapping
live signal inputs must be the exact destination and the root must allow
input/output aliasing. Otherwise assignment replaces the allocation. Packed
value assignment can replace starts even when it reuses the sample buffer.
The executor can allocate plans, metadata and temporary samples on all paths.
Validation precedes dispatch. A failure after writing starts can leave the
destination partially updated.

## Execution and Affine Folding

The [executor](../src/expr/executor.cpp) visits the DAG in iterative
post-order and checks the [backend](runtime.md) of each signal leaf. Each
operator implements an immutable [`Primitive<T>`](../src/expr/primitive.hpp).
The executor asks primitives to fold eligible inputs, computes the last use
of each active node, and validates the full pipeline before dispatch.

A node plan holds the output length, sequence starts, and operator metadata.
[FIR](operators/fir.md) records whether the cutoff is constant during validation.
Sinc resampling computes output counts once per evaluation. An operator uses
the single-sequence path when all inputs and the output have at most one
sequence. Otherwise it uses the packed path.

The executor recycles compatible temporary buffers after their last use.
The root can write directly to a compatible destination if it is safe to
overwrite all overlapping inputs and controls. Otherwise `eval_into` uses
temporary storage and copies the result to the original allocation.

### Pointwise Arithmetic

- Elementwise arithmetic compiles through the Halide `pointwise` operator
  (`src/pointwise/`, CPU `float32`/`float64` and GPU `float32`, AOT and JIT)
  providing `unary(x, alpha, gamma, op)` and `binary(a, b, alpha, beta, gamma, op)`.
- Scalar division `x / s` uses direct floating-point division (`op = 2`).
  The planner does not precompute a reciprocal. For normal operands and
  results, allow at most one ULP across supported targets. The CPU test
  requires zero ULP against sample-precision division by three. IEEE traps
  and subnormal preservation are not guaranteed on flush-to-zero targets.
- Linear chains with single consumer (`use_count == 1`), such as `0.7 * a + 0.3 * b`
  or `-x * 2 + 1`, fold into a single `pointwise` dispatch whenever every folded
  intermediate coefficient is finite and normal in `T` or is an intentional
  zero. A product of nonzero factors that underflows to zero prevents folding.
  Exact cancellation is valid. Gains stay on their original side of signal
  products and divisions.
- [Pointwise tests](../test/pointwise/pointwise_test.cpp) check individual
  operations and positive affine combinations against a long-double reference
  within two ULP. Signed affine combinations use a magnitude-scaled error
  bound to account for cancellation.
- On GPU, multi-stage graphs enqueue onto Halide's ordered stream with one
  terminal `device_sync` (draining on error before releasing retained metadata
  and temporaries). Large [FIR waves](operators/fir.md) can require earlier synchronization.
