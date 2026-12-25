# Expression-Template Pipelines

Include [`<vdsp/expr.hpp>`](../include/vdsp/expr.hpp) or the umbrella header
[`<vdsp/vdsp.hpp>`](../include/vdsp/vdsp.hpp). All `vdsp` DSP operators return
lazy, stack-allocated CRTP expression nodes (`vdsp::ExprBase<Derived, T, Packed>`)
and pipe stage closures (`vdsp::PipeStage`).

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

- **Operators:** Unary `+`, `-`, and binary `+`, `-`, `*`, `/` work on matching
  `(T, Packed)` signals and `ArithmeticScalar` scalars on both `Buffer<T>` and
  `PackedBuffer<T>`.
- **Leaf capture:** Lvalue buffers and control buffers are borrowed by pointer
  with zero copy and zero heap allocation; rvalue buffers move into
  `std::shared_ptr<const ...>` so multi-statement expressions and diamond
  branches never dangle and never copy samples.
- **DAG deduplication:** Every expression node carries a unique `id()`. Shared
  subexpressions are lowered once into a stack-buffered `FlatGraph` (inline
  capacity 16 nodes, zero heap allocation for typical chains and DAGs).

## Evaluation, Assignment, and Explicit In-Place Entry Points

| Syntax | Allocation Behavior | Length-Changing Stages (`interp::sinc`) |
|---|---|---|
| `expr.eval()` / `expr.eval(backend)` | Allocates fresh output on inferred or asserted backend | Allowed |
| `expr.eval_into(dst)` / `expr.eval_into(dst, backend)` | Strict zero-reallocation writeback into `dst` (alias-safe) | Allowed if `dst.size() == M` |
| `y = expr;` | Value assignment; reuses `y` in-place if uniquely owned with matching size and backend, else reallocates | Allowed |
| `x \|= stage_chain;` | Strict zero-reallocation in-place execution | Rejected at compile time (`!Stage::preserves_length`) |
| `x += rhs; -= *= /=` | Strict zero-reallocation compound arithmetic | N/A |

## Pointwise Execution and Affine Folding

- Elementwise arithmetic compiles through the Halide `pointwise` operator
  (`src/pointwise/`, CPU `float32`/`float64` and GPU `float32`, AOT and JIT)
  providing `unary(x, alpha, gamma, op)` and `binary(a, b, alpha, beta, gamma, op)`.
- Division by a scalar `x / s` executes exact IEEE division (`op = 2`), never
  multiplying by a precomputed reciprocal.
- Linear chains with single consumer (`use_count == 1`), such as `0.7 * a + 0.3 * b`
  or `-x * 2 + 1`, fold into a single `pointwise` dispatch whenever every folded
  coefficient remains finite and normal in `T` (`c == 0.0 || std::isnormal(static_cast<T>(c))`).
- Accuracy meets `<= 2 ULP` relative to `double`/`long double` reference across
  CPU `float` and `double` and GPU `float`.
- On GPU, multi-stage graphs enqueue onto Halide's ordered stream with one
  terminal `device_sync` (draining on error before releasing retained metadata
  and temporaries).
