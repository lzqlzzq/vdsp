# Halide Playbook for vdsp Operators

Apply these proven patterns in `src/<operator>/` and `cmake/` to pass every
code-generation, portability, and Roofline gate on the first attempt.

## 1. Portability and Symbol Isolation

- Use standard C++20 (`<bit>`, `<cstdint>`, `<cmath>`, `<numbers>`) and public
  Halide APIs only in library code (`include/`, `src/`). Never add OS APIs,
  file I/O, environment reads, clocks, CPU intrinsics, inline assembly,
  `__int128`, or ELF-only compiler attributes (such as `alias(...)`).
- Keep `include/vdsp/<operator>.hpp` self-contained (C++20 standard library,
  `<HalideBuffer.h>`, `<HalideRuntime.h>`, `"vdsp/backend.hpp"`). Put pure
  declarations in the public header and explicit `float`/`double` template
  instantiations in `src/<operator>/<operator>.cpp`.
- Route multi-target AOT feature detection (`halide_can_use_target_features`)
  through a hidden-visibility forwarder to `vdsp_rt_can_use_target_features` in
  `src/runtime/runtime.cpp` so `libvdsp` exports zero unprefixed `halide_*`
  dynamic symbols.
- In `cmake/VdspOperators.cmake`, bind GPU AOT libraries only to the baseline
  host target (`list(GET VDSP_AOT_TARGETS -1 targets)`) so multi-target CPU ISA
  lists (`AVX2+FMA;SSE2`) do not compile duplicate GPU kernels.

## 2. Eliminating Task Heap Allocations (`0` `vdsp_rt_malloc`)

- **Anti-pattern**: `out.compute_root().parallel(o, task)` combined with
  `part.compute_at(out, o)`. Halide binds `o` to the outer parallel tile and
  heap-allocates `part` of size `lanes * task` via `vdsp_rt_malloc` in every
  worker thread.
- **Required pattern**: Explicitly split `o` into outer parallel tile `oo` and
  inner serial sample `oi`, then attach reductions at `oi` so accumulators stay
  in registers:
  ```cpp
  Var oo("oo"), oi("oi");
  out.compute_root()
     .bound(o, 0, m)
     .split(o, oo, oi, 2048, TailStrategy::GuardWithIf)
     .parallel(oo);
  meta.compute_at(out, oi);
  part.compute_at(out, oi).vectorize(lane).unroll(k);
  ```

## 3. Saturating FMA Pipelines (Multi-Accumulator Reductions)

- A single SIMD accumulator (`part(lane, o)`) serializes on 4-to-5 cycle FMA
  latency and uses ~12% of dual-port FMA throughput.
- **Lookup-table / direct FIR kernels**: Use `K = 4` independent vector chains
  (`part(lane, k, o)` with `width = 4 * lanes`, `.reorder(lane, k, rt).vectorize(lane).unroll(k)`),
  plus a vectorized `(taps % width) / lanes` cleanup update and a scalar
  `taps % lanes` tail.
- **Polynomial / Farrow kernels**: Transpose the reduction to accumulate one
  SIMD chain per polynomial power `k = 0..P-1` (`part(lane, k, o) += coef(t, k, subphase) * x(...)`),
  sharing one `x` vector load across `P` independent FMA chains, then evaluate
  Estrin's polynomial once per output outside the tap loop. If reassociation
  between single and packed paths causes 1-ULP drift, wrap only the scalar
  post-loop combination in `Halide::strict_float(...)`.

## 4. Division-Free Indexing and Metal 32-Bit Cleanliness

- Runtime `div_round_to_zero` / `mod_round_to_zero` by a dynamic buffer extent
  emits hardware `idiv` (~13–26 cycles each) and blocks vectorization.
- For bounded positive divisors `p` (such as polyphase count `1 <= p <= 4096`)
  and 31-bit dividends `0 <= x <= INT32_MAX`:
  - Precompute `(uint32_t magic, int32_t shift)` on the host using standard
    `uint64_t` and `std::bit_width` / `std::has_single_bit`.
  - Compute the upper 32-bit product via `(cast<uint64_t>(a) * cast<uint64_t>(b)) >> 32`
    on CPU, CUDA, and OpenCL, and via a four-16-bit-digit `uint32_t` split when
    `target.has_feature(Target::Metal)` so generated Metal shaders contain zero
    `double` (`float64`) or 64-bit integer (`long`/`ulong`) types.
- For boundary reflection or periodic wrap where overhangs are bounded by
  `kMaxTaps / 2`, replace `% period` with a bounded shift-subtract helper so
  boundary handling also remains division-free.

## 5. Hoisting Metadata and Lifting `varlen` Guards

- Do not inline complex index/sequence `Expr`s directly into multiple reduction
  stages; Halide will duplicate them across every producer and inside tap loops.
- Store per-output `(center, relCenter, seqStart, seqLen, row, ...)` in a
  `Tuple` `Func` `meta(o)` scheduled `compute_at(out, oi)`.
- Keep `RDom::where(...)` predicates as **pure expressions** (do not reference a
  `Func` call inside `RDom::where`), allowing Halide's loop-invariant code
  motion to lift `activeFast` / `activeEdge` above the inner tap loop in both
  single and `varlen` kernels.
- Use `unsafe_promise_clamped(idx, 0, extent - 1)` inside provably in-bounds
  interior loops to prevent per-lane `clamp` instructions, and **always** verify
  CPU targets (`AVX2+FMA` and two-lane `SSE2` / `NEON`) with
  `-check_unsafe_promises` (CPU only; upstream Halide GPU backends do not
  implement `halide_error_requirement_failed` with `-user_context`):
  - On two-lane CPU targets (`lanes == 2`), guard single-element residuals with
    `select` and `clamp(...)` instead of `RDom(0, extent % lanes)` with
    `unsafe_promise_clamped` so Halide does not fold the one-trip loop and hoist
    unchecked loads above the odd-count guard.
  - When widening `float32` inputs to `float64` in a `strict_float` recurrence,
    define an inlined `Func` (`rerunSample(n) = cast<AccT>(x(n))`) ahead of
    `strict_float` so two-lane parallel closure lowering does not drop the
    checked index binding.

## 6. Host Memory, Caches, and Residency

- Validate total packed `varlen` output length `<= INT32_MAX` before resizing
  any scratch vector or output buffer.
- Cap `thread_local` host scratch retention (for example `4 * 1024 * 1024`
  elements), falling back to call-local vectors above the cap so large calls or
  exceptions never retain excessive thread memory. Borrow zero-copy `Buffer`
  views on CPU (`set_host_dirty()`) and copy into owned `Buffer` descriptors
  for asynchronous/device uploads on GPU.
- Use bounded O(1)-splice `std::list` LRU caches (for example 8 entries per
  sample type) returning per-call `Halide::Runtime::Buffer<T>` descriptors that
  share immutable host storage (`set_host_dirty()`) without leaking GPU device
  state across calls.
