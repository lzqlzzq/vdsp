# Blockwise RBJ biquad

Include `<vdsp/biquad.hpp>`. AOT and JIT share the same algorithm and API.

## Inputs and outputs

Provide nonempty, contiguous, zero-based 1D buffers for the signal and cutoff.
Both buffers must have the same length and element type. Every cutoff value
is a finite positive frequency in Hz. The sample rate in Hz and Q must also
be finite and positive. Choose LowPass or HighPass. The chunk size must be
in [1, INT32_MAX - 1]. A size larger than the signal gives one chunk.
The padded extent must fit a signed 32-bit index.

Each call starts with zero state. The allocating functions return a 1D buffer
with the signal extent. A direct result retains ownership of its padded
storage. The in-place functions write the original allocation
and return a reference to the input. They can use scratch space. The cutoff
can overlap the signal. An in-place call consumes the cutoff before writeback
and can overwrite it.

## Coefficients and state

The global chunk index is `floor(n / chunkSize)`. Each chunk uses the geometric
mean of its cutoff values. The logarithm uses a lower bound of `1e-30` Hz
per sample. Coefficient design clamps the resulting mean to
`[sf * 1e-9, sf * 0.5 * (1 - 1e-6)]` and applies the RBJ equations.
Changing the chunk size changes the filter's response.

The transposed direct-form II recurrence computes the output and next state.

```
y       = b0*x + d1
d1_next = b1*x - a1*y + d2
d2_next = b2*x - a2*y
```

Each chunk yields an affine map of its entering state to its final state.
A double-precision scan computes the boundary states. Each chunk then runs
the recurrence from its boundary state. This pass temporarily stores the two
state values in the last two output slots of each padded chunk. It writes
the actual outputs there at the end. A one-sample chunk uses only one slot.

For varlen calls, supply strictly increasing sequence starts beginning at
zero, with the last start below the signal length. The chunk grid spans the
whole packed signal. A start inside a chunk splits it into pieces. Each piece
gets its own mean cutoff. State resets exactly at each sequence start. Multiple
starts per chunk and single-sample sequences are supported.

When all starts lie on chunk boundaries, the scan applies a reset mask.
The fixed-length and aligned varlen paths use the same kernels. Both omit
crossing tables and piece processing. Allocating calls use the direct kernel.
CPU double and GPU float write the recurrence into the output allocation.
CPU float stages the recurrence in double until conversion. The public
descriptor exposes only the valid samples.

A start inside a chunk requires a separate row for that crossing chunk.
The last piece supplies its outgoing state. A final gather selects the
regular or crossing row for each sample. All in-place calls stage results
and use a final gather, including aligned varlen calls. This keeps input
reads separate from writes to aliased storage.

## Precision and device residency

CPU accepts float and double signals and uses double recursion. GPU accepts
float signals and uses float recursion. Both use host double coefficient
design and boundary scans. The CPU reference tests typically require relative
RMS error below 1e-12 for double and 1e-6 for float. GPU test cases at 48 kHz,
Q near 0.707 and cutoffs from 200 to 3000 Hz use 1e-4. These thresholds apply
to the tested cases. At very low cutoffs, cancellation in the low-pass
numerator `1 - cos(w0)` can amplify small changes in the geometric mean.
High Q can increase sensitivity to recursion error. Even in double precision
these cases can exceed the standard test thresholds.

The host processes complete tiles of 64 cutoffs in double precision. For a
varying tile, SIMD lanes multiply normalized mantissas and sum binary
exponents. The combined mantissa product is below `2^64`. This avoids
overflow and underflow from multiplying raw cutoff values. A uniform tile
reuses one logarithm and adds it in sample order. A partial tile uses only
its valid samples. The logarithm uses an Estrin evaluation of the odd series
for `2 * atanh(u)` through degree 19 and a split `ln(2)` constant.
Grouping and target arithmetic can change rounding relative to a serial
`std::log` sum.

Supply a current host signal for CPU or a current device signal on the
selected GPU. Every backend reads the full cutoff on the host. GPU execution
transfers coefficients, indices, piece end states and chunk boundary states
internally as needed. For a signal of length `N` with `K > 0` crossing
chunks, the varlen sample-to-piece table has `K * min(chunkSize, N)`
entries. The crossing output uses the same shape. Both can reach the padded
signal length when every chunk crosses a sequence boundary.

Device work completes before return. The caller moves the output to the host
when needed.

Invalid inputs, unsupported combinations and stale copies raise
`std::invalid_argument`. Compilation, execution or synchronization failures
raise `std::runtime_error`. An execution failure can partially modify an
in-place output. Independent calls may run concurrently. Callers synchronize
shared writable storage and maintain dirty flags on aliases.
