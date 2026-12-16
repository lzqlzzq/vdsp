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
with the signal extent. The single-sequence allocating path retains ownership
of its padded storage. The in-place functions write the original allocation
and return a reference to the input. They can use scratch space. The cutoff
can overlap the signal. An in-place call consumes the cutoff before writeback
and can overwrite it.

## Coefficients and state

The global chunk index is `floor(n / chunkSize)`. Each chunk uses the geometric
mean of its cutoff values. Coefficient design clamps this mean to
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
the recurrence from its boundary state.

For varlen calls, supply strictly increasing sequence starts beginning at
zero, with the last start below the signal length. The chunk grid spans the
whole packed signal. A start inside a chunk splits it into pieces. Each piece
gets its own mean cutoff. State resets exactly at each sequence start. Multiple
starts per chunk and single-sample sequences are supported.

## Precision and device residency

CPU accepts float and double signals and uses double recursion. GPU accepts
float signals and uses float recursion. Both use host double coefficient
design and boundary scans. The CPU reference tests typically require relative
RMS error below 1e-12 for double and 1e-6 for float. GPU test cases at 48 kHz,
Q near 0.707 and cutoffs from 200 to 3000 Hz use 1e-4. These thresholds apply
to the tested cases. Very low cutoffs and high Q can increase float recursion
error.

Supply a current host signal for CPU or a current device signal on the
selected GPU. Every backend reads the full cutoff on the host. GPU execution
transfers coefficients, indices, piece end states and chunk boundary states
internally. Varlen sample-to-piece indices scale with the signal length.
Device work completes before return. The caller moves the output to the host
when needed.

Invalid inputs, unsupported combinations and stale copies raise
`std::invalid_argument`. Compilation, execution or synchronization failures
raise `std::runtime_error`. An execution failure can partially modify an
in-place output. Independent calls may run concurrently. Callers synchronize
shared writable storage and maintain dirty flags on aliases.
