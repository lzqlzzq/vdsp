#include <vdsp/vdsp.hpp>

#include <cmath>
#include <cstdio>

int main() {
    vdsp::PackedBuffer<float> batch{{1, 2, 3}, {4}, {5, 6}};
    auto y = vdsp::iir::preemphasis(batch);
    for (auto start : y.indices()) {
        std::printf("Sequence at %zu starts with %.1f\n", start, y.buffer()[start]);
        if (y.buffer()[start] != batch.buffer()[start]) return 1;
    }
    vdsp::iir::deemphasis_(y);
    for (std::size_t i = 0; i < y.size(); ++i)
        if (std::abs(y.buffer()[i] - batch.buffer()[i]) >= 1e-6f) return 1;
    return 0;
}
