#include "pipeline.hpp"

namespace {
class BiquadGenerator : public Halide::Generator<BiquadGenerator> {
public:
    GeneratorParam<Halide::Type> sample_type{"sample_type", Halide::Float(32)};
    GeneratorParam<bool> varlen{"varlen", false}, gather{"gather", false};
    Input<Buffer<>> x{"x", 1}, cutOff{"cutOff", 1};
    Input<Buffer<int32_t>> chunkStart{"chunkStart", 1}, chunkLen{"chunkLen", 1};
    Input<Buffer<uint8_t>> chunkReset{"chunkReset", 1};
    Input<Buffer<int32_t>> crossIndex{"crossIndex", 1}, pieceStart{"pieceStart", 1},
        pieceLen{"pieceLen", 1}, crossChunk{"crossChunk", 1},
        crossLastPiece{"crossLastPiece", 1};
    Input<Buffer<int32_t>> crossPiece{"crossPiece", 2};
    Input<double> sf{"sf"}, Q{"Q"};
    Input<int32_t> chunkSize{"chunkSize"};
    Input<uint32_t> chunkMagic{"chunkMagic"};
    Input<int32_t> chunkShift{"chunkShift"}, numChunks{"numChunks"},
        numCross{"numCross"}, numPieces{"numPieces"}, biquadType{"biquadType"};
    Output<Buffer<>> output{"output"};

    void configure() {
        x.set_type(sample_type); cutOff.set_type(sample_type);
        output.set_type(sample_type);
        output.set_dimensions(gather ? 1 : 2);
    }

    template<typename T, typename AccT, bool Varlen, bool Gather>
    void build() {
        vdsp::detail::PipelineInputs in;
        in.x = x; in.cutOff = cutOff;
        in.chunkStart = chunkStart; in.chunkLen = chunkLen;
        in.chunkReset = chunkReset; in.crossIndex = crossIndex;
        in.pieceStart = pieceStart; in.pieceLen = pieceLen;
        in.crossChunk = crossChunk; in.crossLastPiece = crossLastPiece;
        in.crossPiece = crossPiece;
        in.chunkMagic = chunkMagic; in.chunkShift = chunkShift;
        in.sf = sf; in.Q = Q; in.chunkSize = chunkSize; in.numChunks = numChunks;
        in.numCross = numCross; in.numPieces = numPieces; in.biquadType = biquadType;
        auto graph = vdsp::detail::buildAlgorithm<T, AccT, Varlen, Gather>(get_target(), in);
        if (get_target().has_gpu_feature())
            vdsp::detail::scheduleGpu<T, AccT, Varlen, Gather>(graph, get_target());
        else vdsp::detail::scheduleCpu<T, AccT, Varlen, Gather>(graph, get_target());
        output = graph.out;
    }

    template<typename T, typename AccT>
    void buildMode() {
        if (varlen) build<T, AccT, true, true>();
        else if (gather) build<T, AccT, false, true>();
        else build<T, AccT, false, false>();
    }

    void generate() {
        if (varlen && !gather) throw std::invalid_argument("varlen requires gather");
        if (sample_type == Halide::Float(64)) {
            if (get_target().has_gpu_feature())
                throw std::invalid_argument("GPU biquad supports float only");
            buildMode<double, double>();
        } else if (sample_type == Halide::Float(32)) {
            if (get_target().has_gpu_feature()) buildMode<float, float>();
            else buildMode<float, double>();
        } else throw std::invalid_argument("biquad supports float/double only");
    }
};
}  // namespace
HALIDE_REGISTER_GENERATOR(BiquadGenerator, vdsp_biquad)
