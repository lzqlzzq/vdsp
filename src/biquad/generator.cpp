#include "pipeline.hpp"

namespace {
class BiquadGenerator : public Halide::Generator<BiquadGenerator> {
public:
    GeneratorParam<Halide::Type> sample_type{"sample_type", Halide::Float(32)};
    GeneratorParam<bool> varlen{"varlen", false}, gather{"gather", false};
    Input<Buffer<>> x{"x", 1}, cutOff{"cutOff", 1};
    Input<Buffer<int32_t>> chunkStart{"chunkStart", 1}, chunkLen{"chunkLen", 1};
    Input<Buffer<uint8_t>> chunkReset{"chunkReset", 1};
    Input<Buffer<int32_t>> *crossIndexInput = nullptr;
    Input<Buffer<int32_t>> *pieceStartInput = nullptr;
    Input<Buffer<int32_t>> *pieceLenInput = nullptr;
    Input<Buffer<int32_t>> *crossChunkInput = nullptr;
    Input<Buffer<int32_t>> *crossLastPieceInput = nullptr;
    Input<Buffer<int32_t>> *crossPieceInput = nullptr;
    Input<int32_t> *numCrossInput = nullptr;
    Input<int32_t> *numPiecesInput = nullptr;
    Input<double> sf{"sf"}, Q{"Q"};
    Input<int32_t> chunkSize{"chunkSize"};
    Input<uint32_t> chunkMagic{"chunkMagic"};
    Input<int32_t> chunkShift{"chunkShift"}, numChunks{"numChunks"}, biquadType{"biquadType"};
    Output<Buffer<>> output{"output"};

    void configure() {
        if (varlen) {
            crossIndexInput = add_input<Buffer<int32_t>>("crossIndex", 1);
            pieceStartInput = add_input<Buffer<int32_t>>("pieceStart", 1);
            pieceLenInput = add_input<Buffer<int32_t>>("pieceLen", 1);
            crossChunkInput = add_input<Buffer<int32_t>>("crossChunk", 1);
            crossLastPieceInput = add_input<Buffer<int32_t>>("crossLastPiece", 1);
            crossPieceInput = add_input<Buffer<int32_t>>("crossPiece", 2);
            numCrossInput = add_input<int32_t>("numCross");
            numPiecesInput = add_input<int32_t>("numPieces");
        }
        x.set_type(sample_type);
        cutOff.set_type(sample_type);
        output.set_type(sample_type);
        output.set_dimensions(gather ? 1 : 2);
    }

    template<typename T, typename AccT, bool Varlen, bool Gather> void build() {
        if constexpr (Varlen) {
            struct Inputs {
                Input<Buffer<>> &x, &cutOff;
                Input<Buffer<int32_t>> &chunkStart, &chunkLen;
                Input<Buffer<uint8_t>> &chunkReset;
                Input<double> &sf, &Q;
                Input<int32_t> &chunkSize;
                Input<uint32_t> &chunkMagic;
                Input<int32_t> &chunkShift, &numChunks, &biquadType;
                Input<Buffer<int32_t>> &crossIndex, &pieceStart, &pieceLen, &crossChunk,
                    &crossLastPiece, &crossPiece;
                Input<int32_t> &numCross, &numPieces;
            } in{x,
                 cutOff,
                 chunkStart,
                 chunkLen,
                 chunkReset,
                 sf,
                 Q,
                 chunkSize,
                 chunkMagic,
                 chunkShift,
                 numChunks,
                 biquadType,
                 *crossIndexInput,
                 *pieceStartInput,
                 *pieceLenInput,
                 *crossChunkInput,
                 *crossLastPieceInput,
                 *crossPieceInput,
                 *numCrossInput,
                 *numPiecesInput};
            output = vdsp::halide::biquad::buildPipeline<T, AccT, true, Gather>(get_target(), in).out;
        } else {
            output =
                vdsp::halide::biquad::buildPipeline<T, AccT, false, Gather>(get_target(), *this).out;
        }
    }

    template<typename T, typename AccT> void buildMode() {
        if (varlen)
            build<T, AccT, true, true>();
        else if (gather)
            build<T, AccT, false, true>();
        else
            build<T, AccT, false, false>();
    }

    void generate() {
        if (varlen && !gather) throw std::invalid_argument("varlen requires gather");
        if (sample_type == Halide::Float(64)) {
            if (get_target().has_gpu_feature())
                throw std::invalid_argument("GPU biquad supports float only");
            buildMode<double, double>();
        } else if (sample_type == Halide::Float(32)) {
            if (get_target().has_gpu_feature())
                buildMode<float, float>();
            else
                buildMode<float, double>();
        } else
            throw std::invalid_argument("biquad supports float/double only");
    }
};
}  // namespace
HALIDE_REGISTER_GENERATOR(BiquadGenerator, vdsp_biquad)
