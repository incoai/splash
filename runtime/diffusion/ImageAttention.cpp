#include "diffusion/ImageAttention.hpp"

#include "diffusion/Block.hpp"
#include "diffusion/Operators.hpp"
#include "diffusion/StoredWeights.hpp"
#include "metal/abi/Diffusion.h"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace splash::diffusion {
namespace {

using metal::BufferStorage;
using metal::MetalBuffer;

// The places whose scores are kept at once, whole tiles of rows: 64 MB of
// them over the 16,384 places of a picture of 2048 x 2048 pixels.
constexpr uint32_t kPartPlaces = 16 * DIFFUSION_TILE_ROWS;
// Of the mean square of a pixel: nothing but zeros is as small.
constexpr float kEpsilon = 1e-24f;

// Rows [place][channel], bf16, of an image normalized in groups of channels.
void addGroupedRows(metal::CommandGraph &graph, const Images &image, uint32_t places, uint32_t channels,
                    const Norm &norm, const MetalBuffer &rows) {
  ops::requireBytes(image.values, uint64_t{places} * channels * sizeof(float), "image");
  ops::requireBytes(rows, uint64_t{places} * channels * 2, "image rows");
  graph.add("diffusion_image_rows", {image.values, image.statistics, norm.scale, norm.shift, rows},
            DiffusionImageParams{.channels = channels, .height = 1, .width = places},
            {tiles(channels, DIFFUSION_TILE_OUTPUTS), tiles(places, DIFFUSION_IMAGE_POINT_COLUMNS), 1},
            {DIFFUSION_IMAGE_POINT_COLUMNS * 32, 1, 1});
}

} // namespace

ImageAttention::ImageAttention(metal::MetalBackend &backend, const model::SafetensorsCheckpoint &checkpoint,
                               const ImageAttentionSource &source)
    : backend_(&backend), channels_(source.queries.count), modulation_(plainModulation(backend, channels_)) {
  if (source.kind == Norm::Kind::Groups) groups_ = loadGroupNorm(backend, checkpoint, source.norm, channels_);
  else sizes_ = loadBf16(backend, checkpoint, source.norm + ".gamma");
  // The weights of a projection of all channels to as many.
  const auto weights = [&](const OutputRange &range) {
    const model::SourceTensor &stored = floatTensor(checkpoint, range.module + ".weight");
    const uint64_t each = uint64_t{range.count} * channels_, first = uint64_t{range.first} * channels_;
    if (range.count != channels_ || stored.shape.size() < 2 || stored.shape[1] != channels_ ||
        stored.shape[0] < range.first + range.count)
      throw std::runtime_error(range.module + " does not hold an image attention's " + std::to_string(channels_) +
                               " channels");
    const ValuePiece piece{&stored, ValueType::Bf16, first, each};
    return loadPieces(backend, std::span(&piece, 1), range.module);
  };
  const auto bias = [&](const OutputRange &range) {
    const std::vector<float> values = loadTensor(checkpoint, range.module + ".bias", {0}).values;
    return std::vector<float>(values.begin() + range.first, values.begin() + range.first + range.count);
  };
  const auto projection = [&](const OutputRange &range) {
    return ProjectionWeights{channels_, channels_, weights(range), {},
                             uploadFloats(backend, bias(range), "image attention bias")};
  };
  queries_ = projection(source.queries);
  keys_ = projection(source.keys);
  values_ = weights(source.values);
  // A row's shares add up to 1, so what the bias adds to its values is the same for all.
  std::vector<float> outputBias(channels_);
  loadMap(checkpoint, source.output.module, channels_, channels_)
      .apply(bias(source.values).data(), 1, outputBias.data());
  output_ = {channels_, channels_, weights(source.output), {},
             uploadFloats(backend, outputBias, "image attention bias")};
}

uint32_t ImageAttention::parts(uint32_t places) noexcept { return tiles(places, kPartPlaces); }

ImageAttention::Rows ImageAttention::addRows(metal::CommandGraph &graph, const Images &image, uint32_t places) const {
  // The places are the rows of one product and, in whole tiles of outputs, the
  // columns of another: those past the last hold zeros.
  const uint32_t stride = tiles(places, DIFFUSION_TILE_OUTPUTS) * DIFFUSION_TILE_OUTPUTS;
  const uint64_t rowBytes = uint64_t{channels_} * 2;
  const auto allocate = [&](uint64_t bytes, BufferStorage storage = BufferStorage::Private) {
    return backend_->allocateBuffer(bytes, storage, "image attention");
  };
  const MetalBuffer rows = allocate(stride * rowBytes, BufferStorage::Shared);
  const Rows result{.image = image,
                    .places = places,
                    .classes = allocate(uint64_t{places} * sizeof(RowClass), BufferStorage::Shared),
                    .queries = allocate(stride * rowBytes),
                    .keys = allocate(stride * rowBytes),
                    .values = allocate(stride * rowBytes),
                    .scores = allocate(uint64_t{kPartPlaces} * stride * sizeof(float)),
                    .shares = allocate(uint64_t{kPartPlaces} * stride * 2),
                    .attended = allocate(kPartPlaces * rowBytes)};
  std::memset(result.classes.contents(), 0, result.classes.sizeBytes());
  std::memset(rows.contents(), 0, rows.sizeBytes());

  if (groups_.kind == Norm::Kind::Groups)
    addGroupedRows(graph, image, places, channels_, groups_, rows);
  else
    addNormalizedRows(graph, image.values, sizes_, kEpsilon, false, {modulation_, result.classes}, queries_, {rows, {}},
                      places);
  addValues(graph, {queries_, {rows, {}}, places}, result.queries);
  addValues(graph, {keys_, {rows, {}}, places}, result.keys);
  // The values turned over, [channel][place]: their weights are the rows here, and the places the weights.
  const ProjectionWeights turned{stride, channels_, rows, {}, {}};
  addValues(graph, {turned, {values_, {}}, channels_}, result.values);
  return result;
}

void ImageAttention::addPart(metal::CommandGraph &graph, const Rows &rows, uint32_t part) const {
  const uint32_t stride = tiles(rows.places, DIFFUSION_TILE_OUTPUTS) * DIFFUSION_TILE_OUTPUTS,
                 first = part * kPartPlaces, count = std::min(kPartPlaces, rows.places - first);
  const auto partOf = [&](const MetalBuffer &buffer, uint64_t bytes, uint32_t held) {
    return backend_->view(buffer, first * bytes, held * bytes);
  };
  const ProjectionWeights scores{stride, channels_, rows.keys, {}, {}}, attend{channels_, stride, rows.values, {}, {}};
  addSums(graph, {scores, {partOf(rows.queries, uint64_t{channels_} * 2, paddedRows(count)), {}}, count}, rows.scores);
  graph.add("diffusion_shares", {rows.scores, rows.shares},
            DiffusionSharesParams{rows.places, stride, 1.0f / std::sqrt(static_cast<float>(channels_))},
            {count, 1, 1});
  addValues(graph, {attend, {rows.shares, {}}, count}, rows.attended);
  addGatedResidual(graph, {output_, {rows.attended, {}}, count}, {modulation_, rows.classes},
                   partOf(rows.image.values, uint64_t{channels_} * sizeof(float), count));
}

void ImageAttention::add(metal::CommandGraph &graph, const Images &image, uint32_t places) const {
  const Rows rows = addRows(graph, image, places);
  for (uint32_t part = 0; part < parts(places); ++part) addPart(graph, rows, part);
}

} // namespace splash::diffusion
