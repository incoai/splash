#include "ops/LatentRotation.hpp"

#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace splash::ops {

void LatentRotation::addQuery(metal::CommandGraph &graph, metal::MetalBuffer queries, metal::MetalBuffer frequencies,
                              metal::MetalBuffer positions, uint32_t vectors, uint32_t width, uint32_t pairs,
                              uint32_t rows) {
  if (!rows || !vectors || !width || width % 64 || width > LATENT_ROTATION_MAX_WIDTH || pairs > width / 2)
    throw std::invalid_argument("invalid query rotation shape");
  requireBytes(queries, uint64_t{rows} * vectors * width * sizeof(uint16_t), "query rotation input");
  if (!pairs) return;
  requireBytes(frequencies, uint64_t{pairs} * sizeof(float), "query rotation frequencies");
  requireBytes(positions, uint64_t{rows} * sizeof(uint32_t), "query rotation positions");
  const LatentRotationParams params{rows, vectors, width, pairs, 0, LATENT_ROUND_NONE, 0, 0.0F};
  graph.add("latent_query_rotate", {std::move(queries), std::move(frequencies), std::move(positions)},
            params, {rows, vectors, 1}, {32, 1, 1});
}

void LatentRotation::add(metal::CommandGraph &graph, metal::MetalBuffer input, bool floatInput,
                         metal::MetalBuffer norm, metal::MetalBuffer frequencies, metal::MetalBuffer positions,
                         metal::MetalBuffer output, LatentRotationShape shape, uint32_t rows,
                         metal::MetalBuffer normalized) {
  // Each lane holds whole pairs of a vector's values, and a rounding block
  // whole lanes or a lane whole blocks.
  const uint32_t perLane = shape.width / 32;
  if (!rows || !shape.vectors || !shape.width || shape.width % 64 || shape.width > LATENT_ROTATION_MAX_WIDTH ||
      2 * shape.ropePairs > shape.width)
    throw std::invalid_argument("invalid latent rotation shape");
  const uint32_t block = shape.rounding == LatentRounding::Fp4E4m3Scale ? 16 : 32;
  if (shape.rounding != LatentRounding::None && perLane % block && block % perLane)
    throw std::invalid_argument("a latent rotation's rounding blocks do not fit its lanes");
  const uint64_t values = uint64_t{rows} * shape.vectors * shape.width;
  requireBytes(input, values * (floatInput ? sizeof(float) : sizeof(uint16_t)), "latent rotation input");
  if (shape.normalize) requireBytes(norm, uint64_t{shape.width} * sizeof(float), "latent rotation norm");
  requireBytes(frequencies, uint64_t{shape.ropePairs} * sizeof(float), "latent rotation frequencies");
  requireBytes(positions, uint64_t{rows} * sizeof(uint32_t), "latent rotation positions");
  requireBytes(output, values * sizeof(uint16_t), "latent rotation output");
  const LatentRotationParams params{rows,
                                    shape.vectors,
                                    shape.width,
                                    shape.ropePairs,
                                    shape.inverse ? 1u : 0u,
                                    static_cast<uint32_t>(shape.rounding),
                                    shape.normalize ? 1u : 0u,
                                    shape.normEpsilon};
  // An unnormalized rotation binds its frequencies in the norm's slot.
  metal::MetalBuffer weights = shape.normalize ? std::move(norm) : frequencies;
  if (normalized) {
    if (!floatInput || !shape.normalize)
      throw std::invalid_argument("saving normalized values requires normalization of fp32 input");
    requireBytes(normalized, values * sizeof(uint16_t), "normalized latent rotation output");
    graph.add("latent_rotation_normalized_f32",
              {std::move(input), std::move(weights), std::move(frequencies), std::move(positions),
               std::move(output), std::move(normalized)},
              params, {rows, shape.vectors, 1}, {32, 1, 1});
    return;
  }
  graph.add(floatInput ? "latent_rotation_f32" : "latent_rotation_bf16",
            {std::move(input), std::move(weights), std::move(frequencies), std::move(positions), std::move(output)},
            params, {rows, shape.vectors, 1}, {32, 1, 1});
}

bool LatentRotation::addAhead(metal::CommandGraph &graph, metal::MetalBuffer input, bool floatInput,
                              metal::MetalBuffer norm, metal::MetalBuffer frequencies, metal::MetalBuffer positions,
                              metal::MetalBuffer output, LatentRotationShape shape, uint32_t rows,
                              metal::MetalBuffer normalized) {
  if (!floatInput || shape.ropePairs != LATENT_NORMS_PAIRS) return false;
  const bool saves = static_cast<bool>(normalized);
  const auto is = [&](uint32_t width, LatentRounding rounding, bool normalize) {
    return shape.width == width && shape.rounding == rounding && shape.normalize == normalize;
  };
  const char *kernel = nullptr;
  if (saves && is(LATENT_ATTENTION_DIM, LatentRounding::Fp4E4m3Scale, true))
    kernel = "latent_rotation_ahead_group";
  else if (!saves && is(LATENT_ATTENTION_DIM, LatentRounding::Fp8, false))
    kernel = "latent_rotation_ahead_back";
  else if (!saves && is(LATENT_NORMS_INDEX_WIDTH, LatentRounding::Fp4Pow2Scale, false))
    kernel = "latent_rotation_ahead_index_query";
  else if (!saves && is(LATENT_NORMS_INDEX_WIDTH, LatentRounding::Fp4Pow2Scale, true))
    kernel = "latent_rotation_ahead_index_key";
  if (!kernel) return false;
  if (!rows || !shape.vectors) throw std::invalid_argument("invalid latent rotation shape");
  const uint64_t values = uint64_t{rows} * shape.vectors * shape.width;
  requireBytes(input, values * sizeof(float), "latent rotation input");
  if (shape.normalize) requireBytes(norm, uint64_t{shape.width} * sizeof(float), "latent rotation norm");
  requireBytes(frequencies, uint64_t{shape.ropePairs} * sizeof(float), "latent rotation frequencies");
  requireBytes(positions, uint64_t{rows} * sizeof(uint32_t), "latent rotation positions");
  requireBytes(output, values * sizeof(uint16_t), "latent rotation output");
  const LatentRotationAheadParams params{{rows, shape.vectors, shape.width, shape.ropePairs, shape.inverse ? 1u : 0u,
                                          static_cast<uint32_t>(shape.rounding), shape.normalize ? 1u : 0u,
                                          shape.normEpsilon},
                                         0};
  // An unnormalized rotation binds its frequencies in the norm's slot.
  metal::BufferList buffers{std::move(input), shape.normalize ? std::move(norm) : frequencies, frequencies,
                            std::move(positions), std::move(output)};
  if (saves) {
    requireBytes(normalized, values * sizeof(uint16_t), "normalized latent rotation output");
    buffers.push_back(std::move(normalized));
  }
  graph.add(kernel, std::move(buffers), params, {rows, shape.vectors, 1}, {32, 1, 1});
  return true;
}

void LatentNorms::add(metal::CommandGraph &graph, const Vectors *vectors, const KeyLists *lists) {
  if (!vectors && !lists) throw std::invalid_argument("latent norms without a job");
  LatentNormsParams params{};
  params.first_job = vectors ? LATENT_NORMS_WINDOW : LATENT_NORMS_KEYS;
  params.window_width = LATENT_ATTENTION_DIM;
  params.query_width = LATENT_NORMS_QUERY_WIDTH;
  if (vectors) {
    const uint64_t rows = vectors->rows;
    if (!rows) throw std::invalid_argument("latent norms of no rows");
    requireBytes(vectors->kv, rows * LATENT_ATTENTION_DIM * sizeof(uint16_t), "latent norms kv");
    requireBytes(vectors->kvNorm, uint64_t{LATENT_ATTENTION_DIM} * sizeof(float), "latent norms kv norm");
    requireBytes(vectors->frequencies, uint64_t{LATENT_NORMS_PAIRS} * sizeof(float), "latent norms frequencies");
    requireBytes(vectors->positions, rows * sizeof(uint32_t), "latent norms positions");
    requireBytes(vectors->latents, rows * LATENT_ATTENTION_DIM * sizeof(uint16_t), "latent norms latents");
    requireBytes(vectors->query, rows * LATENT_NORMS_QUERY_WIDTH * sizeof(uint16_t), "latent norms query");
    requireBytes(vectors->queryNorm, uint64_t{LATENT_NORMS_QUERY_WIDTH} * sizeof(float), "latent norms query norm");
    requireBytes(vectors->normalizedQuery, rows * LATENT_NORMS_QUERY_WIDTH * sizeof(uint16_t),
                 "latent norms normalized query");
    params.rows = vectors->rows;
    params.norm_epsilon = vectors->normEpsilon;
  }
  bool limited = false;
  if (lists) {
    const LatentAttention::SplitKeys &keys = lists->keys;
    const uint64_t rows = lists->rows;
    if (!rows || !keys.window || keys.ring < keys.window ||
        (lists->selectedStride && lists->selectedStride != LATENT_NORMS_SELECTED) ||
        lists->keyStride < uint64_t{keys.window} + lists->selectedStride)
      throw std::invalid_argument("invalid latent norms key lists");
    limited = static_cast<bool>(keys.limits);
    requireBytes(lists->positions, rows * sizeof(uint32_t), "latent norms key positions");
    requireBytes(lists->selected, rows * LATENT_NORMS_SELECTED * sizeof(uint32_t), "latent norms selected groups");
    requireBytes(lists->indices, rows * lists->keyStride * sizeof(uint32_t), "latent norms key indices");
    requireBytes(lists->counts, rows * sizeof(uint32_t), "latent norms key counts");
    if (limited) requireBytes(keys.limits, (uint64_t{keys.lane} + 1) * sizeof(uint32_t), "latent norms row limits");
    params.keys = {lists->rows,    keys.window, keys.ring,  lists->selectedStride, lists->keyStride,
                   keys.committed, 1,           keys.ratio, limited ? 1u : 0u,     keys.lane};
  }
  // A job the dispatch does not have binds positions in its buffers' place,
  // untouched, and lists without limits read positions' first word, unused.
  const metal::MetalBuffer &unused = vectors ? vectors->positions : lists->positions;
  const auto vector = [&](metal::MetalBuffer Vectors::*buffer) { return vectors ? vectors->*buffer : unused; };
  const auto list = [&](metal::MetalBuffer KeyLists::*buffer) { return lists ? lists->*buffer : unused; };
  graph.add("latent_decode_norms",
            {vector(&Vectors::kv), vector(&Vectors::kvNorm), vector(&Vectors::frequencies),
             vector(&Vectors::positions), vector(&Vectors::latents), vector(&Vectors::query),
             vector(&Vectors::queryNorm), vector(&Vectors::normalizedQuery), list(&KeyLists::positions),
             list(&KeyLists::selected), list(&KeyLists::indices), list(&KeyLists::counts),
             limited ? lists->keys.limits : unused},
            params,
            {vectors && lists ? LATENT_NORMS_JOBS : vectors ? LATENT_NORMS_KEYS : 1u,
             std::max(params.rows, params.keys.rows), 1},
            {32, 1, 1});
}

} // namespace splash::ops
