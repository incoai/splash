#include "model/FitqCheckpoint.hpp"

#include "Checked.hpp"
#include "model/WeightStore.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace splash::model {
namespace {

uint64_t matrixWords(const FitqMatrix &matrix, uint32_t rows) {
  return uint64_t{rows / 16} * (matrix.columns / 16) * matrix.code;
}

std::span<uint8_t> bytes(void *data, size_t size) { return {static_cast<uint8_t *>(data), size}; }

// FITQ stores one tile's words together. The Metal tile reads corresponding
// words from four adjacent tiles, so reorder one tile row at a time.
void writeTiles(const FitqMatrix &matrix, uint32_t first, uint32_t rows, std::span<uint32_t> destination) {
  const uint32_t tiles = matrix.columns / 16, code = matrix.code;
  std::vector<uint32_t> row(uint64_t{tiles} * code);
  const size_t rowBytes = row.size() * sizeof(uint32_t);
  for (uint32_t i = 0; i < rows / 16; ++i) {
    matrix.words.read(uint64_t{first / 16 + i} * rowBytes, bytes(row.data(), rowBytes));
    const auto out = destination.subspan(i * row.size(), row.size());
    for (uint32_t tile = 0; tile < tiles; tile += TRELLIS_TILE_STRIDE)
      for (uint32_t word = 0; word < code; ++word)
        for (uint32_t lane = 0; lane < TRELLIS_TILE_STRIDE; ++lane)
          out[tile * code + word * TRELLIS_TILE_STRIDE + lane] = row[(tile + lane) * code + word];
  }
}

} // namespace

FitqExpertImage planFitqExperts(std::span<const FitqMatrix> matrices, uint32_t first, uint32_t rows) {
  if (matrices.empty() || matrices.size() > UINT32_MAX || !rows || rows % TRELLIS_OUTPUT_BLOCK ||
      first % TRELLIS_OUTPUT_BLOCK)
    throw WeightStoreError("invalid FITQ expert image slice");
  const FitqMatrix &shape = matrices.front();
  const auto count = static_cast<uint32_t>(matrices.size());
  uint64_t words = count > 1 ? trellis_expert_table_bytes(count) / sizeof(uint32_t) : 0;
  for (const FitqMatrix &matrix : matrices) {
    if (matrix.kind != FitqMatrixKind::Packed || matrix.rows != shape.rows || matrix.columns != shape.columns ||
        matrix.columns < 128 || matrix.columns % 64 || !trellis_rotation_block(matrix.rotIn) ||
        matrix.rotIn != shape.rotIn || matrix.rotOut != TRELLIS_OUTPUT_BLOCK || first > matrix.rows || rows > matrix.rows - first ||
        !trellis_words(matrix.code))
      throw WeightStoreError("incompatible FITQ expert matrices");
    words = checkedAdd<WeightStoreError>(words, matrixWords(matrix, rows), "FITQ expert tiles");
  }
  if (words > UINT32_MAX || count > UINT32_MAX / rows)
    throw WeightStoreError("FITQ expert tiles exceed one resident plane");
  return {first, rows, shape.columns, count, shape.rotIn, shape.rotOut, count == 1 ? shape.code : 0, words * sizeof(uint32_t),
          uint64_t{count} * ((uint64_t{shape.columns} + rows) / 8), uint64_t{count} * rows * sizeof(float)};
}

GgufTensorDescriptor FitqExpertImage::descriptor() const {
  return {.type = kFitqExpertImageType, .outputSize = rows * experts, .inputSize = columns,
          .p0 = code, .p1 = experts, .metaBytes = rotIn, .metaGroups = rotOut, .plane0Bytes = wordBytes,
          .plane1Bytes = signBytes, .metaTotalBytes = scaleBytes};
}

bool validFitqExpertDescriptor(const GgufTensorDescriptor &d, uint32_t experts) noexcept {
  if (d.type != kFitqExpertImageType || !experts || d.p1 != experts || !d.outputSize ||
      (experts == 1 ? !trellis_words(d.p0) : d.p0 != 0) ||
      d.outputSize % experts || (d.outputSize / experts) % TRELLIS_OUTPUT_BLOCK || !d.inputSize ||
      d.inputSize / 64 < trellis_tile_parts(false) || d.inputSize % 64 ||
      !trellis_rotation_block(d.metaBytes) || d.inputSize % d.metaBytes || d.metaGroups != TRELLIS_OUTPUT_BLOCK)
    return false;
  const uint64_t tiles = uint64_t{d.outputSize / 16} * (d.inputSize / 16);
  const uint64_t table = experts > 1 ? trellis_expert_table_bytes(experts) : 0;
  const bool tilesFit = experts > 1
      ? d.plane0Bytes >= table && d.plane0Bytes - table >= tiles * TrellisT2 * sizeof(uint32_t) &&
                                  d.plane0Bytes - table <= tiles * TrellisT6 * sizeof(uint32_t)
      : d.plane0Bytes == tiles * d.p0 * sizeof(uint32_t);
  return tilesFit && d.plane0Bytes % 16 == 0 && d.plane0Bytes / sizeof(uint32_t) <= UINT32_MAX &&
         d.plane1Bytes == (uint64_t{experts} * d.inputSize + d.outputSize) / 8 &&
         d.metaTotalBytes == uint64_t{d.outputSize} * sizeof(float);
}

void writeFitqExperts(std::span<const FitqMatrix> matrices, const FitqExpertImage &plan,
                      std::span<uint8_t> words, std::span<uint8_t> signs, std::span<uint8_t> scales) {
  const FitqExpertImage expected = planFitqExperts(matrices, plan.first, plan.rows);
  if (plan != expected || words.size() != plan.wordBytes || signs.size() != plan.signBytes ||
      scales.size() != plan.scaleBytes || reinterpret_cast<uintptr_t>(words.data()) % alignof(uint32_t))
    throw WeightStoreError("FITQ expert image buffers do not match its plan");
  auto *table = reinterpret_cast<TrellisExpertSlot *>(words.data());
  const std::span tileWords(reinterpret_cast<uint32_t *>(words.data()), words.size() / sizeof(uint32_t));
  uint64_t word = plan.experts > 1 ? trellis_expert_table_bytes(plan.experts) / sizeof(uint32_t) : 0;
  std::fill(words.begin(), words.begin() + word * sizeof(uint32_t), uint8_t{0});
  const uint32_t inputBytes = plan.columns / 8, outputBytes = plan.rows / 8;
  std::vector<_Float16> halfScales(plan.rows);
  std::vector<float> floatScales(plan.rows);
  for (size_t slot = 0; slot < matrices.size(); ++slot) {
    const FitqMatrix &matrix = matrices[slot];
    const uint64_t count = matrixWords(matrix, plan.rows);
    if (plan.experts > 1) table[slot] = {static_cast<uint32_t>(word), matrix.code};
    writeTiles(matrix, plan.first, plan.rows, tileWords.subspan(word, count));
    word += count;
    const auto signSlot = signs.subspan(slot * (uint64_t{inputBytes} + outputBytes));
    matrix.inputSigns.read(0, signSlot.first(inputBytes));
    matrix.outputSigns.read(plan.first / 8, signSlot.subspan(inputBytes, outputBytes));
    matrix.rowScales.read(uint64_t{plan.first} * sizeof(_Float16),
                          bytes(halfScales.data(), halfScales.size() * sizeof(_Float16)));
    for (size_t row = 0; row < floatScales.size(); ++row) {
      floatScales[row] = static_cast<float>(halfScales[row]) * matrix.unit;
      if (!std::isfinite(floatScales[row]) || floatScales[row] == 0)
        throw WeightStoreError("invalid FITQ row scale");
    }
    std::memcpy(scales.data() + slot * floatScales.size() * sizeof(float), floatScales.data(),
                floatScales.size() * sizeof(float));
  }
}

} // namespace splash::model
