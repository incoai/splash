#include "model/SoloSpec.hpp"

#include "Bfloat16.hpp"
#include "model/WeightStore.hpp"
#include "model/WeightSource.hpp"

#include <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

float roundBf16(float value) { return widenBfloat16(roundBfloat16(value)); }

uint64_t checkedProduct(std::initializer_list<uint64_t> factors, std::string_view what) {
  uint64_t result = 1;
  for (const uint64_t factor : factors) {
    if (!factor || result > std::numeric_limits<uint64_t>::max() / factor)
      throw WeightStoreError(std::string("SoloSpec head ") + std::string(what) + " overflows");
    result *= factor;
  }
  return result;
}

// The head's safetensors file holds exactly the released 17 named F32
// parameters. The header is parsed as JSON by Foundation; each tensor's bytes
// are then read through Splash's weight source and copied into host F32 rows.
SoloSpecHeadWeights readHead(const std::filesystem::path &file, const SoloSpecHeadConfig &config) {
  WeightSource source(file);
  if (source.bytes() < 8) throw WeightStoreError("truncated SoloSpec head safetensors: " + file.string());
  std::array<uint8_t, 8> lengthBytes{};
  source.readFile(0, lengthBytes);
  uint64_t headerLength = 0;
  std::memcpy(&headerLength, lengthBytes.data(), sizeof(headerLength));
  if (headerLength <= 2 || headerLength > source.bytes() - 8 || headerLength > (16u << 20))
    throw WeightStoreError("invalid SoloSpec head safetensors header length");
  std::vector<uint8_t> headerBytes(headerLength);
  source.readFile(8, headerBytes);
  @autoreleasepool {
    NSData *data = [NSData dataWithBytes:headerBytes.data() length:headerBytes.size()];
    NSError *error = nil;
    id parsed = [NSJSONSerialization JSONObjectWithData:data options:0 error:&error];
    if (!parsed || ![parsed isKindOfClass:[NSDictionary class]] || error)
      throw WeightStoreError("invalid SoloSpec head safetensors header: " + file.string());
    NSDictionary *header = parsed;
    const auto readTensor = [&](NSString *jsonName, const std::string &name,
                                std::initializer_list<uint64_t> shape) {
      if (![header[jsonName] isKindOfClass:[NSDictionary class]])
        throw WeightStoreError("SoloSpec head is missing tensor " + name);
      NSDictionary *record = header[jsonName];
      id dtype = record[@"dtype"];
      id shapeValue = record[@"shape"];
      id offsets = record[@"data_offsets"];
      if (![dtype isKindOfClass:[NSString class]] || ![shapeValue isKindOfClass:[NSArray class]] ||
          ![offsets isKindOfClass:[NSArray class]] || [offsets count] != 2)
        throw WeightStoreError("invalid SoloSpec head tensor record: " + name);
      if (![[dtype description] isEqualToString:@"F32"])
        throw WeightStoreError("SoloSpec head tensor " + name + " is not F32");
      if ([shapeValue count] != shape.size())
        throw WeightStoreError("SoloSpec head tensor " + name + " has an unexpected shape");
      size_t index = 0;
      for (id dimension in (NSArray *)shapeValue) {
        if (![dimension isKindOfClass:[NSNumber class]] ||
            [(NSNumber *)dimension unsignedLongLongValue] != shape.begin()[index++])
          throw WeightStoreError("SoloSpec head tensor " + name + " has an unexpected shape");
      }
      const uint64_t begin = [(NSNumber *)((NSArray *)offsets)[0] unsignedLongLongValue];
      const uint64_t end = [(NSNumber *)((NSArray *)offsets)[1] unsignedLongLongValue];
      const uint64_t bytes = checkedProduct(shape, name) * sizeof(float);
      if (end < begin || end - begin != bytes || end > source.bytes() - 8 - headerLength)
        throw WeightStoreError("SoloSpec head tensor " + name + " has invalid data offsets");
      std::vector<float> values(bytes / sizeof(float));
      source.readFile(8 + headerLength + begin, {reinterpret_cast<uint8_t *>(values.data()), bytes});
      for (const float value : values)
        if (!std::isfinite(value))
          throw WeightStoreError("SoloSpec head tensor " + name + " is not finite");
      return values;
    };
    const uint64_t K = config.candidates, S = K + 1, D = config.depth, R = config.rank,
                   M = config.mH, H = config.hidden, dE = config.dEmbed, dH = config.dHidden;
    const uint64_t contextCols = 2 * K + 1 + D;
    const uint64_t mlpColumns = contextCols + S + 1 + S + M;
    static const std::set<std::string> expected = {
        "M.weight", "T", "Wh.weight", "Wm.weight", "Wu.weight", "Wv.weight", "bn", "eq", "g", "gh", "log_a",
        "mlp.0.bias", "mlp.0.weight", "mlp.2.bias", "mlp.2.weight", "q.weight", "w.weight"};
    if ([header count] != expected.size() + ([header[@"__metadata__"] isKindOfClass:[NSDictionary class]] ? 1 : 0))
      throw WeightStoreError("SoloSpec head holds unexpected tensors");
    const auto Mw = readTensor(@"M.weight", "M.weight", {R, R});
    const auto T = readTensor(@"T", "T", {D, S, K});
    const auto Wh = readTensor(@"Wh.weight", "Wh.weight", {R, dH});
    const auto Wm = readTensor(@"Wm.weight", "Wm.weight", {M, R});
    const auto Wu = readTensor(@"Wu.weight", "Wu.weight", {R, dE});
    const auto Wv = readTensor(@"Wv.weight", "Wv.weight", {R, dE});
    const auto bn = readTensor(@"bn", "bn", {D});
    const auto eq = readTensor(@"eq", "eq", {D});
    const auto g = readTensor(@"g", "g", {D, R});
    const auto gh = readTensor(@"gh", "gh", {D, R});
    const auto logA = readTensor(@"log_a", "log_a", {D});
    const auto b0 = readTensor(@"mlp.0.bias", "mlp.0.bias", {H});
    const auto W0 = readTensor(@"mlp.0.weight", "mlp.0.weight", {H, mlpColumns});
    const auto b2 = readTensor(@"mlp.2.bias", "mlp.2.bias", {K + 2});
    const auto W2 = readTensor(@"mlp.2.weight", "mlp.2.weight", {K + 2, H});
    const auto q = readTensor(@"q.weight", "q.weight", {1, 2 * S});
    const auto w = readTensor(@"w.weight", "w.weight", {1, dE});
    SoloSpecHeadWeights result;
    result.config = config;
    result.vocabularyWeight = w;
    result.childWeight = Wv;
    result.parentWeight = Wu;
    result.hiddenWeight = Wh;
    // mixWeight is cat(M.weight, Wm.weight)[r + mH, r].T: row k of
    // mixWeight holds column k of M followed by column k of Wm.
    result.mixWeight.resize(R * (R + M));
    for (uint64_t col = 0; col < R; ++col)
      for (uint64_t k = 0; k < R; ++k) result.mixWeight[k * (R + M) + col] = Mw[col * R + k];
    for (uint64_t m = 0; m < M; ++m)
      for (uint64_t k = 0; k < R; ++k) result.mixWeight[k * (R + M) + R + m] = Wm[m * R + k];
    // rowWeight [contextCols + M][H]: the reference mlp.0.weight's context
    // columns (2K+1+depth) and hidden columns (mH), transposed.
    result.rowWeight.resize((contextCols + M) * H);
    for (uint64_t h = 0; h < H; ++h) {
      for (uint64_t row = 0; row < contextCols; ++row)
        result.rowWeight[row * H + h] = W0[h * mlpColumns + row];
      for (uint64_t m = 0; m < M; ++m)
        result.rowWeight[(contextCols + m) * H + h] = W0[h * mlpColumns + contextCols + S + 1 + S + m];
    }
    result.slotWeight.resize(S * H);
    result.pinWeight.resize(S * H);
    result.parentLogP.resize(H);
    for (uint64_t h = 0; h < H; ++h) {
      result.parentLogP[h] = W0[h * mlpColumns + contextCols + S];
      for (uint64_t s = 0; s < S; ++s) {
        result.slotWeight[s * H + h] = W0[h * mlpColumns + contextCols + s];
        result.pinWeight[s * H + h] = W0[h * mlpColumns + contextCols + S + 1 + s];
      }
    }
    result.lattice = T;
    result.nextRank.assign(q.begin(), q.begin() + K + 1);
    result.previousRank.assign(q.begin() + K + 1, q.end());
    result.g = g;
    result.gh = gh;
    result.logA = logA;
    result.eq = eq;
    result.bn = bn;
    result.mlp0Weight = W0;
    result.mlp0Bias = b0;
    result.mlp2Weight = W2;
    result.mlp2Bias = b2;
    return result;
  }
}

void gemm(bool transB, uint32_t m, uint32_t n, uint32_t k, const float *a, const float *b, float *c) {
  const CBLAS_TRANSPOSE trans = transB ? CblasTrans : CblasNoTrans;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
  cblas_sgemm(CblasRowMajor, CblasNoTrans, trans, int(m), int(n), int(k), 1.0F, a, int(k), b,
              transB ? int(k) : int(n), 0.0F, c, int(n));
#pragma clang diagnostic pop
}

float dot(const float *a, const float *b, uint32_t n) {
  float result = 0.0F;
  for (uint32_t i = 0; i < n; ++i) result += a[i] * b[i];
  return result;
}

} // namespace

uint64_t SoloSpecHeadWeights::bytes() const noexcept {
  return sizeof(SoloSpecHeadWeights) +
         uint64_t(vocabularyWeight.size() + childWeight.size() + parentWeight.size() + hiddenWeight.size() +
                  mixWeight.size() + rowWeight.size() + slotWeight.size() + parentLogP.size() + g.size() +
                  gh.size() + logA.size() + eq.size() + bn.size() + lattice.size() + nextRank.size() +
                  previousRank.size() + mlp0Weight.size() + mlp0Bias.size() + mlp2Weight.size() + mlp2Bias.size()) *
             sizeof(float);
}

SoloSpecHeadWeights loadSoloSpecHead(const std::filesystem::path &file, const SoloSpecHeadConfig &config) {
  if (!config.candidates || !config.depth || !config.rank || !config.hidden || !config.mH || !config.dEmbed ||
      !config.dHidden)
    throw WeightStoreError("SoloSpec head configuration has a zero dimension");
  return readHead(file, config);
}

SoloSpecScorer::SoloSpecScorer(SoloSpecHeadConfig config, SoloSpecHeadWeights weights)
    : config_(config), weights_(std::move(weights)) {
  if (weights_.config != config_) throw std::invalid_argument("SoloSpec scorer head configuration mismatch");
  const auto bf16 = [](const std::vector<float> &source) {
    std::vector<float> result(source.size());
    for (size_t i = 0; i < source.size(); ++i) result[i] = roundBf16(source[i]);
    return result;
  };
  // The reference's vocabulary projections and hidden projection run under
  // BF16 autocast, so their operands are rounded to BF16 first; the rest of
  // the head runs in F32.
  vocabularyWeightBf16_ = bf16(weights_.vocabularyWeight);
  childWeightBf16_ = bf16(weights_.childWeight);
  parentWeightBf16_ = bf16(weights_.parentWeight);
  hiddenWeightBf16_ = bf16(weights_.hiddenWeight);
}

void SoloSpecScorer::projectEmbeddingRows(std::span<const uint32_t> ids, std::span<const float> rows) {
  const uint32_t dE = config_.dEmbed, R = config_.rank;
  if (rows.size() != ids.size() * uint64_t{dE})
    throw std::invalid_argument("SoloSpec embedding rows do not match their ids");
  // Scoring needs the root and every candidate together. If the misses
  // overflow the 8192-row cache, include hits before evicting anything.
  constexpr size_t capacity = 8192;
  std::vector<uint32_t> unique;
  std::unordered_map<uint32_t, size_t> sourceRow;
  const auto collect = [&](bool skipCached) {
    unique.clear();
    sourceRow.clear();
    for (size_t index = 0; index < ids.size(); ++index) {
      const uint32_t id = ids[index];
      if (skipCached && projected_.contains(id)) continue;
      if (sourceRow.emplace(id, index).second) unique.push_back(id);
      if (unique.size() > capacity)
        throw std::invalid_argument("SoloSpec embedding group exceeds projection cache capacity");
    }
  };
  collect(true);
  if (unique.empty()) return;
  if (projected_.size() + unique.size() > capacity) {
    collect(false);
    projected_.clear();
  }
  const uint32_t count = static_cast<uint32_t>(unique.size());
  std::vector<float> normalized(uint64_t{count} * dE);
  for (uint32_t row = 0; row < count; ++row) {
    const size_t source = sourceRow.at(unique[row]);
    const float *input = rows.data() + uint64_t{source} * dE;
    float square = 0.0F;
    for (uint32_t j = 0; j < dE; ++j) square += input[j] * input[j];
    const float scale = 1.0F / std::sqrt(square / float(dE) + 1e-5F);
    for (uint32_t j = 0; j < dE; ++j)
      normalized[uint64_t{row} * dE + j] = roundBf16(input[j] * scale);
  }
  std::vector<float> unary(count), child(uint64_t{count} * R), parentRaw(uint64_t{count} * R);
  gemm(true, count, 1, dE, normalized.data(), vocabularyWeightBf16_.data(), unary.data());
  gemm(true, count, R, dE, normalized.data(), childWeightBf16_.data(), child.data());
  gemm(true, count, R, dE, normalized.data(), parentWeightBf16_.data(), parentRaw.data());
  for (uint32_t row = 0; row < count; ++row) {
    Projected value;
    value.unary = roundBf16(unary[row]);
    value.child.resize(R);
    for (uint32_t j = 0; j < R; ++j) value.child[j] = roundBf16(child[uint64_t{row} * R + j]);
    std::vector<float> parent(R);
    for (uint32_t j = 0; j < R; ++j) parent[j] = roundBf16(parentRaw[uint64_t{row} * R + j]);
    float mean = 0.0F;
    for (uint32_t j = 0; j < R; ++j) mean += parent[j];
    mean /= float(R);
    float variance = 0.0F;
    for (uint32_t j = 0; j < R; ++j) {
      const float d = parent[j] - mean;
      variance += d * d;
    }
    variance /= float(R);
    const float inv = 1.0F / std::sqrt(variance + 1e-5F);
    value.parent.resize(R);
    for (uint32_t j = 0; j < R; ++j) value.parent[j] = (parent[j] - mean) * inv;
    projected_.emplace(unique[row], std::move(value));
  }
}

const SoloSpecScorer::Projected &SoloSpecScorer::row(uint32_t token) const {
  const auto found = projected_.find(token);
  if (found == projected_.end())
    throw std::logic_error("SoloSpec scorer has no projected embedding for token " + std::to_string(token));
  return found->second;
}

std::vector<float> SoloSpecScorer::scores(std::span<const uint32_t> ids, std::span<const float> logProb,
                                          uint32_t root, std::span<const uint16_t> hiddenBf16) const {
  const uint32_t K = config_.candidates, S = K + 1, D = config_.depth, R = config_.rank, M = config_.mH,
                 H = config_.hidden, dH = config_.dHidden;
  if (ids.size() != uint64_t{D} * K || logProb.size() != ids.size() || hiddenBf16.size() != uint64_t{D} * dH)
    throw std::invalid_argument("SoloSpec scorer inputs do not match the head configuration");
  // Hidden features: RMS norm rounded to BF16, BF16 autocast linear through
  // Wh, then a layer norm over the rank dimension.
  std::vector<float> normalized(uint64_t{D} * dH);
  for (uint32_t j = 0; j < D; ++j) {
    const uint16_t *source = hiddenBf16.data() + uint64_t{j} * dH;
    float square = 0.0F;
    for (uint32_t k = 0; k < dH; ++k) {
      const float value = widenBfloat16(source[k]);
      square += value * value;
    }
    const float scale = 1.0F / std::sqrt(square / float(dH) + 1e-5F);
    for (uint32_t k = 0; k < dH; ++k)
      normalized[uint64_t{j} * dH + k] = roundBf16(widenBfloat16(source[k]) * scale);
  }
  std::vector<float> raw(uint64_t{D} * R);
  gemm(true, D, R, dH, normalized.data(), hiddenWeightBf16_.data(), raw.data());
  std::vector<float> projected(uint64_t{D} * R), mixed(uint64_t{D} * (R + M));
  for (uint32_t j = 0; j < D; ++j) {
    float mean = 0.0F;
    for (uint32_t k = 0; k < R; ++k) mean += roundBf16(raw[uint64_t{j} * R + k]);
    mean /= float(R);
    float variance = 0.0F;
    for (uint32_t k = 0; k < R; ++k) {
      const float d = roundBf16(raw[uint64_t{j} * R + k]) - mean;
      variance += d * d;
    }
    const float inv = 1.0F / std::sqrt(variance / float(R) + 1e-5F);
    for (uint32_t k = 0; k < R; ++k)
      projected[uint64_t{j} * R + k] = (roundBf16(raw[uint64_t{j} * R + k]) - mean) * inv;
  }
  gemm(false, D, R + M, R, projected.data(), weights_.mixWeight.data(), mixed.data());
  std::vector<float> none0(D);
  for (uint32_t j = 0; j < D; ++j) {
    const float *lp = logProb.data() + uint64_t{j} * K;
    float maximum = lp[0];
    for (uint32_t c = 1; c < K; ++c) maximum = std::max(maximum, lp[c]);
    if (!std::isfinite(maximum)) maximum = 0.0F;
    float sum = 0.0F;
    for (uint32_t c = 0; c < K; ++c) sum += std::exp(lp[c] - maximum);
    const float mass = std::min(std::log(sum) + maximum, 0.0F);
    none0[j] = std::log(std::max(-std::expm1(mass), 1e-6F));
  }
  const Projected &rootRow = row(root);
  const uint32_t contextCols = 2 * K + 1 + D;
  std::vector<float> output(uint64_t{D} * S * K);
  std::vector<float> xa(2 * K + 1), xh(M), act(H), out(K + 2), q(R), z(K), qcf(uint64_t{D} * K);
  // Candidate rank in the next and previous rows.
  for (uint32_t j = 0; j < D; ++j)
    for (uint32_t c = 0; c < K; ++c) {
      const uint32_t token = ids[uint64_t{j} * K + c];
      uint32_t rn = K, rp = K;
      if (j + 1 < D)
        for (uint32_t i = 0; i < K; ++i)
          if (ids[uint64_t{j + 1} * K + i] == token) {
            rn = i;
            break;
          }
      if (j > 0)
        for (uint32_t i = 0; i < K; ++i)
          if (ids[uint64_t{j - 1} * K + i] == token) {
            rp = i;
            break;
          }
      qcf[uint64_t{j} * K + c] = weights_.nextRank[rn] + weights_.previousRank[rp];
    }
  const float invSqrtR = 1.0F / std::sqrt(float(R));
  for (uint32_t j = 0; j < D; ++j) {
    for (uint32_t c = 0; c < K; ++c) xa[c] = logProb[uint64_t{j} * K + c];
    for (uint32_t c = 0; c < K; ++c) xa[K + c] = j ? logProb[uint64_t{j - 1} * K + c] : 0.0F;
    xa[2 * K] = none0[j];
    for (uint32_t m = 0; m < M; ++m) xh[m] = mixed[uint64_t{j} * (R + M) + R + m];
    for (uint32_t s = 0; s < S; ++s) {
      const bool hasParent = j >= 1 && s < K;
      const uint32_t parentToken = hasParent ? ids[uint64_t{j - 1} * K + s] : root;
      const float parentLogProb = hasParent ? logProb[uint64_t{j - 1} * K + s] : 0.0F;
      uint32_t pin = K;
      for (uint32_t c = 0; c < K; ++c)
        if (ids[uint64_t{j} * K + c] == parentToken) {
          pin = c;
          break;
        }
      for (uint32_t h = 0; h < H; ++h) {
        float pre = weights_.mlp0Bias[h] + weights_.rowWeight[uint64_t{2 * K + 1 + j} * H + h];
        for (uint32_t i = 0; i <= 2 * K; ++i)
          pre += xa[i] * weights_.rowWeight[uint64_t{i} * H + h];
        for (uint32_t m = 0; m < M; ++m)
          pre += xh[m] * weights_.rowWeight[uint64_t{contextCols + m} * H + h];
        pre += weights_.slotWeight[uint64_t{s} * H + h];
        pre += parentLogProb * weights_.parentLogP[h];
        pre += weights_.pinWeight[uint64_t{pin} * H + h];
        act[h] = pre / (1.0F + std::exp(-pre));
      }
      for (uint32_t o = 0; o < K + 2; ++o) {
        float value = weights_.mlp2Bias[o];
        for (uint32_t h = 0; h < H; ++h) value += act[h] * weights_.mlp2Weight[uint64_t{o} * H + h];
        out[o] = value;
      }
      const float temperature = std::exp(weights_.logA[j] + out[K + 1]);
      const Projected &parentRow = hasParent ? row(parentToken) : rootRow;
      for (uint32_t k = 0; k < R; ++k) {
        q[k] = parentRow.parent[k] * (weights_.g[uint64_t{j} * R + k] + mixed[uint64_t{j} * (R + M) + k]) +
               weights_.gh[uint64_t{j} * R + k] * projected[uint64_t{j} * R + k];
      }
      const float noneLogit = none0[j] + weights_.bn[j] + out[K];
      float maximum = noneLogit;
      for (uint32_t c = 0; c < K; ++c) {
        const uint32_t childToken = ids[uint64_t{j} * K + c];
        const Projected &childRow = row(childToken);
        const float accQ = dot(q.data(), childRow.child.data(), R) * invSqrtR;
        const bool equal = childToken == parentToken;
        z[c] = temperature * logProb[uint64_t{j} * K + c] + out[c] +
               weights_.lattice[(uint64_t{j} * S + s) * K + c] + childRow.unary + qcf[uint64_t{j} * K + c] +
               (equal ? weights_.eq[j] : 0.0F) + accQ;
        maximum = std::max(maximum, z[c]);
      }
      float sum = std::exp(noneLogit - maximum);
      for (uint32_t c = 0; c < K; ++c) sum += std::exp(z[c] - maximum);
      const float lse = maximum + std::log(sum);
      for (uint32_t c = 0; c < K; ++c)
        output[(uint64_t{j} * S + s) * K + c] = z[c] - lse;
    }
  }
  return output;
}

SoloSpecTree buildSoloSpecTree(std::span<const float> scores, std::span<const uint32_t> ids, uint32_t seed) {
  if (ids.empty() || ids.size() % kSoloSpecCandidates != 0)
    throw std::invalid_argument("SoloSpec tree ids are not whole proposal rows");
  const uint32_t rows = static_cast<uint32_t>(ids.size() / kSoloSpecCandidates);
  const uint32_t K = kSoloSpecCandidates, S = K + 1;
  if (rows > kSoloSpecProposalRows || scores.size() != uint64_t{rows} * S * K)
    throw std::invalid_argument("SoloSpec tree scores do not match their ids");
  // Sort each (row, slot) lattice cell's candidates by score, descending,
  // ties by the lower candidate index.
  std::vector<uint32_t> srank(uint64_t{rows} * S * K);
  std::vector<float> sscore(uint64_t{rows} * S * K);
  for (uint32_t j = 0; j < rows; ++j)
    for (uint32_t s = 0; s < S; ++s) {
      std::array<std::pair<float, uint32_t>, kSoloSpecCandidates> order{};
      for (uint32_t c = 0; c < K; ++c)
        order[c] = {scores[(uint64_t{j} * S + s) * K + c], c};
      std::sort(order.begin(), order.end(), [](const auto &a, const auto &b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
      });
      for (uint32_t r = 0; r < K; ++r) {
        srank[(uint64_t{j} * S + s) * K + r] = order[r].second;
        sscore[(uint64_t{j} * S + s) * K + r] = order[r].first;
      }
    }
  constexpr uint32_t FB = 32;
  std::array<double, FB> sc{}, cum{};
  std::array<uint32_t, FB> row{}, slot{}, ptr{}, rk{};
  sc.fill(-std::numeric_limits<double>::infinity());
  cum.fill(0.0);
  row.fill(0);
  slot.fill(0);
  ptr.fill(0);
  rk.fill(0);
  const uint64_t rootBase = (uint64_t{0} * S + (S - 1)) * K;
  rk[0] = srank[rootBase];
  sc[0] = sscore[rootBase];
  slot[0] = S - 1;
  SoloSpecTree tree;
  tree.tokens[0] = seed;
  tree.parents[0] = 0xffff;
  tree.depths[0] = 0;
  for (uint32_t node = 1; node < kSoloSpecTreeNodes; ++node) {
    double maximum = -std::numeric_limits<double>::infinity();
    for (uint32_t e = 0; e < FB; ++e) maximum = std::max(maximum, sc[e]);
    if (!(maximum > -std::numeric_limits<double>::infinity())) break;
    uint32_t best = FB * K + K;
    for (uint32_t e = 0; e < FB; ++e)
      if (sc[e] == maximum) best = std::min(best, e * K + rk[e]);
    const uint32_t w = best / K, rank = best % K;
    const uint32_t rw = row[w], sw = slot[w], pw = ptr[w];
    const double cw = cum[w];
    const uint32_t depth = rw + 1;
    if (rw >= rows) throw std::logic_error("SoloSpec tree walks past the lattice");
    tree.tokens[node] = ids[uint64_t{rw} * K + rank];
    tree.parents[node] = static_cast<uint16_t>(w);
    tree.depths[node] = static_cast<uint16_t>(depth);
    const uint32_t nxt = pw + 1;
    const bool hasNext = nxt < K;
    uint32_t nr = 0;
    double ns = 0.0;
    if (hasNext) {
      const uint64_t base = (uint64_t{rw} * S + sw) * K + nxt;
      nr = srank[base];
      ns = sscore[base];
    }
    sc[w] = hasNext ? cw + ns : -std::numeric_limits<double>::infinity();
    rk[w] = hasNext ? nr : 0;
    ptr[w] = nxt;
    const bool hasChild = depth < rows;
    double cs = 0.0;
    uint32_t cr = 0;
    if (hasChild) {
      const uint64_t base = (uint64_t{depth} * S + rank) * K;
      cr = srank[base];
      cs = sscore[base];
    }
    if (node < FB) {
      sc[node] = hasChild ? maximum + cs : -std::numeric_limits<double>::infinity();
      cum[node] = maximum;
      row[node] = depth;
      slot[node] = rank;
      ptr[node] = 0;
      rk[node] = cr;
    }
  }
  return tree;
}

std::vector<SplashTreeRow> soloSpecVerifyRows(const SoloSpecTree &tree, uint32_t rows) {
  if (!rows || rows > kSoloSpecTreeNodes || rows > kSoloSpecVerifyRows)
    throw std::invalid_argument("SoloSpec verify rows are out of range");
  std::vector<SplashTreeRow> result(rows);
  std::array<uint32_t, kSoloSpecTreeNodes> ancestors{};
  ancestors[0] = 1;
  result[0] = {1, SPLASH_TREE_ROOT, 0};
  for (uint32_t row = 1; row < rows; ++row) {
    const uint16_t parent = tree.parents[row];
    if (parent >= row) throw std::logic_error("SoloSpec tree rows are not topologically ordered");
    ancestors[row] = ancestors[parent] | (1u << row);
    result[row] = {ancestors[row], parent, tree.depths[row]};
  }
  return result;
}

} // namespace splash::model
