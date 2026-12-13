#include "clef/ClefHead.hpp"

#include "model/Bfloat16.hpp"

#ifdef __APPLE__
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace splash::clef {
namespace {

constexpr float kLayerNormEps = 1e-5F;
constexpr float kNormalizeEps = 1e-12F;
constexpr float kCosineEps = 1e-8F;
constexpr float kInvSqrt2 = 0.70710678118654752440F;

std::vector<float> readFloats(const model::SafetensorsCheckpoint &checkpoint, const std::string &name,
                              std::initializer_list<uint64_t> expectedShape) {
  const model::SourceTensor &tensor = checkpoint.require(name);
  if (tensor.dtype != "BF16" && tensor.dtype != "F32" && tensor.dtype != "F16")
    throw std::invalid_argument("unsupported Clef head tensor dtype for " + name + ": " + tensor.dtype);
  if (tensor.shape.size() != expectedShape.size() ||
      !std::equal(tensor.shape.begin(), tensor.shape.end(), expectedShape.begin()))
    throw std::invalid_argument("Clef head tensor shape mismatch for " + name);
  uint64_t elements = 1;
  for (uint64_t dim : expectedShape) elements *= dim;
  std::vector<float> out(elements);
  if (tensor.dtype == "F32") {
    tensor.read(0, {reinterpret_cast<uint8_t *>(out.data()), elements * sizeof(float)});
    return out;
  }
  std::vector<uint16_t> raw(elements);
  tensor.read(0, {reinterpret_cast<uint8_t *>(raw.data()), elements * sizeof(uint16_t)});
  if (tensor.dtype == "F16") {
    for (uint64_t i = 0; i < elements; ++i) out[i] = static_cast<float>(std::bit_cast<_Float16>(raw[i]));
  } else {
    for (uint64_t i = 0; i < elements; ++i) out[i] = model::widenBfloat16(raw[i]);
  }
  return out;
}

float readScalar(const model::SafetensorsCheckpoint &checkpoint, const std::string &name) {
  const model::SourceTensor &tensor = checkpoint.require(name);
  if (!tensor.shape.empty() && !(tensor.shape.size() == 1 && tensor.shape[0] == 1))
    throw std::invalid_argument("Clef head scalar shape mismatch for " + name);
  if (tensor.dtype == "F32") {
    float v = 0.0F;
    tensor.read(0, {reinterpret_cast<uint8_t *>(&v), sizeof(v)});
    return v;
  }
  if (tensor.dtype == "BF16" || tensor.dtype == "F16") {
    uint16_t raw = 0;
    tensor.read(0, {reinterpret_cast<uint8_t *>(&raw), sizeof(raw)});
    return tensor.dtype == "F16" ? static_cast<float>(std::bit_cast<_Float16>(raw)) : model::widenBfloat16(raw);
  }
  throw std::invalid_argument("unsupported Clef head scalar dtype for " + name + ": " + tensor.dtype);
}

void gemmLinear(const float *x, uint32_t m, uint32_t k, const float *w, uint32_t n, const float *bias, float *y) {
  if (m == 0 || n == 0) return;
#ifdef __APPLE__
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
              1.0F, x, static_cast<int>(k), w, static_cast<int>(k), 0.0F, y, static_cast<int>(n));
#else
  for (uint32_t row = 0; row < m; ++row) {
    const float *xr = x + static_cast<size_t>(row) * k;
    float *yr = y + static_cast<size_t>(row) * n;
    for (uint32_t col = 0; col < n; ++col) {
      const float *wr = w + static_cast<size_t>(col) * k;
      float acc = 0.0F;
      for (uint32_t j = 0; j < k; ++j) acc += xr[j] * wr[j];
      yr[col] = acc;
    }
  }
#endif
  if (bias) {
    for (uint32_t row = 0; row < m; ++row) {
      float *yr = y + static_cast<size_t>(row) * n;
      for (uint32_t col = 0; col < n; ++col) yr[col] += bias[col];
    }
  }
}

void layerNorm(const float *x, uint32_t rows, uint32_t dim, const std::vector<float> &weight,
               const std::vector<float> &bias, float *out) {
  for (uint32_t r = 0; r < rows; ++r) {
    const float *xr = x + static_cast<size_t>(r) * dim;
    float *yr = out + static_cast<size_t>(r) * dim;
    double sum = 0.0;
    for (uint32_t c = 0; c < dim; ++c) sum += xr[c];
    const double mean = sum / static_cast<double>(dim);
    double varSum = 0.0;
    for (uint32_t c = 0; c < dim; ++c) {
      const double diff = static_cast<double>(xr[c]) - mean;
      varSum += diff * diff;
    }
    const float invStd = static_cast<float>(1.0 / std::sqrt(varSum / static_cast<double>(dim) + kLayerNormEps));
    const float meanF = static_cast<float>(mean);
    for (uint32_t c = 0; c < dim; ++c) yr[c] = (xr[c] - meanF) * invStd * weight[c] + bias[c];
  }
}

void geluInPlace(std::vector<float> &values) {
  for (float &v : values) v = 0.5F * v * (1.0F + std::erff(v * kInvSqrt2));
}

void softmaxInPlace(float *values, size_t count) {
  if (count == 0) return;
  float maxVal = -std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < count; ++i) maxVal = std::max(maxVal, values[i]);
  double sum = 0.0;
  for (size_t i = 0; i < count; ++i) {
    const float e = std::exp(values[i] - maxVal);
    values[i] = e;
    sum += e;
  }
  const float inv = static_cast<float>(1.0 / sum);
  for (size_t i = 0; i < count; ++i) values[i] *= inv;
}

std::vector<float> normalizedUnit(const float *v, uint32_t dim) {
  double sq = 0.0;
  for (uint32_t i = 0; i < dim; ++i) sq += static_cast<double>(v[i]) * static_cast<double>(v[i]);
  const float denom = std::max(static_cast<float>(std::sqrt(sq)), kNormalizeEps);
  std::vector<float> out(dim);
  for (uint32_t i = 0; i < dim; ++i) out[i] = v[i] / denom;
  return out;
}

float cosineSimilarity(const float *a, const float *b, uint32_t dim) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (uint32_t i = 0; i < dim; ++i) {
    const double av = a[i], bv = b[i];
    dot += av * bv;
    na += av * av;
    nb += bv * bv;
  }
  const double denom = std::max(std::sqrt(na) * std::sqrt(nb), static_cast<double>(kCosineEps));
  return static_cast<float>(dot / denom);
}

void spanMean(const float *src, uint32_t dim, Span span, float *dst) {
  const uint32_t count = span.end - span.begin;
  std::fill(dst, dst + dim, 0.0F);
  for (uint32_t r = span.begin; r < span.end; ++r) {
    const float *row = src + static_cast<size_t>(r) * dim;
    for (uint32_t c = 0; c < dim; ++c) dst[c] += row[c];
  }
  const float inv = 1.0F / static_cast<float>(count);
  for (uint32_t c = 0; c < dim; ++c) dst[c] *= inv;
}

}

ClefHead::ClefHead(const model::SafetensorsCheckpoint &checkpoint, HeadConfig config) : config_(config) {
  if (config_.hiddenSize != 2048 || config_.width != 1024 || config_.heads != 16 || config_.feedforward != 4096 ||
      config_.routingLayers != 2 || config_.layers != 4)
    throw std::invalid_argument("expected Cloudflare/clef-2 joint head dimensions");

  const auto loadNorm = [&](const std::string &prefix, uint32_t dim) {
    return LayerNorm{readFloats(checkpoint, prefix + ".weight", {dim}),
                     readFloats(checkpoint, prefix + ".bias", {dim})};
  };
  const auto loadLinear = [&](const std::string &prefix, uint32_t outDim, uint32_t inDim, bool withBias) {
    Linear linear{outDim, inDim, readFloats(checkpoint, prefix + ".weight", {outDim, inDim}), {}};
    if (withBias) linear.bias = readFloats(checkpoint, prefix + ".bias", {outDim});
    return linear;
  };
  const auto loadMha = [&](const std::string &prefix) {
    const uint32_t w = config_.width;
    return MultiheadAttention{
        Linear{3 * w, w, readFloats(checkpoint, prefix + ".in_proj_weight", {3 * w, w}),
               readFloats(checkpoint, prefix + ".in_proj_bias", {3 * w})},
        loadLinear(prefix + ".out_proj", w, w, true),
    };
  };

  const uint32_t h = config_.hiddenSize, w = config_.width, ff = config_.feedforward;
  hiddenNorm_ = loadNorm("hidden_norm", h);
  memoryProj_ = loadLinear("memory_projection", w, h, false);
  questionProj_ = loadLinear("question_projection", w, h, false);
  optionQuestionProj_ = loadLinear("option_question_projection", w, h, false);
  globalProj_ = loadLinear("global_projection", w, h, false);
  optionContextProj_ = loadLinear("option_context_projection", w, h, false);
  optionLexicalProj_ = loadLinear("option_lexical_projection", w, h, false);
  typeEmbedding_ = readFloats(checkpoint, "type_embedding.weight", {3, w});

  evidenceLayers_.reserve(config_.routingLayers);
  for (uint32_t i = 0; i < config_.routingLayers; ++i) {
    const std::string p = "evidence_layers." + std::to_string(i);
    evidenceLayers_.push_back(EvidenceLayer{
        loadNorm(p + ".query_norm", w),
        loadNorm(p + ".memory_norm", w),
        loadMha(p + ".attention"),
        loadNorm(p + ".feedforward_norm", w),
        loadLinear(p + ".feedforward.0", ff, w, true),
        loadLinear(p + ".feedforward.3", w, ff, true),
    });
  }

  optionSummaryNorm_ = loadNorm("option_summary_norm", w);

  layers_.reserve(config_.layers);
  for (uint32_t i = 0; i < config_.layers; ++i) {
    const std::string p = "layers." + std::to_string(i);
    layers_.push_back(DecoderLayer{
        loadNorm(p + ".norm1", w),
        loadMha(p + ".self_attn"),
        loadNorm(p + ".norm2", w),
        loadMha(p + ".multihead_attn"),
        loadNorm(p + ".norm3", w),
        loadLinear(p + ".linear1", ff, w, true),
        loadLinear(p + ".linear2", w, ff, true),
    });
  }

  fieldNorm_ = loadNorm("field_norm", w);
  optionNorm_ = loadNorm("option_norm", w);
  residual0_ = loadLinear("residual_scorer.0", w, 4 * w, true);
  residual3_ = loadLinear("residual_scorer.3", 1, w, true);
  priorLogitScale_ = readScalar(checkpoint, "prior_logit_scale");
  jointLogitScale_ = readScalar(checkpoint, "joint_logit_scale");
  residualGate_ = readScalar(checkpoint, "residual_gate");
}

std::vector<std::vector<float>> ClefHead::forwardLogits(const HeadRequest &request) const {
  const uint32_t h = config_.hiddenSize, w = config_.width, heads = config_.heads, headDim = w / heads;
  const uint32_t seqLen = request.seqLen;
  const uint32_t numQuestions = static_cast<uint32_t>(request.questions.size());
  const uint32_t numOptions = static_cast<uint32_t>(request.options.size());

  if (seqLen == 0 || request.hidden.size() != static_cast<size_t>(seqLen) * h)
    throw std::invalid_argument("invalid Clef hidden state dimensions");
  if (numQuestions == 0 || request.counts.size() != numQuestions || request.types.size() != numQuestions)
    throw std::invalid_argument("invalid Clef question metadata");
  uint32_t totalCounts = 0;
  for (uint32_t qi = 0; qi < numQuestions; ++qi) {
    if (request.counts[qi] == 0) throw std::invalid_argument("Clef question has zero options");
    if (request.types[qi] >= 3) throw std::invalid_argument("Clef question type out of range");
    const Span s = request.questions[qi];
    if (s.begin >= s.end || s.end > seqLen) throw std::invalid_argument("Clef question span out of range");
    totalCounts += request.counts[qi];
  }
  if (totalCounts != numOptions) throw std::invalid_argument("Clef option counts do not match options");
  size_t totalOptionTokens = 0;
  for (const Span s : request.options) {
    if (s.begin >= s.end || s.end > seqLen) throw std::invalid_argument("Clef option span out of range");
    totalOptionTokens += (s.end - s.begin);
  }
  if (request.lexical.size() != totalOptionTokens * h)
    throw std::invalid_argument("invalid Clef lexical dimensions");

  const auto applyLinear = [&](const Linear &lin, const float *x, uint32_t rows, float *y) {
    gemmLinear(x, rows, lin.inFeatures, lin.weight.data(), lin.outFeatures,
               lin.bias.empty() ? nullptr : lin.bias.data(), y);
  };

  const auto runMha = [&](const MultiheadAttention &mha, const float *qIn, uint32_t nq, const float *kvIn,
                          uint32_t nk, float *out) {
    const float *wQ = mha.inProj.weight.data();
    const float *wK = wQ + static_cast<size_t>(w) * w;
    const float *wV = wK + static_cast<size_t>(w) * w;
    const float *bQ = mha.inProj.bias.data();
    const float *bK = bQ + w;
    const float *bV = bK + w;

    std::vector<float> q(static_cast<size_t>(nq) * w);
    std::vector<float> k(static_cast<size_t>(nk) * w);
    std::vector<float> v(static_cast<size_t>(nk) * w);
    gemmLinear(qIn, nq, w, wQ, w, bQ, q.data());
    gemmLinear(kvIn, nk, w, wK, w, bK, k.data());
    gemmLinear(kvIn, nk, w, wV, w, bV, v.data());

    const float scale = 1.0F / std::sqrt(static_cast<float>(headDim));
    std::vector<float> ctx(static_cast<size_t>(nq) * w, 0.0F);
    std::vector<float> scores(nk);
    for (uint32_t hd = 0; hd < heads; ++hd) {
      const uint32_t off = hd * headDim;
      for (uint32_t qi = 0; qi < nq; ++qi) {
        const float *qRow = q.data() + static_cast<size_t>(qi) * w + off;
        for (uint32_t ki = 0; ki < nk; ++ki) {
          const float *kRow = k.data() + static_cast<size_t>(ki) * w + off;
          float dot = 0.0F;
          for (uint32_t d = 0; d < headDim; ++d) dot += qRow[d] * kRow[d];
          scores[ki] = dot * scale;
        }
        softmaxInPlace(scores.data(), nk);
        float *cRow = ctx.data() + static_cast<size_t>(qi) * w + off;
        for (uint32_t ki = 0; ki < nk; ++ki) {
          const float wt = scores[ki];
          const float *vRow = v.data() + static_cast<size_t>(ki) * w + off;
          for (uint32_t d = 0; d < headDim; ++d) cRow[d] += wt * vRow[d];
        }
      }
    }
    applyLinear(mha.outProj, ctx.data(), nq, out);
  };

  std::vector<float> sequence(static_cast<size_t>(seqLen) * h);
  layerNorm(request.hidden.data(), seqLen, h, hiddenNorm_.weight, hiddenNorm_.bias, sequence.data());
  std::vector<float> memory(static_cast<size_t>(seqLen) * w);
  applyLinear(memoryProj_, sequence.data(), seqLen, memory.data());

  std::vector<float> qPool(static_cast<size_t>(numQuestions) * h);
  for (uint32_t qi = 0; qi < numQuestions; ++qi)
    spanMean(sequence.data(), h, request.questions[qi], qPool.data() + static_cast<size_t>(qi) * h);

  std::vector<float> optContext(static_cast<size_t>(numOptions) * h);
  std::vector<float> words(static_cast<size_t>(numOptions) * h);
  uint32_t lexOffset = 0;
  for (uint32_t oi = 0; oi < numOptions; ++oi) {
    const Span s = request.options[oi];
    spanMean(sequence.data(), h, s, optContext.data() + static_cast<size_t>(oi) * h);
    const uint32_t len = s.end - s.begin;
    spanMean(request.lexical.data(), h, Span{lexOffset, lexOffset + len}, words.data() + static_cast<size_t>(oi) * h);
    lexOffset += len;
  }

  std::vector<float> queries(static_cast<size_t>(numOptions) * w);
  std::vector<float> optLexProj(static_cast<size_t>(numOptions) * w);
  std::vector<float> optQProj(static_cast<size_t>(numQuestions) * w);
  applyLinear(optionContextProj_, optContext.data(), numOptions, queries.data());
  applyLinear(optionLexicalProj_, words.data(), numOptions, optLexProj.data());
  applyLinear(optionQuestionProj_, qPool.data(), numQuestions, optQProj.data());
  for (size_t i = 0; i < queries.size(); ++i) queries[i] += optLexProj[i];
  uint32_t optIdx = 0;
  for (uint32_t qi = 0; qi < numQuestions; ++qi) {
    const float *qProjRow = optQProj.data() + static_cast<size_t>(qi) * w;
    for (uint32_t c = 0; c < request.counts[qi]; ++c, ++optIdx) {
      float *dst = queries.data() + static_cast<size_t>(optIdx) * w;
      for (uint32_t d = 0; d < w; ++d) dst[d] += qProjRow[d];
    }
  }

  std::vector<float> normMem(static_cast<size_t>(seqLen) * w);
  std::vector<float> normQ(static_cast<size_t>(numOptions) * w);
  std::vector<float> delta(static_cast<size_t>(numOptions) * w);
  std::vector<float> ffMid(static_cast<size_t>(numOptions) * config_.feedforward);
  for (const EvidenceLayer &layer : evidenceLayers_) {
    layerNorm(memory.data(), seqLen, w, layer.memoryNorm.weight, layer.memoryNorm.bias, normMem.data());
    layerNorm(queries.data(), numOptions, w, layer.queryNorm.weight, layer.queryNorm.bias, normQ.data());
    runMha(layer.attention, normQ.data(), numOptions, normMem.data(), seqLen, delta.data());
    for (size_t i = 0; i < queries.size(); ++i) queries[i] += delta[i];

    layerNorm(queries.data(), numOptions, w, layer.feedforwardNorm.weight, layer.feedforwardNorm.bias, normQ.data());
    applyLinear(layer.ff0, normQ.data(), numOptions, ffMid.data());
    geluInPlace(ffMid);
    applyLinear(layer.ff3, ffMid.data(), numOptions, delta.data());
    for (size_t i = 0; i < queries.size(); ++i) queries[i] += delta[i];
  }

  std::vector<float> base(static_cast<size_t>(numQuestions) * w);
  applyLinear(questionProj_, qPool.data(), numQuestions, base.data());

  std::vector<float> summaries(static_cast<size_t>(numQuestions) * w, 0.0F);
  const float invSqrtW = 1.0F / std::sqrt(static_cast<float>(w));
  optIdx = 0;
  for (uint32_t qi = 0; qi < numQuestions; ++qi) {
    const uint32_t cnt = request.counts[qi];
    const float *fieldVec = base.data() + static_cast<size_t>(qi) * w;
    std::vector<float> attnWeights(cnt);
    for (uint32_t c = 0; c < cnt; ++c) {
      const float *optVec = queries.data() + static_cast<size_t>(optIdx + c) * w;
      float dot = 0.0F;
      for (uint32_t d = 0; d < w; ++d) dot += optVec[d] * fieldVec[d];
      attnWeights[c] = dot * invSqrtW;
    }
    softmaxInPlace(attnWeights.data(), cnt);
    float *sumDst = summaries.data() + static_cast<size_t>(qi) * w;
    for (uint32_t c = 0; c < cnt; ++c) {
      const float wt = attnWeights[c];
      const float *optVec = queries.data() + static_cast<size_t>(optIdx + c) * w;
      for (uint32_t d = 0; d < w; ++d) sumDst[d] += wt * optVec[d];
    }
    optIdx += cnt;
  }

  std::vector<float> normSummaries(static_cast<size_t>(numQuestions) * w);
  layerNorm(summaries.data(), numQuestions, w, optionSummaryNorm_.weight, optionSummaryNorm_.bias,
            normSummaries.data());

  std::vector<float> globalVec(w);
  const float *lastSeq = sequence.data() + static_cast<size_t>(seqLen - 1) * h;
  applyLinear(globalProj_, lastSeq, 1, globalVec.data());

  std::vector<float> fields(static_cast<size_t>(numQuestions) * w);
  for (uint32_t qi = 0; qi < numQuestions; ++qi) {
    const float *typeRow = typeEmbedding_.data() + static_cast<size_t>(request.types[qi]) * w;
    for (uint32_t d = 0; d < w; ++d) {
      const size_t idx = static_cast<size_t>(qi) * w + d;
      fields[idx] = base[idx] + normSummaries[idx] + globalVec[d] + typeRow[d];
    }
  }

  std::vector<float> normF(static_cast<size_t>(numQuestions) * w);
  std::vector<float> fDelta(static_cast<size_t>(numQuestions) * w);
  std::vector<float> fFfMid(static_cast<size_t>(numQuestions) * config_.feedforward);
  for (const DecoderLayer &layer : layers_) {
    layerNorm(fields.data(), numQuestions, w, layer.norm1.weight, layer.norm1.bias, normF.data());
    runMha(layer.selfAttn, normF.data(), numQuestions, normF.data(), numQuestions, fDelta.data());
    for (size_t i = 0; i < fields.size(); ++i) fields[i] += fDelta[i];

    layerNorm(fields.data(), numQuestions, w, layer.norm2.weight, layer.norm2.bias, normF.data());
    runMha(layer.crossAttn, normF.data(), numQuestions, memory.data(), seqLen, fDelta.data());
    for (size_t i = 0; i < fields.size(); ++i) fields[i] += fDelta[i];

    layerNorm(fields.data(), numQuestions, w, layer.norm3.weight, layer.norm3.bias, normF.data());
    applyLinear(layer.linear1, normF.data(), numQuestions, fFfMid.data());
    geluInPlace(fFfMid);
    applyLinear(layer.linear2, fFfMid.data(), numQuestions, fDelta.data());
    for (size_t i = 0; i < fields.size(); ++i) fields[i] += fDelta[i];
  }

  std::vector<float> finalFields(static_cast<size_t>(numQuestions) * w);
  layerNorm(fields.data(), numQuestions, w, fieldNorm_.weight, fieldNorm_.bias, finalFields.data());
  std::vector<float> finalOptions(static_cast<size_t>(numOptions) * w);
  layerNorm(queries.data(), numOptions, w, optionNorm_.weight, optionNorm_.bias, finalOptions.data());

  const float maxScale = std::log(100.0F);
  const float priorScale = std::exp(std::min(priorLogitScale_, maxScale));
  const float jointScale = std::exp(std::min(jointLogitScale_, maxScale));
  const float gate = 1.0F / (1.0F + std::exp(-residualGate_));

  std::vector<std::vector<float>> allLogits;
  allLogits.reserve(numQuestions);
  std::vector<float> qPlusLast(h);
  optIdx = 0;
  for (uint32_t qi = 0; qi < numQuestions; ++qi) {
    const uint32_t cnt = request.counts[qi];
    const float *qVec = qPool.data() + static_cast<size_t>(qi) * h;
    for (uint32_t d = 0; d < h; ++d) qPlusLast[d] = qVec[d] + lastSeq[d];
    const std::vector<float> targetNorm = normalizedUnit(qPlusLast.data(), h);
    const float *fVec = finalFields.data() + static_cast<size_t>(qi) * w;

    std::vector<float> features(static_cast<size_t>(cnt) * 4 * w);
    for (uint32_t c = 0; c < cnt; ++c) {
      const float *oVec = finalOptions.data() + static_cast<size_t>(optIdx + c) * w;
      float *feat = features.data() + static_cast<size_t>(c) * 4 * w;
      for (uint32_t d = 0; d < w; ++d) {
        feat[d] = fVec[d];
        feat[w + d] = oVec[d];
        feat[2 * w + d] = fVec[d] * oVec[d];
        feat[3 * w + d] = std::fabs(fVec[d] - oVec[d]);
      }
    }
    std::vector<float> resMid(static_cast<size_t>(cnt) * w);
    applyLinear(residual0_, features.data(), cnt, resMid.data());
    geluInPlace(resMid);
    std::vector<float> resOut(cnt);
    applyLinear(residual3_, resMid.data(), cnt, resOut.data());

    std::vector<float> logits(cnt);
    for (uint32_t c = 0; c < cnt; ++c) {
      const std::vector<float> wordNorm = normalizedUnit(words.data() + static_cast<size_t>(optIdx + c) * h, h);
      float priorDot = 0.0F;
      for (uint32_t d = 0; d < h; ++d) priorDot += wordNorm[d] * targetNorm[d];
      const float prior = priorScale * priorDot;
      const float *oVec = finalOptions.data() + static_cast<size_t>(optIdx + c) * w;
      const float joint = jointScale * cosineSimilarity(fVec, oVec, w) + resOut[c];
      logits[c] = prior + gate * joint;
    }
    allLogits.push_back(std::move(logits));
    optIdx += cnt;
  }
  return allLogits;
}

std::vector<std::vector<float>> ClefHead::score(const HeadRequest &request) const {
  std::vector<std::vector<float>> logits = forwardLogits(request);
  for (std::vector<float> &row : logits) {
    for (float v : row)
      if (!std::isfinite(v)) throw std::runtime_error("non-finite Clef scores");
    softmaxInPlace(row.data(), row.size());
    for (float v : row)
      if (!std::isfinite(v)) throw std::runtime_error("non-finite Clef probabilities");
  }
  return logits;
}

}
