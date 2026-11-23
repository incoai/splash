#include "video/image/ImagePrep.hpp"

#include "metal/abi/video/Layout.h"
#include "video/model/Prep.hpp"
#include "video/model/WeightFiles.hpp"
#include "video/ops/PrepOps.hpp"

#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <utility>

namespace splash::video::image {
namespace {

constexpr int32_t kD = H3_DIT_HIDDEN, kTextDim = kImageTextDim;
constexpr int32_t kAdaOut = H3_MODALITIES * H3_ADA_ROWS * kD, kFinalOut = 2 * kD;
constexpr int32_t kHeads = H3_DIT_HEADS, kHeadDim = H3_DIT_HEAD_DIM, kInner = H3_DIT_INNER, kFfn = H3_DIT_FFN;
constexpr int32_t kRefinerBlocks = 2;
constexpr float kEps = 1e-5f;  // norm_eps, qk_norm_eps (model::Prep's)
constexpr size_t kTag = size_t(H3_ADA_ROWS) * kD;
constexpr int32_t kAdaSlots = 3, kFinalSlots = 3;  // the blocks' and the final layer's adaLN slots (video, text, audio)

// GPU scratch buffers by name (model::Prep's).
struct Buffers {
  metal::MetalBackend &b;
  std::map<std::string, metal::MetalBuffer> m;
  void make(const std::string &name, std::vector<int64_t> shape, size_t elem) {
    size_t n = 1;
    for (int64_t d : shape) n *= size_t(d);
    m[name] = allocate(b, n * elem, name);
  }
  BufferView operator[](const std::string &name) const { return BufferView{m.at(name)}; }
  template <class T>
  const T *host(const std::string &name) const { return static_cast<const T *>(m.at(name).contents()); }
  void *contents(const std::string &name) const { return m.at(name).contents(); }
};

// A buffer holding the checkpoint's tensor `name` (model::Prep's).
metal::MetalBuffer resident(metal::MetalBackend &b, const model::SafetensorsCheckpoint &checkpoint,
                            const std::string &name, const char *dtype, const std::vector<int64_t> &shape) {
  const model::SourceTensor &source = model::tensor(checkpoint, name, dtype, shape);
  metal::MetalBuffer buffer = allocate(b, source.bytes, name);
  model::read(source, buffer.contents());
  return buffer;
}

} // namespace

size_t ImagePrepared::adaBlocksPerStep() const { return size_t(H3_DIT_BLOCKS) * kAdaSlots * kTag; }
size_t ImagePrepared::adaFinalPerStep() const { return size_t(kFinalSlots) * kFinalOut; }

// The token refiner of model::Prep::run (video/model/Prep.mm, its text path), its buffers, weights and dispatches in
// the same order, without the runtime adapter's LoRA.
std::vector<uint16_t> ImagePrep::refineText(metal::MetalBackend &b, const std::string &ditDir, const float *hidden,
                                            int32_t L) {
  const model::SafetensorsCheckpoint dit(ditDir);
  ops::PrepOps op;
  Buffers buf{b, {}};
  buf.make("hidden", {L, kTextDim}, 4);
  std::memcpy(buf.contents("hidden"), hidden, size_t(L) * kTextDim * 4);
  buf.make("x0", {L, kTextDim}, 2);
  buf.make("cp", {L, kD}, 2);
  {  // the refiner blocks share one set of scratch rows (they run in order; block 1 reads block 0's x2 before it
     // writes x1 and x2)
    const std::string s = "b_";
    buf.make(s + "n1", {L, kD}, 2);
    buf.make(s + "qkv", {L, 3 * kInner}, 2);
    buf.make(s + "qn", {L * kHeads, kHeadDim}, 2);
    buf.make(s + "kn", {L * kHeads, kHeadDim}, 2);
    buf.make(s + "att", {L, kInner}, 2);
    buf.make(s + "o", {L, kD}, 2);
    buf.make(s + "x1", {L, kD}, 2);
    buf.make(s + "n2", {L, kD}, 2);
    buf.make(s + "f1", {L, 2 * kFfn}, 2);
    buf.make(s + "act", {L, kFfn}, 2);
    buf.make(s + "m", {L, kD}, 2);
    buf.make(s + "x2", {L, kD}, 2);
  }
  buf.make("final", {L, kD}, 2);
  auto weight = [&](const std::string &name, const char *dtype, const std::vector<int64_t> &shape) {
    return BufferView{resident(b, dit, name, dtype, shape)};
  };
  const BufferView cpW = weight("condition_proj.weight", "BF16", {kD, kTextDim});
  const BufferView cpB = weight("condition_proj.bias", "BF16", {kD});
  const BufferView finalNorm = weight("token_refiner.final_norm.weight", "BF16", {kD});
  struct RefinerBlock {
    BufferView norm1, qkv, qNorm, kNorm, out, norm2, fc1, fc2;
  } rb[kRefinerBlocks];
  for (int blk = 0; blk < kRefinerBlocks; ++blk) {
    const std::string s = "token_refiner.blocks." + std::to_string(blk) + ".";
    rb[blk].norm1 = weight(s + "norm1.weight", "BF16", {kD});
    rb[blk].qkv = weight(s + "attn.qkv_proj.weight", "BF16", {3 * kInner, kD});
    rb[blk].qNorm = weight(s + "attn.q_norm.weight", "BF16", {kHeadDim});
    rb[blk].kNorm = weight(s + "attn.k_norm.weight", "BF16", {kHeadDim});
    rb[blk].out = weight(s + "attn.out_proj.weight", "BF16", {kD, kInner});
    rb[blk].norm2 = weight(s + "norm2.weight", "BF16", {kD});
    rb[blk].fc1 = weight(s + "mlp.fc1.weight", "BF16", {2 * kFfn, kD});
    rb[blk].fc2 = weight(s + "mlp.fc2.weight", "BF16", {kD, kFfn});
  }
  const float attnScale = static_cast<float>(std::pow(double(kHeadDim), -0.5));
  {
    Encoder e(b);
    op.castBf16(e, buf["hidden"], buf["x0"], L * kTextDim);
    op.linear(e, false, buf["x0"], cpW, cpB, buf["cp"], L, kD, kTextDim);
    std::string x = "cp";
    for (int blk = 0; blk < kRefinerBlocks; ++blk) {
      const std::string s = "b_";
      const RefinerBlock &r = rb[blk];
      op.rms(e, buf[x], r.norm1, buf[s + "n1"], L, kD, kD, kD, kEps);
      op.linear(e, false, buf[s + "n1"], r.qkv, {}, buf[s + "qkv"], L, 3 * kInner, kD);
      op.rms(e, buf[s + "qkv"], r.qNorm, buf[s + "qn"], L * kHeads, kHeadDim, 3 * kHeadDim, kHeadDim, kEps);
      op.rms(e, buf[s + "qkv"] + size_t(kHeadDim) * 2, r.kNorm, buf[s + "kn"], L * kHeads, kHeadDim, 3 * kHeadDim,
             kHeadDim, kEps);
      const ops::PrepOps::AttnStrides st{kHeadDim, kInner, kHeadDim, kInner, 3 * kHeadDim, 3 * kInner, kHeadDim, kInner};
      op.attention(e, buf[s + "qn"], buf[s + "kn"], buf[s + "qkv"] + size_t(2 * kHeadDim) * 2, buf[s + "att"], L,
                   kHeads, attnScale, st);
      op.linear(e, false, buf[s + "att"], r.out, {}, buf[s + "o"], L, kD, kInner);
      op.add(e, buf[x], buf[s + "o"], buf[s + "x1"], L * kD);
      op.rms(e, buf[s + "x1"], r.norm2, buf[s + "n2"], L, kD, kD, kD, kEps);
      op.linear(e, false, buf[s + "n2"], r.fc1, {}, buf[s + "f1"], L, 2 * kFfn, kD);
      op.swiglu(e, buf[s + "f1"], buf[s + "act"], L, kFfn);
      op.linear(e, false, buf[s + "act"], r.fc2, {}, buf[s + "m"], L, kD, kFfn);
      op.add(e, buf[s + "x1"], buf[s + "m"], buf[s + "x2"], L * kD);
      x = s + "x2";
    }
    op.rms(e, buf[x], finalNorm, buf["final"], L, kD, kD, kD, kEps);
    video::run(b, e);
  }
  return std::vector<uint16_t>(buf.host<uint16_t>("final"), buf.host<uint16_t>("final") + size_t(L) * kD);
}

std::vector<uint16_t> ImagePrep::rope(metal::MetalBackend &b, const ImageLayout &layout) {
  model::Prepared p;
  p.rows = layout.rows();
  p.pos = layout.positions();
  model::Prep::rope(b, p);
  return std::move(p.rope);
}

void ImagePrep::gatherAdaLn(const std::vector<uint16_t> &blockTables, const std::vector<uint16_t> &finalTable,
                            const ImageSchedule &s, std::vector<uint16_t> &adaBlocks, std::vector<uint16_t> &adaFinal) {
  const size_t T = s.table.size();
  const int32_t steps = s.steps();
  adaBlocks.assign(size_t(steps) * H3_DIT_BLOCKS * kAdaSlots * kTag, 0);
  adaFinal.assign(size_t(steps) * kFinalSlots * kFinalOut, 0);
  for (int32_t sp = 0; sp < steps; ++sp) {
    const size_t row = size_t(s.tableRows[size_t(sp)]);
    for (int m = 0; m < kFinalSlots; ++m)  // the official final layer: the row's timestep alone
      std::memcpy(&adaFinal[(size_t(sp) * kFinalSlots + m) * kFinalOut], &finalTable[row * kFinalOut], kFinalOut * 2);
    for (int i = 0; i < H3_DIT_BLOCKS; ++i) {
      const uint16_t *table = &blockTables[size_t(i) * T * kAdaOut];
      for (int m = 0; m < kAdaSlots; ++m)
        std::memcpy(&adaBlocks[((size_t(sp) * H3_DIT_BLOCKS + i) * kAdaSlots + m) * kTag], &table[row * kAdaOut + m * kTag],
                    kTag * 2);
    }
  }
}

void ImagePrep::readAdaLn(const std::string &ditDir, const ImageSchedule &s, std::vector<uint16_t> &adaBlocks,
                          std::vector<uint16_t> &adaFinal) {
  const model::SafetensorsCheckpoint dit(ditDir);
  const int64_t T = static_cast<int64_t>(s.table.size());
  const model::SourceTensor &stored = model::tensor(dit, "adaln.image.table", "F32", {T});
  std::vector<float> table(static_cast<size_t>(T));
  model::read(stored, table.data());
  if (std::memcmp(table.data(), s.table.data(), size_t(T) * 4) != 0)
    throw std::invalid_argument("image prep: " + ditDir + " holds the adaLN tables of other timesteps");
  std::vector<uint16_t> finalTable(size_t(T) * kFinalOut), blockTables(size_t(H3_DIT_BLOCKS) * T * kAdaOut);
  model::read(model::tensor(dit, "adaln.image.final", "BF16", {T, kFinalOut}), finalTable.data());
  for (int i = 0; i < H3_DIT_BLOCKS; ++i)
    model::read(model::tensor(dit, "blocks." + std::to_string(i) + ".adaln.table", "BF16", {T, kAdaOut}),
                &blockTables[size_t(i) * T * kAdaOut]);
  gatherAdaLn(blockTables, finalTable, s, adaBlocks, adaFinal);
}

std::vector<float> rowsOfLatents(const ImageGeometry &g, const float *latents) {
  constexpr int32_t C = kImageLatentChannels;
  const int32_t Hh = g.latentHeight, Ww = g.latentWidth, gw = g.gridW;
  std::vector<float> rows(size_t(g.targetRows) * kImageRowChannels);
  for (int32_t y = 0; y < g.gridH; ++y)
    for (int32_t x = 0; x < gw; ++x)
      for (int32_t c = 0; c < C; ++c)
        for (int32_t py = 0; py < 2; ++py)
          for (int32_t px = 0; px < 2; ++px)
            rows[(size_t(y) * gw + x) * kImageRowChannels + c * 4 + py * 2 + px] =
                latents[(size_t(c) * Hh + 2 * y + py) * Ww + 2 * x + px];
  return rows;
}

std::vector<float> latentsOfRows(const ImageGeometry &g, const float *rows) {
  constexpr int32_t C = kImageLatentChannels;
  const int32_t Hh = g.latentHeight, Ww = g.latentWidth, gw = g.gridW;
  std::vector<float> latents(static_cast<size_t>(g.latentValues()));
  for (int32_t y = 0; y < g.gridH; ++y)
    for (int32_t x = 0; x < gw; ++x)
      for (int32_t c = 0; c < C; ++c)
        for (int32_t py = 0; py < 2; ++py)
          for (int32_t px = 0; px < 2; ++px)
            latents[(size_t(c) * Hh + 2 * y + py) * Ww + 2 * x + px] =
                rows[(size_t(y) * gw + x) * kImageRowChannels + c * 4 + py * 2 + px];
  return latents;
}

std::vector<float> ImagePrep::noise(TorchGenerator &generator, const ImageGeometry &g) {
  const size_t count = size_t(g.latentValues());
  std::vector<float> latents(count);
  generator.randn(count, latents.data());
  // torch (1, 24, 1, h, w) -> rows
  return rowsOfLatents(g, latents.data());
}

ImagePrepared ImagePrep::run(metal::MetalBackend &b, const std::string &ditDir, const ImageSchedule &schedule,
                             const ImageGeometry &geometry, const float *hidden, int32_t textRows, uint64_t seed) {
  ImagePrepared p;
  p.geometry = geometry;
  p.schedule = schedule;
  p.layout = ImageLayout::build(geometry, textRows);
  p.text = refineText(b, ditDir, hidden, textRows);
  p.rope = rope(b, p.layout);
  TorchGenerator generator(seed);
  p.noise = noise(generator, geometry);
  readAdaLn(ditDir, p.schedule, p.adaBlocks, p.adaFinal);
  return p;
}

} // namespace splash::video::image
