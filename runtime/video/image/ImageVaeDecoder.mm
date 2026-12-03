#include "video/image/ImageVaeDecoder.hpp"

#include "AwakeClock.hpp"
#include "metal/abi/QuantFormat.h"
#include "model/WeightStore.hpp"
#include "video/metal/DeviceProfile.hpp"
#include "video/model/WeightFiles.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace splash::video::image {
namespace {

constexpr int32_t D = H3_IMAGE_VAE_HIDDEN, F = H3_IMAGE_VAE_FFN, H = H3_IMAGE_VAE_HEADS, HD = H3_IMAGE_VAE_HEAD_DIM;
constexpr int32_t NP = H3_IMAGE_VAE_PATCH_OUT, C = H3_IMAGE_VAE_LATENT, P = H3_IMAGE_VAE_PATCH;
constexpr int32_t R = H3_IMAGE_VAE_ROTARY, SUFFIX = H3_IMAGE_VAE_REGISTERS + 1;
constexpr int32_t kMaxRows = H3_IMAGE_VAE_TILE_ROWS, kMaxRowsPadded = (kMaxRows + 31) / 32 * 32;
static_assert(H * HD == D, "heads x head width is the decoder's width");
static_assert(R == HD / 2, "RoPE rotates half of each head (rope_dim_ratio 0.5)");

double secondsSince(splash::AwakeClock::time_point t0) { return splash::millisecondsSince(t0) / 1e3; }

VaeParams baseParams(int32_t rows, int32_t S, int32_t Spad, int32_t swizzle) {
  VaeParams p{};
  p.M = rows;
  p.S = S;
  p.Spad = Spad;
  p.TS = H3_IMAGE_VAE_TILE;
  p.H = H;
  p.F = F;
  p.eps = 1e-5f;  // decoder_norm_eps: RMSNorm, q / k norm, LayerNorm
  p.qk_scale_log2 = (1.0f / 8.0f) * 1.4426950408889634f;
  p.swizzle = swizzle;
  return p;
}

} // namespace

ImageVaeDecoder::ImageVaeDecoder(metal::MetalBackend &backend, const std::string &vaeDir, const device::Profile &shared)
    : b_(backend), shared_(shared) {
  batch_ = shared.vaeBatch;
  load(vaeDir);
  const size_t M = static_cast<size_t>(batch_) * kMaxRows;
  x_ = allocate(b_, M * D * 4, "image VAE residual");
  a16_ = allocate(b_, M * D * 2, "image VAE fp16 input");
  o_ = allocate(b_, M * D * 2, "image VAE attention output");
  hidden_ = allocate(b_, M * F * 2, "image VAE SwiGLU output");
  aq_ = allocate(b_, M * F, "image VAE int8 input");
  sa_ = allocate(b_, M * 4, "image VAE row scales");
  const size_t heads = static_cast<size_t>(batch_) * H * kMaxRowsPadded * HD * 2;
  for (metal::MetalBuffer *t : {&q_, &k_, &v_}) *t = allocate(b_, heads, "image VAE Q / K / V");
  cos_ = allocate(b_, static_cast<size_t>(kMaxRows) * R * 4, "image VAE RoPE cos");
  sin_ = allocate(b_, static_cast<size_t>(kMaxRows) * R * 4, "image VAE RoPE sin");
  dummy_ = allocate(b_, 256, "image VAE dummy");
  bad_ = allocate(b_, 16, "image VAE non-finite counter");
}

// The decoder's blob and manifest (install/image_recipe.py vae_units): globals and layers by byte offset, each
// layer's byte range in a Metal buffer of its own, as model::loadVaeDecoder reads the video decoder's.
void ImageVaeDecoder::load(const std::string &dir) {
  using splash::model::WeightStoreError;
  using model::integer;
  const std::string manifestPath = dir + "/manifest_image_dec.json", blob = dir + "/image_vae_dec.bin";
  NSDictionary *manifest = model::readManifest(manifestPath);
  auto fail = [&](const std::string &why) { throw WeightStoreError(manifestPath + ": " + why); };
  NSString *format = manifest[@"format"];
  if (![format isKindOfClass:[NSString class]] || ![format isEqualToString:@"h3-image-vae-dec-w8-v1"])
    fail("not of format h3-image-vae-dec-w8-v1");
  if (integer(manifest[@"had_seed"]) != int64_t(QUANT_VIDEO_W8_SEED))
    fail("its int8 layers are not of format " QUANT_VIDEO_W8 " (Hadamard seed " +
         std::to_string(QUANT_VIDEO_W8_SEED) + ")");
  NSDictionary *dims = manifest[@"dims"];
  if (![dims isKindOfClass:[NSDictionary class]]) fail("no dims");
  auto dim = [&](NSString *key, int64_t want) {
    if (integer(dims[key]) != want)
      fail(std::string("dims.") + key.UTF8String + " is not " + std::to_string(want));
  };
  dim(@"latent", C);
  dim(@"width", D);
  dim(@"heads", H);
  dim(@"head_dim", HD);
  dim(@"ffn", F);
  dim(@"out", NP);
  dim(@"patch", P);
  dim(@"registers", H3_IMAGE_VAE_REGISTERS);
  NSDictionary *tile = manifest[@"tile"];
  if (![tile isKindOfClass:[NSDictionary class]] || integer(tile[@"size"]) != int64_t(kImageVaeTile) ||
      integer(tile[@"min_overlap"]) != int64_t(kImageVaeMinOverlap))
    fail("tiles are not 256 px with 64 px overlaps (ImageTilePlan)");
  NSDictionary *globals = manifest[@"globals"];
  NSArray *layers = manifest[@"layers"];
  const std::optional<int64_t> count = integer(dims[@"layers"]);
  if (![globals isKindOfClass:[NSDictionary class]] || ![layers isKindOfClass:[NSArray class]] || !count ||
      *count < 1 || *count > H3_IMAGE_VAE_LAYERS || int64_t(layers.count) != *count)
    fail("expected globals and dims.layers (1 to " + std::to_string(H3_IMAGE_VAE_LAYERS) + ") layers");
  for (NSDictionary *layer in layers)
    if (![layer isKindOfClass:[NSDictionary class]]) fail("a layer is no object");
  auto reals = [&](NSString *key, size_t n, float *out) {
    NSArray *values = manifest[key];
    if (![values isKindOfClass:[NSArray class]] || values.count != n)
      fail(std::string(key.UTF8String) + " is not " + std::to_string(n) + " numbers");
    for (size_t i = 0; i < n; ++i) {
      id value = values[i];
      if (![value isKindOfClass:[NSNumber class]]) fail(std::string(key.UTF8String) + " holds a non-number");
      out[i] = static_cast<float>([value doubleValue]);  // torch.tensor(list): float32
    }
  };
  reals(@"latents_mean", C, latentMean_.data());
  reals(@"latents_std", C, latentStd_.data());
  reals(@"pixel_mean", 3, pixelMean_.data());
  reals(@"pixel_std", 3, pixelStd_.data());
  NSDictionary *rope = manifest[@"rope"];
  NSNumber *theta = [rope isKindOfClass:[NSDictionary class]] ? rope[@"theta"] : nil;
  NSNumber *ratio = [rope isKindOfClass:[NSDictionary class]] ? rope[@"ratio"] : nil;
  if (![theta isKindOfClass:[NSNumber class]] || ![ratio isKindOfClass:[NSNumber class]] ||
      [ratio doubleValue] * HD != double(R) || !([theta doubleValue] > 0))
    fail("rope is not {theta > 0, ratio 0.5}");
  ropeTheta_ = [theta doubleValue];

  const model::WeightSource source(blob);
  if (integer(manifest[@"bytes"]) != int64_t(source.bytes())) fail("bytes differs from " + blob + "'s size");
  // regions: globals, then one per layer (from its smallest offset to the next layer's)
  std::vector<int64_t> starts{0};
  for (NSDictionary *layer in layers) {
    int64_t first = std::numeric_limits<int64_t>::max();
    for (id key in layer) first = std::min(first, integer(layer[key]).value_or(first));
    starts.push_back(first);
  }
  starts.push_back(static_cast<int64_t>(source.bytes()));
  std::vector<std::pair<int64_t, int64_t>> ranges;
  for (size_t i = 0; i + 1 < starts.size(); ++i) {
    if (starts[i + 1] < starts[i]) fail("layers out of order");
    const auto bytes = static_cast<uint64_t>(starts[i + 1] - starts[i]);
    regions_.push_back(allocate(b_, bytes, "image VAE weights"));
    model::read(source, static_cast<uint64_t>(starts[i]), bytes, regions_.back().contents());
    ranges.push_back({starts[i], starts[i + 1]});
  }
  auto ref = [&](NSDictionary *record, NSString *key, BufferView &view) {
    const std::optional<int64_t> offset = integer(record[key]);
    if (!offset) throw WeightStoreError(blob + ": missing " + key.UTF8String);
    for (size_t i = 0; i < ranges.size(); ++i)
      if (*offset >= ranges[i].first && *offset < ranges[i].second) {
        view = {regions_[i], static_cast<uint64_t>(*offset - ranges[i].first)};
        return;
      }
    throw WeightStoreError(blob + ": offset of " + key.UTF8String + " outside the file");
  };
  ref(globals, @"we", embed_);
  ref(globals, @"be", embedBias_);
  ref(globals, @"reg", registers_);
  ref(globals, @"lnw", lnWeight_);
  ref(globals, @"lnb", lnBias_);
  ref(globals, @"wp", proj_);
  ref(globals, @"bp", projBias_);
  ref(globals, @"sg1024", signs1024_);
  ref(globals, @"sg4096", signs4096_);
  layers_.resize(layers.count);
  for (NSUInteger l = 0; l < layers.count; ++l) {
    NSDictionary *r = layers[l];
    ImageVaeLayerWeights &L = layers_[l];
    ref(r, @"wqkv", L.qkv);
    ref(r, @"qqkv", L.qkvScale);
    ref(r, @"bqkv", L.qkvBias);
    ref(r, @"wo", L.out);
    ref(r, @"qo", L.outScale);
    ref(r, @"bo", L.outBias);
    ref(r, @"w1", L.fc1);
    ref(r, @"q1", L.fc1Scale);
    ref(r, @"b1", L.fc1Bias);
    ref(r, @"w2", L.fc2);
    ref(r, @"q2", L.fc2Scale);
    ref(r, @"b2", L.fc2Bias);
    ref(r, @"s1", L.scale1);
    ref(r, @"s2", L.scale2);
    ref(r, @"n1", L.norm1);
    ref(r, @"n2", L.norm2);
  }
}

// MiniMaxH3ImageRotaryPosEmbed over a TH x TW tile (autoencoder_kl_minimax_h3_image.py:286-304,460-484), in fp32 as
// torch computes it: positions 2 ((i + 0.5) / n) - 1 per axis; inv_freq = 1 / theta^(k / 8), k < 8; angles
// (fp32(2 pi) x position) x inv_freq; per row [h angles 8 | w angles 8], twice. The 5 suffix rows sit at position 0.
void ImageVaeDecoder::rope(int32_t TH, int32_t TW) {
  const int32_t S = TH * TW + SUFFIX;
  constexpr int32_t kFreqs = R / 4;
  float inv[kFreqs];
  for (int32_t k = 0; k < kFreqs; ++k)
    inv[k] = 1.0f / std::pow(static_cast<float>(ropeTheta_), static_cast<float>(k) * (4.0f / float(R)));
  const float twoPi = static_cast<float>(2.0 * M_PI);
  auto position = [](int32_t i, int32_t n) {
    const float centred = (static_cast<float>(i) + 0.5f) / static_cast<float>(n);
    return 2.0f * centred - 1.0f;
  };
  float *cs = static_cast<float *>(cos_.contents()), *sn = static_cast<float *>(sin_.contents());
  for (int32_t row = 0; row < S; ++row) {
    float angles[2 * kFreqs];
    if (row < TH * TW) {
      const float py = twoPi * position(row / TW, TH), px = twoPi * position(row % TW, TW);
      for (int32_t k = 0; k < kFreqs; ++k) {
        angles[k] = py * inv[k];
        angles[kFreqs + k] = px * inv[k];
      }
    } else {
      std::fill(angles, angles + 2 * kFreqs, 0.0f);
    }
    for (int32_t d = 0; d < R; ++d) {
      const float a = angles[d % (2 * kFreqs)];
      cs[size_t(row) * R + d] = std::cos(a);
      sn[size_t(row) * R + d] = std::sin(a);
    }
  }
}

// X fp32 (norm) or fp16 (plain) -> fp16 y, or int8 + scale into the shared int8 input
void ImageVaeDecoder::producer(Encoder &e, const char *kernel, const metal::MetalBuffer &x, int32_t rows, int32_t K,
                               int32_t groups, BufferView normWeight, BufferView normBias, BufferView signs,
                               const metal::MetalBuffer &y) {
  VaeParams p = baseParams(rows, S_, Spad_, shared_.vaeSwizzle);
  p.K = K;
  e.pipeline(kernel);
  e.bind(x, 0);
  e.bind(aq_, 1);
  e.bind(sa_, 2);
  e.bind(y ? y : dummy_, 3);
  e.bind(normWeight ? normWeight : BufferView{dummy_}, 4);
  e.bind(normBias ? normBias : BufferView{dummy_}, 5);
  e.bind(signs ? signs : BufferView{dummy_}, 6);
  e.bytes(p, 7);
  e.dispatch(size3(rows), size3(16 * (K / 128) / groups));
}

void ImageVaeDecoder::gemm(Encoder &e, const char *kernel, device::Tile tile, int32_t swizzle, const BufferView &a,
                           int32_t rows, int32_t N, int32_t K, BufferView w, BufferView scale, BufferView bias,
                           const BufferView &y, int32_t ldo, BufferView aux, BufferView aux2) {
  VaeParams p = baseParams(rows, S_, Spad_, swizzle);
  p.N = N;
  p.K = K;
  p.ldo = ldo;
  e.pipeline(kernel);
  e.bind(a, 0);
  e.bind(w, 1);
  e.bind(sa_, 2);
  e.bind(scale ? scale : BufferView{dummy_}, 3);
  e.bind(bias, 4);
  e.bind(y ? y : BufferView{dummy_}, 5);
  e.bind(aux ? aux : BufferView{dummy_}, 6);
  e.bytes(p, 7);
  e.bind(q_, 8);
  e.bind(k_, 9);
  e.bind(v_, 10);
  e.bind(aux2 ? aux2 : BufferView{dummy_}, 11);
  e.dispatch(size3((N + tile.tn - 1) / tile.tn, (rows + tile.tm - 1) / tile.tm), size3(32 * tile.nsg));
}

void ImageVaeDecoder::glu(Encoder &e, int32_t rows, const ImageVaeLayerWeights &w) {
  VaeParams p = baseParams(rows, S_, Spad_, shared_.vaeSwizzle);
  p.N = F;
  p.K = D;
  e.pipeline(shared_.vaeGlu);
  e.bind(aq_, 0);
  e.bind(w.fc1, 1);
  e.bind(sa_, 2);
  e.bind(w.fc1Scale, 3);
  e.bind(w.fc1Bias, 4);
  e.bind(hidden_, 5);
  e.bytes(p, 6);
  const device::Tile t = shared_.vaeTile;
  e.dispatch(size3(F / t.tn, (rows + t.tm - 1) / t.tm), size3(32 * t.nsg));
}

void ImageVaeDecoder::attention(Encoder &e, int32_t tiles) {
  VaeParams p = baseParams(tiles * S_, S_, Spad_, shared_.vaeSwizzle);
  p.ldo = D;
  const int32_t ns = shared_.vaeAttentionSimdgroups, rows = shared_.vaeAttentionRows * ns;
  e.pipeline(shared_.vaeAttention);
  e.bind(q_, 0);
  e.bind(k_, 1);
  e.bind(v_, 2);
  e.bind(o_, 3);
  e.bytes(p, 4);
  e.dispatch(size3((Spad_ + rows - 1) / rows, H, tiles), size3(32 * ns));
}

// One transformer layer over the batch rows (MiniMaxH3ImageTransformerBlock).
void ImageVaeDecoder::layer(Encoder &e, const ImageVaeLayerWeights &w, int32_t tiles) {
  const int32_t M = tiles * S_;
  // the image copy of the video QKV template, with the tile compiled into it
  const device::Tile tq{H3_VAE_QKV_TM, H3_VAE_TN, H3_VAE_NSG}, t = shared_.vaeTile;
  const int32_t groups = shared_.vaeProducerGroups;
  // attention half
  producer(e, "vae_producer_rms_i8", x_, M, D, groups, w.norm1, {}, signs1024_, {});
  gemm(e, "image_vae_qkv_i8", tq, shared_.vaeSwizzle, aq_, M, 3 * D, D, w.qkv, w.qkvScale, w.qkvBias, {}, 0, cos_,
       sin_);
  attention(e, tiles);
  producer(e, "vae_producer_i8", o_, M, D, groups, {}, {}, signs1024_, {});
  gemm(e, shared_.vaeGemm, t, shared_.vaeResidualSwizzle, aq_, M, D, D, w.out, w.outScale, w.outBias, x_, D, w.scale1,
       {});
  // MLP half
  producer(e, "vae_producer_rms_i8", x_, M, D, groups, w.norm2, {}, signs1024_, {});
  glu(e, M, w);
  producer(e, "vae_producer_ffn_i8", hidden_, M, F, shared_.vaeFfnProducerGroups, {}, {}, signs4096_, {});
  gemm(e, shared_.vaeGemm, t, shared_.vaeResidualSwizzle, aq_, M, D, F, w.fc2, w.fc2Scale, w.fc2Bias, x_, D, w.scale2,
       {});
}

void ImageVaeDecoder::decode(const float *latents, int32_t latentHeight, int32_t latentWidth,
                             std::vector<uint8_t> &rgb) {
  const auto tStart = splash::AwakeClock::now();
  stats_ = ImageVaeDecodeStats{};
  const int32_t LH = latentHeight, LW = latentWidth;
  const int32_t HP = LH * P, WP = LW * P;
  const ImageTilePlan plan = ImageTilePlan::of(HP, WP);
  const int32_t nty = plan.tilesY(), ntx = plan.tilesX(), tiles = nty * ntx;
  // every tile of an axis has one length (ImageTilePlan): 256 px, or the whole axis when it is at most 256 px
  const int32_t TH = plan.heights[0] / P, TW = plan.widths[0] / P;
  S_ = TH * TW + SUFFIX;
  Spad_ = (S_ + 31) / 32 * 32;
  rope(TH, TW);
  // Q / K / V rows past S stay finite (attention multiplies their V rows by 0)
  for (metal::MetalBuffer *t : {&q_, &k_, &v_}) std::memset(t->contents(), 0, t->sizeBytes());
  // de-normalised latents (decoders.py:154: latents * std + mean, fp32), channels-last for the embedding
  const size_t cells = size_t(LH) * size_t(LW);
  const metal::MetalBuffer latentBuffer = allocate(b_, cells * C * sizeof(float), "image VAE latents");
  float *lat = static_cast<float *>(latentBuffer.contents());
  for (int32_t c = 0; c < C; ++c)
    for (size_t i = 0; i < cells; ++i) {
      const float scaled = latents[size_t(c) * cells + i] * latentStd_[size_t(c)];
      lat[i * C + size_t(c)] = scaled + latentMean_[size_t(c)];
    }
  // the proj_out ring: tile k at slot k % ring; a batch never wraps (ring is a multiple of the batch) and never
  // overwrites the tile row above it (ring >= tiles per row + batch)
  const int32_t ring = ((ntx + batch_ - 1) / batch_ + 1) * batch_;
  const metal::MetalBuffer ringBuffer = allocate(b_, size_t(ring) * size_t(S_) * NP * sizeof(float),
                                                 "image VAE proj_out ring");
  const metal::MetalBuffer tileBuffer = allocate(b_, size_t(tiles) * sizeof(ImageVaeTile), "image VAE tiles");
  auto *records = static_cast<ImageVaeTile *>(tileBuffer.contents());
  for (int32_t k = 0; k < tiles; ++k) {
    const int32_t i = k / ntx, j = k % ntx;
    ImageVaeTile t{};
    t.y0 = plan.ys[size_t(i)];
    t.x0 = plan.xs[size_t(j)];
    t.top = i > 0 ? plan.ovy[size_t(i - 1)] : 0;
    t.left = j > 0 ? plan.ovx[size_t(j - 1)] : 0;
    t.keptH = plan.keptHeight(i);
    t.keptW = plan.keptWidth(j);
    t.slot = k % ring;
    t.slotUp = i > 0 ? (k - ntx) % ring : 0;
    t.slotLeft = j > 0 ? (k - 1) % ring : 0;
    records[k] = t;
  }
  const size_t canvasBytes = size_t(HP) * size_t(WP) * 3;
  const metal::MetalBuffer canvas = allocate(b_, canvasBytes, "image VAE canvas");
  std::memset(bad_.contents(), 0, 16);

  ImageVaeEmbedParams ep{};
  ep.S = S_;
  ep.TH = TH;
  ep.TW = TW;
  ep.LH = LH;
  ep.LW = LW;
  ImageVaeFinishParams fp{};
  fp.S = S_;
  fp.TW = TW;
  fp.TPH = TH * P;
  fp.TPW = TW * P;
  fp.H = HP;
  fp.W = WP;
  for (int c = 0; c < 3; ++c) {
    fp.pm[c] = pixelMean_[size_t(c)];
    fp.ps[c] = pixelStd_[size_t(c)];
  }
  std::optional<metal::CommandTicket> previous;
  for (int32_t k0 = 0; k0 < tiles; k0 += batch_) {
    // the batch's command: embed, layers, LayerNorm + proj_out into its ring slots, stitch
    const int32_t nb = std::min(batch_, tiles - k0), M = nb * S_;
    const BufferView batchTiles{tileBuffer, uint64_t(k0) * sizeof(ImageVaeTile)};
    Encoder e(b_);
    ep.M = M;
    e.pipeline("image_vae_embed");
    e.bind(latentBuffer, 0);
    e.bind(embed_, 1);
    e.bind(embedBias_, 2);
    e.bind(registers_, 3);
    e.bind(x_, 4);
    e.bind(batchTiles, 5);
    e.bytes(ep, 6);
    e.dispatchThreads(size3(D / 4, M), size3(64, 4));
    for (const ImageVaeLayerWeights &w : layers_) layer(e, w, nb);
    producer(e, "vae_producer_ln_f16", x_, M, D, shared_.vaeProducerGroups, lnWeight_, lnBias_, {}, a16_);
    const uint64_t slotBytes = uint64_t(S_) * NP * sizeof(float);
    gemm(e, shared_.vaeProj, shared_.vaeTile, shared_.vaeSwizzle, a16_, M, NP, D, proj_, {}, projBias_,
         BufferView{ringBuffer, uint64_t(k0 % ring) * slotBytes}, NP, {}, {});
    e.pipeline("image_vae_finish");
    e.bind(ringBuffer, 0);
    e.bind(batchTiles, 1);
    e.bind(canvas, 2);
    e.bind(bad_, 3);
    e.bytes(fp, 4);
    e.dispatchThreads(size3(fp.TPW, fp.TPH, nb), size3(32, 8));
    // one command in flight: batch b starts once batch b - 1 completed (it reads b - 1's ring slots)
    if (previous) stats_.gpuS += wait(*previous);
    previous = submit(b_, e);
    ++stats_.commands;
  }
  if (previous) stats_.gpuS += wait(*previous);
  rgb.resize(canvasBytes);
  std::memcpy(rgb.data(), canvas.contents(), canvasBytes);
  stats_.tiles = tiles;
  stats_.wallS = secondsSince(tStart);
  stats_.nonfinite = static_cast<const uint32_t *>(bad_.contents())[0];
  stats_.deviceMb = deviceMb(b_);
}

} // namespace splash::video::image
