// The shared kernels Hy4's residual and Engram run on
// (kernels/shared/manifold_hyper_connection.metal, engram.metal) through
// ops::ManifoldHyperConnection and ops::Engram, against CPU references (its
// latent attention is hy4_forward_kernels_test's and hy4_indexer_test's):
// - the hyper-connected residual's streams, four copies of each row's
//   embedding;
// - the Engram: the host's hash of each token's table rows against
//   DeepSeek's engram.py reference values (products past int64 that wrap,
//   negative ones that Python's modulo takes), Hy4's E4M3 table rows, its GPU
//   verify hash against the host's, packed and not, and its gate of the
//   projected value into each stream.
#include "../../../runtime/metal/CommandGraph.hpp"
#include "../../../runtime/metal/MetalBackend.hpp"
#include "../../../runtime/model/EngramHash.hpp"
#include "../../../runtime/ops/Engram.hpp"
#include "ops/Embedding.hpp"
#include "../../../runtime/ops/ManifoldHyperConnection.hpp"
#include "../../../runtime/ops/Weights.hpp"
#include "metal/abi/ManifoldHyperConnection.h"
#include "metal/abi/VerifyTree.h"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using splash::metal::BufferStorage;
using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::metal::MetalBuffer;
namespace ops = splash::ops;

int failures = 0;
void check(bool ok, const std::string &what) {
  std::cout << what << (ok ? " ok" : " FAIL") << '\n';
  if (!ok) ++failures;
}

uint16_t bf16(float v) {
  uint32_t bits;
  std::memcpy(&bits, &v, 4);
  bits += 0x7FFF + ((bits >> 16) & 1);
  return uint16_t(bits >> 16);
}
float f32(uint16_t v) {
  const uint32_t bits = uint32_t(v) << 16;
  float out;
  std::memcpy(&out, &bits, 4);
  return out;
}
double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

template <class T> MetalBuffer upload(MetalBackend &backend, const std::vector<T> &values) {
  MetalBuffer buffer = backend.allocateBuffer(std::max<uint64_t>(values.size() * sizeof(T), 16), BufferStorage::Shared,
                                              "latent-kernels-test");
  std::memcpy(buffer.contents(), values.data(), values.size() * sizeof(T));
  return buffer;
}
template <class T> std::vector<T> download(const MetalBuffer &buffer, size_t count) {
  std::vector<T> out(count);
  std::memcpy(out.data(), buffer.contents(), count * sizeof(T));
  return out;
}
std::vector<float> randoms(std::mt19937 &rng, size_t n, float scale) {
  std::normal_distribution<float> d(0.0f, scale);
  std::vector<float> v(n);
  for (float &x : v) x = d(rng);
  return v;
}
MetalBuffer scratch(MetalBackend &backend, uint64_t bytes) {
  return backend.allocateBuffer(bytes, BufferStorage::Shared, "latent-kernels-test");
}
void run(MetalBackend &backend, CommandGraph &graph) {
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
}
// A residual of four streams of 5120 values.
constexpr uint32_t kHidden = 5120, kStreams = MHC_STREAMS, kWidth = kStreams * kHidden;
constexpr ops::ManifoldHyperShape kShape{kHidden, 20, 1e-6f, 1e-20f};

void streamInitTest(MetalBackend &backend) {
  constexpr uint32_t rows = 3;
  std::mt19937 rng(5);
  std::vector<uint16_t> embedding(size_t(rows) * kHidden);
  for (uint16_t &v : embedding) v = bf16(std::normal_distribution<float>(0.0f, 1.0f)(rng));
  MetalBuffer embeddingBuffer = upload(backend, embedding), streams = scratch(backend, uint64_t{rows} * kWidth * 4);
  CommandGraph graph;
  ops::ManifoldHyperConnection::addInit(graph, embeddingBuffer, streams, kShape, rows);
  run(backend, graph);
  const std::vector<float> got = download<float>(streams, size_t(rows) * kWidth);
  bool same = true;
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t s = 0; s < kStreams; ++s)
      for (uint32_t d = 0; d < kHidden; ++d)
        same = same && got[(size_t(r) * kStreams + s) * kHidden + d] == f32(embedding[size_t(r) * kHidden + d]);
  check(same, "hyper-connection streams: four copies of each row's embedding");
}

// engram.py's engram_hashes of a sequence (DeepSeek's Engram, which Hy4's
// follows), with tables of 2 layers of 4-grams, 8 heads, whose multipliers
// overflow int64 (random tables; the token map holds the sequence's ids
// alone).
constexpr std::array<int64_t, 8> kEngramMultipliers{
    1769655988976616416, 3516042887798735572, 3247077371564470436,
    937296870971958950, 2828805267852691130, 3872124906513254192,
    4596580183478664977, 3579363423271359924};
constexpr std::array<int64_t, 48> kEngramPrimes{
    384006161, 384005161, 384004161, 384003161, 384002161, 384001161,
    384000161, 383999161, 383998161, 383997161, 383996161, 383995161,
    383994161, 383993161, 383992161, 383991161, 383990161, 383989161,
    383988161, 383987161, 383986161, 383985161, 383984161, 383983161,
    384016663, 384015666, 384014669, 384013672, 384012675, 384011678,
    384010681, 384009684, 384008687, 384007690, 384006693, 384005696,
    384004699, 384003702, 384002705, 384001708, 384000711, 383999714,
    383998717, 383997720, 383996723, 383995726, 383994729, 383993732};
constexpr std::array<int64_t, 48> kEngramOffsets{
    0, 1000003, 2000006, 3000009, 4000012, 5000015,
    6000018, 7000021, 8000024, 9000027, 10000030, 11000033,
    12000036, 13000039, 14000042, 15000045, 16000048, 17000051,
    18000054, 19000057, 20000060, 21000063, 22000066, 23000069,
    0, 999983, 1999966, 2999949, 3999932, 4999915,
    5999898, 6999881, 7999864, 8999847, 9999830, 10999813,
    11999796, 12999779, 13999762, 14999745, 15999728, 16999711,
    17999694, 18999677, 19999660, 20999643, 21999626, 22999609};
constexpr std::array<uint32_t, 8> kEngramTokens{
    0, 2, 128799, 5, 129279, 77,
    77, 1};
constexpr std::array<int32_t, 8> kEngramMapped{
    66469, 2244, 37655, 51064, 89054, 14768,
    14768, 79769};
constexpr std::array<uint32_t, 384> kEngramRows{
    12791501, 305834875, 247652088, 222249301, 229626514, 269783727,
    342720940, 64438992, 217177000, 95052986, 323919133, 135782119,
    298633266, 44483252, 141319399, 205147546, 79354980, 139539822,
    163726664, 151915506, 104106348, 404284351, 284478193, 128674035,
    146828700, 34089793, 315507039, 223050103, 140734651, 68560683,
    6528199, 338646883, 369791549, 203260405, 71594351, 358799083,
    296862212, 269790431, 277583740, 320242139, 278377932, 75096893,
    326047239, 263230539, 270646507, 348295143, 112181718, 330296687,
    135461734, 203145159, 288624584, 7896848, 128969273, 267837698,
    40501962, 214963387, 183860228, 22080061, 226236055, 28334888,
    196367882, 346338876, 94255709, 208103703, 248930704, 291650352,
    311480000, 308419648, 282469296, 233628944, 161898592, 67278240,
    255515097, 12442451, 270633668, 262058413, 370732352, 212643807,
    171806450, 248220281, 19307690, 370790975, 33071730, 158173025,
    362087170, 260810463, 238348600, 294701581, 311312826, 179651907,
    104855880, 86924745, 125858502, 221657151, 374320692, 199855393,
    207170009, 140364927, 52529845, 327667924, 197771842, 46845760,
    258889839, 65902757, 74992642, 28651223, 304509965, 134575546,
    286839288, 377305030, 21980611, 372842514, 392788576, 93584326,
    121514237, 92588148, 390792220, 248153131, 48658042, 176290114,
    196900138, 148479261, 204607792, 365285731, 246500403, 232266477,
    322583953, 133443147, 153243297, 163492738, 105846479, 364310216,
    170871560, 293540906, 348312558, 335186516, 349113357, 165139962,
    320184632, 46248936, 111329311, 131427040, 106542123, 36674560,
    96211027, 38868027, 248175188, 340126349, 314721510, 171960671,
    295843993, 302369315, 264339253, 389386041, 248066668, 224379295,
    318323922, 145907388, 91124854, 153976320, 158572183, 233163374,
    341938565, 100910595, 278054786, 105397816, 350911007, 246625037,
    61651757, 31913367, 309410676, 126113349, 250049727, 297205141,
    267579591, 161173077, 349754094, 41487905, 17558319, 277962345,
    54687594, 115744461, 77127250, 322837669, 104236443, 130078993,
    129640623, 102921333, 49921123, 354635719, 249072672, 117228705,
    12934616, 218920258, 91303739, 14091220, 371284862, 10878182,
    84877663, 209281144, 382115037, 35606774, 73706672, 112416570,
    151736468, 191666366, 232206264, 273356162, 212371172, 173887060,
    140832948, 113208836, 91014724, 74250612, 62916500, 57012388,
    99356398, 1764927, 203315509, 319991481, 351792843, 298719595,
    160771737, 321958953, 115325877, 162765122, 274853835, 67586320,
    308974966, 231009378, 217695252, 269032588, 177645030, 226300406,
    314929500, 59534592, 228112119, 52667638, 301193598, 205699544,
    60785795, 32484862, 287740090, 58542157, 112898385, 66804613,
    304261002, 57266230, 68873125, 296027970, 166542654, 64415338,
    373640183, 326227867, 306173551, 313477235, 225661578, 285541680,
    42115621, 263360723, 181301664, 179926605, 259235546, 35245326,
    206667410, 321169251, 318240444, 197880989, 344103561, 372893491,
    284250779, 78175425, 219718613, 238727095, 172454191, 20899901,
    168068924, 229954567, 206556830, 97875713, 244034368, 243850783,
    201964682, 118376065, 377081655, 210087009, 385384576, 134983901,
    8279358, 366159968, 56658256, 231789705, 123546993, 115934281,
    208951569, 18599696, 339697641, 233735369, 76323097, 251455986,
    375136875, 63372603, 84150492, 53476381, 66925189, 219642236,
    73563122, 396665169, 36986894, 146489780, 341186666, 237094391,
    258269342, 251396935, 313161996, 59550853, 258591847, 142258631,
    94564877, 115510585, 251011600, 29662671, 151238053, 231729059,
    271135689, 269457943, 226695821, 142849323, 263303613, 169882673,
    338680888, 385697547, 310932650, 114386197, 180052917, 123936087,
    259973417, 17919215, 70679174, 34247133, 292625253, 77808212,
    157799332, 148596452, 339633148, 201862635, 99204122, 31657609,
    383217257, 385893744, 39690070, 112591557, 48780735, 28721364,
    338518154, 210193783, 27737412, 175134202, 268396992, 307525782,
    210060949, 9012763, 313605270, 355808135, 135624349, 37068581,
    60140831, 204841099, 363778366, 199135961, 314732489, 326559263,
    234616283, 38903549, 123423766, 104172235, 328849571, 277402003,
    289886063, 366301751, 122652344, 326932285, 211149125, 159299587};

void engramHashTest() {
  std::vector<int32_t> tokenMap(129280, 0);
  for (size_t i = 0; i < kEngramTokens.size(); ++i) tokenMap[kEngramTokens[i]] = kEngramMapped[i];
  const splash::model::EngramHashTables tables{tokenMap, kEngramMultipliers, kEngramPrimes, kEngramOffsets, 2, 4, 8,
                                               2};
  bool same = true;
  for (uint64_t position = 0; position < kEngramTokens.size(); ++position) {
    std::array<uint32_t, 48> rows{};
    splash::model::engramRows(tables, kEngramTokens, position, rows.data());
    same = same && std::equal(rows.begin(), rows.end(), kEngramRows.begin() + position * 48);
  }
  check(same, "Engram hash: each token's 48 rows the reference's, from the sequence's start on");
}

void hy4EngramTest(MetalBackend &backend) {
  std::vector<uint8_t> codes(256);
  std::iota(codes.begin(), codes.end(), uint8_t{0});
  const auto values = scratch(backend, 512);
  CommandGraph gather;
  ops::Embedding::add(gather, upload(backend, std::vector<uint32_t>{0}),
                      {1, 256, ops::StoredRows(upload(backend, codes), GGUF_ROW_F8_E4M3)}, values, 1);
  run(backend, gather);
  const auto got = download<uint16_t>(values, 256);
  bool all = true;
  for (uint32_t i = 0; i < 256; ++i) {
    const uint32_t e = (i >> 3) & 15, m = i & 7;
    const float expected = std::copysign(e ? std::ldexp(1.f + m / 8.f, int(e) - 7) : m * 0x1p-9f,
                                         i < 128 ? 1.f : -1.f);
    all &= (i % 128 == 127) ? std::isnan(f32(got[i])) : got[i] == bf16(expected);
  }
  check(all, "Hy4 E4M3 row gather: all 256 values, signed zero, subnormal, maximum and NaN");

  const std::vector<uint32_t> tokens{1, 99, 2, 0, 99, 3};
  const std::vector<uint32_t> history{99, 2, 1, 99};
  const std::vector<int32_t> map{3, 4, 5, 17};
  const std::vector<int64_t> primes{7, 19, 23, 31}, offsets{0, 7, 26, 49};
  const std::vector<int64_t> mult{INT64_MAX - 6, 59, INT64_MAX - 20};
  const splash::model::EngramHashTables hash{map, mult, primes, offsets, 1, 3, 2, 0, true};
  const auto ids = scratch(backend, tokens.size() * 16);
  CommandGraph graph;
  ops::Engram::addHash(graph, upload(backend, tokens), upload(backend, history), upload(backend, map),
                       upload(backend, mult), upload(backend, primes), upload(backend, offsets), ids,
                       EngramHashParams{6, 3, 1, 3, 2, 0, {}, 4});
  run(backend, graph);
  const auto fetched = download<uint32_t>(ids, tokens.size() * 4);
  bool same = true;
  for (uint32_t lane = 0; lane < 2; ++lane) {
    std::vector<uint32_t> sequence{history[lane * 2 + 1], history[lane * 2]};
    sequence.insert(sequence.end(), tokens.begin() + lane * 3, tokens.begin() + lane * 3 + 3);
    for (uint32_t r = 0; r < 3; ++r) {
      std::array<uint32_t, 4> expected;
      splash::model::engramRows(hash, sequence, r + 2, expected.data());
      same &= std::ranges::equal(expected, std::span(fetched).subspan((lane * 3 + r) * 4, 4));
    }
  }
  check(same, "Hy4 GPU verify hash: independent invalid-token padding and unsigned wrap match the host");

  const std::vector<SplashLaneRows> lanes{{0, 3}, {3, 2}};
  CommandGraph packed;
  ops::Engram::addHash(packed, upload(backend, tokens), upload(backend, history), upload(backend, map),
                       upload(backend, mult), upload(backend, primes), upload(backend, offsets), ids,
                       EngramHashParams{6, 2, 1, 3, 2, 0, {}, 4}, upload(backend, lanes));
  run(backend, packed);
  const auto packedIds = download<uint32_t>(ids, tokens.size() * 4);
  check(std::equal(fetched.begin(), fetched.begin() + 5 * 4, packedIds.begin()),
        "Hy4 packed GPU hash: proposed rows match the same histories with an inactive tail");

  constexpr uint32_t hidden = 7, rows = 2;
  constexpr double epsilon = 0x1p-23;
  std::mt19937 rng(190);
  const auto hiddenValues = randoms(rng, rows * kStreams * hidden, .3f);
  const auto bias = randoms(rng, (kStreams + 1) * hidden, .2f);
  const auto weights = randoms(rng, kStreams * hidden, .4f);
  const auto gamma = randoms(rng, hidden, .5f);
  const auto scale = randoms(rng, kStreams * hidden, .6f);
  const auto projection = randoms(rng, rows * (kStreams + 1) * hidden, .7f);
  std::vector<uint16_t> kv(projection.size());
  std::ranges::transform(projection, kv.begin(), bf16);
  const auto streamBuffer = upload(backend, hiddenValues);
  CommandGraph gate;
  ops::Engram::addHy4Gate(gate, streamBuffer, upload(backend, kv), upload(backend, bias), upload(backend, weights),
                          upload(backend, gamma), upload(backend, scale), hidden, rows);
  run(backend, gate);
  const auto result = download<float>(streamBuffer, hiddenValues.size());
  double worst = 0;
  for (uint32_t r = 0; r < rows; ++r) {
    const auto projectionValue = [&](uint32_t s, uint32_t d) {
      return double(f32(kv[(r * (kStreams + 1) + s) * hidden + d])) + bias[s * hidden + d];
    };
    for (uint32_t s = 0; s < kStreams; ++s) {
      const uint32_t x = (r * kStreams + s) * hidden, w = s * hidden;
      double xx = 0, kk = 0, vv = 0, dot = 0;
      for (uint32_t d = 0; d < hidden; ++d) {
        const double a = hiddenValues[x + d], k = projectionValue(s, d), v = projectionValue(kStreams, d);
        xx += a * a; kk += k * k; vv += v * v; dot += a * weights[w+d] * k;
      }
      dot /= std::sqrt((xx / hidden + epsilon) * (kk / hidden + epsilon) * hidden);
      const double g = sigmoid(std::copysign(std::sqrt(std::max(std::abs(dot), 1e-6)), dot));
      for (uint32_t d = 0; d < hidden; ++d) {
        const double want = hiddenValues[x+d] + projectionValue(kStreams,d) * gamma[d] * (g + scale[w+d]) /
                                              std::sqrt(vv / hidden + epsilon);
        worst = std::max(worst, std::abs(result[x+d] - want));
      }
    }
  }
  check(worst < 2e-6, "Hy4 Engram gate: bias, weighted RMS terms, signal gamma and stream offset");
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    try {
      if (argc != 2) throw std::runtime_error("usage: latent-kernels METALLIB");
      MetalBackend backend(argv[1]);
      streamInitTest(backend);
      engramHashTest();
      hy4EngramTest(backend);
    } catch (const std::exception &error) {
      std::cerr << "latent kernel test error: " << error.what() << '\n';
      return 1;
    }
  }
  if (failures) {
    std::cout << "latent kernel tests FAILED (" << failures << " failures)\n";
    return 1;
  }
  std::cout << "latent kernel tests PASS\n";
  return 0;
}
