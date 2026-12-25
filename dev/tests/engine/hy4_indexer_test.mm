#include "Q8PageFormatReference.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/Hy4Forward.hpp"
#include "ops/KernelCalibration.hpp"
#include "ops/LatentAttention.hpp"
#include "ops/PageStorage.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

using namespace splash;
using metal::MetalBuffer;

namespace {

constexpr uint32_t kWidth = HY4_INDEX_WIDTH, kHeads = HY4_INDEX_HEADS, kGroup = HY4_INDEX_GROUP;
constexpr uint32_t kPending = HY4_INDEX_PENDING, kBlocksPerPage = kv::kPageTokens / kGroup;
constexpr float kTheta = 1e7f, kEpsilon = 1e-5f;

void require(bool value, const char *message) {
  if (!value) throw std::runtime_error(message);
}

struct Test {
  metal::MetalBackend &backend;
  // The device's kernel calibration, with or without its neural accelerators.
  [[nodiscard]] ops::KernelCalibration calibration(bool units) const {
    ops::KernelCalibration result = ops::KernelCalibration::of(backend.capabilities());
    result.matmulLanes = units ? ops::MatmulLanes::Quads : ops::MatmulLanes::Pairs;
    return result;
  }
  template<class T> MetalBuffer allocate(size_t values) const {
    return backend.allocateBuffer(values * sizeof(T), metal::BufferStorage::Shared, "hy4-indexer-test");
  }
  template<class T> MetalBuffer upload(std::span<const T> values) const {
    const auto buffer = allocate<T>(values.size());
    std::memcpy(buffer.contents(), values.data(), values.size_bytes());
    return buffer;
  }
  void run(metal::CommandGraph &graph) const {
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  }
};

class Pages {
public:
  // One layer of Hy4's latent pages in `format`.
  static constexpr kv::Layout latentLayout(kv::Format format) {
    return {.attentionLayers = 1, .kvHeads = 1, .headDimension = HY4_KEY_WIDTH, .format = format,
            .indexDimension = kWidth, .sharedKeyValue = true};
  }
  explicit Pages(Test test, kv::Format format = kv::Format::BFloat16)
      : layout{latentLayout(format)},
        storage(test.backend, metal::admittedWithin, layout, pageCount(), layout.minimumExtentPages()) {
    for (uint32_t i = 0; i < storage.pageCount() / storage.extentPages(); ++i)
      require(static_cast<bool>(storage.allocateExtent(i)), "allocate index extent");
    for (uint32_t lane = 0; lane < pages.size(); ++lane) {
      std::iota(pages[lane].begin(), pages[lane].end(), lane * kPagesPerLane);
      tables[lane] = test.allocate<SplashKvPage>(kPagesPerLane);
      indices[lane] = test.allocate<SplashKvPage>(kPagesPerLane);
      storage.writeEntries(pages[lane], 0, tables[lane]);
      storage.writeIndexEntries(pages[lane], 0, indices[lane]);
    }
  }

  _Float16 *key(uint32_t lane, uint32_t block) {
    const auto page = pages.at(lane).at(block / kBlocksPerPage);
    return reinterpret_cast<_Float16 *>(storage.indexSpans(page).front().data()) +
           (block % kBlocksPerPage) * kWidth;
  }

  // Token `token`'s key of lane `lane`: a bf16 key, or a latent row.
  std::span<std::byte> row(uint32_t lane, uint32_t token) {
    const auto bytes = layout.dataBytesPerLayerPage() / kv::kPageTokens;
    return storage.layerSpans(pages.at(lane).at(token / kv::kPageTokens), 0)[SPLASH_KV_KEYS].subspan(
        token % kv::kPageTokens * bytes, bytes);
  }

  static constexpr uint32_t kPagesPerLane = 67;
  const kv::Layout layout;
  kv::PageStorage storage;
  std::array<std::array<uint32_t, kPagesPerLane>, 2> pages;
  std::array<MetalBuffer, 2> tables, indices;

private:
  uint32_t pageCount() const {
    const uint32_t extent = layout.minimumExtentPages();
    return ((2 * kPagesPerLane + extent - 1) / extent) * extent;
  }
};

ops::Hy4IndexBindings bind(Pages &pages, uint32_t start0, uint32_t rows0, uint32_t start1, uint32_t rows1) {
  const uint32_t stride = std::max(start0 + rows0 - 1, start1 + rows1 - 1) / kGroup;
  return {{.sequences = {{0, rows0, start0, 0}, {rows0, rows1, start1, 0}},
           .sequence_count = 2, .rows = rows0 + rows1, .index_offset = pages.storage.indexOffset(0),
           .score_stride = stride, .mask_words = stride / 32 + 1, .theta = kTheta, .epsilon = kEpsilon},
          std::max(rows0, rows1), pages.indices};
}

float sample(uint32_t row, uint32_t channel) {
  return 0.61f * std::sin(float(row * 137 + channel + 5) * 0.0751f);
}

void checkQuery(Test test) {
  const std::array<uint32_t, 3> positions{0, 2061, 32767};
  const uint32_t rows = positions.size();
  std::vector<float> q(rows * kHeads * kWidth);
  for (uint32_t i = 0; i < q.size(); ++i) q[i] = sample(i / kWidth + 7, i % kWidth);
  const auto rotated = test.allocate<_Float16>(q.size());
  metal::CommandGraph graph;
  const ops::Hy4IndexBindings b{.params = {.rows = rows, .theta = kTheta}};
  ops::Hy4Indexer::addQuery(graph, b, test.upload<float>(q), test.upload<uint32_t>(positions), rotated);
  test.run(graph);
  const auto *actual = static_cast<const _Float16 *>(rotated.contents());
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t h = 0; h < kHeads; ++h) {
      for (uint32_t d = 0; d < kWidth; d += 2) {
        const uint32_t at = (r * kHeads + h) * kWidth + d;
        const auto x = q[at], y = q[at + 1];
        if (d < kWidth - HY4_ROPE_WIDTH) {
          require(actual[at] == _Float16(x) && actual[at + 1] == _Float16(y), "unrotated query prefix");
          continue;
        }
        const float angle = positions[r] / std::pow(kTheta, float(d - (kWidth - HY4_ROPE_WIDTH)) / HY4_ROPE_WIDTH);
        const float even = x * std::cos(angle) - y * std::sin(angle);
        const float odd = x * std::sin(angle) + y * std::cos(angle);
        require(std::abs(float(actual[at]) - even) < 0.0015f &&
                std::abs(float(actual[at + 1]) - odd) < 0.0015f, "query partial RoPE");
      }
    }
  }
}

void checkPool(Test test, Pages &pages) {
  std::array<float, kGroup * kWidth> ape;
  std::array<float, kWidth> norm;
  for (uint32_t i = 0; i < ape.size(); ++i) ape[i] = sample(24, i);
  for (uint32_t i = 0; i < norm.size(); ++i) norm[i] = 1 + sample(87, i);
  const auto apeGpu = test.upload<float>(ape), normGpu = test.upload<float>(norm);
  for (uint32_t offset = 0; offset < kGroup; ++offset) {
    constexpr uint32_t rows = 5;
    const std::array<uint32_t, 2> starts{12 + offset, 24 + (offset + 1) % kGroup};
    const auto b = bind(pages, starts[0], rows, starts[1], rows);
    std::array<MetalBuffer, 2> in, out;
    std::array<float, 2 * rows * kWidth> values, gates;
    for (uint32_t lane = 0; lane < starts.size(); ++lane) {
      in[lane] = test.allocate<_Float16>(kPending * 2 * kWidth);
      out[lane] = test.allocate<_Float16>(kPending * 2 * kWidth);
      auto *old = static_cast<_Float16 *>(in[lane].contents());
      const uint32_t first = starts[lane] / kGroup * kGroup;
      for (uint32_t i = 0; i < starts[lane] - first; ++i) {
        for (uint32_t d = 0; d < kWidth; ++d) {
          old[2 * i * kWidth + d] = sample(first + i, d);
          old[(2 * i + 1) * kWidth + d] = sample(first + i + 23, d);
        }
      }
      for (uint32_t i = 0; i < rows * kWidth; ++i) {
        values[lane * rows * kWidth + i] = sample(starts[lane] + i / kWidth, i % kWidth);
        gates[lane * rows * kWidth + i] = sample(starts[lane] + i / kWidth + 23, i % kWidth);
      }
    }
    const auto v = test.upload<float>(values), g = test.upload<float>(gates);
    metal::CommandGraph graph;
    ops::Hy4Indexer::addPool(graph, b, v, g, apeGpu, normGpu, in);
    ops::Hy4Indexer::addPending(graph, b, v, g, in, out);
    test.run(graph);

    for (uint32_t lane = 0; lane < starts.size(); ++lane) {
      const uint32_t end = starts[lane] + rows;
      for (uint32_t block = starts[lane] / kGroup; block < end / kGroup; ++block) {
        std::array<float, kWidth> pooled{};
        for (uint32_t d = 0; d < kWidth; ++d) {
          float sum = 0, den = 0;
          for (uint32_t i = 0; i < kGroup; ++i) {
            const uint32_t pos = block * kGroup + i;
            const float weight = std::exp(float(_Float16(sample(pos + 23, d))) + ape[i * kWidth + d]);
            sum += weight * float(_Float16(sample(pos, d)));
            den += weight;
          }
          pooled[d] = sum / den;
        }
        const float rms = std::sqrt(std::inner_product(pooled.begin(), pooled.end(), pooled.begin(), 0.f) /
                                    kWidth + kEpsilon);
        for (uint32_t d = 0; d < kWidth; ++d) pooled[d] = pooled[d] * norm[d] / rms;
        for (uint32_t d = kWidth - HY4_ROPE_WIDTH; d < kWidth; d += 2) {
          const float angle = block * kGroup / std::pow(kTheta, float(d - (kWidth - HY4_ROPE_WIDTH)) / HY4_ROPE_WIDTH);
          const float x = pooled[d], y = pooled[d + 1];
          pooled[d] = x * std::cos(angle) - y * std::sin(angle);
          pooled[d + 1] = x * std::sin(angle) + y * std::cos(angle);
        }
        for (uint32_t d = 0; d < kWidth; ++d)
          require(std::abs(float(pages.key(lane, block)[d]) - pooled[d]) < 0.0011f, "pool, RMS or partial RoPE");
      }
      const auto *pending = static_cast<const _Float16 *>(out[lane].contents());
      for (uint32_t i = 0; i < kPending; ++i) {
        for (uint32_t d = 0; d < kWidth; ++d) {
          const auto pos = (end / kGroup) * kGroup + i;
          require(pending[2 * i * kWidth + d] == (pos < end ? _Float16(sample(pos, d)) : _Float16(0)),
                  "pending value after chunk");
          require(pending[(2 * i + 1) * kWidth + d] == (pos < end ? _Float16(sample(pos + 23, d)) : _Float16(0)),
                  "pending gate after chunk");
        }
      }
    }
  }
}

// The scores of a decode step's rows and of a prefill's, on the matmul units'
// tile and, as every device without them takes it, on the dot.
void checkScores(Test test, Pages &pages, bool decode, bool units) {
  const auto b = bind(pages, 2063, decode ? 1 : 7, 2075, decode ? 1 : 5);
  const auto &p = b.params;
  std::vector<_Float16> q(p.rows * kHeads * kWidth);
  std::vector<float> w(p.rows * kHeads);
  for (uint32_t i = 0; i < q.size(); ++i) q[i] = sample(i / kWidth, i % kWidth);
  for (uint32_t i = 0; i < w.size(); ++i) w[i] = sample(79, i);
  for (uint32_t lane = 0; lane < p.sequence_count; ++lane)
    for (uint32_t j = 0; j < p.score_stride; ++j)
      for (uint32_t d = 0; d < kWidth; ++d) pages.key(lane, j)[d] = sample(j + 115 * lane, d);
  const auto scores = test.allocate<float>(p.rows * p.score_stride);
  metal::CommandGraph graph;
  ops::Hy4Indexer::addScores(graph, b, test.upload<_Float16>(q), test.upload<float>(w), scores,
                             test.calibration(units));
  test.run(graph);
  const auto *actual = static_cast<const float *>(scores.contents());
  for (uint32_t lane = 0; lane < p.sequence_count; ++lane) {
    const auto seq = p.sequences[lane];
    for (uint32_t i = 0; i < seq.rows; ++i) {
      const uint32_t row = seq.row_begin + i;
      for (uint32_t j = 0; j < (seq.position + i) / kGroup; ++j) {
        float expected = 0;
        for (uint32_t h = 0; h < kHeads; ++h) {
          float dot = 0;
          for (uint32_t d = 0; d < kWidth; ++d)
            dot += float(q[(row * kHeads + h) * kWidth + d]) * float(pages.key(lane, j)[d]);
          expected += w[row * kHeads + h] * std::max(dot, 0.f);
        }
        expected /= std::sqrt(float(kHeads * kWidth));
        require(std::abs(expected - actual[row * p.score_stride + j]) < 3e-6f, "weighted ReLU score");
      }
    }
  }
}

void checkSelection(Test test, Pages &pages) {
  const auto b = bind(pages, 2080, 2, 2077, 1);
  const auto &p = b.params;
  const float dead = -std::numeric_limits<float>::infinity();
  std::vector<float> input(p.rows * p.score_stride, dead);
  for (uint32_t r = 0; r < p.rows; ++r)
    for (uint32_t g = 0; g < p.score_stride; ++g)
      if (g >= (r ? 21u : 3u)) input[r * p.score_stride + g] = float(int(g % 4) - 3);
  const auto selected = test.allocate<uint32_t>(p.rows * p.mask_words);
  constexpr uint32_t cap = (HY4_INDEX_TOP + 1) * kGroup;
  const auto keys = test.allocate<uint32_t>(p.rows * cap), counts = test.allocate<uint32_t>(p.rows);
  ops::Hy4CacheBindings cache{.params = {.kv = pages.storage.layers()[0], .key_stride = cap},
      .sequences = p.sequence_count, .maximumRows = b.maximumRows,
      .inputs = std::make_shared<std::vector<MetalBuffer>>(pages.tables.begin(), pages.tables.end())};
  std::copy_n(p.sequences, p.sequence_count, cache.params.sequences);
  metal::CommandGraph graph;
  ops::Hy4Indexer::addSelect(graph, b, test.upload<float>(input), selected);
  ops::Hy4Cache::addSelectedKeys(graph, cache, test.allocate<uint16_t>(p.rows * HY4_KEY_WIDTH),
                                 selected, p.mask_words, keys, counts);
  test.run(graph);
  const auto *n = static_cast<const uint32_t *>(counts.contents());
  const auto *ids = static_cast<const uint32_t *>(keys.contents());
  for (uint32_t lane = 0; lane < p.sequence_count; ++lane) {
    const auto seq = p.sequences[lane];
    for (uint32_t i = 0; i < seq.rows; ++i) {
      const uint32_t row = seq.row_begin + i, pos = seq.position + i, complete = pos / kGroup;
      std::vector<uint32_t> order;
      for (uint32_t j = 0; j < complete; ++j)
        if (std::isfinite(input[row * p.score_stride + j])) order.push_back(j);
      std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t c) {
        return input[row * p.score_stride + a] > input[row * p.score_stride + c];
      });
      order.resize(std::min<size_t>(order.size(), HY4_INDEX_TOP));
      std::ranges::sort(order);
      order.push_back(complete);
      std::vector<uint32_t> expected;
      for (uint32_t group : order)
        for (uint32_t j = group * kGroup; j < group * kGroup + kGroup && j <= pos; ++j)
          expected.push_back((lane << HY4_KEY_LANE_SHIFT) | j);
      require(n[row] == expected.size() && std::ranges::equal(expected, std::span(ids + row * cap, n[row])),
              "signed top-511, dead picks, ties or causal tail when expanding selected keys");
    }
  }
}

void checkPackedCommit(Test test, Pages &pages) {
  constexpr uint32_t rows = 10, cap = 6, window = 8, stride = 64;
  // The selector packed five and four live rows and left one padding row.
  // Host-side origins and capacities deliberately differ from device rows.
  const std::array<SplashLaneRows, 2> packing{{{0, 5}, {5, 4}}};
  const auto laneRows = test.upload<SplashLaneRows>(packing);
  const auto positions = test.allocate<uint32_t>(rows), counts = test.allocate<uint32_t>(rows);
  const auto keys = test.allocate<uint32_t>(rows * stride);
  std::vector<uint16_t> raw(rows * HY4_KEY_WIDTH);
  for (uint32_t row = 0; row < rows; ++row)
    std::fill_n(raw.begin() + row * HY4_KEY_WIDTH, HY4_KEY_WIDTH, 0x3f00 + row);
  const auto latents = test.upload<uint16_t>(raw);
  std::array<MetalBuffer, 2> ringIn, ringOut, pendingIn, pendingOut;
  std::vector<uint16_t> ring(window * HY4_KEY_WIDTH, 0x4040);
  for (size_t lane = 0; lane < packing.size(); ++lane) {
    ringIn[lane] = test.upload<uint16_t>(ring);
    ringOut[lane] = test.allocate<uint16_t>(ring.size());
    pendingIn[lane] = test.allocate<_Float16>(kPending * 2 * kWidth);
    pendingOut[lane] = test.allocate<_Float16>(kPending * 2 * kWidth);
  }
  auto tables = std::make_shared<std::vector<MetalBuffer>>(pages.tables.begin(), pages.tables.end());
  auto rings = std::make_shared<std::vector<MetalBuffer>>(ringIn.begin(), ringIn.end());
  rings->insert(rings->end(), ringOut.begin(), ringOut.end());
  std::array<float, rows * kWidth> values{}, gates{};
  for (uint32_t mod = 0; mod < kGroup; ++mod) {
    const std::array<uint32_t, 2> bases{28 + mod, 36 + (mod + 1) % kGroup};
    const std::array<uint32_t, 2> retained{(1u << (2 + mod)) - 1u, 1};
    const auto masks = test.upload<uint32_t>(retained);
    ops::Hy4CacheBindings cache{.params = {.sequences = {{0, cap, bases[0], 0}, {cap, cap, bases[1], 0}},
                                          .kv = pages.storage.layers()[0], .key_stride = stride, .packed_rows = rows},
                                .sequences = 2, .maximumRows = cap, .inputs = tables, .laneRows = laneRows};
    const auto b = ops::Hy4IndexBindings{.params = {.sequences = {{0, cap, bases[0], 0}, {cap, cap, bases[1], 0}},
                                                   .sequence_count = 2, .rows = rows},
                                         .maximumRows = cap, .laneRows = laneRows};
    for (size_t lane = 0; lane < packing.size(); ++lane) {
      const uint32_t base = bases[lane];
      auto *pending = static_cast<_Float16 *>(pendingIn[lane].contents());
      const uint32_t group = base / kGroup * kGroup;
      for (uint32_t i = 0; i < base % kGroup; ++i) {
        for (uint32_t d = 0; d < kWidth; ++d) {
          pending[2 * i * kWidth + d] = sample(group + i, d);
          pending[(2 * i + 1) * kWidth + d] = sample(group + i + 23, d);
        }
      }
      for (uint32_t i = 0; i < packing[lane].rows; ++i) {
        for (uint32_t d = 0; d < kWidth; ++d) {
          values[(packing[lane].first + i) * kWidth + d] = sample(base + i, d);
          gates[(packing[lane].first + i) * kWidth + d] = sample(base + i + 23, d);
        }
      }
    }
    metal::CommandGraph graph;
    ops::Hy4Cache::addPositions(graph, cache, positions, counts);
    ops::Hy4Cache::addKeys(graph, cache, latents, keys, counts);
    cache.params.window = window;
    cache.inputs = rings;
    ops::Hy4Cache::addRingUpdate(graph, cache, latents, masks);
    ops::Hy4Indexer::addPending(graph, b, test.upload<float>(values), test.upload<float>(gates),
                                pendingIn, pendingOut, masks);
    test.run(graph);

    const auto *offsets = static_cast<const uint32_t *>(positions.contents());
    const auto *sizes = static_cast<const uint32_t *>(counts.contents());
    const auto *ids = static_cast<const uint32_t *>(keys.contents());
    require(sizes[rows - 1] == 0 && offsets[rows - 1] == 0, "padding must read no keys");
    for (uint32_t lane = 0; lane < packing.size(); ++lane) {
      for (uint32_t i = 0; i < packing[lane].rows; ++i) {
        const uint32_t row = packing[lane].first + i, pos = bases[lane] + i;
        require(offsets[row] == pos && sizes[row] == pos + 1, "packed cache positions and counts");
        for (uint32_t k = 0; k <= pos; ++k)
          require(ids[row * stride + k] == ((lane << HY4_KEY_LANE_SHIFT) | k), "packed cache causal key");
      }
      const auto *updated = static_cast<const uint16_t *>(ringOut[lane].contents());
      const uint32_t accepted = std::popcount(retained[lane]), end = bases[lane] + accepted;
      for (uint32_t i = 0; i < window; ++i) {
        const uint32_t step = (i + window - bases[lane] % window) % window;
        const uint16_t expected = step < accepted ? 0x3f00 + packing[lane].first + step : 0x4040;
        require(updated[i * HY4_KEY_WIDTH] == expected, "ring committed a rejected row");
      }
      const auto *pending = static_cast<const _Float16 *>(pendingOut[lane].contents());
      for (uint32_t i = 0; i < kPending; ++i) {
        const uint32_t pos = end / kGroup * kGroup + i;
        for (uint32_t d = 0; d < kWidth; ++d) {
          require(pending[2 * i * kWidth + d] == (pos < end ? _Float16(sample(pos, d)) : _Float16(0)),
                  "packed pending value must follow accepted rows");
          require(pending[(2 * i + 1) * kWidth + d] == (pos < end ? _Float16(sample(pos + 23, d)) : _Float16(0)),
                  "packed pending gate must follow accepted rows");
        }
      }
    }
    const auto pageWord = [&](uint32_t lane, uint32_t token) -> uint16_t & {
      const uint32_t page = pages.pages[lane][token / kv::kPageTokens];
      const auto spans = pages.storage.layerSpans(page, 0);
      return reinterpret_cast<uint16_t *>(spans[0].data())[(token % kv::kPageTokens) * HY4_KEY_WIDTH];
    };
    for (uint32_t lane = 0; lane < packing.size(); ++lane) {
      for (uint32_t i = 0; i <= packing[lane].rows; ++i)
        pageWord(lane, bases[lane] + i) = 0x4040;
      for (uint32_t block = bases[lane] / kGroup; block <= (bases[lane] + packing[lane].rows) / kGroup; ++block)
        std::fill_n(pages.key(lane, block + 1), kWidth, _Float16(11));
    }
    std::array<float, kGroup * kWidth> ape{};
    std::array<float, kWidth> norm;
    norm.fill(1.0f);
    auto draftIndex = b;
    draftIndex.params.index_offset = pages.storage.indexOffset(0);
    draftIndex.params.theta = kTheta;
    draftIndex.params.epsilon = kEpsilon;
    draftIndex.params.group_offset = 1;
    draftIndex.indices = pages.indices;
    cache.inputs = tables;
    cache.params.window = 0;
    cache.params.position_offset = 1;
    metal::CommandGraph commit;
    const auto v = test.upload<float>(values), g = test.upload<float>(gates);
    ops::Hy4Indexer::addPool(commit, draftIndex, v, g, test.upload<float>(ape), test.upload<float>(norm),
                              pendingIn, masks);
    ops::Hy4Cache::addStore(commit, cache, latents, masks);
    test.run(commit);
    for (uint32_t lane = 0; lane < packing.size(); ++lane) {
      const uint32_t base = bases[lane], accepted = std::popcount(retained[lane]);
      require(pageWord(lane, base) == 0x4040, "draft wrote the preceding committed page slot");
      for (uint32_t i = 0; i < packing[lane].rows; ++i) {
        const uint16_t expected = i < accepted ? 0x3f00 + packing[lane].first + i : 0x4040;
        require(pageWord(lane, base + i + 1) == expected, "draft must store only the accepted keys");
      }
      for (uint32_t block = base / kGroup; block <= (base + packing[lane].rows) / kGroup; ++block) {
        const auto *stored = pages.key(lane, block + 1);
        if ((block + 1) * kGroup <= base + accepted) {
          std::array<float, kWidth> pool{};
          for (uint32_t d = 0; d < kWidth; ++d) {
            float sum = 0, mass = 0;
            for (uint32_t i = 0; i < kGroup; ++i) {
              const uint32_t row = block * kGroup + i;
              const float weight = std::exp(float(_Float16(sample(row + 23, d))));
              sum += weight * float(_Float16(sample(row, d)));
              mass += weight;
            }
            pool[d] = sum / mass;
          }
          const float rms = std::sqrt(std::inner_product(pool.begin(), pool.end(), pool.begin(), 0.0f) /
                                      kWidth + kEpsilon);
          require(std::abs(float(stored[0]) - pool[0] / rms) < 0.0015f, "retained draft group's pooled key");
        } else {
          require(stored[0] == _Float16(11), "draft pooled a rejected group");
        }
      }
    }
  }
}

// A key of Hy4's sizes: latent groups of growing magnitude (one all zero),
// and an unnormalized RoPE part larger than any of them.
uint16_t keyValue(uint32_t token, uint32_t d) {
  const float magnitude = d >= HY4_LATENT_WIDTH ? 6.0f : float(d / SPLASH_KV_LATENT_GROUP) * 0.7f;
  return kv::floatToBFloat16(magnitude * sample(token + 3, d));
}

// Hy4's latent pages of a format of one width for keys and values: the
// cache kernels write a row's latent through the dense key list's write
// (hy4_cache_keys) and the commit's (hy4_cache_store), no write past the
// rows, and INT8's as the CPU codes it (Q8PageFormatReference.hpp
// encodeLatentRow), byte for byte; checkStoredAttention reads back every
// format's.
void checkLatentWrites(Test test, kv::Format format) {
  Pages pages(test, format);
  constexpr uint32_t rows = 9, stride = 128;
  const std::array<uint32_t, 2> counts{5, 4}, bases{29, 61};
  std::vector<uint16_t> raw(rows * HY4_KEY_WIDTH);
  for (uint32_t row = 0; row < rows; ++row)
    for (uint32_t d = 0; d < HY4_KEY_WIDTH; ++d) raw[row * HY4_KEY_WIDTH + d] = keyValue(row * 7 + 1, d);
  const auto latents = test.upload<uint16_t>(raw);
  for (const bool store : {false, true}) {
    for (auto &lane : pages.pages)
      for (uint32_t page : lane) std::ranges::fill(pages.storage.layerSpans(page, 0)[SPLASH_KV_KEYS], std::byte{0x5a});
    ops::Hy4CacheBindings cache{
        .params = {.sequences = {{0, counts[0], bases[0], 0}, {counts[0], counts[1], bases[1], 0}},
                   .kv = pages.storage.layers()[0], .key_stride = stride},
        .format = format, .sequences = 2, .maximumRows = counts[0],
        .inputs = std::make_shared<std::vector<MetalBuffer>>(pages.tables.begin(), pages.tables.end())};
    metal::CommandGraph graph;
    if (store)
      ops::Hy4Cache::addStore(graph, cache, latents);
    else
      ops::Hy4Cache::addKeys(graph, cache, latents, test.allocate<uint32_t>(rows * stride), test.allocate<uint32_t>(rows));
    test.run(graph);
    for (uint32_t lane = 0, row = 0; lane < 2; ++lane) {
      for (uint32_t i = 0; i < counts[lane]; ++i, ++row) {
        const auto key = std::span(raw).subspan(row * HY4_KEY_WIDTH, HY4_KEY_WIDTH);
        const auto actual = pages.row(lane, bases[lane] + i);
        if (format != kv::Format::Int8) continue;
        const auto expected = kv::encodeLatentRow(key);
        require(actual.size() == expected.size() && !std::memcmp(actual.data(), expected.data(), expected.size()),
                store ? "hy4_cache_store's INT8 row differs from the CPU's" : "hy4_cache_keys' INT8 row differs from the CPU's");
      }
      require(pages.row(lane, bases[lane] + counts[lane])[0] == std::byte{0x5a}, "a latent write past the rows");
    }
  }
}

// Hy4's cached attention over INT8 latent pages reads each paged key as the
// bf16 values its row decodes to (decodeLatentRow), the step's keys as they
// are: every pass (the head-parallel decode scores, the parts, the matrix and
// the matmul units' passes, paired rows) gives bit for bit what it gives over
// BF16 pages that hold those decoded keys.
void checkLatentAttention(Test test) {
  const kv::Format format = kv::Format::Int8;
  Pages bf16(test), quantizedPages(test, format);
  constexpr uint32_t tokens = 700;
  for (uint32_t lane = 0; lane < 2; ++lane) {
    for (uint32_t t = 0; t < tokens; ++t) {
      std::vector<uint16_t> key(HY4_KEY_WIDTH);
      for (uint32_t d = 0; d < HY4_KEY_WIDTH; ++d) key[d] = keyValue(lane * 4096 + t, d);
      const auto row = kv::encodeLatentRow(key);
      const auto decoded = kv::decodeLatentRow(row, HY4_KEY_WIDTH);
      std::memcpy(quantizedPages.row(lane, t).data(), row.data(), row.size());
      std::memcpy(bf16.row(lane, t).data(), decoded.data(), decoded.size() * sizeof(uint16_t));
    }
  }
  for (const uint32_t heads : {32u, 64u}) {
    for (const uint32_t rows : {1u, 2u, 3u, 16u, 37u}) {
      for (const uint32_t stride : {69u, 517u}) {
        std::vector<uint16_t> q(rows * heads * HY4_KEY_WIDTH), step(rows * HY4_KEY_WIDTH);
        for (size_t i = 0; i < q.size(); ++i) q[i] = kv::floatToBFloat16(0.2f * sample(uint32_t(i / 97), uint32_t(i % 97)));
        for (size_t i = 0; i < step.size(); ++i) step[i] = keyValue(9000 + uint32_t(i / HY4_KEY_WIDTH), i % HY4_KEY_WIDTH);
        std::vector<uint32_t> indices(rows * stride), counts(rows);
        std::vector<float> sinks(heads);
        for (uint32_t h = 0; h < heads; ++h) sinks[h] = sample(77, h);
        for (uint32_t r = 0; r < rows; ++r) {
          // A row's paged keys of its lane, some out of order, then the
          // step's slots up to its own (as DFly2's block reads them).
          const uint32_t lane = r % 2, own = r + 1 < stride / 4 ? r + 1 : 1;
          counts[r] = r == 0 ? stride : stride - (13 * r) % (stride / 2);
          const uint32_t paged = counts[r] - own;
          for (uint32_t j = 0; j < paged; ++j)
            indices[r * stride + j] = lane << HY4_KEY_LANE_SHIFT | (r % 3 == 1 && j >= 40 ? paged + 39 - j : j) % tokens;
          for (uint32_t j = 0; j < own; ++j) indices[r * stride + paged + j] = HY4_KEY_STEP | j;
        }
        // The simdgroup passes, and on a Mac with neural accelerators the
        // matmul units' too (ops::LatentAttention::matmulUnits).
        const bool accelerator = ops::KernelCalibration::of(test.backend.capabilities()).matmulLanes == ops::MatmulLanes::Quads;
        for (const bool units : {false, true}) {
        if (units && !accelerator) continue;
        const ops::KernelCalibration calibration = test.calibration(units);
        std::array<MetalBuffer, 2> outputs;
        for (const bool quantized : {false, true}) {
          Pages &pages = quantized ? quantizedPages : bf16;
          const auto parts = std::max(uint64_t{16}, ops::LatentAttention::partBytes(heads, rows, stride, calibration));
          outputs[quantized] = test.allocate<float>(rows * heads * HY4_LATENT_WIDTH);
          metal::CommandGraph graph;
          ops::LatentAttention::add(
              graph, test.upload<uint16_t>(q), test.upload<uint16_t>(step),
              {std::make_shared<std::vector<MetalBuffer>>(pages.tables.begin(), pages.tables.end()),
               pages.storage.layers()[0], quantized ? format : kv::Format::BFloat16},
              test.upload<uint32_t>(indices), test.upload<uint32_t>(counts), test.upload<float>(sinks),
              test.allocate<float>(ops::LatentAttention::scoreBytes(heads, rows, stride, calibration) / 4),
              test.allocate<uint8_t>(parts), outputs[quantized], heads, stride, 1.0f / 16, rows, true, calibration);
          test.run(graph);
        }
        const size_t bytes = (ops::LatentAttention::matrixValues(rows, stride, calibration) ? 2 : 4) * size_t{rows} * heads *
                             HY4_LATENT_WIDTH;
        require(!std::memcmp(outputs[0].contents(), outputs[1].contents(), bytes),
                "latent pages' attention differs from BF16 pages holding their decoded keys");
        }
      }
    }
  }
}

// Through the kernels as Hy4's attention runs a format of one width for keys
// and values: rows written (hy4_cache_store), the queries rotated and the
// output rotated back for a rotated format (kv::rotated), the
// attention over the pages gives the attention over the keys as they are,
// within the codes' error; without the queries' rotation it does not.
void checkStoredAttention(Test test, kv::Format format) {
  Pages pages(test, format);
  constexpr uint32_t keys = 96, heads = 32, rows = 3;
  std::vector<uint16_t> raw(keys * HY4_KEY_WIDTH), q(rows * heads * HY4_KEY_WIDTH);
  for (uint32_t k = 0; k < keys; ++k)
    for (uint32_t d = 0; d < HY4_KEY_WIDTH; ++d) raw[k * HY4_KEY_WIDTH + d] = keyValue(k * 5 + 2, d);
  for (size_t i = 0; i < q.size(); ++i) q[i] = kv::floatToBFloat16(0.2f * sample(uint32_t(i / 89), uint32_t(i % 89)));
  {
    ops::Hy4CacheBindings cache{.params = {.sequences = {{0, keys, 0, 0}}, .kv = pages.storage.layers()[0]},
                                .format = format, .sequences = 1, .maximumRows = keys,
                                .inputs = std::make_shared<std::vector<MetalBuffer>>(1, pages.tables[0])};
    metal::CommandGraph graph;
    ops::Hy4Cache::addStore(graph, cache, test.upload<uint16_t>(raw));
    test.run(graph);
  }
  std::vector<uint32_t> indices(rows * keys), counts(rows, keys);
  std::iota(indices.begin(), indices.end(), 0u);
  for (uint32_t r = 1; r < rows; ++r) std::iota(indices.begin() + r * keys, indices.begin() + (r + 1) * keys, 0u);
  std::vector<float> sinks(heads);
  for (uint32_t h = 0; h < heads; ++h) sinks[h] = sample(31, h);
  const double scale = 1.0 / 8;
  std::array<double, 2> worst{};
  const ops::KernelCalibration calibration = test.calibration(false);
  for (const bool rotateQueries : {true, false}) {
    if (!rotateQueries && !kv::rotated(format)) continue;
    const bool matrix = ops::LatentAttention::matrixValues(rows, keys, calibration);
    const auto queries = test.upload<uint16_t>(q);
    const auto out = test.allocate<float>(rows * heads * HY4_LATENT_WIDTH);
    metal::CommandGraph graph;
    if (rotateQueries && kv::rotated(format))
      ops::Hy4Latent::addRotation(graph, queries, rows * heads, HY4_KEY_WIDTH, false, true, format);
    ops::LatentAttention::add(
        graph, queries, test.upload<uint16_t>(raw),
        {std::make_shared<std::vector<MetalBuffer>>(1, pages.tables[0]), pages.storage.layers()[0], format},
        test.upload<uint32_t>(indices), test.upload<uint32_t>(counts), test.upload<float>(sinks),
        test.allocate<float>(ops::LatentAttention::scoreBytes(heads, rows, keys, calibration) / 4),
        test.allocate<uint8_t>(std::max(uint64_t{16}, ops::LatentAttention::partBytes(heads, rows, keys, calibration))),
        out, heads, keys, float(scale), rows, true, calibration);
    if (kv::rotated(format)) ops::Hy4Latent::addRotation(graph, out, rows * heads, HY4_LATENT_WIDTH, true, matrix, format);
    test.run(graph);
    for (uint32_t r = 0; r < rows; ++r)
      for (uint32_t h = 0; h < heads; ++h) {
        std::vector<double> weights(keys);
        double denominator = std::exp(double(sinks[h]));
        for (uint32_t k = 0; k < keys; ++k) {
          double dot = 0;
          for (uint32_t d = 0; d < HY4_KEY_WIDTH; ++d)
            dot += kv::bfloat16ToFloat(q[(r * heads + h) * HY4_KEY_WIDTH + d]) * kv::bfloat16ToFloat(raw[k * HY4_KEY_WIDTH + d]);
          weights[k] = std::exp(dot * scale);
          denominator += weights[k];
        }
        for (uint32_t d = 0; d < HY4_LATENT_WIDTH; ++d) {
          double expected = 0;
          for (uint32_t k = 0; k < keys; ++k) expected += weights[k] / denominator * kv::bfloat16ToFloat(raw[k * HY4_KEY_WIDTH + d]);
          const size_t at = (size_t{r} * heads + h) * HY4_LATENT_WIDTH + d;
          const double got = matrix ? kv::bfloat16ToFloat(static_cast<const uint16_t *>(out.contents())[at])
                                    : static_cast<const float *>(out.contents())[at];
          worst[rotateQueries] = std::max(worst[rotateQueries], std::fabs(got - expected));
        }
      }
  }
  // Groups of magnitude up to 2.1 (keyValue): an 8-bit code within 0.01,
  // a 4-bit one within 0.15; the output averages them.
  const double bound = kv::formatFacts(format)->dataBits == 8 ? 0.01 : 0.06;
  if (worst[1] > bound || (kv::rotated(format) && worst[0] <= 4 * bound))
    std::fprintf(stderr, "%s stored attention: worst %.5f, unrotated queries %.5f\n",
                 std::string(kv::formatName(format)).c_str(), worst[1], worst[0]);
  require(worst[1] <= bound, "the stored rows' attention is not the attention over the keys");
  require(!kv::rotated(format) || worst[0] > 4 * bound, "the attention needs no rotated queries");
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc != 2) throw std::invalid_argument("expected a metallib");
      metal::MetalBackend backend(argv[1]);
      Test test{backend};
      Pages pages(test);
      checkQuery(test);
      checkPool(test, pages);
      checkScores(test, pages, false, false);
      if (ops::KernelCalibration::of(backend.capabilities()).matmulLanes == ops::MatmulLanes::Quads)
        checkScores(test, pages, false, true);
      checkScores(test, pages, true, false);
      checkSelection(test, pages);
      checkPackedCommit(test, pages);
      checkLatentAttention(test);
      // Every format Hy4's latent rows hold (kv::Layout::latentRows).
      for (const kv::FormatFacts &facts : kv::kFormatFacts) {
        const kv::Format format = facts.format;
        if (!Pages::latentLayout(format).latentRows()) continue;
        checkLatentWrites(test, format);
        checkStoredAttention(test, format);
      }
      std::puts("Hy4 indexer CPU oracles passed");
      return 0;
    } catch (const std::exception &error) {
      std::fprintf(stderr, "%s\n", error.what());
      return 1;
    }
  }
}
