// Gemma 4's attention on the CPU (no Metal device, no
// dispatch): its KV layout (model::Gemma4Layout::kvLayout) and the full
// layers' view in it (kv::Layout::baseView), every byte
// the view's keys, values and INT8 scales take in a page against a 2 x 512
// page's own layout ([head][token][512] keys, dimension-major values, scales
// in rows 0-1), the values against the pages' physical heads 2h and 2h + 1;
// a decode step's rows stored, their accepted path committed and read back
// through the view in BF16 and INT8, as attention_store.h and
// kv_path_commit.h address them (and a commit as the pages' own 8 x 256, the
// negative control, that moves the wrong bytes); the kernels its host picks
// (split, reduce, projection, path commit) and its packed rows; and the full
// layers' proportional RoPE frequencies. Given a list of the metallib's
// kernels (xcrun metal-nm), also checks every kernel named here is in it.
//   gemma4-attention [KERNEL_LIST]
#include "TestChecks.hpp"
#include "metal/abi/KvExtent.h"
#include "model/Gemma4.hpp"
#include "model/Gemma4Mtp.hpp"
#include "model/RopeScaling.hpp"
#include "ops/KernelCalibration.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/PagedKv.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace splash;
using test::rejects;
using test::require;

constexpr uint32_t kPageTokens = SPLASH_TARGET_KV_BLOCK_TOKENS;
constexpr std::array<uint32_t, 5> kFullLayers{5, 11, 17, 23, 29};

kv::Layout gemmaLayout(kv::Format format) {
  kv::Layout layout = model::Gemma4Layout{}.kvLayout();
  layout.format = format;
  return layout;
}

std::string name(kv::Format format) { return format == kv::Format::Int8 ? "int8" : "bf16"; }

// The layout and its view: the geometry, the slots, one page size.
void checkLayout(kv::Format format) {
  const std::string what = "gemma4 " + name(format) + " layout: ";
  const kv::Layout pool = gemmaLayout(format);
  require(pool.valid(), what + "invalid");
  require(pool.attentionLayers == 30 && pool.kvHeads == 8 && pool.headDimension == 256, what + "geometry");
  require(pool.windowTokens == 1023, what + "window is not 1023 tokens before each row (1,024 with its own)");
  require(pool.baseKvHeads == 2 && pool.baseHeadDimension == 512 && pool.hasBaseView() && !pool.isView(),
          what + "base view");
  require(pool.pageSlots() == 5 && pool.windowUnitPages() == 5 && pool.blockPages() == 6, what + "slots");
  for (uint32_t layer = 0; layer < 30; ++layer) {
    const bool full = std::find(kFullLayers.begin(), kFullLayers.end(), layer) != kFullLayers.end();
    require(pool.windowed(layer) == !full, what + "windowed layers");
    const kv::Layout attends = pool.layerLayout(layer);
    require(attends.isView() == full && attends.valid(), what + "layer layout of " + std::to_string(layer));
    require(!full || (pool.blockPage(layer) == 0 && pool.slot(layer) < 5), what + "full layer outside the base page");
    require(full || pool.blockPage(layer) >= 1, what + "sliding layer on the base page");
  }
  const kv::Layout view = pool.baseView();
  require(view.valid() && view.isView() && !view.hasBaseView(), what + "view invalid");
  require(view.kvHeads == 2 && view.headDimension == 512 && view.pageKvHeads == 8 && view.pageHeadDimension == 256,
          what + "view geometry");
  require(view.storedKvHeads() == 8 && view.storedHeadDimension() == 256, what + "view's stored geometry");
  require(view.dataBytesPerLayerPage() == pool.dataBytesPerLayerPage() &&
              view.scaleBytesPerLayerPage() == pool.scaleBytesPerLayerPage() &&
              view.bytesPerLayerPage() == pool.bytesPerLayerPage() &&
              view.bytesPerModelPage() == pool.bytesPerModelPage() &&
              view.extentAlignmentPages() == pool.extentAlignmentPages(),
          what + "view's page bytes differ from the pages'");
  require(pool.dataBytesPerLayerPage() == uint64_t{8} * kPageTokens * 256 * (format == kv::Format::Int8 ? 1 : 2),
          what + "page bytes");
  require(pool.pageLayout(0).isView(), what + "base page commits as the pages'");
  for (uint32_t page = 1; page < pool.blockPages(); ++page)
    require(!pool.pageLayout(page).isView() && pool.pageLayout(page).kvHeads == 8, what + "window page as the view");

  // Views that do not fit, or that a reader cannot take.
  const auto withBase = [&](uint32_t heads, uint32_t dimension) {
    kv::Layout layout = pool;
    layout.baseKvHeads = heads;
    layout.baseHeadDimension = dimension;
    return layout;
  };
  require(withBase(2, 1024).valid() && withBase(4, 512).valid(), what + "a view filling the slot refused");
  require(!withBase(3, 768).valid(), what + "a view of 3 x 768 (not whole page heads, past the slot) accepted");
  require(!withBase(2, 640).valid(), what + "a view not a whole number of page heads accepted");
  require(!withBase(9, 256).valid(), what + "a view of more heads than the pages' accepted");
  require(!withBase(2, 0).valid() && !withBase(0, 512).valid(), what + "a half-set view accepted");
  kv::Layout unwindowed = pool;
  unwindowed.windowTokens = 0;
  unwindowed.windowedLayers = 0;
  require(!unwindowed.valid(), what + "a base view without a window accepted");
  kv::Layout tokenMajor = pool;
  tokenMajor.valuesTokenMajor = true;
  require(!tokenMajor.valid(), what + "a view of token-major values accepted");
  kv::Layout noView = pool;
  noView.baseKvHeads = noView.baseHeadDimension = 0;
  require(noView.valid() && !noView.hasBaseView() && noView.layerLayout(5).kvHeads == 8 &&
              !noView.pageLayout(0).isView() && noView.dataBytesPerLayerPage() == pool.dataBytesPerLayerPage(),
          what + "a layout without a view changed");
}

// The packed layout (kv::Layout::packedBase): two full layers a slot, each
// place's view heads apart in the slot, the attention's view unchanged, the
// base page 3 slots instead of 5, a commit over both places; and the KV
// bytes a token a full layer takes before and after, printed as a plan line.
void checkPackedLayout(kv::Format format) {
  const std::string what = "gemma4 " + name(format) + " packed layout: ";
  const kv::Layout pool = gemmaLayout(format);
  kv::Layout packed = pool;
  packed.packedBase = true;
  require(packed.valid() && packed.basePlaces() == 2 && pool.basePlaces() == 1, what + "invalid or not 2 places");
  require(packed.pageSlots() == 3 && packed.windowUnitPages() == 9 && packed.blockPages() == 10 &&
              packed.blockRegions() == 28,
          what + "slots");
  require(packed.baseView() == pool.baseView(), what + "the full layers attend another view");
  std::set<uint32_t> regions, places;
  for (uint32_t layer = 0; layer < 30; ++layer) {
    kv::Layout attends = packed.layerLayout(layer);
    attends.packedBase = false;
    require(attends == pool.layerLayout(layer), what + "layer layout of " + std::to_string(layer));
    require(regions.insert(packed.region(layer) * 2 + packed.place(layer)).second,
            what + "two layers share a place, layer " + std::to_string(layer));
    if (!packed.windowed(layer)) {
      const auto index = uint32_t(std::find(kFullLayers.begin(), kFullLayers.end(), layer) - kFullLayers.begin());
      require(packed.blockPage(layer) == 0 && packed.slot(layer) == index / 2 && packed.place(layer) == index % 2,
              what + "full layer " + std::to_string(layer) + " placed");
    } else {
      require(packed.blockPage(layer) >= 1 && packed.place(layer) == 0, what + "sliding layer " + std::to_string(layer));
    }
  }
  // Each place's two view heads lie apart inside the page's slab of 8 x 256,
  // keys, values and scale rows alike (SplashKvAddressing: head + place x 2).
  for (uint32_t head = 0; head < 4; ++head) {
    require(splash_kv_view_slab(0, 8, 256, head, 512) == uint64_t{head} * kPageTokens * 512 &&
                splash_kv_view_slab(0, 8, 256, head, 512) + kPageTokens * 512 <= uint64_t{8} * kPageTokens * 256 &&
                splash_kv_view_scale_slab(0, 8, head) == uint64_t{head} * kPageTokens,
            what + "place heads overlap or leave the slot");
  }
  const kv::Layout commits = packed.pageLayout(0);
  require(commits.valid() && commits.isView() && commits.kvHeads == 4 && commits.headDimension == 512,
          what + "base page commit geometry");
  require(ops::PagedAttention::pathCommitKernel(commits) == "attention_" +
                                                                std::string(format == kv::Format::Int8 ? "q8" : "bf16") +
                                                                "_commit_kv4_d512_view",
          what + "base page commit kernel");
  require(ops::PagedAttention::pathCommitKernel(packed.pageLayout(1)) == ops::PagedAttention::pathCommitKernel(pool.pageLayout(1)),
          what + "window page commit");
  // Bytes: a base page holds the five full layers of 32 tokens.
  const uint64_t before = pool.bytesPerModelPage(), after = packed.bytesPerModelPage();
  require(before == 5 * pool.bytesPerLayerPage() && after == 3 * pool.bytesPerLayerPage(), what + "base page bytes");
  const uint64_t element = format == kv::Format::Int8 ? 1 : 2, scales = format == kv::Format::Int8 ? 4 : 0;
  const uint64_t used = 2 * (2 * 512 * element + 2 * scales);
  const double perLayerBefore = double(before) / kPageTokens / 5, perLayerAfter = double(after) / kPageTokens / 5;
  require(perLayerAfter >= double(used) && perLayerAfter < perLayerBefore, what + "a full layer's bytes");
  std::cout << "  plan kv_pack_base format=" << name(format) << " base_page_bytes_before=" << before
            << " base_page_bytes_after=" << after << " bytes_per_token_full_layer_before=" << perLayerBefore
            << " bytes_per_token_full_layer_after=" << perLayerAfter << " bytes_per_token_full_layer_used=" << used
            << " bytes_per_token_all_full_layers_before=" << before / kPageTokens
            << " bytes_per_token_all_full_layers_after=" << after / kPageTokens
            << " ratio=" << double(before) / double(after) << '\n';
  // Packing takes a base view.
  kv::Layout noView = pool;
  noView.baseKvHeads = noView.baseHeadDimension = 0;
  noView.packedBase = true;
  require(!noView.valid(), what + "packing without a base view accepted");
}

// Every element of the view in pages of extents of `extentPages`, slot
// `slot`, against the 2 x 512 layout of a page's slab and the pages' heads.
void checkOffsets(kv::Format format, uint32_t extentPages, uint32_t slot) {
  const std::string what = "gemma4 " + name(format) + " view offsets: ";
  const kv::Layout pool = gemmaLayout(format);
  const uint64_t element = format == kv::Format::Int8 ? 1 : 2;
  const auto data = static_cast<uint32_t>(pool.dataBytesPerLayerPage());
  const auto scale = static_cast<uint32_t>(pool.scaleBytesPerLayerPage());
  const auto at = [&](uint32_t tensor, uint32_t page) {
    return splash_kv_offset(extentPages, data, scale, slot, tensor, page);
  };
  for (uint32_t page = 0; page < extentPages; ++page) {
    std::vector<uint8_t> keys(uint64_t{8} * kPageTokens * 256), values(keys.size()), scales(8 * kPageTokens);
    for (uint32_t head = 0; head < 2; ++head) {
      const uint64_t slab = splash_kv_view_slab(page, 8, 256, head, 512);
      const uint64_t scaleSlab = splash_kv_view_scale_slab(page, 8, head);
      for (uint32_t token = 0; token < kPageTokens; ++token) {
        for (uint32_t dimension = 0; dimension < 512; ++dimension) {
          // As the kernels address them: the region's base, the view's slab,
          // the element inside it at the view's head dimension.
          const uint64_t key = at(SPLASH_KV_KEYS, 0) + (slab + splash_kv_key_element(0, token, dimension, 512)) * element;
          const uint64_t value =
              at(SPLASH_KV_VALUES, 0) + (slab + splash_kv_value_element(0, token, dimension, 512)) * element;
          require(key == at(SPLASH_KV_KEYS, page) + splash_kv_key_element(head, token, dimension, 512) * element,
                  what + "a key is not where a 2 x 512 page holds it");
          require(value == at(SPLASH_KV_VALUES, page) + splash_kv_value_element(head, token, dimension, 512) * element,
                  what + "a value is not where a 2 x 512 page holds it");
          require(value == at(SPLASH_KV_VALUES, page) +
                               splash_kv_value_element(2 * head + dimension / 256, token, dimension % 256, 256) * element,
                  what + "a value is not its physical sub-head's");
          const uint64_t keyIndex = (key - at(SPLASH_KV_KEYS, page)) / element;
          const uint64_t valueIndex = (value - at(SPLASH_KV_VALUES, page)) / element;
          require(keyIndex < keys.size() && valueIndex < values.size(), what + "an element outside its page's slab");
          require(!keys[keyIndex]++ && !values[valueIndex]++, what + "two elements share a place");
        }
        if (format == kv::Format::Int8) {
          for (const uint32_t tensor : {SPLASH_KV_KEY_SCALES, SPLASH_KV_VALUE_SCALES}) {
            const uint64_t place = at(tensor, 0) + (scaleSlab + splash_kv_scale_element(0, token)) * sizeof(float);
            require(place == at(tensor, page) + splash_kv_scale_element(head, token) * sizeof(float),
                    what + "a scale is not in rows 0-1");
          }
          const uint64_t index = scaleSlab + token - uint64_t{page} * 8 * kPageTokens;
          require(index < 2 * kPageTokens && !scales[index]++, what + "a scale outside rows 0-1 or shared");
        }
      }
    }
    // The view fills the first 2 x 32 x 512 elements of each tensor's slab
    // exactly, the physical heads 0-3; heads 4-7 stay unused.
    for (uint64_t index = 0; index < keys.size(); ++index) {
      const bool used = index < uint64_t{2} * kPageTokens * 512;
      require(keys[index] == used && values[index] == used, what + "the view does not fill heads 0-3 exactly");
    }
  }
}

// One layer's region of a CPU extent, addressed as kv_extent.h's
// SplashKvAddressing addresses it: a geometry of kvHeads x headDimension in
// pages of pageHeads x pageDimension.
struct Addressing final {
  uint32_t kvHeads, headDimension, pageHeads, pageDimension;
  bool view() const { return kvHeads != pageHeads || headDimension != pageDimension; }
  uint64_t slab(uint32_t page, uint32_t head) const {
    return view() ? splash_kv_view_slab(page, pageHeads, pageDimension, head, headDimension)
                  : (uint64_t{page} * kvHeads + head) * kPageTokens * headDimension;
  }
  uint64_t scaleSlab(uint32_t page, uint32_t head) const {
    return view() ? splash_kv_view_scale_slab(page, pageHeads, head) : (uint64_t{page} * kvHeads + head) * kPageTokens;
  }
};

template <class Element> struct Region final {
  uint32_t extentPages;
  std::vector<Element> keys, values;
  std::vector<float> keyScales, valueScales;
  Region(uint32_t pages, bool quantized)
      : extentPages(pages), keys(uint64_t{pages} * 8 * kPageTokens * 256), values(keys.size()),
        keyScales(quantized ? uint64_t{pages} * 8 * kPageTokens : 0), valueScales(keyScales.size()) {}
  bool operator==(const Region &) const = default;
};

// A row of the view's head `head` at a position: keys, values and scales.
struct Row final {
  std::vector<float> key, value;
  float keyScale = 0, valueScale = 0;
  bool operator==(const Row &) const = default;
};

template <class Element> Element encode(float value) {
  if constexpr (std::is_same_v<Element, int8_t>)
    return static_cast<int8_t>(value);
  else {
    uint32_t bits;
    std::memcpy(&bits, &value, 4);
    return static_cast<uint16_t>(bits >> 16);
  }
}
template <class Element> float decode(Element stored) {
  if constexpr (std::is_same_v<Element, int8_t>)
    return stored;
  else {
    const uint32_t bits = uint32_t{stored} << 16;
    float value;
    std::memcpy(&value, &bits, 4);
    return value;
  }
}

// A position's place: its page through the table and its token there.
std::pair<uint32_t, uint32_t> place(const std::vector<uint32_t> &table, uint32_t position) {
  return {table[position / kPageTokens], position % kPageTokens};
}

// splash_store_kv_slot (attention_store.h): a row's keys token-major, values
// dimension-major, one scale per (head, token).
template <class Element>
void store(Region<Element> &region, const Addressing &a, const std::vector<uint32_t> &table, uint32_t position,
           uint32_t head, const Row &row) {
  const auto [page, token] = place(table, position);
  const uint64_t slab = a.slab(page, head);
  for (uint32_t d = 0; d < a.headDimension; ++d) {
    region.keys[slab + splash_kv_key_element(0, token, d, a.headDimension)] = encode<Element>(row.key[d]);
    region.values[slab + splash_kv_value_element(0, token, d, a.headDimension)] = encode<Element>(row.value[d]);
  }
  if (!region.keyScales.empty()) {
    region.keyScales[a.scaleSlab(page, head) + token] = row.keyScale;
    region.valueScales[a.scaleSlab(page, head) + token] = row.valueScale;
  }
}

template <class Element>
Row read(const Region<Element> &region, const Addressing &a, const std::vector<uint32_t> &table, uint32_t position,
         uint32_t head) {
  const auto [page, token] = place(table, position);
  const uint64_t slab = a.slab(page, head);
  Row row{std::vector<float>(a.headDimension), std::vector<float>(a.headDimension)};
  for (uint32_t d = 0; d < a.headDimension; ++d) {
    row.key[d] = decode(region.keys[slab + splash_kv_key_element(0, token, d, a.headDimension)]);
    row.value[d] = decode(region.values[slab + splash_kv_value_element(0, token, d, a.headDimension)]);
  }
  if (!region.keyScales.empty()) {
    row.keyScale = region.keyScales[a.scaleSlab(page, head) + token];
    row.valueScale = region.valueScales[a.scaleSlab(page, head) + token];
  }
  return row;
}

// splash_path_commit_phase (kv_path_commit.h), every dimension of every head
// of `a`: the path's row at depth k moves from its slot to its depth's.
template <class Element>
void commit(Region<Element> &region, const Addressing &a, const std::vector<uint32_t> &table, uint32_t path,
            uint32_t committed) {
  for (uint32_t head = 0; head < a.kvHeads; ++head)
    for (uint32_t depth = 0, rows = path; rows; ++depth, rows &= rows - 1) {
      const auto row = static_cast<uint32_t>(std::countr_zero(rows));
      if (row == depth) continue;
      const auto [from, fromToken] = place(table, committed + row);
      const auto [to, toToken] = place(table, committed + depth);
      for (uint32_t d = 0; d < a.headDimension; ++d) {
        region.keys[a.slab(to, head) + splash_kv_key_element(0, toToken, d, a.headDimension)] =
            region.keys[a.slab(from, head) + splash_kv_key_element(0, fromToken, d, a.headDimension)];
        region.values[a.slab(to, head) + splash_kv_value_element(0, toToken, d, a.headDimension)] =
            region.values[a.slab(from, head) + splash_kv_value_element(0, fromToken, d, a.headDimension)];
      }
      if (!region.keyScales.empty()) {
        region.keyScales[a.scaleSlab(to, head) + toToken] = region.keyScales[a.scaleSlab(from, head) + fromToken];
        region.valueScales[a.scaleSlab(to, head) + toToken] =
            region.valueScales[a.scaleSlab(from, head) + fromToken];
      }
    }
}

Row rowOf(uint32_t position, uint32_t head, uint32_t dimension, uint32_t salt) {
  Row row{std::vector<float>(dimension), std::vector<float>(dimension)};
  for (uint32_t d = 0; d < dimension; ++d) {
    // Small integers: exact in both INT8 and BF16, different per (row, head, d).
    row.key[d] = static_cast<float>(static_cast<int>((position * 7 + head * 13 + d * 3 + salt) % 241) - 120);
    row.value[d] = static_cast<float>(static_cast<int>((position * 11 + head * 5 + d * 17 + salt) % 239) - 119);
  }
  row.keyScale = 0.5F + position + head * 1000.0F + salt;
  row.valueScale = 0.25F + position + head * 1000.0F + salt;
  return row;
}

// A decode step over the page boundary: history 0..29 committed, 8 tree rows
// stored at 30..37, the path {0, 2, 3, 5, 7} accepted; after the commit the
// history and the path read back through `a` at depths 30..34, and every byte
// outside them is as it was. Returns whether the reads match; `wrong`, the
// geometry the commit runs in, may differ from `a` (the negative control).
template <class Element> bool storeCommitRead(bool quantized, const Addressing &a, const Addressing &committedAs) {
  const std::vector<uint32_t> table{2, 0, 1};
  const uint32_t committed = 30, path = 0b10101101;
  Region<Element> region(3, quantized);
  // Sentinels in every byte the view does not hold.
  std::fill(region.keys.begin(), region.keys.end(), encode<Element>(-7));
  std::fill(region.values.begin(), region.values.end(), encode<Element>(-9));
  std::fill(region.keyScales.begin(), region.keyScales.end(), -3.0F);
  std::fill(region.valueScales.begin(), region.valueScales.end(), -5.0F);
  for (uint32_t position = 0; position < committed; ++position)
    for (uint32_t head = 0; head < a.kvHeads; ++head)
      store(region, a, table, position, head, rowOf(position, head, a.headDimension, 0));
  for (uint32_t row = 0; row < 8; ++row)
    for (uint32_t head = 0; head < a.kvHeads; ++head)
      store(region, a, table, committed + row, head, rowOf(committed + row, head, a.headDimension, 50));
  Region<Element> expected = region;
  for (uint32_t depth = 0, rows = path; rows; ++depth, rows &= rows - 1)
    for (uint32_t head = 0; head < a.kvHeads; ++head)
      store(expected, a, table, committed + depth, head,
            rowOf(committed + static_cast<uint32_t>(std::countr_zero(rows)), head, a.headDimension, 50));
  commit(region, committedAs, table, path, committed);
  bool reads = true;
  for (uint32_t position = 0; position < committed + 5; ++position)
    for (uint32_t head = 0; head < a.kvHeads; ++head)
      reads = reads && read(region, a, table, position, head) == read(expected, a, table, position, head);
  // A commit in the right geometry moves only the path's rows: the regions
  // are equal byte for byte, the unused heads' sentinels and the rows past
  // the path among them.
  return reads && (&a != &committedAs || region == expected);
}

void checkStoreCommitRead() {
  const Addressing view{2, 512, 8, 256}, pages{8, 256, 8, 256};
  require(storeCommitRead<uint16_t>(false, view, view), "bf16 view: store -> commit -> read differs");
  require(storeCommitRead<int8_t>(true, view, view), "int8 view: store -> commit -> read differs");
  // The pages' own geometry: what the window pages commit.
  require(storeCommitRead<uint16_t>(false, pages, pages), "bf16 8 x 256: store -> commit -> read differs");
  require(storeCommitRead<int8_t>(true, pages, pages), "int8 8 x 256: store -> commit -> read differs");
  // A base page committed as the pages' 8 x 256 moves the wrong bytes.
  require(!storeCommitRead<uint16_t>(false, view, pages), "bf16 view committed as 8 x 256 read back right");
  require(!storeCommitRead<int8_t>(true, view, pages), "int8 view committed as 8 x 256 read back right");
}

// The kernels the host picks for both geometries.
std::vector<std::string> checkKernels(kv::Format format) {
  const std::string what = "gemma4 " + name(format) + " kernels: ";
  const std::string f = format == kv::Format::Int8 ? "q8" : "bf16";
  const kv::Layout pool = gemmaLayout(format), view = pool.baseView();
  const ops::AttentionVariant sliding{.rotated = true, .windowTokens = 1023}, full{};
  const ops::AttentionTraits slidingTraits{.scoreScale = 1.0F, .valueNorm = true, .sharedKv = false};
  const ops::AttentionTraits fullTraits{.scoreScale = 1.0F, .valueNorm = true, .sharedKv = true};
  require(ops::PagedAttention::compiles(16, pool, false, 128, slidingTraits), what + "sliding geometry not compiled");
  require(ops::PagedAttention::compiles(16, view, false, 64, fullTraits), what + "full geometry not compiled");
  require(!ops::PagedAttention::compiles(16, pool, false, 128, {}), what + "sliding compiled at 1/sqrt(d)");
  require(!ops::PagedAttention::compiles(16, view, false, 64, slidingTraits), what + "full compiled without K = V");
  require(!ops::PagedAttention::compiles(16, view, false, 128, fullTraits), what + "full compiled at 128 pairs");
  require(!ops::PagedAttention::compiles(16, pool, true, 128, slidingTraits), what + "gated");
  kv::Layout native = view;
  native.pageKvHeads = native.pageHeadDimension = 0;
  rejects([&] { static_cast<void>(ops::PagedAttention::packedRowWidth(16, native)); }, "no KV store kernel for layout",
          what + "a native 2 x 512 layout (not a view) has kernels");

  std::vector<std::string> names;
  const auto expect = [&](const std::string &got, const std::string &want) {
    require(got == want, what + got + " is not " + want);
    names.push_back(got);
  };
  expect(ops::PagedAttention::pathCommitKernel(pool.pageLayout(0)), "attention_" + f + "_commit_kv2_d512_view");
  expect(ops::PagedAttention::pathCommitKernel(pool.pageLayout(1)), "attention_" + f + "_commit_kv8");
  expect(ops::PagedAttention::projectionKernel(16, pool, sliding, true), "attention_" + f + "_qkv_kv8_g2_f32");
  expect(ops::PagedAttention::projectionKernel(16, view, full, true), "attention_" + f + "_qkv_kv2_g8_d512_view_f32");
  require(ops::PagedAttention::packedRowWidth(16, pool) == 8192, what + "sliding packed row is not q + k + v");
  require(ops::PagedAttention::packedRowWidth(16, view) == 9216, what + "full packed row is not q + k (K = V)");
  rejects([&] { static_cast<void>(ops::PagedAttention::projectionKernel(16, pool, {.windowTokens = 1024}, true)); },
          "no attention kernel for the layer's variant", what + "a window of 1024 has kernels");

  // Split and reduce: a decode lane of 4 rows after 4,000 tokens and prompt
  // chunks of 64 rows after 0 and 32,000, with INT8 queries off and on. INT8
  // queries run where a split reads 8 pages or more (int8QueriesFromPages),
  // which the plan's splits decide: either kernel per plan, and each geometry
  // must pick its q8q kernel at least once.
  std::array<bool, 2> sawInt8Queries{};
  for (const auto [history, rows] : {std::pair{4000U, 4U}, std::pair{0U, 64U}, std::pair{32000U, 64U}})
    for (const auto activations : {ops::Int8Activations::Off, ops::Int8Activations::On})
      for (const bool isFull : {false, true}) {
        const kv::Layout layout = isFull ? view : pool;
        const uint32_t pages = (history + rows + kPageTokens - 1) / kPageTokens;
        const uint32_t stride = (rows + kPageTokens - 1) / kPageTokens * kPageTokens;
        const std::array chunk{ops::PagedAttention::chunkParams(history, rows, stride, pages)};
        const ops::AttentionPlan plan = ops::PagedAttention::plan(
            chunk, 16, layout, ops::kApple10Attention, activations,
            ops::PagedAttention::workspace(4096, 16, layout), ops::StepKind::Prefill, isFull ? full : sliding);
        const std::string suffix = isFull ? "_kv2_g8_d512_view" : "_kv8_g2_w1023";
        const bool mayScoreInt8 = format == kv::Format::Int8 && activations == ops::Int8Activations::On;
        const bool scoresInt8 = mayScoreInt8 && plan.splitPipeline() == "attention_q8q_split" + suffix;
        sawInt8Queries[isFull] = sawInt8Queries[isFull] || scoresInt8;
        expect(plan.splitPipeline(), "attention_" + std::string(scoresInt8 ? "q8q" : f) + "_split" + suffix);
        expect(plan.reducePipeline(), "attention_reduce" + suffix);
      }
  if (format == kv::Format::Int8)
    require(sawInt8Queries[0] && sawInt8Queries[1], what + "a geometry never scored INT8 queries");
  // The full layers' split of one row (_r1) runs a decode step of one lane and one row alone: not two rows, two lanes,
  // a prompt's one row, INT8 queries nor a sliding layer. Its reduce is the geometry's own.
  for (const uint32_t history : {0U, 25600U})
    for (const uint32_t rows : {1U, 2U})
      for (const size_t lanes : {size_t{1}, size_t{2}})
        for (const auto step : {ops::StepKind::Decode, ops::StepKind::Prefill})
          for (const bool isFull : {false, true})
            for (const bool int8Queries : {false, true}) {
              if (int8Queries && format != kv::Format::Int8) continue;
              const kv::Layout layout = isFull ? view : pool;
              const std::vector<kv::ChunkedPrefillParams> chunks(
                  lanes, ops::PagedAttention::chunkParams(history, rows, kPageTokens,
                                                          (history + rows + kPageTokens - 1) / kPageTokens));
              ops::AttentionCalibration row = ops::kApple9Attention;
              row.cores = 18;
              row.int8QueriesFromPages = int8Queries ? 1U : ops::kNever;
              const ops::AttentionPlan plan =
                  ops::PagedAttention::plan(chunks, 16, layout, row, ops::Int8Activations::On,
                                            ops::PagedAttention::workspace(4096, 16, layout), step,
                                            isFull ? full : sliding);
              const std::string suffix = isFull ? "_kv2_g8_d512_view" : "_kv8_g2_w1023";
              const bool oneRow =
                  isFull && rows == 1 && lanes == 1 && step == ops::StepKind::Decode && !int8Queries;
              expect(plan.splitPipeline(), "attention_" + (int8Queries ? std::string("q8q") : f) + "_split" + suffix +
                                               (oneRow ? "_r1" : ""));
              expect(plan.reducePipeline(), "attention_reduce" + suffix);
            }
  // A view's workspace: tiles of 512 dimensions, more than the pages' 256.
  const ops::AttentionWorkspace slidingSpace = ops::PagedAttention::workspace(8, 16, pool);
  const ops::AttentionWorkspace fullSpace = ops::PagedAttention::workspace(8, 16, view);
  require(fullSpace.partialsBytes == 2 * slidingSpace.partialsBytes, what + "view's partials are not twice");
  return names;
}

// The full layers' table: theta^(-i / 256) for the 64 rotated of 256 pairs,
// as ggml's freq_base^(-2i / n_dims) over 512 dimensions; YaRN refused.
void checkProportionalRope() {
  std::vector<float> frequencies(64, -1.0F);
  model::proportionalInverseFrequencies(1e6F, 256, 64, {}, frequencies);
  for (uint32_t i = 0; i < 64; ++i) {
    const double want = std::pow(1e6, -2.0 * i / 512.0);
    require(std::fabs(frequencies[i] - want) <= want * 1e-6, "proportional RoPE frequency " + std::to_string(i));
  }
  require(frequencies[0] == 1.0F && frequencies[63] < frequencies[62], "proportional RoPE order");
  std::vector<float> small(8);
  rejects([&] { model::proportionalInverseFrequencies(1e6F, 4, 8, {}, small); }, "invalid proportional",
          "more rotated pairs than pairs accepted");
  rejects([&] { model::proportionalInverseFrequencies(1e6F, 256, 64, {}, small); }, "invalid proportional",
          "a table shorter than its rotated pairs accepted");
  rejects([&] { model::proportionalInverseFrequencies(1e6F, 256, 64, {.factor = 8.0, .originalContextTokens = 4096}, frequencies); },
          "invalid proportional", "YaRN accepted");
}

} // namespace

int main(int argc, char **argv) {
  int failures = 0;
  const auto run = [&](const std::string &label, auto check) {
    try {
      check();
      std::cout << label << " ok\n";
    } catch (const std::exception &error) {
      ++failures;
      std::cout << label << " FAILED: " << error.what() << '\n';
    }
  };
  std::vector<std::string> kernels;
  for (const kv::Format format : {kv::Format::BFloat16, kv::Format::Int8}) {
    run(name(format) + " layout and view", [&] { checkLayout(format); });
    run(name(format) + " packed base layout (two full layers a slot)", [&] {
      checkPackedLayout(format);
      kernels.push_back(std::string("attention_") + (format == kv::Format::Int8 ? "q8" : "bf16") +
                        "_commit_kv4_d512_view");
    });
    run(name(format) + " view offsets equal a 2 x 512 page's (extents of 3 pages, slots 0 and 4)", [&] {
      checkOffsets(format, 3, 0);
      checkOffsets(format, 3, 4);
    });
    run(name(format) + " kernels for both geometries", [&] {
      const std::vector<std::string> names = checkKernels(format);
      kernels.insert(kernels.end(), names.begin(), names.end());
    });
  }
  run("store -> commit -> read through the view (bf16, int8; 8 x 256 commit refused)", checkStoreCommitRead);
  run("proportional RoPE frequencies", checkProportionalRope);
  run("the MTP drafter rotates its queries by the target's tables", [] {
    constexpr model::Gemma4Layout target;
    const auto sliding = target.attentionGeometry(0), full = target.attentionGeometry(target.layers - 1);
    std::vector<float> slidingTable(sliding.rotaryPairs), fullTable(full.rotatedPairs);
    model::rotaryInverseFrequencies(sliding.rotaryTheta, sliding.rotaryPairs, {}, slidingTable);
    model::proportionalInverseFrequencies(full.rotaryTheta, full.rotaryPairs, full.rotatedPairs, {}, fullTable);
    require(model::gemma4MtpInverseFrequencies(sliding, false) == slidingTable,
            "the drafter's sliding table is not the target's");
    require(model::gemma4MtpInverseFrequencies(full, true) == fullTable, "the drafter's full table is not the target's");
    std::vector<float> fp32Pow(sliding.rotaryPairs);
    model::proportionalInverseFrequencies(sliding.rotaryTheta, sliding.rotaryPairs, sliding.rotaryPairs, {}, fp32Pow);
    uint32_t moved = 0;
    for (uint32_t pair = 0; pair < sliding.rotaryPairs; ++pair) moved += fp32Pow[pair] != slidingTable[pair];
    std::cout << "sliding pairs whose fp32 pow frequency is not the target's: " << moved << " of "
              << sliding.rotaryPairs << '\n';
  });
  if (argc > 1) {
    run("every kernel named is in the metallib's list", [&] {
      std::ifstream list(argv[1]);
      require(list.good(), std::string("cannot read ") + argv[1]);
      std::set<std::string> listed;
      for (std::string line; std::getline(list, line);) {
        std::istringstream words(line);
        for (std::string word; words >> word;) listed.insert(word.front() == '_' ? word.substr(1) : word);
      }
      for (const char *extra : {"rope_build_tables_p128", "rope_build_tree_tables_p128",
                                "attention_reduce_kv8_g2_w1023_table16", "attention_reduce_kv2_g8_d512_view_table16",
                                "attention_q8q_split_kv8_g2_w1023", "attention_q8q_split_kv2_g8_d512_view"})
        kernels.push_back(extra);
      for (const std::string &kernel : std::set(kernels.begin(), kernels.end()))
        require(listed.count(kernel), kernel + " is not in the metallib");
      std::cout << "  " << std::set(kernels.begin(), kernels.end()).size() << " kernels found\n";
    });
  } else {
    std::cout << "(no kernel list given: the metallib check is skipped)\n";
  }
  if (failures) {
    std::cout << "Gemma 4 attention tests: " << failures << " failed\n";
    return 1;
  }
  std::cout << "Gemma 4 attention tests passed (0 failures)\n";
  return 0;
}
