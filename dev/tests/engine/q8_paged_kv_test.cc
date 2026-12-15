#include "Q8PageFormatReference.hpp"
#include "TestChecks.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace splash::kv;
using splash::test::rejects;
using splash::test::require;

namespace {

void testByteAccounting() {
  constexpr Layout bf16{16, 4, 256, Format::BFloat16};
  static_assert(bf16.valid());
  // A row that is its key and its value takes BF16 keys, or INT8 latent
  // rows of whole scale groups past the RoPE part (SPLASH_KV_LATENT_ROW_BYTES), the scales inline, no values.
  constexpr Layout sharedBf16{.attentionLayers = 1, .kvHeads = 1, .headDimension = 576, .format = Format::BFloat16,
                              .sharedKeyValue = true};
  constexpr Layout sharedInt8{.attentionLayers = 1, .kvHeads = 1, .headDimension = 576, .format = Format::Int8,
                              .sharedKeyValue = true};
  static_assert(sharedBf16.valid() && sharedInt8.valid() && sharedInt8.latentRows() && !sharedBf16.latentRows());
  static_assert(SPLASH_KV_LATENT_ROW_BYTES(576u, 8) == 656 && SPLASH_KV_LATENT_ROW_BYTES(576u, 8) % 16 == 0);
  static_assert(sharedInt8.dataBytesPerLayerPage() == 32 * 656 && sharedInt8.bytesPerLayerPage() == 32 * 656 &&
                sharedInt8.scaleBytesPerLayerPage() == 0 && sharedInt8.elementsPerScale() == 128);
  static_assert(sharedBf16.dataBytesPerLayerPage() == 32 * 576 * 2 &&
                sharedBf16.bytesPerLayerPage() == 32 * 576 * 2);
  // The host admits the widths the store compiles (SPLASH_KV_LATENT_FITS):
  // a 384-wide latent fills three scale groups, but a lane's 12 values do
  // not divide a group.
  static_assert(SPLASH_KV_LATENT_FITS(512u) && !SPLASH_KV_LATENT_FITS(384u) && !SPLASH_KV_LATENT_FITS(8192u));
  static_assert(!Layout{.attentionLayers = 1, .kvHeads = 1, .headDimension = 448, .format = Format::Int8,
                        .sharedKeyValue = true}
                     .valid());
  // Shared rows are read on every page, unwindowed, so none spills.
  static_assert(!Layout{.attentionLayers = 1, .kvHeads = 1, .headDimension = 576, .format = Format::Int8,
                        .indexDimension = 128, .valuesTokenMajor = true, .reads = Reads::SelectedBlocks,
                        .sharedKeyValue = true}
                     .valid() &&
                !Layout{.attentionLayers = 2, .kvHeads = 1, .headDimension = 576, .format = Format::Int8,
                        .windowTokens = 512, .windowedLayers = 0b01, .sharedKeyValue = true}
                     .valid());
  static_assert(!Layout{.attentionLayers = 1, .kvHeads = 1, .headDimension = 64 + 100, .sharedKeyValue = true}.valid() &&
                !Layout{.attentionLayers = 1, .kvHeads = 1, .headDimension = 64, .sharedKeyValue = true}.valid());
  require(sharedInt8.storageName() == "q8s8_f32_scale_per_token_128_bf16_rope_k_token_major" &&
              sharedBf16.storageName() == "bf16_k_token_major" && sharedBf16.valueLayoutName() == "key_prefix",
          "shared key-value pages did not name their storage");
  static_assert(bf16.bytesPerModelPage() == 2'097'152);
  static_assert(bf16.extentAlignmentPages() == 1);
  static_assert(bf16.minimumExtentPages() == 32 && bf16.maximumExtentPages() == 96);
  static_assert(4096 * bf16.bytesPerModelPage() == 8ULL * 1024 * 1024 * 1024);
  static_assert(bf16.scaleBytesPerLayerPage() == 0);
  constexpr Layout compact{10, 2, 256, Format::BFloat16};
  static_assert(compact.bytesPerModelPage() == 655'360);
  static_assert(compact.extentAlignmentPages() == 2);
  static_assert(compact.minimumExtentPages() == 104 && compact.maximumExtentPages() == 306);
  // A pool's extents hold whole alignment units, so that every tensor region
  // of an extent starts 64 KiB-aligned: the 512-byte-per-page scale regions
  // need 128 pages for four KV heads and 256 for two, BF16 one or two. The
  // size is chosen per pool between half and one and a half times the
  // 128 MiB target, leaving the fewest of its pages over, the one nearest the
  // target on a tie, and never a multiple of a smaller size.
  static_assert(kExtentRegionAlignmentBytes == 64 * 1024);
  static_assert(kOracleLayout.extentAlignmentPages() == 128);
  static_assert(kOracleLayout.minimumExtentPages() == 128 &&
                kOracleLayout.maximumExtentPages() == 128);
  static_assert(kOracleLayout.extentPagesFor(127) == 0 && kOracleLayout.extentPagesFor(128) == 128 &&
                kOracleLayout.extentPagesFor(1000) == 128);
  constexpr Layout compactInt8{10, 2, 256};
  static_assert(compactInt8.bytesPerModelPage() == 332'800);
  static_assert(compactInt8.extentAlignmentPages() == 256);
  static_assert(compactInt8.minimumExtentPages() == 256 && compactInt8.maximumExtentPages() == 512);
  static_assert(compactInt8.extentPagesFor(255) == 0 && compactInt8.extentPagesFor(511) == 256);
  // Both sizes leave nothing over, and 512 pages (162.5 MiB) is nearer the
  // target than 256 (81.25 MiB), but twice 256 pages, which leave no more
  // over at any budget. With 256 pages over, only 256 leaves nothing.
  static_assert(compactInt8.extentPagesFor(10'240) == 256);
  static_assert(compactInt8.extentPagesFor(10'496) == 256);
  // 448 pages divide by 32, 56 and 64 (128 MiB, the target), twice 32, of
  // which 56 (112 MiB) is nearest; 97 leaves one page over 32, 48 and 96
  // extents, three times 32, of which 48 (96 MiB) is nearest.
  static_assert(bf16.extentPagesFor(31) == 0 && bf16.extentPagesFor(448) == 56 &&
                bf16.extentPagesFor(97) == 48);
  static_assert(!Layout{16, 4, 256, static_cast<Format>(0)}.valid());
  static_assert(kBytesPerModelPage == 1'064'960);
  // One page's keys (or values) and their scales across the layers.
  static_assert(kOracleLayout.attentionLayers * kKeyDataBytesPerLayerPage == 512 * 1024);
  static_assert(kOracleLayout.attentionLayers * kKeyScaleBytesPerLayerPage == 8 * 1024);
  static_assert(kBytesPerModelPage == 2 * (512 + 8) * 1024);
  static_assert(4608 * kBytesPerModelPage == 4'907'335'680ULL); // 147456 tokens.
}

// Keys-only pages (absorbed latent attention, Hy4): BF16 keys, or INT8 latent
// rows of 656 bytes for 576-wide keys, scales inline, so that 12 layers'
// pages take 59 % of their BF16 bytes with the 128-wide index.
void testLatentRows() {
  constexpr Layout bf16{.attentionLayers = 12, .kvHeads = 1, .headDimension = 576, .format = Format::BFloat16,
                        .indexDimension = 128, .sharedKeyValue = true};
  constexpr Layout int8{.attentionLayers = 12, .kvHeads = 1, .headDimension = 576, .format = Format::Int8,
                        .indexDimension = 128, .sharedKeyValue = true};
  static_assert(bf16.valid() && int8.valid() && int8.latentRows() && !bf16.latentRows());
  static_assert(SPLASH_KV_LATENT_ROW_BYTES(576u, 8) == 656 && SPLASH_KV_LATENT_ROW_BYTES(576u, 8) % 16 == 0);
  static_assert(bf16.bytesPerModelPage() == 466'944 && bf16.extentAlignmentPages() == 32);
  static_assert(int8.dataBytesPerLayerPage() == 32 * 656 &&
                int8.scaleBytesPerLayerPage() == 0);
  static_assert(int8.bytesPerLayerPage() == 20'992 && int8.bytesPerModelPage() == 12 * 20'992 + 24'576);
  static_assert(int8.elementsPerScale() == 128 && bf16.elementsPerScale() == 0);
  static_assert(int8.extentAlignmentPages() == 128 && int8.extentAlignmentPages() * int8.bytesPerLayerPage() %
                                                          kExtentRegionAlignmentBytes == 0);
  static_assert(int8.minimumExtentPages() == 256 && int8.maximumExtentPages() == 640);
  static_assert(int8.bytesPerModelPage() * 1000 / bf16.bytesPerModelPage() == 592);
  require(int8.storageName() == "q8s8_f32_scale_per_token_128_bf16_rope_k_token_major" &&
              bf16.storageName() == "bf16_k_token_major",
          "keys-only pages did not name their storage");
  // Keys-only INT8 needs whole groups past the RoPE part.
  static_assert(!Layout{.attentionLayers = 1, .kvHeads = 1, .headDimension = 64 + 100, .sharedKeyValue = true}.valid());
  static_assert(!Layout{.attentionLayers = 1, .kvHeads = 1, .headDimension = 64, .sharedKeyValue = true}.valid());

  // The row: codes within half a scale, a scale per group of 128, the RoPE
  // part's bits unchanged, a zero group all zero, extremes at +-127.
  std::vector<BFloat16Bits> key(576);
  for (size_t i = 0; i < key.size(); ++i)
    key[i] = floatToBFloat16(i < 128 ? 0.0F : (i < 512 ? 0.37F * std::sin(float(i) * 0.71F) * float(i / 128) : 41.5F - i));
  key[300] = floatToBFloat16(-9.25F);
  const std::vector<uint8_t> row = encodeLatentRow(key);
  require(row.size() == 656, "a 576-wide latent row is not 656 bytes");
  const std::vector<BFloat16Bits> decoded = decodeLatentRow(row, key.size());
  for (size_t group = 0; group < 4; ++group) {
    float scale, maximum = 0.0F;
    std::memcpy(&scale, row.data() + 640 + group * 4, 4);
    for (size_t i = group * 128; i < group * 128 + 128; ++i) maximum = std::max(maximum, std::abs(bfloat16ToFloat(key[i])));
    require(scale == (maximum == 0.0F ? 0.0F : maximum / 127.0F), "a latent group's scale is not its maximum over 127");
    for (size_t i = group * 128; i < group * 128 + 128; ++i) {
      const float x = bfloat16ToFloat(key[i]), y = bfloat16ToFloat(decoded[i]);
      require(std::abs(y - x) <= scale * 0.51F + std::abs(x) / 128.0F, "a latent value is off by more than half a step");
      if (std::abs(x) == maximum && maximum > 0.0F)
        require(std::abs(std::bit_cast<int8_t>(row[i])) == 127, "a group's largest value did not code to 127");
    }
  }
  require(std::all_of(row.begin(), row.begin() + 128, [](uint8_t code) { return code == 0; }),
          "a zero group did not code to zeros");
  require(std::equal(key.begin() + 512, key.end(), decoded.begin() + 512) &&
              !std::memcmp(row.data() + 512, key.data() + 512, 128),
          "the RoPE part did not keep its bf16 bits");
  rejects([&] { (void)encodeLatentRow(std::span(key).first(64 + 100)); },
          "a latent row's key has no whole groups and RoPE part", "a latent row without whole groups was coded");
}

// A sliding window: windowedLayers names the layers whose rows read only the
// windowTokens keys before their own, and either is zero without the other.
// A page's regions hold the layers no window bounds first, then the windowed
// ones, each in layer order; without a window a layer's region is the layer.
// A page holds a region of each layer no window bounds, and a block's window
// unit the windowed ones on pages of that size.
void testWindows() {
  // Flint's 49 layers: all but 0, 1, 48 and every fourth from 5 windowed.
  constexpr uint64_t windowed = [] {
    uint64_t layers = (uint64_t{1} << 48) - 4;
    for (uint32_t layer = 5; layer < 48; layer += 4)
      layers &= ~(uint64_t{1} << layer);
    return layers;
  }();
  constexpr Layout flint{49, 4, 128, Format::Int8, 0, false, 512, windowed};
  static_assert(flint.valid() && std::popcount(windowed) == 35);
  // A page holds the 14 layers no window bounds, a block's base unit; its
  // window unit is 3 pages of the 35 windowed ones, the last holding 7 and 7
  // slots unused; a block's K/V counts what one page of every layer held.
  static_assert(flint.pageSlots() == 14 && flint.windowUnitPages() == 3 && flint.blockPages() == 4 &&
                flint.bytesPerModelPage() == 14 * flint.bytesPerLayerPage() && flint.bytesPerModelPage() == 473'088 &&
                flint.kvBytesPerModelPage() == Layout{49, 4, 128}.bytesPerModelPage() &&
                flint.bytesPerBlock() == 4 * 473'088);
  static_assert(flint.usedSlots(0) == 14 && flint.usedSlots(2) == 14 && flint.usedSlots(3) == 7 &&
                flint.usedSlots(4) == 0);
  static_assert(flint.blockPage(5) == 0 && flint.slot(5) == 2 && flint.blockPage(48) == 0 && flint.slot(48) == 13 &&
                flint.blockPage(2) == 1 && flint.slot(2) == 0 && flint.blockPage(47) == 3 && flint.slot(47) == 6);
  static_assert(Layout{49, 4, 128}.pageSlots() == 49 && Layout{49, 4, 128}.blockPages() == 1);
  // A window bounds some layers but not all, and a windowed layout has no
  // block index.
  static_assert(!Layout{2, 4, 128, Format::Int8, 0, false, 512, 0b11}.valid() &&
                !Layout{2, 4, 128, Format::Int8, 128, true, 512, 0b10, Reads::SelectedBlocks}.valid());
  static_assert(flint.region(0) == 0 && flint.region(1) == 1 && flint.region(5) == 2 &&
                flint.region(45) == 12 && flint.region(48) == 13);
  static_assert(flint.region(2) == 14 && flint.region(3) == 15 && flint.region(6) == 17 &&
                flint.region(47) == 48);
  std::vector<bool> taken(flint.attentionLayers);
  for (uint32_t layer = 0; layer < flint.attentionLayers; ++layer) {
    const uint32_t region = flint.region(layer);
    require(region < flint.attentionLayers && !taken[region], "two layers share a region");
    taken[region] = true;
    for (uint32_t later = layer + 1; later < flint.attentionLayers; ++later)
      if (flint.windowed(later) == flint.windowed(layer))
        require(flint.region(later) > region, "a class of layers is out of layer order");
  }
  // A looped target's 48 layers (one per layer application) over 8 KV heads of 128, each sixth from layer 5
  // attending every key and the other 40 windowed over the 1023 keys before a row's: its 8 full layers' regions
  // first, in layer order, then the windowed ones', on a page of 8 slots and a
  // window unit of 5 pages, exactly filled.
  constexpr Layout looped{48, 8, 128, Format::Int8, 0, false, 1023, 0x7DF7DF7DF7DFull};
  static_assert(looped.valid() && looped.regions(PageForm::Full) == 8 && looped.windowUnitPages() == 5 &&
                looped.usedSlots(5) == 8 && looped.blockPage(0) == 1 && looped.slot(46) == 7);
  static_assert(looped.region(5) == 0 && looped.region(11) == 1 && looped.region(47) == 7 && looped.region(0) == 8 &&
                looped.region(4) == 12 && looped.region(6) == 13 && looped.region(46) == 47);
  for (const Layout layout :
       {Layout{16, 4, 256}, Layout{12, 2, 256, Format::Int8, 128, true, 0, 0, Reads::SelectedBlocks}})
    for (uint32_t layer = 0; layer < layout.attentionLayers; ++layer)
      require(layout.region(layer) == layer && !layout.windowed(layer),
              "a layout without a window moved a layer");
  // Layers past the mask's 64 are never windowed and come before the
  // windowed ones.
  constexpr Layout wide{80, 2, 256, Format::Int8, 0, false, 64, 1};
  static_assert(wide.valid() && wide.region(0) == 79 && wide.region(1) == 0 &&
                wide.region(79) == 78);
  static_assert(!Layout{49, 4, 128, Format::Int8, 0, false, 512, 0}.valid() &&
                !Layout{49, 4, 128, Format::Int8, 0, false, 0, windowed}.valid() &&
                !Layout{48, 4, 128, Format::Int8, 0, false, 512, uint64_t{1} << 48}.valid());
}

void testLayouts() {
  require(splash_kv_key_element(0, 0, 1) == splash_kv_key_element(0, 0, 0) + 1,
          "a key's next dimension is not its next element");
  require(splash_kv_key_element(0, 1, 0) ==
              splash_kv_key_element(0, 0, 0) + kHeadDimension,
          "a key's next token does not follow its head dimension");
  require(splash_kv_value_element(0, 1, 0) ==
              splash_kv_value_element(0, 0, 0) + 1,
          "a value's next token is not its next element");
  require(splash_kv_value_element(0, 0, 1) ==
              splash_kv_value_element(0, 0, 0) + kPageTokens,
          "a value's next dimension does not follow the page's tokens");
  require(splash_kv_key_element(kKvHeads - 1, kPageTokens - 1,
                                kHeadDimension - 1) == kElementsPerLayerPage - 1,
          "the last key element is not the layer page's last");
  require(splash_kv_value_element(kKvHeads - 1, kPageTokens - 1,
                                  kHeadDimension - 1) == kElementsPerLayerPage - 1,
          "the last value element is not the layer page's last");
}

void testBFloat16() {
  for (float value : {0.0f, -0.0f, 1.0f, -3.5f, 1.0e-20f, 65504.0f}) {
    float roundTrip = bfloat16ToFloat(floatToBFloat16(value));
    if (value == 0.0f) {
      require(roundTrip == value, "a zero did not survive BF16");
    } else {
      require(std::abs(roundTrip - value) <= std::abs(value) / 128.0f,
              "a BF16 round trip moved a value by more than 1/128 of it");
    }
  }
  require(std::isinf(bfloat16ToFloat(
              floatToBFloat16(std::numeric_limits<float>::infinity()))),
          "an infinity did not survive BF16");
  require(std::isnan(bfloat16ToFloat(
              floatToBFloat16(std::numeric_limits<float>::quiet_NaN()))),
          "a NaN did not survive BF16");
}

void testQuantization(uint32_t validTokens) {
  uint64_t inputElements = uint64_t{validTokens} * kKvHeads * kHeadDimension;
  std::vector<float> keys(inputElements);
  std::vector<float> values(inputElements);
  for (uint32_t token = 0; token < validTokens; ++token) {
    for (uint32_t head = 0; head < kKvHeads; ++head) {
      for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
        uint64_t index = logicalIndex(token, head, dimension);
        keys[index] =
            2.5f * std::sin(float(token * 17 + head * 31 + dimension) * 0.013f);
        values[index] =
            1.75f *
            std::cos(float(token * 29 + head * 11 + dimension) * 0.017f);
      }
    }
  }
  auto page = std::make_unique<Q8LayerPage>();
  quantizeLayerPage(keys, values, validTokens, *page);
  std::vector<float> decodedKeys(kElementsPerLayerPage);
  std::vector<float> decodedValues(kElementsPerLayerPage);
  dequantizeLayerPage(*page, validTokens, decodedKeys, decodedValues);

  for (uint32_t token = 0; token < validTokens; ++token) {
    for (uint32_t head = 0; head < kKvHeads; ++head) {
      for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
        uint64_t logical = logicalIndex(token, head, dimension);
        float keyScale = page->keyScales[splash_kv_scale_element(head, token)];
        float valueScale = page->valueScales[splash_kv_scale_element(head, token)];
        require(std::abs(decodedKeys[logical] - keys[logical]) <=
                    keyScale * 0.51f + 1.0e-7f,
                "a key is off by more than half its scale");
        require(std::abs(decodedValues[logical] - values[logical]) <=
                    valueScale * 0.51f + 1.0e-7f,
                "a value is off by more than half its scale");
        require(decodedKeys[logical] ==
                    dequantizeKey(*page, head, token, dimension),
                "the page's keys and one key's dequantization differ");
        require(decodedValues[logical] ==
                    dequantizeValue(*page, head, token, dimension),
                "the page's values and one value's dequantization differ");
      }
    }
  }
  for (uint32_t token = validTokens; token < kPageTokens; ++token) {
    uint64_t logical = logicalIndex(token, 0, 0);
    require(decodedKeys[logical] == 0.0f && decodedValues[logical] == 0.0f,
            "a row past the valid tokens is not zero");
  }
}

void testZeroAndInvalidInputs() {
  constexpr uint32_t tokens = 1;
  std::vector<float> values(uint64_t{tokens} * kKvHeads * kHeadDimension);
  auto page = std::make_unique<Q8LayerPage>();
  quantizeLayerPage(values, values, tokens, *page);
  require(std::all_of(page->keys.begin(), page->keys.end(),
                      [](int8_t value) { return value == 0; }) &&
              std::all_of(page->values.begin(), page->values.end(),
                          [](int8_t value) { return value == 0; }),
          "a zero page did not quantize to zeros");
  values[0] = std::numeric_limits<float>::quiet_NaN();
  rejects([&] { quantizeLayerPage(values, values, tokens, *page); },
          "logical keys contains a non-finite value",
          "a page with a non-finite value was quantized");
}

} // namespace

int main() {
  try {
    testByteAccounting();
    testLatentRows();
    testWindows();
    testLayouts();
    testBFloat16();
    testQuantization(kPageTokens);
    testQuantization(17);
    testZeroAndInvalidInputs();
    std::cout << "q8_paged_kv_test: ok\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "q8_paged_kv_test failed: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
