#pragma once

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/KvExtent.h"
#include "metal/abi/PagedAttention.h"
#include "metal/Allocation.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace splash::kv {

// The numeric value is never stored: caches, status and logs use names.
enum class Format : uint32_t {
  Int8 = 1,
  BFloat16 = 2,
  Nvfp4 = 3,
  Q4 = 4,
  Rotated8 = 5,
  RotatedK8V4 = 6,
  Rotated4 = 7,
};

// Every fact of a format is read from its row, never by comparing formats. An empty storage name rules out that value
// order. A change to the stored bytes must change persistentCacheNamespace.
struct FormatFacts final {
  Format format;
  std::string_view name;
  std::string_view kernelPrefix;
  uint32_t dataBits;
  uint32_t tokenScaleBytes;
  uint32_t scaleBlock;
  std::string_view quantization;
  std::string_view scaleType;
  std::string_view storageTokenMajor;
  std::string_view storageDimensionMajor;
  uint32_t blockScaleBytes = 0;
  // A format trained on the full layers alone can leave windowed layers unquantized.
  std::optional<Format> windowFormat = std::nullopt;
  // Of token-major values where rows select blocks, if they then lie otherwise.
  std::string_view storageInBlocks = "";
  // Heads are stored turned by a fixed rotation, which spreads their outliers (kernels/common/kv_rotation.h).
  bool rotated = false;
  // The values' bits where they differ from the keys' dataBits.
  uint32_t valueBits = 0;
  // The dimensions that share an int8 factor of the row's scale in a plane of 4-bit codes (kernels/common/kv_packed.h).
  uint32_t codeGroup = 0;
};
inline constexpr std::array kFormatFacts{
    FormatFacts{Format::Int8, "int8", "q8", 8, sizeof(float), 0, "symmetric_int8", "float32",
                "q8s8_f32_scale_per_token_head_k_token_major_v_token_major",
                "q8s8_f32_scale_per_token_head_k_token_major_v_dimension_major", 0, std::nullopt,
                "q8s8_f32_scale_per_token_head_blocks_of_4_tokens_by_32_dimensions"},
    FormatFacts{Format::BFloat16, "bf16", "bf16", 16, 0, 0, "none", "none", "bf16_k_token_major_v_token_major",
                "bf16_k_token_major_v_dimension_major"},
    FormatFacts{Format::Nvfp4, "nvfp4", "nvfp4", 4, 0, 16, "e2m1_block16", "float8_e4m3",
                "e2m1_e4m3_scale_per_16_k_token_major_v_token_major", "", 1},
    FormatFacts{Format::Q4, "q4_gs32_zpf16", "q4", 4, 0, 32, "affine_int4_group32", "float16", "",
                "q4_gs32_zpf16_k_token_major_v_dimension_major_window_bf16", 4, Format::BFloat16},
    FormatFacts{Format::Rotated8, "rot8", "r8", 8, sizeof(float), 0, "rotated_symmetric_int8", "float32",
                "rotated_q8s8_f32_scale_per_token_head_k_token_major_v_token_major",
                "rotated_q8s8_f32_scale_per_token_head_k_token_major_v_dimension_major", 0, std::nullopt, "", true},
    FormatFacts{Format::RotatedK8V4, "rot-k8v4", "rk8v4", 8, sizeof(float), 0,
                "rotated_symmetric_int8_keys_4bit_group32_values", "float32",
                "rotated_k_q8s8_v_q4_i8_factor_per_32_f32_scale_per_token_head_k_token_major_v_token_major",
                "rotated_k_q8s8_v_q4_i8_factor_per_32_f32_scale_per_token_head_k_token_major_v_dimension_major", 0,
                std::nullopt, "", true, 4, 32},
    FormatFacts{Format::Rotated4, "rot4", "r4", 4, sizeof(float), 0, "rotated_symmetric_4bit_group32", "float32",
                "rotated_q4_i8_factor_per_32_f32_scale_per_token_head_k_token_major_v_token_major",
                "rotated_q4_i8_factor_per_32_f32_scale_per_token_head_k_token_major_v_dimension_major", 0,
                std::nullopt, "", true, 0, 32},
};

[[nodiscard]] constexpr const FormatFacts *formatFacts(Format format) noexcept {
  for (const FormatFacts &facts : kFormatFacts)
    if (facts.format == format) return &facts;
  return nullptr;
}

[[nodiscard]] constexpr bool validFormat(Format format) noexcept { return formatFacts(format) != nullptr; }

[[nodiscard]] constexpr std::string_view formatName(Format format) noexcept {
  const FormatFacts *facts = formatFacts(format);
  return facts ? facts->name : "invalid";
}

[[nodiscard]] constexpr bool rotated(Format format) noexcept {
  const FormatFacts *facts = formatFacts(format);
  return facts && facts->rotated;
}

[[nodiscard]] constexpr std::optional<Format> parseFormat(std::string_view name) noexcept {
  for (const FormatFacts &facts : kFormatFacts)
    if (facts.name == name) return facts.format;
  return std::nullopt;
}

using Formats = uint32_t;
[[nodiscard]] constexpr Formats formatBit(Format format) noexcept {
  return validFormat(format) ? Formats{1} << static_cast<uint32_t>(format) : 0;
}
// What every family takes and every attention geometry is compiled for.
inline constexpr Formats kElementFormats = formatBit(Format::Int8) | formatBit(Format::BFloat16);
// Every geometry but Muse Glimmer's and Mistral 5's is compiled for them too.
inline constexpr Formats kRotatedFormats = [] {
  Formats rotated = 0;
  for (const FormatFacts &facts : kFormatFacts)
    if (facts.rotated) rotated |= formatBit(facts.format);
  return rotated;
}();
inline constexpr Formats kAllFormats = [] {
  Formats all = 0;
  for (const FormatFacts &facts : kFormatFacts) all |= formatBit(facts.format);
  return all;
}();

// "int8, bf16 or nvfp4", for usage texts and refusals.
[[nodiscard]] inline std::string formatChoices(Formats formats = kAllFormats) {
  std::vector<std::string_view> names;
  for (const FormatFacts &facts : kFormatFacts)
    if (formats & formatBit(facts.format)) names.push_back(facts.name);
  std::string choices;
  for (size_t i = 0; i < names.size(); ++i)
    choices += std::string(i == 0 ? "" : i + 1 == names.size() ? " or " : ", ") + std::string(names[i]);
  return choices;
}

// Of a layout whose row is both key and value (Layout::sharedKeyValue); empty for a format it does not have.
[[nodiscard]] constexpr std::string_view sharedStorageName(Format format) noexcept {
  switch (format) {
  case Format::Int8: return "q8s8_f32_scale_per_token_128_bf16_rope_k_token_major";
  case Format::BFloat16: return "bf16_k_token_major";
  case Format::Rotated8: return "rotated_q8s8_f32_scale_per_token_128_bf16_rope_k_token_major";
  case Format::Rotated4: return "rotated_q4_i8_factor_per_32_f32_scale_per_token_128_bf16_rope_k_token_major";
  default: return "";
  }
}
// An Index page holds its block's index alone, its K/V being in the page's tier copy. All pages of an extent have one
// form.
enum class PageForm : uint8_t { Full, Index };
inline constexpr size_t kPageForms = 2;
inline constexpr std::array<PageForm, kPageForms> kAllPageForms{PageForm::Full, PageForm::Index};

// The parts of a block's K/V that the tier copies apart, each into a file of its own.
enum class Component : uint8_t { Base, Window };
inline constexpr size_t kComponents = 2;
inline constexpr std::array<Component, kComponents> kAllComponents{Component::Base, Component::Window};
using Components = uint8_t;
[[nodiscard]] constexpr Components componentBit(Component component) noexcept {
  return static_cast<Components>(1u << static_cast<unsigned>(component));
}

struct PageCopy final {
  uint32_t from = 0;
  uint32_t to = 0;

  bool operator==(const PageCopy &) const = default;
};

// The memory of the page pool, in extents of extentPages() pages of one form; only KvPool allocates and releases them.
class ExtentStorage {
public:
  virtual ~ExtentStorage() = default;
  [[nodiscard]] virtual uint32_t pageCount() const noexcept = 0;
  [[nodiscard]] virtual uint64_t bytesPerPage(PageForm form) const noexcept = 0;
  [[nodiscard]] virtual uint32_t extentPages() const noexcept = 0;
  // Throws std::logic_error for an allocated extent, std::invalid_argument for Index pages that cannot spill.
  [[nodiscard]] virtual metal::AllocationResult allocateExtent(uint32_t extent, PageForm form) = 0;
  // Throws std::logic_error for an unallocated extent or while a command is in flight: commands reach
  // extents through page tables without retaining them.
  virtual void releaseExtent(uint32_t extent) = 0;
  // Copies what both pages hold (the index alone between forms). Throws std::logic_error, copying nothing,
  // for a page of an unallocated extent or while a command is in flight.
  virtual void copyPages(std::span<const PageCopy> copies) = 0;
  // The pages must be ones no command reaches yet; std::logic_error for a page of an unallocated extent.
  virtual void clearPages(std::span<const uint32_t> pages) = 0;
};

inline constexpr uint32_t kPageTokens = SPLASH_TARGET_KV_BLOCK_TOKENS;
// The pages that hold `tokens` tokens.
template <class Count> [[nodiscard]] constexpr Count pagesOf(Count tokens) noexcept {
  return tokens / kPageTokens + (tokens % kPageTokens != 0);
}
// A page table's entry for a page it does not hold, such as one outside a lane's window.
inline constexpr uint32_t kAbsentPage = 0xffff'ffffu;
inline constexpr uint32_t kMaximumLogicalTokens =
    SPLASH_MAXIMUM_CONTEXT_TOKENS;
inline constexpr uint32_t kMaximumPhysicalTokens =
    SPLASH_MAXIMUM_PHYSICAL_KV_TOKENS;
// Where each tensor region of a uniform layout starts; the attention kernels are tuned for it.
inline constexpr uint64_t kExtentRegionAlignmentBytes = 64 * 1024;
// Extents aim at this size: each costs an allocation, and returns memory only once all its pages are free.
inline constexpr uint64_t kAllocationExtentTargetBytes = 128ull * 1024 * 1024;

namespace detail {

[[nodiscard]] constexpr uint64_t gcd(uint64_t left, uint64_t right) noexcept {
  while (right) {
    const uint64_t remainder = left % right;
    left = right;
    right = remainder;
  }
  return left;
}

[[nodiscard]] constexpr uint64_t lcm(uint64_t left, uint64_t right) noexcept {
  return left && right ? left / gcd(left, right) * right : 0;
}

// The fewest pages whose bytes of one tensor fill whole region alignment units.
[[nodiscard]] constexpr uint64_t pagesForAlignedRegion(
    uint64_t bytesPerPage) noexcept {
  return bytesPerPage
             ? kExtentRegionAlignmentBytes /
                   gcd(kExtentRegionAlignmentBytes, bytesPerPage)
             : 0;
}

} // namespace detail

// How an attention reads a layout's pages: all of its rows' history, or the blocks or single tokens an index selects.
enum class Reads : uint8_t { EveryPage, SelectedBlocks, SelectedTokens };
// Only token-major values make a token or a block of them contiguous for a gather.
[[nodiscard]] constexpr bool valuesTokenMajorFor(Reads reads) noexcept { return reads != Reads::EveryPage; }

// Physical KV geometry of a target's Page32 pages.
struct Layout final {
  uint32_t attentionLayers = 0;
  uint32_t kvHeads = 0;
  uint32_t headDimension = 0;
  Format format = Format::Int8;
  // Values of each key of a layer's index, 0 without one: bf16, pooled of a block's indexTokens tokens, or a token's own
  // in INT8, then an fp32 scale each. Only a complete block has one in a page; the sequence's owner keeps its open
  // block's keys.
  uint32_t indexDimension = 0;
  // [token][dimension] rather than [dimension][token].
  bool valuesTokenMajor = false;
  // Windowed layers (bit l for attention layer l) read only the keys of positions p - windowTokens to p;
  // both are zero without a window.
  uint32_t windowTokens = 0;
  uint64_t windowedLayers = 0;
  Reads reads = Reads::EveryPage;
  uint32_t indexTokens = SPLASH_ATTENTION_BLOCK_TOKENS;
  // One stored row a token is both its key and its value, as absorbed latent attention's: BF16 keys or latent
  // rows, no values and no window. Its reader reads every page, but it may hold a block index.
  bool sharedKeyValue = false;

  // A block index lives in a block's one page, so a windowed layout has none.
  [[nodiscard]] constexpr bool valid() const noexcept {
    const FormatFacts *facts = formatFacts(format);
    return attentionLayers && kvHeads && headDimension && facts && !storageName().empty() &&
           (!sharedKeyValue || format == Format::BFloat16 || latentRows()) &&
           (!sharedKeyValue || (reads == Reads::EveryPage && !windowedLayers)) &&
           (!facts->scaleBlock || headDimension % facts->scaleBlock == 0) &&
           (!facts->rotated || sharedKeyValue || SPLASH_KV_ROTATION_FITS(headDimension)) &&
           (attentionLayers >= 64 || !(windowedLayers >> attentionLayers)) &&
           static_cast<uint32_t>(std::popcount(windowedLayers)) < attentionLayers &&
           (!windowedLayers || (!indexDimension && windowSlots())) &&
           !windowTokens == !windowedLayers &&
           (reads == Reads::EveryPage || valuesTokenMajor) &&
           (!indexDimension || reads != Reads::EveryPage || sharedKeyValue) &&
           indexTokens && kPageTokens % indexTokens == 0;
  }
  [[nodiscard]] constexpr bool inBlocks() const noexcept {
    const FormatFacts *facts = formatFacts(format);
    return valuesTokenMajor && reads != Reads::SelectedTokens && facts && !facts->storageInBlocks.empty();
  }
  // Empty for an order that the format does not have.
  [[nodiscard]] constexpr std::string_view storageName() const noexcept {
    if (sharedKeyValue) return sharedStorageName(format);
    const FormatFacts *facts = formatFacts(format);
    return !facts             ? ""
           : inBlocks()       ? facts->storageInBlocks
           : valuesTokenMajor ? facts->storageTokenMajor
                              : facts->storageDimensionMajor;
  }
  [[nodiscard]] constexpr std::string_view valueLayoutName() const noexcept {
    return sharedKeyValue ? "key_prefix" : valuesTokenMajor ? "token_major" : "dimension_major";
  }
  [[nodiscard]] constexpr bool windowed(uint32_t layer) const noexcept {
    return layer < 64 && (windowedLayers >> layer & 1);
  }
  // A layer's K/V region among a block's, which is also the order of its tier slot: the layers without a
  // window first, then the windowed ones.
  [[nodiscard]] constexpr uint32_t region(uint32_t layer) const noexcept {
    const uint64_t below = layer < 64 ? windowedLayers & ((uint64_t{1} << layer) - 1) : windowedLayers;
    const auto windowedBelow = static_cast<uint32_t>(std::popcount(below));
    return windowed(layer) ? pageSlots() + windowedBelow : layer - windowedBelow;
  }
  // The layers no window bounds, one region each on a block's base page; the windowed layers fill
  // windowUnitPages() more pages of the same size, the last one padded.
  [[nodiscard]] constexpr uint32_t pageSlots() const noexcept {
    return attentionLayers - static_cast<uint32_t>(std::popcount(windowedLayers));
  }
  // Whether the windowed layers are stored in another format, on pages of the same size.
  [[nodiscard]] constexpr bool mixed() const noexcept {
    return windowedLayers && validFormat(format) && formatFacts(format)->windowFormat.has_value();
  }
  [[nodiscard]] constexpr Layout forPage(uint32_t page) const noexcept {
    Layout result = *this;
    if (page && mixed()) result.format = *formatFacts(format)->windowFormat;
    return result;
  }
  [[nodiscard]] constexpr Layout forLayer(uint32_t layer) const noexcept {
    return forPage(windowed(layer));
  }
  [[nodiscard]] constexpr uint32_t windowSlots() const noexcept {
    if (!mixed()) return pageSlots();
    const uint64_t slotBytes = forPage(1).bytesPerLayerPage();
    return slotBytes ? static_cast<uint32_t>(bytesPerModelPage() / slotBytes) : 0;
  }
  [[nodiscard]] constexpr uint32_t windowUnitPages() const noexcept {
    const uint32_t count = std::popcount(windowedLayers);
    const uint32_t slots = windowSlots();
    return count && slots ? (count + slots - 1) / slots : 0;
  }
  [[nodiscard]] constexpr uint32_t blockPages() const noexcept { return 1 + windowUnitPages(); }
  [[nodiscard]] constexpr Components components() const noexcept {
    return componentBit(Component::Base) | (windowUnitPages() ? componentBit(Component::Window) : 0);
  }
  // The page of a block that holds a layer: 0 is the base page, then the window unit's.
  [[nodiscard]] constexpr uint32_t blockPage(uint32_t layer) const noexcept {
    return windowed(layer) ? 1 + (region(layer) - pageSlots()) / windowSlots() : 0;
  }
  [[nodiscard]] constexpr uint32_t slot(uint32_t layer) const noexcept {
    return windowed(layer) ? (region(layer) - pageSlots()) % windowSlots() : region(layer);
  }
  [[nodiscard]] constexpr uint32_t usedSlots(uint32_t page) const noexcept {
    if (!page) return pageSlots();
    const uint32_t first = (page - 1) * windowSlots(), count = std::popcount(windowedLayers);
    return first < count ? std::min(windowSlots(), count - first) : 0;
  }
  [[nodiscard]] constexpr uint32_t regions(PageForm form) const noexcept {
    return form == PageForm::Full ? pageSlots() : 0;
  }
  // The pages before a row's own that a windowed layer's row may read.
  [[nodiscard]] constexpr uint32_t windowPages() const noexcept {
    return pagesOf(windowTokens);
  }
  // The bits of a shared key-value latent's codes: a format's whose keys and values take one width, a row being both;
  // 0 for BF16 and any other format.
  [[nodiscard]] constexpr uint32_t latentBits() const noexcept {
    const FormatFacts *facts = formatFacts(format);
    return sharedKeyValue && facts && facts->tokenScaleBytes && !facts->valueBits ? facts->dataBits : 0;
  }
  // Rows of a shared key-value latent (kernels/common/kv_latent.h), which hold their scales and their RoPE part in
  // BF16.
  [[nodiscard]] constexpr bool latentRows() const noexcept {
    const uint32_t latent = headDimension > SPLASH_KV_LATENT_ROPE ? headDimension - SPLASH_KV_LATENT_ROPE : 0;
    return latentBits() && SPLASH_KV_LATENT_FITS(latent, latentBits());
  }
  // The values of a (KV head, token) that each scale covers; 0 without scales.
  [[nodiscard]] constexpr uint32_t elementsPerScale() const noexcept {
    if (sharedKeyValue) return latentBits() ? SPLASH_KV_LATENT_GROUP : 0;
    const FormatFacts *facts = formatFacts(format);
    return !facts ? 0 : facts->tokenScaleBytes ? headDimension : facts->scaleBlock;
  }
  // Bytes of keys or of values, and of their scales.
  [[nodiscard]] constexpr uint32_t dataBytesPerTokenHead() const noexcept {
    if (latentRows()) return static_cast<uint32_t>(SPLASH_KV_LATENT_ROW_BYTES(uint64_t{headDimension}, latentBits()));
    const FormatFacts *facts = formatFacts(format);
    return facts ? planeBytesPerTokenHead(facts->dataBits) : 0;
  }
  [[nodiscard]] constexpr uint32_t valueBytesPerTokenHead() const noexcept {
    if (sharedKeyValue) return 0;
    const FormatFacts *facts = formatFacts(format);
    return facts && facts->valueBits ? planeBytesPerTokenHead(facts->valueBits) : dataBytesPerTokenHead();
  }
  [[nodiscard]] constexpr uint32_t planeBytesPerTokenHead(uint32_t bits) const noexcept {
    const FormatFacts *facts = formatFacts(format);
    return headDimension * bits / 8 + (facts && facts->codeGroup && bits < 8 ? headDimension / facts->codeGroup : 0);
  }
  // The bytes a token of each [token][...] part of a KV head's slab: 4-bit codes and their factors, or one row.
  [[nodiscard]] constexpr std::array<uint64_t, 2> tokenParts(bool values) const noexcept {
    if (sharedKeyValue) return {values ? 0u : dataBytesPerTokenHead(), 0};
    const FormatFacts *facts = formatFacts(format);
    const uint32_t bits = !facts ? 0 : values && facts->valueBits ? facts->valueBits : facts->dataBits;
    if (facts && facts->codeGroup && bits < 8) return {headDimension / 2u, headDimension / facts->codeGroup};
    return {values ? valueBytesPerTokenHead() : dataBytesPerTokenHead(), 0};
  }
  [[nodiscard]] constexpr uint32_t scaleBytesPerTokenHead() const noexcept {
    const FormatFacts *facts = formatFacts(format);
    return !facts || sharedKeyValue ? 0
           : facts->tokenScaleBytes ? facts->tokenScaleBytes
           : facts->scaleBlock      ? headDimension / facts->scaleBlock * facts->blockScaleBytes
                                    : 0;
  }
  [[nodiscard]] constexpr uint64_t dataBytesPerLayerPage() const noexcept {
    return uint64_t{kPageTokens} * kvHeads * dataBytesPerTokenHead();
  }
  [[nodiscard]] constexpr uint64_t valueBytesPerLayerPage() const noexcept {
    return uint64_t{kPageTokens} * kvHeads * valueBytesPerTokenHead();
  }
  [[nodiscard]] constexpr uint64_t scaleBytesPerLayerPage() const noexcept {
    return uint64_t{kPageTokens} * kvHeads * scaleBytesPerTokenHead();
  }
  // Keys and values with their scales, or the shared rows alone, without the index.
  [[nodiscard]] constexpr uint64_t bytesPerLayerPage() const noexcept {
    return dataBytesPerLayerPage() + valueBytesPerLayerPage() + 2 * scaleBytesPerLayerPage();
  }
  [[nodiscard]] constexpr std::string_view indexName() const noexcept {
    return sharedKeyValue                   ? "fp16 softmax-pool block"
           : reads == Reads::SelectedTokens ? "int8 token"
                                            : "bf16 block";
  }
  [[nodiscard]] constexpr uint64_t indexBytesPerLayerPage() const noexcept {
    const uint64_t key = reads == Reads::SelectedTokens ? indexDimension + sizeof(float) : 2 * uint64_t{indexDimension};
    return indexDimension ? kPageTokens / indexTokens * key : 0;
  }
  // A block's K/V in every layer, without the index.
  [[nodiscard]] constexpr uint64_t kvBytesPerModelPage() const noexcept {
    return uint64_t{pageSlots()} * bytesPerLayerPage() +
           uint64_t{attentionLayers - pageSlots()} * forPage(1).bytesPerLayerPage();
  }
  [[nodiscard]] constexpr uint64_t indexBytesPerModelPage() const noexcept {
    return uint64_t{attentionLayers} * indexBytesPerLayerPage();
  }
  [[nodiscard]] constexpr uint64_t bytesPerModelPage(PageForm form = PageForm::Full) const noexcept {
    return uint64_t{regions(form)} * bytesPerLayerPage() + indexBytesPerModelPage();
  }
  [[nodiscard]] constexpr uint64_t bytesPerBlock() const noexcept { return blockPages() * bytesPerModelPage(); }
  // Whether a page's K/V can leave memory while its index stays: rows read only the blocks they select,
  // and a page holds whole location places (SPLASH_ATTENTION_LOCATION_BLOCK_BITS).
  [[nodiscard]] constexpr bool spillable() const noexcept {
    return reads == Reads::SelectedBlocks && indexDimension &&
           kPageTokens == SPLASH_ATTENTION_BLOCK_TOKENS << SPLASH_ATTENTION_LOCATION_BLOCK_BITS;
  }
  // An extent is a whole number of these pages, which aligns each tensor region of a uniform layout to
  // kExtentRegionAlignmentBytes; mixed layouts keep tensors within a page (PageStorage::layerExtentPages).
  [[nodiscard]] constexpr uint32_t extentAlignmentPages() const noexcept {
    uint64_t pages = scaleBytesPerLayerPage()
                         ? detail::lcm(detail::pagesForAlignedRegion(dataBytesPerLayerPage()),
                                       detail::pagesForAlignedRegion(scaleBytesPerLayerPage()))
                         : detail::pagesForAlignedRegion(dataBytesPerLayerPage());
    if (valueBytesPerLayerPage() && valueBytesPerLayerPage() != dataBytesPerLayerPage())
      pages = detail::lcm(pages, detail::pagesForAlignedRegion(valueBytesPerLayerPage()));
    if (indexDimension)
      pages = detail::lcm(pages, detail::pagesForAlignedRegion(indexBytesPerLayerPage()));
    return static_cast<uint32_t>(pages);
  }

  // Between half and one and a half times the allocation target, or one alignment unit if that is larger.
  [[nodiscard]] constexpr uint32_t minimumExtentPages() const noexcept {
    const uint64_t unit = uint64_t{extentAlignmentPages()} * bytesPerModelPage();
    if (!unit)
      return 0;
    const uint64_t units =
        std::max<uint64_t>(1, (kAllocationExtentTargetBytes / 2 + unit - 1) / unit);
    return static_cast<uint32_t>(units * extentAlignmentPages());
  }
  [[nodiscard]] constexpr uint32_t maximumExtentPages() const noexcept {
    const uint64_t unit = uint64_t{extentAlignmentPages()} * bytesPerModelPage();
    if (!unit)
      return 0;
    const uint64_t units = kAllocationExtentTargetBytes * 3 / 2 / unit;
    return std::max(static_cast<uint32_t>(units * extentAlignmentPages()),
                    minimumExtentPages());
  }

  // Whether a pool may take extents of `extent` pages: whole alignment units within the limits, and no
  // multiple of a smaller such size, which never leaves more pages over.
  [[nodiscard]] constexpr bool extentSize(uint64_t extent) const noexcept {
    const uint32_t step = extentAlignmentPages();
    const uint64_t smallest = minimumExtentPages();
    if (!smallest || extent < smallest || extent > maximumExtentPages() || extent % step)
      return false;
    for (uint64_t times = 2; extent / times >= smallest; ++times)
      if (extent % times == 0 && extent / times % step == 0)
        return false;
    return true;
  }

  // The one extent size of a pool of `pages` pages (kernels find a layer's region from it): the fewest
  // pages left over, then nearest the target; zero when the pool is below the smallest size.
  [[nodiscard]] constexpr uint32_t extentPagesFor(uint64_t pages) const noexcept {
    const uint32_t step = extentAlignmentPages();
    const uint64_t smallest = minimumExtentPages();
    if (!smallest || pages < smallest)
      return 0;
    const uint64_t largest = std::min<uint64_t>(maximumExtentPages(), pages);
    uint64_t best = 0, bestLeft = 0, bestDistance = 0;
    for (uint64_t extent = smallest; extent <= largest; extent += step) {
      const uint64_t bytes = extent * bytesPerModelPage();
      const uint64_t distance = bytes > kAllocationExtentTargetBytes
                                    ? bytes - kAllocationExtentTargetBytes
                                    : kAllocationExtentTargetBytes - bytes;
      if (extentSize(extent) && (!best || pages % extent < bestLeft ||
                                 (pages % extent == bestLeft && distance < bestDistance))) {
        best = extent;
        bestLeft = pages % extent;
        bestDistance = distance;
      }
    }
    return static_cast<uint32_t>(best);
  }
  // The pages of `pages` that whole extents hold.
  [[nodiscard]] constexpr uint64_t capacityPages(uint64_t pages, uint32_t extentPages) const noexcept {
    return extentPages ? pages - pages % extentPages : 0;
  }
  // The most `bytes(extentPages)` gives over every size a pool may take, for memory sized before the
  // pool's extent is known.
  template <class Bytes>
  [[nodiscard]] constexpr uint64_t mostOverExtents(const Bytes &bytes) const {
    uint64_t most = 0;
    const uint32_t step = extentAlignmentPages();
    for (uint64_t extent = minimumExtentPages(); step && extent && extent <= maximumExtentPages(); extent += step)
      if (extentSize(extent))
        most = std::max<uint64_t>(most, bytes(static_cast<uint32_t>(extent)));
    return most;
  }

  bool operator==(const Layout &) const = default;
};

} // namespace splash::kv
