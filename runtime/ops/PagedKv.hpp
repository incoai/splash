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

namespace splash::kv {

// Selected once for a runtime and its entire page pool. Weight storage is
// independent of the KV format; requests never change it while serving.
// Int8 and BFloat16 store each head as it is. The rotated formats store each
// head rotated by one fixed orthogonal rotation of its dimensions, the
// queries rotated alike so that every score is unchanged, and the attention's
// output rotated back (kernels/common/kv_rotation.h): a rotation spreads a
// head's outlier dimensions over all of them, so that one scale per (head,
// token) fits every value. Rotated8 stores keys and values as INT8 codes,
// Rotated4 as 4-bit ones (kernels/common/kv_packed.h), RotatedK8V4 keys as INT8
// and RotatedK5V4 keys as 5-bit codes, both with 4-bit values: keys reach
// every score through the softmax, so their errors cost more than the
// values'.
enum class Format : uint32_t { Int8 = 1, BFloat16 = 2, Rotated8 = 3, Rotated4 = 4, RotatedK8V4 = 5, RotatedK5V4 = 6 };

// A format's facts, each in one place: its option name (--kv-format), its
// kernels' name (kv_paging.h SPLASH_KV_FORMATS), the bits its keys and values
// take, whether it rotates its heads, how /status names its quantization, and
// its storage's name with values token- and dimension-major.
struct FormatFacts final {
  Format format;
  std::string_view name;
  std::string_view kernel;
  uint32_t keyBits;
  uint32_t valueBits;
  bool rotated;
  std::string_view quantization;
  std::string_view tokenMajorStorage;
  std::string_view dimensionMajorStorage;
};
inline constexpr std::array kFormatFacts{
    FormatFacts{Format::Int8, "int8", "q8", 8, 8, false, "symmetric_int8",
                "q8s8_f32_scale_per_token_head_k_token_major_v_token_major",
                "q8s8_f32_scale_per_token_head_k_token_major_v_dimension_major"},
    FormatFacts{Format::BFloat16, "bf16", "bf16", 16, 16, false, "none", "bf16_k_token_major_v_token_major",
                "bf16_k_token_major_v_dimension_major"},
    FormatFacts{Format::Rotated8, "rot8", "r8", 8, 8, true, "rotated_symmetric_int8",
                "rotated_q8s8_f32_scale_per_token_head_k_token_major_v_token_major",
                "rotated_q8s8_f32_scale_per_token_head_k_token_major_v_dimension_major"},
    FormatFacts{Format::Rotated4, "rot4", "r4", 4, 4, true, "rotated_symmetric_4bit_group32",
                "rotated_q4_i8_factor_per_32_f32_scale_per_token_head_k_token_major_v_token_major",
                "rotated_q4_i8_factor_per_32_f32_scale_per_token_head_k_token_major_v_dimension_major"},
    FormatFacts{Format::RotatedK8V4, "rot-k8v4", "rk8v4", 8, 4, true,
                "rotated_symmetric_int8_keys_4bit_group32_values",
                "rotated_k_q8s8_v_q4_i8_factor_per_32_f32_scale_per_token_head_k_token_major_v_token_major",
                "rotated_k_q8s8_v_q4_i8_factor_per_32_f32_scale_per_token_head_k_token_major_v_dimension_major"},
    FormatFacts{Format::RotatedK5V4, "rot-k5v4", "rk5v4", 5, 4, true,
                "rotated_symmetric_5bit_group32_keys_4bit_group32_values",
                "rotated_k_q5_v_q4_i8_factor_per_32_f32_scale_per_token_head_k_token_major_v_token_major",
                "rotated_k_q5_v_q4_i8_factor_per_32_f32_scale_per_token_head_k_token_major_v_dimension_major"},
};
// The facts of a value no format has.
inline constexpr FormatFacts kInvalidFormatFacts{Format{}, "invalid", "invalid", 0, 0, false, "invalid", "invalid",
                                                 "invalid"};

// Every format, in kFormatFacts' order.
inline constexpr auto kFormats = [] {
  std::array<Format, kFormatFacts.size()> formats{};
  for (size_t i = 0; i < formats.size(); ++i) formats[i] = kFormatFacts[i].format;
  return formats;
}();

// kFormatFacts lists the formats in their values' order, so a format's facts
// are one row, read by every page-byte and element query.
static_assert(
    [] {
      for (size_t i = 0; i < kFormatFacts.size(); ++i)
        if (kFormatFacts[i].format != static_cast<Format>(i + 1)) return false;
      return true;
    }(),
    "kFormatFacts lists the formats in their values' order");
[[nodiscard]] constexpr const FormatFacts &facts(Format format) noexcept {
  const uint32_t row = static_cast<uint32_t>(format) - 1;
  return row < kFormatFacts.size() ? kFormatFacts[row] : kInvalidFormatFacts;
}
[[nodiscard]] constexpr bool validFormat(Format format) noexcept { return facts(format).keyBits != 0; }
[[nodiscard]] constexpr std::string_view formatName(Format format) noexcept { return facts(format).name; }

// The format a name (formatName) selects.
[[nodiscard]] constexpr std::optional<Format> parseFormat(std::string_view name) noexcept {
  for (const FormatFacts &each : kFormatFacts)
    if (each.name == name) return each.format;
  return std::nullopt;
}

// The format names, as a usage message lists them: "int8|bf16|...".
[[nodiscard]] inline std::string formatNames() {
  std::string names;
  for (const FormatFacts &each : kFormatFacts) names += (names.empty() ? "" : "|") + std::string(each.name);
  return names;
}

[[nodiscard]] constexpr bool rotated(Format format) noexcept { return facts(format).rotated; }
// Every format but BF16 takes a scale per (head, token) for each tensor.
[[nodiscard]] constexpr bool quantized(Format format) noexcept { return validFormat(format) && facts(format).keyBits < 16; }
// The bits a format stores a key or a value in.
[[nodiscard]] constexpr uint32_t keyBits(Format format) noexcept { return facts(format).keyBits; }
[[nodiscard]] constexpr uint32_t valueBits(Format format) noexcept { return facts(format).valueBits; }
// A 4- or 5-bit tensor's dimensions share an int8 factor of the row's scale
// per group of kCodeGroup (kernels/common/kv_packed.h).
inline constexpr uint32_t kCodeGroup = 32;
// The bytes of `elements` values of a tensor stored in `bits`, with a 4- or
// 5-bit tensor's group factors.
[[nodiscard]] constexpr uint64_t tensorBytes(uint64_t elements, uint32_t bits) noexcept {
  return elements * bits / 8 + (bits == 4 || bits == 5 ? elements / kCodeGroup : 0);
}
// The parts of a KV head's slab of a page of a tensor stored in `bits`, in
// order, as bytes a token: a 4- or 5-bit tensor's low four bits, a 5-bit
// one's fifth bits and its group factors (kernels/common/kv_packed.h); another
// tensor's codes alone.
[[nodiscard]] constexpr std::array<uint64_t, 3> tokenParts(uint32_t bits, uint32_t headDimension) noexcept {
  if (bits == 4 || bits == 5)
    return {headDimension / 2u, bits == 5 ? headDimension / 8u : 0u, headDimension / kCodeGroup};
  return {uint64_t{headDimension} * bits / 8, 0, 0};
}

// How a format quantizes its keys and values, as /status names it.
[[nodiscard]] constexpr std::string_view quantizationName(Format format) noexcept {
  return facts(format).quantization;
}

[[nodiscard]] constexpr std::string_view storageFormatName(Format format, bool valuesTokenMajor) noexcept {
  return valuesTokenMajor ? facts(format).tokenMajorStorage : facts(format).dimensionMajorStorage;
}

// The storage of a layout whose row a token is both its key and its value
// (Layout::sharedKeyValue): BF16 keys, or a format's rows of the latent
// (Layout::latentRows).
[[nodiscard]] constexpr std::string_view sharedStorageFormatName(Format format) noexcept {
  switch (format) {
  case Format::Int8: return "q8s8_f32_scale_per_token_128_bf16_rope_k_token_major";
  case Format::BFloat16: return "bf16_k_token_major";
  case Format::Rotated8: return "rotated_q8s8_f32_scale_per_token_128_bf16_rope_k_token_major";
  case Format::Rotated4: return "rotated_q4_i8_factor_per_32_f32_scale_per_token_128_bf16_rope_k_token_major";
  case Format::RotatedK8V4:
  case Format::RotatedK5V4: return "invalid";
  }
  return "invalid";
}

// What a pool page holds. A Full page holds K/V in its slots
// (Layout::pageSlots) and, with a block index (Layout::indexDimension), its
// block's index; an Index page holds only the index, its K/V living in the
// page's tier copy, which the request's reads of spilled KV serve
// (model::SpilledKvReads). A page's form is its extent's: an extent holds the
// first Layout::regions(form) of a Full extent's slot regions and then the
// index plane. A layout that cannot spill (Layout::spillable) has no Index
// pages.
enum class PageForm : uint8_t { Full, Index };
// The forms, by value: what arrays of a count per form hold.
inline constexpr size_t kPageForms = 2;
inline constexpr std::array<PageForm, kPageForms> kAllPageForms{PageForm::Full, PageForm::Index};

// The parts of a block's K/V that the tier copies apart, each into slots of
// a file of its own (SlotFormat): its base unit's layers, and with a window
// its window unit's (Layout::components). A layout without a window has the
// base alone.
enum class Component : uint8_t { Base, Window };
inline constexpr size_t kComponents = 2;
inline constexpr std::array<Component, kComponents> kAllComponents{Component::Base, Component::Window};
// A set of components, a bit each.
using Components = uint8_t;
[[nodiscard]] constexpr Components componentBit(Component component) noexcept {
  return static_cast<Components>(1u << static_cast<unsigned>(component));
}

// A page whose content goes to another page.
struct PageCopy final {
  uint32_t from = 0;
  uint32_t to = 0;

  bool operator==(const PageCopy &) const = default;
};

// The memory of the engine's page pool: extents of extentPages() pages,
// pageCount() a whole number of them, each of one form (PageForm) from its
// allocation to its release. Only KvPool allocates and releases them.
// Implementations provide Metal storage or deterministic test storage.
class ExtentStorage {
public:
  virtual ~ExtentStorage() = default;
  [[nodiscard]] virtual uint32_t pageCount() const noexcept = 0;
  // What a page of the form takes in its extent.
  [[nodiscard]] virtual uint64_t bytesPerPage(PageForm form) const noexcept = 0;
  [[nodiscard]] virtual uint32_t extentPages() const noexcept = 0;
  // Allocates extent `extent`, which is not allocated, for pages of the
  // form: granted, or the refusal's cause with nothing allocated.
  // std::logic_error for an allocated extent, std::invalid_argument for
  // Index pages of storage whose pages cannot spill.
  [[nodiscard]] virtual metal::AllocationResult allocateExtent(uint32_t extent, PageForm form) = 0;
  // Releases allocated extent `extent` at once. std::logic_error, changing
  // nothing, for an unallocated extent or while a command is in flight (a
  // command reaches extents through its page tables without retaining them).
  virtual void releaseExtent(uint32_t extent) = 0;
  // Copies each page's content onto its destination, both in allocated
  // extents: what both pages hold, all of it between pages of one form and
  // the index between a Full page and an Index page. How the pool moves the
  // pages of an extent it empties, and pages to the other form.
  // std::logic_error, copying nothing, for a page of an unallocated extent
  // or while a command is in flight (it reaches both pages through its
  // tables and may still write the source).
  virtual void copyPages(std::span<const PageCopy> copies) = 0;
  // Zeroes each page's content, in an allocated extent: a page one request
  // holds alone and that no command reaches yet (KvPool::clearPage).
  // std::logic_error, clearing nothing, for a page of an unallocated extent.
  virtual void clearPages(std::span<const uint32_t> pages) = 0;
};

// Shared cache format and execution limits; model dimensions live in Layout.
inline constexpr uint32_t kPageTokens = SPLASH_TARGET_KV_BLOCK_TOKENS;
// A page table's entry for a page it does not hold: a windowed layout's
// window table outside the lane's window, whose kernels read none of it.
inline constexpr uint32_t kAbsentPage = 0xffff'ffffu;
inline constexpr uint32_t kMaximumLogicalTokens =
    SPLASH_MAXIMUM_CONTEXT_TOKENS;
inline constexpr uint32_t kMaximumPhysicalTokens =
    SPLASH_MAXIMUM_PHYSICAL_KV_TOKENS;
inline constexpr int32_t kQuantizedMinimum = -127;
inline constexpr int32_t kQuantizedMaximum = 127;
// Every tensor region of an extent starts on this boundary. The attention
// kernels were tuned on it, and regions aligned to less cost Apple10's 35B
// verify kernel a fixed ~25 µs per dispatch.
inline constexpr uint64_t kExtentRegionAlignmentBytes = 64 * 1024;
// The size a pool aims its extents at (Layout::extentPagesFor stays within
// half and one and a half times it): each extent costs the serving loop an
// allocation and a release, and an extent returns memory only once all of
// its pages are free.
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

// Pages whose bytes of one tensor fill whole region alignment units.
[[nodiscard]] constexpr uint64_t pagesForAlignedRegion(
    uint64_t bytesPerPage) noexcept {
  return bytesPerPage
             ? kExtentRegionAlignmentBytes /
                   gcd(kExtentRegionAlignmentBytes, bytesPerPage)
             : 0;
}

} // namespace detail

// How an attention reads a layout's pages: every page of its rows' history
// (the dense page loop), or the blocks a block index selects, gathering
// blocks of tokens (ops::AttentionBlocks). It picks the attention kernels.
enum class Reads : uint8_t { EveryPage, SelectedBlocks };
// The value order a reader takes: a gather of blocks of tokens finds them
// contiguous only token-major; the dense page loop's PV runs faster on
// dimension-major values.
[[nodiscard]] constexpr bool valuesTokenMajorFor(Reads reads) noexcept { return reads == Reads::SelectedBlocks; }

// Physical KV geometry: Page32, in one of the formats (Format).
// Layer and head counts vary by target.
struct Layout final {
  uint32_t attentionLayers = 0;
  uint32_t kvHeads = 0;
  uint32_t headDimension = 0;
  Format format = Format::Int8;
  // A block index: each page also holds, per layer, the pooled keys of its
  // blocks of SPLASH_ATTENTION_BLOCK_TOKENS tokens, this many values each
  // (bf16 [block][dimension]), in an index region of its extent's index plane
  // (PageStorage::indexOffset). Only a complete block has a pooled key in a
  // page: whoever owns the sequence keeps the keys of its open block.
  uint32_t indexDimension = 0;
  // Whether a page holds each head's values token-major like its keys
  // ([token][dimension]) rather than dimension-major ([dimension][token]):
  // the storage order, which a reader requires (valuesTokenMajorFor).
  bool valuesTokenMajor = false;
  // A sliding window: a row at position p of a windowed layer reads the keys
  // of positions p - windowTokens to p alone, the other layers' every key up
  // to p. windowedLayers holds a bit for each windowed attention layer, bit l
  // for the l-th; both are zero for a layout without a window.
  uint32_t windowTokens = 0;
  uint64_t windowedLayers = 0;
  // How an attention reads the pages.
  Reads reads = Reads::EveryPage;
  // Whether one stored row a token is both its key and its value (absorbed
  // latent attention, whose values are its keys' latent): such a layout
  // holds BF16 keys, or a quantized format's rows of the latent with its
  // RoPE part in BF16 (latentRows), and no values.
  bool sharedKeyValue = false;

  [[nodiscard]] constexpr std::string_view storageName() const noexcept {
    return sharedKeyValue ? sharedStorageFormatName(format) : storageFormatName(format, valuesTokenMajor);
  }
  [[nodiscard]] constexpr std::string_view valueLayoutName() const noexcept {
    return sharedKeyValue ? "key_prefix" : valuesTokenMajor ? "token_major" : "dimension_major";
  }

  // A block-selecting reader gathers token-major values, and only it, or
  // keys-only MLA's own reader of every page, reads a block index.
  // A window bounds some layers but not all, and a block index lives in a
  // block's one page, so a windowed layout has none. A shared key-value
  // layout's rows are read on every page, with no window: no reader selects
  // their blocks, so they never spill a block alone (spillable).
  [[nodiscard]] constexpr bool valid() const noexcept {
    return attentionLayers && kvHeads && headDimension && validFormat(format) &&
           (!sharedKeyValue || format == Format::BFloat16 || latentRows()) && !windowTokens == !windowedLayers &&
           (!sharedKeyValue || (reads == Reads::EveryPage && !windowedLayers)) &&
           (attentionLayers >= 64 || !(windowedLayers >> attentionLayers)) &&
           (!rotated(format) || (sharedKeyValue ? latentRows() : SPLASH_KV_ROTATION_FITS(headDimension))) &&
           static_cast<uint32_t>(std::popcount(windowedLayers)) < attentionLayers &&
           (!windowedLayers || !indexDimension) && (reads != Reads::SelectedBlocks || valuesTokenMajor) &&
           (!indexDimension || reads == Reads::SelectedBlocks || sharedKeyValue);
  }
  [[nodiscard]] constexpr bool windowed(uint32_t layer) const noexcept {
    return layer < 64 && (windowedLayers >> layer & 1);
  }
  // Where a layer's K/V region sits among a block's: the layers no window
  // bounds first, then the windowed ones, each in layer order, which is also
  // the order of a block's tier slot. Without a window a layer's region is
  // the layer itself.
  [[nodiscard]] constexpr uint32_t region(uint32_t layer) const noexcept {
    const uint64_t below = layer < 64 ? windowedLayers & ((uint64_t{1} << layer) - 1) : windowedLayers;
    const auto windowedBelow = static_cast<uint32_t>(std::popcount(below));
    return windowed(layer) ? pageSlots() + windowedBelow : layer - windowedBelow;
  }
  // A page holds one region of each of this many layers, its slots: the
  // layers no window bounds, every layer without a window. A block's K/V is
  // its base unit, one page of those layers, and with a window its window
  // unit, windowUnitPages() pages that hold the windowed layers in their
  // regions' order, the last padded where they do not fill it (Inkling-2-
  // Mini: 8 slots and 5 window pages, exact; Flint: 14 slots and 3, 7 of
  // their 42 slots unused). Every page is one size, so a page a window unit
  // frees serves a base unit and the other way.
  [[nodiscard]] constexpr uint32_t pageSlots() const noexcept {
    return attentionLayers - static_cast<uint32_t>(std::popcount(windowedLayers));
  }
  [[nodiscard]] constexpr uint32_t windowUnitPages() const noexcept {
    const auto windowedCount = static_cast<uint32_t>(std::popcount(windowedLayers));
    return windowedCount && pageSlots() ? (windowedCount + pageSlots() - 1) / pageSlots() : 0;
  }
  [[nodiscard]] constexpr uint32_t blockPages() const noexcept { return 1 + windowUnitPages(); }
  // The components of a block's K/V (Component): the base, and the window
  // where there is one.
  [[nodiscard]] constexpr Components components() const noexcept {
    return componentBit(Component::Base) | (windowUnitPages() ? componentBit(Component::Window) : 0);
  }
  // The page of a block that holds a layer, 0 its base unit's and j its
  // window unit's j-th, and the layer's slot there.
  [[nodiscard]] constexpr uint32_t blockPage(uint32_t layer) const noexcept { return region(layer) / pageSlots(); }
  [[nodiscard]] constexpr uint32_t slot(uint32_t layer) const noexcept { return region(layer) % pageSlots(); }
  // The slots page `page` of a block holds a layer in.
  [[nodiscard]] constexpr uint32_t usedSlots(uint32_t page) const noexcept {
    const uint32_t first = page * pageSlots();
    return first < attentionLayers ? std::min(pageSlots(), attentionLayers - first) : 0;
  }
  // The slot regions a page of the form holds: all of them, or none (Index).
  [[nodiscard]] constexpr uint32_t regions(PageForm form) const noexcept {
    return form == PageForm::Full ? pageSlots() : 0;
  }
  // The pages before a row's own that hold keys a windowed layer's row
  // reads: a row at or past a page boundary reads none before them.
  [[nodiscard]] constexpr uint32_t windowPages() const noexcept {
    return (windowTokens + kPageTokens - 1) / kPageTokens;
  }
  // Whether a page holds rows of a shared key-value latent
  // (SPLASH_KV_LATENT_ROW_BYTES, kernels/common/kv_latent.h): the head's
  // first headDimension - SPLASH_KV_LATENT_ROPE values in a width its store
  // takes (SPLASH_KV_LATENT_FITS, a power of two a rotation turns), in a
  // quantized format of one width for keys and values, 8 or 4 bits, since a
  // row is its key and its value at once.
  [[nodiscard]] constexpr bool latentRows() const noexcept {
    const uint32_t latent = headDimension > SPLASH_KV_LATENT_ROPE ? headDimension - SPLASH_KV_LATENT_ROPE : 0;
    return sharedKeyValue && quantized(format) && keyBits(format) == valueBits(format) &&
           (keyBits(format) == 8 || keyBits(format) == 4) && SPLASH_KV_LATENT_FITS(latent, keyBits(format));
  }
  [[nodiscard]] constexpr uint32_t elementsPerScale() const noexcept {
    return !quantized(format) ? 0 : sharedKeyValue ? SPLASH_KV_LATENT_GROUP : headDimension;
  }
  [[nodiscard]] constexpr uint64_t elementsPerLayerPage() const noexcept {
    return uint64_t{kPageTokens} * kvHeads * headDimension;
  }
  // A latent row holds its scales (none apart).
  [[nodiscard]] constexpr uint64_t scalesPerTensorLayerPage() const noexcept {
    return quantized(format) && !sharedKeyValue ? uint64_t{kPageTokens} * kvHeads : 0;
  }
  // Keys and values share one scale geometry per layer page; a format may
  // store them at different widths. A shared key-value layout stores its
  // keys alone, a latent row with its scales.
  [[nodiscard]] constexpr uint64_t keyBytesPerLayerPage() const noexcept {
    if (latentRows())
      return uint64_t{kPageTokens} * kvHeads * SPLASH_KV_LATENT_ROW_BYTES(uint64_t{headDimension}, keyBits(format));
    return tensorBytes(elementsPerLayerPage(), keyBits(format));
  }
  [[nodiscard]] constexpr uint64_t valueBytesPerLayerPage() const noexcept {
    return sharedKeyValue ? 0 : tensorBytes(elementsPerLayerPage(), valueBits(format));
  }
  [[nodiscard]] constexpr uint64_t scaleBytesPerLayerPage() const noexcept {
    return scalesPerTensorLayerPage() * sizeof(float);
  }
  // The K/V bytes of one layer's page; the index bytes are apart.
  [[nodiscard]] constexpr uint64_t bytesPerLayerPage() const noexcept {
    return keyBytesPerLayerPage() + valueBytesPerLayerPage() + 2 * scaleBytesPerLayerPage();
  }
  [[nodiscard]] constexpr uint64_t indexBytesPerLayerPage() const noexcept {
    return uint64_t{kPageTokens} / SPLASH_ATTENTION_BLOCK_TOKENS * indexDimension * 2;
  }
  // A block's K/V in every layer, what its tier slot holds beside its index.
  [[nodiscard]] constexpr uint64_t kvBytesPerModelPage() const noexcept {
    return uint64_t{attentionLayers} * bytesPerLayerPage();
  }
  [[nodiscard]] constexpr uint64_t indexBytesPerModelPage() const noexcept {
    return uint64_t{attentionLayers} * indexBytesPerLayerPage();
  }
  // What a page of the form holds (PageForm).
  [[nodiscard]] constexpr uint64_t bytesPerModelPage(PageForm form = PageForm::Full) const noexcept {
    return uint64_t{regions(form)} * bytesPerLayerPage() + indexBytesPerModelPage();
  }
  // What a cached block holds in memory: its blockPages() pages.
  [[nodiscard]] constexpr uint64_t bytesPerBlock() const noexcept { return blockPages() * bytesPerModelPage(); }
  // Whether a page's K/V can leave memory while its index stays (PageForm::
  // Index): the reader selects blocks by the layout's block index, so that a
  // row reads only the blocks it selects, each contiguous in every tensor
  // (token-major values, valid()); and a page holds whole location places
  // (SPLASH_ATTENTION_LOCATION_BLOCK_BITS), so that a block read back sits at
  // its own place in a page of the hot block cache.
  [[nodiscard]] constexpr bool spillable() const noexcept {
    return reads == Reads::SelectedBlocks && indexDimension &&
           kPageTokens == SPLASH_ATTENTION_BLOCK_TOKENS << SPLASH_ATTENTION_LOCATION_BLOCK_BITS;
  }
  // An extent holds a whole number of these pages, so that every tensor
  // region starts 64 KiB-aligned. The scales are the tightest constraint:
  // 4 heads require 128 pages and 2 heads require 256. BF16 needs only 1 or
  // 2 pages, or 32 with a 128-wide index. This is allocation geometry only;
  // prefix matching remains Page32 in every format.
  [[nodiscard]] constexpr uint32_t extentAlignmentPages() const noexcept {
    uint64_t pages = 1;
    for (const uint64_t bytes : {keyBytesPerLayerPage(), valueBytesPerLayerPage(), scaleBytesPerLayerPage(),
                                 indexBytesPerLayerPage()})
      if (bytes) pages = detail::lcm(pages, detail::pagesForAlignedRegion(bytes));
    return static_cast<uint32_t>(pages);
  }

  // Extents hold whole alignment units, between half and one and a half
  // times the allocation target; a unit larger than that is an extent on its
  // own. These are the smallest and the largest sizes.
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

  // The extent size of a pool that holds `pages` pages: all of a pool's
  // extents hold the same number of pages, because kernels find a layer's
  // region from that number. Of the sizes above that fit the pool, the one
  // that leaves the fewest pages over, and the one nearest the target on a
  // tie. Zero when the pool holds fewer pages than the smallest size.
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
      if (!best || pages % extent < bestLeft ||
          (pages % extent == bestLeft && distance < bestDistance)) {
        best = extent;
        bestLeft = pages % extent;
        bestDistance = distance;
      }
    }
    return static_cast<uint32_t>(best);
  }
  // The most `bytes(extentPages)` gives over every extent size above, for
  // memory sized before a pool's extent is known: allocated at that most, or
  // within it in the pool's extents, it holds whichever the pool takes. In
  // Qwen3.8-Flash-Next's BF16 extents, 1,024 pages take 1,152 in extents of
  // 192 and 1,120 in the largest, of 224.
  template <class Bytes>
  [[nodiscard]] constexpr uint64_t mostOverExtents(const Bytes &bytes) const {
    uint64_t most = 0;
    const uint32_t step = extentAlignmentPages();
    for (uint64_t extent = minimumExtentPages(); step && extent && extent <= maximumExtentPages(); extent += step)
      most = std::max<uint64_t>(most, bytes(static_cast<uint32_t>(extent)));
    return most;
  }

  bool operator==(const Layout &) const = default;
};

} // namespace splash::kv
