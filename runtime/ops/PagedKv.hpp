#pragma once

#include "metal/abi/ExecutionGeometry.h"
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

// Selected once for a runtime and its entire page pool. Weight storage is
// independent of the KV format; requests never change it while serving. Its
// numeric value is never stored: caches, status and logs name it (FormatFacts).
enum class Format : uint32_t { Int8 = 1, BFloat16 = 2, Nvfp4 = 3, Q4 = 4 };

// What a format is, its row of kFormatFacts: the name its options, status
// and caches give it; its kernels' name prefix (ops::kernelFormat); the bits
// a value of keys or values takes in their planes; its scales, one fp32 per
// (KV head, token) of each tensor (tokenScaleBytes) or blockScaleBytes per
// scaleBlock dimensions, or none. The two storage names identify its
// cache with token-major and dimension-major values. An empty name rules
// out that order.
// Every format fact is read here, never by comparing formats, so that a
// format is a row (the kernels' side: kv_paging.h SplashKvFormat).
//
// NVFP4 is the KV format Qwen4-35B-A3B was trained with (vLLM's and SGLang's
// for it; kernels/common/kv_nvfp4.h): per 16 dimensions of a (KV head,
// token), 16 E2M1 codes and one E4M3 scale computed from the block, no global
// scale. Only a family trained with it takes it (model::kvFormatRefusal).
// Any change to the bytes it stores renames it, so that a persistent cache
// of the old bytes is never read as the new (engine::persistentCacheNamespace
// names the format).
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
};
inline constexpr std::array kFormatFacts{
    FormatFacts{Format::Int8, "int8", "q8", 8, sizeof(float), 0, "symmetric_int8", "float32",
                "q8s8_f32_scale_per_token_head_k_token_major_v_token_major",
                "q8s8_f32_scale_per_token_head_k_token_major_v_dimension_major"},
    FormatFacts{Format::BFloat16, "bf16", "bf16", 16, 0, 0, "none", "none", "bf16_k_token_major_v_token_major",
                "bf16_k_token_major_v_dimension_major"},
    FormatFacts{Format::Nvfp4, "nvfp4", "nvfp4", 4, 0, 16, "e2m1_block16", "float8_e4m3",
                "e2m1_e4m3_scale_per_16_k_token_major_v_token_major", "", 1},
    FormatFacts{Format::Q4, "q4_gs32_zpf16", "q4", 4, 0, 32, "affine_int4_group32", "float16", "",
                "q4_gs32_zpf16_k_token_major_v_dimension_major_window_bf16", 4, Format::BFloat16},
};

// A format's facts; nullptr for a value that names none.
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

// The format an option names (--kv-format), or none.
[[nodiscard]] constexpr std::optional<Format> parseFormat(std::string_view name) noexcept {
  for (const FormatFacts &facts : kFormatFacts)
    if (facts.name == name) return facts.format;
  return std::nullopt;
}

// A set of formats, a bit each: those a family takes, or a kernel geometry
// is compiled for.
using Formats = uint32_t;
[[nodiscard]] constexpr Formats formatBit(Format format) noexcept {
  return validFormat(format) ? Formats{1} << static_cast<uint32_t>(format) : 0;
}
// INT8 and BF16, the formats every family takes and every attention geometry
// is compiled for.
inline constexpr Formats kElementFormats = formatBit(Format::Int8) | formatBit(Format::BFloat16);
inline constexpr Formats kAllFormats = [] {
  Formats all = 0;
  for (const FormatFacts &facts : kFormatFacts) all |= formatBit(facts.format);
  return all;
}();

// The names of a set's formats, as an option's usage or a refusal lists
// them: "int8, bf16 or nvfp4".
[[nodiscard]] inline std::string formatChoices(Formats formats = kAllFormats) {
  std::vector<std::string_view> names;
  for (const FormatFacts &facts : kFormatFacts)
    if (formats & formatBit(facts.format)) names.push_back(facts.name);
  std::string choices;
  for (size_t i = 0; i < names.size(); ++i)
    choices += std::string(i == 0 ? "" : i + 1 == names.size() ? " or " : ", ") + std::string(names[i]);
  return choices;
}

[[nodiscard]] constexpr std::string_view storageFormatName(Format format, bool valuesTokenMajor) noexcept {
  const FormatFacts *facts = formatFacts(format);
  if (!facts) return "invalid";
  const auto name = valuesTokenMajor ? facts->storageTokenMajor : facts->storageDimensionMajor;
  return name.empty() ? "invalid" : name;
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
// In uniform layouts each tensor region starts on this boundary. The attention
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

// Physical KV geometry: Page32, in one of the formats (FormatFacts). Layer and
// head counts vary by target.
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
  // A view: the layers no window bounds,
  // those of a block's base page, store baseKvHeads heads of
  // baseHeadDimension inside each of their slots, which keep the geometry
  // above (Gemma 4: 2 heads of 512 in a slot of 8 of 256), so that every page
  // is still one size. A head's keys are its rows of baseHeadDimension
  // ([head][token][dimension], the first baseKvHeads x baseHeadDimension /
  // headDimension heads' slabs of keys), its values dimension-major (byte for
  // byte the same heads' slabs of values), and with INT8 its scales one per
  // (head, token) in the first baseKvHeads scale rows. Zero: no view.
  // baseView() is the layout the base layers' attention takes, whose
  // pageKvHeads and pageHeadDimension are the pages' geometry; zero for the
  // pages' own layout. Every byte count below is the pages'.
  uint32_t baseKvHeads = 0;
  uint32_t baseHeadDimension = 0;
  uint32_t pageKvHeads = 0;
  uint32_t pageHeadDimension = 0;
  // Base layers packed: a view's heads fill only part of a slot (Gemma 4:
  // keys and values of 2 x 512 in a slot of 8 x 256, half of it), so each
  // base layer takes one place of a slot, basePlaces() of them a slot. Place
  // p holds its view heads at p x baseKvHeads of the slot read as basePlaces()
  // x baseKvHeads heads of baseHeadDimension: keys, values and INT8 scales
  // alike. The base page then holds pageSlots() slots, not one a base layer;
  // every byte a layer stores and reads is the same, at another address. The
  // place travels in the low bits of the layer's region offset
  // (SPLASH_KV_PLACE_BITS). Opt-in: model::kvPackBaseRequested.
  bool packedBase = false;

  // The geometry the pages are laid out in: a view's pages', or
  // the layout's own.
  [[nodiscard]] constexpr uint32_t storedKvHeads() const noexcept { return pageKvHeads ? pageKvHeads : kvHeads; }
  [[nodiscard]] constexpr uint32_t storedHeadDimension() const noexcept {
    return pageHeadDimension ? pageHeadDimension : headDimension;
  }
  [[nodiscard]] constexpr bool hasBaseView() const noexcept { return baseKvHeads != 0; }
  [[nodiscard]] constexpr bool isView() const noexcept { return pageKvHeads != 0; }

  // A block-selecting reader gathers token-major values, and only it reads
  // a block index.
  // A window bounds some layers but not all, and a block index lives in a
  // block's one page, so a windowed layout has none.
  // A view of heads (a base view's, or a view's own of its pages)
  // fits the pages' slot: its heads are at most theirs, each a whole number of
  // their heads, its keys and values no more than theirs; it sits in a dense
  // reader's dimension-major pages, and with a base view the base page holds
  // the layers no window bounds alone.
  [[nodiscard]] constexpr bool valid() const noexcept {
    const auto fits = [](uint32_t heads, uint32_t dimension, uint32_t inHeads, uint32_t inDimension) {
      return heads && dimension && heads <= inHeads && dimension % inDimension == 0 &&
             uint64_t{heads} * dimension <= uint64_t{inHeads} * inDimension;
    };
    const bool viewed = hasBaseView() || isView();
    const FormatFacts *facts = formatFacts(format);
    return attentionLayers && kvHeads && headDimension && facts &&
           !(valuesTokenMajor ? facts->storageTokenMajor : facts->storageDimensionMajor).empty() &&
           (!facts->scaleBlock || headDimension % facts->scaleBlock == 0) &&
           !windowTokens == !windowedLayers &&
           (attentionLayers >= 64 || !(windowedLayers >> attentionLayers)) &&
           static_cast<uint32_t>(std::popcount(windowedLayers)) < attentionLayers &&
           (!windowedLayers || (!indexDimension && windowSlots())) &&
           (reads != Reads::SelectedBlocks || valuesTokenMajor) &&
           (!indexDimension || reads == Reads::SelectedBlocks) &&
           (!baseKvHeads == !baseHeadDimension) && (!pageKvHeads == !pageHeadDimension) &&
           !(hasBaseView() && isView()) &&
           (!hasBaseView() || (windowedLayers && fits(baseKvHeads, baseHeadDimension, kvHeads, headDimension))) &&
           (!isView() || fits(kvHeads, headDimension, pageKvHeads, pageHeadDimension)) &&
           (!viewed || (reads == Reads::EveryPage && !valuesTokenMajor && !indexDimension)) &&
           (!packedBase || (hasBaseView() &&
                            uint64_t{kvHeads} * headDimension % (uint64_t{baseKvHeads} * baseHeadDimension) == 0 &&
                            basePlaces() <= (1u << SPLASH_KV_PLACE_BITS) && basePlaces() * baseKvHeads <= kvHeads));
  }
  // The places of a slot a packed base layer takes one of (packedBase): as
  // many view layers' keys as a slot's keys plane holds; one otherwise.
  [[nodiscard]] constexpr uint32_t basePlaces() const noexcept {
    return packedBase && baseKvHeads && baseHeadDimension
               ? static_cast<uint32_t>(uint64_t{kvHeads} * headDimension /
                                       (uint64_t{baseKvHeads} * baseHeadDimension))
               : 1;
  }
  // The layers a window bounds, and those it does not (the base layers).
  [[nodiscard]] constexpr uint32_t windowedCount() const noexcept {
    return static_cast<uint32_t>(std::popcount(windowedLayers));
  }
  [[nodiscard]] constexpr uint32_t baseLayers() const noexcept { return attentionLayers - windowedCount(); }
  // A layer's place in its slot (basePlaces): a base layer's index among the
  // base layers modulo the places; 0 for every other layer.
  [[nodiscard]] constexpr uint32_t place(uint32_t layer) const noexcept {
    if (windowed(layer)) return 0;
    const uint64_t below = layer < 64 ? windowedLayers & ((uint64_t{1} << layer) - 1) : windowedLayers;
    return (layer - static_cast<uint32_t>(std::popcount(below))) % basePlaces();
  }
  // A block's regions: its base page's slots and the windowed layers'.
  [[nodiscard]] constexpr uint32_t blockRegions() const noexcept { return pageSlots() + windowedCount(); }
  // The layout the base layers' attention reads and stores in:
  // the view's heads, in pages of this layout's geometry. A layout without a
  // base view has none (an invalid layout).
  [[nodiscard]] constexpr Layout baseView() const noexcept {
    Layout view = *this;
    view.kvHeads = baseKvHeads;
    view.headDimension = baseHeadDimension;
    view.baseKvHeads = view.baseHeadDimension = 0;
    view.packedBase = false;
    view.pageKvHeads = hasBaseView() ? kvHeads : 0;
    view.pageHeadDimension = hasBaseView() ? headDimension : 0;
    return view;
  }
  // The layout layer `layer` attends in: its base view where it is
  // a base layer (not windowed) of a layout with one, else this one; and the
  // layout block page `page` holds its regions in (page 0 the base page), by
  // which its path commit moves their rows.
  [[nodiscard]] constexpr Layout layerLayout(uint32_t layer) const noexcept {
    return hasBaseView() && !windowed(layer) ? baseView() : *this;
  }
  // A packed base page commits as the view of every place's heads
  // (basePlaces() x baseKvHeads), moving each place's rows.
  [[nodiscard]] constexpr Layout pageLayout(uint32_t page) const noexcept {
    if (!hasBaseView() || page != 0) return *this;
    Layout view = baseView();
    view.kvHeads *= basePlaces();
    return view;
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
    return windowed(layer) ? pageSlots() + windowedBelow : (layer - windowedBelow) / basePlaces();
  }
  // A base page holds one region of each of this many layers, its slots: the
  // layers no window bounds, every layer without a window. A block's K/V is
  // its base unit, one page of those layers, and with a window its window
  // unit, windowUnitPages() pages that hold the windowed layers in their
  // regions' order, the last padded where they do not fill it (Inkling-2-
  // Mini: 8 slots and 5 window pages, exact; Flint: 14 slots and 3, 7 of
  // their 42 slots unused). Every page is one size, so a page a window unit
  // frees serves a base unit and the other way.
  // Packed base layers share slots (packedBase): Gemma 4's five full layers
  // take 3 slots, and its 25 sliding layers 9 window pages of 3.
  [[nodiscard]] constexpr uint32_t pageSlots() const noexcept {
    return (baseLayers() + basePlaces() - 1) / basePlaces();
  }
  // Mixed blocks keep the same physical page size and pool for either component.
  // The layer format changes only the number of window slots that fit on one page.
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
    const uint32_t count = windowedCount(), slots = windowSlots();
    return count && slots ? (count + slots - 1) / slots : 0;
  }
  [[nodiscard]] constexpr uint32_t blockPages() const noexcept { return 1 + windowUnitPages(); }
  // The components of a block's K/V (Component): the base, and the window
  // where there is one.
  [[nodiscard]] constexpr Components components() const noexcept {
    return componentBit(Component::Base) | (windowUnitPages() ? componentBit(Component::Window) : 0);
  }
  // The page of a block that holds a layer, 0 its base unit's and j its
  // window unit's j-th, and the layer's slot there.
  [[nodiscard]] constexpr uint32_t blockPage(uint32_t layer) const noexcept {
    return windowed(layer) ? 1 + (region(layer) - pageSlots()) / windowSlots() : 0;
  }
  [[nodiscard]] constexpr uint32_t slot(uint32_t layer) const noexcept {
    return windowed(layer) ? (region(layer) - pageSlots()) % windowSlots() : region(layer);
  }
  [[nodiscard]] constexpr uint32_t usedSlots(uint32_t page) const noexcept {
    if (!page) return pageSlots();
    const uint32_t first = (page - 1) * windowSlots(), count = windowedCount();
    return first < count ? std::min(windowSlots(), count - first) : 0;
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
  // The values of a (KV head, token) each scale covers: a head's for INT8,
  // a block's for NVFP4 or Q4, none for BF16.
  [[nodiscard]] constexpr uint32_t elementsPerScale() const noexcept {
    const FormatFacts *facts = formatFacts(format);
    return !facts ? 0 : facts->tokenScaleBytes ? storedHeadDimension() : facts->scaleBlock;
  }
  // The pages' geometry (storedKvHeads), a view's too.
  [[nodiscard]] constexpr uint64_t elementsPerLayerPage() const noexcept {
    return uint64_t{kPageTokens} * storedKvHeads() * storedHeadDimension();
  }
  [[nodiscard]] constexpr uint64_t scalesPerTensorLayerPage() const noexcept {
    return elementsPerScale() ? elementsPerLayerPage() / elementsPerScale() : 0;
  }
  // A (KV head, token)'s bytes of keys or values, and of their scales.
  [[nodiscard]] constexpr uint32_t dataBytesPerTokenHead() const noexcept {
    const FormatFacts *facts = formatFacts(format);
    return facts ? headDimension * facts->dataBits / 8 : 0;
  }
  [[nodiscard]] constexpr uint32_t scaleBytesPerTokenHead() const noexcept {
    const FormatFacts *facts = formatFacts(format);
    return !facts ? 0 : facts->tokenScaleBytes ? facts->tokenScaleBytes
                    : facts->scaleBlock        ? headDimension / facts->scaleBlock * facts->blockScaleBytes
                                               : 0;
  }
  // Keys and values share one data and one scale geometry per layer page.
  // By the pages' geometry (storedKvHeads, storedHeadDimension): a view's
  // regions are its pages' (a token scale a page head, as INT8's).
  [[nodiscard]] constexpr uint64_t dataBytesPerLayerPage() const noexcept {
    const FormatFacts *facts = formatFacts(format);
    return facts ? uint64_t{kPageTokens} * storedKvHeads() * storedHeadDimension() * facts->dataBits / 8 : 0;
  }
  [[nodiscard]] constexpr uint64_t scaleBytesPerLayerPage() const noexcept {
    const FormatFacts *facts = formatFacts(format);
    return !facts ? 0
           : facts->tokenScaleBytes
               ? uint64_t{kPageTokens} * storedKvHeads() * facts->tokenScaleBytes
           : facts->scaleBlock ? uint64_t{kPageTokens} * storedKvHeads() * storedHeadDimension() / facts->scaleBlock *
                                     facts->blockScaleBytes
                               : 0;
  }
  // The K/V bytes of one layer's page; the index bytes are apart.
  [[nodiscard]] constexpr uint64_t bytesPerLayerPage() const noexcept {
    return 2 * (dataBytesPerLayerPage() + scaleBytesPerLayerPage());
  }
  [[nodiscard]] constexpr uint64_t indexBytesPerLayerPage() const noexcept {
    return uint64_t{kPageTokens} / SPLASH_ATTENTION_BLOCK_TOKENS * indexDimension * 2;
  }
  // A block's K/V in every layer, what its tier slot holds beside its index.
  [[nodiscard]] constexpr uint64_t kvBytesPerModelPage() const noexcept {
    return uint64_t{pageSlots()} * bytesPerLayerPage() +
           uint64_t{windowedCount()} * forPage(1).bytesPerLayerPage();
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
  // An extent holds a whole number of these pages. In uniform layouts this
  // aligns each tensor region to 64 KiB. Mixed layouts keep tensors within
  // one page (PageStorage::layerExtentPages). The INT8 scales are the tightest
  // constraint: 4 heads require 128 pages and 2 heads require 256. BF16
  // needs only 1 or 2 pages, or 32 with a 128-wide index; NVFP4's scales of 2
  // heads of 256, 64. This is allocation geometry only; prefix matching
  // remains Page32 in every format.
  [[nodiscard]] constexpr uint32_t extentAlignmentPages() const noexcept {
    uint64_t pages = scaleBytesPerLayerPage()
                         ? detail::lcm(detail::pagesForAlignedRegion(dataBytesPerLayerPage()),
                                       detail::pagesForAlignedRegion(scaleBytesPerLayerPage()))
                         : detail::pagesForAlignedRegion(dataBytesPerLayerPage());
    if (indexDimension)
      pages = detail::lcm(pages, detail::pagesForAlignedRegion(indexBytesPerLayerPage()));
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

  // Whether a pool may take extents of `extent` pages: whole alignment units
  // between the smallest and the largest size, and no multiple of a smaller
  // such size, which leaves no fewer pages over at any budget and holds fewer
  // beside other memory (the 35B's 512 pages, which took over its 256 on a
  // tie and held 8,192 tokens fewer beside an image).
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

  // The extent size of a pool that holds `pages` pages: all of a pool's
  // extents hold the same number of pages, because kernels find a layer's
  // region from that number. Of the sizes a pool may take that fit it, the
  // one that leaves the fewest pages over, and the one nearest the target on
  // a tie. Zero when the pool holds fewer pages than the smallest size.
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
  // The pages of `pages` that whole extents of `extentPages` pages hold. The
  // memory plan counts one request's KV by it, and the hot block cache its
  // target.
  [[nodiscard]] constexpr uint64_t capacityPages(uint64_t pages, uint32_t extentPages) const noexcept {
    return extentPages ? pages - pages % extentPages : 0;
  }
  // The most `bytes(extentPages)` gives over every size a pool may take
  // (extentSize), for memory sized before a pool's extent is known:
  // allocated at that most, or within it in the pool's extents, it holds
  // whichever the pool takes. In Qwen3.8-Flash-Next's BF16 extents, 1,024
  // pages take 1,120 in extents of 160 or of 224, the most.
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
