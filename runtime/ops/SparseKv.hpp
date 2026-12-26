#pragma once

#include "metal/abi/SparseSelect.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace splash::ops {

// What NemoChonk's sparse attention keeps its keys and values as. The scale:
// a power of two a byte per 128 values (FP8), an FP16 per 128 (INT8) or per 32
// (INT4). The kernels' names carry the format's (sparse_select.metal).
enum class SparseKv : uint8_t { Fp8, Bf16, Int8, Int4 };

struct SparseKvFormat final {
  SparseKv kv;
  std::string_view name;
  // Of a token's keys, and as many of its values.
  uint32_t bytes, scaleBytes;
};

inline constexpr std::array<SparseKvFormat, 4> kSparseKvFormats{{
    {SparseKv::Fp8, "fp8", SPARSE_MQA_WIDTH, SPARSE_MQA_WIDTH / 128u},
    {SparseKv::Bf16, "bf16", SPARSE_MQA_WIDTH * 2u, 0u},
    {SparseKv::Int8, "int8", SPARSE_MQA_WIDTH, SPARSE_MQA_WIDTH / 128u * 2u},
    {SparseKv::Int4, "int4", SPARSE_MQA_WIDTH / 2u, SPARSE_MQA_WIDTH / 32u * 2u},
}};

[[nodiscard]] constexpr const SparseKvFormat &sparseKvFormat(SparseKv kv) noexcept {
  return kSparseKvFormats[static_cast<uint8_t>(kv)];
}

[[nodiscard]] constexpr std::optional<SparseKv> parseSparseKv(std::string_view name) noexcept {
  for (const auto &format : kSparseKvFormats)
    if (format.name == name) return format.kv;
  return std::nullopt;
}

} // namespace splash::ops
