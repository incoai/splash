#pragma once

// Hy4's absorbed multi-head latent attention (kernels/shared/latent_attention.metal):
// every query head of a row attends to the row's keys, each the latent of
// LATENT_ATTENTION_ABSORBED_KEY_DIM values (its LATENT_ATTENTION_DIM values
// and their RoPE part) that is also its value, which all heads share, beside
// a sink logit per head. A row's keys are indices (metal/abi/LatentAttention.h):
// of the step's own latents, or of Hy4's cached latents through an address
// table (HY4_KEY_* in metal/abi/Hy4Forward.h).

#include "metal/CommandGraph.hpp"
#include "metal/abi/LatentAttention.h"
#include "ops/KernelCalibration.hpp"
#include "ops/PagedKv.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace splash::ops {

struct LatentAttention final {
  // The cached latents a step's keys name: each lane's page table or ring
  // (`table`, an address table), its pages in `format` (bf16 keys, or latent
  // rows of one width for keys and values, kv::Layout::latentRows) and the
  // layer's region `kv` in every extent.
  struct CachedKeys final {
    std::shared_ptr<const std::vector<metal::MetalBuffer>> table;
    SplashKvLayer kv{};
    kv::Format format = kv::Format::BFloat16;
  };
  // out = [rows][heads][LATENT_ATTENTION_DIM]: each head of q (bf16
  // [rows][heads][LATENT_ATTENTION_ABSORBED_KEY_DIM]) over its row's keys,
  // the first counts[row] of indices [rows][keyStride] (uint32) into `step`
  // (the step's bf16 latents) or `cached`, its scores scaled by `scale`, and
  // its sink of `sinks` (fp32 [heads]). `scores` (scoreBytes) holds the
  // weights between the passes, and `parts` (partBytes) the sums over parts
  // of the keys. The output is fp32, or bf16 where the step takes the matrix
  // passes (matrixValues) and `bf16MatrixValues` asks for it.
  // A rotated format of the cached keys (kv::rotated) takes its queries
  // rotated and leaves its output rotated (Hy4Latent::addRotation).
  // The passes follow the device's `calibration`: on a device with neural
  // accelerators they take the matmul units (matmulUnits), elsewhere the
  // simdgroup passes.
  static void add(metal::CommandGraph &graph, metal::MetalBuffer q, metal::MetalBuffer step, const CachedKeys &cached,
                  metal::MetalBuffer indices, metal::MetalBuffer counts, metal::MetalBuffer sinks,
                  metal::MetalBuffer scores, metal::MetalBuffer parts, metal::MetalBuffer out, uint32_t heads,
                  uint32_t keyStride, float scale, uint32_t rows, bool bf16MatrixValues,
                  const KernelCalibration &calibration);
  // Whether add's step of `rows` rows at `keyStride` takes the matrix passes,
  // which write bf16 output when given bf16MatrixValues.
  [[nodiscard]] static bool matrixValues(uint32_t rows, uint32_t keyStride,
                                         const KernelCalibration &calibration) noexcept;
  // Whether a step's matrix passes run on the matmul units (MPP tensor ops):
  // keys of at least a line of 32 a row, on a device with neural
  // accelerators.
  [[nodiscard]] static bool matmulUnits(uint32_t keyStride, const KernelCalibration &calibration) noexcept;
  // The bytes of the sums over parts of the keys `rows` rows take, and the
  // most any step takes on the device of `calibration`.
  [[nodiscard]] static uint64_t partBytes(uint32_t heads, uint32_t rows, uint32_t keyStride,
                                          const KernelCalibration &calibration) noexcept;
  [[nodiscard]] static uint64_t mostPartBytes(uint32_t heads, const KernelCalibration &calibration) noexcept;
  // The most bytes of sums any device's steps take: LATENT_ATTENTION_MAX_PARTS
  // parts of a step's rows.
  [[nodiscard]] static constexpr uint64_t plannedPartBytes(uint32_t heads) noexcept {
    return uint64_t{LATENT_ATTENTION_MAX_PARTS} * heads * LATENT_ATTENTION_DIM * sizeof(float);
  }
  // The bytes of the scores of `rows` rows, whose matmul units' scores pass
  // takes its parts of the width.
  [[nodiscard]] static uint64_t scoreBytes(uint32_t heads, uint32_t rows, uint32_t keyStride,
                                           const KernelCalibration &calibration) noexcept;
};

} // namespace splash::ops
