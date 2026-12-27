#pragma once
#include <array>
#include <cstdint>

namespace splash::model {
// Fixed Tencent Qwen4 b8 checkpoint. Mixer inputs are one layer past the
// auxiliary taps; QSA and GDN indices name the actual target cache owners.
struct DSpine2Layout final {
  static constexpr uint32_t blockSize = 8, proposals = 7;
  static constexpr std::array<uint32_t,5> targetIds{19,23,27,31,35};
  static constexpr std::array<uint32_t, 5> captureLayers{20, 24, 28, 32, 36};
  static constexpr std::array<uint32_t, 5> qsaLayers{23, 27, 31, 35, 39};
  static constexpr std::array<int, 5> gdnLayers{-1, -1, 34, 34, 38};
  enum class Mode { None, ReadOnly, InBlockWY };
  static constexpr std::array modes{Mode::None, Mode::None, Mode::ReadOnly,
                                    Mode::InBlockWY, Mode::InBlockWY};
  bool operator==(const DSpine2Layout &) const = default;
};
}
