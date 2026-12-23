#pragma once

#include "diffusion/StoredWeights.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Diffusion.h"
#include "model/SafetensorsCheckpoint.hpp"

#include <cstdint>
#include <string>

// The weights and the dispatches of the convolutions that a codec is made of
// (metal/abi/Diffusion.h, kernels/diffusion/convolution.metal).
namespace splash::diffusion {

// The size of images [clip][frame][row][column][channel], of channels in whole
// fours, and of even sides where a convolution halves them. A convolution sees
// the frames of a clip in order, the first ones after images of zeros.
struct ImageSize final {
  uint32_t clips = 0, frames = 0, height = 0, width = 0;
  [[nodiscard]] uint32_t images() const noexcept { return clips * frames; }
  [[nodiscard]] uint64_t pixels() const noexcept { return uint64_t{images()} * height * width; }
};
// Images fp32 or fp16 (metal/abi/Diffusion.h), and what normalizes their groups
// of channels: {mean, 1 / deviation} [image][group]. None: nothing does.
struct Images final {
  metal::MetalBuffer values, statistics;
  uint32_t line = 0;    // values from a line to the next; 0: a line's
  bool halves = false;  // fp16
};
[[nodiscard]] uint64_t imageBytes(const ImageSize &size, uint32_t channels) noexcept;
[[nodiscard]] metal::MetalBuffer allocateStatistics(metal::MetalBackend &backend, const ImageSize &size);
// Images of whole 128 channels, with their statistics.
[[nodiscard]] Images allocateImages(metal::MetalBackend &backend, const ImageSize &size, uint32_t channels);
// What a convolution computes in: the points of its input (metal/abi/
// Diffusion.h), of as many of its lines at a time as there is memory for, and
// the sums of an output with statistics.
struct ConvolutionScratch final {
  metal::MetalBuffer points, sums;
};
[[nodiscard]] uint64_t pointBytes(const ImageSize &size, uint32_t channels) noexcept;
// Of all lines or, with `mostPointBytes`, of as many as these hold.
[[nodiscard]] ConvolutionScratch allocateScratch(metal::MetalBackend &backend, const ImageSize &size,
                                                 uint32_t channels, uint64_t mostPointBytes = UINT64_MAX);

// What normalizes the images a convolution takes, before a SiLU: nothing, and
// no SiLU either, the mean and the deviation of each group of channels over an
// image, or the size of each pixel.
struct Norm final {
  enum class Kind : uint8_t { None, Groups, Pixels };
  Kind kind = Kind::None;
  metal::MetalBuffer scale, shift;  // fp32 [channel]; of pixels no shift
};
[[nodiscard]] Norm loadGroupNorm(metal::MetalBackend &backend, const model::SafetensorsCheckpoint &checkpoint,
                                 const std::string &name, uint32_t channels);
[[nodiscard]] Norm loadPixelNorm(metal::MetalBackend &backend, const model::SafetensorsCheckpoint &checkpoint,
                                 const std::string &name, uint32_t channels);

// What surrounds an image: the lines and columns next to its edges, mirrored,
// or zeros.
enum class Edge : uint8_t { Mirrored, Zero };
// Whether a convolution makes every line and column of the output, every
// second one, for which it pads after the last alone, or those of images whose
// lines and columns come twice.
enum class Resampling : uint8_t { None, Halved = DIFFUSION_IMAGE_HALVED, Doubled = DIFFUSION_IMAGE_DOUBLED };

// A convolution of 1 or 3 taps down, across and over time. Where a checkpoint
// has one over time and three down and across, a clip has one frame.
struct Convolution final {
  uint32_t inputs = 0, outputs = 0;
  uint32_t taps = 0;
  Norm norm;
  Edge edge = Edge::Mirrored;
  Resampling resampling = Resampling::None;
  uint32_t timeStride = 1;
  metal::MetalBuffer values;  // fp16 [image back][point][whole tiles of outputs][tap across][points' input]
  metal::MetalBuffer bias;    // fp32 [output]
  [[nodiscard]] explicit operator bool() const noexcept { return taps != 0; }
  // Of the output of images of `size`.
  [[nodiscard]] ImageSize output(const ImageSize &size) const noexcept;
};
// One of the weights [output][input][time][row][column] or, of one tap over
// time, [output][input][row][column], and a bias. Inputs are filled up to a
// whole four.
[[nodiscard]] Convolution makeConvolution(metal::MetalBackend &backend, const StoredTensor &weight,
                                          const StoredTensor &bias, Norm norm, Edge edge);
// Makes the weights of a convolution and its bias those of `map` of its
// outputs.
void mapOutputs(const AffineMap &map, StoredTensor &weight, StoredTensor &bias);

// The statistics of an image that no convolution made as it is, fp32, whose
// lines follow one another.
void addStatistics(metal::CommandGraph &graph, const Images &image, const ImageSize &size, uint32_t channels,
                   const ConvolutionScratch &scratch);

// output = the convolution of images or, where `addend` is some, addend + it.
// The output may be the images, and the addend the output, as which it lies.
void addConvolution(metal::CommandGraph &graph, const Images &images, const ImageSize &size,
                    const Convolution &convolution, const ConvolutionScratch &scratch, const metal::MetalBuffer &addend,
                    const Images &output);

// What goes past a level that halves or doubles its images' lines and columns,
// or neither (metal/abi/Diffusion.h).
struct ImageShortcut final {
  uint32_t channels = 0, outputs = 0;
  Resampling resampling = Resampling::None;
  uint32_t phase = 0;
};
// output = the resampled images, for a convolution to be added to; or, where
// they stay as they are, output += the images.
void addShortcut(metal::CommandGraph &graph, const metal::MetalBuffer &images, const ImageShortcut &shortcut,
                 const ImageSize &size, const metal::MetalBuffer &output);

// x' = shortcut(x) + second(first(x)), without a shortcut where the width
// stays.
struct ResidualBlock final {
  Convolution first, second, shortcut;
};
// Through `hidden`; the output may be the images.
void addResidualBlock(metal::CommandGraph &graph, const Images &images, const ImageSize &size,
                      const ResidualBlock &block, const ConvolutionScratch &scratch, const Images &hidden,
                      const Images &output);
// The same of a block with a shortcut whose hidden images and output lie over
// the images, line for line, but one line ahead: a line of both is written only
// once no other is made of the one under it. `shortcutPoints`: as `scratch`'s.
void addResidualBlockOver(metal::CommandGraph &graph, const Images &images, const ImageSize &size,
                          const ResidualBlock &block, const ConvolutionScratch &scratch,
                          const metal::MetalBuffer &shortcutPoints, const Images &hidden, const Images &output);

} // namespace splash::diffusion
