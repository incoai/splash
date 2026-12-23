// The codecs of sound and the previews, which run on the CPU (diffusion/
// AudioDecoder.hpp, AudioEncoder.hpp, Preview.hpp), from synthetic checkpoints of
// narrow models, against fp64 references of their definitions.
//
// - sound: a transposed convolution scatters its input rows, and an
//   activation filters rows spread out by zeros; over enough rows that a
//   layer is computed in several tasks, in both channels;
// - a sound's latent: every stage of the encoder and the block after them
//   that makes the latent, of a sound that ends within a latent time;
// - previews: a picture's pixels in the file, at every size of the latent's and
//   where they are the means of those of a larger one; a video's frames, each
//   as long as its latent frame holds; and a file goes as the next one comes,
//   and the last with the previews;
// - inputs and tensors of other shapes are refused.
#include "DiffusionSounds.hpp"
#include "MediaReader.hpp"
#include "TestFiles.hpp"
#include "diffusion/AudioDecoder.hpp"
#include "diffusion/AudioEncoder.hpp"
#include "diffusion/LatentStatistics.hpp"
#include "diffusion/Preview.hpp"

#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <future>
#include <iostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace splash::diffusion;
using namespace splash::test;

void testSound() {
  const TemporaryDirectory directory("diffusion-sound");
  Model model = soundModel();
  const AudioDecoder decoder(model.write(directory.path()));
  constexpr int times = 3, samples = times * 800;
  std::normal_distribution<float> normal;
  std::vector<float> latent(32 * 2 * times);
  for (float &value : latent) value = normal(rng);
  std::vector<double> expected(2 * samples);
  uint32_t clipped = 0;
  for (int channel = 0; channel < 2; ++channel) {
    Image input{32, 1, times};
    for (int value = 0; value < 32; ++value)
      for (int time = 0; time < times; ++time) input.at(value, 0, time) = latent[(value * 2 + channel) * times + time];
    const Image sound = soundReference(model, input);
    for (int sample = 0; sample < samples; ++sample) {
      expected[2 * sample + channel] = std::clamp(sound.values[sample], -1.0, 1.0);
      clipped += std::abs(sound.values[sample]) > 1.0;
    }
  }
  require(clipped < uint32_t(samples) / 10, "the reference's sound is mostly clipped");
  requireClose(decoder.decode(latent), expected, 1e-5, "a sound");

  rejects([&] { (void)decoder.decode({latent.data(), 65}); }, "holds 64 values a time", "a latent was cut");
  model.add("decoder.resblocks.4.convs1.1.weight", {16, 8, 7}, 1.0);
  const TemporaryDirectory other("diffusion-sound-shape");
  rejects([&] { (void)AudioDecoder(model.write(other.path())); }, "decoder.resblocks.4.convs1.1.weight",
          "a convolution of another width was loaded");
}

void testSoundLatent() {
  const TemporaryDirectory directory("diffusion-sound-latent");
  Model model = soundEncoderModel();
  const AudioEncoder encoder(model.write(directory.path()));
  constexpr int times = 4, samples = (times - 1) * 800 + 123;
  std::normal_distribution<float> normal(0.0f, 0.3f);
  std::vector<float> sound(2 * samples);
  for (float &sample : sound) sample = normal(rng);
  std::vector<double> expected(32 * 2 * times);
  for (int channel = 0; channel < 2; ++channel) {
    Image input{1, 1, times * 800};
    for (int sample = 0; sample < samples; ++sample) input.at(0, 0, sample) = sound[2 * sample + channel];
    const Image latent = soundLatentReference(model, input);
    for (int value = 0; value < 32; ++value)
      for (int time = 0; time < times; ++time)
        expected[(value * 2 + channel) * times + time] = latent.at(value, 0, time);
  }
  requireClose(encoder.encode(sound), expected, 1e-5, "a sound's latent");

  rejects([&] { (void)encoder.encode({sound.data(), 65}); }, "holds 2 samples a time", "half a sample was encoded");
  model.add("encoder.block.3.block.1.block.1.weight", {64, 64, 5}, 1.0);
  const TemporaryDirectory other("diffusion-sound-latent-shape");
  rejects([&] { (void)AudioEncoder(model.write(other.path())); }, "encoder.block.3.block.1.block.1.weight",
          "a convolution of fewer taps was loaded");
}

// The previews' decoder in three stages, which begin at 1, 5 and 9.
Model previewModel() {
  Model model("F32");
  const auto convolution = [&](const std::string &name, uint64_t outputs, uint64_t inputs) {
    model.convolution(name, {outputs, inputs, 3, 3}, 4 * inputs);
  };
  const auto block = [&](const std::string &name, uint64_t outputs, uint64_t inputs) {
    convolution(name + ".conv.0", outputs, inputs);
    convolution(name + ".conv.2", outputs, outputs);
    convolution(name + ".conv.4", outputs, outputs);
  };
  convolution("1", 12, kLatentChannels);
  block("3", 12, 12);
  model.add("5.weight", {12, 12, 3, 3}, 0.15);
  block("6", 12, 12);
  block("7", 12, 12);
  model.add("9.weight", {12, 12, 3, 3}, 0.15);
  block("10", 8, 12);
  model.add("10.skip.weight", {8, 12, 1, 1}, 0.3);
  // Colors about a middle grey, few of them clipped.
  model.add("11.weight", {3, 8, 3, 3}, 0.008);
  model.add("11.bias", {3}, 0.05, 0.5);
  return model;
}

// The colors of a preview of one latent frame, whose first `enlargements`
// stages after the first enlarge it. A convolution past those gives the means of
// what it gives at the size it was made for, of an image whose edges go on.
Image previewReference(Model &model, const Image &latent, int enlargements) {
  const auto halved = [](const Image &x) {
    Image y{x.channels, x.height / 2, x.width / 2};
    for (int channel = 0; channel < x.channels; ++channel)
      for (int row = 0; row < x.height; ++row)
        for (int column = 0; column < x.width; ++column)
          y.at(channel, row / 2, column / 2) += x.at(channel, row, column) / 4.0;
    return y;
  };
  const auto rectified = [](Image x) {
    for (double &value : x.values) value = std::max(value, 0.0);
    return x;
  };
  int halvings = 0;
  const auto enlarged = [&](const Image &x) {
    if (enlargements-- > 0) return doubled(x);
    ++halvings;
    return x;
  };
  const auto convolution = [&](const std::string &name, Image x, bool biased = true) {
    const Tensor &weight = model[name + ".weight"];
    for (int i = 0; i < halvings; ++i) x = doubled(x);
    x = convolve(x, weight, biased ? &model[name + ".bias"] : nullptr, x.height, x.width, 1, 1,
                 int(weight.shape[3] / 2), [&](int channel, int row, int column) {
                   return halvings ? x.at(channel, std::clamp(row, 0, x.height - 1), std::clamp(column, 0, x.width - 1))
                                   : 0.0;
                 });
    for (int i = 0; i < halvings; ++i) x = halved(x);
    return x;
  };
  const auto block = [&](const std::string &name, const Image &x, bool narrows = false) {
    Image y = rectified(convolution(name + ".conv.0", x));
    y = convolution(name + ".conv.4", rectified(convolution(name + ".conv.2", y)));
    add(y, narrows ? convolution(name + ".skip", x, false) : x);
    return rectified(y);
  };
  Image x = latent;
  for (double &value : x.values) value = 3.0 * std::tanh(value / 3.0);
  x = block("3", rectified(convolution("1", x)));
  x = block("7", block("6", convolution("5", enlarged(x), false)));
  x = block("10", convolution("9", enlarged(x), false), true);
  return convolution("11", x);
}

// A picture file's RGB rows.
Picture readPicture(const std::filesystem::path &file) {
  const CGImageSourceRef source =
      CGImageSourceCreateWithURL((__bridge CFURLRef)[NSURL fileURLWithPath:@(file.c_str())], nullptr);
  require(source, "a preview is not there");
  const CGImageRef image = CGImageSourceCreateImageAtIndex(source, 0, nullptr);
  Picture picture{uint32_t(CGImageGetWidth(image)), uint32_t(CGImageGetHeight(image)), {}};
  const CFDataRef data = CGDataProviderCopyData(CGImageGetDataProvider(image));
  for (uint32_t row = 0; row < picture.height; ++row) {
    const uint8_t *from = CFDataGetBytePtr(data) + row * CGImageGetBytesPerRow(image);
    // ImageIO may add a byte to a pixel.
    for (uint32_t column = 0; column < picture.width; ++column, from += CGImageGetBitsPerPixel(image) / 8)
      picture.pixels.insert(picture.pixels.end(), from, from + 3);
  }
  CFRelease(data);
  CGImageRelease(image);
  CFRelease(source);
  return picture;
}

// The previews of a request, each waited for.
class Previews final {
public:
  Previews(const SafetensorsCheckpoint &checkpoint, const Request &request)
      : preview_(checkpoint, request, [this](const std::filesystem::path &file) { made_.set_value(file); }) {}
  std::filesystem::path next(const std::vector<float> &latent) {
    made_ = {};
    std::future<std::filesystem::path> file = made_.get_future();
    // Until the one before is out of the way.
    do preview_.update(latent);
    while (file.wait_for(std::chrono::milliseconds(20)) != std::future_status::ready);
    return file.get();
  }

private:
  std::promise<std::filesystem::path> made_;
  Preview preview_;
};

// How far a preview's values are from the reference's.
struct PreviewDistance final {
  double most = 0.0, mean = 0.0;
};
PreviewDistance previewDistance(std::span<const uint8_t> rgb, const Image &expected) {
  require(rgb.size() == expected.values.size(), "a preview has another size");
  PreviewDistance distance;
  for (size_t i = 0; i < rgb.size(); ++i) {
    const double value = expected.values[i % 3 * (rgb.size() / 3) + i / 3];
    const double difference = std::abs(rgb[i] - 255.0 * std::clamp(value, 0.0, 1.0));
    distance.most = std::max(distance.most, difference);
    distance.mean += difference / double(rgb.size());
  }
  return distance;
}

void testPreviews() {
  const TemporaryDirectory directory("diffusion-previews");
  Model model = previewModel();
  const SafetensorsCheckpoint checkpoint = model.write(directory.path());
  std::normal_distribution<float> normal;
  // A latent of random places, and each of its frames.
  const auto draw = [&](int frames, int height, int width) {
    std::vector<float> latent(size_t(kLatentChannels) * frames * height * width);
    std::vector<Image> images(frames, Image{int(kLatentChannels), height, width});
    const size_t plane = size_t(height) * width;
    for (size_t i = 0; i < latent.size(); ++i)
      images[i / plane % frames].values[i / plane / frames * plane + i % plane] = latent[i] = normal(rng);
    return std::pair(latent, images);
  };

  // Of sizes that 512 pixels let both stages, one or none enlarge.
  for (const auto &[width, enlargements] : {std::pair(34, 2), {200, 1}, {300, 0}}) {
    const Request request{.width = uint32_t(width) * 16, .height = 64, .output = "/fox.png"};
    const auto [latent, images] = draw(1, 4, width);
    Previews previews(checkpoint, request);
    const Picture picture = readPicture(previews.next(latent));
    const Image expected = previewReference(model, images[0], enlargements);
    require(int(picture.width) == expected.width && int(picture.height) == expected.height,
            "a preview of " + std::to_string(width) + " places has another size");
    // Half a value is lost to rounding.
    const double error = previewDistance(picture.pixels, expected).most;
    require(error < 0.51, "a preview differs by " + std::to_string(error));
  }

  // Seven latent frames, which hold 1, 4, 4, 4, 4, 1 and 4.
  const auto [latent, images] = draw(7, 8, 16);
  std::filesystem::path last;
  {
    Previews previews(checkpoint, {.width = 256, .height = 128, .frames = 22, .output = "/fox.mp4"});
    const std::filesystem::path first = previews.next(latent);
    require(splash::media::probe(first).frames == 22, "a preview does not last as long as the video");
    std::vector<uint64_t> every(22);
    std::ranges::generate(every, [i = 0]() mutable { return i++; });
    constexpr int kShown[] = {0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 6, 6, 6, 6};
    std::vector<Image> expected;
    for (const Image &image : images) expected.push_back(previewReference(model, image, 2));
    size_t index = 0;
    splash::media::decode(first, every, [&](const splash::media::Frame &frame) {
      const auto distance = [&](const Image &image) { return previewDistance(frame.rgb, image).mean; };
      const auto nearest = std::ranges::min_element(expected, {}, distance) - expected.begin();
      require(nearest == kShown[index],
              "frame " + std::to_string(index) + " of a preview is of latent frame " + std::to_string(nearest));
      ++index;
    });
    require(index == every.size(), "a preview lacks frames");
    last = previews.next(latent);
    require(std::filesystem::exists(last), "a preview went before the next one was there");
    last = previews.next(latent);
    require(!std::filesystem::exists(first), "a preview stayed after the next one was there");
  }
  require(!std::filesystem::exists(last.parent_path()), "the previews left something behind");
}

} // namespace

int main() {
  @autoreleasepool {
    try {
      testSound();
      testSoundLatent();
      testPreviews();
      std::cout << "diffusion_sound_test: PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "diffusion_sound_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}
