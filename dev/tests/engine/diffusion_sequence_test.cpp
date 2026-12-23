// The CPU maths around a denoiser's blocks. Of any (diffusion/Latent.hpp,
// LevelModulation.hpp, Noise.hpp, Rotary.hpp, Sampling.hpp): a latent's size,
// what a level makes of the blocks' modulation and the output layer, noise as
// torch draws it, rotary angles, and a latent's way from level to level; and the
// search for what the Neural Engine takes (diffusion/AneShare.hpp). Of
// MiniMax-H3's (diffusion/MiniMaxSequence.hpp): the rows of a request, their
// classes and places; a latent as rows; and what a step's time makes of
// modulation and output heads. Of Qwen-Image-2.1's (diffusion/
// QwenImageSequence.hpp) and of Z-Image's (diffusion/ZImageSequence.hpp): the rows
// of a request, a latent as rows, and what it knows of a level. Of Ideogram 4.6's
// (diffusion/IdeogramSequence.hpp): the places of a request's rows, and latents as
// them; and what an edit takes back from its picture (diffusion/Snapback.hpp).
// Golden values are torch's (noise), ComfyUI's (an edit) or computed in float64
// from the formulas.
#include "Bfloat16.hpp"
#include "TestChecks.hpp"
#include "diffusion/AneShare.hpp"
#include "diffusion/IdeogramSequence.hpp"
#include "diffusion/Latent.hpp"
#include "diffusion/LatentStatistics.hpp"
#include "diffusion/LevelModulation.hpp"
#include "diffusion/MiniMaxSequence.hpp"
#include "diffusion/Noise.hpp"
#include "diffusion/QwenImageSequence.hpp"
#include "diffusion/ReadPace.hpp"
#include "diffusion/Rotary.hpp"
#include "diffusion/Sampling.hpp"
#include "diffusion/Snapback.hpp"
#include "diffusion/ZImageSequence.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iostream>
#include <map>
#include <numeric>
#include <optional>
#include <queue>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace splash::diffusion;
using splash::test::require;
using Of = Stretch::Of;
using Kind = Stretch::Kind;

// What a row is of, and what its noise level is at the most.
struct RowClass final {
  Of of;
  Kind kind;
  float most;
  bool operator==(const RowClass &) const = default;
};
constexpr RowClass Visual{Of::Output, Kind::Visual, 1.0f}, Audio{Of::Output, Kind::Audio, 1.0f},
    GivenVisual{Of::Given, Kind::Visual, kMiniMaxGivenSigma}, GivenAudio{Of::Given, Kind::Audio, 0.0f};

// The class of each row of a sequence.
std::vector<RowClass> classesOf(const Sequence &sequence) {
  std::vector<RowClass> classes;
  for (const Stretch &stretch : sequence.stretches)
    classes.resize(classes.size() + stretch.rows, {stretch.of, stretch.kind, stretch.most});
  return classes;
}
// Requires stretches of so many rows each, one after another.
void requireStretches(const Sequence &sequence, const std::vector<std::pair<Of, uint32_t>> &expected,
                      const std::string &what) {
  require(std::ranges::equal(sequence.stretches, expected,
                             [](const Stretch &stretch, const auto &other) {
                               return stretch.of == other.first && stretch.rows == other.second;
                             }),
          what + " has other stretches");
}

// Values from -1 to 1 that a float holds exactly, other ones for each `salt`.
std::vector<float> made(size_t count, size_t salt) {
  std::vector<float> values(count);
  for (size_t i = 0; i < count; ++i) values[i] = static_cast<float>((i * 37 + salt) % 64) / 32.0f - 1.0f;
  return values;
}

void near(std::span<const float> values, std::span<const float> expected, float tolerance, const std::string &what) {
  require(values.size() == expected.size(), what + ": wrong size");
  for (size_t i = 0; i < values.size(); ++i)
    require(std::abs(values[i] - expected[i]) <= tolerance,
            what + ": value " + std::to_string(i) + " is " + std::to_string(values[i]) + ", not " +
                std::to_string(expected[i]));
}

void latentLengths() {
  static_assert(latentFrames(0) == 0 && latentFrames(1) == 1 && latentFrames(5) == 2 && latentFrames(22) == 7 &&
                latentFrames(124) == 37);
  static_assert(videoFrames(0) == 0 && videoFrames(1) == 1 && videoFrames(2) == 5 && videoFrames(5) == kStrideFrames);
  static_assert(framesHeld(0) == 1 && framesHeld(4) == 4 && framesHeld(5) == 1);
  static_assert(isVideoLength(5) && isVideoLength(124) && !isVideoLength(1) && !isVideoLength(17));
  for (uint32_t frames = kTailFrames; frames < 1000; frames += kStrideFrames)
    require(isVideoLength(frames) && videoFrames(latentFrames(frames)) == frames, "a video's latent holds other frames");
  static_assert(audioFrames(5) == 8 && audioFrames(22) == 37 && audioFrames(124) == 207);
  // 800 samples of each channel make a latent frame, and what is left another.
  const LatentSize video = latentSize({{.width = 96, .height = 64, .pixels = {}, .frames = 22}, made(2 * 801, 1)}),
                   sound = latentSize({{.frames = 0}, made(2 * 1600, 1)});
  require(video.frames == 7 && video.height == 4 && video.width == 6 && video.audio == 2 && sound.frames == 0 &&
              sound.audio == 2,
          "a reference's latent has another size");
}

// Rows of one class, at each time over the places of a frame: a picture's or a
// video's, or one channel's of a sound.
struct Rows final {
  RowClass rowClass;
  std::vector<double> times, heights, widths;
};

// `count` times from `first` on, a sound's.
std::vector<double> units(double first, uint32_t count) {
  std::vector<double> times(count);
  std::iota(times.begin(), times.end(), first);
  return times;
}

Given given(const LatentSize &size, std::optional<uint32_t> keyframe = {}) { return {{size, {}, {}}, keyframe}; }

// Checks the rows of a request whose text is four tokens, the second a
// picture's, whose start and end are around it: `parts` follow them, the
// output's frames last.
void checkRows(const std::string &what, const std::vector<Given> &givens, const LatentSize &output,
               std::vector<Rows> parts) {
  const MiniMaxSequence sequence(std::vector<uint32_t>{1, kPictureToken, 2, 3}, givens, output);
  const std::vector<RowClass> classes = classesOf(sequence);
  require(sequence.positions.size() == classes.size(), what + ": a row has no place");
  const std::vector<double> none{0.0};
  parts.insert(parts.begin(), {{{Of::Text, Kind::Visual, 1.0f}, {0, 1, 2}, none, none},
                               {{Of::Text, Kind::Text, 1.0f}, {3}, none, none}});
  size_t row = 0;
  for (const Rows &part : parts)
    for (const double time : part.times)
      for (const double height : part.heights)
        for (const double width : part.widths) {
          require(row < classes.size(), what + ": rows are missing");
          const Position &at = sequence.positions[row];
          require(classes[row] == part.rowClass && std::abs(at.time - time) < 1e-7 &&
                      std::abs(at.height - height) < 1e-7 && std::abs(at.width - width) < 1e-7,
                  what + ": row " + std::to_string(row) + " has another class or place");
          ++row;
        }
  require(row == classes.size(), what + ": there are more rows");
}

void rowsOfARequest() {
  // The places of frames of 4 x 6, 8 x 2 and 2 x 4 in patches of 2 x 2, and a
  // sound's.
  const std::vector<double> heights{2.93605471, 16.0}, widths{-3.59591794, 9.46802735, 22.5319726};
  const std::vector<double> tallHeights{-16.0, 0.0, 16.0, 32.0}, tallWidths{8.0};
  const std::vector<double> wideHeights{4.6862915}, wideWidths{-6.627417, 16.0};
  const std::vector<double> middle{0.0}, left{widths.front()}, right{widths.back()}, wideLeft{wideWidths.front()},
      wideRight{wideWidths.back()};

  const LatentSize picture{.frames = 1, .height = 4, .width = 6};
  checkRows("keyframes", {given(picture, 0), given(picture, 21)}, {.frames = 7, .height = 4, .width = 6, .audio = 37},
            {{GivenVisual, {4.0, 39.0}, heights, widths},
             {Audio, units(4.0, 37), middle, left},
             {Audio, units(4.0, 37), middle, right},
             {Visual, {4.0, 5.66666667, 12.3333333, 19.0, 25.6666667, 32.3333333, 34.0}, heights, widths}});
  checkRows("pictures to edit", {given({.frames = 1, .height = 8, .width = 2}), given(picture)}, picture,
            {{GivenVisual, {4.0}, tallHeights, tallWidths},
             {GivenVisual, {5.0}, heights, widths},
             {Visual, {6.0}, heights, widths}});
  // A picture takes one unit of time; a video with sound the longer of the
  // two, here its sound and further on its frames; one without sound its
  // frames; and a sound alone its own.
  checkRows("references",
            {given({.frames = 1, .height = 8, .width = 2}), given({.frames = 2, .height = 2, .width = 4, .audio = 9}),
             given({.frames = 7, .height = 2, .width = 4}), given({.audio = 3}),
             given({.frames = 2, .height = 2, .width = 4, .audio = 8}), given(picture, 4)},
            {.frames = 2, .height = 4, .width = 6, .audio = 8},
            {{GivenVisual, {4.0}, tallHeights, tallWidths},
             {GivenAudio, units(5.0, 9), middle, wideLeft},
             {GivenAudio, units(5.0, 9), middle, wideRight},
             {GivenVisual, {5.0, 6.66666667}, wideHeights, wideWidths},
             {GivenVisual,
              {14.0, 15.6666667, 22.3333333, 29.0, 35.6666667, 42.3333333, 44.0},
              wideHeights,
              wideWidths},
             {GivenAudio, units(50.6666667, 3), middle, left},
             {GivenAudio, units(50.6666667, 3), middle, right},
             {GivenAudio, units(53.6666667, 8), middle, wideLeft},
             {GivenAudio, units(53.6666667, 8), middle, wideRight},
             {GivenVisual, {53.6666667, 55.3333333}, wideHeights, wideWidths},
             {GivenVisual, {68.6666667}, heights, widths},
             {Audio, units(62.0, 8), middle, left},
             {Audio, units(62.0, 8), middle, right},
             {Visual, {62.0, 63.6666667}, heights, widths}});
}

// How many of a video's first steps attend all of it, which lay it out.
void sparseSteps() {
  for (const auto &[steps, dense] : {std::pair<size_t, size_t>{1, 1}, {2, 1}, {4, 1}, {5, 1}, {6, 2}, {8, 2}, {20, 4}})
    for (size_t step = 0; step < steps; ++step)
      require(SparseAttention::densityAt(step, steps) == (step < dense ? 1.0f : SparseAttention::kDensity),
              "step " + std::to_string(step) + " of " + std::to_string(steps) + " attends otherwise");
}

// How many of 32 blocks stay in memory after `steps` that run them as BlockStack does:
// two are in memory or on their way from the drive, which takes `read` for each, one
// after the other, but `stop` more for the first. The GPU takes `work` for a block, or
// five times as much for every fourth one if `uneven`.
uint32_t blocksThatStay(double work, double read, uint32_t steps, bool uneven = false, double stop = 0) {
  constexpr uint32_t kBlocks = 32;
  struct Read final {
    double begun, done;
  };
  ReadPace pace;
  std::array<bool, kBlocks> stays{};
  std::map<uint32_t, Read> reads;  // by the run of a block, of all steps
  uint32_t next = 0;
  double drive = stop, submitted = 0, needed = 0;  // when the drive and the GPU are free
  const auto readNext = [&](double now) {
    if (std::ranges::all_of(stays, std::identity{})) return;
    while (stays[next % kBlocks]) ++next;
    drive = std::max(drive, now) + read;
    reads.emplace(next++, Read{now, drive});
  };
  readNext(0);
  readNext(0);
  for (uint32_t at = 0; at < steps * kBlocks; ++at) {
    double ready = needed;
    if (const auto of = reads.find(at); of != reads.end()) {
      ready = std::max(needed, of->second.done);
      if (at) pace.read(of->second.begun, of->second.done, needed);
    }
    if (at) pace.passed(ready - submitted);
    if (at && reads.erase(at - 1)) {
      if (pace.falls()) {
        stays[(at - 1) % kBlocks] = true;
        pace.relieve();
      }
      readNext(ready);
    }
    submitted = ready;
    needed = ready + (uneven && at % 4 == 0 ? 5 * work : work);
  }
  return static_cast<uint32_t>(std::ranges::count(stays, true));
}

void readPace() {
  // None for a drive that takes less than half of the time, also where blocks differ
  // and where it stopped once.
  require(!blocksThatStay(50, 24, 60) && !blocksThatStay(50, 15, 60, true) && !blocksThatStay(50, 15, 60, false, 2000),
          "blocks stay for a drive that has time");
  // For one that only just keeps up a part, before the GPU waits, and more the slower it
  // is, up to all. So many are there after a few steps, and no more come with others.
  for (const auto &[read, least, most] : {std::tuple{45.0, 8u, 16u}, {60.0, 16u, 22u}, {100.0, 22u, 28u}, {200.0, 28u, 32u}}) {
    const uint32_t few = blocksThatStay(50, read, 4), many = blocksThatStay(50, read, 60);
    require(few >= least && many <= most, std::to_string(few) + " and then " + std::to_string(many) +
                                              " blocks stay for a drive that takes " + std::to_string(read) + " of 50");
  }
}

void rotaryAngles() {
  near(axisFrequencies(8, 256.0), std::array{1.0f, 0.25f, 0.0625f, 0.015625f}, 0.0f, "an axis's frequencies");
  const std::vector<Position> positions{{}, {2.5, 0.25, 31.0}};
  const std::vector<float> times{1.0f, 0.125f}, heights{1.0f}, widths{1.0f, 0.125f, 0.0f};
  std::vector<float> angles(2 * 12);
  writeRotary(positions, {times, heights, widths}, angles);
  near(angles,
       std::array{1.0f,         1.0f,        1.0f,        1.0f,         1.0f,         1.0f,
                  0.0f,         0.0f,        0.0f,        0.0f,         0.0f,         0.0f,
                  -0.80114362f, 0.95156795f, 0.96891242f, 0.91474236f,  -0.74289783f, 1.0f,
                  0.59847214f,  0.30743852f, 0.24740396f, -0.40403765f, -0.66940483f, 0.0f},
       1e-6f, "rotary angles");
}

// The axes take turns over the first 60 frequencies.
void interleavedRotaryAngles() {
  std::vector<float> frequencies(64, 0.5f), angles(128);
  writeInterleavedRotary(std::vector<Position>{{1.0, 2.0, 4.0}}, frequencies, angles);
  std::vector<float> expected(128);
  for (uint32_t i = 0; i < 64; ++i) {
    const double angle = i < 60 ? std::array{0.5, 1.0, 2.0}[i % 3] : 0.5;
    expected[i] = static_cast<float>(std::cos(angle));
    expected[64 + i] = static_cast<float>(std::sin(angle));
  }
  near(angles, expected, 1e-6f, "interleaved rotary angles");
}

void noiseIsTorchs() {
  constexpr std::array first{1.92691505f,   1.48728418f,   0.900717199f,   -2.10552144f,
                             0.678418458f,  -1.23454499f,  -0.0430674814f, -1.60466695f,
                             -0.752136171f, 1.64872289f,   -0.392478645f,  -1.40360677f,
                             -0.727881253f, -0.559429884f, -0.768838942f,  0.76244539f};
  constexpr std::array third{-1.38467419f, -0.871236145f, -0.223365933f, 1.71736109f,
                             0.318879724f, -0.424518973f, 0.305720329f,  -0.774592519f,
                             -1.55757225f, 0.995636106f,  -0.879785836f, -0.601142943f,
                             -1.27415144f, 2.12278509f,   -1.23465335f,  -0.487913877f};
  // torch seeds with the low 32 bits.
  for (const uint64_t seed : {uint64_t{42}, (uint64_t{1} << 32) + 42}) {
    Noise noise(seed);
    std::vector<float> values(16), next(32);
    noise.draw(values);
    noise.draw(next);
    near(values, first, 1e-6f, "a seed's first noise");
    near(std::span(next).subspan(16), third, 1e-6f, "the noise after it");
  }
}

void latentAsRows() {
  const LatentSize size{.frames = 2, .height = 4, .width = 6, .audio = 5};
  const Latent latent{size, made(24 * 2 * 4 * 6, 1), made(32 * 2 * 5, 2)};
  const MiniMaxRows rows = miniMaxRows(latent);
  require(rows.video.size() == size_t{MiniMaxSequence::videoRows(size)} * kMiniMaxVideoRowValues &&
              rows.audio.size() == size_t{MiniMaxSequence::audioRows(size)} * kSoundValues,
          "a latent's rows do not hold its values");
  for (size_t channel = 0; channel < 24; ++channel)
    for (size_t frame = 0; frame < 2; ++frame)
      for (size_t y = 0; y < 4; ++y)
        for (size_t x = 0; x < 6; ++x)
          require(rows.video[((frame * 2 + y / 2) * 3 + x / 2) * 96 + channel * 4 + y % 2 * 2 + x % 2] ==
                      latent.video[((channel * 2 + frame) * 4 + y) * 6 + x],
                  "a video's value is not in its patch's row");
  for (size_t value = 0; value < 32; ++value)
    for (size_t frame = 0; frame < 2 * 5; ++frame)
      require(rows.audio[frame * 32 + value] == latent.audio[value * 10 + frame],
              "a sound's value is not in its frame's row");
  const Latent again = miniMaxLatent(rows, size);
  require(again.video == latent.video && again.audio == latent.audio, "rows do not make their latent");
}

void aLatentsNoiseIsItsStreams() {
  Noise drawn(7), stream(7);
  const Latent noise = drawLatent(drawn, {.frames = 2, .height = 4, .width = 6, .audio = 5}, 24);
  std::vector<float> video(24 * 2 * 4 * 6), audio(32 * 2 * 5);
  stream.draw(video);
  stream.draw(audio);
  require(noise.video == video && noise.audio == audio,
          "a latent's noise is not the stream's, the video's and then the sound's");

  // Of channels that are 2 x 2 places of 16 others': the noise of these.
  Noise places(7), theirs(7);
  const std::vector<float> patched = drawLatent(places, {.frames = 1, .height = 2, .width = 3}, 64, 2).video;
  std::vector<float> drawnPlaces(16 * 4 * 6);
  theirs.draw(drawnPlaces);
  for (size_t channel = 0; channel < 16; ++channel)
    for (size_t y = 0; y < 4; ++y)
      for (size_t x = 0; x < 6; ++x)
        require(patched[((channel * 4 + y % 2 * 2 + x % 2) * 2 + y / 2) * 3 + x / 2] ==
                    drawnPlaces[(channel * 4 + y) * 6 + x],
                "noise is not where other tools draw it");
}

// (1 - sigma) of `finished` and sigma of `noise`.
std::vector<float> atLevel(std::span<const float> finished, std::span<const float> noise, float sigma) {
  std::vector<float> values(finished.size());
  for (size_t i = 0; i < values.size(); ++i) values[i] = (1.0f - sigma) * finished[i] + sigma * noise[i];
  return values;
}

void whatIsGivenKeepsALittleNoise() {
  const LatentSize size{.frames = 2, .height = 4, .width = 6, .audio = 5};
  const Given video{{size, made(24 * 2 * 4 * 6, 3), made(32 * 2 * 5, 4)}, {}};
  std::vector<float> noise(video.latent.video.size());
  Noise(11).draw(noise);
  const MiniMaxRows rows = miniMaxGivenRows(video, 11), finished = miniMaxRows(video.latent);
  near(rows.video, atLevel(finished.video, noise, 0.001f), 1e-6f, "a given video's rows");
  require(rows.audio == finished.audio, "a given sound's rows are not its latent's");
}

void stepsReachTheirLevels() {
  const Step step{.sigma = 0.9f, .next = 0.6f, .audioSigma = 0.7f, .audioNext = 0.25f};
  const Latent finished{{}, made(192, 4), made(64, 5)}, noise{{}, made(192, 6), made(64, 7)},
      fresh{{}, made(192, 8), made(64, 9)};
  const Latent start{{}, atLevel(finished.video, noise.video, 0.9f), atLevel(finished.audio, noise.audio, 0.7f)};
  Latent velocity = finished;
  for (size_t i = 0; i < 192; ++i) velocity.video[i] -= noise.video[i];
  for (size_t i = 0; i < 64; ++i) velocity.audio[i] -= noise.audio[i];

  Latent latent = start;
  advance(latent, velocity, step);
  near(latent.video, atLevel(finished.video, noise.video, 0.6f), 1e-6f, "a video's step");
  near(latent.audio, atLevel(finished.audio, noise.audio, 0.25f), 1e-6f, "a sound's step");
  latent = start;
  renoise(latent, velocity, step, fresh);
  near(latent.video, atLevel(finished.video, fresh.video, 0.6f), 1e-6f, "a video's step to new noise");
  near(latent.audio, atLevel(finished.audio, fresh.audio, 0.25f), 1e-6f, "a sound's step to new noise");
}

// Text is at the video's level, also where its kind is another; what is given at
// its own at the most, and the output's rows at theirs, where a mask gives them any.
void classesOfAStep() {
  const std::vector<Stretch> stretches{{.of = Of::Text, .rows = 2, .kind = Kind::Text},
                                       {.of = Of::Text, .rows = 1, .kind = Kind::Audio},
                                       {.of = Of::Given, .rows = 1, .kind = Kind::Audio, .most = 0.0f},
                                       {.of = Of::Given, .rows = 2, .kind = Kind::Visual, .most = 0.25f},
                                       {.of = Of::Output, .rows = 2, .kind = Kind::Audio},
                                       {.of = Of::Output, .rows = 3, .kind = Kind::Visual}};
  const auto check = [&](const Step &step, const std::vector<MiniMaxClass> &expected,
                         const std::vector<uint16_t> &expectedRows, const std::string &what) {
    std::vector<uint16_t> rows(expectedRows.size());
    require(miniMaxClasses(stretches, step, rows) == expected && rows == expectedRows, what + " have other classes");
  };
  const MiniMaxClass text{Kind::Text, 0.5f}, tagged{Kind::Audio, 0.5f}, sound{Kind::Audio, 0.0f};
  Step step{.sigma = 0.5f, .audioSigma = 0.375f};
  check(step, {text, tagged, sound, {Kind::Visual, 0.25f}, {Kind::Audio, 0.375f}, {Kind::Visual, 0.5f}},
        {0, 0, 1, 2, 3, 3, 4, 4, 5, 5, 5}, "a step's rows");
  step.levels = {0.0f, 0.375f, 0.5f, 0.25f, 0.5f};
  check(step, {text, tagged, sound, {Kind::Visual, 0.25f}, {Kind::Audio, 0.375f}, {Kind::Visual, 0.5f}},
        {0, 0, 1, 2, 3, 3, 2, 4, 5, 3, 5}, "a masked step's rows");
  // Below what is given has at the most, all of a kind are at one level.
  check({.sigma = 0.125f, .audioSigma = 0.0f},
        {{Kind::Text, 0.125f}, {Kind::Audio, 0.125f}, sound, {Kind::Visual, 0.125f}},
        {0, 0, 1, 2, 3, 3, 2, 2, 3, 3, 3}, "the last step's rows");
}

// A curve of 5 points: the levels below fall between two of them, the time of
// a given picture in the last interval, and a given sound's is its end.
void modulationOfEachClass() {
  const std::vector<float> curve = made(5 * 8, 5), weight = made(3 * 6 * 2 * 8, 1), bias = made(3 * 6 * 2, 2);
  const std::array classes{MiniMaxClass{Kind::Visual, 0.7f}, MiniMaxClass{Kind::Text, 0.7f},
                           MiniMaxClass{Kind::Audio, 0.45f}, MiniMaxClass{Kind::Visual, kMiniMaxGivenSigma},
                           MiniMaxClass{Kind::Audio, 0.0f}};
  std::vector<uint16_t> table(classes.size() * 6 * 2);
  for (size_t i = 0; i < classes.size(); ++i)
    writeMiniMaxModulation({weight, bias}, curve, classes[i], std::span(table).subspan(i * 6 * 2, 6 * 2));
  std::vector<float> values(table.size());
  std::transform(table.begin(), table.end(), values.begin(), splash::widenBfloat16);
  // Within half a unit of bf16's last place below 4.
  near(values,
       std::array{-1.74765625f, 0.60234375f,  -1.14765625f, 1.02734375f,  -0.64765625f, -0.13515625f,  // visual
                  1.72734375f,  -1.46015625f, -0.49765625f, -0.14765625f, 0.10234375f,  0.27734375f,
                  0.60234375f,  -0.88515625f, 0.97734375f,  -0.21015625f, -1.24765625f, 1.10234375f,   // text
                  -0.64765625f, -0.47265625f, -0.14765625f, -1.63515625f, 2.22734375f,  -0.96015625f,
                  0.87109375f,  -0.77890625f, 0.87109375f,  -0.55390625f, -0.32890625f, 1.18359375f,   // audio
                  -1.35390625f, 2.55859375f,  0.12109375f,  -1.52890625f, 2.12109375f,  -1.30390625f,
                  -2.21178125f, 2.51421875f,  -1.22378125f, 0.15921875f,  0.27021875f,  -0.40528125f,  // given picture
                  0.64921875f,  -1.53628125f, -0.96178125f, 1.76421875f,  0.02621875f,  -0.59078125f,
                  -0.47265625f, 2.27734375f,  -1.47265625f, -0.09765625f, 0.02734375f,  -0.66015625f,  // given sound
                  0.40234375f,  0.21484375f,  -1.22265625f, 1.52734375f,  -0.22265625f, -0.84765625f},
       0.0079f, "a block's modulation");

  // The time of a finished latent, 1, is the curve's last point, and so are those
  // beyond it; a level above 1 is at its first.
  const auto constant = [&](size_t point) {
    std::vector<float> same;
    for (size_t i = 0; i < 5; ++i) same.insert(same.end(), &curve[point * 8], &curve[point * 8] + 8);
    return same;
  };
  const auto at = [&](const std::vector<float> &along, float sigma) {
    std::vector<uint16_t> written(6 * 2);
    writeMiniMaxModulation({weight, bias}, along, {Kind::Text, sigma}, written);
    return written;
  };
  require(at(curve, 0.0f) == at(constant(4), 0.5f) && at(curve, -0.5f) == at(curve, 0.0f) &&
              at(curve, 1.5f) == at(constant(0), 0.5f),
          "a time at the curve's end or beyond is not at its last point");
}

void outputHeadsAsOneMap() {
  const std::vector<float> curve = made(5 * 8, 5), timeWeight = made(6 * 8, 3), timeBias = made(6, 4);
  const std::vector<float> weight = made(2 * 2 * 3, 6), bias = made(2 * 2, 7);
  std::vector<float> norm = made(3, 9);
  for (float &value : norm) value += 2.0f;
  const AffineMap map =
      miniMaxOutputMap({norm, {timeWeight, timeBias}, {weight, bias}}, curve, 0.7f, std::array{1.0f, 0.25f});
  std::vector<float> outputs(3 * 2);
  map.apply(std::array{0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, -2.0f, 1.0f}.data(), 3, outputs.data());
  near(outputs, std::array{0.974676514f, -1.44882812f, -1.09374771f, 0.0197530746f, -0.550947952f, -0.0870103836f},
       1e-6f, "the output heads");
}

// Two pictures, of 2 x 4 places and of 6 x 2, between text.
void rowsOfAPromptWithPictures() {
  constexpr uint32_t picture = kPictureToken;
  const std::vector<uint32_t> tokens{1, 2, picture, picture, 3, picture, picture, picture, 4};
  const std::vector<LatentSize> pictures{{.frames = 1, .height = 2, .width = 4},
                                         {.frames = 1, .height = 6, .width = 2}};
  const LatentSize output{.frames = 1, .height = 2, .width = 6};
  const QwenImageSequence sequence(tokens, pictures, output);

  // Text goes on after a picture's longer side, and the output's rows are last.
  std::vector<Position> positions{{0, 0, 0}, {1, 1, 1}};
  std::vector<uint32_t> ends{1, 2};
  const auto addPicture = [&](double time, int height, int width) {
    for (int y = -height / 2; y < height / 2; ++y)
      for (int x = -width / 2; x < width / 2; ++x) positions.push_back({time, double(y), double(x)});
  };
  addPicture(2, 2, 4);
  ends.resize(10, 10);
  positions.push_back({6, 6, 6});
  ends.push_back(11);
  addPicture(7, 6, 2);
  ends.resize(23, 23);
  positions.push_back({13, 13, 13});
  ends.push_back(24);
  addPicture(14, 2, 6);
  requireStretches(sequence, {{Of::Text, 2}, {Of::Given, 8}, {Of::Text, 1}, {Of::Given, 12}, {Of::Text, 1},
                              {Of::Output, 12}},
                   "a prompt with pictures");
  const auto prompt = std::span(sequence.stretches).first(5);
  require(std::ranges::all_of(prompt, [](const Stretch &stretch) { return stretch.most == 0.0f; }) &&
              sequence.stretches.back().most == 1.0f,
          "a prompt is not free of noise, or the output is");
  require(qwenImageEnds(prompt) == ends, "a prompt's rows attend others");
  require(std::ranges::equal(sequence.positions, positions,
                             [](const Position &a, const Position &b) {
                               return a.time == b.time && a.height == b.height && a.width == b.width;
                             }),
          "a prompt with pictures has other places");
  const std::span all(pictures);
  splash::test::rejects([&] { QwenImageSequence(tokens, all.first(1), output); }, "tokens for a picture",
                        "tokens of more pictures were taken");
  splash::test::rejects([&] { QwenImageSequence(tokens, std::vector{pictures[1], pictures[0]}, output); },
                        "tokens for a picture", "a picture was taken for tokens it does not fill");
  splash::test::rejects([&] { QwenImageSequence(std::span(tokens).first(5), all, output); }, "no tokens for a picture",
                        "a picture without tokens was taken");
}

void pictureLatentAsRows() {
  const std::vector<float> latent = made(64 * 2 * 3, 1), rows = placesOf(latent, kRgbaLatentChannels);
  for (size_t place = 0; place < 6; ++place)
    for (size_t channel = 0; channel < 64; ++channel)
      require(rows[place * 64 + channel] == latent[channel * 6 + place], "a picture's value is not in its place's row");
  require(channelsOf(rows, kRgbaLatentChannels) == latent, "a picture's rows do not make its latent");
}

// The text's tokens, two references and the output.
void placesOfIdeogramsRows() {
  const std::vector<LatentSize> references{{.frames = 1, .height = 4, .width = 6},
                                           {.frames = 1, .height = 2, .width = 2}};
  const IdeogramSequence sequence(3, references, {.frames = 1, .height = 2, .width = 3});
  const std::vector<std::array<double, 3>> expected{
      {0, 0, 0}, {1, 1, 1}, {2, 2, 2},
      {3, 3, 3}, {3, 3, 4}, {3, 3, 5}, {3, 4, 3}, {3, 4, 4}, {3, 4, 5},
      {7, 7, 7},
      {65536, 65536, 65536}, {65536, 65536, 65537}, {65536, 65536, 65538},
      {65536, 65537, 65536}, {65536, 65537, 65537}, {65536, 65537, 65538}};
  require(sequence.positions.size() == expected.size(), "Ideogram has another number of rows");
  requireStretches(sequence, {{Of::Text, 3}, {Of::Given, 6}, {Of::Given, 1}, {Of::Output, 6}}, "Ideogram");
  for (size_t row = 0; row < expected.size(); ++row) {
    const Position &at = sequence.positions[row];
    require(std::array{at.time, at.height, at.width} == expected[row],
            "Ideogram's row " + std::to_string(row) + " has another place");
  }
  require(IdeogramSequence::referenceRows(references[0]) == 6, "a reference has another number of rows");
  const auto refuses = [](uint32_t tokens, const LatentSize &reference, const std::string &why) {
    splash::test::rejects([&] { (void)IdeogramSequence(tokens, std::vector{reference}, {1, 2, 2}); }, why,
                          "a request that Ideogram has no places for was taken");
  };
  refuses(3, {.frames = 1, .height = 3, .width = 4}, "multiples of 32 pixels");
  refuses(65'530, {.frames = 1, .height = 20, .width = 4}, "reach the output's places");
}

void ideogramsLatentsAsRows() {
  const LatentSize size{.frames = 1, .height = 2, .width = 4};
  const std::vector<float> latent = made(128 * 8, 3), rows = placesOf(latent, kFlux2LatentChannels),
                           squares = ideogramReferenceRows(latent, size);
  for (size_t place = 0; place < 8; ++place)
    for (size_t channel = 0; channel < 128; ++channel) {
      const float value = latent[channel * 8 + place];
      require(rows[place * 128 + channel] == value, "Ideogram's value is not in its place's row");
      const size_t row = place / 4, column = place % 4;
      require(squares[(column / 2 * 4 + row * 2 + column % 2) * 128 + channel] == value,
              "a reference's value is not in its square's row");
    }
  require(channelsOf(rows, kFlux2LatentChannels) == latent, "Ideogram's rows do not make their latent");
  std::vector<float> normalized = latent;
  toIdeogramStatistics(normalized);
  near(std::span(normalized).subspan(5 * 8, 1),
       std::array{latent[5 * 8] * kIdeogramLatentScales[5] + kIdeogramLatentShifts[5]}, 1e-6f, "a normalized value");
  fromIdeogramStatistics(normalized);
  near(normalized, latent, 1e-6f, "a latent normalized and back");
}

// An edit made at whole 32s of its picture's sides, a little brighter all over,
// that changed a square.
void anEditTakesBackWhatItDidNotChange() {
  constexpr uint32_t width = 200, height = 150, madeWidth = 192, madeHeight = 128;
  Picture given{.width = width, .height = height, .pixels = {}};
  const auto pixel = [](uint32_t x, uint32_t y, uint32_t color) {
    return static_cast<uint8_t>((x * 3 + y * (2 + color) + 40 * color) % 200 + 20);
  };
  for (uint32_t i = 0; i < width * height * 3; ++i)
    given.pixels.push_back(pixel(i / 3 % width, i / 3 / width, i % 3));
  std::vector<uint8_t> edit;
  for (uint32_t y = 0; y < madeHeight; ++y)
    for (uint32_t x = 0; x < madeWidth; ++x)
      for (uint32_t color = 0; color < 3; ++color) {
        const bool changed = x >= 20 && x < 40 && y >= 30 && y < 60;
        const auto fromX = std::min(static_cast<uint32_t>((x + 0.5) * width / madeWidth), width - 1),
                   fromY = std::min(static_cast<uint32_t>((y + 0.5) * height / madeHeight), height - 1);
        edit.push_back(changed ? std::array<uint8_t, 3>{200, 30, 90}[color] : pixel(fromX, fromY, color) + 4);
      }
  const std::vector<uint8_t> result = snapBack(edit, madeWidth, madeHeight, given);
  require(result.size() == given.pixels.size(), "an edit has another size than its picture");
  struct Golden final {
    uint32_t x, y;
    std::array<int, 3> color;
  };
  for (const auto &[x, y, color] : {Golden{30, 50, {196, 22, 86}}, {20, 35, {156, 12, 98}}, {45, 50, {55, 144, 33}},
                                    {60, 50, {98, 187, 77}}, {80, 50, {159, 48, 138}}, {95, 60, {25, 125, 25}},
                                    {31, 100, {113, 53, 193}}, {110, 50, {50, 140, 30}}, {199, 149, {115, 104, 93}}})
    for (uint32_t i = 0; i < 3; ++i)
      require(std::abs(int{result[(y * width + x) * 3 + i]} - color[i]) <= 1,
              "an edit's pixel " + std::to_string(x) + ", " + std::to_string(y) + " is another");
  size_t kept = 0;
  for (size_t i = 0; i < result.size(); i += 3) kept += std::equal(&result[i], &result[i] + 3, &given.pixels[i]);
  require(std::abs(double(kept) / (width * height) - 0.707) < 0.01, "an edit keeps more or less of its picture");

  // What changed nothing gives back the picture itself.
  Picture plain{.width = 64, .height = 40, .pixels = std::vector<uint8_t>(64 * 40 * 3, 90)};
  require(snapBack(std::vector<uint8_t>(64 * 32 * 3, 95), 64, 32, plain) == plain.pixels,
          "an edit that changed nothing is not its picture");
  splash::test::rejects([&] { (void)snapBack(edit, 64, 32, plain); }, "are RGB", "an edit of another size was taken");

  // Of a size alone it keeps its own.
  const auto broughtTo = [&](uint32_t toWidth, uint32_t toHeight) {
    return snapBack(edit, madeWidth, madeHeight, {.width = toWidth, .height = toHeight, .pixels = {}, .frames = 0});
  };
  require(broughtTo(madeWidth, madeHeight) == edit, "an edit of its own size is another");
  const std::vector<uint8_t> brought = broughtTo(width, height);
  require(brought.size() == given.pixels.size(), "an edit has another size than was asked for");
  const size_t changed = (size_t{50} * width + 30) * 3;
  require(std::abs(int{brought[changed]} - 200) <= 1 && std::abs(int{brought[changed + 1]} - 30) <= 1 &&
              std::abs(int{brought[changed + 2]} - 90) <= 1,
          "an edit that is only resized has other colors");
}

// A level of the released steps whose time the release rounds, 0.978453 to
// 0.98046875.
void whatALevelMakes() {
  const auto map = [](size_t outputs, size_t inputs, size_t salt) {
    return AffineMap{made(outputs * inputs, salt), std::vector<float>(outputs)};
  };
  const std::vector<float> time = qwenImageTime(map(3, 256, 1), map(3, 3, 2), 0.978453f);
  std::vector<uint16_t> table(6 * 3, 0xffff);
  writeLevelModulation(map(4 * 3, 3, 3), time, table);
  std::vector<float> modulation(table.size());
  std::ranges::transform(table, modulation.begin(), splash::widenBfloat16);
  // Shifts of 0, scales and gates of each half, within half a unit of
  // bf16's last place below 4.
  near(modulation,
       std::array{0.0f, 0.0f, 0.0f, 0.83189015f, -0.92704243f, -1.84169990f,
                  0.91065262f, 0.31569252f, -0.81517235f, 0.0f, 0.0f, 0.0f,
                  -2.05691343f, 1.31612058f, 0.11164202f, -0.87580485f, 0.96511088f, 0.80082460f},
       0.0079f, "a level's modulation");
  near(levelOutputMap(map(2, 3, 5), map(3, 3, 4), time).weights,
       std::array{-1.59105392f, 0.03961280f, 0.41857003f, 1.17855846f, -0.02772896f, -0.73865299f}, 1e-4f,
       "a level's output layer");

  Levels<float> levels([](std::span<const float> sigmas) { return std::vector(sigmas.begin(), sigmas.end()); });
  Step step{.sigma = 0.75f};
  require(levels.at(step) == 0.75f, "a step has another level than its own");
  step.levels = {0.75f, 0.5f};
  splash::test::rejects([&] { (void)levels.at(step); }, "one noise level", "a level for each row was left out");

  // Those of a ControlNet, which may come in the middle of a run, are made at once too.
  std::vector<std::vector<float>> made;
  const auto make = [&](std::span<const float> sigmas) {
    made.emplace_back(sigmas.begin(), sigmas.end());
    return made.back();
  };
  Levels<float> own(make), net(make);
  own.expect(std::array{1.0f, 0.5f, 0.75f, 0.5f});
  for (const float sigma : {0.75f, 0.5f}) {
    require(own.at(sigma) == sigma, "a level is another one");
    net.expect(own.sigmas());
    require(net.at(sigma) == sigma, "a level is another one");
  }
  const std::vector<float> all{0.5f, 0.75f, 1.0f};
  require(own.sigmas() == all && made == std::vector{all, all}, "levels are made one by one, or again");
  own.expect(std::array{0.5f, 0.25f});
  net.expect(own.sigmas());
  require(made.size() == 4 && made.back() == std::vector{0.25f}, "a level that is still expected was made again");
}

// A prompt of 33 tokens and an output of 2 x 3 places, each filled up to 32 rows
// or a multiple.
void rowsOfZImage() {
  const ZImageSequence sequence(33, {.frames = 1, .height = 2, .width = 3});
  std::vector<Position> positions;
  for (int row = 1; row <= 64; ++row) positions.push_back({double(row), 0, 0});
  for (int y = 0; y < 2; ++y)
    for (int x = 0; x < 3; ++x) positions.push_back({65, double(y), double(x)});
  positions.resize(96);
  requireStretches(sequence, {{Of::Text, 33}, {Of::Filler, 31}, {Of::Output, 6}, {Of::Filler, 26}}, "Z-Image");
  require(sequence.before(Of::Output) == 64 && sequence.rows(Of::Filler) == 57 &&
              std::ranges::equal(sequence.positions, positions,
                                 [](const Position &a, const Position &b) {
                                   return a.time == b.time && a.height == b.height && a.width == b.width;
                                 }),
          "Z-Image's rows have other places");
  requireStretches(ZImageSequence(32, {.frames = 1, .height = 4, .width = 8}), {{Of::Text, 32}, {Of::Output, 32}},
                   "Z-Image, whose rows need none to fill them up,");

  const std::vector<float> latent = made(kFlux1LatentChannels * 6, 1), rows = zImageRows(latent);
  for (size_t row = 0; row < 6; ++row)
    for (size_t place = 0; place < 4; ++place)
      for (size_t channel = 0; channel < 16; ++channel)
        require(rows[(row * 4 + place) * 16 + channel] == latent[(channel * 4 + place) * 6 + row],
                "a value of Z-Image's latent is not in its place's row");
  require(zImageLatent(rows) == latent, "Z-Image's rows do not make their latent");
}

// Of a level whose time is 250, by layers that add up one wave each and pass it on.
void whatZImageKnowsOfALevel() {
  AffineMap first{std::vector<float>(3 * kZImageWaves), std::vector<float>(3)};
  first.weights[0] = first.weights[kZImageWaves + 1] = first.weights[2 * kZImageWaves + 129] = 1.0f;
  const AffineMap second{{1, 0, 0, 0, 1, 0, 0, 0, 1}, {0, 0, 0.5f}};
  const double turn = 250.0 * std::pow(1e4, -1.0 / 128.0);
  const auto silu = [](double value) { return static_cast<float>(value / (1.0 + std::exp(-value))); };
  near(zImageTime(first, second, 0.75f),
       std::array{silu(std::cos(250.0)), silu(std::cos(turn)), silu(std::sin(turn)) + 0.5f}, 1e-6f,
       "what Z-Image knows of a level");
}

// Runs `blocks` blocks as a denoiser does, each encoded before the time of the
// one ahead of it is known, and returns the seconds of them all.
double search(ShareSearch &search, uint32_t blocks, const std::function<double(const AneShare &)> &seconds) {
  std::queue<AneShare> encoded;
  double total = 0.0;
  const auto finish = [&] {
    const double took = seconds(encoded.front());
    search.took(encoded.front(), took);
    encoded.pop();
    total += took;
  };
  for (uint32_t block = 0; block < blocks; ++block) {
    encoded.push(search.next());
    if (block) finish();
  }
  finish();
  return total;
}

// The best share is found from everywhere: by 56 blocks if it has the
// attention's output, and by 80 if not. The blocks after them run with it.
void fastestShareIsFound() {
  // Slower beyond the best count than it falls towards it.
  const auto apart = [](uint32_t count, uint32_t best) {
    return count < best ? (best - count) * 0.25 : (count - best) * 0.75;
  };
  for (const uint32_t most : {0u, 1u, 2u, 7u, 16u})
    for (const uint32_t mostHeads : {0u, most})
      for (uint32_t updates = 0; updates <= most; ++updates)
        for (uint32_t heads = 0; heads <= mostHeads; ++heads)
          for (const bool attention : {false, true}) {
            if (attention && !updates) continue;
            const AneShare best{heads, updates, attention};
            const auto seconds = [&](const AneShare &share) {
              require(share.heads <= mostHeads && share.updates <= most && (share.updates || !share.attention),
                      "a share is of more runs than there are");
              return 10.0 + apart(share.heads, heads) + apart(share.updates, updates) +
                     (share.updates && share.attention != attention ? 0.125 : 0.0);
            };
            ShareSearch shares(mostHeads, most);
            static_cast<void>(search(shares, attention ? 56 : 80, seconds));
            require(shares.found() && shares.found()->share == best && shares.found()->alone == seconds({}),
                    "the fastest share is another");
            require(search(shares, 10, seconds) == 100.0, "blocks go on by another share than the fastest");
          }
}

// The seconds of a block that a GPU takes `run` for each of 20 runs of, beside a
// Neural Engine that takes `slow` for each that it has.
double beside(double run, double slow, const AneShare &share) {
  return std::max(run * (20.0 - share.updates), slow * share.updates);
}

// A Neural Engine that was off takes long to start, which says nothing of a
// share; and one that slows down is given less.
void shareFollowsTheNeuralEngine() {
  double slow = 1.0;
  uint32_t shared = 0;
  const auto seconds = [&](const AneShare &share) {
    return (share.updates && !shared++ ? 50.0 : 0.0) + beside(1.0, slow, share);
  };
  ShareSearch shares(0, 16);
  static_cast<void>(search(shares, 64, seconds));
  require(shares.found() && shares.found()->share.updates == 10, "the Neural Engine's start counts");
  slow = 1.9;
  static_cast<void>(search(shares, 64, seconds));
  require(shares.found()->share.updates == 7, "a Neural Engine that has slowed down is not given less");
}

// Where the GPU comes to take longer, the Neural Engine takes more. What the blocks
// found before that is for later generations, which begin with a GPU as it was.
void shareOfAHotGpuIsNotKept() {
  double run = 1.0;
  const auto seconds = [&](const AneShare &share) { return beside(run, 1.0, share); };
  ShareSearch shares(0, 16);
  static_cast<void>(search(shares, 64, seconds));
  run = 1.5;
  static_cast<void>(search(shares, 64, seconds));
  require(shares.next().updates == 12, "blocks go on by the share of a faster GPU");
  require(shares.found() && shares.found()->share.updates == 10 && shares.found()->alone == 20.0,
          "a hot GPU's share is kept");
}

// Other work on the GPU makes the best share larger. A little of it, whenever it
// comes, leaves the share that the blocks find within a tenth of the best.
void shareIsNotOfPassingWork() {
  for (const double busy : {1.5, 3.0})
    for (uint32_t from = 0; from < 48; ++from)
      for (uint32_t blocks = 1; blocks <= 16; ++blocks) {
        ShareSearch shares(0, 16);
        uint32_t block = 0;
        static_cast<void>(search(shares, 128, [&](const AneShare &share) {
          return beside(block++ - from < blocks ? busy : 1.0, 1.0, share);
        }));
        require(shares.found() && beside(1.0, 1.0, shares.found()->share) <= 11.0, "passing work shows in the share");
      }
}

// The blocks take what an earlier search found, whatever the GPU does beside
// them, unless it did more then: then they find another.
void shareOfABusyMacIsFoundAnew() {
  const auto after = [](const std::optional<FoundShare> &kept, double busy, bool alike = true) {
    ShareSearch shares(0, 16, {}, kept, alike);
    static_cast<void>(search(shares, 64, [&](const AneShare &share) { return beside(busy, 1.0, share); }));
    require(shares.found() || shares.next() == kept->share, "blocks go on by another share than is kept");
    return shares.found();
  };
  const std::optional<FoundShare> busy = after({}, 3.0), quiet = after({}, 1.0);
  require(busy && busy->share.updates == 15 && quiet && quiet->share.updates == 10, "the fastest share is another");
  require(!after(busy, 3.0) && !after(quiet, 1.0) && !after(quiet, 3.0), "a share is found anew for no reason");
  const std::optional<FoundShare> anew = after(busy, 1.0);
  require(anew && anew->share == quiet->share && anew->alone == quiet->alone, "a busy Mac's share stays");
  require(!after(busy, 1.0, false), "blocks that compute something else tell of the share");
}

} // namespace

int main() {
  try {
    latentLengths();
    rowsOfARequest();
    readPace();
    sparseSteps();
    rotaryAngles();
    interleavedRotaryAngles();
    noiseIsTorchs();
    latentAsRows();
    aLatentsNoiseIsItsStreams();
    whatIsGivenKeepsALittleNoise();
    stepsReachTheirLevels();
    classesOfAStep();
    modulationOfEachClass();
    outputHeadsAsOneMap();
    rowsOfAPromptWithPictures();
    pictureLatentAsRows();
    placesOfIdeogramsRows();
    ideogramsLatentsAsRows();
    anEditTakesBackWhatItDidNotChange();
    whatALevelMakes();
    rowsOfZImage();
    whatZImageKnowsOfALevel();
    fastestShareIsFound();
    shareFollowsTheNeuralEngine();
    shareOfAHotGpuIsNotKept();
    shareIsNotOfPassingWork();
    shareOfABusyMacIsFoundAnew();
    std::cout << "diffusion sequence: PASS\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "diffusion sequence: FAIL: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
