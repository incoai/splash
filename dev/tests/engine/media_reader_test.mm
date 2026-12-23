// The video decoder (MediaReader.hpp) on clips written at test time
// (tools/TestClip.hpp): a clip's frames and rate counted without decoding, the
// frames it is asked for decoded in presentation order from H.264 with frames
// stored out of that order and from HEVC, each at its index, a frame named
// twice given twice, a turned track's frames turned upright, a clip trimmed
// mid-GOP counted by the frames its edit shows, each frame timed whatever the
// clip's rate, a sound that keeps its tone and is silent until it begins, and a
// file without a video, or past its end, refused with the reason. An HDR clip's
// frames come as stored or as shown, any other's the same either way but for
// one whose pixels are not square or that hides an edge.
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "MediaReader.hpp"
#include "tools/TestClip.hpp"

#import <AVFAudio/AVFAudio.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using splash::test::require;
using splash::test::TestClip;

namespace {

struct Decoded final {
  uint32_t width = 0;
  uint32_t height = 0;
  std::vector<uint8_t> rgb;
};

std::vector<Decoded> decoded(const std::filesystem::path &path, const std::vector<uint64_t> &indices,
                             bool asShown = false) {
  std::vector<Decoded> frames;
  splash::media::decode(path, indices, [&](const splash::media::Frame &frame) {
    require(frame.rgb.size() == size_t(frame.width) * frame.height * 3, "a frame's pixels are not its size's");
    frames.push_back({frame.width, frame.height, {frame.rgb.begin(), frame.rgb.end()}});
  }, asShown);
  require(frames.size() == indices.size(), "a frame was not decoded as often as it was named");
  return frames;
}

void checkClip(const TestClip &clip, const std::vector<uint64_t> &indices) {
  splash::test::writeTestClip(clip);
  const splash::media::Track track = splash::media::probe(clip.path);
  require(track.frames == clip.frames, clip.path.string() + ": " + std::to_string(track.frames) + " frames, not " +
                                           std::to_string(clip.frames));
  // A frame alone lasts as long as its writer chose: no rate to check.
  require(clip.frames == 1 || std::abs(track.fps - clip.fps) < 1e-9,
          clip.path.string() + ": " + std::to_string(track.fps) + " fps");
  const std::vector<Decoded> frames = decoded(clip.path, indices);
  for (size_t at = 0; at < indices.size(); ++at) {
    const Decoded &frame = frames[at];
    const std::string name = clip.path.string() + " frame " + std::to_string(indices[at]);
    require(frame.width == clip.width && frame.height == clip.height, name + " is not the clip's size");
    const uint32_t index = splash::test::clipFrameIndex(frame.rgb, frame.width, frame.height);
    require(index == indices[at], name + " holds frame " + std::to_string(index));
  }
}

void testFramesDecodeAtTheirIndicesInPresentationOrder(const std::filesystem::path &root) {
  checkClip({.path = root / "h264.mp4"}, {0, 0, 1, 2, 7, 33, 40, 41, 79});
  checkClip({.path = root / "hevc.mov", .codec = AVVideoCodecTypeHEVC, .width = 330, .height = 186, .fps = 24,
             .frames = 50},
            {0, 12, 13, 13, 49});
  // A frame alone, and every frame.
  checkClip({.path = root / "one.mp4", .frames = 1}, {0, 0});
  std::vector<uint64_t> every(80);
  for (uint64_t index = 0; index < every.size(); ++index)
    every[index] = index;
  checkClip({.path = root / "every.mp4"}, every);
}

// The pixel shown at (x, y) of `frame` turned clockwise by quarter turns.
uint8_t turnedPixel(const Decoded &frame, uint32_t turns, uint32_t x, uint32_t y, int channel) {
  uint32_t storedX = x, storedY = y;
  if (turns == 1)
    storedX = y, storedY = frame.height - 1 - x;
  else if (turns == 2)
    storedX = frame.width - 1 - x, storedY = frame.height - 1 - y;
  else if (turns == 3)
    storedX = frame.width - 1 - y, storedY = x;
  return frame.rgb[(size_t(storedY) * frame.width + storedX) * 3 + channel];
}

void testATurnedTrackDecodesUpright(const std::filesystem::path &root) {
  const TestClip stored{.path = root / "stored.mp4", .width = 160, .height = 96, .frames = 20};
  splash::test::writeTestClip(stored);
  const Decoded original = decoded(stored.path, {5})[0];
  for (uint32_t turns = 1; turns < 4; ++turns) {
    TestClip clip = stored;
    clip.path = root / ("turned-" + std::to_string(turns) + ".mp4");
    clip.quarterTurns = turns;
    splash::test::writeTestClip(clip);
    const Decoded frame = decoded(clip.path, {5})[0];
    const bool sideways = turns % 2 == 1;
    require(frame.width == (sideways ? stored.height : stored.width) &&
                frame.height == (sideways ? stored.width : stored.height),
            "a turned frame does not take its upright size");
    // The encoder writes the same frames whatever the transform, within its
    // rounding, which differs between runs: a frame turned another way
    // differs from the stored one turned by a third of its values or more.
    double difference = 0;
    for (uint32_t y = 0; y < frame.height; ++y)
      for (uint32_t x = 0; x < frame.width; ++x)
        for (int channel = 0; channel < 3; ++channel)
          difference += std::abs(int(frame.rgb[(size_t(y) * frame.width + x) * 3 + channel]) -
                                 int(turnedPixel(original, turns, x, y, channel)));
    difference /= double(frame.rgb.size());
    require(difference < 2, "a frame turned by " + std::to_string(turns) +
                                " quarter turns is not the stored one turned: they differ by " +
                                std::to_string(difference) + " a value");
  }
}

// The samples a file's video track stores, and how many of them its reader
// marks not to be shown (kCMSampleAttachmentKey_DoNotDisplay).
std::pair<uint64_t, uint64_t> storedSamples(const std::filesystem::path &path) {
  @autoreleasepool {
    AVURLAsset *asset = [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:@(path.c_str())] options:nil];
    __block AVAssetTrack *track = nil;
    dispatch_semaphore_t loaded = dispatch_semaphore_create(0);
    [asset loadTracksWithMediaType:AVMediaTypeVideo
                 completionHandler:^(NSArray<AVAssetTrack *> *found, NSError *) {
                   track = found.firstObject;
                   dispatch_semaphore_signal(loaded);
                 }];
    dispatch_semaphore_wait(loaded, DISPATCH_TIME_FOREVER);
    require(track != nil, "the trimmed clip has no video track");
    NSError *error = nil;
    AVAssetReader *reader = [AVAssetReader assetReaderWithAsset:asset error:&error];
    AVAssetReaderTrackOutput *output = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:track
                                                                                  outputSettings:nil];
    [reader addOutput:output];
    require([reader startReading], "the trimmed clip cannot be read");
    uint64_t stored = 0, hidden = 0;
    while (CMSampleBufferRef sample = [output copyNextSampleBuffer]) {
      const CFArrayRef attachments = CMSampleBufferGetSampleAttachmentsArray(sample, false);
      for (CMItemCount index = 0; index < CMSampleBufferGetNumSamples(sample); ++index) {
        ++stored;
        if (!attachments || index >= CFArrayGetCount(attachments)) continue;
        const auto flags = static_cast<CFDictionaryRef>(CFArrayGetValueAtIndex(attachments, index));
        const auto flag = static_cast<CFBooleanRef>(CFDictionaryGetValue(flags, kCMSampleAttachmentKey_DoNotDisplay));
        hidden += flag && CFBooleanGetValue(flag);
      }
      CFRelease(sample);
    }
    return {stored, hidden};
  }
}

// Checks when each of a track's frames is shown, and the last one ends.
void requireTimes(const splash::media::Track &track, const std::function<double(uint64_t)> &expected) {
  require(track.times.size() == track.frames + 1, "a track's frames and its end are not all timed");
  for (uint64_t frame = 0; frame <= track.frames; ++frame)
    require(std::abs(track.times[frame] - expected(frame)) < 1e-6,
            "frame " + std::to_string(frame) + " is shown at " + std::to_string(track.times[frame]));
}

void testFramesAreTimedWhateverTheRate(const std::filesystem::path &root) {
  const TestClip clip{.path = root / "slowing.mp4", .frames = 30, .slowFrom = 10};
  splash::test::writeTestClip(clip);
  requireTimes(splash::media::probe(clip.path),
               [&](uint64_t frame) { return double(splash::test::clipFrameTime(clip, uint32_t(frame))) / clip.fps; });
}

void testATrimmedClipCountsTheFramesItShows(const std::filesystem::path &root) {
  // Frames 35 to 54 of 80, cut mid-GOP: the copy stores frames 30 to 54, the
  // five before its edit marked not to be shown, which the probe counts no
  // more than a decoder shows them.
  const TestClip source{.path = root / "untrimmed.mp4"};
  splash::test::writeTestClip(source);
  const std::filesystem::path trimmed = root / "trimmed.mov";
  splash::test::trimTestClip(source.path, trimmed, CMTimeRangeMake(CMTimeMake(35, 10), CMTimeMake(20, 10)));
  // The fixture still stores frames it does not show, or the test proves
  // nothing of the probe.
  const auto [stored, hidden] = storedSamples(trimmed);
  require(hidden > 0 && stored == 20 + hidden, "the trimmed clip stores " + std::to_string(stored) + " samples, " +
                                                   std::to_string(hidden) + " of them hidden");
  const splash::media::Track track = splash::media::probe(trimmed);
  // The last frame it counts decodes, as the server samples it.
  const std::vector<uint64_t> indices{0, 7, track.frames - 1};
  const std::vector<Decoded> frames = decoded(trimmed, indices);
  require(track.frames == 20, "a trimmed clip shows " + std::to_string(track.frames) + " frames, not 20");
  require(std::abs(track.fps - 10) < 1e-9, "a trimmed clip's rate is " + std::to_string(track.fps));
  requireTimes(track, [](uint64_t frame) { return double(frame) / 10; });
  for (size_t at = 0; at < frames.size(); ++at) {
    const uint64_t shown = indices[at];
    const uint32_t index = splash::test::clipFrameIndex(frames[at].rgb, frames[at].width, frames[at].height);
    require(index == 35 + shown, "a trimmed clip's frame " + std::to_string(shown) + " holds frame " +
                                     std::to_string(index));
  }
}

void testAClipIsShownWithSquarePixelsInItsCleanAperture(const std::filesystem::path &root) {
  const auto checkSize = [](const TestClip &clip, uint32_t width, uint32_t height) {
    splash::test::writeTestClip(clip);
    const Decoded frame = decoded(clip.path, {4}, true)[0];
    require(frame.width == width && frame.height == height,
            clip.path.string() + " is shown at " + std::to_string(frame.width) + "x" + std::to_string(frame.height));
    return frame;
  };
  const Decoded wide = checkSize(
      {.path = root / "wide.mov", .width = 720, .height = 540, .frames = 5, .pixelAspect = {4, 3}}, 960, 540);
  require(splash::test::clipFrameIndex(wide.rgb, wide.width, wide.height) == 4, "a wide clip shows another frame");
  checkSize({.path = root / "wide-turned.mov", .width = 720, .height = 540, .frames = 5, .quarterTurns = 1,
             .pixelAspect = {4, 3}, .aperture = {690, 480}},
            480, 920);
  // The rows it hides are left out, not squeezed in.
  const TestClip edged{.path = root / "edged.mov", .height = 256, .frames = 5, .aperture = {320, 240}};
  const Decoded shown = checkSize(edged, 320, 240), stored = decoded(edged.path, {4})[0];
  require(stored.height == 256 && std::equal(shown.rgb.begin(), shown.rgb.end(), stored.rgb.begin() + 8 * 320 * 3),
          "a clip does not show the middle of its frame");
}

void testAnHdrClipDecodesAsStoredOrAsShown(const std::filesystem::path &root) {
  for (const bool hdr : {false, true}) {
    const TestClip clip{.path = root / "colors.mov", .codec = AVVideoCodecTypeHEVC, .frames = 5, .hdr = hdr};
    splash::test::writeTestClip(clip);
    const Decoded stored = decoded(clip.path, {0})[0], shown = decoded(clip.path, {0}, true)[0];
    // In the circle, whose red a display without HDR shows at its most.
    const size_t red = (size_t(clip.height) * 35 / 100 * clip.width + clip.height / 8) * 3;
    require(hdr ? stored.rgb[red] < 245 && shown.rgb[red] > 250 : stored.rgb == shown.rgb,
            std::string(hdr ? "an HDR" : "another") + " clip's red of " + std::to_string(stored.rgb[red]) +
                " is shown as " + std::to_string(shown.rgb[red]));
  }
}

// A tenth of a second of one value on one channel.
void writeSoundOnly(const std::filesystem::path &path, float value = 0) {
  NSError *error = nil;
  AVAudioFile *file = [[AVAudioFile alloc]
      initForWriting:[NSURL fileURLWithPath:@(path.c_str()) isDirectory:NO]
            settings:@{AVFormatIDKey : @(kAudioFormatMPEG4AAC), AVSampleRateKey : @44100, AVNumberOfChannelsKey : @1}
               error:&error];
  require(file != nil, "cannot write a sound file");
  AVAudioPCMBuffer *buffer = [[AVAudioPCMBuffer alloc] initWithPCMFormat:file.processingFormat frameCapacity:4410];
  buffer.frameLength = 4410;
  for (AVAudioFrameCount at = 0; at < buffer.frameLength; ++at)
    buffer.floatChannelData[0][at] = value;
  require([file writeFromBuffer:buffer error:&error], "cannot write a sound file's samples");
}

void testASoundKeepsItsToneAtAnotherRate(const std::filesystem::path &root) {
  const std::filesystem::path path = root / "tone.wav";
  constexpr uint32_t kRate = 32'000, kOwn = 48'000;
  const auto tone = [](double seconds) { return 0.5 * std::sin(2 * std::numbers::pi * 440 * seconds); };
  AVAudioFormat *format = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:kOwn channels:1];
  AVAudioPCMBuffer *buffer = [[AVAudioPCMBuffer alloc] initWithPCMFormat:format frameCapacity:5 * kOwn];
  buffer.frameLength = buffer.frameCapacity;
  for (AVAudioFrameCount at = 0; at < buffer.frameLength; ++at)
    buffer.floatChannelData[0][at] = float(tone(double(at) / kOwn));
  @autoreleasepool {  // whose end closes the file
    AVAudioFile *file = [[AVAudioFile alloc] initForWriting:[NSURL fileURLWithPath:@(path.c_str()) isDirectory:NO]
                                                   settings:format.settings
                                                      error:nil];
    require([file writeFromBuffer:buffer error:nil], "cannot write a tone");
  }
  const splash::media::Sound sound = splash::media::sound(path, kRate, UINT64_MAX, true);
  require(sound.length == 5 * kRate, "a sound of 5 seconds has " + std::to_string(sound.length) + " samples");
  // But for its ends, past which the converter has nothing to go by.
  for (uint64_t at = kRate / 10; at < sound.length - kRate / 10; ++at)
    require(std::abs(sound.samples[2 * at] - tone(double(at) / kRate)) < 1e-3, "a tone is another at another rate");
}

void testASoundIsSilentUntilItBegins(const std::filesystem::path &root) {
  const std::filesystem::path sound = root / "tone.m4a", late = root / "late.mov";
  writeSoundOnly(sound, 0.5F);
  NSURL *url = [NSURL fileURLWithPath:@(late.c_str()) isDirectory:NO];
  AVURLAsset *asset = [AVURLAsset assetWithURL:[NSURL fileURLWithPath:@(sound.c_str()) isDirectory:NO]];
  AVMutableMovie *movie = [AVMutableMovie movieWithSettingsFromMovie:nil options:nil error:nil];
  movie.defaultMediaDataStorage = [[AVMediaDataStorage alloc] initWithURL:url options:nil];
  require([movie insertTimeRange:CMTimeRangeMake(kCMTimeZero, CMTimeMake(1, 10))
                         ofAsset:asset
                          atTime:CMTimeMake(2, 1)
                  copySampleData:YES
                           error:nil] &&
              [movie writeMovieHeaderToURL:url
                                  fileType:AVFileTypeQuickTimeMovie
                                   options:AVMovieWritingAddMovieHeaderToDestination
                                     error:nil],
          "cannot write a sound that begins late");
  constexpr uint32_t kRate = 32'000;
  const splash::media::Sound whole = splash::media::sound(late, kRate, UINT64_MAX, true);
  // To a packet of its codec, 23 ms.
  require(std::abs(double(whole.length) / kRate - 2.1) < 0.023, "a late sound lasts " + std::to_string(double(whole.length) / kRate));
  require(whole.samples.size() == whole.length * 2, "a sound's samples are not all given");
  const auto at = [&](double seconds) { return size_t(seconds * kRate) * 2; };
  for (size_t sample = 0; sample < at(1.95); ++sample)
    require(whole.samples[sample] == 0, "a late sound is not silent before it begins");
  // One channel's value on both sides.
  for (const size_t side : {0, 1})
    require(std::abs(whole.samples[at(2.05) + side] - 0.5F) < 0.05F, "a late sound does not begin at its time");
  const splash::media::Sound cut = splash::media::sound(late, kRate, 100, true);
  require(cut.length == whole.length && cut.samples.size() == 200, "a sound is not cut to what is asked of it");
  // The first of them are the same ones where it is not read to its end.
  const uint64_t begun = uint64_t(2.05 * kRate);
  const splash::media::Sound first = splash::media::sound(late, kRate, begun);
  require(first.samples.size() == 2 * begun, "a sound that is not counted has fewer samples");
  for (size_t sample = 0; sample < first.samples.size(); ++sample)
    require(std::abs(first.samples[sample] - whole.samples[sample]) < 1e-5F, "a sound that is not counted is another");
  const TestClip silent{.path = root / "silent.mp4", .frames = 4};
  splash::test::writeTestClip(silent);
  require(splash::media::sound(silent.path, kRate, 1).length == 0, "a video without a sound has one");
}

void testWhatIsNoVideoIsRefusedWithItsReason(const std::filesystem::path &root) {
  using splash::test::rejects;
  const std::filesystem::path sound = root / "sound.m4a";
  writeSoundOnly(sound);
  rejects([&] { (void)splash::media::probe(sound); }, "the file holds no video track", "a sound file was probed");
  rejects([&] { (void)decoded(sound, {0}); }, "the file holds no video track", "a sound file was decoded");
  const std::filesystem::path text = root / "text.mp4";
  splash::test::writeFile(text, "not a video");
  rejects([&] { (void)splash::media::probe(text); }, "the file", "a text file was probed");
  rejects([&] { (void)splash::media::sound(text, 32'000, 1); }, "the file", "a text file was heard");
  const TestClip clip{.path = root / "short.mp4", .frames = 4};
  splash::test::writeTestClip(clip);
  rejects([&] { (void)decoded(clip.path, {1, 4}); }, "the video ends before frame 4",
          "a frame past the end was decoded");
  rejects([&] { (void)splash::media::probe(root / "missing.mp4"); }, "the file",
          "a missing file was probed");
}

} // namespace

int main() {
  @autoreleasepool {
    try {
      const splash::test::TemporaryDirectory directory("video-frames");
      testFramesDecodeAtTheirIndicesInPresentationOrder(directory.path());
      testATurnedTrackDecodesUpright(directory.path());
      testFramesAreTimedWhateverTheRate(directory.path());
      testATrimmedClipCountsTheFramesItShows(directory.path());
      testAClipIsShownWithSquarePixelsInItsCleanAperture(directory.path());
      testAnHdrClipDecodesAsStoredOrAsShown(directory.path());
      testASoundKeepsItsToneAtAnotherRate(directory.path());
      testASoundIsSilentUntilItBegins(directory.path());
      testWhatIsNoVideoIsRefusedWithItsReason(directory.path());
      std::cout << "video frames tests passed\n";
      return EXIT_SUCCESS;
    } catch (const std::exception &error) {
      std::cerr << "video frames tests failed: " << error.what() << '\n';
      return EXIT_FAILURE;
    }
  }
}
