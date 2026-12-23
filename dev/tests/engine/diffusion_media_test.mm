// A generation's files and the generate command around them.
//
// MediaWriter: a picture comes back as it was, in sRGB, a transparent one with
// its colors and its alpha; a video's frames in order at 24 a second, close to
// what they were, read as values as well as by a player that manages colour,
// with its sound sample for sample in step and its index before its media, and
// as good after many others as the first. A file is there under its name only
// once it is published: not before, not when it cannot be written, and an
// earlier file stays until then. It arrives through a link to another volume's
// folder, and where it has no room the error says why.
//
// runGenerateCommand, on a generate() of this test's own (below), in a process
// of its own, this program run again: every member of the request reaches
// generate(); a request that is malformed or fails ends in an error event and
// a status of its own; a signal or the input's end stops the command, which
// leaves no file and tells no last event.
//
//   diffusion-media METALLIB
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "MediaReader.hpp"
#include "diffusion/Command.hpp"
#include "diffusion/Generator.hpp"
#include "diffusion/MediaWriter.hpp"
#include "diffusion/SparseAttention.hpp"

#import <AVFoundation/AVFoundation.h>
#import <ImageIO/ImageIO.h>

#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <numbers>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using namespace splash::diffusion;
using splash::test::rejects;
using splash::test::require;
namespace fs = std::filesystem;

namespace {

using splash::diffusion::Picture;  // not QuickDraw's

// Seeds the generator below takes as orders.
constexpr uint64_t kEndless = 1, kFailing = 2;

// The bytes of pixels or samples.
template <class Value> std::string bytesOf(const std::vector<Value> &values) {
  return {reinterpret_cast<const char *>(values.data()), values.size() * sizeof(Value)};
}

std::string described(const Picture &picture) {
  return std::to_string(picture.width) + "x" + std::to_string(picture.height) + "x" + std::to_string(picture.frames) +
         "x" + std::to_string(picture.channels) + " " +
         std::to_string(std::hash<std::string>()(bytesOf(picture.pixels)));
}

// Every member of a request but its output.
std::string described(const Request &request) {
  std::ostringstream text;
  for (const uint32_t token : request.tokens) text << "token " << token << '\n';
  text << "unread " << request.unread << '\n';
  for (const Picture &picture : request.pictures) text << "picture " << described(picture) << '\n';
  text << request.width << 'x' << request.height << 'x' << request.frames << '\n';
  for (const Request::Keyframe &keyframe : request.keyframes)
    text << "keyframe " << keyframe.frame << ' ' << described(keyframe.picture) << '\n';
  for (const Request::Reference &reference : request.references) {
    text << "reference " << described(reference.picture);
    for (const float sample : reference.samples) text << ' ' << sample;
    text << '\n';
  }
  text << "restored " << described(request.restored) << '\n';
  text << "pixels " << request.pixels << '\n';
  for (const AdapterFile &adapter : request.adapters)
    text << "adapter " << adapter.path << ' ' << adapter.strength << '\n';
  for (const Step &step : request.steps) {
    text << "step " << step.sigma << ' ' << step.next << ' ' << step.audioSigma << ' ' << step.audioNext;
    for (const float head : step.heads) text << ' ' << head;
    text << " at " << step.density;
    text << '\n';
  }
  text << "renoise " << request.renoise << " seed " << request.seed << " attention "
       << (!request.attention ? "any" : request.attention == Arithmetic::Int8 ? "int8" : "bf16") << " ane "
       << request.ane << " preview " << request.preview << '\n';
  return text.str();
}

fs::path descriptionOf(const fs::path &output) { return output.string() + ".request"; }

} // namespace

// The command's: grey frames, and a description of the request beside them; a
// request with previews tells of one, of another thread, amid the progress.
void splash::diffusion::generate(splash::metal::MetalBackend &, const fs::path &, Request request,
                                 const Progress &progress, const Preview::Take &preview) {
  if (request.seed == kFailing) throw std::runtime_error("the \"generation\" fails");
  progress(Stage::Text, 1, 1);
  const auto writer = MediaWriter::create(request.output, request.width, request.height, {});
  const std::vector<uint8_t> grey(size_t{3} * request.width * request.height, 128);
  for (uint32_t frame = 0; frame < request.frames; ++frame) writer->add(grey);
  {
    std::jthread beside;
    if (request.preview) beside = std::jthread([&] { preview(request.output.string() + ".preview"); });
    progress(Stage::Decode, 1, 2);
  }
  while (request.seed == kEndless) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    progress(Stage::Denoise, 0, 1);
  }
  writer->finish();
  writer->publish();
  splash::test::writeFile(descriptionOf(request.output), described(request));
}

namespace {

// A smooth, colourful frame, each index far from the others.
std::vector<uint8_t> drawn(uint32_t width, uint32_t height, uint32_t index) {
  std::vector<uint8_t> rgb;
  for (uint32_t y = 0; y < height; ++y)
    for (uint32_t x = 0; x < width; ++x)
      for (const double phase : {0.0, 2.0, 4.0}) {
        const double wave = std::sin(x / 40.0 + phase + index) * std::cos(y / 30.0);
        rgb.push_back(static_cast<uint8_t>(std::lround(128 + 100 * wave)));
      }
  return rgb;
}

double psnr(std::span<const uint8_t> left, std::span<const uint8_t> right) {
  require(left.size() == right.size(), "a frame has another size");
  double error = 0;
  for (size_t at = 0; at < left.size(); ++at) error += std::pow(double(left[at]) - right[at], 2);
  return 10 * std::log10(255.0 * 255.0 * double(left.size()) / std::max(error, 1.0));
}

// An image as a display shows it, in sRGB.
std::vector<uint8_t> shown(CGImageRef image) {
  const size_t width = CGImageGetWidth(image), height = CGImageGetHeight(image);
  std::vector<uint8_t> pixels(width * height * 4), rgb;
  const CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
  const CGContextRef context = CGBitmapContextCreate(pixels.data(), width, height, 8, width * 4, space,
                                                     static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast));
  CGContextDrawImage(context, CGRectMake(0, 0, width, height), image);
  CGContextRelease(context);
  CGColorSpaceRelease(space);
  for (size_t at = 0; at < pixels.size(); ++at)
    if (at % 4 != 3) rgb.push_back(pixels[at]);
  return rgb;
}

NSURL *url(const fs::path &path) { return [NSURL fileURLWithPath:@(path.c_str()) isDirectory:NO]; }

std::vector<std::string> files(const fs::path &directory) {
  std::vector<std::string> names;
  for (const fs::directory_entry &entry : fs::directory_iterator(directory)) names.push_back(entry.path().filename());
  return names;
}

void testAPictureComesBackAsItWas(const fs::path &directory) {
  const fs::path output = directory / "picture.png";
  const std::vector<uint8_t> frame = drawn(96, 64, 0);
  const auto writer = MediaWriter::create(output, 96, 64, {});
  writer->add(frame);
  require(!fs::exists(output), "a picture had its name before it was published");
  writer->finish();
  writer->publish();
  const CGImageSourceRef source = CGImageSourceCreateWithURL((__bridge CFURLRef)url(output), nullptr);
  require(source && CFEqual(CGImageSourceGetType(source), CFSTR("public.png")), "the picture is no PNG");
  const CGImageRef image = CGImageSourceCreateImageAtIndex(source, 0, nullptr);
  require(CFEqual(CGColorSpaceGetName(CGImageGetColorSpace(image)), kCGColorSpaceSRGB), "the picture is not in sRGB");
  require(CGImageGetWidth(image) == 96 && shown(image) == frame, "the picture's pixels changed");
  CGImageRelease(image);
  CFRelease(source);
}

void testATransparentPictureKeepsItsColors(const fs::path &directory) {
  const fs::path output = directory / "transparent.png";
  std::vector<uint8_t> frame;
  const std::vector<uint8_t> colors = drawn(96, 64, 0);
  for (size_t at = 0; at < colors.size(); at += 3) {
    frame.insert(frame.end(), &colors[at], &colors[at] + 3);
    frame.push_back(uint8_t(at / 3 * 7));  // of every alpha, 0 too
  }
  const auto writer = MediaWriter::create(output, 96, 64, {});
  writer->add(frame);
  writer->finish();
  writer->publish();
  const CGImageSourceRef source = CGImageSourceCreateWithURL((__bridge CFURLRef)url(output), nullptr);
  const CGImageRef image = CGImageSourceCreateImageAtIndex(source, 0, nullptr);
  require(CGImageGetAlphaInfo(image) == kCGImageAlphaLast && CGImageGetBytesPerRow(image) == 4 * 96,
          "a transparent picture's colors were multiplied by its alpha");
  const CFDataRef data = CGDataProviderCopyData(CGImageGetDataProvider(image));
  require(std::ranges::equal(std::span(CFDataGetBytePtr(data), size_t(CFDataGetLength(data))), frame),
          "a transparent picture's pixels changed");
  CFRelease(data);
  CGImageRelease(image);
  CFRelease(source);
}

// The samples of a file's sound track, or none without one.
std::vector<float> soundOf(AVURLAsset *asset) {
  __block AVAssetTrack *track = nil;
  const dispatch_semaphore_t loaded = dispatch_semaphore_create(0);
  [asset loadTracksWithMediaType:AVMediaTypeAudio
               completionHandler:^(NSArray<AVAssetTrack *> *found, NSError *) {
                 track = found.firstObject;
                 dispatch_semaphore_signal(loaded);
               }];
  dispatch_semaphore_wait(loaded, DISPATCH_TIME_FOREVER);
  if (!track) return {};
  AVAssetReader *reader = [AVAssetReader assetReaderWithAsset:asset error:nil];
  AVAssetReaderTrackOutput *output =
      [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:track
                                                 outputSettings:@{
                                                   AVFormatIDKey : @(kAudioFormatLinearPCM),
                                                   AVLinearPCMBitDepthKey : @32,
                                                   AVLinearPCMIsFloatKey : @YES,
                                                   AVLinearPCMIsBigEndianKey : @NO,
                                                   AVLinearPCMIsNonInterleaved : @NO,
                                                 }];
  [reader addOutput:output];
  [reader startReading];
  std::vector<float> samples;
  while (const CMSampleBufferRef buffer = [output copyNextSampleBuffer]) {
    const CMBlockBufferRef bytes = CMSampleBufferGetDataBuffer(buffer);
    const size_t length = CMBlockBufferGetDataLength(bytes), at = samples.size();
    samples.resize(at + length / sizeof(float));
    CMBlockBufferCopyDataBytes(bytes, 0, length, &samples[at]);
    CFRelease(buffer);
  }
  return samples;
}

void testAVideoComesBackWithItsSound(const fs::path &directory) {
  constexpr uint32_t width = 320, height = 192, frames = 39, rate = 32000;
  const fs::path output = directory / "video.MP4";
  // A little longer than the frames, a tone of its own on either side.
  std::vector<float> sound;
  for (uint32_t at = 0; at < 52800; ++at)
    for (const double tone : {440.0, 1000.0})
      sound.push_back(static_cast<float>(0.5 * std::sin(2 * std::numbers::pi * tone * at / rate)));
  std::vector<uint64_t> every;
  {
    const auto writer = MediaWriter::create(output, width, height, {sound, rate});
    for (uint32_t frame = 0; frame < frames; ++frame) {
      writer->add(drawn(width, height, frame));
      every.push_back(frame);
    }
    require(!fs::exists(output), "a video had its name before it was published");
    writer->finish();
    writer->publish();
  }
  require(files(directory) == std::vector<std::string>{"video.MP4"}, "a video left more than its file");

  const splash::media::Track track = splash::media::probe(output);
  require(track.frames == frames && std::abs(track.fps - 24) < 1e-3, "the video does not show its frames 24 a second");
  uint32_t index = 0;
  splash::media::decode(output, every, [&](const splash::media::Frame &frame) {
    require(frame.width == width && frame.height == height, "the video has another size");
    const double likeness = psnr(frame.rgb, drawn(width, height, index));
    require(likeness > 45, "frame " + std::to_string(index) + " comes back at " + std::to_string(likeness) + " dB");
    ++index;
  });

  AVURLAsset *asset = [AVURLAsset URLAssetWithURL:url(output)
                                          options:@{AVURLAssetPreferPreciseDurationAndTimingKey : @YES}];
  AVAssetImageGenerator *player = [[AVAssetImageGenerator alloc] initWithAsset:asset];
  player.requestedTimeToleranceBefore = player.requestedTimeToleranceAfter = kCMTimeZero;
  __block double likeness = 0;
  const dispatch_semaphore_t done = dispatch_semaphore_create(0);
  [player generateCGImageAsynchronouslyForTime:CMTimeMake(20, 24)
                             completionHandler:^(CGImageRef image, CMTime, NSError *) {
                               if (image) likeness = psnr(shown(image), drawn(width, height, 20));
                               dispatch_semaphore_signal(done);
                             }];
  dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
  require(likeness > 40, "a player shows a frame at " + std::to_string(likeness) + " dB of what it was");

  const std::vector<float> heard = soundOf(asset);
  require(heard.size() == sound.size(), "the sound has " + std::to_string(heard.size()) + " samples, not " +
                                            std::to_string(sound.size()));
  double error = 0, power = 0;
  for (size_t at = 0; at < sound.size(); ++at) {
    error += std::pow(heard[at] - sound[at], 2);
    power += std::pow(sound[at], 2);
  }
  require(error < power / 1000, "the sound is not the one it was, or not in step");

  const std::vector<uint8_t> bytes = splash::test::readFile(output);
  const std::string_view file(reinterpret_cast<const char *>(bytes.data()), bytes.size());
  require(file.find("moov") < file.find("mdat"), "a video's index comes after its media");
}

void testAWriterTakesItsEncoderWithIt(const fs::path &directory) {
  // Grain, which an encoder in software loses, and more videos than there are
  // encoders in hardware.
  std::vector<uint8_t> grainy = drawn(320, 192, 0);
  std::mt19937 random(1);
  for (size_t pixel = 0; pixel < grainy.size(); pixel += 3)
    for (uint32_t color = 0, grain = random() % 16; color < 3; ++color) grainy[pixel + color] += grain;
  const fs::path output = directory / "video.mp4";
  const auto likeness = [&] {
    const auto writer = MediaWriter::create(output, 320, 192, {});
    writer->add(grainy);
    writer->finish();
    writer->publish();
    double found = 0;
    const uint64_t frames[] = {0};
    splash::media::decode(output, frames,
                          [&](const splash::media::Frame &frame) { found = psnr(frame.rgb, grainy); });
    return found;
  };
  const double first = likeness();
  double last = first;
  for (int video = 1; video < 40; ++video) last = likeness();
  require(first > 43 && last > first - 0.5, "a video comes back at " + std::to_string(first) +
                                                " dB and one after many others at " + std::to_string(last));
}

void testAFileIsWholeOrAbsent(const fs::path &directory) {
  const std::vector<uint8_t> frame = drawn(320, 192, 0);
  const std::vector<float> sound(6400, 0.0f);
  for (const char *name : {"file.png", "file.mp4"}) {
    const fs::path output = directory / name;
    for (const bool finished : {false, true}) {
      const auto writer = MediaWriter::create(output, 320, 192, {sound, 32000});
      writer->add(frame);
      if (finished) writer->finish();
    }
    require(files(directory).empty(), std::string(name) + ": an unpublished file left something behind");

    // A name that cannot be taken: a directory's that is not empty.
    fs::create_directories(output / "kept");
    rejects([&] {
      const auto writer = MediaWriter::create(output, 320, 192, {});
      writer->add(frame);
      writer->finish();
      writer->publish();
    }, name, "a file took a directory's name");
    require(files(directory) == std::vector<std::string>{name},
            std::string(name) + ": a failure left something behind");
    fs::remove_all(output);

    splash::test::writeFile(output, "an earlier file");
    const auto writer = MediaWriter::create(output, 320, 192, {});
    writer->add(frame);
    writer->finish();
    require(splash::test::readFile(output).size() == 15, "an earlier file went before the new one was published");
    writer->publish();
    require(splash::test::readFile(output).size() > 100, "a file did not take an earlier one's place");
    fs::remove(output);

    rejects([&] { MediaWriter::create(directory / "missing" / name, 320, 192, {})->add(frame); }, name,
            "a file was written to a directory that does not exist");
  }
}

// A volume of its own, a disk image of 4 MB, mounted while this lives.
class Volume final {
public:
  explicit Volume(const fs::path &directory) : path_(directory / "volume") {
    const std::string image = quoted(directory / "volume.dmg");
    require(hdiutil("create -size 4m -fs APFS " + image) &&
                hdiutil("attach -nobrowse -mountpoint " + quoted(path_) + ' ' + image),
            "cannot make a volume");
  }
  ~Volume() { (void)hdiutil("detach -force " + quoted(path_)); }
  Volume(const Volume &) = delete;
  Volume &operator=(const Volume &) = delete;
  [[nodiscard]] const fs::path &path() const noexcept { return path_; }

private:
  static std::string quoted(const fs::path &path) { return "'" + path.string() + "'"; }
  static bool hdiutil(const std::string &arguments) {
    return std::system(("/usr/bin/hdiutil " + arguments + " -quiet").c_str()) == 0;
  }
  fs::path path_;
};

void testAFileArrivesOnAnotherVolumeOrSaysWhyNot(const fs::path &directory) {
  const Volume volume(directory);
  const fs::path link = directory / "link";
  fs::create_directory_symlink(volume.path(), link);
  for (const char *name : {"file.png", "file.mp4"}) {
    const auto writer = MediaWriter::create(link / name, 320, 192, {});
    writer->add(drawn(320, 192, 0));
    writer->finish();
    writer->publish();
    require(fs::exists(volume.path() / name), std::string(name) + " did not arrive through a link");
  }

  // Noise, 6 MB a frame, which a PNG makes no smaller and a video less than half as large.
  std::mt19937 random(1);
  const auto noise = [&] {
    std::vector<uint8_t> frame(size_t{3} * 2048 * 1024);
    for (uint8_t &value : frame) value = static_cast<uint8_t>(random());
    return frame;
  };
  rejects([&] { MediaWriter::create(link / "large.png", 2048, 1024, {})->add(noise()); }, "large.png: ",
          "a full volume took a picture");
  // Two frames fail as the file is finished, and of sixteen one that is added.
  for (const int frames : {2, 16})
    rejects([&] {
      const auto writer = MediaWriter::create(link / "large.mp4", 2048, 1024, {});
      for (int frame = 0; frame < frames; ++frame) writer->add(noise());
      writer->finish();
    }, "large.mp4: ", "a full volume took a video of " + std::to_string(frames) + " frames");
  require(!fs::exists(volume.path() / "large.mp4"), "a video that its volume had no room for is there");
}

// The generate command, in this program run again (main).
class Command final {
public:
  Command(const char *program, const char *metallib) {
    task_.executableURL = url(fs::absolute(program));
    task_.arguments = @[ @(metallib), @"generate", @"model" ];
    task_.standardInput = input_;
    task_.standardOutput = output_;
    NSError *error = nil;
    require([task_ launchAndReturnError:&error], "cannot run the command");
    events_ = fdopen(dup(output_.fileHandleForReading.fileDescriptor), "r");
  }
  ~Command() {
    [task_ terminate];
    std::fclose(events_);
  }

  void send(std::string_view bytes) {
    require([input_.fileHandleForWriting writeData:[NSData dataWithBytes:bytes.data() length:bytes.size()] error:nil],
            "the command takes no input");
  }
  void closeInput() { [input_.fileHandleForWriting closeFile]; }
  void signal(int number) { kill(task_.processIdentifier, number); }

  // The next event, or nil when the command ended.
  NSDictionary *event() {
    size_t length = 0;
    const char *line = fgetln(events_, &length);
    if (!line) return nil;
    NSDictionary *event = [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytes:line length:length]
                                                          options:0
                                                            error:nil];
    require(event != nil, "an event is not a line of JSON");
    return event;
  }
  // The event after the progress, with which the command ends.
  NSDictionary *result() {
    NSDictionary *last = event();
    while ([last[@"event"] isEqual:@"progress"]) last = event();
    require(last != nil, "the command ended without a result");
    require(event() == nil, "the command went on after its result");
    return last;
  }
  int status() {
    [task_ waitUntilExit];
    require(task_.terminationReason == NSTaskTerminationReasonExit, "the command crashed");
    return task_.terminationStatus;
  }

private:
  NSTask *task_ = [NSTask new];
  NSPipe *input_ = [NSPipe pipe], *output_ = [NSPipe pipe];
  std::FILE *events_ = nullptr;
};

// A request with `changes` over its members.
std::string line(const fs::path &output, NSDictionary *changes = @{}) {
  NSMutableDictionary *request = [@{
    @"tokens" : @[ @1, @2 ],
    @"unread" : @0,
    @"pictures" : @[],
    @"width" : @160,
    @"height" : @96,
    @"frames" : @1,
    @"keyframes" : @[],
    @"references" : @[],
    @"restored" : [NSNull null],
    @"pixels" : @"/pixels.safetensors",
    @"adapters" : @[],
    @"steps" : @[
      @{@"sigma" : @1, @"next" : @0, @"audio_sigma" : @1, @"audio_next" : @0, @"heads" : @[ @1 ]}
    ],
    @"renoise" : @NO,
    @"seed" : @7,
    @"attention_activations" : [NSNull null],
    @"sparse_attention" : @NO,
    @"ane" : @YES,
    @"preview" : @NO,
    @"output" : @(output.c_str()),
  } mutableCopy];
  [request addEntriesFromDictionary:changes];
  NSData *data = [NSJSONSerialization dataWithJSONObject:request options:NSJSONWritingWithoutEscapingSlashes error:nil];
  return std::string(static_cast<const char *>(data.bytes), data.length) + '\n';
}

void testARequestReachesTheGenerationWhole(const char *program, const char *metallib, const fs::path &directory) {
  // Frames of a video, one after another, are drawn as one tall picture.
  Request request{.tokens = {5, kPictureToken, 4294967295},
                  .pictures = {{64, 32, drawn(64, 32, 1)}, {32, 32, drawn(32, 2 * 32, 2), 2}},
                  .unread = 2,
                  .width = 160,
                  .height = 96,
                  .frames = 22,
                  .keyframes = {{0, {160, 96, drawn(160, 96, 3)}}, {21, {160, 96, drawn(160, 96, 4)}}},
                  .references = {{{64, 96, drawn(64, 4 * 32, 5), 1, 4}, {}},
                                 {{32, 64, drawn(32, 22 * 64, 6), 22}, {0.5f, -0.25f, 1.0f, 0.0f, -1.0f, 0.125f}},
                                 {{0, 0, {}, 0}, {0.75f, -0.5f}}},
                  .restored = {33, 17, drawn(33, 17, 7)},
                  .pixels = "/pixels.safetensors",
                  .adapters = {{"/speed.safetensors", 1.0f}, {"/style.safetensors", -0.5f}},
                  .steps = {{.sigma = 1.0f, .next = 0.75f, .audioSigma = 0.9f, .audioNext = 0.5f, .heads = {1.0f, -0.25f}},
                            {.sigma = 0.75f,
                             .next = 0.0f,
                             .audioSigma = 0.5f,
                             .audioNext = 0.0f,
                             .heads = {0.5f},
                             .density = SparseAttention::kDensity}},
                  .renoise = true,
                  .seed = 18446744073709551615u,
                  .attention = Arithmetic::Bf16,
                  .ane = false,
                  .preview = true,
                  .output = directory / "video \"1\".mp4"};
  std::string text = line(request.output, @{
    @"tokens" : @[ @5, @151655, @4294967295 ],
    @"unread" : @2,
    @"pictures" : @[
      @{@"width" : @64, @"height" : @32, @"frames" : @1}, @{@"width" : @32, @"height" : @32, @"frames" : @2}
    ],
    @"frames" : @22,
    @"keyframes" :
        @[ @{@"frame" : @0, @"width" : @160, @"height" : @96}, @{@"frame" : @21, @"width" : @160, @"height" : @96} ],
    @"references" : @[
      @{@"frames" : @1, @"width" : @64, @"height" : @96, @"channels" : @4, @"samples" : @0},
      @{@"frames" : @22, @"width" : @32, @"height" : @64, @"channels" : @3, @"samples" : @3},
      @{@"frames" : @0, @"width" : @0, @"height" : @0, @"channels" : @3, @"samples" : @1}
    ],
    @"restored" : @{@"width" : @33, @"height" : @17, @"frames" : @1},
    @"adapters" : @[
      @{@"path" : @"/speed.safetensors", @"strength" : @1}, @{@"path" : @"/style.safetensors", @"strength" : @-0.5}
    ],
    @"steps" : @[
      @{
        @"sigma" : @1,
        @"next" : @0.75,
        @"audio_sigma" : @0.9,
        @"audio_next" : @0.5,
        @"heads" : @[ @1, @-0.25 ]
      },
      @{
        @"sigma" : @0.75,
        @"next" : @0,
        @"audio_sigma" : @0.5,
        @"audio_next" : @0,
        @"heads" : @[ @0.5 ]
      }
    ],
    @"renoise" : @YES,
    @"seed" : @18446744073709551615u,
    @"attention_activations" : @"bf16",
    @"sparse_attention" : @YES,
    @"ane" : @NO,
    @"preview" : @YES,
  });
  for (const Picture &picture : request.pictures) text += bytesOf(picture.pixels);
  for (const Request::Keyframe &keyframe : request.keyframes) text += bytesOf(keyframe.picture.pixels);
  for (const Request::Reference &reference : request.references)
    text += bytesOf(reference.picture.pixels) + bytesOf(reference.samples);
  text += bytesOf(request.restored.pixels);
  Command command(program, metallib);
  command.send(text);
  require([command.event() isEqual:@{@"event" : @"progress", @"stage" : @"text", @"done" : @1, @"total" : @1}],
          "progress is not told as it is made");
  NSDictionary *preview = @{@"event" : @"preview", @"file" : @((request.output.string() + ".preview").c_str())},
               *progress = @{@"event" : @"progress", @"stage" : @"decode", @"done" : @1, @"total" : @2};
  NSDictionary *const beside[] = {command.event(), command.event()};
  require([[NSSet setWithObjects:beside count:2] isEqual:[NSSet setWithObjects:preview, progress, nil]],
          "a preview is not told beside the progress");
  NSDictionary *result = command.result();
  require([result[@"event"] isEqual:@"done"] && [result[@"output"] isEqual:@(request.output.c_str())] &&
              [result[@"seconds"] doubleValue] > 0 && fs::exists(request.output) && command.status() == EXIT_SUCCESS,
          "a request was not done: " + std::string(result.description.UTF8String));
  const std::vector<uint8_t> taken = splash::test::readFile(descriptionOf(request.output));
  require(std::string(taken.begin(), taken.end()) == described(request),
          "the generation got another request:\n" + std::string(taken.begin(), taken.end()));
}

void testARequestThatFailsSaysWhy(const char *program, const char *metallib, const fs::path &directory) {
  const fs::path output = directory / "output.png", video = directory / "output.mp4";
  NSDictionary *step =
      @{@"sigma" : @1, @"next" : @0, @"audio_sigma" : @1, @"audio_next" : @0, @"heads" : @[ @1 ]};
  const auto changed = [&](NSString *name, id value) {
    NSMutableDictionary *other = [step mutableCopy];
    other[name] = value;
    return line(output, @{@"steps" : @[ other ]});
  };
  const std::pair<std::string, const char *> refused[] = {
      {"not JSON\n", "JSON object"},
      {"[1]\n", "JSON object"},
      {"{}\n", "pictures must be an array"},
      {line(output, @{@"tokens" : @[ @-1 ]}), "tokens must be a whole number"},
      {line(output, @{@"tokens" : @[ @1.5 ]}), "tokens must be a whole number"},
      {line(output, @{@"tokens" : @[ @YES ]}), "tokens must be a number"},
      {line(output, @{@"unread" : @3}), "unread must be a whole number up to 2"},
      {line(output, @{@"width" : @0}), "width must be a multiple of 32"},
      {line(output, @{@"height" : @100}), "height must be a multiple of 32"},
      {line(output, @{@"width" : @1048576}), "width must be a whole number up to"},
      {line(video, @{@"frames" : @24}), "frames must be 1 for a picture or 17 n + 5"},
      {line(output, @{@"pictures" : @[ @{@"width" : @32, @"frames" : @1} ]}), "height must be a number"},
      {line(output, @{@"pictures" : @[ @{@"width" : @32, @"height" : @32, @"frames" : @3} ]}),
       "frames must be a whole number up to 2"},
      {line(output, @{@"references" : @[ @{@"width" : @32, @"height" : @32, @"frames" : @2, @"samples" : @0} ]}),
       "frames must be 1 for a picture or 17 n + 5"},
      {line(output, @{@"references" : @[ @{@"width" : @32, @"height" : @32, @"frames" : @1, @"channels" : @1} ]}),
       "channels must be 3, or 4 with alpha"},
      {line(output, @{@"references" : @[ @{@"width" : @0, @"height" : @0, @"frames" : @0} ]}),
       "samples must be a number"},
      {line(output, @{@"restored" : @{@"width" : @0, @"height" : @17, @"frames" : @1}}), "width must be 1 or more"},
      {line(output, @{@"restored" : @{@"width" : @33, @"height" : @17, @"frames" : @2}}),
       "frames must be a whole number up to 1"},
      {line(output, @{@"restored" : @[]}), "restored must be objects"},
      {line(output, @{@"steps" : @[]}), "steps must be one or more"},
      {changed(@"next", @1.5), "next must be from 0 to 1"},
      {changed(@"heads", @[]), "heads must be one weight or more"},
      {line(output, @{@"sparse_attention" : @1}), "sparse_attention must be true or false"},
      {line(output, @{@"renoise" : @1}), "renoise must be true or false"},
      {line(output, @{@"seed" : @"7"}), "seed must be a number"},
      {line(output, @{@"attention_activations" : @"fp16"}), "attention_activations must be int8, bf16 or null"},
      {line(output, @{@"preview" : @"yes"}), "preview must be true or false"},
      {line(output, @{@"adapters" : @[ @{@"path" : @"/a.safetensors"} ]}), "strength must be a number"},
      {line("relative.png"), "output must be an absolute path"},
      {line(video), "output must be a picture's .png"},
      {line(directory / "missing" / "a.png"), "No such file or directory"},
      // With more pixels than a pipe holds, which are read before the refusal.
      {line(video, @{
         @"frames" : @5,
         @"keyframes" : @[ @{@"frame" : @5, @"width" : @320, @"height" : @192} ]
       }) + std::string(3 * 320 * 192, '\n'), "frame must be a whole number up to 4"},
      {line(video, @{
         @"frames" : @5,
         @"keyframes" : @[ @{@"frame" : @0, @"width" : @32, @"height" : @32} ]
       }) + std::string(3 * 32 * 32, '\n'), "keyframes must be of the video's size"},
      {line(output, @{@"seed" : @(kFailing)}), "the \"generation\" fails"},
  };
  for (const auto &[request, reason] : refused) {
    Command command(program, metallib);
    command.send(request);
    NSDictionary *result = command.result();
    const char *message = [result[@"message"] UTF8String];
    require([result[@"event"] isEqual:@"error"] && message &&
                std::string_view(message).find(reason) != std::string::npos && command.status() == EXIT_FAILURE,
            "instead of \"" + std::string(reason) + "\": " + result.description.UTF8String);
  }
  require(files(directory).empty(), "a request that failed left a file");
}

void testStoppingCutsARequestShort(const char *program, const char *metallib, const fs::path &directory) {
  // By a signal, or by the end of the input (0).
  for (const int stop : {SIGINT, SIGTERM, 0}) {
    Command command(program, metallib);
    command.send(line(directory / "endless.mp4", @{@"frames" : @5, @"seed" : @(kEndless)}));
    while (![command.event()[@"stage"] isEqual:@"denoise"]) {
    }
    if (stop)
      command.signal(stop);
    else
      command.closeInput();
    while (NSDictionary *event = command.event())
      require([event[@"event"] isEqual:@"progress"], "a request that was cut short told a result");
    require(command.status() == EXIT_SUCCESS && files(directory).empty(), "a request that was cut short left a file");
  }
}

void testAnInputThatEndsEarlyStopsTheCommand(const char *program, const char *metallib, const fs::path &directory) {
  // Before the request, and before its pixels.
  NSArray *pictures = @[ @{@"width" : @32, @"height" : @32, @"frames" : @1} ];
  for (const std::string &input : {std::string(), line(directory / "picture.png", @{@"pictures" : pictures})}) {
    Command command(program, metallib);
    command.send(input);
    command.closeInput();
    require(command.event() == nil && command.status() == EXIT_SUCCESS, "a command without a whole request went on");
  }
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc == 4) return runGenerateCommand(argv[1], argv[3]);
      require(argc == 2, "usage: diffusion-media METALLIB");
      std::signal(SIGPIPE, SIG_IGN);  // a command that died fails send()
      using splash::test::TemporaryDirectory;
      testAPictureComesBackAsItWas(TemporaryDirectory("picture").path());
      testATransparentPictureKeepsItsColors(TemporaryDirectory("transparent").path());
      testAVideoComesBackWithItsSound(TemporaryDirectory("video").path());
      testAWriterTakesItsEncoderWithIt(TemporaryDirectory("encoder").path());
      testAFileIsWholeOrAbsent(TemporaryDirectory("whole").path());
      testAFileArrivesOnAnotherVolumeOrSaysWhyNot(TemporaryDirectory("volume").path());
      testARequestReachesTheGenerationWhole(argv[0], argv[1], TemporaryDirectory("request").path());
      testARequestThatFailsSaysWhy(argv[0], argv[1], TemporaryDirectory("failure").path());
      testStoppingCutsARequestShort(argv[0], argv[1], TemporaryDirectory("cut").path());
      testAnInputThatEndsEarlyStopsTheCommand(argv[0], argv[1], TemporaryDirectory("early").path());
      std::cout << "diffusion_media_test: PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "diffusion_media_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}
