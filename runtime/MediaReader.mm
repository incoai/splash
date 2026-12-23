#include "MediaReader.hpp"

#import <AVFoundation/AVFoundation.h>
#import <AudioToolbox/AudioToolbox.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace splash::media {
namespace {

std::string described(NSError *error) {
  return error ? std::string(error.localizedDescription.UTF8String ?: "unknown error") : "unknown error";
}

// Owns a sample buffer copyNextSampleBuffer returned, which ARC does not.
class Sample final {
public:
  explicit Sample(CMSampleBufferRef buffer) noexcept : buffer_(buffer) {}
  ~Sample() {
    if (buffer_)
      CFRelease(buffer_);
  }
  Sample(const Sample &) = delete;
  Sample &operator=(const Sample &) = delete;
  [[nodiscard]] CMSampleBufferRef get() const noexcept { return buffer_; }
  explicit operator bool() const noexcept { return buffer_ != nullptr; }

private:
  CMSampleBufferRef buffer_;
};

// The file's first track of `type`, or nil. AVFoundation loads it
// asynchronously; the decoder has nothing else to do meanwhile.
AVAssetTrack *firstTrack(AVURLAsset *asset, AVMediaType type) {
  __block NSArray<AVAssetTrack *> *tracks = nil;
  __block NSError *failure = nil;
  dispatch_semaphore_t loaded = dispatch_semaphore_create(0);
  [asset loadTracksWithMediaType:type
               completionHandler:^(NSArray<AVAssetTrack *> *found, NSError *error) {
                 tracks = found;
                 failure = error;
                 dispatch_semaphore_signal(loaded);
               }];
  dispatch_semaphore_wait(loaded, DISPATCH_TIME_FOREVER);
  if (failure)
    throw MediaError("the file cannot be read: " + described(failure));
  AVAssetTrack *track = tracks.firstObject;
  // A movie can name another file of this Mac for its samples, and may come from
  // a client.
  if (track && !track.selfContained)
    throw MediaError("the file has its samples in another file");
  return track;
}

// The file's first video track, with its transform and its format loaded, as its
// tracks are.
AVAssetTrack *videoTrack(AVURLAsset *asset) {
  AVAssetTrack *track = firstTrack(asset, AVMediaTypeVideo);
  if (!track)
    throw MediaError("the file holds no video track");
  dispatch_semaphore_t loaded = dispatch_semaphore_create(0);
  NSArray<NSString *> *keys = @[ @"preferredTransform", @"nominalFrameRate", @"formatDescriptions" ];
  [track loadValuesAsynchronouslyForKeys:keys
                       completionHandler:^{
                         dispatch_semaphore_signal(loaded);
                       }];
  dispatch_semaphore_wait(loaded, DISPATCH_TIME_FOREVER);
  for (NSString *key in keys) {
    NSError *error = nil;
    if ([track statusOfValueForKey:key error:&error] != AVKeyValueStatusLoaded)
      throw MediaError("the video track cannot be read: " + described(error));
  }
  return track;
}

AVURLAsset *openAsset(const std::filesystem::path &path) {
  NSURL *url = [NSURL fileURLWithPath:@(path.c_str()) isDirectory:NO];
  // Precise timing reads the sample table, not an estimate from the header.
  return [AVURLAsset URLAssetWithURL:url options:@{AVURLAssetPreferPreciseDurationAndTimingKey : @YES}];
}

// A reader of a track's samples as stored (settings nil) or decoded to them, up
// to `end`.
struct Reading final {
  AVAssetReader *reader = nil;
  AVAssetReaderTrackOutput *output = nil;

  Reading(AVURLAsset *asset, AVAssetTrack *track, NSDictionary *settings, CMTime end = kCMTimePositiveInfinity) {
    const std::string kind = [track.mediaType isEqual:AVMediaTypeAudio] ? "sound" : "video";
    NSError *error = nil;
    reader = [[AVAssetReader alloc] initWithAsset:asset error:&error];
    if (!reader)
      throw MediaError("the file cannot be read: " + described(error));
    reader.timeRange = CMTimeRangeMake(kCMTimeZero, end);
    output = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:track outputSettings:settings];
    output.alwaysCopiesSampleData = NO;
    if (![reader canAddOutput:output])
      throw MediaError("the " + kind + " track cannot be decoded");
    [reader addOutput:output];
    if (![reader startReading])
      throw MediaError("the " + kind + " cannot be decoded: " + described(reader.error));
  }

  [[nodiscard]] bool failed() const { return reader.status == AVAssetReaderStatusFailed; }
};

// The samples of a sound, left and right in turn, at another rate. AVAssetReader
// converts too, but loses some between its buffers, more or fewer from run to
// run: 12 of 266,667, which left a tone 250 times as far off as this does.
std::vector<float> atRate(const std::vector<float> &samples, double from, double to) {
  if (from == to)
    return samples;
  const auto format = [](double rate) {
    return AudioStreamBasicDescription{.mSampleRate = rate,
                                       .mFormatID = kAudioFormatLinearPCM,
                                       .mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked,
                                       .mBytesPerPacket = 2 * sizeof(float),
                                       .mFramesPerPacket = 1,
                                       .mBytesPerFrame = 2 * sizeof(float),
                                       .mChannelsPerFrame = 2,
                                       .mBitsPerChannel = 8 * sizeof(float)};
  };
  const AudioStreamBasicDescription source = format(from), result = format(to);
  AudioConverterRef converter = nullptr;
  if (AudioConverterNew(&source, &result, &converter) != noErr)
    throw MediaError("the sound cannot be converted");
  const std::unique_ptr<OpaqueAudioConverter, decltype(&AudioConverterDispose)> owner(converter, AudioConverterDispose);
  std::span<const float> left = samples;
  const auto give = [](AudioConverterRef, UInt32 *count, AudioBufferList *data, AudioStreamPacketDescription **,
                       void *user) -> OSStatus {
    auto &rest = *static_cast<std::span<const float> *>(user);
    *count = static_cast<UInt32>(std::min<size_t>(*count, rest.size() / 2));
    const std::span<const float> given = rest.first(2 * *count);
    data->mBuffers[0] = {2, static_cast<UInt32>(given.size_bytes()), const_cast<float *>(given.data())};
    rest = rest.subspan(given.size());
    return noErr;
  };
  auto count = static_cast<UInt32>(std::llround(static_cast<double>(samples.size() / 2) * to / from));
  std::vector<float> converted(size_t{2} * count);
  AudioBufferList list{1, {{2, static_cast<UInt32>(converted.size() * sizeof(float)), converted.data()}}};
  if (AudioConverterFillComplexBuffer(converter, give, &left, &count, &list, nullptr) != noErr)
    throw MediaError("the sound cannot be converted");
  return converted;
}

// How the track's transform turns a stored frame upright, rotations by
// quarter turns and mirrors alone: the stored (x, y) of the pixel shown at
// each position, read from the signs of the transform's matrix.
struct Orientation final {
  int a = 1, b = 0, c = 0, d = 1;

  static Orientation of(CGAffineTransform transform) {
    const auto sign = [](CGFloat value) { return value > 0.5 ? 1 : value < -0.5 ? -1 : 0; };
    const Orientation orientation{sign(transform.a), sign(transform.b), sign(transform.c), sign(transform.d)};
    const bool kept = orientation.a && orientation.d && !orientation.b && !orientation.c;
    const bool turned = orientation.b && orientation.c && !orientation.a && !orientation.d;
    if (!kept && !turned)
      throw MediaError("the video track's transform is not a rotation by quarter turns or a mirror");
    return orientation;
  }

  [[nodiscard]] bool turned() const noexcept { return a == 0; }
};

// How a player shows a stored frame: with square pixels, which its own need not
// be (a camcorder's 1440 x 1080 is 1920 x 1080), and only the part of it within
// its clean aperture, given in shares of its width and height.
struct Presentation final {
  long width = 0, height = 0;
  double left = 0, right = 1, top = 0, bottom = 1;

  static Presentation of(CMVideoFormatDescriptionRef format) {
    const CMVideoDimensions stored = CMVideoFormatDescriptionGetDimensions(format);
    const CGSize square = CMVideoFormatDescriptionGetPresentationDimensions(format, true, false);
    const CGRect clean = CMVideoFormatDescriptionGetCleanAperture(format, true);
    const auto share = [](CGFloat at, int32_t side) { return std::clamp(at / side, 0.0, 1.0); };
    const Presentation shown{std::lround(square.width),
                             std::lround(square.height),
                             share(clean.origin.x, stored.width),
                             share(clean.origin.x + clean.size.width, stored.width),
                             share(clean.origin.y, stored.height),
                             share(clean.origin.y + clean.size.height, stored.height)};
    if (!(shown.left < shown.right && shown.top < shown.bottom))
      throw MediaError("the video track shows no part of its frames");
    return shown;
  }
};

// Whether a reader marks the sample `index` of a buffer not to be shown: as
// a passthrough trim's (QuickTime's Trim) are, the frames before and after
// its edit that it keeps for those it shows to decode from.
bool hidden(CMSampleBufferRef buffer, CMItemCount index) {
  CFArrayRef attachments = CMSampleBufferGetSampleAttachmentsArray(buffer, false);
  if (!attachments || index >= CFArrayGetCount(attachments))
    return false;
  const auto sample = static_cast<CFDictionaryRef>(CFArrayGetValueAtIndex(attachments, index));
  const auto flag = static_cast<CFBooleanRef>(CFDictionaryGetValue(sample, kCMSampleAttachmentKey_DoNotDisplay));
  return flag && CFBooleanGetValue(flag);
}

// The stored pixel's place along a side of `size` pixels, counted from the
// side's start (`sign` 1) or its end (-1): its share of a shown coordinate.
inline size_t along(int sign, size_t value, size_t size) noexcept {
  return sign > 0 ? value : sign < 0 ? size - 1 - value : 0;
}

} // namespace

Track probe(const std::filesystem::path &path) {
  @autoreleasepool {
    AVURLAsset *asset = openAsset(path);
    AVAssetTrack *track = videoTrack(asset);
    const Reading reading(asset, track, nil);
    Track found;
    CMTime duration = kCMTimeZero;
    double end = 0;
    while (true) {
      @autoreleasepool {
        const Sample sample([reading.output copyNextSampleBuffer]);
        if (!sample)
          break;
        // The frames it shows, as a decoder outputs them.
        for (CMItemCount index = 0; index < CMSampleBufferGetNumSamples(sample.get()); ++index) {
          if (hidden(sample.get(), index))
            continue;
          ++found.frames;
          CMSampleTimingInfo timing;
          if (CMSampleBufferGetSampleTimingInfo(sample.get(), index, &timing) == noErr &&
              CMTIME_IS_NUMERIC(timing.duration))
            duration = CMTimeAdd(duration, timing.duration);
          // As a player shows it, past the file's edits; a video's samples
          // come one a buffer, in the order they decode in.
          const double time = CMTimeGetSeconds(CMSampleBufferGetOutputPresentationTimeStamp(sample.get()));
          const CMTime shown = CMSampleBufferGetOutputDuration(sample.get());
          found.times.push_back(time);
          end = std::max(end, time + (CMTIME_IS_NUMERIC(shown) ? CMTimeGetSeconds(shown) : 0));
        }
      }
    }
    std::ranges::sort(found.times);
    found.times.push_back(end);
    if (reading.failed())
      throw MediaError("the video cannot be read: " + described(reading.reader.error));
    if (found.frames == 0)
      throw MediaError("the video holds no frames");
    // The rate a constant-rate file states, and a variable-rate one's average;
    // the track's nominal rate only where its samples state no duration.
    const double seconds = CMTimeGetSeconds(duration);
    found.fps = seconds > 0 ? static_cast<double>(found.frames) / seconds : track.nominalFrameRate;
    if (!std::isfinite(found.fps) || found.fps <= 0)
      throw MediaError("the video states no frame rate");
    return found;
  }
}

void decode(const std::filesystem::path &path, std::span<const uint64_t> indices,
            const std::function<void(const Frame &)> &take, bool asShown) {
  if (indices.empty())
    return;
  @autoreleasepool {
    AVURLAsset *asset = openAsset(path);
    AVAssetTrack *track = videoTrack(asset);
    const Orientation orientation = Orientation::of(track.preferredTransform);
    NSMutableDictionary *settings =
        [@{(__bridge NSString *)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA)} mutableCopy];
    if (asShown && [track hasMediaCharacteristic:AVMediaCharacteristicContainsHDRVideo])
      settings[AVVideoColorPropertiesKey] = @{
        AVVideoColorPrimariesKey : AVVideoColorPrimaries_ITU_R_709_2,
        AVVideoTransferFunctionKey : AVVideoTransferFunction_IEC_sRGB,
        AVVideoYCbCrMatrixKey : AVVideoYCbCrMatrix_ITU_R_709_2,
      };
    Presentation presentation;
    if (asShown) {
      presentation = Presentation::of((__bridge CMVideoFormatDescriptionRef)track.formatDescriptions.firstObject);
      settings[(__bridge NSString *)kCVPixelBufferWidthKey] = @(presentation.width);
      settings[(__bridge NSString *)kCVPixelBufferHeightKey] = @(presentation.height);
    }
    const Reading reading(asset, track, settings);
    std::vector<uint8_t> rgb;
    size_t next = 0;
    for (uint64_t index = 0; next < indices.size();) {
      @autoreleasepool {
        const Sample sample([reading.output copyNextSampleBuffer]);
        if (!sample)
          break;
        CVImageBufferRef image = CMSampleBufferGetImageBuffer(sample.get());
        if (!image)
          continue;
        if (indices[next] != index++)
          continue;
        if (CVPixelBufferGetPixelFormatType(image) != kCVPixelFormatType_32BGRA ||
            CVPixelBufferLockBaseAddress(image, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess)
          throw MediaError("a frame of the video cannot be read");
        const size_t columns = CVPixelBufferGetWidth(image);
        const size_t rows = CVPixelBufferGetHeight(image);
        const size_t stride = CVPixelBufferGetBytesPerRow(image);
        const auto *bgra = static_cast<const uint8_t *>(CVPixelBufferGetBaseAddress(image));
        if (!bgra || stride < columns * 4) {
          CVPixelBufferUnlockBaseAddress(image, kCVPixelBufferLock_ReadOnly);
          throw MediaError("a frame of the video cannot be read");
        }
        const auto at = [](double share, size_t side) {
          return static_cast<size_t>(std::llround(share * static_cast<double>(side)));
        };
        const size_t left = at(presentation.left, columns), width = at(presentation.right, columns) - left;
        const size_t top = at(presentation.top, rows), height = at(presentation.bottom, rows) - top;
        const size_t shownWidth = orientation.turned() ? height : width;
        rgb.resize(width * height * 3);
        for (size_t y = 0; y < height; ++y) {
          const uint8_t *row = bgra + (top + y) * stride + left * 4;
          for (size_t x = 0; x < width; ++x) {
            const size_t shownX = along(orientation.a, x, width) + along(orientation.c, y, height);
            const size_t shownY = along(orientation.b, x, width) + along(orientation.d, y, height);
            uint8_t *pixel = rgb.data() + (shownY * shownWidth + shownX) * 3;
            pixel[0] = row[x * 4 + 2];
            pixel[1] = row[x * 4 + 1];
            pixel[2] = row[x * 4];
          }
        }
        CVPixelBufferUnlockBaseAddress(image, kCVPixelBufferLock_ReadOnly);
        const Frame frame{static_cast<uint32_t>(shownWidth),
                          static_cast<uint32_t>(orientation.turned() ? width : height), rgb};
        for (const uint64_t wanted = indices[next]; next < indices.size() && indices[next] == wanted; ++next)
          take(frame);
      }
    }
    const bool failed = reading.failed();
    [reading.reader cancelReading];
    if (next < indices.size())
      throw MediaError(failed ? "the video cannot be decoded: " + described(reading.reader.error)
                              : "the video ends before frame " + std::to_string(indices[next]));
  }
}

Sound sound(const std::filesystem::path &path, uint32_t rate, uint64_t count, bool counted) {
  @autoreleasepool {
    AVURLAsset *asset = openAsset(path);
    AVAssetTrack *track = firstTrack(asset, AVMediaTypeAudio);
    Sound found;
    if (!track)
      return found;
    // As long as `count` last, and a second more, which the last of those are made
    // from too.
    const double seconds = static_cast<double>(count) / rate + 1;
    const Reading reading(asset, track, @{
      AVFormatIDKey : @(kAudioFormatLinearPCM),
      AVNumberOfChannelsKey : @2,
      AVLinearPCMBitDepthKey : @32,
      AVLinearPCMIsFloatKey : @YES,
      AVLinearPCMIsBigEndianKey : @NO,
      AVLinearPCMIsNonInterleaved : @NO,
    }, counted ? kCMTimePositiveInfinity : CMTimeMakeWithSeconds(seconds, NSEC_PER_SEC));
    // The rate it was recorded at.
    double own = rate;
    uint64_t length = 0;
    while (true) {
      @autoreleasepool {
        const Sample sample([reading.output copyNextSampleBuffer]);
        if (!sample)
          break;
        if (length == 0)
          own = CMAudioFormatDescriptionGetStreamBasicDescription(CMSampleBufferGetFormatDescription(sample.get()))
                    ->mSampleRate;
        const uint64_t read = static_cast<uint64_t>(CMSampleBufferGetNumSamples(sample.get())), held = length;
        length += read;
        if (held >= seconds * own)
          continue;
        found.samples.resize(2 * length);
        CMBlockBufferRef data = CMSampleBufferGetDataBuffer(sample.get());
        if (!data || CMBlockBufferCopyDataBytes(data, 0, read * 2 * sizeof(float), &found.samples[2 * held]) !=
                         kCMBlockBufferNoErr)
          throw MediaError("the sound cannot be read");
      }
    }
    if (reading.failed())
      throw MediaError("the sound cannot be decoded: " + described(reading.reader.error));
    found.length = static_cast<uint64_t>(std::llround(static_cast<double>(length) * rate / own));
    found.samples = atRate(found.samples, own, rate);
    if (found.samples.size() / 2 > count)
      found.samples.resize(2 * count);
    return found;
  }
}

} // namespace splash::media
