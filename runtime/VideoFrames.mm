#include "VideoFrames.hpp"

#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>

#include <cmath>
#include <string>
#include <vector>

namespace splash::video {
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

// The file's first video track, with its transform loaded. AVFoundation
// loads both asynchronously; the decoder has nothing else to do meanwhile.
AVAssetTrack *videoTrack(AVURLAsset *asset) {
  __block NSArray<AVAssetTrack *> *tracks = nil;
  __block NSError *failure = nil;
  dispatch_semaphore_t loaded = dispatch_semaphore_create(0);
  [asset loadTracksWithMediaType:AVMediaTypeVideo
               completionHandler:^(NSArray<AVAssetTrack *> *found, NSError *error) {
                 tracks = found;
                 failure = error;
                 dispatch_semaphore_signal(loaded);
               }];
  dispatch_semaphore_wait(loaded, DISPATCH_TIME_FOREVER);
  if (failure)
    throw VideoError("the file cannot be read as a video: " + described(failure));
  if (tracks.count == 0)
    throw VideoError("the file holds no video track");
  AVAssetTrack *track = tracks.firstObject;
  NSArray<NSString *> *keys = @[ @"preferredTransform", @"nominalFrameRate" ];
  [track loadValuesAsynchronouslyForKeys:keys
                       completionHandler:^{
                         dispatch_semaphore_signal(loaded);
                       }];
  dispatch_semaphore_wait(loaded, DISPATCH_TIME_FOREVER);
  for (NSString *key in keys) {
    NSError *error = nil;
    if ([track statusOfValueForKey:key error:&error] != AVKeyValueStatusLoaded)
      throw VideoError("the video track cannot be read: " + described(error));
  }
  return track;
}

AVURLAsset *openAsset(const std::filesystem::path &path) {
  NSURL *url = [NSURL fileURLWithPath:@(path.c_str()) isDirectory:NO];
  // Precise timing reads the sample table, not an estimate from the header.
  return [AVURLAsset URLAssetWithURL:url options:@{AVURLAssetPreferPreciseDurationAndTimingKey : @YES}];
}

// A reader of a track's samples as stored (settings nil) or decoded to them.
struct Reading final {
  AVAssetReader *reader = nil;
  AVAssetReaderTrackOutput *output = nil;

  Reading(AVURLAsset *asset, AVAssetTrack *track, NSDictionary *settings) {
    NSError *error = nil;
    reader = [[AVAssetReader alloc] initWithAsset:asset error:&error];
    if (!reader)
      throw VideoError("the file cannot be read as a video: " + described(error));
    output = [AVAssetReaderTrackOutput assetReaderTrackOutputWithTrack:track outputSettings:settings];
    output.alwaysCopiesSampleData = NO;
    if (![reader canAddOutput:output])
      throw VideoError("the video track cannot be decoded");
    [reader addOutput:output];
    if (![reader startReading])
      throw VideoError("the video cannot be decoded: " + described(reader.error));
  }

  [[nodiscard]] bool failed() const { return reader.status == AVAssetReaderStatusFailed; }
};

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
      throw VideoError("the video track's transform is not a rotation by quarter turns or a mirror");
    return orientation;
  }

  [[nodiscard]] bool turned() const noexcept { return a == 0; }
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
        }
      }
    }
    if (reading.failed())
      throw VideoError("the video cannot be read: " + described(reading.reader.error));
    if (found.frames == 0)
      throw VideoError("the video holds no frames");
    // The rate a constant-rate file states, and a variable-rate one's average;
    // the track's nominal rate only where its samples state no duration.
    const double seconds = CMTimeGetSeconds(duration);
    found.fps = seconds > 0 ? static_cast<double>(found.frames) / seconds : track.nominalFrameRate;
    if (!std::isfinite(found.fps) || found.fps <= 0)
      throw VideoError("the video states no frame rate");
    return found;
  }
}

void decode(const std::filesystem::path &path, std::span<const uint64_t> indices,
            const std::function<void(const Frame &)> &take) {
  if (indices.empty())
    return;
  @autoreleasepool {
    AVURLAsset *asset = openAsset(path);
    AVAssetTrack *track = videoTrack(asset);
    const Orientation orientation = Orientation::of(track.preferredTransform);
    const Reading reading(asset, track,
                          @{(__bridge NSString *)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA)});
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
          throw VideoError("a frame of the video cannot be read");
        const size_t width = CVPixelBufferGetWidth(image);
        const size_t height = CVPixelBufferGetHeight(image);
        const size_t stride = CVPixelBufferGetBytesPerRow(image);
        const auto *bgra = static_cast<const uint8_t *>(CVPixelBufferGetBaseAddress(image));
        if (!bgra || stride < width * 4) {
          CVPixelBufferUnlockBaseAddress(image, kCVPixelBufferLock_ReadOnly);
          throw VideoError("a frame of the video cannot be read");
        }
        const size_t shownWidth = orientation.turned() ? height : width;
        rgb.resize(width * height * 3);
        for (size_t y = 0; y < height; ++y) {
          const uint8_t *row = bgra + y * stride;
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
        const Frame frame{CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sample.get())),
                          static_cast<uint32_t>(shownWidth),
                          static_cast<uint32_t>(orientation.turned() ? width : height), rgb};
        for (const uint64_t wanted = indices[next]; next < indices.size() && indices[next] == wanted; ++next)
          take(frame);
      }
    }
    const bool failed = reading.failed();
    [reading.reader cancelReading];
    if (next < indices.size())
      throw VideoError(failed ? "the video cannot be decoded: " + described(reading.reader.error)
                              : "the video ends before frame " + std::to_string(indices[next]));
  }
}

} // namespace splash::video
