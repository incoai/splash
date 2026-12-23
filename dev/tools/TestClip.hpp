#pragma once

// Short clips of drawn frames, written with AVFoundation's writer, for the
// video decoder's test (dev/tests/engine/media_reader_test.mm) and for
// asking a model about a video (write_test_clip.mm): on white, a red circle
// that crosses the frame from left to right over the clip, below it the
// second (or the frame) the frame shows in large black digits, counted from
// 0, and along its top edge the frame's index in eight black or white
// blocks, the highest bit at the left, which a test reads back from a
// decoded frame (clipFrameIndex). Nothing is random: the same clip writes
// the same frames.

#import <AVFoundation/AVFoundation.h>
#import <CoreText/CoreText.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>

namespace splash::test {

struct TestClip final {
  // MPEG-4, or QuickTime where the name ends in .mov.
  std::filesystem::path path;
  AVVideoCodecType codec = AVVideoCodecTypeH264;
  uint32_t width = 320;
  uint32_t height = 240;
  uint32_t fps = 10;
  uint32_t frames = 80;
  // From this frame on each lasts twice as long, as where a screen recording's
  // picture changes less often.
  uint32_t slowFrom = UINT32_MAX;
  // The track's transform: its frames shown turned clockwise by this many
  // quarter turns, as a phone held upright stores them.
  uint32_t quarterTurns = 0;
  // The digits count frames rather than seconds.
  bool countsFrames = false;
  // Its scene played backwards: the circle crossing from right to left and
  // the digits counting down; the index blocks still count its frames up.
  bool reversed = false;
  // In HDR as a phone's: HLG.
  bool hdr = false;
  // The width of a pixel as a player shows it over its height, and the size of
  // the part it shows (the clean aperture), in the middle of the frame, if not all.
  CMVideoDimensions pixelAspect{1, 1};
  CMVideoDimensions aperture{0, 0};
};

// When a frame is shown, in frames of the clip's rate.
inline uint32_t clipFrameTime(const TestClip &clip, uint32_t frame) {
  return frame + (frame > clip.slowFrom ? frame - clip.slowFrom : 0);
}

// The blocks of a frame's index fill the top tenth of the frame.
inline constexpr uint32_t kClipIndexBits = 8;

inline void drawClipFrame(CGContextRef context, const TestClip &clip, uint32_t frame) {
  const CGFloat width = clip.width, height = clip.height;
  // Drawn top down, text upright.
  CGContextTranslateCTM(context, 0, height);
  CGContextScaleCTM(context, 1, -1);
  CGContextSetTextMatrix(context, CGAffineTransformMakeScale(1, -1));
  CGContextSetRGBFillColor(context, 1, 1, 1, 1);
  CGContextFillRect(context, CGRectMake(0, 0, width, height));
  const CGFloat strip = std::floor(height / 10);
  for (uint32_t bit = 0; bit < kClipIndexBits; ++bit) {
    const bool set = (frame >> (kClipIndexBits - 1 - bit)) & 1;
    const CGFloat left = std::floor(width * bit / kClipIndexBits);
    const CGFloat right = std::floor(width * (bit + 1) / kClipIndexBits);
    CGContextSetGrayFillColor(context, set ? 1 : 0, 1);
    CGContextFillRect(context, CGRectMake(left, 0, right - left, strip));
  }
  const CGFloat radius = height / 8;
  const uint32_t shown = clip.reversed ? clip.frames - 1 - frame : frame;
  const CGFloat progress = clip.frames > 1 ? CGFloat(shown) / (clip.frames - 1) : 0;
  const CGFloat x = radius + (width - 2 * radius) * progress;
  CGContextSetRGBFillColor(context, 1, 0, 0, 1);
  CGContextFillEllipseInRect(context, CGRectMake(x - radius, height * 0.35 - radius, 2 * radius, 2 * radius));
  const std::string digits = std::to_string(clip.countsFrames ? shown : shown / clip.fps);
  CTFontRef font = CTFontCreateWithName(CFSTR("Helvetica-Bold"), height * 0.3, nullptr);
  CGColorRef black = CGColorCreateGenericGray(0, 1);
  NSDictionary *attributes = @{(__bridge NSString *)kCTFontAttributeName : (__bridge id)font,
                               (__bridge NSString *)kCTForegroundColorAttributeName : (__bridge id)black};
  NSAttributedString *text = [[NSAttributedString alloc] initWithString:@(digits.c_str()) attributes:attributes];
  CTLineRef line = CTLineCreateWithAttributedString((__bridge CFAttributedStringRef)text);
  const CGRect bounds = CTLineGetImageBounds(line, context);
  CGContextSetTextPosition(context, (width - bounds.size.width) / 2 - bounds.origin.x, height * 0.9);
  CTLineDraw(line, context);
  CFRelease(line);
  CGColorRelease(black);
  CFRelease(font);
}

inline void writeTestClip(const TestClip &clip) {
  NSURL *url = [NSURL fileURLWithPath:@(clip.path.c_str()) isDirectory:NO];
  [NSFileManager.defaultManager removeItemAtURL:url error:nil];
  NSError *error = nil;
  const AVFileType type = clip.path.extension() == ".mov" ? AVFileTypeQuickTimeMovie : AVFileTypeMPEG4;
  AVAssetWriter *writer = [AVAssetWriter assetWriterWithURL:url fileType:type error:&error];
  if (!writer)
    throw std::runtime_error("cannot write " + clip.path.string() + ": " + error.localizedDescription.UTF8String);
  NSDictionary *compression = @{
    AVVideoMaxKeyFrameIntervalKey : @30,
    // Frames stored out of presentation order, as most cameras' are.
    AVVideoAllowFrameReorderingKey : @YES,
  };
  NSMutableDictionary *settings = [@{
    AVVideoCodecKey : clip.codec,
    AVVideoWidthKey : @(clip.width),
    AVVideoHeightKey : @(clip.height),
    AVVideoCompressionPropertiesKey : compression,
  } mutableCopy];
  if (clip.hdr)
    settings[AVVideoColorPropertiesKey] = @{
      AVVideoColorPrimariesKey : AVVideoColorPrimaries_ITU_R_2020,
      AVVideoTransferFunctionKey : AVVideoTransferFunction_ITU_R_2100_HLG,
      AVVideoYCbCrMatrixKey : AVVideoYCbCrMatrix_ITU_R_2020,
    };
  if (clip.pixelAspect.width != clip.pixelAspect.height)
    settings[AVVideoPixelAspectRatioKey] = @{
      AVVideoPixelAspectRatioHorizontalSpacingKey : @(clip.pixelAspect.width),
      AVVideoPixelAspectRatioVerticalSpacingKey : @(clip.pixelAspect.height),
    };
  if (clip.aperture.width)
    settings[AVVideoCleanApertureKey] = @{
      AVVideoCleanApertureWidthKey : @(clip.aperture.width),
      AVVideoCleanApertureHeightKey : @(clip.aperture.height),
      AVVideoCleanApertureHorizontalOffsetKey : @0,
      AVVideoCleanApertureVerticalOffsetKey : @0,
    };
  AVAssetWriterInput *input = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo
                                                                 outputSettings:settings];
  input.expectsMediaDataInRealTime = NO;
  const CGFloat width = clip.width, height = clip.height;
  switch (clip.quarterTurns % 4) {
  case 1:
    input.transform = CGAffineTransformMake(0, 1, -1, 0, height, 0);
    break;
  case 2:
    input.transform = CGAffineTransformMake(-1, 0, 0, -1, width, height);
    break;
  case 3:
    input.transform = CGAffineTransformMake(0, -1, 1, 0, 0, width);
    break;
  default:
    break;
  }
  AVAssetWriterInputPixelBufferAdaptor *adaptor =
      [AVAssetWriterInputPixelBufferAdaptor assetWriterInputPixelBufferAdaptorWithAssetWriterInput:input
                                                                       sourcePixelBufferAttributes:nil];
  [writer addInput:input];
  if (![writer startWriting])
    throw std::runtime_error("cannot write " + clip.path.string() + ": " +
                             writer.error.localizedDescription.UTF8String);
  [writer startSessionAtSourceTime:kCMTimeZero];
  // Each frame is a buffer of its own, not one from the adaptor's pool: the
  // writer manages that pool on its own queues, so a pool read from here can
  // be released under the caller (a crash in CoreVideo) or fail to make a
  // buffer.
  NSDictionary *frameAttributes = @{(__bridge NSString *)kCVPixelBufferIOSurfacePropertiesKey : @{}};
  CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
  for (uint32_t frame = 0; frame < clip.frames; ++frame) {
    while (!input.readyForMoreMediaData && writer.status == AVAssetWriterStatusWriting)
      [NSThread sleepForTimeInterval:0.001];
    if (writer.status != AVAssetWriterStatusWriting)
      throw std::runtime_error("cannot write a frame of " + clip.path.string() + ": " +
                               writer.error.localizedDescription.UTF8String);
    CVPixelBufferRef buffer = nullptr;
    if (CVPixelBufferCreate(kCFAllocatorDefault, clip.width, clip.height, kCVPixelFormatType_32BGRA,
                            (__bridge CFDictionaryRef)frameAttributes, &buffer) != kCVReturnSuccess)
      throw std::runtime_error("cannot make a frame of " + clip.path.string());
    CVPixelBufferLockBaseAddress(buffer, 0);
    CGContextRef context = CGBitmapContextCreate(
        CVPixelBufferGetBaseAddress(buffer), clip.width, clip.height, 8, CVPixelBufferGetBytesPerRow(buffer), space,
        static_cast<CGBitmapInfo>(kCGImageAlphaPremultipliedFirst) | CGBitmapInfo(kCGBitmapByteOrder32Little));
    drawClipFrame(context, clip, frame);
    CGContextRelease(context);
    CVPixelBufferUnlockBaseAddress(buffer, 0);
    const bool appended = [adaptor appendPixelBuffer:buffer withPresentationTime:CMTimeMake(clipFrameTime(clip, frame), clip.fps)];
    CVPixelBufferRelease(buffer);
    if (!appended)
      throw std::runtime_error("cannot write a frame of " + clip.path.string() + ": " +
                               writer.error.localizedDescription.UTF8String);
  }
  CGColorSpaceRelease(space);
  [input markAsFinished];
  dispatch_semaphore_t finished = dispatch_semaphore_create(0);
  [writer finishWritingWithCompletionHandler:^{
    dispatch_semaphore_signal(finished);
  }];
  dispatch_semaphore_wait(finished, DISPATCH_TIME_FOREVER);
  if (writer.status != AVAssetWriterStatusCompleted)
    throw std::runtime_error("cannot finish " + clip.path.string() + ": " +
                             writer.error.localizedDescription.UTF8String);
}

// A copy of the clip at `source` that shows `range` of it alone, its samples
// as stored, as a passthrough trim (QuickTime's Trim) keeps them: from the
// key frame before the range on, the frames before and after it behind the
// track's edit, which a reader marks not to be shown.
inline void trimTestClip(const std::filesystem::path &source, const std::filesystem::path &destination,
                         CMTimeRange range) {
  NSURL *url = [NSURL fileURLWithPath:@(destination.c_str()) isDirectory:NO];
  [NSFileManager.defaultManager removeItemAtURL:url error:nil];
  NSError *error = nil;
  AVMutableMovie *movie = [AVMutableMovie movieWithSettingsFromMovie:nil options:nil error:&error];
  movie.defaultMediaDataStorage = [[AVMediaDataStorage alloc] initWithURL:url options:nil];
  AVURLAsset *asset = [AVURLAsset URLAssetWithURL:[NSURL fileURLWithPath:@(source.c_str()) isDirectory:NO]
                                          options:@{AVURLAssetPreferPreciseDurationAndTimingKey : @YES}];
  if (!movie || ![movie insertTimeRange:range ofAsset:asset atTime:kCMTimeZero copySampleData:YES error:&error] ||
      ![movie writeMovieHeaderToURL:url
                           fileType:AVFileTypeQuickTimeMovie
                            options:AVMovieWritingAddMovieHeaderToDestination
                              error:&error])
    throw std::runtime_error("cannot trim " + source.string() + ": " + error.localizedDescription.UTF8String);
}

// The index the blocks along the top of an upright frame of a clip hold, read
// at each block's centre: RGB rows of `width` pixels.
inline uint32_t clipFrameIndex(std::span<const uint8_t> rgb, uint32_t width, uint32_t height) {
  uint32_t index = 0;
  const uint32_t y = height / 20;
  for (uint32_t bit = 0; bit < kClipIndexBits; ++bit) {
    const uint32_t x = (2 * bit + 1) * width / (2 * kClipIndexBits);
    const uint8_t *pixel = rgb.data() + (size_t(y) * width + x) * 3;
    const bool set = (pixel[0] + pixel[1] + pixel[2]) > 3 * 128;
    index = index << 1 | (set ? 1 : 0);
  }
  return index;
}

} // namespace splash::test
