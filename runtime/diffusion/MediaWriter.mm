#include "diffusion/MediaWriter.hpp"

#include "diffusion/Latent.hpp"

#import <AVFoundation/AVFoundation.h>
#import <ImageIO/ImageIO.h>
#import <VideoToolbox/VideoToolbox.h>

#include <strings.h>

#include <chrono>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>

namespace splash::diffusion {
namespace {

// The encoder's constant quality, 0 to 1: at 0.8 the luma of a detailed scene
// comes back at 48 dB, and looks the same enlarged four times.
constexpr float kVideoQuality = 0.8f;
// The most the AAC encoder takes of stereo sound at 32 kHz.
constexpr uint32_t kSoundBitRate = 192'000;

// A Core Foundation object, released with this.
struct Release final {
  void operator()(CFTypeRef object) const noexcept { CFRelease(object); }
};
template <class Reference> using Owned = std::unique_ptr<std::remove_pointer_t<Reference>, Release>;

// Where a writer fills its file, with whatever the encoder keeps meanwhile: a
// directory among macOS's temporary items on the output's volume, so that a
// kill leaves nothing beside the output. The file goes from there to the
// output's name, and what remains with this.
class Draft final {
public:
  // The output's folder by its own path: of a link to it, Foundation would take
  // the link's volume, from which no rename reaches the folder's.
  explicit Draft(const std::filesystem::path &output)
      : output_(std::filesystem::weakly_canonical(output.parent_path()) / output.filename()) {
    NSError *error = nil;
    NSURL *directory = [NSFileManager.defaultManager URLForDirectory:NSItemReplacementDirectory
                                                            inDomain:NSUserDomainMask
                                                   appropriateForURL:[NSURL fileURLWithPath:@(output_.c_str())]
                                                              create:YES
                                                               error:&error];
    if (!directory) throw failure(error);
    directory_ = directory.fileSystemRepresentation;
  }
  ~Draft() {
    std::error_code ignored;
    std::filesystem::remove_all(directory_, ignored);
  }
  Draft(const Draft &) = delete;
  Draft &operator=(const Draft &) = delete;

  [[nodiscard]] NSURL *url() const { return [NSURL fileURLWithPath:@(file().c_str()) isDirectory:NO]; }
  void publish() const { std::filesystem::rename(file(), output_); }
  [[nodiscard]] std::runtime_error failure(NSError *error) const {
    const char *reason = error.localizedDescription.UTF8String;
    return std::runtime_error("cannot write " + output_.string() + (reason ? std::string(": ") + reason : ""));
  }

private:
  // By a name of its own: the video's writer adds to it, which the output's may have no room for.
  [[nodiscard]] std::filesystem::path file() const { return directory_ / ("output" + output_.extension().string()); }
  std::filesystem::path output_, directory_;
};

class PictureWriter final : public MediaWriter {
public:
  PictureWriter(const std::filesystem::path &output, uint32_t width, uint32_t height)
      : draft_(output), width_(width), height_(height) {}

  void add(std::span<const uint8_t> pixels) override {
    const Owned<CGDataProviderRef> bytes(CGDataProviderCreateWithData(nullptr, pixels.data(), pixels.size(), nullptr));
    const Owned<CGColorSpaceRef> space(CGColorSpaceCreateWithName(kCGColorSpaceSRGB));
    const size_t line = pixels.size() / height_, channels = line / width_;
    const CGImageAlphaInfo alpha = channels == 4 ? kCGImageAlphaLast : kCGImageAlphaNone;
    const Owned<CGImageRef> image(CGImageCreate(width_, height_, 8, 8 * channels, line, space.get(),
                                                static_cast<CGBitmapInfo>(alpha), bytes.get(), nullptr, false,
                                                kCGRenderingIntentDefault));
    // Into memory: ImageIO tells no reason why it cannot write a file.
    NSMutableData *png = [NSMutableData data];
    const Owned<CGImageDestinationRef> destination(
        CGImageDestinationCreateWithData((__bridge CFMutableDataRef)png, CFSTR("public.png"), 1, nullptr));
    CGImageDestinationAddImage(destination.get(), image.get(), nullptr);
    NSError *error = nil;
    if (!CGImageDestinationFinalize(destination.get()) || ![png writeToURL:draft_.url() options:0 error:&error])
      throw draft_.failure(error);
  }
  void finish() override {}  // add() made the file whole
  void publish() override { draft_.publish(); }

private:
  Draft draft_;
  uint32_t width_, height_;
};

// Ten bits a value, since the 219 steps of eight-bit video are fewer than
// sRGB's 255 and band a smooth gradient. The transfer function is the frames'
// own: a player that manages colour would show a grey of 100 as 111 with that
// of BT.709.
NSDictionary *videoSettings(uint32_t width, uint32_t height) {
  return @{
    AVVideoCodecKey : AVVideoCodecTypeHEVC,
    AVVideoWidthKey : @(width),
    AVVideoHeightKey : @(height),
    AVVideoColorPropertiesKey : @{
      AVVideoColorPrimariesKey : AVVideoColorPrimaries_ITU_R_709_2,
      AVVideoTransferFunctionKey : AVVideoTransferFunction_IEC_sRGB,
      AVVideoYCbCrMatrixKey : AVVideoYCbCrMatrix_ITU_R_709_2,
    },
    AVVideoCompressionPropertiesKey : @{
      AVVideoProfileLevelKey : (__bridge NSString *)kVTProfileLevel_HEVC_Main10_AutoLevel,
      AVVideoQualityKey : @(kVideoQuality),
    },
  };
}

NSDictionary *soundSettings(uint32_t rate) {
  return @{
    AVFormatIDKey : @(kAudioFormatMPEG4AAC),
    AVSampleRateKey : @(rate),
    AVNumberOfChannelsKey : @2,
    AVEncoderBitRateKey : @(kSoundBitRate),
  };
}

// The sound as the one buffer it is written from.
Owned<CMSampleBufferRef> soundBuffer(const Sound &sound) {
  constexpr uint32_t pairBytes = 2 * sizeof(float);
  const AudioStreamBasicDescription layout{
      .mSampleRate = static_cast<double>(sound.rate),
      .mFormatID = kAudioFormatLinearPCM,
      .mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked,
      .mBytesPerPacket = pairBytes,
      .mFramesPerPacket = 1,
      .mBytesPerFrame = pairBytes,
      .mChannelsPerFrame = 2,
      .mBitsPerChannel = 8 * sizeof(float),
  };
  const size_t bytes = sound.samples.size_bytes();
  const auto check = [](OSStatus status) {
    if (status != noErr) throw std::runtime_error("cannot prepare the sound: error " + std::to_string(status));
  };
  CMAudioFormatDescriptionRef format = nullptr;
  check(CMAudioFormatDescriptionCreate(nullptr, &layout, 0, nullptr, 0, nullptr, nullptr, &format));
  const Owned<CMAudioFormatDescriptionRef> formatOwner(format);
  CMBlockBufferRef samples = nullptr;
  check(CMBlockBufferCreateWithMemoryBlock(nullptr, nullptr, bytes, nullptr, nullptr, 0, bytes,
                                           kCMBlockBufferAssureMemoryNowFlag, &samples));
  const Owned<CMBlockBufferRef> samplesOwner(samples);
  check(CMBlockBufferReplaceDataBytes(sound.samples.data(), samples, 0, bytes));
  CMSampleBufferRef buffer = nullptr;
  check(CMAudioSampleBufferCreateReadyWithPacketDescriptions(nullptr, samples, format,
                                                             static_cast<CMItemCount>(bytes / pairBytes), kCMTimeZero,
                                                             nullptr, &buffer));
  return Owned<CMSampleBufferRef>(buffer);
}

// Each method has an autorelease pool, so that the encoder goes with the writer:
// an M5 Pro has 32 in hardware, and past them macOS turns, untold, to one in
// software that loses far more.
class VideoWriter final : public MediaWriter {
public:
  VideoWriter(const std::filesystem::path &output, uint32_t width, uint32_t height, const Sound &sound)
      : draft_(output), width_(width), height_(height) {
    @autoreleasepool {
      NSError *error = nil;
      writer_ = [AVAssetWriter assetWriterWithURL:draft_.url() fileType:AVFileTypeMPEG4 error:&error];
      if (!writer_) throw draft_.failure(error);
      writer_.shouldOptimizeForNetworkUse = YES;  // the index before the media
      frames_ = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo
                                                   outputSettings:videoSettings(width, height)];
      adaptor_ = [AVAssetWriterInputPixelBufferAdaptor
          assetWriterInputPixelBufferAdaptorWithAssetWriterInput:frames_
                                     sourcePixelBufferAttributes:nil];
      [writer_ addInput:frames_];
      AVAssetWriterInput *track = nil;
      if (!sound.samples.empty()) {
        track = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeAudio
                                                   outputSettings:soundSettings(sound.rate)];
        [writer_ addInput:track];
      }
      if (![writer_ startWriting]) throw draft_.failure(writer_.error);
      [writer_ startSessionAtSourceTime:kCMTimeZero];
      if (track) {
        if (![track appendSampleBuffer:soundBuffer(sound).get()]) throw draft_.failure(writer_.error);
        [track markAsFinished];
      }
    }
  }
  ~VideoWriter() override {
    @autoreleasepool {
      [writer_ cancelWriting];
    }
  }

  void add(std::span<const uint8_t> rgb) override {
    @autoreleasepool {
      CVPixelBufferRef frame = nullptr;
      if (CVPixelBufferCreate(nullptr, width_, height_, kCVPixelFormatType_24RGB, nullptr, &frame) !=
          kCVReturnSuccess)
        throw std::bad_alloc();
      const Owned<CVPixelBufferRef> owner(frame);
      CVPixelBufferLockBaseAddress(frame, 0);
      auto *rows = static_cast<uint8_t *>(CVPixelBufferGetBaseAddress(frame));
      const size_t stride = CVPixelBufferGetBytesPerRow(frame), rowBytes = size_t{3} * width_;
      for (uint32_t y = 0; y < height_; ++y) std::memcpy(rows + y * stride, rgb.data() + y * rowBytes, rowBytes);
      CVPixelBufferUnlockBaseAddress(frame, 0);
      // A full queue has room again within milliseconds.
      while (!frames_.readyForMoreMediaData && writer_.status == AVAssetWriterStatusWriting)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      if (writer_.status != AVAssetWriterStatusWriting ||
          ![adaptor_ appendPixelBuffer:frame withPresentationTime:CMTimeMake(count_++, kVideoRate)])
        throw draft_.failure(writer_.error);
    }
  }

  void finish() override {
    @autoreleasepool {
      const dispatch_semaphore_t finished = dispatch_semaphore_create(0);
      [writer_ finishWritingWithCompletionHandler:^{
        dispatch_semaphore_signal(finished);
      }];
      dispatch_semaphore_wait(finished, DISPATCH_TIME_FOREVER);
      if (writer_.status != AVAssetWriterStatusCompleted) throw draft_.failure(writer_.error);
    }
  }
  void publish() override { draft_.publish(); }

private:
  Draft draft_;
  uint32_t width_, height_;
  int64_t count_ = 0;
  AVAssetWriter *writer_ = nil;
  AVAssetWriterInput *frames_ = nil;
  AVAssetWriterInputPixelBufferAdaptor *adaptor_ = nil;
};

} // namespace

std::unique_ptr<MediaWriter> MediaWriter::create(const std::filesystem::path &output, uint32_t width, uint32_t height,
                                                 const Sound &sound) {
  if (strcasecmp(output.extension().c_str(), ".png") == 0)
    return std::make_unique<PictureWriter>(output, width, height);
  return std::make_unique<VideoWriter>(output, width, height, sound);
}

} // namespace splash::diffusion
