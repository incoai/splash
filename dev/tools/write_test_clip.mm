// Writes a clip of drawn frames (TestClip.hpp) to ask a model about a video:
// a red circle crossing from left to right and the seconds (or frames)
// counted in large digits, by default 8 seconds of 640 x 360 at 10 frames a
// second in H.264; or played backwards (--direction backward), the circle
// crossing from right to left and the digits counting down.
//
//   write-test-clip OUTPUT.mp4|OUTPUT.mov [--codec h264|hevc] [--size WIDTHxHEIGHT]
//       [--fps FPS] [--seconds SECONDS] [--count seconds|frames] [--turns QUARTER_TURNS]
//       [--direction forward|backward]

#include "tools/TestClip.hpp"

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <string_view>

namespace {

uint32_t number(std::string_view text, std::string_view option) {
  uint32_t value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc() || end != text.data() + text.size())
    throw std::runtime_error(std::string(option) + " takes a whole number, not " + std::string(text));
  return value;
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc < 2 || argc % 2 != 0)
        throw std::runtime_error("usage: write-test-clip OUTPUT [--codec h264|hevc] [--size WIDTHxHEIGHT] "
                                 "[--fps FPS] [--seconds SECONDS] [--count seconds|frames] [--turns QUARTER_TURNS] "
                                 "[--direction forward|backward]");
      splash::test::TestClip clip;
      clip.path = argv[1];
      clip.width = 640;
      clip.height = 360;
      uint32_t seconds = 8;
      for (int index = 2; index < argc; index += 2) {
        const std::string_view option = argv[index], value = argv[index + 1];
        if (option == "--codec" && (value == "h264" || value == "hevc")) {
          clip.codec = value == "h264" ? AVVideoCodecTypeH264 : AVVideoCodecTypeHEVC;
        } else if (option == "--size" && value.find('x') != std::string_view::npos) {
          clip.width = number(value.substr(0, value.find('x')), option);
          clip.height = number(value.substr(value.find('x') + 1), option);
        } else if (option == "--fps") {
          clip.fps = number(value, option);
        } else if (option == "--seconds") {
          seconds = number(value, option);
        } else if (option == "--count" && (value == "seconds" || value == "frames")) {
          clip.countsFrames = value == "frames";
        } else if (option == "--turns") {
          clip.quarterTurns = number(value, option);
        } else if (option == "--direction" && (value == "forward" || value == "backward")) {
          clip.reversed = value == "backward";
        } else {
          throw std::runtime_error("unknown option " + std::string(option) + " " + std::string(value));
        }
      }
      if (!clip.width || !clip.height || !clip.fps || !seconds)
        throw std::runtime_error("a clip has a size, a rate and a length");
      clip.frames = clip.fps * seconds;
      splash::test::writeTestClip(clip);
      std::printf("%s: %u frames of %u x %u at %u fps\n", clip.path.c_str(), clip.frames, clip.width, clip.height,
                  clip.fps);
      return EXIT_SUCCESS;
    } catch (const std::exception &error) {
      std::fprintf(stderr, "error: %s\n", error.what());
      return EXIT_FAILURE;
    }
  }
}
