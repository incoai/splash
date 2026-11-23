// MiniMax-H3-Image request inputs on the CPU (video/image): the schedule an installer manifest gives the engine and
// the manifests it refuses, and what a seed means, the CPU torch noise of TorchGenerator(seed), each against the
// fixture the H3 Image CPU reference wrote (dev/tests/fixtures/h3_image/request.txt), whose noise equals torch's.
#include "TestChecks.hpp"
#include "video/image/ImageSchedule.hpp"
#include "video/image/TorchGenerator.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <unistd.h>

#include <bit>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

using splash::test::rejects;
using splash::test::require;
using namespace splash::video::image;

using Fields = std::vector<std::string>;

// The fixture's lines, by their first word, each its following words.
std::map<std::string, std::vector<Fields>> readFixture(const char *path) {
  std::ifstream file(path);
  require(bool(file), std::string("cannot read ") + path);
  std::map<std::string, std::vector<Fields>> out;
  std::string line;
  while (std::getline(file, line)) {
    if (line.empty() || line.front() == '#') continue;
    std::istringstream words(line);
    std::string name, word;
    words >> name;
    Fields fields;
    while (words >> word) fields.push_back(word);
    out[name].push_back(fields);
  }
  return out;
}

const Fields &only(const std::map<std::string, std::vector<Fields>> &fixture, const std::string &name) {
  const auto found = fixture.find(name);
  require(found != fixture.end() && found->second.size() == 1, "the fixture has no single " + name + " line");
  return found->second.front();
}

const std::vector<Fields> &all(const std::map<std::string, std::vector<Fields>> &fixture, const std::string &name) {
  const auto found = fixture.find(name);
  require(found != fixture.end() && !found->second.empty(), "the fixture has no " + name + " lines");
  return found->second;
}

std::string sha256(const void *data, size_t bytes) {
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(data, static_cast<CC_LONG>(bytes), digest);
  std::string hex;
  char byte[3];
  for (unsigned char d : digest) {
    std::snprintf(byte, sizeof byte, "%02x", d);
    hex += byte;
  }
  return hex;
}

template <class T> std::string sha256(const std::vector<T> &values) {
  return sha256(values.data(), values.size() * sizeof(T));
}

std::string hexBits(float value) {
  char text[9];
  std::snprintf(text, sizeof text, "%08x", std::bit_cast<uint32_t>(value));
  return text;
}

void requireBits(const std::vector<float> &values, const Fields &bits, const std::string &what) {
  require(values.size() == bits.size(), what + ": " + std::to_string(values.size()) + " values, not " +
                                            std::to_string(bits.size()));
  for (size_t i = 0; i < values.size(); ++i)
    require(hexBits(values[i]) == bits[i], what + " " + std::to_string(i) + ": " + hexBits(values[i]) + ", not " +
                                               bits[i]);
}

// The schedule of a manifest written the installer's way holds the reference's sigma bits; a manifest of another
// sampler, of steps other than its grid's, or of a boolean sigma is refused.
void checkSchedule(const std::map<std::string, std::vector<Fields>> &fixture) {
  const Fields &sigmas = only(fixture, "sample_sigmas"), &table = only(fixture, "table_timesteps");
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() / ("image-request-test-" + std::to_string(getpid()));
  std::filesystem::create_directories(dir);
  auto writeManifest = [&](const std::string &sampler, int32_t steps) {
    std::string sigmaList, tableList;
    for (const std::string &word : sigmas) sigmaList += (sigmaList.empty() ? "" : ", ") + word;
    for (const std::string &word : table) tableList += (tableList.empty() ? "" : ", ") + word;
    std::ofstream out(dir / "manifest.json");
    out << "{\"format\": \"h3-w8a8-fasth3-v1\", \"image\": {\"steps\": " << steps << ", \"sigmas\": [" << sigmaList
        << "], \"sampler\": \"" << sampler << "\", \"adaln\": {\"file\": \"adaln.safetensors\", \"timesteps\": ["
        << tableList << "], \"reference_timestep\": " << only(fixture, "reference_timestep").at(0) << "}}}\n";
  };
  writeManifest("euler-velocity", 6);
  const ImageSchedule read = ImageSchedule::fromManifest(dir.string());
  require(read.steps() == 6, "the manifest's schedule is not of 6 steps");
  requireBits(read.sigmas, only(fixture, "sigma_bits"), "manifest sigma");
  writeManifest("euler", 6);
  rejects([&] { (void)ImageSchedule::fromManifest(dir.string()); }, "euler-velocity", "an x0 sampler was taken");
  writeManifest("euler-velocity", 8);
  rejects([&] { (void)ImageSchedule::fromManifest(dir.string()); }, "image.steps", "8 steps of 6 sigmas were taken");
  {
    // true would read as 1, and [1, 0] with a table of [0] and the reference's row would make a valid schedule.
    std::ofstream out(dir / "manifest.json");
    out << "{\"format\": \"h3-w8a8-fasth3-v1\", \"image\": {\"steps\": 1, \"sigmas\": [true, 0], \"sampler\": "
           "\"euler-velocity\", \"adaln\": {\"file\": \"adaln.safetensors\", \"timesteps\": [0, "
        << only(fixture, "reference_timestep").at(0) << "], \"reference_timestep\": "
        << only(fixture, "reference_timestep").at(0) << "}}}\n";
  }
  rejects([&] { (void)ImageSchedule::fromManifest(dir.string()); }, "no number", "a boolean sigma was taken");
  std::filesystem::remove_all(dir);
}

// What a seed means: TorchGenerator(seed)'s draws equal torch.randn of a fresh CPU generator of that seed.
void checkNoise(const std::map<std::string, std::vector<Fields>> &fixture) {
  for (const Fields &line : all(fixture, "noise")) {
    const uint64_t seed = uint64_t(std::stoull(line.at(0)));
    const size_t count = size_t(std::stoull(line.at(1)));
    std::vector<float> noise(count);
    TorchGenerator(seed).randn(count, noise.data());
    require(sha256(noise) == line.at(2) && hexBits(noise.front()) == line.at(3) && hexBits(noise.back()) == line.at(4),
            "seed " + line.at(0) + " count " + line.at(1) + ": noise differs from torch's");
  }
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " request.txt\n";
    return 2;
  }
  try {
    const auto fixture = readFixture(argv[1]);
    checkSchedule(fixture);
    checkNoise(fixture);
    std::cout << "image_request_test: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "image_request_test: FAIL: " << error.what() << '\n';
    return 1;
  }
}
