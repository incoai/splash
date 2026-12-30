#include "ops/AneLayers.hpp"

#include "metal/CommandGraph.hpp"
#include "ops/Linear.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace splash::ops {
namespace {

using ane_products::Constant;
using ane_products::Product;

constexpr uint32_t kUnit = ANE_FFN_INTERMEDIATE_BLOCK;
constexpr std::string_view kVersion = "ane-layers-2";
constexpr const char *kKeyPrefix = "layers-";
constexpr size_t kLayerName = 27;

class Descriptor final {
public:
  explicit Descriptor(int value = -1) noexcept : value_(value) {}
  Descriptor(Descriptor &&other) noexcept : value_(other.release()) {}
  ~Descriptor() {
    if (value_ >= 0) ::close(value_);
  }
  Descriptor(const Descriptor &) = delete;
  Descriptor &operator=(const Descriptor &) = delete;
  Descriptor &operator=(Descriptor &&) = delete;
  [[nodiscard]] int get() const noexcept { return value_; }
  [[nodiscard]] int release() noexcept { return std::exchange(value_, -1); }

private:
  int value_;
};

struct FileIdentity final {
  std::string name;
  dev_t device = 0;
  ino_t inode = 0;
};

struct LayerEntries final {
  std::vector<std::string> programs;
  std::vector<std::string> partialOrEmptyPrograms;
  std::vector<FileIdentity> scales;
  bool hasScaleEntry = false;
};

std::filesystem::path normalizedRootPath(const std::filesystem::path &path) {
  std::string text = path.string();
  for (;;) {
    while (text.size() > 1 && text.back() == '/') text.pop_back();
    if (text.size() > 2 && text.ends_with("/.")) text.resize(text.size() - 2);
    else if (text == "/.") return "/";
    else break;
  }
  return text;
}

std::optional<Descriptor> openDirectoryNoFollow(const std::filesystem::path &path) {
  if (path.empty()) return std::nullopt;
  const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) return std::nullopt;
  return Descriptor(fd);
}

void writeScaleFile(int directory, std::string_view filename, const void *contents, size_t bytes) {
  const std::string file(filename), partial = file + "." + std::to_string(getpid());
  struct stat status {};
  const int inspected = ::fstatat(directory, file.c_str(), &status, AT_SYMLINK_NOFOLLOW);
  if (inspected == 0 && !S_ISREG(status.st_mode)) throw std::runtime_error("refusing non-file layer scales");
  if (inspected != 0 && errno != ENOENT) throw std::runtime_error("unable to inspect layer scales");
  const int raw = ::openat(directory, partial.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
  if (raw < 0) throw std::runtime_error("unable to create temporary layer scales");
  Descriptor output(raw);
  size_t written = 0;
  while (written < bytes) {
    const ssize_t count = ::write(output.get(), static_cast<const uint8_t *>(contents) + written, bytes - written);
    if (count < 0 && errno == EINTR) continue;
    if (count <= 0) {
      ::unlinkat(directory, partial.c_str(), 0);
      throw std::runtime_error("unable to write layer scales");
    }
    written += static_cast<size_t>(count);
  }
  if (::fsync(output.get()) != 0 || ::renameat(directory, partial.c_str(), directory, file.c_str()) != 0) {
    ::unlinkat(directory, partial.c_str(), 0);
    throw std::runtime_error("unable to install layer scales");
  }
}

bool sameFile(int dirFd, const FileIdentity &file) noexcept {
  struct stat current {};
  return ::fstatat(dirFd, file.name.c_str(), &current, AT_SYMLINK_NOFOLLOW) == 0 &&
         S_ISREG(current.st_mode) && current.st_dev == file.device && current.st_ino == file.inode;
}

bool hasSize(int directory, std::string_view filename, uint64_t size) noexcept {
  struct stat status {};
  const std::string file(filename);
  return ::fstatat(directory, file.c_str(), &status, AT_SYMLINK_NOFOLLOW) == 0 && S_ISREG(status.st_mode) &&
         static_cast<uint64_t>(status.st_size) == size;
}

bool contentsMatch(int directory, std::string_view filename, std::string_view expected) {
  const std::string file(filename);
  const int raw = ::openat(directory, file.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (raw < 0) return false;
  Descriptor input(raw);
  struct stat status {};
  if (::fstat(input.get(), &status) != 0 || !S_ISREG(status.st_mode) ||
      static_cast<uint64_t>(status.st_size) != expected.size())
    return false;
  std::string actual(expected.size(), '\0');
  size_t read = 0;
  while (read < actual.size()) {
    const ssize_t count = ::read(input.get(), actual.data() + read, actual.size() - read);
    if (count < 0 && errno == EINTR) continue;
    if (count <= 0) return false;
    read += static_cast<size_t>(count);
  }
  return actual == expected;
}

bool isLowerHex(char byte) noexcept {
  return (byte >= '0' && byte <= '9') || (byte >= 'a' && byte <= 'f');
}

bool isAsciiDigit(char byte) noexcept { return byte >= '0' && byte <= '9'; }

bool isLayerName(std::string_view name) noexcept {
  constexpr std::string_view kPrefix = kKeyPrefix;
  constexpr size_t kHashDigits = 16;
  constexpr size_t kIndexDigits = 3;
  if (name.size() != kLayerName || !name.starts_with(kPrefix)) return false;
  const size_t hashStart = kPrefix.size(), dashAt = hashStart + kHashDigits;
  return name[dashAt] == '-' &&
         std::ranges::all_of(name.substr(hashStart, kHashDigits), isLowerHex) &&
         std::ranges::all_of(name.substr(dashAt + 1, kIndexDigits), isAsciiDigit);
}

bool isProcessId(std::string_view text) noexcept {
  if (text.empty() || text.front() < '1' || text.front() > '9') return false;
  constexpr uint64_t kMaxPid = static_cast<uint64_t>(std::numeric_limits<pid_t>::max());
  uint64_t value = 0;
  for (const char byte : text) {
    if (!isAsciiDigit(byte)) return false;
    value = value * 10 + static_cast<uint64_t>(byte - '0');
    if (value > kMaxPid) return false;
  }
  return true;
}

bool isProgramDirectorySuffix(std::string_view suffix) noexcept {
  return suffix == "-0" || suffix == "-1";
}

bool isScaleFileSuffix(std::string_view suffix) noexcept {
  constexpr std::string_view kScales = ".scales";
  if (suffix == kScales) return true;
  return suffix.starts_with(kScales) && suffix.size() > kScales.size() + 1 &&
         suffix[kScales.size()] == '.' && isProcessId(suffix.substr(kScales.size() + 1));
}

bool isPartialWriteName(std::string_view name, std::string_view artifact) noexcept {
  constexpr std::string_view kPartial = ".partial";
  if (!name.starts_with(artifact) || !name.ends_with(kPartial)) return false;
  const size_t pidStart = artifact.size();
  if (name.size() <= pidStart + 1 + kPartial.size() || name[pidStart] != '.') return false;
  return isProcessId(name.substr(pidStart + 1, name.size() - pidStart - 1 - kPartial.size()));
}

bool isGeneratedProgramArtifact(std::string_view name) noexcept {
  return name == "model.mil" || name == "weights.bin" ||
         isPartialWriteName(name, "model.mil") || isPartialWriteName(name, "weights.bin");
}

enum class ProgramDirectoryKind : uint8_t { Invalid, Empty, PartialOnly, HasProgramFile };

ProgramDirectoryKind classifyProgramDirectory(int rootFd, const std::string &name) {
  const int raw = ::openat(rootFd, name.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
  if (raw < 0) return ProgramDirectoryKind::Invalid;
  Descriptor dirFd(raw);
  const int streamFd = ::dup(dirFd.get());
  if (streamFd < 0) return ProgramDirectoryKind::Invalid;
  DIR *stream = ::fdopendir(streamFd);
  if (!stream) {
    ::close(streamFd);
    return ProgramDirectoryKind::Invalid;
  }
  bool valid = true;
  bool hasAnyArtifact = false;
  bool hasProgramFile = false;
  for (;;) {
    errno = 0;
    dirent *entry = ::readdir(stream);
    if (!entry) {
      valid = errno == 0;
      break;
    }
    const std::string_view entryName(entry->d_name);
    if (entryName == "." || entryName == "..") continue;
    struct stat status {};
    if (!isGeneratedProgramArtifact(entryName) ||
        ::fstatat(dirFd.get(), entry->d_name, &status, AT_SYMLINK_NOFOLLOW) != 0 ||
        !S_ISREG(status.st_mode)) {
      valid = false;
      break;
    }
    hasAnyArtifact = true;
    if (entryName == "model.mil" || entryName == "weights.bin") hasProgramFile = true;
  }
  ::closedir(stream);
  if (!valid) return ProgramDirectoryKind::Invalid;
  if (hasProgramFile) return ProgramDirectoryKind::HasProgramFile;
  return hasAnyArtifact ? ProgramDirectoryKind::PartialOnly : ProgramDirectoryKind::Empty;
}

std::map<std::string, LayerEntries> collectOwnedLayerEntries(int rootFd, std::string_view onlyLayer = {}) {
  std::map<std::string, LayerEntries> found;
  const int streamFd = ::dup(rootFd);
  if (streamFd < 0) return found;
  DIR *stream = ::fdopendir(streamFd);
  if (!stream) {
    ::close(streamFd);
    return found;
  }
  bool complete = true;
  for (;;) {
    errno = 0;
    dirent *entry = ::readdir(stream);
    if (!entry) {
      complete = errno == 0;
      break;
    }
    const std::string_view name(entry->d_name);
    if (name.size() <= kLayerName) continue;
    const std::string_view base = name.substr(0, kLayerName), suffix = name.substr(kLayerName);
    if (!isLayerName(base) || (!onlyLayer.empty() && base != onlyLayer)) continue;
    struct stat status {};
    if (::fstatat(rootFd, entry->d_name, &status, AT_SYMLINK_NOFOLLOW) != 0) {
      if (errno == ENOENT) continue;
      complete = false;
      break;
    }
    if (isProgramDirectorySuffix(suffix)) {
      if (!S_ISDIR(status.st_mode)) continue;
      const ProgramDirectoryKind kind = classifyProgramDirectory(rootFd, std::string(name));
      if (kind == ProgramDirectoryKind::HasProgramFile)
        found[std::string(base)].programs.emplace_back(name);
      else if (kind == ProgramDirectoryKind::Empty || kind == ProgramDirectoryKind::PartialOnly)
        found[std::string(base)].partialOrEmptyPrograms.emplace_back(name);
    } else if (isScaleFileSuffix(suffix)) {
      LayerEntries &entry = found[std::string(base)];
      entry.hasScaleEntry = true;
      if (S_ISREG(status.st_mode))
        entry.scales.push_back({std::string(name), status.st_dev, status.st_ino});
    }
  }
  ::closedir(stream);
  if (!complete) return {};
  std::erase_if(found, [](const auto &item) {
    const LayerEntries &entry = item.second;
    return entry.programs.empty() && (entry.partialOrEmptyPrograms.empty() || entry.hasScaleEntry);
  });
  return found;
}

std::vector<std::string> sortedProgramKeys(const LayerEntries &entries) {
  std::vector<std::string> keys = entries.programs;
  keys.insert(keys.end(), entries.partialOrEmptyPrograms.begin(), entries.partialOrEmptyPrograms.end());
  std::ranges::sort(keys);
  return keys;
}

bool hasMatchingProgram(int rootFd, const std::vector<std::string> &programs,
                        const std::array<std::string, 2> &texts) {
  for (const std::string &programKey : programs) {
    const size_t file = programKey.ends_with("-0") ? 0 : 1;
    const int raw = ::openat(rootFd, programKey.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (raw < 0) continue;
    const Descriptor program(raw);
    struct stat weights {};
    if (::fstatat(program.get(), "weights.bin", &weights, AT_SYMLINK_NOFOLLOW) == 0 &&
        S_ISREG(weights.st_mode) && contentsMatch(program.get(), "model.mil", texts[file]))
      return true;
  }
  return false;
}

uint64_t fnv1a(std::string_view text, uint64_t hash = 14695981039346656037ULL) {
  for (const char byte : text) hash = (hash ^ static_cast<uint8_t>(byte)) * 1099511628211ULL;
  return hash;
}

} // namespace

std::vector<float> aneRotationSigns(uint32_t count) {
  std::mt19937 generator(20260930);
  std::vector<float> signs(count);
  for (float &sign : signs) sign = (generator() & 1) ? -1.0f : 1.0f;
  return signs;
}

const char *AneLayers::unsupported(std::span<const Layer> layers, const Options &options) {
  if (layers.empty()) return "no layers";
  const auto &[channels, inputBlock] = options;
  if (inputBlock != 128 && inputBlock != 512 && inputBlock != 4096) return "a rotation of blocks it does not write";
  const Layer &first = layers.front();
  if (!first.gate || !first.up || !first.down) return "a layer without an FFN";
  const uint32_t hidden = first.gate->inputSize, intermediate = first.gate->outputSize;
  if (hidden % inputBlock || hidden > ane_products::kMostSegment) return "a hidden size it does not take";
  if (!channels || channels % kUnit || channels > intermediate || intermediate % kUnit)
    return "a share that is not whole units of the intermediate channels";
  for (const Layer &layer : layers) {
    if (!layer.gate || !layer.up || !layer.down) return "a layer without an FFN";
    if (!layer.output != !first.output) return "an output projection in some layers alone";
    for (const Projection *projection : {layer.gate, layer.up, layer.down, layer.output}) {
      if (!projection) continue;
      if (projection->lora) return "LoRA updates";
      if (!projection->takesPlaneViews()) return "projections that are not unrotated quantized ones";
    }
    if (layer.gate->inputSize != hidden || layer.up->inputSize != hidden || layer.down->outputSize != hidden ||
        layer.gate->outputSize != intermediate || layer.up->outputSize != intermediate ||
        layer.down->inputSize != intermediate)
      return "layers that differ in shape";
    if (layer.output && (layer.output->outputSize != hidden || layer.output->inputSize != first.output->inputSize ||
                         layer.output->inputSize % ANE_FFN_WIDE_BLOCK))
      return "an output projection it does not take";
  }
  return nullptr;
}

AneLayers::Planes::Planes(const Projection &projection) {
  const QuantizedSegment &segment = projection.blocks().segments.front();
  requireSegmentPlanes(segment, "Neural Engine layer projection");
  groups = projection.inputSize / 32;
  format = segment.kernelFormat();
  buffers = {segment.plane0, segment.plane1Slot(), segment.meta};
}

ane_products::Source AneLayers::sourceOf(std::span<const Layer> layers, const Options &options) {
  if (const char *reason = unsupported(layers, options))
    throw std::invalid_argument(std::string("Neural Engine layer programs of ") + reason);
  const Layer &first = layers.front();
  const uint32_t hidden = first.gate->inputSize;
  std::vector<Product> products{{"gu", 2 * options.channels, {hidden}},
                                {"dn", hidden, ane_products::parts(options.channels, kUnit, ane_products::kMostSegment)}};
  if (first.output)
    products.push_back({"out", hidden, ane_products::parts(first.output->inputSize, kUnit, ane_products::kMostSegment)});
  return ane_products::Source(std::move(products), ane_products::everyRows());
}

std::array<AneLayers::File, AneLayers::kFiles> AneLayers::filesOf(const ane_products::Source &source) {
  const std::vector<Product> &all = source.products();
  return {File{0, ane_products::Source({all.begin(), all.begin() + 1}, source.rows())},
          File{1, ane_products::Source({all.begin() + 1, all.end()}, source.rows())}};
}

uint64_t AneLayers::layerBytes() const noexcept {
  uint64_t bytes = 0;
  for (const File &file : files_) bytes += 2 * file.source.blobBytes();
  return bytes;
}

AneLayers::AneLayers(metal::MetalBackend &backend, std::span<const Layer> layers, Options options,
                     std::string_view model, std::filesystem::path directory, ane::Program::Limits limits)
    : backend_(backend), options_(options), source_(sourceOf(layers, options)), files_(filesOf(source_)),
      texts_{files_[0].source.text(), files_[1].source.text()},
      directory_(std::move(directory)), limits_(std::move(limits)), programs_(layers.size()), scales_(layers.size()) {
  const Layer &first = layers.front();
  hidden_ = first.gate->inputSize;
  intermediate_ = first.gate->outputSize;
  attention_ = first.output ? first.output->inputSize : 0;
  const uint64_t hash = fnv1a(std::to_string(options.inputBlock),
                              fnv1a(ane_products::Source(source_.products()).text(), fnv1a(model, fnv1a(kVersion))));
  for (uint32_t index = 0; index < layers.size(); ++index) {
    const Layer &layer = layers[index];
    std::array<std::optional<Planes>, 4> &planes = layers_.emplace_back();
    planes[0].emplace(*layer.gate);
    planes[1].emplace(*layer.up);
    planes[2].emplace(*layer.down);
    if (layer.output) planes[3].emplace(*layer.output);
    char key[48];
    std::snprintf(key, sizeof key, "%s%016llx-%03u", kKeyPrefix, static_cast<unsigned long long>(hash), index);
    keys_.emplace_back(key);
  }
}

void AneLayers::checked(uint32_t layer) const {
  if (layer >= layers_.size()) throw std::out_of_range("no layer " + std::to_string(layer) + " of the Neural Engine's");
}

std::string AneLayers::key(uint32_t layer, uint32_t file) const { return keys_[layer] + "-" + std::to_string(file); }

uint32_t AneLayers::scaleRows() const noexcept { return static_cast<uint32_t>(scaleBytes(source_) / sizeof(uint16_t)); }

uint64_t AneLayers::scaleBytes(const ane_products::Source &source) noexcept {
  uint64_t rows = 0;
  for (const Product &product : source.products()) rows += product.outputs;
  return rows * sizeof(uint16_t);
}

std::filesystem::path AneLayers::scaleFile(uint32_t layer) const { return directory_ / (keys_[layer] + ".scales"); }

std::vector<AneLayers::Part> AneLayers::partsOf(const File &file, const Constant &constant) const {
  const uint32_t first = intermediate_ - options_.channels, product = file.first + constant.product;
  if (product == 1)
    return {{Matrix::Down, 2 * options_.channels + constant.firstOutput, constant.firstOutput, constant.outputs, first,
             options_.channels, constant.firstInput, constant.inputs, kUnit, constant.offset}};
  if (product == 2)
    return {{Matrix::Output, 2 * options_.channels + hidden_ + constant.firstOutput, constant.firstOutput,
             constant.outputs, 0, attention_, constant.firstInput, constant.inputs, ANE_FFN_WIDE_BLOCK, constant.offset}};
  std::vector<Part> parts;
  for (const Matrix matrix : {Matrix::Gate, Matrix::Up}) {
    const uint32_t from = matrix == Matrix::Gate ? 0 : options_.channels;
    const uint32_t begin = std::max(constant.firstOutput, from),
                   end = std::min(constant.firstOutput + constant.outputs, from + options_.channels);
    if (begin >= end) continue;
    parts.push_back({matrix, begin, first + begin - from, end - begin, 0, hidden_, constant.firstInput, constant.inputs,
                     options_.inputBlock, constant.offset + uint64_t{begin - constant.firstOutput} * constant.inputs});
  }
  return parts;
}

bool AneLayers::kept(uint32_t layer) const {
  checked(layer);
  const std::optional<Descriptor> root = openDirectoryNoFollow(normalizedRootPath(directory_));
  if (!root || !hasSize(root->get(), scaleFile(layer).filename().string(), scaleRows() * sizeof(uint16_t))) return false;
  for (uint32_t file = 0; file < kFiles; ++file) {
    const int raw = ::openat(root->get(), key(layer, file).c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (raw < 0) return false;
    const Descriptor program(raw);
    if (!hasSize(program.get(), "weights.bin", files_[file].source.blobBytes()) ||
        !contentsMatch(program.get(), "model.mil", texts_[file]))
      return false;
  }
  return true;
}

bool AneLayers::hasForeignPrograms() const {
  const std::optional<Descriptor> root = openDirectoryNoFollow(normalizedRootPath(directory_));
  if (!root) return false;
  for (const auto &[name, entries] : collectOwnedLayerEntries(root->get()))
    if (!entries.programs.empty() && std::ranges::find(keys_, name) == keys_.end()) return true;
  return false;
}

void AneLayers::forget(uint32_t layer) {
  checked(layer);
  programs_[layer] = {};
  scales_[layer] = {};
  const std::filesystem::path rootPath = normalizedRootPath(directory_);
  const std::optional<Descriptor> root = openDirectoryNoFollow(rootPath);
  if (!root) return;
  std::map<std::string, LayerEntries> layers = collectOwnedLayerEntries(root->get(), keys_[layer]);
  const auto found = layers.find(keys_[layer]);
  if (found == layers.end()) return;
  for (const std::string &programKey : sortedProgramKeys(found->second))
    ane::Program::discard({programKey}, limits_, rootPath);
  for (const FileIdentity &file : found->second.scales)
    if (sameFile(root->get(), file)) ::unlinkat(root->get(), file.name.c_str(), 0);
}

uint32_t AneLayers::clear(const std::filesystem::path &directory, const ane::Program::Limits &limits) {
  const std::filesystem::path rootPath = normalizedRootPath(directory);
  const std::optional<Descriptor> root = openDirectoryNoFollow(rootPath);
  if (!root) return 0;
  std::map<std::string, LayerEntries> layers = collectOwnedLayerEntries(root->get());
  uint32_t removed = 0;
  for (auto &[base, entries] : layers) {
    bool layerRemoved = false;
    for (const std::string &programKey : sortedProgramKeys(entries)) {
      ane::Program::discard({programKey}, limits, rootPath);
      struct stat status {};
      if (::fstatat(root->get(), programKey.c_str(), &status, AT_SYMLINK_NOFOLLOW) != 0 && errno == ENOENT)
        layerRemoved = true;
    }
    for (const FileIdentity &file : entries.scales) {
      if (sameFile(root->get(), file) && ::unlinkat(root->get(), file.name.c_str(), 0) == 0)
        layerRemoved = true;
    }
    if (layerRemoved) ++removed;
  }
  return removed;
}

void AneLayers::build(uint32_t layer) {
  checked(layer);
  programs_[layer] = {};
  scales_[layer] = {};
  const std::filesystem::path rootPath = normalizedRootPath(directory_);
  std::filesystem::create_directories(rootPath);
  const std::optional<Descriptor> root = openDirectoryNoFollow(rootPath);
  if (!root) throw std::runtime_error("refusing an unsafe layer cache directory");
  const std::string scaleName = scaleFile(layer).filename().string();
  struct stat existing {};
  if (::fstatat(root->get(), scaleName.c_str(), &existing, AT_SYMLINK_NOFOLLOW) == 0) {
    if (!S_ISREG(existing.st_mode)) throw std::runtime_error("refusing non-file layer scales");
    const std::map<std::string, LayerEntries> existingLayers = collectOwnedLayerEntries(root->get(), keys_[layer]);
    const auto existingLayer = existingLayers.find(keys_[layer]);
    if (existingLayer == existingLayers.end() ||
        !hasMatchingProgram(root->get(), existingLayer->second.programs, texts_))
      throw std::runtime_error("refusing to replace orphan layer scales");
  } else if (errno != ENOENT) {
    throw std::runtime_error("unable to inspect layer scales");
  }
  const metal::MetalBuffer scales =
      backend_.allocateBuffer(scaleRows() * sizeof(uint16_t), metal::BufferStorage::Shared, "ane layer row scales");
  const std::vector<float> signValues = aneRotationSigns(ANE_FFN_WIDE_BLOCK);
  const metal::MetalBuffer signs =
      backend_.allocateBuffer(signValues.size() * sizeof(float), metal::BufferStorage::Shared, "ane layer signs");
  std::memcpy(signs.contents(), signValues.data(), signValues.size() * sizeof(float));
  for (uint32_t index = 0; index < kFiles; ++index) {
    const File &file = files_[index];
    const metal::MetalBuffer blob =
        backend_.allocateBuffer(file.source.blobBytes(), metal::BufferStorage::Shared, "ane layer constants");
    file.source.record({static_cast<uint8_t *>(blob.contents()), file.source.blobBytes()});
    for (const Constant &constant : file.source.constants()) {
      metal::CommandGraph graph;
      for (const Part &part : partsOf(file, constant)) {
        const Planes &planes = *layers_[layer][static_cast<size_t>(part.matrix)];
        graph.add("ane_ffn_constant_rows_gguf",
                  {planes.buffers[0], planes.buffers[1], planes.buffers[2], signs,
                   backend_.view(blob, part.offset, uint64_t{part.rows} * part.count),
                   backend_.view(scales, uint64_t{part.scaleRow} * sizeof(uint16_t), uint64_t{part.rows} * sizeof(uint16_t))},
                  AneFfnConstantParams{planes.groups, part.row, part.input, part.width, part.begin, part.count, part.count,
                                       part.block},
                  {part.rows, 1, 1}, {ANE_FFN_CONSTANT_THREADS, 1, 1});
        graph.specialize({{ANE_FFN_CONSTANT_FORMAT, planes.format}});
      }
      static_cast<void>(backend_.submitCommandAsync(graph.dispatches()).wait());
    }
    const ane::Program program(texts_[index], {static_cast<const uint8_t *>(blob.contents()), file.source.blobBytes()},
                               ane::Program::Kept{key(layer, index)}, limits_, directory_);
  }
  writeScaleFile(root->get(), scaleName, scales.contents(), scaleRows() * sizeof(uint16_t));
}

AneLayers::Programs &AneLayers::opened(uint32_t layer) {
  checked(layer);
  Programs &programs = programs_[layer];
  if (!programs.back()) {
    if (!kept(layer)) throw std::runtime_error("layer " + std::to_string(layer) + " has no program of the Neural Engine's");
    for (uint32_t file = 0; file < kFiles; ++file)
      programs[file] = std::make_unique<ane::Program>(ane::Program::Kept{key(layer, file)}, limits_, directory_);
  }
  return programs;
}

uint32_t AneLayers::mend(uint64_t available) {
  std::vector<uint32_t> cleared;
  for (uint32_t layer = 0; layer < layers(); ++layer)
    if (kept(layer) && !std::ranges::all_of(opened(layer), [&](const auto &program) { return program->compiled(limits_); }))
      cleared.push_back(layer);
  if (!cleared.empty() && available < cleared.size() * (layerBytes() / 2) + kDiskReserve)
    throw std::runtime_error("macOS cleared the compiled copies of " + std::to_string(cleared.size()) + " of " +
                             std::to_string(layers()) + " layers, and the disk, with " +
                             std::to_string(available / 1'000'000'000) + " GB free, is too full to keep them");
  for (const uint32_t layer : cleared)
    for (const auto &program : opened(layer)) static_cast<void>(program->compile(limits_));
  return static_cast<uint32_t>(cleared.size());
}

void AneLayers::load(uint32_t layer) {
  Programs &programs = opened(layer);
  bool made = false;
  try {
    for (const auto &program : programs) made |= program->load(limits_, remade_ < kMostRemade);
  } catch (...) {
    for (const auto &program : programs) {
      try {
        program->unload(limits_);
      } catch (...) {
      }
    }
    throw;
  }
  if (made) ++remade_;
}

void AneLayers::unload(uint32_t layer) {
  checked(layer);
  for (const auto &program : programs_[layer])
    if (program) program->unload(limits_);
}

ane::Program &AneLayers::program(uint32_t layer, uint32_t product) const {
  checked(layer);
  const auto &program = programs_[layer][product < files_[1].first ? 0 : 1];
  if (!program) throw std::logic_error("a layer's program that was never loaded");
  return *program;
}

metal::MetalBuffer AneLayers::scales(uint32_t layer, Matrix matrix) {
  checked(layer);
  if (!scales_[layer]) {
    const metal::MetalBuffer scales =
        backend_.allocateBuffer(scaleRows() * sizeof(uint16_t), metal::BufferStorage::Shared, "ane layer row scales");
    const std::optional<Descriptor> root = openDirectoryNoFollow(normalizedRootPath(directory_));
    const int raw = root ? ::openat(root->get(), scaleFile(layer).filename().c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW) : -1;
    if (raw < 0) throw std::runtime_error("layer " + std::to_string(layer) + " has no row scales");
    const Descriptor file(raw);
    struct stat status {};
    if (::fstat(file.get(), &status) != 0 || !S_ISREG(status.st_mode) ||
        static_cast<uint64_t>(status.st_size) != scaleRows() * sizeof(uint16_t))
      throw std::runtime_error("layer " + std::to_string(layer) + " has no row scales");
    size_t read = 0, bytes = scaleRows() * sizeof(uint16_t);
    while (read < bytes) {
      const ssize_t count = ::read(file.get(), static_cast<uint8_t *>(scales.contents()) + read, bytes - read);
      if (count < 0 && errno == EINTR) continue;
      if (count <= 0) throw std::runtime_error("layer " + std::to_string(layer) + " has no row scales");
      read += static_cast<size_t>(count);
    }
    if (!kept(layer)) throw std::runtime_error("layer " + std::to_string(layer) + " has no kept programs");
    scales_[layer] = scales;
  }
  const uint32_t channels = options_.channels;
  if (matrix == Matrix::Output && !attention_) throw std::logic_error("scales of no output projection");
  const auto [row, rows] = matrix == Matrix::Gate   ? std::pair{0U, channels}
                           : matrix == Matrix::Up   ? std::pair{channels, channels}
                           : matrix == Matrix::Down ? std::pair{2 * channels, hidden_}
                                                    : std::pair{2 * channels + hidden_, hidden_};
  return backend_.view(scales_[layer], uint64_t{row} * sizeof(uint16_t), uint64_t{rows} * sizeof(uint16_t));
}

} // namespace splash::ops
