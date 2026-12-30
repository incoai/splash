// ops::AneLayers: each layer's products on the Neural Engine, whose weights the GPU wrote into its program from their
// image formats, against the products of the values themselves; which files count as a layer's; and the layers in
// turn through ane::Window, as a prompt runs them.
#include "GgufFormatReference.hpp"
#include "TestBuffers.hpp"
#include "TestFiles.hpp"
#include "ane/Program.hpp"
#include "ane/ProgramInstrumentation.hpp"
#include "ane/Window.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/AneLayers.hpp"

#include <condition_variable>
#include <fstream>
#include <iostream>
#include <iterator>
#include <mutex>
#include <optional>
#include <random>
#include <unistd.h>

using namespace splash;
using ops::AneLayers;
using Matrix = AneLayers::Matrix;

namespace {

int failures = 0;
void check(bool passed, const std::string &what) {
  if (passed) return;
  std::cout << "  FAIL " << what << '\n';
  ++failures;
}

constexpr uint32_t kHidden = 1024, kIntermediate = 2048, kChannels = 1536, kAttention = 4096, kLayers = 3;
constexpr uint32_t kRows = ops::ane_products::kRows;
std::mt19937 rng(20261224);

// A projection in an image format, and its values.
struct Weights final {
  std::optional<ops::Projection> projection;
  std::vector<float> values;
  uint32_t outputs = 0, inputs = 0;
};
Weights weightsOf(metal::MetalBackend &backend, gguf_reference::Fmt format, uint32_t outputs, uint32_t inputs) {
  using namespace gguf_reference;
  std::uniform_real_distribution<float> range = scaleRange(format);
  const std::vector<uint8_t> native = makeNative(format, outputs, inputs, rng, [&] { return f2h(range(rng) / 32); });
  const Packed packed = repack(format, native, outputs, inputs, nullptr);
  const auto upload = [&](const std::vector<uint8_t> &bytes) {
    const metal::MetalBuffer buffer = test::sharedBuffer(backend, bytes.size());
    std::memcpy(buffer.contents(), bytes.data(), bytes.size());
    return buffer;
  };
  Weights result{{}, std::vector<float>(uint64_t{outputs} * inputs), outputs, inputs};
  for (uint32_t row = 0; row < outputs; ++row)
    rowValues(format, native.data() + uint64_t{row} * rowBytes(format, inputs), inputs, result.values.data() + uint64_t{row} * inputs);
  result.projection.emplace(outputs, inputs,
                            ops::BlockWeights{{ops::QuantizedSegment::planes(
                                format, outputs, inputs, upload(packed.w0),
                                kQuantFormats[format].plane1_bytes ? upload(packed.w1) : metal::MetalBuffer{}, upload(packed.meta))}});
  return result;
}

// v -> H diag(sign) v / sqrt(n), of blocks of n.
void rotate(std::span<float> values, uint32_t n, const std::vector<float> &sign) {
  for (size_t begin = 0; begin < values.size(); begin += n) {
    float *v = values.data() + begin;
    for (uint32_t i = 0; i < n; ++i) v[i] *= sign[i] / std::sqrt(static_cast<float>(n));
    for (uint32_t span = 1; span < n; span <<= 1)
      for (uint32_t i = 0; i < n; ++i)
        if (!(i & span)) {
          const float a = v[i], b = v[i + span];
          v[i] = a + b;
          v[i + span] = a - b;
        }
  }
}

struct Model final {
  std::vector<std::array<Weights, 4>> weights;
  std::vector<AneLayers::Layer> layers;
};
// One layer whose down product reads its rows in several surfaces, as a real model's does.
constexpr uint32_t kLongIntermediate = 8704, kLongChannels = 8192;
Model longModelOf(metal::MetalBackend &backend) {
  using namespace gguf_reference;
  Model model;
  model.weights.push_back({weightsOf(backend, Q4K, kLongIntermediate, kHidden), weightsOf(backend, Q5K, kLongIntermediate, kHidden),
                           weightsOf(backend, Q4K, kHidden, kLongIntermediate), {}});
  const std::array<Weights, 4> &one = model.weights.front();
  model.layers.push_back({&*one[0].projection, &*one[1].projection, &*one[2].projection, nullptr});
  return model;
}
Model modelOf(metal::MetalBackend &backend) {
  using namespace gguf_reference;
  Model model;
  const std::array<std::array<Fmt, 4>, kLayers> formats{{{Q4K, Q5K, Q4K, Q80}, {Q5K, Q4K, Q80, Q4K}, {Q80, Q80, Q5K, Q5K}}};
  for (const std::array<Fmt, 4> &one : formats)
    model.weights.push_back({weightsOf(backend, one[0], kIntermediate, kHidden), weightsOf(backend, one[1], kIntermediate, kHidden),
                             weightsOf(backend, one[2], kHidden, kIntermediate), weightsOf(backend, one[3], kHidden, kAttention)});
  for (const std::array<Weights, 4> &one : model.weights)
    model.layers.push_back({&*one[0].projection, &*one[1].projection, &*one[2].projection, &*one[3].projection});
  return model;
}

// A product's rows of random values, turned and rounded as the split does, on surfaces, and what its values should be.
struct Rows final {
  std::string product;
  uint32_t outputs = 0, inputs = 0, first = 0, block = 0;
  std::vector<float> x; // [kRows][inputs] before the turn
  std::vector<float> scale;
  std::vector<ane::Surface> surfaces;
  ane::Surface output;
};
Rows rowsOf(metal::MetalBackend &backend, const ops::ane_products::Product &product, uint32_t block) {
  Rows rows{product.name, product.outputs, product.inputs(), 0, block, {}, std::vector<float>(kRows), {}, {}};
  const std::vector<float> sign = ops::aneRotationSigns(ANE_FFN_WIDE_BLOCK);
  std::normal_distribution<float> normal;
  rows.x.resize(uint64_t{kRows} * rows.inputs);
  for (uint64_t i = 0; i < rows.x.size(); ++i) rows.x[i] = normal(rng) * float(1 + i / 64 % 3);
  for (const uint32_t width : product.segments) rows.surfaces.push_back(ane::Surface::create(backend, width, kRows, ane::Surface::Element::Int8));
  rows.output = ane::Surface::create(backend, product.outputs, kRows, ane::Surface::Element::Float16);
  for (uint32_t row = 0; row < kRows; ++row) {
    std::vector<float> v(rows.x.begin() + uint64_t{row} * rows.inputs, rows.x.begin() + uint64_t{row + 1} * rows.inputs);
    rotate(v, block, sign);
    float peak = 0.0f;
    for (const float value : v) peak = std::max(peak, std::fabs(value));
    rows.scale[row] = peak / 127.0f * 128.0f;
    uint32_t input = 0;
    for (size_t k = 0; k < product.segments.size(); ++k)
      for (uint32_t i = 0; i < product.segments[k]; ++i, ++input)
        static_cast<int8_t *>(rows.surfaces[k].buffer.contents())[uint64_t{i} * rows.surfaces[k].strideBytes + row] =
            static_cast<int8_t>(std::lrint(v[input] / peak * 127.0f));
  }
  return rows;
}

// The share of the true products' size by which the Neural Engine's differ, over a few rows.
double errorOf(const Rows &rows, const std::array<Weights, 4> &weights, AneLayers &layers, uint32_t layer,
               uint32_t intermediate = kIntermediate, uint32_t channels = kChannels) {
  const bool pair = rows.product == "gu", down = rows.product == "dn";
  double wrong = 0, whole = 0;
  for (const uint32_t row : {0U, 255U, 256U, 700U, 1023U})
    for (uint32_t out = 0; out < rows.outputs; ++out) {
      const Matrix matrix = pair ? (out < channels ? Matrix::Gate : Matrix::Up) : down ? Matrix::Down : Matrix::Output;
      const Weights &source = weights[static_cast<size_t>(matrix)];
      const uint32_t own = pair ? out % channels : out;
      const float *w = source.values.data() + uint64_t{pair ? intermediate - channels + own : own} * source.inputs + (down ? intermediate - channels : 0);
      const float *x = rows.x.data() + uint64_t{row} * rows.inputs;
      double sum = 0;
      for (uint32_t i = 0; i < rows.inputs; ++i) sum += double(w[i]) * x[i];
      const float scale = static_cast<const _Float16 *>(layers.scales(layer, matrix).contents())[own];
      const double got = double(static_cast<const _Float16 *>(rows.output.buffer.contents())[uint64_t{out} * (rows.output.strideBytes / 2) + row]) *
                         scale * rows.scale[row];
      wrong += (got - sum) * (got - sum);
      whole += sum * sum;
    }
  return std::sqrt(wrong / whole);
}

void run(const char *metallib) {
  metal::MetalBackend backend(metallib);
  const Model model = modelOf(backend);
  const test::TemporaryDirectory cache("ane-layers");
  const ane::Program::Limits limits{std::chrono::seconds(120), {}};
  AneLayers layers(backend, model.layers, {kChannels}, "a model " + std::to_string(rng()), cache.path(), limits);
  check(layers.source().products().size() == 3 && layers.layerBytes() >= 2 * (3ULL * kChannels + kAttention) * kHidden,
        "three products a layer, on disk in its files and in the service's copy");
  std::string refusal;
  try {
    layers.load(0);
  } catch (const std::runtime_error &error) {
    refusal = error.what();
  }
  check(!layers.kept(0) && refusal == "layer 0 has no program of the Neural Engine's", "a layer nobody wrote: " + refusal);
  for (uint32_t layer = 0; layer < kLayers; ++layer) {
    layers.build(layer);
    check(layers.kept(layer) && (layer + 1 == kLayers || !layers.kept(layer + 1)), "layer " + std::to_string(layer) + " is written, the next is not");
  }

  std::vector<Rows> rows;
  for (const ops::ane_products::Product &product : layers.source().products())
    rows.push_back(rowsOf(backend, product, product.name == "gu" ? 128 : product.name == "dn" ? 512 : 4096));
  const metal::SharedEvent event = backend.newSharedEvent();
  uint64_t value = 0;
  // Queues a layer's three products and reports once all have ended.
  const auto queue = [&](AneLayers &of, uint32_t layer, std::function<void(bool)> done) {
    auto left = std::make_shared<std::atomic<int>>(static_cast<int>(rows.size()));
    auto good = std::make_shared<std::atomic<bool>>(true);
    for (Rows &one : rows) {
      ane::Program &program = of.program(layer, static_cast<uint32_t>(&one - rows.data()));
      const uint32_t procedure = program.procedure(one.product);
      std::vector<ane::Surface> inputs;
      for (const std::string &name : program.inputs(procedure)) inputs.push_back(one.surfaces.at(std::stoul(name.substr(1))));
      std::fill_n(static_cast<uint16_t *>(one.output.buffer.contents()), one.output.buffer.sizeBytes() / 2, uint16_t{0x7e00});
      const uint64_t wait = ++value, signal = ++value;
      event.signal(wait);
      program.enqueue(program.bind(procedure, inputs, one.output), event, wait, signal, [left, good, done](bool success) {
        if (!success) *good = false;
        if (--*left == 0) done(*good);
      });
    }
  };
  const auto runNow = [&](AneLayers &of, uint32_t layer) {
    std::mutex mutex;
    std::condition_variable changed;
    std::optional<bool> result;
    queue(of, layer, [&](bool success) {
      std::lock_guard lock(mutex);
      result = success;
      changed.notify_all();
    });
    std::unique_lock lock(mutex);
    if (!changed.wait_for(lock, std::chrono::seconds(20), [&] { return result.has_value(); }) || !*result) {
      std::cout << "FAIL a layer's products do not run\n";
      std::_Exit(1);
    }
  };
  const auto compare = [&](AneLayers &of, uint32_t layer, const std::string &title, double most) {
    for (const Rows &one : rows) {
      const double own = errorOf(one, model.weights[layer], of, layer), other = errorOf(one, model.weights[(layer + 1) % kLayers], of, layer);
      check(own < most, title + ", layer " + std::to_string(layer) + "'s " + one.product + ": " + std::to_string(own * 100) + "% off");
      check(other > 0.5, title + ": another layer's weights give the same values");
      if (title == "written now") std::cout << "layer " << layer << ' ' << one.product << ": " << own * 100 << "% off\n";
    }
  };
  for (uint32_t layer = 0; layer < kLayers; ++layer) {
    layers.load(layer);
    runNow(layers, layer);
    compare(layers, layer, "written now", 0.02);
    layers.unload(layer);
  }

  // What another process finds: the same model's layers, and no other's.
  const std::string name = "the kept model";
  AneLayers first(backend, model.layers, {kChannels}, name, cache.path(), limits);
  first.build(1);
  {
    AneLayers second(backend, model.layers, {kChannels}, name, cache.path(), limits);
    check(second.kept(1) && !second.kept(0), "a layer kept by an earlier one");
    second.load(1);
    runNow(second, 1);
    compare(second, 1, "kept", 0.02);
    second.unload(1);
    check(!AneLayers(backend, model.layers, {kChannels}, name + "'", cache.path(), limits).kept(1), "another model's layer is taken for its own");
    check(!AneLayers(backend, model.layers, {kChannels - 512}, name, cache.path(), limits).kept(1), "another share's layer is taken");
    check(!AneLayers(backend, model.layers, {kChannels, 512}, name, cache.path(), limits).kept(1), "a layer turned over other blocks is taken");
    // Two shares of one model are kept beside each other.
    AneLayers less(backend, model.layers, {kChannels - 512}, name, cache.path(), limits);
    less.build(1);
    check(less.kept(1) && second.kept(1), "another share's layer takes this one's place");
    less.forget(1);
    std::filesystem::path scales;
    for (const auto &entry : std::filesystem::directory_iterator(cache.path()))
      if (entry.path().extension() == ".scales" && (scales.empty() || entry.last_write_time() > std::filesystem::last_write_time(scales)))
        scales = entry.path();
    const std::filesystem::path aside = scales.string() + ".aside";
    std::filesystem::rename(scales, aside);
    check(!second.kept(1), "a layer without its scales counts");
    std::filesystem::rename(aside, scales);
    check(second.kept(1), "a layer with its scales again");
    std::filesystem::path file;
    for (const auto &entry : std::filesystem::recursive_directory_iterator(cache.path()))
      if (entry.path().filename() == "weights.bin" && entry.last_write_time() > (file.empty() ? std::filesystem::file_time_type::min() : std::filesystem::last_write_time(file)))
        file = entry.path();
    std::filesystem::resize_file(file, std::filesystem::file_size(file) - 1);
    check(!second.kept(1), "a file cut short counts as a layer");
    second.build(1);
    check(second.kept(1), "a layer written again");
    // The same of its first program, whose folder ends in 0 where the newest one's ends in 1.
    const std::string last = file.parent_path().string();
    const std::filesystem::path before = last.substr(0, last.size() - 1) + "0", beforeFile = before / "weights.bin";
    std::filesystem::resize_file(beforeFile, std::filesystem::file_size(beforeFile) - 1);
    check(!second.kept(1), "a first file cut short counts as a layer");
    second.build(1);
    check(second.kept(1), "a layer written again after its first file");
    // The service's copy holds the weights once more: with the files put back, a program it still held would load.
    const std::filesystem::path kept = file.parent_path(), saved = kept.string() + ".aside";
    std::filesystem::copy(kept, saved);
    const std::string named = kept.string();
    const std::filesystem::path scalesOf = named.substr(0, named.rfind('-')) + ".scales", scalesSaved = saved.string() + ".s";
    std::filesystem::copy_file(scalesOf, scalesSaved);
    const auto loads = [&] {
      std::filesystem::rename(saved, kept);
      std::filesystem::rename(scalesSaved, scalesOf);
      try {
        ane::Program again(ane::Program::Kept{kept.filename()}, limits, cache.path());
        again.load(limits);
        return std::string();
      } catch (const std::exception &error) {
        return std::string(error.what());
      }
    };
    second.forget(1);
    check(!second.kept(1) && !std::filesystem::exists(file) && !std::filesystem::exists(before), "a layer's files stay when it is forgotten");
    const std::string gone = loads();
    check(gone.find("not compiled") != std::string::npos, "the service keeps its copy of a forgotten layer: " + (gone.empty() ? "it loads" : gone));
    // What macOS leaves when it clears the compiled copies: the files alone. One is made again as it is loaded, more of
    // them than kMostRemade are not, and mend() makes all of them where the disk has room.
    {
      const test::TemporaryDirectory own("splash-ane-layers-cleared-copies");
      const auto programs = [&] { return std::make_unique<AneLayers>(backend, model.layers, AneLayers::Options{kChannels}, name, own.path(), limits); };
      // Of `most` programs from the `first` on: two a layer, in their order.
      const auto clearCopies = [&](size_t first, size_t most) {
        std::vector<std::filesystem::path> all;
        for (const auto &entry : std::filesystem::directory_iterator(own.path())) if (entry.is_directory()) all.push_back(entry.path());
        std::ranges::sort(all);
        for (size_t at = first; at < all.size() && at < first + most; ++at) {
          const std::filesystem::path put = all[at].string() + ".put";
          std::filesystem::copy(all[at], put);
          ane::Program::discard({all[at].filename()}, limits, own.path());
          std::filesystem::rename(put, all[at]);
        }
      };
      programs()->build(0), programs()->build(1), programs()->build(2);
      constexpr uint64_t kRoom = uint64_t{1} << 50;
      check(programs()->mend(0) == 0, "a full disk stops layers that are all there");
      clearCopies(0, 1);
      {
        const auto now = programs();
        now->load(0);
        runNow(*now, 0);
        compare(*now, 0, "compiled again as it is loaded", 0.02);
        now->unload(0);
      }
      check(programs()->mend(kRoom) == 0, "a layer compiled again as it was loaded is not there afterwards");
      // Named by the service and gone as it is loaded: seen once in four runs of ane-ffn layers.
      ane::ProgramInstrumentation::arm({.lostLoads = 1});
      {
        const auto now = programs();
        now->load(0);
        runNow(*now, 0);
        compare(*now, 0, "compiled again as its load failed", 0.02);
        now->unload(0);
      }
      ane::ProgramInstrumentation::arm({.lostLoads = 100});
      {
        const auto now = programs();
        uint32_t loads = 0;
        std::string stopped;
        try {
          for (; loads < 2 * AneLayers::kMostRemade; ++loads) now->load(0), now->unload(0);
        } catch (const std::exception &error) {
          stopped = error.what();
        }
        check(loads == AneLayers::kMostRemade && stopped.starts_with("ANE load failed"),
              "a layer whose loads fail again and again is made again " + std::to_string(loads) + " times, then: " + stopped);
      }
      ane::ProgramInstrumentation::arm({});
      // Layer 0's second program and layer 1's first: a layer counts however many of its programs are gone.
      clearCopies(1, 2);
      std::string refused;
      try {
        static_cast<void>(programs()->mend(AneLayers::kDiskReserve + programs()->layerBytes() - 1));
      } catch (const std::exception &error) {
        refused = error.what();
      }
      check(refused.find("2 of " + std::to_string(kLayers)) != std::string::npos, "two layers cleared on a full disk: " + (refused.empty() ? "made again" : refused));
      check(programs()->mend(AneLayers::kDiskReserve + programs()->layerBytes()) == 2, "mend() makes other layers than the two that were cleared, or made them on the full disk");
      check(programs()->mend(0) == 0, "mended layers are missing");
      const auto now = programs();
      std::string stopped;
      uint32_t loads = 0;
      try {
        for (; loads < 2 * AneLayers::kMostRemade; ++loads) clearCopies(0, 1), now->load(0), now->unload(0);
      } catch (const std::exception &error) {
        stopped = error.what();
      }
      check(loads == AneLayers::kMostRemade && stopped.find("not compiled") != std::string::npos,
            "a layer cleared again and again is made again " + std::to_string(loads) + " times, then: " + stopped);
      // Its second program alone cannot be loaded: the first is not left loaded.
      now->load(1), now->unload(1);
      clearCopies(3, 1);
      stopped.clear();
      try {
        now->load(1);
      } catch (const std::exception &error) {
        stopped = error.what();
      }
      check(stopped.find("not compiled") != std::string::npos, "a layer without its second program loads: " + stopped);
      ane::Program &first = now->program(1, 0);
      const uint32_t procedure = first.procedure("gu");
      std::string idle;
      try {
        first.enqueue(first.bind(procedure, rows[0].surfaces, rows[0].output), event, 0, ++value, [](bool) {});
      } catch (const std::exception &error) {
        idle = error.what();
      }
      check(idle.find("not loaded") != std::string::npos, "a layer that failed to load keeps its first program loaded: " + idle);
    }
    // Everything of every model goes at once, and nothing else in the directory nor of another directory's.
    const test::TemporaryDirectory cleared("splash-ane-layers-cleared");
    const auto writeText = [](const std::filesystem::path &path, const std::string &contents) {
      std::filesystem::create_directories(path.parent_path());
      std::ofstream out(path);
      out << contents;
    };
    const auto readText = [](const std::filesystem::path &path) {
      std::ifstream input(path);
      return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
    };
    const auto presentNoFollow = [](const std::filesystem::path &path) {
      std::error_code error;
      return std::filesystem::symlink_status(path, error).type() != std::filesystem::file_type::not_found && !error;
    };
    const auto findLayerBase = [](const std::filesystem::path &directory) {
      for (const auto &entry : std::filesystem::directory_iterator(directory)) {
        const std::string filename = entry.path().filename().string();
        if (filename.size() > 7 && filename.ends_with(".scales")) return filename.substr(0, filename.size() - 7);
      }
      return std::string();
    };
    AneLayers one(backend, model.layers, {kChannels}, "one model", cleared.path(), limits);
    AneLayers other(backend, model.layers, {kChannels - 512}, "another model", cleared.path(), limits);
    one.build(0), one.build(1), other.build(0);
    const std::string realBase = findLayerBase(cleared.path());
    check(!realBase.empty(), "built layer base name found");
    writeText(cleared.path() / (realBase + "-0") / ("weights.bin." + std::to_string(getpid()) + ".partial"), "partial");
    writeText(cleared.path() / (realBase + ".scales." + std::to_string(getpid())), "partial scales");
    writeText(cleared.path() / "another file", "kept");
    const std::string generated = "layers-0123456789abcdef-007";
    const std::filesystem::path orphanScale = cleared.path() / "layers-0123456789abcdef-015.scales";
    writeText(orphanScale, "unowned scales");
    const std::vector<std::filesystem::path> preservedFiles{
        cleared.path() / "layers-not-a-layer",
        cleared.path() / "layers-notes.txt",
        cleared.path() / generated,
        cleared.path() / (generated + "-00"),
        cleared.path() / (generated + "-2"),
        cleared.path() / (generated + "-0.bak"),
        cleared.path() / (generated + ".bak"),
        cleared.path() / (generated + ".scales.bak"),
        cleared.path() / (generated + ".scales.aside"),
        cleared.path() / (generated + ".scales.0"),
        cleared.path() / (generated + ".scales.0123"),
        cleared.path() / (generated + ".scales.abc"),
        cleared.path() / (generated + ".scales.123.bak"),
        cleared.path() / (generated + ".scales.123.partial"),
        cleared.path() / (generated + ".scales.999999999999"),
        cleared.path() / "layers-0123456789ABCDEF-016.scales",
        cleared.path() / "layers-0123456789abcdef-07.scales",
        cleared.path() / "layers-0123456789abcdef-0007.scales",
        cleared.path() / (generated + "-0"),
        orphanScale,
    };
    for (const auto &path : preservedFiles) writeText(path, "keep");
    const std::filesystem::path wrongTypeScales = cleared.path() / (generated + ".scales");
    const std::filesystem::path wrongTypeScalesInside = wrongTypeScales / "keep.txt";
    writeText(wrongTypeScalesInside, "keep");
    const std::filesystem::path bareDir = cleared.path() / "layers-0123456789abcdef-008";
    const std::filesystem::path bareDirInside = bareDir / "weights.bin";
    writeText(bareDirInside, "keep");
    const std::filesystem::path mixed = cleared.path() / (generated + "-unrelated");
    const std::filesystem::path nestedUnrelated = mixed / "weights.bin";
    writeText(nestedUnrelated, "unrelated weights");
    const std::string mixedBase = "layers-0123456789abcdef-009";
    const std::filesystem::path mixedProgram = cleared.path() / (mixedBase + "-0");
    writeText(mixedProgram / "model.mil", "mil");
    writeText(mixedProgram / "weights.bin", "weights");
    writeText(mixedProgram / "unrelated.txt", "keep");
    const std::string subdirBase = "layers-0123456789abcdef-010";
    const std::filesystem::path subdirProgram = cleared.path() / (subdirBase + "-0");
    writeText(subdirProgram / "model.mil", "mil");
    writeText(subdirProgram / "weights.bin", "weights");
    writeText(subdirProgram / "nested" / "keep.txt", "keep");
    const std::string badPartialBase = "layers-0123456789abcdef-011";
    const std::filesystem::path badPartialProgram = cleared.path() / (badPartialBase + "-0");
    writeText(badPartialProgram / "model.mil", "mil");
    writeText(badPartialProgram / "weights.bin", "weights");
    writeText(badPartialProgram / "model.mil.0123.partial", "keep");
    const std::string symlinkInsideBase = "layers-0123456789abcdef-012";
    const std::filesystem::path symlinkInsideProgram = cleared.path() / (symlinkInsideBase + "-0");
    const std::filesystem::path externalTarget = cleared.path() / "external-target.txt";
    writeText(externalTarget, "keep");
    writeText(symlinkInsideProgram / "weights.bin", "weights");
    std::filesystem::create_symlink(externalTarget, symlinkInsideProgram / "model.mil");
    const test::TemporaryDirectory externalProgram("splash-ane-layers-external");
    writeText(externalProgram.path() / "model.mil", "mil");
    writeText(externalProgram.path() / "weights.bin", "weights");
    const std::filesystem::path unsafeProgram = cleared.path() / "unsafe-program";
    std::filesystem::create_symlink(externalProgram.path(), unsafeProgram);
    std::string unsafeWrite;
    const std::array<uint8_t, 1> unsafeWeights{1};
    try {
      ane::Program("mil", unsafeWeights, ane::Program::Kept{"unsafe-program"}, limits, cleared.path());
    } catch (const std::exception &error) {
      unsafeWrite = error.what();
    }
    check(unsafeWrite.find("unsafe ANE program directory") != std::string::npos &&
              std::filesystem::is_symlink(std::filesystem::symlink_status(unsafeProgram)) &&
              presentNoFollow(externalProgram.path() / "model.mil") &&
              presentNoFollow(externalProgram.path() / "weights.bin"),
          "program construction refuses a linked program directory without changing its target");
    const std::string linkBase = "layers-0123456789abcdef-013";
    const std::filesystem::path dirLink = cleared.path() / (linkBase + "-0");
    const std::filesystem::path scaleLink = cleared.path() / (linkBase + ".scales");
    const std::filesystem::path tempScaleLink = cleared.path() / (linkBase + ".scales.4242");
    const std::filesystem::path danglingLink = cleared.path() / "layers-0123456789abcdef-014-1";
    std::filesystem::create_symlink(externalProgram.path(), dirLink);
    std::filesystem::create_symlink(externalTarget, scaleLink);
    std::filesystem::create_symlink(externalTarget, tempScaleLink);
    std::filesystem::create_symlink(cleared.path() / "missing-target", danglingLink);
    const std::vector<std::filesystem::path> preservedSymlinks{
        symlinkInsideProgram / "model.mil", dirLink, scaleLink, tempScaleLink, danglingLink};
    const uint32_t removed = AneLayers::clear(cleared.path(), limits);
    check(removed == 3 && !one.kept(0) && !one.kept(1) && !other.kept(0),
          std::to_string(removed) + " of a directory's 3 layers were removed");
    check(!presentNoFollow(cleared.path() / (realBase + "-0")) &&
              !presentNoFollow(cleared.path() / (realBase + ".scales")) &&
              !presentNoFollow(cleared.path() / (realBase + ".scales." + std::to_string(getpid()))),
          "real layer artifacts and generated temp files are removed");
    bool allPreserved = presentNoFollow(cleared.path() / "another file") && presentNoFollow(wrongTypeScalesInside) &&
                        presentNoFollow(bareDirInside) && presentNoFollow(nestedUnrelated) &&
                        presentNoFollow(mixedProgram / "model.mil") && presentNoFollow(mixedProgram / "weights.bin") &&
                        presentNoFollow(mixedProgram / "unrelated.txt") &&
                        presentNoFollow(subdirProgram / "model.mil") && presentNoFollow(subdirProgram / "weights.bin") &&
                        presentNoFollow(subdirProgram / "nested" / "keep.txt") &&
                        presentNoFollow(badPartialProgram / "model.mil") &&
                        presentNoFollow(badPartialProgram / "weights.bin") &&
                        presentNoFollow(badPartialProgram / "model.mil.0123.partial") &&
                        presentNoFollow(symlinkInsideProgram / "weights.bin") &&
                        presentNoFollow(externalProgram.path() / "model.mil") &&
                        presentNoFollow(externalProgram.path() / "weights.bin") && presentNoFollow(externalTarget);
    for (const auto &path : preservedFiles) allPreserved &= presentNoFollow(path);
    for (const auto &path : preservedSymlinks) allPreserved &= presentNoFollow(path);
    check(allPreserved, "clear preserves lookalikes, mixed directories, symlinks, and their targets");
    ane::Program::discard({mixedProgram.filename()}, limits, cleared.path());
    ane::Program::discard({dirLink.filename()}, limits, cleared.path());
    ane::Program::discard({symlinkInsideProgram.filename()}, limits, cleared.path());
    check(presentNoFollow(mixedProgram / "model.mil") && presentNoFollow(mixedProgram / "weights.bin") &&
              presentNoFollow(mixedProgram / "unrelated.txt") && presentNoFollow(dirLink) &&
              presentNoFollow(externalProgram.path() / "model.mil") &&
              presentNoFollow(symlinkInsideProgram / "model.mil") &&
              presentNoFollow(symlinkInsideProgram / "weights.bin") && presentNoFollow(externalTarget),
          "Program::discard preserves mixed directories and symlinks");
    check(!AneLayers::clear(cleared.path(), limits) && presentNoFollow(mixedProgram / "unrelated.txt") &&
              presentNoFollow(dirLink) && presentNoFollow(scaleLink) && presentNoFollow(orphanScale),
          "repeated clear leaves unrelated entries and symlinks untouched");
    const test::TemporaryDirectory orphaned("splash-ane-layers-orphan-scale");
    AneLayers orphanedLayers(backend, model.layers, {kChannels}, "orphan scale model", orphaned.path(), limits);
    orphanedLayers.build(0);
    const std::string orphanedBase = findLayerBase(orphaned.path());
    const std::filesystem::path orphanedScale = orphaned.path() / (orphanedBase + ".scales");
    const std::string orphanedContents = "unrelated exact-name scales";
    writeText(orphanedScale, orphanedContents);
    const std::string savedMil = readText(orphaned.path() / (orphanedBase + "-0") / "model.mil");
    std::filesystem::remove_all(orphaned.path() / (orphanedBase + "-0"));
    std::filesystem::remove_all(orphaned.path() / (orphanedBase + "-1"));
    const auto buildFailure = [&] {
      try {
        orphanedLayers.build(0);
        return std::string();
      } catch (const std::exception &error) {
        return std::string(error.what());
      }
    };
    const std::string orphanedBuildError = buildFailure();
    check(orphanedBuildError.find("orphan layer scales") != std::string::npos &&
              readText(orphanedScale) == orphanedContents && AneLayers::clear(orphaned.path(), limits) == 0 &&
              readText(orphanedScale) == orphanedContents,
          "replacement and clear preserve a regular orphan scale file");
    const std::filesystem::path forgedFirst = orphaned.path() / (orphanedBase + "-0");
    const std::filesystem::path forgedSecond = orphaned.path() / (orphanedBase + "-1");
    std::filesystem::create_directory(forgedFirst);
    const std::string emptyDirBuildError = buildFailure();
    orphanedLayers.forget(0);
    check(emptyDirBuildError.find("orphan layer scales") != std::string::npos &&
              presentNoFollow(forgedFirst) && readText(orphanedScale) == orphanedContents &&
              AneLayers::clear(orphaned.path(), limits) == 0 && presentNoFollow(forgedFirst) &&
              readText(orphanedScale) == orphanedContents,
          "a single empty matching program directory does not authorize deleting or replacing scales");
    std::filesystem::create_directory(forgedSecond);
    const std::string emptyPairBuildError = buildFailure();
    orphanedLayers.forget(0);
    check(emptyPairBuildError.find("orphan layer scales") != std::string::npos &&
              presentNoFollow(forgedFirst) && presentNoFollow(forgedSecond) &&
              readText(orphanedScale) == orphanedContents && AneLayers::clear(orphaned.path(), limits) == 0 &&
              presentNoFollow(forgedFirst) && presentNoFollow(forgedSecond) &&
              readText(orphanedScale) == orphanedContents,
          "two empty matching program directories do not authorize deleting or replacing scales");
    std::filesystem::remove(forgedSecond);
    const std::filesystem::path forgedPartial = forgedFirst / ("model.mil." + std::to_string(getpid()) + ".partial");
    writeText(forgedPartial, "partial");
    const std::string partialOnlyBuildError = buildFailure();
    orphanedLayers.forget(0);
    check(partialOnlyBuildError.find("orphan layer scales") != std::string::npos &&
              presentNoFollow(forgedPartial) && readText(orphanedScale) == orphanedContents &&
              AneLayers::clear(orphaned.path(), limits) == 0 && presentNoFollow(forgedPartial) &&
              readText(orphanedScale) == orphanedContents,
          "a partial-only matching program directory does not authorize deleting or replacing scales");
    std::filesystem::remove(forgedPartial);
    writeText(forgedFirst / "model.mil", "fake mil");
    writeText(forgedFirst / "weights.bin", "fake weights");
    check(buildFailure().find("orphan layer scales") != std::string::npos &&
              readText(orphanedScale) == orphanedContents,
          "fake program artifacts do not authorize replacing exact-name scales");
    std::filesystem::remove(forgedFirst / "weights.bin");
    writeText(forgedFirst / "model.mil", savedMil);
    check(buildFailure().find("orphan layer scales") != std::string::npos &&
              readText(orphanedScale) == orphanedContents,
          "matching model.mil without weights.bin does not authorize replacing exact-name scales");
    std::filesystem::remove_all(forgedFirst);
    std::filesystem::remove(orphanedScale);
    const std::filesystem::path symlinkScaleTarget = orphaned.path() / "keep-symlink-scale";
    writeText(symlinkScaleTarget, orphanedContents);
    std::filesystem::create_directory(forgedFirst);
    std::filesystem::create_symlink(symlinkScaleTarget, orphanedScale);
    check(AneLayers::clear(orphaned.path(), limits) == 0 && presentNoFollow(forgedFirst) &&
              presentNoFollow(orphanedScale) && readText(symlinkScaleTarget) == orphanedContents,
          "an empty matching program directory beside a symlinked scale file is preserved");
    const test::TemporaryDirectory rootTarget("splash-ane-layers-root-target");
    AneLayers rootTargetLayer(backend, model.layers, {kChannels}, "root target model", rootTarget.path(), limits);
    rootTargetLayer.build(0);
    const std::filesystem::path rootLink = cleared.path() / "root-symlink";
    std::filesystem::create_symlink(rootTarget.path(), rootLink);
    const std::filesystem::path rootLinkWithSlash = rootLink.string() + "/";
    const std::filesystem::path rootLinkDot = rootLink / ".";
    check(!AneLayers::clear(rootLink, limits) && !AneLayers::clear(rootLinkWithSlash, limits) &&
              !AneLayers::clear(rootLinkDot, limits) && rootTargetLayer.kept(0) && presentNoFollow(rootLink),
          "clear refuses root symlinks with or without trailing slash or dot");
    ane::Program::discard({findLayerBase(rootTarget.path()) + "-0"}, limits, rootLink);
    ane::Program::discard({findLayerBase(rootTarget.path()) + "-0"}, limits, rootLinkWithSlash);
    check(rootTargetLayer.kept(0) && presentNoFollow(rootLink),
          "Program::discard refuses symlinked cache roots");
    check(AneLayers::clear(rootTarget.path(), limits) == 1 && !rootTargetLayer.kept(0),
          "root target clears normally when addressed directly");
    const test::TemporaryDirectory partials("splash-ane-layers-partials");
    const std::string partialLayerPrefix = "layers-1111111111111111-";
    writeText(partials.path() / (partialLayerPrefix + "000-0") / "model.mil", "mil");
    writeText(partials.path() / (partialLayerPrefix + "000-0") / "weights.bin", "weights");
    writeText(partials.path() / (partialLayerPrefix + "000-0") / "model.mil.4242.partial", "partial");
    writeText(partials.path() / (partialLayerPrefix + "000-0") / "weights.bin.4242.partial", "partial");
    writeText(partials.path() / (partialLayerPrefix + "001-1") / "model.mil.4243.partial", "partial");
    std::filesystem::create_directory(partials.path() / (partialLayerPrefix + "002-0"));
    writeText(partials.path() / (partialLayerPrefix + "003-0") / "model.mil", "mil");
    writeText(partials.path() / (partialLayerPrefix + "004-1") / "weights.bin", "weights");
    writeText(partials.path() / (partialLayerPrefix + "005.scales"), "scales");
    writeText(partials.path() / (partialLayerPrefix + "006.scales.4244"), "partial scales");
    writeText(partials.path() / (partialLayerPrefix + "007.scales.bak"), "backup");
    const std::filesystem::path orphanScales = partials.path() / (partialLayerPrefix + "005.scales");
    const uint32_t partialsRemoved = AneLayers::clear(partials.path(), limits);
    check(partialsRemoved == 5 && presentNoFollow(orphanScales) &&
              presentNoFollow(partials.path() / (partialLayerPrefix + "007.scales.bak")) &&
              !AneLayers::clear(partials.path(), limits) && presentNoFollow(orphanScales),
          "clear removes partial sets and generated temporary names while keeping backups");
    const test::TemporaryDirectory siblingEmpty("splash-ane-layers-sibling-empty");
    const std::string siblingBase = "layers-2222222222222222-000";
    writeText(siblingEmpty.path() / (siblingBase + "-0") / "model.mil", "mil");
    writeText(siblingEmpty.path() / (siblingBase + "-0") / "weights.bin", "weights");
    std::filesystem::create_directory(siblingEmpty.path() / (siblingBase + "-1"));
    writeText(siblingEmpty.path() / (siblingBase + ".scales"), "scales");
    check(AneLayers::clear(siblingEmpty.path(), limits) == 1 &&
              !presentNoFollow(siblingEmpty.path() / (siblingBase + "-0")) &&
              !presentNoFollow(siblingEmpty.path() / (siblingBase + "-1")) &&
              !presentNoFollow(siblingEmpty.path() / (siblingBase + ".scales")),
          "clear removes a sibling empty directory and scales alongside a program directory with files");
    const test::TemporaryDirectory interrupted("splash-ane-layers-interrupted");
    AneLayers interruptedLayers(backend, model.layers, {kChannels}, "interrupted model", interrupted.path(), limits);
    interruptedLayers.build(0), interruptedLayers.build(1);
    const std::string interruptedKeep = "keep.txt";
    writeText(interrupted.path() / interruptedKeep, "keep");
    std::string interruptedError;
    try {
      static_cast<void>(AneLayers::clear(interrupted.path(), {limits.limit, [] { return true; }}));
    } catch (const ane::Interrupted &error) {
      interruptedError = error.what();
    }
    check(!interruptedError.empty() && presentNoFollow(interrupted.path() / interruptedKeep) &&
              interruptedLayers.kept(1) && !interruptedLayers.kept(0),
          "interrupted clear stops after first failure and keeps later layers and unrelated files");
    check(AneLayers::clear(interrupted.path(), limits) == 2 && !interruptedLayers.kept(0) &&
              !interruptedLayers.kept(1) && presentNoFollow(interrupted.path() / interruptedKeep),
          "retried clear finishes remaining partial and untouched layers");
    const test::TemporaryDirectory forgotten("splash-ane-layers-forget");
    AneLayers forgottenLayers(backend, model.layers, {kChannels}, "forget model", forgotten.path(), limits);
    forgottenLayers.build(0), forgottenLayers.build(1);
    std::string forgetZero, forgetOne;
    for (const auto &entry : std::filesystem::directory_iterator(forgotten.path())) {
      const std::string filename = entry.path().filename().string();
      if (filename.ends_with("-000.scales")) forgetZero = filename.substr(0, filename.size() - 7);
      if (filename.ends_with("-001.scales")) forgetOne = filename.substr(0, filename.size() - 7);
    }
    const std::filesystem::path forgetMixed = forgotten.path() / (forgetZero + "-0");
    writeText(forgetMixed / "unrelated.txt", "keep");
    const std::filesystem::path forgetTarget = forgotten.path() / "target-scales";
    writeText(forgetTarget, "keep");
    const std::filesystem::path forgetScaleLink = forgotten.path() / (forgetOne + ".scales");
    std::filesystem::remove(forgetScaleLink);
    std::filesystem::create_symlink(forgetTarget, forgetScaleLink);
    forgottenLayers.forget(0);
    forgottenLayers.forget(1);
    check(presentNoFollow(forgetMixed / "model.mil") && presentNoFollow(forgetMixed / "weights.bin") &&
              presentNoFollow(forgetMixed / "unrelated.txt") && !presentNoFollow(forgotten.path() / (forgetZero + "-1")) &&
              !presentNoFollow(forgotten.path() / (forgetZero + ".scales")) && presentNoFollow(forgetScaleLink) &&
              presentNoFollow(forgetTarget) && !presentNoFollow(forgotten.path() / (forgetOne + "-0")) &&
              !presentNoFollow(forgotten.path() / (forgetOne + "-1")),
          "forget preserves mixed program directories and symlinked scales");
    check(!AneLayers::clear(cleared.path() / "none", limits), "a missing directory had layers");
  }
  // Turned over 512, and an FFN alone.
  {
    std::vector<AneLayers::Layer> alone = model.layers;
    for (AneLayers::Layer &layer : alone) layer.output = nullptr;
    AneLayers wide(backend, alone, {kChannels, 512}, name, cache.path(), limits);
    wide.build(2);
    wide.load(2);
    const std::vector<Rows> all = std::exchange(rows, {});
    for (const ops::ane_products::Product &product : wide.source().products()) rows.push_back(rowsOf(backend, product, 512));
    check(rows.size() == 2, "an FFN's two products alone");
    runNow(wide, 2);
    compare(wide, 2, "turned over 512", 0.02);
    rows = all;
  }

  // Down's rows in several surfaces.
  {
    const Model big = longModelOf(backend);
    AneLayers wide(backend, big.layers, {kLongChannels}, name, cache.path(), limits);
    check(wide.source().products().at(1).segments.size() > 1, "a long down reads one surface");
    wide.build(0);
    wide.load(0);
    const std::vector<Rows> all = std::exchange(rows, {});
    for (const ops::ane_products::Product &product : wide.source().products()) rows.push_back(rowsOf(backend, product, product.name == "gu" ? 128 : 512));
    runNow(wide, 0);
    for (const Rows &one : rows) {
      const double off = errorOf(one, big.weights[0], wide, 0, kLongIntermediate, kLongChannels);
      check(off < 0.02, "several surfaces, " + one.product + ": " + std::to_string(off * 100) + "% off");
      std::cout << "several surfaces, " << one.product << ": " << off * 100 << "% off\n";
    }
    wide.unload(0);
    rows = all;
  }

  // Every layer twice, two of them loaded at a time.
  {
    ane::Window window(kLayers, 2, {[&](uint32_t layer) { layers.load(layer); }, [&](uint32_t layer) { layers.unload(layer); }});
    for (int pass = 0; pass < 2; ++pass) {
      std::mutex mutex;
      std::condition_variable changed;
      uint32_t ended = 0;
      std::string wrong;
      window.start({[&](uint32_t layer) {
                      // One at a time: the layers share their surfaces here.
                      runNow(layers, layer);
                      compare(layers, layer, "in turn", 0.02);
                      window.ended(layer);
                      std::lock_guard lock(mutex);
                      ++ended;
                      changed.notify_all();
                    },
                    [&](const std::string &reason) {
                      std::lock_guard lock(mutex);
                      wrong = reason;
                      changed.notify_all();
                    }});
      std::unique_lock lock(mutex);
      check(changed.wait_for(lock, std::chrono::seconds(60), [&] { return ended == kLayers || !wrong.empty(); }) && wrong.empty(), "a pass over the layers: " + wrong);
    }
    check(window.loadedPrograms() <= 2, "more layers loaded than places");
  }

  // Shapes it does not take.
  using Layer = AneLayers::Layer;
  const auto refused = [&](std::vector<Layer> given, AneLayers::Options options) { return AneLayers::unsupported(given, options) != nullptr; };
  const std::vector<Layer> &good = model.layers;
  check(!refused(good, {kChannels}), "the model itself is refused");
  check(refused({}, {kChannels}) && refused(good, {0}) && refused(good, {kChannels + 1}) && refused(good, {kIntermediate + 512}) &&
            refused(good, {kChannels, 256}), "no layers, or a share or a block it does not take");
  check(refused(good, {kChannels, 4096}), "a turn over more inputs than there are");
  std::vector<Layer> odd = good;
  for (Layer &layer : odd) layer.output = layer.down;
  check(refused(odd, {kChannels}), "an output projection of half a block of inputs");
  odd = good;
  odd[1].output = nullptr;
  check(refused(odd, {kChannels}), "an output projection in some layers alone");
  odd = good;
  std::swap(odd[2].gate, odd[2].down);
  check(refused(odd, {kChannels}), "layers that differ in shape");
  odd = good;
  odd[0].up = nullptr;
  check(refused(odd, {kChannels}), "a layer without all of its FFN");
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) return 2;
  try {
    run(argv[1]);
  } catch (const std::exception &error) {
    std::cout << "FAIL " << error.what() << '\n';
    return 1;
  }
  if (!failures) std::cout << "ane-layers: all checks passed\n";
  return failures ? 1 : 0;
}
