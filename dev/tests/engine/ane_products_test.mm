// runtime/ops/AneProducts.hpp: how products are cut and laid out, and programs of them on the Neural Engine against
// exact integer sums, with weights of several segments and of more outputs than a convolution takes. Usage:
// ane-products METALLIB [layout]
#include "AneProgramFixture.hpp"
#include "TestFiles.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/AneProducts.hpp"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <vector>

using namespace splash;
using namespace splash::ops::ane_products;
using test::thrown;

namespace {

int failures = 0;
void check(bool value, const std::string &what) {
  if (value) return;
  std::cout << "  FAIL " << what << '\n';
  ++failures;
}
std::string listed(const std::vector<uint32_t> &values) {
  std::string text;
  for (const uint32_t value : values) text += (text.empty() ? "" : " ") + std::to_string(value);
  return text;
}

void layout() {
  check(listed(parts(33792, 512, kMostBlock)) == "16896 16896", "33 units twice are two blocks: " + listed(parts(33792, 512, kMostBlock)));
  check(listed(parts(16896, 512, kMostSegment)) == "5632 5632 5632", "33 units are three segments: " + listed(parts(16896, 512, kMostSegment)));
  check(listed(parts(16384, 512, kMostSegment)) == "5632 5632 5120", "32 units are three segments: " + listed(parts(16384, 512, kMostSegment)));
  check(listed(parts(100, 512, kMostSegment)) == "100", "less than a unit is one part");
  check(listed(parts(1100, 512, 1024)) == "1024 76", "the last part takes what is left: " + listed(parts(1100, 512, 1024)));
  {
    const auto refused = [](std::vector<Product> products) {
      return thrown<std::invalid_argument>([&] { Source source(std::move(products)); });
    };
    check(refused({{"a", 0, {512}}}) == "the Neural Engine takes no product a", "a product without outputs");
    check(refused({{"a", 128, {}}}) == "the Neural Engine takes no product a", "a product without inputs");
    check(refused({{"a", 128, {512}}, {"a", 128, {512}}}) == "the Neural Engine takes no product a", "two products of a name");
    check(refused({{"a", 128, {kMostSegment + 1}}}).starts_with("the Neural Engine takes no 7681 inputs"), "a segment too wide");
    check(refused({{"a", 128, std::vector<uint32_t>(9, 7680)}}) == "the Neural Engine takes no product a", "sums past fp16");
    check(refused({}) == "a Neural Engine program of no products", "no products");
  }
  // Functions of several rows: named by them, the whole rows' by the product alone, over the same constants.
  {
    const std::vector<Product> one{{"a", 128, {512}}};
    const Source whole(one), every(one, everyRows());
    check(listed(everyRows()) == "256 512 768 1024", "every size: " + listed(everyRows()));
    check(every.constants().size() == whole.constants().size() && every.blob() == whole.blob(), "a size more takes weights of its own");
    check(whole.functionFor(0, 1) == "a" && every.functionFor(0, 1) == "a_256" && every.functionFor(0, 256) == "a_256" &&
              every.functionFor(0, 257) == "a_512" && every.functionFor(0, 768) == "a_768" && every.functionFor(0, 769) == "a" &&
              every.functionFor(0, kRows) == "a", "the least function that holds the rows");
    const std::string text = every.text(), own = whole.text();
    check(text.find("func a<ios18>") != std::string::npos && text.find("func a_256<ios18>") != std::string::npos &&
              own.find("func a_") == std::string::npos, "the functions the text has");
    check(text.find(own.substr(own.find("    func a<"), own.rfind('}') - own.find("    func a<"))) != std::string::npos,
          "the function of the whole rows changed beside the others");
    const auto rows = [&](std::vector<uint32_t> given) { return thrown<std::invalid_argument>([&] { Source source(one, std::move(given)); }); };
    const std::string no = "a Neural Engine program of rows it does not run";
    check(rows({}) == no && rows({256}) == no && rows({0, kRows}) == no && rows({300, kRows}) == no && rows({512, 256, kRows}) == no &&
              rows({256, 256, kRows}) == no && rows({kRows, 2 * kRows}) == no, "rows no function runs");
    for (const uint32_t past : {0U, kRows + 1})
      check(thrown<std::invalid_argument>([&] { static_cast<void>(every.functionFor(0, past)); }) == "rows no function of a Neural Engine program takes",
            std::to_string(past) + " rows have a function");
  }
  // Every weight of every product lies in one constant, no two constants
  // share a byte, and the blob's records say where they lie.
  const Source source({{"gu", 33792, {6656}}, {"dn", 6656, {5632, 5632, 5632}}});
  const std::vector<uint8_t> blob = source.blob();
  uint32_t count = 0;
  std::memcpy(&count, blob.data(), 4);
  check(count == source.constants().size() && count == 5, "five constants");
  uint64_t end = 64, weights = 0;
  std::vector<uint64_t> covered(2);
  for (const Constant &constant : source.constants()) {
    uint32_t sentinel = 0, type = 0;
    uint64_t bytes = 0, offset = 0;
    std::memcpy(&sentinel, blob.data() + constant.record, 4);
    std::memcpy(&type, blob.data() + constant.record + 4, 4);
    std::memcpy(&bytes, blob.data() + constant.record + 8, 8);
    std::memcpy(&offset, blob.data() + constant.record + 16, 8);
    check(sentinel == 0xdeadbeef && type == 4 && bytes == uint64_t{constant.outputs} * constant.inputs && offset == constant.offset,
          "a constant's record");
    check(constant.record >= end && constant.offset >= constant.record + 24 && constant.record % 64 == 0 && constant.offset % 64 == 0,
          "constants lie one after the other");
    end = constant.offset + bytes;
    weights += bytes;
    covered[constant.product] += bytes;
  }
  check(end <= source.blobBytes() && blob.size() == source.blobBytes(), "the blob holds every constant");
  check(covered[0] == 33792ULL * 6656 && covered[1] == 6656ULL * 16896, "every weight has its place");
  check(source.blobBytes() - weights < 4096, "the blob is little more than its weights");
  if (!failures) std::cout << "ane-products layout: all checks passed\n";
}

void products(const char *metallib) {
  metal::MetalBackend backend(metallib);
  // One of more outputs than a convolution takes, one of three segments, and
  // one row of outputs past a whole 128.
  const Source source({{"wide", kMostBlock + 640, {384}}, {"deep", 640, {512, 256, 1152}}, {"odd", 200, {320}}}, everyRows());
  std::mt19937 random(20261224);
  std::vector<uint8_t> blob = source.blob();
  for (const Constant &constant : source.constants())
    for (uint64_t i = 0; i < uint64_t{constant.outputs} * constant.inputs; ++i)
      blob[constant.offset + i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(random() % 255) - 127));
  // A row of the largest weights, whose sums are the largest there are.
  const auto weight = [&](uint32_t product, uint32_t output, uint32_t input) -> int8_t & {
    for (const Constant &constant : source.constants())
      if (constant.product == product && output >= constant.firstOutput && output < constant.firstOutput + constant.outputs &&
          input >= constant.firstInput && input < constant.firstInput + constant.inputs)
        return reinterpret_cast<int8_t &>(blob[constant.offset + uint64_t{output - constant.firstOutput} * constant.inputs + input - constant.firstInput]);
    throw std::logic_error("a weight without a place");
  };
  for (uint32_t input = 0; input < source.products()[1].inputs(); ++input) weight(1, 3, input) = 127;

  const test::TemporaryDirectory cache("ane-products");
  const ane::Program::Limits limits{std::chrono::seconds(120), {}};
  const metal::SharedEvent event = backend.newSharedEvent();
  uint64_t value = 0;
  const auto run = [&](ane::Program &program, const std::string &title) {
  for (uint32_t index = 0; index < source.products().size(); ++index) {
    const Product &product = source.products()[index];
    const uint32_t procedure = program.procedure(product.name);
    std::vector<ane::Surface> inputs(product.segments.size());
    std::vector<int8_t> x(uint64_t{product.inputs()} * kRows);
    for (int8_t &one : x) one = static_cast<int8_t>(static_cast<int>(random() % 255) - 127);
    for (uint32_t input = 0; input < product.inputs(); ++input) x[uint64_t{input} * kRows + 7] = 127, x[uint64_t{input} * kRows + 9] = 0;
    for (const std::string &name : program.inputs(procedure)) {
      const uint32_t segment = static_cast<uint32_t>(std::stoul(name.substr(1)));
      uint32_t first = 0;
      for (uint32_t before = 0; before < segment; ++before) first += product.segments[before];
      ane::Surface surface = ane::Surface::create(backend, product.segments[segment], kRows, ane::Surface::Element::Int8);
      for (uint32_t input = 0; input < product.segments[segment]; ++input)
        std::memcpy(static_cast<int8_t *>(surface.buffer.contents()) + uint64_t{input} * surface.strideBytes, x.data() + uint64_t{first + input} * kRows, kRows);
      inputs[&name - program.inputs(procedure).data()] = std::move(surface);
    }
    const ane::Surface output = ane::Surface::create(backend, product.outputs, kRows, ane::Surface::Element::Float16);
    std::fill_n(static_cast<uint16_t *>(output.buffer.contents()), output.buffer.sizeBytes() / 2, uint16_t{0x7e00});
    std::mutex mutex;
    std::condition_variable changed;
    std::optional<bool> done;
    const uint64_t wait = ++value, signal = ++value;
    event.signal(wait);
    program.enqueue(program.bind(procedure, inputs, output), event, wait, signal, [&](bool success) {
      std::lock_guard lock(mutex);
      done = success;
      changed.notify_all();
    });
    {
      std::unique_lock lock(mutex);
      changed.wait_for(lock, std::chrono::seconds(20), [&] { return done.has_value(); });
    }
    check(done == true, product.name + " runs");
    if (done != true) std::_Exit(1); // it may still write the surfaces
    // Rows on both sides of the row blocks' edges, and outputs on both sides
    // of the convolutions'.
    double worst = 0;
    uint64_t compared = 0, nonzero = 0;
    for (uint32_t row : {0U, 7U, 9U, 255U, 256U, 511U, 512U, 700U, 767U, 768U, 1023U})
      for (uint32_t out = 0; out < product.outputs; out += product.outputs > 2000 && out > 40 && out + 700 < product.outputs && (out < 9400 || out > 9700) ? 61 : 1) {
        int64_t sum = 0;
        for (const Constant &constant : source.constants()) {
          if (constant.product != index || out < constant.firstOutput || out >= constant.firstOutput + constant.outputs) continue;
          const int8_t *weights = reinterpret_cast<const int8_t *>(blob.data() + constant.offset) + uint64_t{out - constant.firstOutput} * constant.inputs;
          for (uint32_t input = 0; input < constant.inputs; ++input) sum += int64_t{weights[input]} * x[uint64_t{constant.firstInput + input} * kRows + row];
        }
        const double exact = static_cast<double>(sum) / 16384.0;
        const float got = static_cast<float>(static_cast<const _Float16 *>(output.buffer.contents())[uint64_t{out} * (output.strideBytes / 2) + row]);
        // Each segment's sum and each addition round once to fp16.
        const double scale = std::max(std::abs(exact), 8.0);
        const double error = std::isfinite(got) ? std::abs(got - exact) / scale : INFINITY;
        worst = std::max(worst, error);
        nonzero += sum != 0;
        ++compared;
      }
    check(worst < product.segments.size() * 0x1p-10, title + ", " + product.name + "'s values: the worst is off by " + std::to_string(worst / 0x1p-11) + " halves of a step");
    check(nonzero > compared * 8 / 10, product.name + " has values to compare");
    std::cout << title << ", " << product.name << ": " << compared << " values, the worst " << worst / 0x1p-11 << " x 2^-11 off\n";
    for (const uint32_t rows : source.rows()) {
      const uint32_t least = program.procedure(source.functionFor(index, rows));
      const ane::Surface part = ane::Surface::create(backend, product.outputs, kRows, ane::Surface::Element::Float16);
      std::fill_n(static_cast<uint16_t *>(part.buffer.contents()), part.buffer.sizeBytes() / 2, uint16_t{0x7e00});
      std::vector<ane::Surface> given;
      for (const std::string &name : program.inputs(least))
        given.push_back(inputs[static_cast<size_t>(std::ranges::find(program.inputs(procedure), name) - program.inputs(procedure).begin())]);
      const uint64_t from = ++value, to = ++value;
      event.signal(from);
      done.reset();
      program.enqueue(program.bind(least, given, part), event, from, to, [&](bool success) {
        std::lock_guard lock(mutex);
        done = success;
        changed.notify_all();
      });
      {
        std::unique_lock lock(mutex);
        changed.wait_for(lock, std::chrono::seconds(20), [&] { return done.has_value(); });
      }
      check(done == true, product.name + " runs on " + std::to_string(rows) + " rows");
      if (done != true) std::_Exit(1);
      const auto *const all = static_cast<const uint16_t *>(output.buffer.contents()), *const own = static_cast<const uint16_t *>(part.buffer.contents());
      uint64_t wrong = 0, past = 0;
      for (uint64_t out = 0; out < product.outputs; ++out)
        for (uint32_t row = 0; row < kRows; ++row) {
          const uint64_t at = out * (output.strideBytes / 2) + row;
          if (row < rows) wrong += own[at] != all[at];
          else past += own[at] != 0x7e00;
        }
      check(!wrong && !past, title + ", " + product.name + " of " + std::to_string(rows) + " rows: " + std::to_string(wrong) +
                                 " values are not the whole function's, " + std::to_string(past) + " past its rows were written");
    }
  }
  };
  {
    ane::Program program(source.text(), blob, limits, cache.path());
    run(program, "by its hash");
  }
  // Under a name: opened again without its weights, which it does not read,
  // loaded and unloaded in turn as a layer's is.
  const std::string key = "layer-" + std::to_string(random());
  const ane::Program::Kept kept{key};
  check(thrown<std::runtime_error>([&] { ane::Program program(kept, limits, cache.path()); }) == "ANE program is not kept",
        "a program nobody kept");
  { ane::Program program(source.text(), blob, kept, limits, cache.path()); }
  {
    ane::Program program(kept, limits, cache.path());
    check(thrown<std::invalid_argument>([&] { static_cast<void>(program.procedure("wide")); }) == "ANE program has no function wide",
          "a program not loaded yet has no procedures");
    program.load(limits);
    run(program, "kept");
    program.unload(limits);
    program.load(limits);
    run(program, "kept, loaded again");
  }
  // Other weights under the name take the place of the ones it had.
  for (const Constant &constant : source.constants())
    for (uint64_t i = 0; i < uint64_t{constant.outputs} * constant.inputs; ++i)
      blob[constant.offset + i] = static_cast<uint8_t>(-static_cast<int8_t>(blob[constant.offset + i]));
  { ane::Program program(source.text(), blob, kept, limits, cache.path()); }
  {
    ane::Program program(kept, limits, cache.path());
    program.load(limits);
    run(program, "replaced");
  }
  if (!failures) std::cout << "ane-products: all checks passed\n";
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) return 2;
  try {
    layout();
    if (argc < 3) products(argv[1]);
  } catch (const std::exception &error) {
    std::cout << "FAIL " << error.what() << '\n';
    return 1;
  }
  return failures ? 1 : 0;
}
