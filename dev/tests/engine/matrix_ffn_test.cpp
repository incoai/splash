// cpu::MatrixFfn, a share of a SwiGLU FFN on the CPU's matrix units, against
// the same arithmetic in fp64 loops over the same int8 rows and weights:
// every row count's output and token scales, one thread's bits and two's, the
// floor of a quiet token's peak, jobs queued together in their order, and
// that a job waits for its `ready`. Its products: the bits of plain loops,
// alone and in the middle of a job, whose own bits stay, and which they end
// before.
//
//   matrix-ffn          the checks
//   matrix-ffn time     milliseconds of Muse Glimmer's shares, 512 rows

#include "cpu/Doze.hpp"
#include "cpu/MatrixFfn.hpp"
#ifdef SPLASH_CPU_INSTRUMENTATION
#include "cpu/MatrixFfnInstrumentation.hpp"
#endif
#include "metal/abi/AneFfn.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <iostream>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using splash::cpu::MatrixFfn;
#ifdef SPLASH_CPU_INSTRUMENTATION
using splash::cpu::MatrixFfnInstrumentation;
#endif
constexpr uint32_t kPanel = MatrixFfn::kPanel, kRotation = MatrixFfn::kRotation;

void require(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}

std::array<float, kRotation> signsOf(std::mt19937 &random) {
  std::array<float, kRotation> signs{};
  for (float &sign : signs) sign = random() & 1 ? -1.0f : 1.0f;
  return signs;
}

// Row-major int8 [rows][width] in the outer products' order.
std::vector<int8_t> packed(const std::vector<int8_t> &values, uint32_t rows, uint32_t width) {
  const uint32_t panels = (rows + kPanel - 1) / kPanel;
  std::vector<int8_t> out(uint64_t{panels} * kPanel * width);
  for (uint32_t row = 0; row < rows; ++row)
    for (uint32_t i = 0; i < width; ++i)
      out[uint64_t{row / kPanel} * kPanel * width + uint64_t{i / 4} * kPanel * 4 + row % kPanel * 4 + i % 4] =
          values[uint64_t{row} * width + i];
  return out;
}

struct Case final {
  uint32_t hidden, channels, rows;
  std::array<float, kRotation> signs{};
  std::vector<int8_t> x, gate, up, down;              // row-major
  std::vector<int8_t> px, pgate, pup, pdown;          // packed
  std::vector<_Float16> tx, sg, su, sd;

  Case(uint32_t hidden_, uint32_t channels_, uint32_t rows_, uint32_t seed, float loudness = 1.0f)
      : hidden(hidden_), channels(channels_), rows(rows_) {
    std::mt19937 random(seed);
    signs = signsOf(random);
    const auto codes = [&](uint64_t count) {
      std::vector<int8_t> values(count);
      for (int8_t &value : values) value = int8_t(int(random() % 255) - 127);
      return values;
    };
    // Scales that give gate values of a few units, each row and token its own.
    const auto scales = [&](uint32_t count, float about) {
      std::vector<_Float16> values(count);
      for (_Float16 &value : values) value = _Float16(about * (0.5f + float(random() % 1000) / 1000.0f));
      return values;
    };
    x = codes(uint64_t{rows} * hidden), gate = codes(uint64_t{channels} * hidden), up = codes(uint64_t{channels} * hidden),
    down = codes(uint64_t{hidden} * channels);
    px = packed(x, rows, hidden), pgate = packed(gate, channels, hidden), pup = packed(up, channels, hidden),
    pdown = packed(down, hidden, channels);
    tx = scales(rows, 0.25f * loudness), sg = scales(channels, 1.0f), su = scales(channels, 0.5f), sd = scales(hidden, 0.125f);
    tx.resize((rows + kPanel - 1) / kPanel * kPanel, _Float16(1.0f));
  }
  MatrixFfn::Weights weights() const { return {pgate.data(), pup.data(), pdown.data(), sg.data(), su.data(), sd.data()}; }
};

struct Output final {
  uint32_t stride;
  std::vector<_Float16> values;
};

Output run(const Case &c, uint32_t threads, uint32_t stride = 544) {
  Output out{stride, std::vector<_Float16>(uint64_t{c.hidden + 1} * stride, _Float16(-7.0f))};
  MatrixFfn share({c.hidden, c.channels}, 512, c.signs, threads);
  std::mutex mutex;
  std::condition_variable wake;
  bool done = false;
  share.queue({[] { return true; },
               c.weights(),
               {c.px.data(), c.tx.data(), out.values.data(), stride, c.rows},
               [&] {
                 std::lock_guard lock(mutex);
                 done = true;
                 wake.notify_all();
               }});
  std::unique_lock lock(mutex);
  require(wake.wait_for(lock, std::chrono::seconds(20), [&] { return done; }), "a job did not end");
  return out;
}

// The fp64 loops, and the most the share may be off them: a code at a tie may
// round either way in fp32, one step of 254 on one input of down.
// Returns the largest peak of a token before the floor.
double compare(const Case &c, const Output &out, const std::string &name) {
  constexpr double unit = ANE_FFN_INT8_UNIT, peakCode = ANE_FFN_INT8_PEAK;
  double worst = 0.0, error = 0.0, power = 0.0, loudest = 0.0;
  for (uint32_t token = 0; token < c.rows; ++token) {
    std::vector<double> h(c.channels), rotated(c.channels);
    for (uint32_t channel = 0; channel < c.channels; ++channel) {
      int64_t g = 0, u = 0;
      for (uint32_t i = 0; i < c.hidden; ++i) {
        const int64_t value = c.x[uint64_t{token} * c.hidden + i];
        g += value * c.gate[uint64_t{channel} * c.hidden + i];
        u += value * c.up[uint64_t{channel} * c.hidden + i];
      }
      const double gated = double(g) / (unit * unit) * double(c.sg[channel]) * double(c.tx[token]);
      h[channel] = gated / (1.0 + std::exp(-gated)) * double(u) / (unit * unit) * double(c.su[channel]);
    }
    double peak = 0.0;
    for (uint32_t channel = 0; channel < c.channels; ++channel) {
      const uint32_t base = channel / kRotation * kRotation, output = channel % kRotation;
      double sum = 0.0;
      for (uint32_t i = 0; i < kRotation; ++i) sum += (std::popcount(output & i) & 1 ? -1.0 : 1.0) * double(c.signs[i]) * h[base + i];
      rotated[channel] = sum / std::sqrt(double(kRotation));
      peak = std::max(peak, std::abs(rotated[channel]));
    }
    loudest = std::max(loudest, peak);
    peak = std::max(peak, 0x1p-9);
    const double scale = double(out.values[uint64_t{c.hidden} * out.stride + token]);
    require(std::abs(scale - peak * unit / peakCode) <= 0.002 * scale, name + ": token " + std::to_string(token) +
                "'s scale is " + std::to_string(scale) + ", not " + std::to_string(peak * unit / peakCode));
    std::vector<int64_t> codes(c.channels);
    for (uint32_t channel = 0; channel < c.channels; ++channel) codes[channel] = std::llrint(rotated[channel] * peakCode / peak);
    for (uint32_t output = 0; output < c.hidden; ++output) {
      int64_t sum = 0;
      for (uint32_t i = 0; i < c.channels; ++i) sum += codes[i] * c.down[uint64_t{output} * c.channels + i];
      const double expected = double(sum) / (unit * unit) * double(c.sd[output]),
                   got = double(out.values[uint64_t{output} * out.stride + token]);
      const double step = 127.0 / (unit * unit) * double(c.sd[output]);
      worst = std::max(worst, std::abs(got - expected) / step);
      error += (got - expected) * (got - expected), power += expected * expected;
    }
  }
  const double relative = std::sqrt(error / power);
  std::cout << name << ": RMS error " << relative << ", worst " << worst << " code steps\n";
  require(relative < 5e-4 && worst < 3.0, name + ": differs from the fp64 loops");
  // Rows past the panels of the job's are not written.
  for (uint32_t row = (c.rows + kPanel - 1) / kPanel * kPanel; row < out.stride; ++row)
    require(out.values[row] == _Float16(-7.0f), name + ": wrote past its panels of rows");
  return loudest;
}

void checks() {
  for (const uint32_t rows : {1u, 31u, 32u, 33u, 100u}) {
    const Case c(640, 1024, rows, 100 + rows);
    const Output two = run(c, 2);
    compare(c, two, std::to_string(rows) + " rows");
    const Output one = run(c, 1);
    require(!std::memcmp(one.values.data(), two.values.data(), one.values.size() * sizeof(_Float16)),
            std::to_string(rows) + " rows: one thread's bits are not two's");
  }
  compare(Case(6656, 512, 40, 7), run(Case(6656, 512, 40, 7), 2), "Muse Glimmer's hidden size");
  {
    const Case quiet(640, 512, 32, 9, 0x1p-15f);
    const Output out = run(quiet, 2);
    require(compare(quiet, out, "a peak under the floor") < 0x1p-9, "the quiet tokens are not under the floor");
    for (uint32_t token = 0; token < 32; ++token)
      require(out.values[640ull * out.stride + token] == _Float16(0x1p-9f * ANE_FFN_INT8_UNIT / ANE_FFN_INT8_PEAK),
              "a quiet token's scale is not the floor's");
  }
  {
    // Jobs queued together, each waiting for the one before: they run in order, none before its `ready`.
    const Case c(640, 1024, 64, 11);
    const Output expected = run(c, 2);
    MatrixFfn share({c.hidden, c.channels}, 512, c.signs);
    std::atomic<uint32_t> gate{0}, ended{0};
    std::vector<Output> outs(5, Output{544, std::vector<_Float16>(uint64_t{c.hidden + 1} * 544, _Float16(-7.0f))});
    for (uint32_t job = 0; job < outs.size(); ++job)
      share.queue({[&, job] { return gate.load() > job; }, c.weights(),
                   {c.px.data(), c.tx.data(), outs[job].values.data(), 544, c.rows},
                   [&, job] { if (ended.load() == job) ended.fetch_add(1); }});
    for (uint32_t job = 0; job < outs.size(); ++job) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      require(ended.load() == job && outs[job].values[0] == _Float16(-7.0f), "a job ran before it was ready");
      gate.store(job + 1);
      for (uint32_t wait = 0; ended.load() == job && wait < 2000; ++wait) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      require(ended.load() == job + 1, "a job did not end after the one before it");
      require(!std::memcmp(outs[job].values.data(), expected.values.data(), expected.values.size() * sizeof(_Float16)),
              "a queued job's bits are not a lone one's");
    }
    require(share.placement().jobs == outs.size(), "the jobs run were not counted");
  }
  for (const MatrixFfn::Shape shape : {MatrixFfn::Shape{640, 500}, MatrixFfn::Shape{650, 512}, MatrixFfn::Shape{640, 0}}) {
    bool refused = false;
    try {
      MatrixFfn share(shape, 512, Case(640, 512, 1, 1).signs);
    } catch (const std::invalid_argument &) { refused = true; }
    require(refused, "a share of broken panels or rotations was made");
  }
}

// A matrix by int8 rows, and the bits the share's product must have.
struct ProductCase final {
  uint32_t hidden, outputs, rows;
  std::vector<int8_t> px, pw;
  std::vector<int32_t> expected;

  ProductCase(uint32_t hidden_, uint32_t outputs_, uint32_t rows_, uint32_t seed)
      : hidden(hidden_), outputs(outputs_), rows(rows_), expected(uint64_t{rows} * outputs) {
    std::mt19937 random(seed);
    std::vector<int8_t> x(uint64_t{rows} * hidden), w(uint64_t{outputs} * hidden);
    for (auto *codes : {&x, &w})
      for (int8_t &value : *codes) value = int8_t(int(random() % 255) - 127);
    px = packed(x, rows, hidden), pw = packed(w, outputs, hidden);
    for (uint32_t row = 0; row < rows; ++row)
      for (uint32_t output = 0; output < outputs; ++output) {
        int32_t sum = 0;
        for (uint32_t i = 0; i < hidden; ++i) sum += int32_t{x[uint64_t{row} * hidden + i]} * w[uint64_t{output} * hidden + i];
        expected[uint64_t{row} * outputs + output] = sum;
      }
  }
  MatrixFfn::Product product(std::vector<int32_t> &out, std::function<bool()> ready, std::function<void()> done) const {
    return {std::move(ready), pw.data(), px.data(), out.data(), rows, std::move(done)};
  }
  static constexpr int32_t kUntouched = -7;
  void check(const std::vector<int32_t> &out, const std::string &name) const {
    constexpr uint32_t kPiece = MatrixFfn::kProductPiece;
    for (uint64_t i = 0; i < expected.size(); ++i) {
      const uint64_t row = i / outputs, output = i % outputs;
      const int32_t got = out[output / kPiece * kPiece * rows + row * kPiece + output % kPiece];
      require(got == expected[i], name + ": row " + std::to_string(row) + ", output " + std::to_string(output) + " is " +
                                      std::to_string(got) + ", not " + std::to_string(expected[i]));
    }
    for (uint64_t i = expected.size(); i < out.size(); ++i) require(out[i] == kUntouched, name + ": wrote past its rows");
  }
};

void until(const std::atomic<uint32_t> &value, uint32_t least, const std::string &what) {
  for (uint32_t wait = 0; value.load() < least; ++wait) {
    require(wait < 20000, what);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

void products() {
  std::mt19937 random(5);
  const std::array<float, kRotation> signs = signsOf(random);
  for (const uint32_t threads : {1u, 2u, 3u})
    for (const uint32_t rows : {1u, 33u, 100u}) {
      const ProductCase c(640, 256, rows, 40 + rows);
      std::vector<int32_t> out(c.expected.size() + 3 * c.outputs, ProductCase::kUntouched);
      std::atomic<uint32_t> ended{0};
      MatrixFfn share({640, 512, 256}, 128, signs, threads);
      share.queue(c.product(out, [] { return true; }, [&] { ended.fetch_add(1); }));
      until(ended, 1, "a product alone did not end");
      c.check(out, "a product of " + std::to_string(rows) + " rows alone");
    }
  // In the middle of a job: it ends first, and both have their bits.
  {
    const Case job(640, 4096, 512, 21);
    const ProductCase c(640, 2048, 512, 22);
    const Output expected = run(job, 2);
    uint32_t before = 0;
    constexpr uint32_t kRounds = 40;
    MatrixFfn share({640, 4096, 2048}, 512, job.signs);
    for (uint32_t round = 0; round < kRounds; ++round) {
      Output output{544, std::vector<_Float16>(uint64_t{job.hidden + 1} * 544, _Float16(-7.0f))};
      std::vector<int32_t> out(c.expected.size(), ProductCase::kUntouched);
      std::atomic<uint32_t> started{0}, ended{0}, place{0}, productPlace{0};
      share.queue({[&] { started = 1; return true; }, job.weights(),
                   {job.px.data(), job.tx.data(), output.values.data(), 544, job.rows},
                   [&] { place = ended.fetch_add(1) + 1; }});
      // Ready a little into the job, at another place of it each round.
      std::atomic<bool> ready{false};
      share.queue(c.product(out, [&] { return ready.load(); }, [&] { productPlace = ended.fetch_add(1) + 1; }));
      while (!started) std::this_thread::yield();
      for (const auto at = std::chrono::steady_clock::now() + std::chrono::microseconds(10 * round);
           std::chrono::steady_clock::now() < at;) std::this_thread::yield();
      ready = true;
      until(ended, 2, "a job and its product did not end");
      c.check(out, "a product in a job, round " + std::to_string(round));
      require(!std::memcmp(output.values.data(), expected.values.data(), expected.values.size() * sizeof(_Float16)),
              "a job a product interrupted has other bits, round " + std::to_string(round));
      until(place, 1, "a job has no place"), until(productPlace, 1, "a product has no place");
      before += productPlace.load() < place.load();
    }
    std::cout << "products ended before the job they were asked in " << before << " of " << kRounds << " times\n";
    require(before >= kRounds * 3 / 4, "a product waited for the job it was asked in");
#ifdef SPLASH_CPU_INSTRUMENTATION
    // Nor did the two take turns, piece by piece.
    const uint64_t overtaken = MatrixFfnInstrumentation::overtaken(share);
    std::cout << "pieces of a job begun while a product had some left: " << overtaken << " over " << kRounds << " products\n";
    require(overtaken <= 2 * kRounds, "a job went on beside a product that was ready");
#endif
  }
  // In order, each no sooner than its `ready`, while a job that never got ready until the end waits.
  {
    const Case job(640, 512, 32, 31);
    const ProductCase first(640, 256, 64, 32), second(640, 256, 40, 33);
    MatrixFfn share({640, 512, 256}, 64, job.signs);
    Output output{544, std::vector<_Float16>(uint64_t{641} * 544, _Float16(-7.0f))};
    std::atomic<uint32_t> gate{0}, ended{0}, jobs{0};
    share.queue({[&] { return gate.load() > 2; }, job.weights(),
                 {job.px.data(), job.tx.data(), output.values.data(), 544, job.rows}, [&] { jobs.fetch_add(1); }});
    std::vector<int32_t> a(first.expected.size(), ProductCase::kUntouched), b(second.expected.size(), ProductCase::kUntouched);
    share.queue(first.product(a, [&] { return gate.load() > 0; }, [&] { ended.fetch_add(1); }));
    share.queue(second.product(b, [&] { return gate.load() > 1; }, [&] { ended.fetch_add(1); }));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    require(!ended.load() && a[0] == ProductCase::kUntouched, "a product ran before it was ready");
    gate = 1, until(ended, 1, "a product did not run beside a job that waits");
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    require(ended.load() == 1 && b[0] == ProductCase::kUntouched, "the second product ran before it was ready");
    gate = 2, until(ended, 2, "the second product did not end");
    require(!jobs.load(), "a job ran before it was ready");
    gate = 3, until(jobs, 1, "the job after its products did not end");
    first.check(a, "the first product"), second.check(b, "the second product");
  }
  // Those nobody reads any more end without running, in order, and what is queued after them runs.
  {
    const Case job(640, 512, 32, 41);
    const ProductCase product(640, 256, 64, 42);
    MatrixFfn share({640, 512, 256}, 64, job.signs);
    const auto unread = std::make_shared<std::atomic<bool>>(false);
    std::atomic<uint32_t> gate{0}, jobs{0}, ended{0};
    constexpr uint32_t kGivenUp = 5;
    std::vector<Output> outputs(kGivenUp + 1, Output{544, std::vector<_Float16>(uint64_t{641} * 544, _Float16(-7.0f))});
    std::vector<std::vector<int32_t>> sums(kGivenUp + 1, std::vector<int32_t>(product.expected.size(), ProductCase::kUntouched));
    const auto queue = [&](uint32_t index, std::shared_ptr<const std::atomic<bool>> flag) {
      share.queue({[&] { return gate.load() > 0; }, job.weights(),
                   {job.px.data(), job.tx.data(), outputs[index].values.data(), 544, job.rows}, [&] { jobs.fetch_add(1); },
                   flag});
      MatrixFfn::Product asked = product.product(sums[index], [&] { return gate.load() > 0; }, [&] { ended.fetch_add(1); });
      asked.unread = flag;
      share.queue(std::move(asked));
    };
    for (uint32_t index = 0; index < kGivenUp; ++index) queue(index, unread);
    unread->store(true);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    require(!jobs.load() && !ended.load(), "a job nobody reads ended before it was ready");
    queue(kGivenUp, std::make_shared<std::atomic<bool>>(false));
    gate = 1, until(jobs, kGivenUp + 1, "jobs nobody reads did not end"), until(ended, kGivenUp + 1, "products nobody reads did not end");
    for (uint32_t index = 0; index < kGivenUp; ++index)
      require(std::ranges::all_of(outputs[index].values, [](_Float16 value) { return value == _Float16(-7.0f); }) &&
                  std::ranges::all_of(sums[index], [](int32_t value) { return value == ProductCase::kUntouched; }),
              "a job or a product nobody reads ran");
    compare(job, outputs[kGivenUp], "a job after five nobody read");
    product.check(sums[kGivenUp], "a product after five nobody read");
  }
  uint32_t refused = 0;
  try { MatrixFfn share({640, 512, 96}, 512, signs); } catch (const std::invalid_argument &) { ++refused; }
  try {
    const ProductCase c(640, 256, 8, 1);
    std::vector<int32_t> out(c.expected.size());
    MatrixFfn({640, 512}, 512, signs).queue(c.product(out, [] { return true; }, [] {}));
  } catch (const std::invalid_argument &) { ++refused; }
  require(refused == 2, "a product of a broken piece, or of a share without one, was taken");
}

// A waiting thread rests for a microsecond at most, with nothing to wake it: the mean of the shortest batch of a few, since other work on
// the Mac lengthens some. The system's own events end a rest too, about every 1.3 us: they shorten some, and a rest without its own end
// would last as long as they are apart.
void dozing() {
  double best = 1e9;
  for (uint32_t batch = 0; batch < 8; ++batch) {
    const auto start = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < 1000; ++i) splash::cpu::doze();
    best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
  }
  require(best < 1.1, "a doze lasts " + std::to_string(best) + " us");
  require(!splash::cpu::dozes() || best > 0.3, "a doze does not rest: " + std::to_string(best) + " us");
}

void timing() {
  for (const uint32_t units : {6u, 8u, 10u}) {
    const Case c(6656, units * 512, 512, 3);
    std::vector<_Float16> out(uint64_t{6657} * 1024);
    MatrixFfn share({c.hidden, c.channels}, 512, c.signs);
    std::atomic<uint32_t> ended{0};
    std::vector<double> at;
    const auto start = std::chrono::steady_clock::now();
    constexpr uint32_t kJobs = 120;
    for (uint32_t job = 0; job < kJobs; ++job)
      share.queue({[] { return true; }, c.weights(), {c.px.data(), c.tx.data(), out.data(), 1024, c.rows}, [&] {
                     at.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
                     ended.fetch_add(1);
                   }});
    while (ended.load() < kJobs) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    std::vector<double> each;
    for (uint32_t job = 1; job < kJobs; ++job) each.push_back(at[job] - at[job - 1]);
    const double first = each.front();
    std::ranges::sort(each);
    const double median = each[each.size() / 2], macs = 512.0 * units * 512 * 6656 * 3;
    std::cout << units << " units, 512 rows: " << median << " ms (p95 " << each[each.size() * 95 / 100] << ", second job "
              << first << "), " << macs / median / 1e9 << " T multiply-adds/s; both threads on one cluster in "
              << share.placement().shared << " of " << share.placement().jobs << " jobs\n";
  }
  const ProductCase c(6656, 4096, 64, 3);
  std::mt19937 random(5);
  std::vector<int8_t> rows(uint64_t{1024} * 6656);
  for (uint32_t part = 0; part < 16; ++part) std::ranges::copy(c.px, rows.begin() + uint64_t{part} * 64 * 6656);
  std::vector<int32_t> out(uint64_t{1024} * 4096);
  MatrixFfn share({6656, 512, 4096}, 1024, signsOf(random));
  std::atomic<uint32_t> ended{0};
  const auto start = std::chrono::steady_clock::now();
  constexpr uint32_t kProducts = 60;
  for (uint32_t job = 0; job < kProducts; ++job)
    share.queue(MatrixFfn::Product{[] { return true; }, c.pw.data(), rows.data(), out.data(), 1024,
                                   [&] { ended.fetch_add(1); }});
  until(ended, kProducts, "Muse Glimmer's products did not end");
  const double each = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / kProducts;
  std::cout << "a product of 4,096 outputs, 1,024 rows: " << each << " ms, " << 4096.0 * 1024 * 6656 / each / 1e9
            << " T multiply-adds/s\n";
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (!MatrixFfn::supported()) {
      std::cout << "matrix ffn: skipped, no matrix units of 64-byte vectors\n";
      return 0;
    }
    dozing();
    if (argc > 1 && std::string_view(argv[1]) == "time") timing();
    else {
      checks();
      products();
      std::cout << "matrix ffn tests passed\n";
    }
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "matrix ffn tests failed: " << error.what() << '\n';
    return 1;
  }
}
