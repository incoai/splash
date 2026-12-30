// cpu::HistoryAttention against fp64: the largest score, the weights' sum and
// the weighted values of rows over INT8 pages, of the same codes, and over BF16
// pages, of the same values. Pages are
// scattered in memory, scales spread, some keys sought out by some rows, late
// ones too, so that a row's largest score moves; jobs share a history, change
// it, and run while the next ones wait. Queries and keys are normalized as
// Muse Glimmer 1.5's are, whose scores are 43.8 times their cosine, and each
// error is held against that of the GPU's split on the same rows: its weights,
// times their values' scales, are bf16 (splash_attention_page_softmax). Rows of queries that are not finite,
// or of a history whose scales are not, must say so.
//
//   history-attention
#include "TestChecks.hpp"
#include "cpu/HistoryAttention.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <thread>
#include <vector>

namespace {

using splash::cpu::HistoryAttention;
using splash::test::require;

constexpr uint32_t D = HistoryAttention::kDimensions, N = HistoryAttention::kPageTokens;
constexpr uint32_t kHeads = 2, kGroup = 16, kPartRows = 64;

uint16_t bf16(float value) {
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  return static_cast<uint16_t>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}
float wide(uint16_t bits) { return std::bit_cast<float>(uint32_t{bits} << 16); }

using Elements = HistoryAttention::Elements;

struct Pages final {
  Elements elements;
  std::vector<std::vector<int8_t>> keys, values;
  std::vector<std::vector<uint16_t>> wideKeys, wideValues;
  std::vector<std::vector<float>> keyScales, valueScales;
  std::shared_ptr<HistoryAttention::History> history = std::make_shared<HistoryAttention::History>();

  // Keys of RMS 1, values `loud` x e^(spread x normal) loud.
  Pages(uint32_t pages, float spread, std::mt19937 &random, Elements elements_ = Elements::Int8, float loud = 1)
      : elements(elements_) {
    std::normal_distribution<float> normal;
    for (uint32_t p = 0; p < pages; ++p) {
      auto &k = keys.emplace_back(kHeads * N * D), &v = values.emplace_back(kHeads * N * D);
      auto &wk = wideKeys.emplace_back(kHeads * N * D), &wv = wideValues.emplace_back(kHeads * N * D);
      auto &ks = keyScales.emplace_back(kHeads * N), &vs = valueScales.emplace_back(kHeads * N);
      for (uint32_t h = 0; h < kHeads; ++h)
        for (uint32_t t = 0; t < N; ++t) {
          const float value = loud * std::exp(spread * normal(random));
          float x[D], y[D], kp = 0, vp = 0, length = 0;
          for (float &k_ : x) k_ = normal(random), length += k_ * k_;
          for (uint32_t d = 0; d < D; ++d) {
            x[d] *= std::sqrt(D / length), y[d] = value * normal(random);
            kp = std::max(kp, std::fabs(x[d])), vp = std::max(vp, std::fabs(y[d]));
          }
          ks[h * N + t] = kp / 127, vs[h * N + t] = vp / 127;
          for (uint32_t d = 0; d < D; ++d) {
            k[(h * N + t) * D + d] = static_cast<int8_t>(std::lrint(x[d] / kp * 127));
            v[(h * D + d) * N + t] = static_cast<int8_t>(std::lrint(y[d] / vp * 127));
            wk[(h * N + t) * D + d] = bf16(x[d]), wv[(h * D + d) * N + t] = bf16(y[d]);
          }
        }
    }
    for (uint32_t p = 0; p < pages; ++p)
      if (elements == Elements::Bf16) history->push_back({wideKeys[p].data(), wideValues[p].data()});
      else history->push_back({keys[p].data(), values[p].data(), keyScales[p].data(), valueScales[p].data()});
  }
  double key(uint32_t p, uint32_t h, uint32_t t, uint32_t d) const {
    const size_t at = (h * N + t) * D + d;
    return elements == Elements::Bf16 ? double(wide(wideKeys[p][at])) : double(keys[p][at]) * keyScales[p][h * N + t];
  }
  double value(uint32_t p, uint32_t h, uint32_t t, uint32_t d) const {
    const size_t at = (h * D + d) * N + t;
    return elements == Elements::Bf16 ? double(wide(wideValues[p][at])) : double(values[p][at]) * valueScales[p][h * N + t];
  }
};

struct Step final {
  uint32_t rows, stride, parts;
  std::vector<uint16_t> queries;
  std::vector<uint64_t> slots;
  std::vector<float> partials, statistics;

  // Rows of RMS `loud` whose cosine with one of the keys is 0 to `alike`.
  Step(uint32_t rows_, const Pages &pages, float loud, float alike, std::mt19937 &random)
      : rows(rows_), stride((rows_ + 31) / 32 * 32), parts((rows_ * kGroup + kPartRows - 1) / kPartRows),
        queries(uint64_t{kHeads} * stride * kGroup * D, bf16(0)), slots(kHeads * parts),
        partials(uint64_t{kHeads} * parts * 3 * kPartRows * D, -7.0f),
        statistics(uint64_t{kHeads} * parts * 3 * kPartRows * 2, -7.0f) {
    std::normal_distribution<float> normal;
    for (uint32_t h = 0; h < kHeads; ++h)
      for (uint32_t r = 0; r < rows * kGroup; ++r) {
        uint16_t *const q = queries.data() + (uint64_t{h} * stride * kGroup + r) * D;
        const uint32_t p = random() % pages.keys.size(), t = random() % N;
        const float cosine = alike * float(r % 5) / 4;
        float noise[D], length = 0;
        for (float &x : noise) x = normal(random), length += x * x;
        for (uint32_t d = 0; d < D; ++d)
          q[d] = bf16(loud * (cosine * float(pages.key(p, h, t, d)) +
                              std::sqrt((1 - cosine * cosine) * D / length) * noise[d]));
      }
    // Every third slot, out of order.
    for (uint32_t i = 0; i < slots.size(); ++i) slots[i] = 3 * (slots.size() - 1 - i) + 1;
  }
  HistoryAttention::Job job(std::shared_ptr<const HistoryAttention::History> history, std::function<bool()> ready,
                            std::function<void()> done) {
    return {std::move(ready), std::move(history), queries.data(), stride, rows, kPartRows, slots,
            partials.data(),  statistics.data(),  std::move(done)};
  }
};

struct Errors final {
  double output = 0, gpu = 0, size = 0, worst = 0, gpuWorst = 0, weight = 0, weightWorst = 0;
  uint64_t rows = 0;
};

// Every `every`th row against fp64 of the codes the GPU would take, or of the bf16 values.
Errors compare(const Step &step, const Pages &pages, uint32_t every) {
  Errors e;
  for (uint32_t h = 0; h < kHeads; ++h)
    for (uint32_t r = 0; r < step.rows * kGroup; r += every) {
      const uint16_t *const q = step.queries.data() + (uint64_t{h} * step.stride * kGroup + r) * D;
      float peak = 0;
      for (uint32_t d = 0; d < D; ++d) peak = std::max(peak, std::fabs(wide(q[d])));
      int32_t code[D];
      for (uint32_t d = 0; d < D; ++d) code[d] = static_cast<int32_t>(std::rint(wide(q[d]) * (127.0f / peak)));
      const bool bf = pages.elements == Elements::Bf16;
      const auto count = static_cast<uint32_t>(pages.history->size());
      std::vector<double> score;
      for (uint32_t p = 0; p < count; ++p)
        for (uint32_t t = 0; t < N; ++t) {
          double s = 0;
          for (uint32_t d = 0; d < D; ++d) s += (bf ? double(wide(q[d])) : code[d] * (peak / 127.0)) * pages.key(p, h, t, d);
          score.push_back(s * 0.08838834764831845);
        }
      const double largest = *std::max_element(score.begin(), score.end());
      double sum = 0;
      std::vector<double> want(D), gpu(D);
      double gpuSum = 0;
      for (size_t i = 0; i < score.size(); ++i) {
        const double w = std::exp(score[i] - largest);
        sum += w;
        // The GPU's weights are bf16, over INT8 pages times their values' scales.
        const double scale = bf ? 1.0 : pages.valueScales[i / N][h * N + i % N], rounded = wide(bf16(float(w * scale))) / scale;
        gpuSum += float(w);
        for (uint32_t d = 0; d < D; ++d) {
          const double value = pages.value(uint32_t(i / N), h, i % N, d);
          want[d] += w * value, gpu[d] += rounded * value;
        }
      }
      const uint64_t slot = step.slots[h * step.parts + r / kPartRows], row = slot * kPartRows + r % kPartRows;
      const double gotLargest = step.statistics[row * 2], gotSum = step.statistics[row * 2 + 1];
      double error = 0, size = 0, gpuError = 0;
      for (uint32_t d = 0; d < D; ++d) {
        const double got = step.partials[row * D + d] / gotSum, right = want[d] / sum;
        error += (got - right) * (got - right), size += right * right;
        gpuError += (gpu[d] / gpuSum - right) * (gpu[d] / gpuSum - right);
      }
      if (!std::isfinite(error)) error = size * 1e6;
      e.output += error, e.size += size, e.worst = std::max(e.worst, std::sqrt(error / size));
      e.gpu += gpuError, e.gpuWorst = std::max(e.gpuWorst, std::sqrt(gpuError / size));
      // What the reduce weighs this part by: exp(largest) x sum.
      const double weight = std::fabs(gotLargest - largest + std::log(gotSum / sum));
      e.weight += weight * weight, e.weightWorst = std::max(e.weightWorst, weight);
      ++e.rows;
    }
  return e;
}

void wait(const std::atomic<int> &left) {
  for (int i = 0; left.load(); ++i) {
    require(i < 200000, "history attention: a job never ended");
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

} // namespace

int main() {
  if (!HistoryAttention::supported()) {
    std::cout << "history attention: no matrix units\n";
    return 0;
  }
  std::mt19937 random(11);
  int failures = 0;
  const auto check = [&](bool right, const char *what) {
    if (!right) ++failures, std::cout << "  FAIL " << what << "\n";
  };
  // What a start plans holds a history's packed keys and values: a byte or two a key, and a half a value.
  for (const Elements elements : {Elements::Int8, Elements::Bf16}) {
    const auto planned = [&](uint32_t pages) { return HistoryAttention::plannedBytes({2, 16, pages, elements}); };
    const uint64_t page = uint64_t{2} * 32 * 128 * (elements == Elements::Bf16 ? 4 : 3);
    check(planned(4096) - planned(2048) >= 2048 * page && planned(4096) - planned(2048) < 2048 * page * 11 / 10,
          "a history's planned bytes are not those of its keys and values");
  }
  for (const Elements elements : {Elements::Int8, Elements::Bf16}) {
  const bool bf = elements == Elements::Bf16;
  std::cout << (bf ? " BF16 pages\n" : " INT8 pages\n");
  HistoryAttention share({kHeads, kGroup, 130, elements});
  // `most`: its error over the GPU's.
  struct Case final {
    const char *name;
    uint32_t pages, rows;
    float spread, loud, alike;
    double most;
    float values = 1;
  };
  constexpr float kMuse = 3.87f;
  for (const Case &c :
       {Case{"one page", 1, 32, 0.3f, kMuse, 0.9f, 1}, Case{"as many tokens as a block", 16, 64, 0.3f, kMuse, 0.9f, 1},
        Case{"many", 130, 64, 0.3f, kMuse, 0.9f, 1}, Case{"part of a tile", 33, 45, 0.3f, kMuse, 0.9f, 1},
        Case{"none alike", 77, 64, 0.3f, kMuse, 0.2f, 1}, Case{"values far apart", 77, 64, 1.5f, kMuse, 0.9f, 1},
        Case{"near even", 77, 64, 0.3f, 0.05f, 0.9f, 1},
        Case{"scores three times Muse's", 77, 64, 0.3f, 3 * kMuse, 0.9f, 4},
        Case{"tiny values", 40, 64, 0.3f, kMuse, 0.9f, 1, 1e-20f}, Case{"huge values", 40, 64, 0.3f, kMuse, 0.9f, 1, 1e20f}}) {
    const Pages pages(c.pages, c.spread, random, elements, c.values);
    Step step(c.rows, pages, c.loud, c.alike, random);
    std::atomic<int> left{1};
    share.queue(step.job(pages.history, [] { return true; }, [&] { left = 0; }));
    wait(left);
    const Errors e = compare(step, pages, 3);
    const double rms = std::sqrt(e.output / e.size), gpu = std::sqrt(e.gpu / e.size),
                 weight = std::sqrt(e.weight / e.rows);
    std::printf("  %-26s %4u tokens, %2u rows: error %.1e RMS (the GPU's %.1e), worst row %.1e (%.1e); weight off by "
                "%.1e, worst %.1e\n",
                c.name, c.pages * N, c.rows, rms, gpu, e.worst, e.gpuWorst, weight, e.weightWorst);
    // The part's weight in the reduce moves its row as an error of the output does.
    check(rms < c.most * gpu && e.worst < 2 * c.most * e.gpuWorst && weight < c.most * gpu &&
              e.weightWorst < 2 * c.most * e.gpuWorst,
          c.name);
    // Over BF16 pages nothing is held in 16 bits but the weights: an error of its own size, whatever the scores'.
    if (bf) check(rms < 4e-4 && weight < 1.5e-4 && e.worst < 1.2e-3 && e.weightWorst < 1e-3, "more error than its weights' rounding");
    uint64_t strays = 0;
    std::vector<bool> own(step.partials.size() / (kPartRows * D));
    for (const uint64_t slot : step.slots) own[slot] = true;
    for (size_t i = 0; i < step.partials.size(); ++i) strays += !own[i / (kPartRows * D)] && step.partials[i] != -7.0f;
    for (size_t i = 0; i < step.statistics.size(); ++i)
      strays += !own[i / (kPartRows * 2)] && step.statistics[i] != -7.0f;
    check(!strays, "wrote outside its slots");
  }
  // Steps of three layers queued at once, each held back a while: every one
  // attends its own layer's pages, though the threads pack them ahead.
  {
    std::vector<std::unique_ptr<Pages>> layers;
    std::vector<std::unique_ptr<Step>> steps;
    std::vector<std::shared_ptr<std::atomic<bool>>> gates;
    for (uint32_t layer = 0; layer < 3; ++layer)
      layers.push_back(std::make_unique<Pages>(20 + 7 * layer, 0.3f, random, elements));
    std::atomic<int> left{9};
    std::vector<int> order;
    for (uint32_t s = 0; s < 9; ++s) {
      steps.push_back(std::make_unique<Step>(64, *layers[s / 3], kMuse, 0.9f, random));
      gates.push_back(std::make_shared<std::atomic<bool>>(false));
      share.queue(steps[s]->job(
          layers[s / 3]->history, [gate = gates[s]] { return gate->load(); },
          [&, s] { order.push_back(int(s)), --left; }));
    }
    for (const auto &gate : gates) {
      std::this_thread::sleep_for(std::chrono::milliseconds(3));
      *gate = true;
    }
    wait(left);
    for (uint32_t s = 0; s < 9; ++s) {
      const Errors e = compare(*steps[s], *layers[s / 3], 31);
      check(std::sqrt(e.output / e.size) < 1e-3, "a queued step attended other pages than its layer's");
      check(order[s] == int(s), "the steps ended out of order");
    }
    // The same buffers written anew under a history of its own are packed anew.
    Pages &layer = *layers[2];
    for (auto &page : layer.values)
      for (int8_t &v : page) v = static_cast<int8_t>(-v / 2);
    for (auto &page : layer.wideValues)
      for (uint16_t &v : page) v = bf16(-wide(v) / 2);
    auto again = std::make_shared<HistoryAttention::History>(*layer.history);
    layer.history = again;
    left = 1;
    share.queue(steps[8]->job(again, [] { return true; }, [&] { left = 0; }));
    wait(left);
    const Errors e = compare(*steps[8], layer, 31);
    check(std::sqrt(e.output / e.size) < 1e-3, "pages written since were not packed anew");
  }
  // What is not finite stays so, in its own piece's rows alone or, of a history, in all.
  {
    const Pages pages(9, 0.3f, random, elements);
    Step step(32, pages, kMuse, 0.9f, random);
    step.queries[(5 * kGroup + 3) * D + 17] = 0x7f80;
    std::atomic<int> left{1};
    share.queue(step.job(pages.history, [] { return true; }, [&] { left = 0; }));
    wait(left);
    const auto statistic = [&](uint32_t h, uint32_t r) {
      return step.statistics[(step.slots[h * step.parts + r / kPartRows] * kPartRows + r % kPartRows) * 2];
    };
    check(std::isnan(statistic(0, 5 * kGroup + 3)), "a query that is not finite left a finite row");
    check(std::isfinite(statistic(0, 8 * kGroup)) && std::isfinite(statistic(1, 5 * kGroup + 3)),
          "a query that is not finite reached other pieces");
    for (const bool ofValues : {false, true}) {
      Pages broken(9, 0.3f, random, elements);
      Step all(32, broken, kMuse, 0.9f, random);
      (ofValues ? broken.valueScales : broken.keyScales)[4][3] = std::numeric_limits<float>::quiet_NaN();
      (ofValues ? broken.wideValues : broken.wideKeys)[4][3] = ofValues ? 0xff80 : 0x7fc0;
      left = 1;
      share.queue(all.job(broken.history, [] { return true; }, [&] { left = 0; }));
      wait(left);
      check(std::isnan(all.statistics[(all.slots[0] * kPartRows) * 2]), "a history that is not finite left finite rows");
    }
  }
  }
  {
    // The last part is attended to its end: rows that stop short of it would be read past.
    const Pages pages(3, 0.3f, random, Elements::Bf16);
    Step step(33, pages, 3.87f, 0.9f, random);
    HistoryAttention share({kHeads, kGroup, 8, Elements::Bf16});
    std::atomic<int> left{1};
    const auto refuses = [&](uint32_t stride) {
      HistoryAttention::Job job = step.job(pages.history, [] { return true; }, [&] { left = 0; });
      job.stride = stride;
      try {
        share.queue(std::move(job));
      } catch (const std::invalid_argument &) {
        return true;
      }
      wait(left);
      return false;
    };
    const uint32_t whole = step.parts * kPartRows / kGroup;
    check(whole > 33 && refuses(33) && refuses(whole - 1), "rows that end inside their last part are taken");
    check(!refuses(whole), "rows that hold their last part are refused");
  }
  std::cout << (failures ? "history attention: FAILED\n" : "history attention: passed\n");
  return failures != 0;
}
