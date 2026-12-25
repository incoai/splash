// The profiles and the records they are fitted to, by least squares over prefillTimes() at a turnaround of 60 ms. A
// command reads its experts once, not once a chunk, and routes far fewer than uniform routing would.

#include "TimingProfile.hpp"

namespace splash::test {

namespace {

// Flash-Next Q2_0: full attention every 4th layer, block-sparse past 2048 keys a row, 512 experts, 10 a token.
constexpr TimingProfile kFlashNext{
    .layers = 48,
    .attentionEvery = 4,
    .reach = {.denseHistoryTokens = 2048, .selectedTokens = 2048, .blockTokens = 4},
    .turnaroundMilliseconds = 60.0,
    .experts = {.experts = 512,
                .topK = 10,
                .expertBytes = 1382400,
                .routing = {{{300, 302.0}, {1536, 325.0}, {4096, 345.0}, {8192, 362.0}}}},
    // A prompt of token 0 routes the same ten experts in every row.
    .warmupDistinctExperts = 10,
    .spilledPageBytes = 423936,
};

// Decode tokens a lane commits per command.
constexpr double kTokensPerLaneCommand = 7.94;

// Flash-Next on an M5 Max of 32 cores at --max-memory 18G, fitted to its commands' walls. Their host waits were not
// recorded: the host floor is the M6's.
constexpr TimingProfile studio(TimingProfile profile) {
  profile.chunkMilliseconds = 0.0;
  profile.rowMilliseconds = 0.3272;
  profile.expertMilliseconds = 0.05718;
  profile.weightBytesPerMillisecond = profile.spilledKvBytesPerMillisecond = 12.4e6;
  profile.hostFloorMilliseconds = 720.0;
  profile.hiddenShare = 0.05;
  // Decode's expert reads, by the width-1 command at three store sizes.
  profile.decodeWeightBytesPerMillisecond = 6.22e6;
  return profile;
}

} // namespace

// Flash-Next on the 24 GB M6, its store at 5721 slots, fitted to kM6FlashNextQ2Commands.
const TimingProfile kM6FlashNextQ2 = [] {
  TimingProfile profile = kFlashNext;
  profile.name = "m6-flash-next-q2";
  profile.chunkMilliseconds = 934.5;
  profile.rowMilliseconds = 0.8413;
  profile.expertMilliseconds = 0.02610;
  profile.weightBytesPerMillisecond = profile.spilledKvBytesPerMillisecond = 5.0e6;
  profile.hostFloorMilliseconds = 720.0;
  profile.hiddenShare = 0.8;
  // Widths 1 to 3 measured at 5722 slots, width 4 one more step.
  profile.decodeMilliseconds = {149.5, 286.8, 475.9, 665.0};
  // Width 1 at 4856 slots against 5722.
  profile.decodeWeightBytesPerMillisecond = 7.49e6;
  profile.spillDecodeMilliseconds = 1.0 * kTokensPerLaneCommand;
  profile.curve = {.decodeBytesPerToken = {{{4856, 125.7e6}, {5722, 99.5e6}}},
                   .prefillHit = {{{4856, 0.255}, {5722, 0.288}}}};
  profile.measuredResidentShare = 5721.0 / 24576;
  return profile;
}();

const TimingProfile kStudio18GFlashNextQ2 = [] {
  TimingProfile profile = studio(kFlashNext);
  profile.name = "studio-18g-flash-next-q2";
  // Widths 1 to 3 measured at 5672 slots, width 4 one more step.
  profile.decodeMilliseconds = {117.0, 229.7, 292.4, 355.1};
  profile.spillDecodeMilliseconds = 1.9 * kTokensPerLaneCommand;
  profile.curve = {.decodeBytesPerToken = {{{5672, 77.6e6}, {6681, 68.3e6}}},
                   .prefillHit = {{{5672, 0.295}, {6681, 0.318}}}};
  profile.measuredResidentShare = 5672.0 / 24576;
  return profile;
}();

// The Studio at its default memory, its store at 13,216 slots, where the host floor binds a command of 300 to 8192
// rows.
const TimingProfile kStudio36FlashNextQ2 = [] {
  TimingProfile profile = studio(kFlashNext);
  profile.name = "studio-36g-flash-next-q2";
  // Width 1 measured, widths 2 to 4 by the 18G profile's ratios.
  profile.decodeMilliseconds = {45.6, 89.5, 114.0, 138.4};
  profile.spillDecodeMilliseconds = 1.7 * kTokensPerLaneCommand;
  profile.curve = {.decodeBytesPerToken = {{{11768, 30.6e6}, {13216, 22.5e6}}},
                   .prefillHit = {{{11768, 0.570}, {13216, 0.638}}}};
  profile.measuredResidentShare = 13216.0 / 24576;
  return profile;
}();

// The Studio with every Flash-Next expert resident and its K/V spilling: commands without host steps, whose only reads
// are a lane's history. No Mac runs it, so it is not measured.
const TimingProfile kStoreLessSpillFlashNext = [] {
  TimingProfile profile = studio(kFlashNext);
  profile.name = "store-less-spill-flash-next";
  profile.expertMilliseconds = 0.0;
  profile.hostFloorMilliseconds = 0.0;
  // kStudio36FlashNextQ2's commands without their expert reads.
  profile.decodeMilliseconds = {16.7, 32.8, 41.7, 50.7};
  profile.spillDecodeMilliseconds = 1.7 * kTokensPerLaneCommand;
  profile.curve = {.decodeBytesPerToken = {{{24576, 0.0}, {24576, 0.0}}},
                   .prefillHit = {{{24576, 1.0}, {24576, 1.0}}}};
  return profile;
}();

// Qwen3.8-27B UD-IQ3_XXS on the M6, solved from kDense27BPrompts, its decode from the backend benchmark's steps. It
// models no Neural Engine split.
const TimingProfile kDense27B{
    .name = "m6-dense-27b",
    .layers = 64,
    .attentionEvery = 4,
    .turnaroundMilliseconds = 60.0,
    .chunkMilliseconds = 71.7,
    .rowMilliseconds = 2.9725,
    .megapairMilliseconds = 1.8532,
    .decodeMilliseconds = {114.61, 114.49, 140.14, 145.34},
};

// Shapes, not fits, of two Macs' contended prefill units, whose status samples gave rows, lanes and wall but no depth.
// Here Qwen3.8-27B MLX 4-bit on a 48 GB M5 Pro, with its split from 517 rows; decode at 8 rows a lane.
const TimingProfile k48G27B = [] {
  TimingProfile profile = kDense27B;
  profile.name = "48g-27b";
  profile.turnaroundMilliseconds = 10.0;
  profile.chunkMilliseconds = 0.0;
  profile.rowMilliseconds = 1.65;
  profile.splitRows = 517;
  profile.splitRowMilliseconds = 1.35;
  profile.megapairMilliseconds = kDense27B.megapairMilliseconds * 1.65 / kDense27B.rowMilliseconds;
  profile.decodeMilliseconds = {68.1, 71.7, 92.0, 95.4, 141.4, 143.8, 232.0, 232.8};
  return profile;
}();

// The same target and Mac at 24 lanes, fitted to 1,461 commands on both sides of the split's least rows, so that it
// prices the fixed part the split's commands pay.
const TimingProfile k48G27BLoad = [] {
  TimingProfile profile = k48G27B;
  profile.name = "48g-27b-load";
  profile.turnaroundMilliseconds = 62.0;
  profile.rowMilliseconds = 1.40;
  profile.splitTurnaroundMilliseconds = 250.0;
  profile.splitRowMilliseconds = 1.03;
  profile.megapairMilliseconds = 1.15;
  profile.decodeMilliseconds = {75.8, 86.8, 91.2, 98.9, 104.6, 110.1, 114.7, 126.3};
  for (uint32_t lane = 8; lane < 24; ++lane)
    profile.decodeMilliseconds.at(lane) = profile.decodeMilliseconds.at(lane - 1) + 12.0;
  return profile;
}();

// Qwen4-35B-A3B on a 48 GB M5 Pro at 64 lanes, its experts resident, fitted to 441 commands. So short a history shows
// no cost a pair.
const TimingProfile k48GQwen4 = [] {
  TimingProfile profile{
      .name = "48g-qwen4",
      .layers = 40,
      .attentionEvery = 4,
      .turnaroundMilliseconds = 75.0,
      .rowMilliseconds = 0.34,
  };
  constexpr std::array<std::pair<uint32_t, double>, 11> kSteps{
      {{1, 21.1}, {2, 25.4}, {3, 35.2}, {4, 41.6}, {5, 49.9}, {6, 54.0}, {7, 65.6}, {8, 72.4},
       {16, 122.2}, {32, 198.7}, {64, 337.1}}};
  for (size_t step = 0; step + 1 < kSteps.size(); ++step) {
    const auto [from, least] = kSteps[step];
    const auto [to, most] = kSteps[step + 1];
    for (uint32_t width = from; width <= to; ++width)
      profile.decodeMilliseconds.at(width - 1) = least + (most - least) * (width - from) / (to - from);
  }
  return profile;
}();

// Qwen3.6-35B-A3B UD-Q2_K_XL on the M6, its experts resident, by the 512-row units of a 16K prompt.
const TimingProfile kM635B{
    .name = "m6-35b",
    .layers = 40,
    .attentionEvery = 4,
    .turnaroundMilliseconds = 30.0,
    .rowMilliseconds = 0.40,
    .megapairMilliseconds = 1.3,
    .decodeMilliseconds = {23.3, 32.8, 40.5, 46.8, 62.0, 64.2, 88.2, 83.9},
};

// Qwen4-35B-A3B UD-Q4_K_M on the Studio at --expert-memory 16G, streaming, from status counters and not a fit of
// commands. The reads hide under compute.
const TimingProfile kStudioQwen4{
    .name = "studio-qwen4",
    .layers = 40,
    .attentionEvery = 4,
    .turnaroundMilliseconds = 20.0,
    .rowMilliseconds = 0.189,
    .weightBytesPerMillisecond = 12.4e6,
    .hostFloorMilliseconds = 240.0,
    .hiddenShare = 1.0,
    .decodeMilliseconds = {20.8, 26.3, 31.8, 37.3, 42.8, 48.3, 53.8, 59.3},
    .experts = {.experts = 256,
                .topK = 8,
                .expertBytes = 1911603,
                .routing = {{{183, 108.0}, {1024, 192.0}, {4096, 197.0}, {8192, 203.0}}}},
    .curve = {.prefillHit = {{{8416, 0.86}, {8416, 0.86}}}},
    .measuredResidentShare = 8416.0 / 10240,
};

// Flint UD-Q4_K_XL on the Studio, fitted to kFlintPrompts, which do not tell a cost a row from one a command: the fit
// puts it at 0.
const TimingProfile kFlint{
    .name = "studio-flint",
    .layers = 49,
    .attentionEvery = 1,
    .fullAttentionEvery = 4,
    .reach = {.windowTokens = 513},
    .turnaroundMilliseconds = 60.0,
    .chunkMilliseconds = 136.6,
    .megapairMilliseconds = 0.8873,
    .decodeMilliseconds = {17.3, 20.3, 31.1, 41.9},
};

// Qwen3.6-35B-A3B on the Studio at --max-memory 18G, streaming, without block-sparse attention. Its windows' errors are
// wide, so it is a structure and not a fit.
const TimingProfile k35BStudio18G = [] {
  TimingProfile profile{
      .name = "studio-18g-35b",
      .layers = 40,
      .attentionEvery = 4,
      .turnaroundMilliseconds = 60.0,
      .chunkMilliseconds = 486.6 - 60.0 - 370.0,
      .megapairMilliseconds = 0.3713,
      .weightBytesPerMillisecond = 12.4e6,
      .hostFloorMilliseconds = 370.0,
      // Widths 1 to 3 measured, width 4 one more step.
      .decodeMilliseconds = {31.4, 36.9, 56.4, 75.9},
      .decodeWeightBytesPerMillisecond = 6.22e6,
      .experts = {.experts = 256,
                  .topK = 8,
                  .expertBytes = 1911603,
                  .routing = {{{183, 108.0}, {1024, 192.0}, {4096, 197.0}, {8192, 203.0}}}},
      .warmupDistinctExperts = 8,
      .measuredResidentShare = 5643.0 / 10240,
  };
  // Runs near the store's cap do not resolve its value, so that point follows the uniform marginal: misses scale with
  // the share not resident.
  profile.curve = {.decodeBytesPerToken = {{{5643, 8.77e6}, {6640, 6.87e6}}},
                   .prefillHit = {{{5643, 0.712}, {6640, 0.774}}}};
  return profile;
}();

// Flash-Next Q2_0 on the 24 GB M6, rows, wall and host milliseconds: the 2048-row warm-up, two cold 8K prompts'
// groups, then agent turns of a few hundred rows past a cached prefix.
const std::array<MeasuredCommand, 11> kM6FlashNextQ2Commands{{{2048, 3213, 724, true},
                                                              {6144, 9172, 653, false},
                                                              {2431, 5263, 839, false},
                                                              {6144, 9192, 666, false},
                                                              {2782, 5536, 684, false},
                                                              {8188, 11745, 668, false},
                                                              {6144, 9254, 708, false},
                                                              {2272, 5270, 1027, false},
                                                              {305, 2987, 1693, false},
                                                              {336, 2892, 1620, false},
                                                              {724, 3588, 1628, false}}};

// Flash-Next Q2_0 on the Studio at 18G: walls only.
const std::array<MeasuredCommand, 4> kStudio18GFlashNextQ2Commands{
    {{1024, 2230, 0, false}, {2048, 2970, 0, false}, {4096, 3680, 0, false}, {8192, 4970, 0, false}}};

// The backend benchmark's partial scenario on the M6: a prompt cold, its prefix cold, and its rest as a cache hit.
const std::array<MeasuredPrompt, 3> kDense27BPrompts{{{0, 14096, 45768.0}, {0, 10000, 31865.7}, {9984, 4112, 14086.3}}};

// Flint's cold prompts on the Studio, TTFT.
const std::array<MeasuredPrompt, 5> kFlintPrompts{
    {{0, 1512, 200.0}, {0, 3012, 500.0}, {0, 5012, 800.0}, {0, 7012, 1200.0}, {0, 12012, 2200.0}}};

} // namespace splash::test
