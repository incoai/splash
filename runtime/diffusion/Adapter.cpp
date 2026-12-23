#include "diffusion/Adapter.hpp"

#include "Bfloat16.hpp"
#include "ParallelFor.hpp"
#include "diffusion/StoredWeights.hpp"
#include "model/WeightStore.hpp"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace splash::diffusion {
namespace {

using model::SourceTensor;

// A module that a file may update: outputs of a projection of a block, or one
// whose weights are in fp32, to which a file may add differences as they are.
struct Module final {
  std::string name;
  OutputRange outputs;  // of the checkpoint's module that has them
  bool fp32;
};
// By name with underscores for its dots, as kohya's trainers write it.
using Modules = std::map<std::string, Module, std::less<>>;

// A file's update of a module: y += scale B (A x), B of `rank` columns, and
// what it adds to the module's weight and bias as they are.
struct Update final {
  const AdapterFile *file = nullptr;
  const Module *module = nullptr;
  const SourceTensor *a = nullptr, *b = nullptr, *alpha = nullptr;
  const SourceTensor *weight = nullptr, *bias = nullptr;
  uint32_t rank = 0;
  float scale = 0.0f;
};
using Updates = std::map<std::string, Update, std::less<>>;  // by module

constexpr std::string_view kPrefixes[] = {"diffusion_model.", "transformer.", "lora_unet_"};
struct Suffix final {
  std::string_view name;
  const SourceTensor *Update::*tensor;
  bool fp32 = false;  // of modules in fp32 alone
};
constexpr Suffix kSuffixes[] = {
    {".lora_A.weight", &Update::a},
    {".lora_B.weight", &Update::b},
    {".lora_A.default.weight", &Update::a},
    {".lora_B.default.weight", &Update::b},
    {".lora_down.weight", &Update::a},
    {".lora_up.weight", &Update::b},
    {".lora.down.weight", &Update::a},
    {".lora.up.weight", &Update::b},
    {".alpha", &Update::alpha},
    {".bias.diff", &Update::bias, true},
    {".diff_b", &Update::bias, true},
    {".diff", &Update::weight, true},
};

std::string underscored(std::string_view name) {
  std::string result(name);
  std::ranges::replace(result, '.', '_');
  return result;
}

[[noreturn]] void refuse(const AdapterFile &adapter, const std::string &why) {
  throw model::WeightStoreError("adapter " + adapter.path.string() + " " + why);
}

std::shared_ptr<const model::SafetensorsCheckpoint> open(const AdapterFile &adapter) try {
  return adapter.tensors ? adapter.tensors : std::make_shared<const model::SafetensorsCheckpoint>(adapter.path);
} catch (const std::exception &error) {
  refuse(adapter, std::string("does not open: ") + error.what());
}

// The updates of an adapter's file, each of one of `modules` and of its shape
// in the model's `checkpoint`. A file that holds others too is refused, unless
// they are `among` those.
Updates readUpdates(const model::SafetensorsCheckpoint &file, const AdapterFile &adapter,
                    const Modules &modules, const model::SafetensorsCheckpoint &checkpoint, bool among = false) {
  if (!std::isfinite(adapter.strength)) refuse(adapter, "is given a strength that is not finite");
  const std::vector<std::string> names = file.names("");
  if (names.empty()) refuse(adapter, "holds no LoRA: it has no tensors");
  Updates updates;
  std::vector<std::string> strays;
  for (const std::string &name : names) {
    std::string_view module = name;
    for (const std::string_view prefix : kPrefixes)
      if (module.starts_with(prefix)) module.remove_prefix(prefix.size());
    const auto suffix = std::ranges::find_if(kSuffixes, [&](const auto &each) { return module.ends_with(each.name); });
    if (suffix != std::end(kSuffixes)) module.remove_suffix(suffix->name.size());
    const auto known = modules.find(underscored(module));
    if (suffix == std::end(kSuffixes) || known == modules.end() || (suffix->fp32 && !known->second.fp32)) {
      strays.push_back(name);
      continue;
    }
    Update &update = updates[known->second.name];
    update.module = &known->second;
    const SourceTensor *&tensor = update.*suffix->tensor;
    if (tensor) refuse(adapter, "holds two of " + name);
    try {
      tensor = &floatTensor(file, name);
    } catch (const model::WeightStoreError &error) {
      refuse(adapter, std::string("does not load: ") + error.what());
    }
  }
  if (!strays.empty() && !among)
    refuse(adapter, "holds what is no LoRA of this model: " + strays.front() +
                        (strays.size() > 1 ? " and " + std::to_string(strays.size() - 1) + " more" : ""));
  for (auto &[module, update] : updates) {
    const OutputRange &outputs = update.module->outputs;
    std::vector<uint64_t> weight = checkpoint.require(outputs.module + ".weight").shape;
    weight[0] = outputs.count;
    if (weight.size() == 2) weight[1] = inputsOf(checkpoint, outputs.module);
    const SourceTensor *const bias = checkpoint.find(module + ".bias");
    if ((update.weight && update.weight->shape != weight) ||
        (update.bias && (!bias || update.bias->shape != bias->shape)))
      refuse(adapter, "holds a difference that does not fit " + module);
    update.file = &adapter;
    if (!update.a && !update.b && !update.alpha) continue;
    const bool matrix = weight.size() == 2 && update.a && update.a->shape.size() == 2;
    if (matrix && update.a->shape[1] != weight[1])
      refuse(adapter, "is no LoRA of this model: " + module + " has " + std::to_string(update.a->shape[1]) +
                          " inputs in it, not " + std::to_string(weight[1]));
    const uint64_t rank = matrix ? update.a->shape[0] : 0;
    if (!rank || !update.b || update.b->shape != std::vector{weight[0], rank})
      refuse(adapter, "holds no two matrices that fit " + module);
    if (update.alpha && !std::ranges::all_of(update.alpha->shape, [](uint64_t side) { return side == 1; }))
      refuse(adapter, "holds no single alpha for " + module);
    update.rank = static_cast<uint32_t>(rank);
    update.scale = adapter.strength;
    if (update.alpha) update.scale *= readFloats(*update.alpha)[0] / static_cast<float>(rank);
    if (!std::isfinite(update.scale)) refuse(adapter, "scales " + module + " by a value that is not finite");
  }
  return updates;
}

// A tensor of an update.
std::vector<float> readValues(const Update &update, const SourceTensor &tensor) {
  std::vector<float> values = readFloats(tensor);
  if (!std::ranges::all_of(values, [](float value) { return std::isfinite(value); }))
    refuse(*update.file, "holds a value that is not finite");
  return values;
}

// Adds the files' updates to the weights in fp32 that are loaded.
void addUpdates(std::span<const Updates> files, const std::map<std::string, Fp32Weights> &fp32) {
  const auto add = [](std::span<float> values, const std::vector<float> &change, float scale) {
    vDSP_vsma(change.data(), 1, &scale, values.data(), 1, values.data(), 1, values.size());
  };
  for (const Updates &file : files)
    for (const auto &[module, update] : file) {
      const auto to = fp32.find(module);
      if (to == fp32.end() || to->second.weight.empty()) continue;
      if (update.weight) add(to->second.weight, readValues(update, *update.weight), update.file->strength);
      if (update.bias) add(to->second.bias, readValues(update, *update.bias), update.file->strength);
      if (!update.a) continue;
      const std::vector<float> a = readValues(update, *update.a), b = readValues(update, *update.b);
      std::vector<float> product(to->second.weight.size());
      vDSP_mmul(b.data(), 1, a.data(), 1, product.data(), 1, b.size() / update.rank, a.size() / update.rank,
                update.rank);
      add(to->second.weight, product, update.scale);
    }
}

// An update among those of one projection, of its outputs from `firstOutput`
// on. Its ranks follow those of the updates before it, from `firstRank` on.
struct Term final {
  const Update *update;
  uint32_t firstRank, firstOutput;
};

// A projection that adapters update.
struct Adapted final {
  const BlockAdapters *block;
  ProjectionAdapter BlockAdapters::*projection;
  ProjectionAdapter *adapter;
  uint32_t outputs, inputs;
  bool rotated, quantized;     // of the rows that it updates
  std::vector<uint32_t> ends;  // of the parts of the outputs
  std::vector<Term> terms;
  uint32_t ranks;                            // of all terms
  std::vector<std::vector<uint32_t>> reads;  // the ranks whose columns of B are not zero, of each part
  std::vector<uint32_t> held;                // the rank that each output of `down` is, or kZeros
};
constexpr uint32_t kZeros = UINT32_MAX;

// Runs body(row of B, output, part) for each output of a term.
template <class Body>
void eachOutput(const Adapted &adapted, const Term &term, const std::vector<float> &b, Body body) {
  size_t part = 0;
  for (uint64_t at = 0; at < b.size(); at += term.update->rank) {
    const auto output = static_cast<uint32_t>(term.firstOutput + at / term.update->rank);
    while (output >= adapted.ends[part]) ++part;
    body(&b[at], output, part);
  }
}

// The values that mix() takes together, aligned as the kernel reads them.
constexpr uint32_t kMixed = 64;

// Finds the ranks that each part of the outputs reads.
void findReads(Adapted &adapted) {
  std::vector<std::vector<bool>> reads(adapted.ends.size(), std::vector<bool>(adapted.ranks));  // [part][rank]
  for (const Term &term : adapted.terms)
    eachOutput(adapted, term, readValues(*term.update, *term.update->b), [&](const float *b, uint32_t, size_t part) {
      for (uint32_t r = 0; r < term.update->rank; ++r)
        if (b[r] != 0.0f) reads[part][term.firstRank + r] = true;
    });
  for (const std::vector<bool> &part : reads) {
    std::vector<uint32_t> &ranks = adapted.reads.emplace_back();
    for (uint32_t rank = 0; rank < adapted.ranks; ++rank)
      if (part[rank]) ranks.push_back(rank);
  }
}

// The updates of a block that the Neural Engine computes in one function: of its
// heads, of its attention's output, or of its feed-forward half.
using StageUpdates = std::vector<Adapted *>;

// Whether two blocks' stages update projections of the same shapes.
bool alike(const StageUpdates &a, const StageUpdates &b) {
  return std::ranges::equal(a, b, [](const Adapted *x, const Adapted *y) {
    return x->projection == y->projection && x->outputs == y->outputs && x->inputs == y->inputs;
  });
}

// Lays out a stage's updates in blocks that are alike, in two sizes at most: the
// Neural Engine's program has a function for each layout, and macOS takes over a
// second to compile one. Each part of a projection's outputs has a run of values,
// the ranks that it reads and then zeros; parts that read the same ranks in every
// block share theirs. The greater size holds what any block reads, and the lesser
// what one of them does: the one with which the updates take the least work.
void arrange(std::span<const StageUpdates> blocks) {
  struct Run final {
    size_t projection;
    std::vector<size_t> parts;
    uint64_t work;  // of a value: the inputs and the outputs that it is multiplied for
  };
  std::vector<Run> runs;
  for (size_t p = 0; p < blocks.front().size(); ++p) {
    const Adapted &first = *blocks.front()[p];
    const size_t others = runs.size();
    for (size_t part = 0; part < first.ends.size(); ++part) {
      auto run = std::find_if(runs.begin() + others, runs.end(), [&](const Run &other) {
        return std::ranges::all_of(blocks, [&](const StageUpdates &block) {
          return block[p]->reads[part] == block[p]->reads[other.parts.front()];
        });
      });
      if (run == runs.end()) run = runs.insert(run, {p, {}, first.inputs});
      run->parts.push_back(part);
      run->work += first.ends[part] - (part ? first.ends[part - 1] : 0);
    }
  }

  using Lengths = std::vector<uint32_t>;  // of the runs
  std::vector<Lengths> needed;
  Lengths most(runs.size());
  for (const StageUpdates &block : blocks) {
    Lengths &lengths = needed.emplace_back();
    for (const Run &run : runs) {
      const size_t ranks = std::max<size_t>(block[run.projection]->reads[run.parts.front()].size(), 1);
      lengths.push_back(static_cast<uint32_t>((ranks + kMixed - 1) / kMixed * kMixed));
    }
    std::ranges::transform(most, lengths, most.begin(), [](uint32_t a, uint32_t b) { return std::max(a, b); });
  }
  const auto sizeOf = [&](const Lengths &lengths, const Lengths &lesser) -> const Lengths & {
    return std::ranges::equal(lengths, lesser, std::less_equal{}) ? lesser : most;
  };
  const Lengths lesser = *std::ranges::min_element(needed, {}, [&](const Lengths &candidate) {
    uint64_t work = 0;
    for (const Lengths &lengths : needed)
      for (size_t run = 0; run < runs.size(); ++run) work += runs[run].work * sizeOf(lengths, candidate)[run];
    return work;
  });

  for (size_t block = 0; block < blocks.size(); ++block) {
    const Lengths &size = sizeOf(needed[block], lesser);
    for (size_t index = 0; index < runs.size(); ++index) {
      const Run &run = runs[index];
      Adapted &adapted = *blocks[block][run.projection];
      const DiffusionAdapterPart values{static_cast<uint32_t>(adapted.held.size()), size[index]};
      for (const size_t part : run.parts) adapted.adapter->parts[part] = values;
      adapted.adapter->up.inputs = std::max(adapted.adapter->up.inputs, values.count);
      const std::vector<uint32_t> &ranks = adapted.reads[run.parts.front()];
      adapted.held.insert(adapted.held.end(), ranks.begin(), ranks.end());
      adapted.held.resize(values.first + values.count, kZeros);
    }
    for (Adapted *adapted : blocks[block]) {
      constexpr size_t kStep = DIFFUSION_TILE_OUTPUTS;
      adapted->held.resize((adapted->held.size() + kStep - 1) / kStep * kStep, kZeros);
      adapted->adapter->down.outputs = static_cast<uint32_t>(adapted->held.size());
      adapted->adapter->down.inputs = adapted->inputs;
      adapted->adapter->up.outputs = adapted->outputs;
    }
  }
}

// Multiplies the kMixed vectors of `width` values, one after another, by an
// orthogonal Hadamard matrix. Of `down`'s outputs and of `up`'s inputs alike
// it leaves their product as it is, while each value holds a share of every
// rank: int8 rows have one scale for them all, and a few ranks tower over the
// others (Pika's reach 9 times the RMS of their row).
void mix(float *vectors, uint64_t width) {
  for (uint32_t half = 1; half < kMixed; half *= 2)
    for (uint32_t vector = 0; vector < kMixed; ++vector) {
      if (vector & half) continue;
      float *const a = vectors + vector * width, *const b = a + half * width;
      for (uint64_t i = 0; i < width; ++i) {
        const float sum = a[i] + b[i], difference = a[i] - b[i];
        a[i] = sum;
        b[i] = difference;
      }
    }
  constexpr float scale = 0.125f;  // 1 / sqrt(kMixed)
  for (uint64_t i = 0; i < kMixed * width; ++i) vectors[i] *= scale;
}

// Stores rows of values as weights: int8 with a scale a row, or bf16.
void store(const std::vector<float> &values, const ProjectionWeights &weights) {
  auto *const scales = static_cast<float *>(weights.scales.contents());
  for (uint64_t row = 0; row < weights.outputs; ++row) {
    const float *const from = &values[row * weights.inputs];
    if (!weights.quantized()) {
      uint16_t *const to = static_cast<uint16_t *>(weights.values.contents()) + row * weights.inputs;
      for (uint32_t i = 0; i < weights.inputs; ++i) to[i] = roundBfloat16(from[i]);
      continue;
    }
    float most = 0.0f;
    for (uint32_t i = 0; i < weights.inputs; ++i) most = std::max(most, std::abs(from[i]));
    const float inverse = most > 0.0f ? 127.0f / most : 0.0f;
    int8_t *const to = static_cast<int8_t *>(weights.values.contents()) + row * weights.inputs;
    for (uint32_t i = 0; i < weights.inputs; ++i) to[i] = static_cast<int8_t>(std::rint(from[i] * inverse));
    scales[row] = most / 127.0f;
  }
}

// Stores the values of both of an adapter's, whose ranks are mixed for int8.
void store(std::vector<float> &down, std::vector<float> &up, const ProjectionAdapter &adapter) {
  if (adapter.up.quantized()) {
    const uint64_t inputs = adapter.down.inputs;
    for (uint64_t value = 0; value < adapter.down.outputs; value += kMixed) mix(&down[value * inputs], inputs);
    for (uint64_t value = 0; value < up.size(); value += kMixed) mix(&up[value], 1);
  }
  store(down, adapter.down);
  store(up, adapter.up);
}

// Memory for both, in int8 or bf16.
void allocate(metal::MetalBackend &backend, ProjectionAdapter &adapter, bool int8) {
  const auto buffer = [&](uint64_t bytes) {
    return backend.allocateBuffer(bytes, metal::BufferStorage::Shared, "adapter weights");
  };
  for (ProjectionWeights *weights : {&adapter.down, &adapter.up}) {
    weights->values = buffer(uint64_t{weights->outputs} * weights->inputs * (int8 ? 1 : 2));
    if (int8) weights->scales = buffer(weights->outputs * sizeof(float));
  }
}

float rms(const std::vector<float> &values) {
  float result;
  vDSP_rmsqv(values.data(), 1, &result, values.size());
  return result;
}

// Writes a projection's adapter as it was arranged.
void fill(const Adapted &adapted) {
  const ProjectionAdapter &adapter = *adapted.adapter;
  const uint64_t inputs = adapted.inputs, stride = adapter.up.inputs;
  std::vector<float> down(adapter.down.outputs * inputs), up(adapted.outputs * stride);
  for (const Term &term : adapted.terms) {
    // The term's own rank that a value holds. For a value of another term or of
    // zeros it is `ranks` or more, as the unsigned subtraction may wrap.
    const uint32_t ranks = term.update->rank;
    const auto rankOf = [&](uint64_t value) { return adapted.held[value] - term.firstRank; };
    const std::vector<float> a = readValues(*term.update, *term.update->a),
                             b = readValues(*term.update, *term.update->b);
    // In int8 the ranks of all terms share a scale, in what `down` makes of a row
    // as in a row of `up`, and small values beside large ones round to nothing.
    // So a term's A and B get the same RMS, whichever has the file's scale.
    const float scale = term.update->scale, sizeA = rms(a), sizeB = rms(b) * std::abs(scale);
    if (sizeA == 0.0f || sizeB == 0.0f) continue;  // it updates nothing
    const float balance = adapted.quantized ? std::sqrt(sizeB / sizeA) : 1.0f;
    for (uint64_t value = 0; value < adapter.down.outputs; ++value) {
      const uint64_t rank = rankOf(value);
      if (rank >= ranks) continue;
      float *const to = &down[value * inputs];
      for (uint64_t i = 0; i < inputs; ++i) to[i] = a[rank * inputs + i] * balance;
      if (adapted.rotated) rotate({to, inputs});
    }
    eachOutput(adapted, term, b, [&](const float *from, uint32_t output, size_t part) {
      const auto &[first, count] = adapter.parts[part];
      for (uint32_t value = 0; value < count; ++value)
        if (const uint32_t rank = rankOf(first + value); rank < ranks)
          up[output * stride + value] = from[rank] * scale / balance;
    });
  }
  store(down, up, adapter);
}

// The updates of a projection, which is made of whole modules. One at a scale of
// 0 is none: adding zeros would still round the sums otherwise.
Adapted adaptedBy(std::span<const Updates> files, const ProjectionSource &source, const StoredProjection &projection,
                  bool int8Weights, bool bf16Rows, std::vector<uint32_t> ends, BlockAdapters &block,
                  ProjectionAdapter BlockAdapters::*adapter) {
  Adapted adapted{&block, adapter, &(block.*adapter), projection.outputs, projection.inputs, int8Weights,
                  int8Weights && !bf16Rows, std::move(ends), {}, 0, {}, {}};
  for (const Updates &file : files) {
    uint32_t first = 0;  // output of the module
    for (const OutputRange &range : source) {
      for (const auto &[name, update] : file) {
        if (update.module->outputs.module != range.module || update.scale == 0.0f) continue;
        adapted.terms.push_back({&update, adapted.ranks, first + update.module->outputs.first});
        adapted.ranks += update.rank;
      }
      first += range.count;
    }
  }
  return adapted;
}

constexpr std::pair<std::string BlockSource::*, metal::MetalBuffer BlockAdapters::*> kNorms[] = {
    {&BlockSource::attentionNorm, &BlockAdapters::attentionNorm},
    {&BlockSource::feedForwardNorm, &BlockAdapters::feedForwardNorm},
    {&BlockSource::queryNorm, &BlockAdapters::queryNorm},
    {&BlockSource::keyNorm, &BlockAdapters::keyNorm},
    {&BlockSource::attentionUpdateNorm, &BlockAdapters::attentionUpdateNorm},
    {&BlockSource::feedForwardUpdateNorm, &BlockAdapters::feedForwardUpdateNorm},
};
// The module whose weight a norm's tensor is.
std::string moduleOf(const std::string &norm) { return norm.substr(0, norm.rfind('.')); }

void addModules(Modules &modules, const std::map<std::string, Fp32Weights> &fp32,
                const model::SafetensorsCheckpoint &checkpoint) {
  for (const auto &[module, weights] : fp32)
    modules[underscored(module)] = {module, wholeModule(checkpoint, module), true};
}

// Adds the other names of those modules in fp32 that are there.
void addNames(Modules &modules, const std::map<std::string, OutputRange> &parts) {
  for (const auto &[name, outputs] : parts)
    if (const auto known = modules.find(underscored(outputs.module)); known != modules.end() && known->second.fp32)
      modules[underscored(name)] = Module(known->second);
}

} // namespace

void updateModules(std::span<const AdapterFile> files, const model::SafetensorsCheckpoint &checkpoint,
                   const std::map<std::string, Fp32Weights> &fp32, const std::map<std::string, OutputRange> &parts) {
  Modules modules;
  addModules(modules, fp32, checkpoint);
  addNames(modules, parts);
  for (const AdapterFile &file : files) {
    const auto opened = open(file);
    const Updates updates = readUpdates(*opened, file, modules, checkpoint, true);
    addUpdates({&updates, 1}, fp32);
  }
}

std::vector<BlockAdapters> loadAdapters(metal::MetalBackend &backend, std::span<const AdapterFile> files,
                                        const model::SafetensorsCheckpoint &checkpoint,
                                        std::span<const BlockSource> blocks,
                                        const std::map<std::string, Fp32Weights> &fp32,
                                        const std::map<std::string, OutputRange> &parts, bool bf16Rows) {
  Modules modules;
  addModules(modules, fp32, checkpoint);
  for (const auto &[module, outputs] : parts) modules[underscored(module)] = {module, outputs, false};
  for (const BlockSource &block : blocks) {
    for (const auto &[norm, adapted] : kNorms)
      if (!(block.*norm).empty()) addModules(modules, {{moduleOf(block.*norm), {}}}, checkpoint);
    for (const BlockProjection &projection : kBlockProjections)
      for (const OutputRange &range : block.*projection.source) {
        if (range.count != wholeModule(checkpoint, range.module).count)
          throw std::invalid_argument("an adapter updates whole modules, and a projection is a part of " +
                                      range.module);
        modules[underscored(range.module)] = {range.module, range, false};
      }
  }
  addNames(modules, parts);
  std::vector<std::shared_ptr<const model::SafetensorsCheckpoint>> opened;
  std::vector<Updates> updates;
  for (const AdapterFile &file : files) {
    opened.push_back(open(file));
    updates.push_back(readUpdates(*opened.back(), file, modules, checkpoint));
  }
  addUpdates(updates, fp32);

  std::vector<BlockAdapters> result(blocks.size());
  for (size_t index = 0; index < blocks.size(); ++index)
    for (const auto &[norm, changed] : kNorms) {
      const std::string &tensor = blocks[index].*norm, module = moduleOf(tensor);
      if (std::ranges::none_of(updates, [&](const Updates &file) { return file.contains(module); })) continue;
      std::vector<float> values = loadTensor(checkpoint, tensor, {0}).values;
      addUpdates(updates, {{module, {values, {}}}});
      metal::MetalBuffer &to = result[index].*changed =
          backend.allocateBuffer(values.size() * sizeof(uint16_t), metal::BufferStorage::Shared, "adapted norm");
      std::ranges::transform(values, static_cast<uint16_t *>(to.contents()), roundBfloat16);
    }
  std::vector<Adapted> adapted;
  for (size_t index = 0; index < blocks.size(); ++index) {
    const BlockSource &block = blocks[index];
    for (const BlockProjection &projection : kBlockProjections) {
      const StoredProjection stored = storedProjection(checkpoint, block.*projection.source);
      std::vector<uint32_t> ends;
      for (uint32_t part = 1; part <= projection.parts; ++part)
        ends.push_back(stored.outputs / projection.parts * part);
      // Heads of queries may share those of keys and values, which are as many as one
      // another. The attention's output takes as many values as there are queries.
      if (projection.source == &BlockSource::heads) {
        ends[0] = storedProjection(checkpoint, block.attention).inputs;
        ends[1] = ends[0] + (stored.outputs - ends[0]) / 2;
      }
      adapted.push_back(adaptedBy(updates, block.*projection.source, stored, stored.int8(block.packedArithmetic),
                                  bf16Rows, std::move(ends), result[index], projection.adapter));
    }
  }
  std::erase_if(adapted, [](const Adapted &each) { return each.terms.empty(); });

  // The thread that owns the backend allocates between two passes over the
  // projections on every core. Both read B: those of one adapter take 1.4 GB,
  // too much to hold in between.
  parallelFor(adapted.size(), [&](size_t index, unsigned) { findReads(adapted[index]); });
  // The stages, block by block, and then those of blocks that are alike.
  std::vector<StageUpdates> stages;
  std::vector<std::vector<StageUpdates>> groups;
  for (Adapted &each : adapted) {
    const bool begun = !stages.empty() && each.projection == &BlockAdapters::feedForward &&
                       stages.back().front()->projection == &BlockAdapters::gate &&
                       stages.back().front()->block == each.block;
    if (begun) stages.back().push_back(&each);
    else stages.push_back({&each});
  }
  for (StageUpdates &stage : stages) {
    const auto group = std::ranges::find_if(
        groups, [&](const std::vector<StageUpdates> &others) { return alike(others.front(), stage); });
    if (group != groups.end()) group->push_back(std::move(stage));
    else groups.push_back({std::move(stage)});
  }
  for (const std::vector<StageUpdates> &group : groups) arrange(group);
  for (const Adapted &each : adapted) allocate(backend, *each.adapter, each.quantized);
  parallelFor(adapted.size(), [&](size_t index, unsigned) { fill(adapted[index]); });
  return result;
}

AffineMap loadLayer(const model::SafetensorsCheckpoint &checkpoint, std::span<const AdapterFile> files,
                    const std::string &module, uint64_t outputs, uint64_t inputs,
                    const std::map<std::string, OutputRange> &parts) {
  AffineMap map = loadMap(checkpoint, module, outputs, inputs);
  updateModules(files, checkpoint, {{module, {map.weights, map.bias}}}, parts);
  return map;
}

uint32_t adapterValues(std::span<const BlockAdapters> blocks) noexcept {
  uint32_t values = 0;
  for (const BlockAdapters &block : blocks)
    for (const BlockProjection &projection : kBlockProjections)
      values = std::max(values, (block.*projection.adapter).down.outputs);
  return values;
}

std::vector<BlockAdapters> int8Adapters(metal::MetalBackend &backend, std::span<const BlockAdapters> blocks) {
  struct Rounded final {
    const ProjectionAdapter *from;
    ProjectionAdapter *to;
    uint32_t parts;  // of the outputs, equal ones
  };
  std::vector<BlockAdapters> result(blocks.begin(), blocks.end());
  std::vector<Rounded> rounded;
  for (size_t block = 0; block < blocks.size(); ++block)
    for (const BlockProjection &projection : kBlockProjections) {
      const ProjectionAdapter &from = blocks[block].*projection.adapter;
      if (!from || from.up.quantized()) continue;
      ProjectionAdapter &to = result[block].*projection.adapter;
      allocate(backend, to, true);
      rounded.push_back({&from, &to, projection.parts});
    }
  parallelFor(rounded.size(), [&](size_t index, unsigned) {
    const auto &[from, to, parts] = rounded[index];
    const auto valuesOf = [](const ProjectionWeights &weights) {
      const std::span stored(static_cast<const uint16_t *>(weights.values.contents()),
                             uint64_t{weights.outputs} * weights.inputs);
      std::vector<float> values(stored.size());
      std::ranges::transform(stored, values.begin(), widenBfloat16);
      return values;
    };
    std::vector<float> down = valuesOf(from->down), up = valuesOf(from->up);
    const uint64_t inputs = from->down.inputs, stride = from->up.inputs;
    // As fill() balances a term's A and B, what each value is made of and what is
    // made of it.
    std::vector<double> made(from->down.outputs), makes(from->down.outputs);
    for (uint64_t i = 0; i < down.size(); ++i) made[i / inputs] += double{down[i]} * down[i];
    const auto eachUp = [&](const auto &body) {
      for (uint64_t output = 0; output < from->up.outputs; ++output) {
        const auto &[first, count] = from->parts[output * parts / from->up.outputs];
        for (uint32_t value = 0; value < count; ++value) body(up[output * stride + value], first + value);
      }
    };
    eachUp([&](float b, uint32_t value) { makes[value] += double{b} * b; });
    std::vector<float> balance(from->down.outputs, 1.0f);
    for (size_t value = 0; value < balance.size(); ++value)
      if (made[value] > 0.0 && makes[value] > 0.0)
        balance[value] = static_cast<float>(std::sqrt(std::sqrt(makes[value] / made[value])));
    for (uint64_t value = 0; value < balance.size(); ++value) {
      const std::span row(&down[value * inputs], inputs);
      for (float &each : row) each *= balance[value];
      rotate(row);
    }
    eachUp([&](float &b, uint32_t value) { b /= balance[value]; });
    store(down, up, *to);
  });
  return result;
}

} // namespace splash::diffusion
