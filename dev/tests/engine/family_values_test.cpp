// What the start options and the engine's memory and caches take from each
// family Splash serves (model::kFamilies), against family_values_golden.txt:
// the facts the options of a start depend on (model::familyFacts), the bytes
// of a KV page of each form in each KV format and the extents a pool of each
// size takes, a lane's and a cached state's bytes in each state format, and the
// persistent cache's namespace of each pair of formats. A change to shared
// code that moves one of them for a family fails here, and names the values
// it now has; a new family adds its lines.

#include "TestChecks.hpp"
#include "TestDrafts.hpp"
#include "TestFiles.hpp"
#include "engine/RuntimeResources.hpp"
#include "model/ModelDescriptor.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace splash;

namespace {

using splash::test::require;

// The draft each family's values are taken with: the one
// dev/tests/fixtures/model-configs describes for it (TestDrafts.hpp), none for
// a family that decodes without one.
model::DFlashDraftLayout draftOf(std::string_view family) {
  if (family == model::Qwen3_8Layout{}.family)
    return test::qwen3_8Draft();
  if (family == model::Qwen3_6MoeLayout{}.family)
    return test::qwen3_6MoeDraft();
  if (family == model::kQwen3_5_122BLayout.family)
    return test::qwen3_5_122BDraft();
  if (family == model::Qwen4ExpLayout{}.family)
    return test::flashNextDraft();
  if (family == model::kQwen4_35BLayout.family)
    return test::qwen4_35bDraft();
  if (family == model::FlintLayout{}.family)
    return test::flintDraft();
  if (family == model::Inkling2LoopLayout{}.family)
    return test::inkling2Draft();
  if (family == model::Hy4Layout{}.family)
    return {};
  if (family == model::MuseGlimmerLayout{}.family)
    return test::museGlimmerDraft();
  throw std::logic_error(std::string(family) + " has no draft to take its values with");
}

// Pools of a few pages to a million, around the extent sizes.
constexpr std::array<uint64_t, 22> kPoolPages{
    1, 31, 32, 63, 64, 127, 128, 129, 255, 256, 257, 511, 512, 1000, 4095, 4096, 10'000, 65'535, 65'536,
    100'000, 262'144, 1'000'000};

std::string familyValues(const std::filesystem::path &fixtures) {
  std::ostringstream out;
  const std::vector<model::FamilyFacts> facts = model::familyFacts();
  size_t index = 0;
  model::forEachFamily([&](const auto &family) {
    const model::DFlashDraftLayout draft = draftOf(family.family);
    // A family whose drafts choose their mask token holds its draft's, the
    // fixture's first reserved token.
    auto target = family;
    if (target.draftChoosesMaskToken()) target.maskToken = target.firstDraftMaskToken;
    const model::ModelDescriptor model = [&] {
      if (target.hy4.present()) {
        const test::TemporaryDirectory root("splash-hy4-family-values");
        std::filesystem::copy_file(fixtures / "hy4-flash" / "config.json", root.path() / "config.json");
        test::writeFile(root.path() / "model.json",
                        R"({"version":1,"model":"Hy4","target_format":"gguf","vision_format":"none"})");
        return model::inspectModelRoot(root.path());
      }
      return model::makeModelDescriptor(std::string(family.family), target, draft,
                                        ops::visionLayout(family.visionTower, draft.hiddenSize),
                                        model::TargetSource::Gguf, model::VisionSource::None);
    }();
    require(model.valid(), std::string(family.family) + "'s descriptor is not valid");
    const kv::Layout &kv = model.targetKvLayout;
    const model::FamilyFacts &own = facts.at(index++);
    require(own.family == family.family, std::string(family.family) + "'s facts are another family's");
    out << "family " << family.family << '\n'
        << "facts experts " << own.experts << " recurrent-state " << own.recurrentState << " ple-table "
        << own.pleTable << " sparse-kv " << own.sparseKv << " dense-ffn " << own.denseFfn << " context "
        << own.contextTokens << ".." << own.maximumContextTokens << " activations " << own.activations << '\n'
        << "kv layers " << kv.attentionLayers << " heads " << kv.kvHeads << " dimension " << kv.headDimension
        << " index " << kv.indexDimension << (kv.sharedKeyValue ? " keys-only" : kv.valuesTokenMajor ? " values-token-major" : "");
    if (kv.windowedLayers)
      out << " window " << kv.windowTokens << " layers 0x" << std::hex << kv.windowedLayers << std::dec;
    out << '\n';
    // Each KV format the family takes (FamilyFacts::kvFormats); a start of
    // any other stops before anything is planned of it, naming the family
    // trained with it (model::kvFormatRefusal).
    std::vector<kv::Format> formats;
    for (const kv::FormatFacts &facts : kv::kFormatFacts) {
      const std::optional<std::string> refusal = model::kvFormatRefusal(model, facts.format);
      if (own.kvFormats & kv::formatBit(facts.format)) {
        require(!refusal, std::string(family.family) + " refused a KV format it takes");
        formats.push_back(facts.format);
        continue;
      }
      // A rotated format a family refuses: one of two widths, which
      // Hy4-flash's latent rows, a token's key and value at once, cannot
      // hold, or any where its attention kernels do not read them (Muse
      // Glimmer's).
      if (kv::rotated(facts.format)) {
        const std::string why =
            kv.sharedKeyValue
                ? " stores keys and values at two widths, and " + std::string(family.family) +
                      " keeps one row a token as both its key and its value"
                : std::string(" takes KV heads a power of two of at least 32 dimensions wide and attention kernels "
                              "that read them rotated");
        require(refusal == "--kv-format " + std::string(facts.name) + why + "; " + std::string(family.family) +
                               " takes " + kv::formatChoices(own.kvFormats),
                std::string(family.family) + "'s refusal of " + std::string(facts.name) + " is " +
                    refusal.value_or("none"));
        continue;
      }
      const std::string trained = facts.format == kv::Format::Q4 ? "Muse-Glimmer-1.5-30B" : "Qwen4-35B-A3B";
      require(refusal == "--kv-format " + std::string(facts.name) + " is the KV format " + trained +
                             " was trained with; " + std::string(family.family) + " takes " + kv::formatChoices(own.kvFormats),
              std::string(family.family) + "'s refusal of " + std::string(facts.name) + " is " + refusal.value_or("none"));
    }
    for (const kv::Format format : formats) {
      kv::Layout layout = kv;
      layout.format = format;
      require(layout.valid(), std::string(family.family) + " takes a KV format its layout cannot hold");
      out << "kv " << kv::formatName(format) << " page " << layout.bytesPerModelPage(kv::PageForm::Full)
          << " index-page " << layout.bytesPerModelPage(kv::PageForm::Index)
          << " alignment " << layout.extentAlignmentPages() << " extents " << layout.minimumExtentPages() << ".."
          << layout.maximumExtentPages() << '\n'
          << "kv " << kv::formatName(format) << " extent-pages";
      for (const uint64_t pages : kPoolPages)
        out << ' ' << pages << ':' << layout.extentPagesFor(pages);
      out << '\n';
    }
    for (const ops::GdnStateFormat format : {ops::GdnStateFormat::Float32, ops::GdnStateFormat::BFloat16}) {
      model::CompositeStateLayout states = model.stateLayout;
      states.target.format = format;
      out << "state " << (format == ops::GdnStateFormat::Float32 ? "fp32" : "bf16") << " cell "
          << states.target.cellBytes() << " lane " << states.laneBytes() << " cached " << states.cachedBytes()
          << '\n';
      for (const kv::Format kvFormat : formats) {
        kv::Layout layout = kv;
        layout.format = kvFormat;
        const engine::RuntimeCacheIdentity identity = engine::makeRuntimeCacheIdentity(
            std::string(64, 'a'), std::string(64, 'b'), "build", layout, model.ropeScaling);
        out << "namespace " << kv::formatName(kvFormat) << ' '
            << (format == ops::GdnStateFormat::Float32 ? "fp32" : "bf16") << ' '
            << engine::persistentCacheNamespace(identity, states) << '\n';
        // bf16 activations (--activations bf16) compute other pages and
        // states than auto's: a namespace of their own, while auto's is the
        // golden's.
        engine::RuntimeCacheIdentity bf16 = identity;
        bf16.activations = ops::Int8Activations::Off;
        require(engine::persistentCacheNamespace(bf16, states) != engine::persistentCacheNamespace(identity, states),
                "bf16 activations shared auto's persistent cache namespace");
      }
    }
  });
  return out.str();
}

// The golden's lines, without its comments.
std::string golden(const char *path) {
  std::ifstream file(path);
  require(static_cast<bool>(file), std::string("cannot read ") + path);
  std::string values, line;
  while (std::getline(file, line))
    if (!line.empty() && line.front() != '#')
      values += line + '\n';
  return values;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " family_values_golden.txt\n";
    return 2;
  }
  try {
    const auto fixtures = std::filesystem::path(argv[1]).parent_path().parent_path() / "fixtures" / "model-configs";
    const std::string values = familyValues(fixtures);
    require(values == golden(argv[1]),
            std::string(argv[1]) + " does not hold the families' values, which are now:\n" + values);
    std::cout << "family values match " << argv[1] << '\n';
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "family values test failed: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
