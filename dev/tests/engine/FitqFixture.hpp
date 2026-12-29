#pragma once

#include "OqhFixture.hpp"
#include "model/WeightStore.hpp"

#include <fstream>
#include <map>
#include <random>

namespace splash::test {

// Two routed experts' fused gate/up weights with unequal stream lengths and
// the same input sign vector. The nonzero row scales and units are exact fp32.
struct FitqFixture final {
  static constexpr uint32_t rows = 1024, columns = 1024;
  static constexpr std::array<TrellisCode, 2> codes{TrellisT3p5, TrellisT2};
  static constexpr std::array<float, 2> units{0.125f, 0.25f};
  static constexpr std::array<std::string_view, 2> names{"layers.0.experts.0.gate_up", "layers.0.experts.1.gate_up"};
  std::array<std::vector<uint32_t>, 2> streams, outputSigns;
  std::array<std::vector<_Float16>, 2> rowScales;
  std::vector<uint32_t> inputSigns;
  std::array<uint8_t, 2 * 128> lookup{};
  std::array<_Float16, 2> lookupScales{0.125f, 0.25f};
  std::array<uint8_t, 16 * columns> plain{};
  std::array<_Float16, 16> plainScales{};
  uint32_t plainSigns = 0b101101011;
  uint64_t firstPayloadByte = 0;

  explicit FitqFixture(const std::filesystem::path &path) {
    using Part = std::span<const std::byte>;
    const auto jsonObject = [](const std::map<std::string, std::string> &fields) {
      std::string json = "{";
      for (const auto &[key, value] : fields) {
        if (json.size() > 1) json += ',';
        json += '"' + key + "\":" + value;
      }
      return json + '}';
    };
    const auto quote = [](std::string_view value) { return '"' + std::string(value) + '"'; };
    std::vector<uint8_t> payload;
    std::map<std::string, std::string> tensors, digests;
    const auto entry = [&](std::string_view name, std::map<std::string, std::string> metadata,
                           const std::map<std::string, Part> &parts) {
      std::vector<uint8_t> data;
      std::map<std::string, std::string> ranges;
      for (const auto &[part, bytes] : parts) {
        payload.resize((payload.size() + 63) & ~size_t{63}, 0);
        ranges.emplace(part, '[' + std::to_string(payload.size()) + ',' + std::to_string(bytes.size()) + ']');
        const auto *first = reinterpret_cast<const uint8_t *>(bytes.data());
        payload.insert(payload.end(), first, first + bytes.size());
        data.insert(data.end(), first, first + bytes.size());
      }
      metadata.emplace("parts", jsonObject(ranges));
      tensors.emplace(name, jsonObject(metadata));
      digests.emplace(name, quote(model::weightDigest(data)));
    };
    std::mt19937 random(355);
    const auto randomWords = [&](std::vector<uint32_t> &v, size_t words) {
      v.resize(words);
      for (auto &word : v) word = random();
    };
    randomWords(inputSigns, columns / 32);
    entry("input", {{"kind", quote("signs")}, {"role", quote("signs")}, {"layer", "0"},
                    {"shape", "[1024]"}, {"n", "1024"}, {"block", "1024"}},
          {{"bits", std::as_bytes(std::span(inputSigns))}});
    for (size_t expert = 0; expert < names.size(); ++expert) {
      const TrellisCode code = codes[expert];
      randomWords(streams[expert], rows / 16 * (columns / 16) * code);
      randomWords(outputSigns[expert], rows / 32);
      auto &scales = rowScales[expert];
      scales.resize(rows);
      for (_Float16 &scale : scales) scale = static_cast<_Float16>((random() % 15 + 1) / 2048.0f);
      const FitqCode &type = fitqCode(code);
      entry(names[expert],
            {{"kind", quote("packed")}, {"role", quote("experts")}, {"layer", "0"}, {"shape", "[1024,1024]"},
             {"code", quote(type.name)}, {"effort", quote("fixture")}, {"rot_in", "1024"}, {"rot_out", "128"},
             {"sign_in", quote("input")}, {"V", "4"}, {"L", code == TrellisT3p5 ? "24" : "32"},
             {"kS", std::to_string(code / 2)}, {"centre", code == TrellisT3p5 ? "21.0" : "126.35546875"},
             {"unit", expert == 0 ? "0.125" : "0.25"}},
            {{"out_signs", std::as_bytes(std::span(outputSigns[expert]))},
             {"s_row", std::as_bytes(std::span(scales))}, {"streams", std::as_bytes(std::span(streams[expert]))}});
    }
    for (uint8_t &value : lookup) value = static_cast<uint8_t>(random());
    entry("lookup", {{"kind", quote("int8row")}, {"role", quote("embedding")}, {"layer", "-1"}, {"shape", "[2,128]"}},
          {{"scale", std::as_bytes(std::span(lookupScales))}, {"u8", std::as_bytes(std::span(lookup))}});
    for (uint8_t &value : plain) value = static_cast<uint8_t>(random());
    for (_Float16 &scale : plainScales) scale = static_cast<_Float16>((random() % 15 + 1) / 2048.0f);
    entry("plain", {{"kind", quote("plain8")}, {"role", quote("head")}, {"layer", "-1"}, {"shape", "[16,1024]"},
                    {"rot_in", "1024"}, {"rot_out", "16"}, {"sign_in", quote("input")}},
          {{"out_signs", std::as_bytes(std::span(&plainSigns, 1))}, {"s_row", std::as_bytes(std::span(plainScales))},
           {"u8", std::as_bytes(std::span(plain))}});
    const auto tensorJson = jsonObject(tensors), digestJson = jsonObject(digests);
    const std::string weights = jsonObject({{"tensor_sha256", digestJson}, {"tensors", tensorJson}});
    const std::string placeholder(64, '0');
    const std::string namesJson = jsonObject({{"layers", quote("layers.")}, {"experts", quote("experts")},
                                             {"embedding", quote("embedding")}, {"head", quote("head")}});
    const auto meta = jsonObject({{"names", namesJson}, {"signature", quote(placeholder)}, {"snapshot", quote("1.0")},
                                  {"tensor_sha256", digestJson}, {"weights_sha256", quote(model::weightDigest(weights))}});
    std::string header = jsonObject({{"format", quote("FITQ")}, {"meta", meta}, {"tensors", tensorJson}, {"version", "1"}});
    header.replace(header.find(placeholder), placeholder.size(), model::weightDigest(header));
    header.resize(((16 + header.size() + 63) & ~size_t{63}) - 16, ' ');
    const uint64_t headerBytes = header.size();
    firstPayloadByte = 16 + headerBytes;
    std::ofstream file(path, std::ios::binary);
    file.write("FITQ\1\0\0\0", 8);
    file.write(reinterpret_cast<const char *>(&headerBytes), sizeof(headerBytes));
    file.write(header.data(), header.size());
    file.write(reinterpret_cast<const char *>(payload.data()), payload.size());
    file.close();
    require(bool(file), "write FITQ fixture");
  }
};

} // namespace splash::test
