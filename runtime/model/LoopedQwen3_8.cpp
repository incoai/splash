#include "model/LoopedQwen3_8.hpp"

#include <bit>
#include <cmath>
#include <cctype>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <utility>

namespace splash::model {
namespace {

uint64_t readLittleEndianU64(std::ifstream &in) {
  uint8_t bytes[8]{};
  if (!in.read(reinterpret_cast<char *>(bytes), 8))
    throw std::runtime_error("unexpected EOF reading safetensors header length");
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= uint64_t{bytes[i]} << (8 * i);
  return v;
}

float fp16ToFloat(uint16_t h) noexcept {
  const uint32_t sign = (uint32_t{h & 0x8000u}) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  const uint32_t mant = h & 0x03ffu;
  uint32_t f = 0;
  if (exp == 0) {
    if (mant == 0) {
      f = sign;
    } else {
      float v = std::ldexp(static_cast<float>(mant), -24);
      return (h & 0x8000u) ? -v : v;
    }
  } else if (exp == 31) {
    f = sign | 0x7f800000u | (mant << 13);
  } else {
    f = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  return std::bit_cast<float>(f);
}

// Minimal strict JSON parser for safetensors headers (nested objects, strings,
// non-negative integer arrays).
class HeaderParser final {
public:
  explicit HeaderParser(std::string_view text) : s_(text) {}

  std::unordered_map<std::string, SafetensorsEntry> parseRoot() {
    std::unordered_map<std::string, SafetensorsEntry> result;
    expect('{');
    skipWs();
    if (peek() == '}') {
      ++pos_;
      return result;
    }
    while (true) {
      std::string key = parseString();
      expect(':');
      if (key == "__metadata__") {
        skipValue();
      } else {
        result.emplace(std::move(key), parseEntry());
      }
      skipWs();
      if (peek() == ',') {
        ++pos_;
        continue;
      }
      expect('}');
      break;
    }
    return result;
  }

private:
  void skipWs() noexcept {
    while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
  }
  char peek() noexcept {
    skipWs();
    return pos_ < s_.size() ? s_[pos_] : '\0';
  }
  void expect(char c) {
    skipWs();
    if (pos_ >= s_.size() || s_[pos_] != c)
      throw std::runtime_error(std::string("malformed safetensors header: expected '") + c + "'");
    ++pos_;
  }
  std::string parseString() {
    expect('"');
    std::string out;
    while (pos_ < s_.size()) {
      const char c = s_[pos_++];
      if (c == '"') return out;
      if (c == '\\') {
        if (pos_ >= s_.size()) throw std::runtime_error("unterminated escape in safetensors header");
        const char esc = s_[pos_++];
        switch (esc) {
        case '"': case '\\': case '/': out.push_back(esc); break;
        case 'n': out.push_back('\n'); break;
        case 't': out.push_back('\t'); break;
        case 'r': out.push_back('\r'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'u':
          if (pos_ + 4 > s_.size()) throw std::runtime_error("truncated unicode escape");
          pos_ += 4;
          out.push_back('?');
          break;
        default: out.push_back(esc); break;
        }
      } else {
        out.push_back(c);
      }
    }
    throw std::runtime_error("unterminated string in safetensors header");
  }
  uint64_t parseU64() {
    skipWs();
    if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_])))
      throw std::runtime_error("expected integer in safetensors header");
    uint64_t v = 0;
    while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
      v = v * 10 + static_cast<uint64_t>(s_[pos_++] - '0');
    }
    return v;
  }
  std::vector<uint64_t> parseU64Array() {
    expect('[');
    std::vector<uint64_t> out;
    skipWs();
    if (peek() == ']') {
      ++pos_;
      return out;
    }
    while (true) {
      out.push_back(parseU64());
      skipWs();
      if (peek() == ',') {
        ++pos_;
        continue;
      }
      expect(']');
      break;
    }
    return out;
  }
  void skipValue() {
    const char c = peek();
    if (c == '"') {
      (void)parseString();
    } else if (c == '{') {
      ++pos_;
      if (peek() == '}') {
        ++pos_;
        return;
      }
      while (true) {
        (void)parseString();
        expect(':');
        skipValue();
        if (peek() == ',') {
          ++pos_;
          continue;
        }
        expect('}');
        break;
      }
    } else if (c == '[') {
      ++pos_;
      if (peek() == ']') {
        ++pos_;
        return;
      }
      while (true) {
        skipValue();
        if (peek() == ',') {
          ++pos_;
          continue;
        }
        expect(']');
        break;
      }
    } else {
      while (pos_ < s_.size() && s_[pos_] != ',' && s_[pos_] != '}' && s_[pos_] != ']' &&
             !std::isspace(static_cast<unsigned char>(s_[pos_]))) {
        ++pos_;
      }
    }
  }
  SafetensorsEntry parseEntry() {
    SafetensorsEntry e;
    expect('{');
    if (peek() == '}') {
      ++pos_;
      return e;
    }
    while (true) {
      const std::string field = parseString();
      expect(':');
      if (field == "dtype") {
        e.dtype = parseString();
      } else if (field == "shape") {
        e.shape = parseU64Array();
      } else if (field == "data_offsets") {
        const auto offsets = parseU64Array();
        if (offsets.size() != 2 || offsets[1] < offsets[0])
          throw std::runtime_error("invalid data_offsets in safetensors header");
        e.dataOffset = offsets[0];
        e.dataBytes = offsets[1] - offsets[0];
      } else {
        skipValue();
      }
      if (peek() == ',') {
        ++pos_;
        continue;
      }
      expect('}');
      break;
    }
    return e;
  }

  std::string_view s_;
  size_t pos_ = 0;
};

metal::MetalBuffer uploadF32(metal::MetalBackend &backend, std::span<const float> data, const char *label) {
  const uint64_t bytes = data.size() * sizeof(float);
  metal::MetalBuffer buf = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
  std::memcpy(buf.contents(), data.data(), bytes);
  return buf;
}

ops::QuantizedSegment uploadBf16Rows(metal::MetalBackend &backend, std::span<const float> data, uint32_t rows,
                                     uint32_t cols, const char *label) {
  if (data.size() != uint64_t{rows} * cols)
    throw std::invalid_argument(std::string(label) + ": element count mismatch");
  const uint64_t bytes = data.size() * sizeof(uint16_t);
  metal::MetalBuffer buf = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
  auto *dst = static_cast<uint16_t *>(buf.contents());
  for (size_t i = 0; i < data.size(); ++i) dst[i] = looped_ref::floatToBf16(data[i]);
  return ops::QuantizedSegment::rows(GGUF_FMT_BF16, rows, cols, std::move(buf));
}

// Clamps a pass/remaining slot index into [0, rows - 1].
uint32_t clampSlot(uint32_t idx, uint32_t rows) noexcept {
  return rows == 0 ? 0 : std::min(idx, rows - 1);
}

ops::LoopedLoraPair loadLoraPair(metal::MetalBackend &backend, const SingleSafetensorsFile &file,
                                 const std::string &prefix, float alpha, std::optional<uint32_t> pIdx,
                                 std::optional<uint32_t> remIdx, uint32_t &maxRank,
                                 bool reorderGdnTiledInputs = false) {
  const std::string keyA = prefix + ".lora_a";
  if (!file.has(keyA)) return {};
  const std::string keyB = prefix + ".lora_b";
  const SafetensorsEntry &entA = file.require(keyA);
  const SafetensorsEntry &entB = file.require(keyB);
  if (entA.shape.size() != 2 || entB.shape.size() != 2 || entA.shape[0] != entB.shape[1])
    throw std::invalid_argument("invalid LoRA shapes for " + prefix);

  const uint32_t rank = static_cast<uint32_t>(entA.shape[0]);
  const uint32_t inDims = static_cast<uint32_t>(entA.shape[1]);
  const uint32_t outDims = static_cast<uint32_t>(entB.shape[0]);
  maxRank = std::max(maxRank, rank);

  std::vector<float> aData = file.readFloat32(keyA);
  if (reorderGdnTiledInputs) {
    constexpr uint32_t kKeyHeads = Qwen3_8Layout{}.gdnKeyHeads;
    constexpr uint32_t kValHeads = Qwen3_8Layout{}.gdnValueHeads;
    constexpr uint32_t kHeadDim = Qwen3_8Layout{}.gdnHeadDimension;
    constexpr uint32_t kHeadsPerKey = kValHeads / kKeyHeads;
    if (inDims == kValHeads * kHeadDim) {
      std::vector<float> tiled(aData.size());
      for (uint32_t r = 0; r < rank; ++r) {
        const uint64_t rowBase = uint64_t{r} * inDims;
        for (uint32_t h = 0; h < kValHeads; ++h) {
          const uint32_t dstHead = (h % kHeadsPerKey) * kKeyHeads + (h / kHeadsPerKey);
          std::memcpy(tiled.data() + rowBase + uint64_t{dstHead} * kHeadDim,
                      aData.data() + rowBase + uint64_t{h} * kHeadDim, kHeadDim * sizeof(float));
        }
      }
      aData = std::move(tiled);
    }
  }
  std::vector<float> bData = file.readFloat32(keyB);

  const float scale = (alpha > 0.0F && rank > 0) ? (alpha / static_cast<float>(rank)) : 1.0F;
  std::vector<float> rankScale(rank, scale);

  if (pIdx && remIdx) {
    const std::string keyP = prefix + ".pass_delta";
    const std::string keyR = prefix + ".rem_delta";
    if (file.has(keyP) && file.has(keyR)) {
      const SafetensorsEntry &entP = file.require(keyP);
      const SafetensorsEntry &entR = file.require(keyR);
      if (entP.shape.size() == 2 && entR.shape.size() == 2 && entP.shape[1] == rank && entR.shape[1] == rank) {
        const std::vector<float> pd = file.readFloat32(keyP);
        const std::vector<float> rd = file.readFloat32(keyR);
        const uint32_t pi = clampSlot(*pIdx, static_cast<uint32_t>(entP.shape[0]));
        const uint32_t ri = clampSlot(*remIdx, static_cast<uint32_t>(entR.shape[0]));
        for (uint32_t r = 0; r < rank; ++r) {
          rankScale[r] *= (1.0F + pd[uint64_t{pi} * rank + r] + rd[uint64_t{ri} * rank + r]);
        }
      }
    }
  }

  // Fold scale * (1 + pass_delta[pi] + rem_delta[ri]) into B [outDims, rank].
  for (uint32_t o = 0; o < outDims; ++o) {
    for (uint32_t r = 0; r < rank; ++r) {
      bData[uint64_t{o} * rank + r] *= rankScale[r];
    }
  }

  ops::LoopedLoraPair pair;
  pair.rank = rank;
  pair.a = uploadBf16Rows(backend, aData, rank, inDims, "looped-lora-a");
  pair.bEff = uploadBf16Rows(backend, bData, outDims, rank, "looped-lora-b");
  return pair;
}

LoopedQwen3_8LayerLora loadLayerLora(metal::MetalBackend &backend, const SingleSafetensorsFile &file,
                                     const std::string &prefix, bool fullAttention, float alpha,
                                     std::optional<uint32_t> pIdx, std::optional<uint32_t> remIdx, uint32_t &maxRank,
                                     bool gdnTiledOutput) {
  LoopedQwen3_8LayerLora layer;
  if (fullAttention) {
    layer.attnQ = loadLoraPair(backend, file, prefix + ".self_attn.q_proj", alpha, pIdx, remIdx, maxRank);
    layer.attnK = loadLoraPair(backend, file, prefix + ".self_attn.k_proj", alpha, pIdx, remIdx, maxRank);
    layer.attnV = loadLoraPair(backend, file, prefix + ".self_attn.v_proj", alpha, pIdx, remIdx, maxRank);
    layer.attnO = loadLoraPair(backend, file, prefix + ".self_attn.o_proj", alpha, pIdx, remIdx, maxRank);
  } else {
    layer.gdnQkv = loadLoraPair(backend, file, prefix + ".linear_attn.in_proj_qkv", alpha, pIdx, remIdx, maxRank);
    layer.gdnB = loadLoraPair(backend, file, prefix + ".linear_attn.in_proj_b", alpha, pIdx, remIdx, maxRank);
    layer.gdnA = loadLoraPair(backend, file, prefix + ".linear_attn.in_proj_a", alpha, pIdx, remIdx, maxRank);
    layer.gdnOut =
        loadLoraPair(backend, file, prefix + ".linear_attn.out_proj", alpha, pIdx, remIdx, maxRank, gdnTiledOutput);
  }
  layer.mlpUp = loadLoraPair(backend, file, prefix + ".mlp.up_proj", alpha, pIdx, remIdx, maxRank);
  layer.mlpDown = loadLoraPair(backend, file, prefix + ".mlp.down_proj", alpha, pIdx, remIdx, maxRank);
  return layer;
}

} // namespace

SingleSafetensorsFile::SingleSafetensorsFile(const std::filesystem::path &path) : path_(path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("could not open safetensors file: " + path.string());
  const uint64_t headerLen = readLittleEndianU64(in);
  if (headerLen == 0 || headerLen > (64ull << 20))
    throw std::runtime_error("invalid safetensors header size in " + path.string());
  std::string header(headerLen, '\0');
  if (!in.read(header.data(), static_cast<std::streamsize>(headerLen)))
    throw std::runtime_error("truncated safetensors header in " + path.string());
  dataBaseOffset_ = 8 + headerLen;
  entries_ = HeaderParser(header).parseRoot();
}

bool SingleSafetensorsFile::has(std::string_view name) const noexcept {
  return entries_.find(std::string(name)) != entries_.end();
}

const SafetensorsEntry &SingleSafetensorsFile::require(std::string_view name) const {
  const auto it = entries_.find(std::string(name));
  if (it == entries_.end())
    throw std::runtime_error("missing tensor '" + std::string(name) + "' in " + path_.string());
  return it->second;
}

std::vector<float> SingleSafetensorsFile::readFloat32(std::string_view name) const {
  const SafetensorsEntry &e = require(name);
  std::ifstream in(path_, std::ios::binary);
  if (!in) throw std::runtime_error("could not reopen safetensors file: " + path_.string());
  in.seekg(static_cast<std::streamoff>(dataBaseOffset_ + e.dataOffset), std::ios::beg);
  std::vector<uint8_t> raw(e.dataBytes);
  if (!in.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(e.dataBytes)))
    throw std::runtime_error("truncated tensor '" + std::string(name) + "'");

  if (e.dtype == "F32") {
    const size_t count = e.dataBytes / 4;
    std::vector<float> out(count);
    std::memcpy(out.data(), raw.data(), count * 4);
    return out;
  }
  if (e.dtype == "BF16") {
    const size_t count = e.dataBytes / 2;
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) {
      uint16_t bits = 0;
      std::memcpy(&bits, raw.data() + i * 2, 2);
      out[i] = looped_ref::bf16ToFloat(bits);
    }
    return out;
  }
  if (e.dtype == "F16") {
    const size_t count = e.dataBytes / 2;
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) {
      uint16_t bits = 0;
      std::memcpy(&bits, raw.data() + i * 2, 2);
      out[i] = fp16ToFloat(bits);
    }
    return out;
  }
  throw std::runtime_error("unsupported safetensors dtype '" + e.dtype + "' for '" + std::string(name) + "'");
}

LoopedQwen3_8AdapterWeights loadLoopedQwen3_8Adapter(metal::MetalBackend &backend,
                                                     const std::filesystem::path &adapterPath,
                                                     const LoopedQwen3_8Config &config, uint32_t hiddenSize,
                                                     bool gdnTiledOutput) {
  const LoopedQwen3_8Schedule schedule(config);
  if (!schedule.valid()) throw std::invalid_argument("invalid LoopedQwen3_8Config");

  LoopedQwen3_8AdapterWeights result;
  result.config = config;
  if (config.numPasses <= 1) return result;

  const uint64_t baseline = backend.memoryStats().allocatedBytes;
  const SingleSafetensorsFile file(adapterPath);
  const uint32_t nExtra = schedule.extraPasses();
  const uint32_t nCore = schedule.coreLayers();

  // 1. WorkspaceEntry
  const SafetensorsEntry &eaEnt = file.require("workspace_entry.entry_a");
  if (eaEnt.shape.size() != 2 || eaEnt.shape[1] != uint64_t{hiddenSize} * 2)
    throw std::invalid_argument("workspace_entry.entry_a shape mismatch");
  const uint32_t entryRank = static_cast<uint32_t>(eaEnt.shape[0]);
  result.maxMixerRank = std::max(result.maxMixerRank, entryRank);

  result.workspaceEntry.rank = entryRank;
  result.workspaceEntry.normS =
      uploadF32(backend, file.readFloat32("workspace_entry.norm_s.weight"), "looped-ws-norm-s");
  result.workspaceEntry.normA =
      uploadF32(backend, file.readFloat32("workspace_entry.norm_a.weight"), "looped-ws-norm-a");
  result.workspaceEntry.entryA =
      uploadBf16Rows(backend, file.readFloat32("workspace_entry.entry_a"), entryRank, hiddenSize * 2, "looped-ws-a");
  result.workspaceEntry.entryB =
      uploadBf16Rows(backend, file.readFloat32("workspace_entry.entry_b"), hiddenSize, entryRank, "looped-ws-b");

  const std::vector<float> gsb = file.readFloat32("workspace_entry.g_state_base");
  const std::vector<float> gsp = file.readFloat32("workspace_entry.g_state_pass");
  const std::vector<float> gsr = file.readFloat32("workspace_entry.g_state_rem");
  const std::vector<float> gmb = file.readFloat32("workspace_entry.g_mix_base");
  const std::vector<float> gmp = file.readFloat32("workspace_entry.g_mix_pass");
  const std::vector<float> gmr = file.readFloat32("workspace_entry.g_mix_rem");
  const uint32_t wsSlots = static_cast<uint32_t>(file.require("workspace_entry.g_state_pass").shape[0]);

  result.workspacePasses.resize(nExtra);
  for (uint32_t pIdx = 0; pIdx < nExtra; ++pIdx) {
    const uint32_t remIdx = nExtra - 1 - pIdx;
    const uint32_t pi = clampSlot(pIdx, wsSlots);
    const uint32_t ri = clampSlot(remIdx, wsSlots);
    std::vector<float> gsEff(hiddenSize), gmEff(hiddenSize);
    for (uint32_t c = 0; c < hiddenSize; ++c) {
      gsEff[c] = std::tanh(gsb[c] + gsp[uint64_t{pi} * hiddenSize + c] + gsr[uint64_t{ri} * hiddenSize + c]);
      gmEff[c] = gmb[c] + gmp[uint64_t{pi} * hiddenSize + c] + gmr[uint64_t{ri} * hiddenSize + c];
    }
    result.workspacePasses[pIdx].gsEff = uploadF32(backend, gsEff, "looped-ws-gs");
    result.workspacePasses[pIdx].gmEff = uploadF32(backend, gmEff, "looped-ws-gm");
  }

  // 2. Core CrossPassMixers & Pass-Gated LoRAs
  result.mixers.resize(nCore);
  result.mixerGates.assign(nExtra, std::vector<ops::LoopedCrossPassGates>(nCore));
  result.coreLoras.assign(nExtra, std::vector<LoopedQwen3_8LayerLora>(nCore));

  for (uint32_t j = 0; j < nCore; ++j) {
    const std::string mPfx = "core_steps." + std::to_string(j) + ".mixer";
    const SafetensorsEntry &maEnt = file.require(mPfx + ".mix_a");
    const uint32_t mixRank = static_cast<uint32_t>(maEnt.shape[0]);
    result.maxMixerRank = std::max(result.maxMixerRank, mixRank);

    result.mixers[j].rank = mixRank;
    result.mixers[j].norm = {uploadF32(backend, file.readFloat32(mPfx + ".norm.weight"), "looped-mix-norm"), true};
    result.mixers[j].mixA =
        uploadBf16Rows(backend, file.readFloat32(mPfx + ".mix_a"), mixRank, hiddenSize, "looped-mix-a");
    result.mixers[j].mixB =
        uploadBf16Rows(backend, file.readFloat32(mPfx + ".mix_b"), hiddenSize, mixRank, "looped-mix-b");

    const std::vector<float> dkb = file.readFloat32(mPfx + ".delta_kappa");
    const std::vector<float> dkp = file.readFloat32(mPfx + ".dkappa_pass");
    const std::vector<float> dkr = file.readFloat32(mPfx + ".dkappa_rem");
    const std::vector<float> gmbJ = file.readFloat32(mPfx + ".gamma");
    const std::vector<float> gmpJ = file.readFloat32(mPfx + ".gamma_pass");
    const std::vector<float> gmrJ = file.readFloat32(mPfx + ".gamma_rem");
    const uint32_t mixSlots = static_cast<uint32_t>(file.require(mPfx + ".gamma_pass").shape[0]);

    const bool fullAttn = (config.coreStart + j + 1) % LoopedQwen3_8Schedule::kFullAttentionPeriod == 0;
    const std::string lPfx = "core_steps." + std::to_string(j) + ".layer";

    for (uint32_t pIdx = 0; pIdx < nExtra; ++pIdx) {
      const uint32_t remIdx = nExtra - 1 - pIdx;
      const uint32_t pi = clampSlot(pIdx, mixSlots);
      const uint32_t ri = clampSlot(remIdx, mixSlots);
      std::vector<float> onePlusDk(hiddenSize), gEff(hiddenSize);
      for (uint32_t c = 0; c < hiddenSize; ++c) {
        onePlusDk[c] = 1.0F + dkb[c] + dkp[uint64_t{pi} * hiddenSize + c] + dkr[uint64_t{ri} * hiddenSize + c];
        gEff[c] = gmbJ[c] + gmpJ[uint64_t{pi} * hiddenSize + c] + gmrJ[uint64_t{ri} * hiddenSize + c];
      }
      result.mixerGates[pIdx][j].onePlusDk = uploadF32(backend, onePlusDk, "looped-mix-dk");
      result.mixerGates[pIdx][j].gEff = uploadF32(backend, gEff, "looped-mix-g");
      result.coreLoras[pIdx][j] = loadLayerLora(backend, file, lPfx, fullAttn, config.loraAlpha, pIdx, remIdx,
                                                result.maxLoraRank, gdnTiledOutput);
    }
  }

  // 3. Coda LoRAs
  const uint32_t nCoda = LoopedQwen3_8Schedule::kWeightLayers - config.coreEnd;
  const uint32_t nCodaLora = std::min(config.codaLoraLayers, nCoda);
  result.codaLoras.resize(nCodaLora);
  for (uint32_t k = 0; k < nCodaLora; ++k) {
    const bool fullAttn = (config.coreEnd + k + 1) % LoopedQwen3_8Schedule::kFullAttentionPeriod == 0;
    result.codaLoras[k] = loadLayerLora(backend, file, "coda." + std::to_string(k), fullAttn, config.loraAlpha,
                                        std::nullopt, std::nullopt, result.maxLoraRank, gdnTiledOutput);
  }

  result.allocatedBytes = metal::allocationDelta(baseline, backend.memoryStats().allocatedBytes);
  return result;
}

namespace looped_ref {

uint16_t floatToBf16(float v) noexcept {
  uint32_t bits = std::bit_cast<uint32_t>(v);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((bits >> 16) | 0x0040u);
  const uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7fffu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

float bf16ToFloat(uint16_t bits) noexcept {
  return std::bit_cast<float>(uint32_t{bits} << 16);
}

void workspaceEntry(std::span<const float> anchor, std::span<const float> sPrev, std::span<const float> normS,
                    std::span<const float> normA, std::span<const float> entryA, std::span<const float> entryB,
                    std::span<const float> gsEff, std::span<const float> gmEff, uint32_t rank,
                    std::span<float> out) {
  const size_t H = anchor.size();
  double sumA2 = 0.0, sumS2 = 0.0;
  for (size_t c = 0; c < H; ++c) {
    sumA2 += double(anchor[c]) * anchor[c];
    sumS2 += double(sPrev[c]) * sPrev[c];
  }
  const float invA = 1.0F / std::sqrt(static_cast<float>(sumA2 / H) + 1e-5F);
  const float invS = 1.0F / std::sqrt(static_cast<float>(sumS2 / H) + 1e-5F);
  const float refRms = std::sqrt(static_cast<float>(sumA2 / H) + 1e-6F);

  std::vector<float> ns(H), na(H);
  double sumNs2 = 0.0;
  for (size_t c = 0; c < H; ++c) {
    ns[c] = sPrev[c] * invS * normS[c];
    na[c] = anchor[c] * invA * normA[c];
    sumNs2 += double(ns[c]) * ns[c];
  }
  const float scale = refRms / std::sqrt(static_cast<float>(sumNs2 / H) + 1e-6F);

  std::vector<float> low(rank, 0.0F);
  for (uint32_t r = 0; r < rank; ++r) {
    double acc = 0.0;
    for (size_t c = 0; c < H; ++c) {
      acc += double(ns[c]) * entryA[uint64_t{r} * (2 * H) + c];
      acc += double(na[c]) * entryA[uint64_t{r} * (2 * H) + H + c];
    }
    low[r] = static_cast<float>(acc);
  }
  for (size_t c = 0; c < H; ++c) {
    double delta = 0.0;
    for (uint32_t r = 0; r < rank; ++r) delta += double(low[r]) * entryB[uint64_t{c} * rank + r];
    const float sHat = ns[c] * scale;
    out[c] = anchor[c] + gsEff[c] * (sHat - anchor[c]) + gmEff[c] * static_cast<float>(delta);
  }
}

void crossPassMixer(std::span<const float> x, std::span<const float> mPrev, std::span<const float> norm,
                    std::span<const float> mixA, std::span<const float> mixB, std::span<const float> onePlusDk,
                    std::span<const float> gEff, uint32_t rank, std::span<float> out) {
  const size_t H = x.size();
  double sum2 = 0.0;
  for (size_t c = 0; c < H; ++c) sum2 += double(mPrev[c]) * mPrev[c];
  const float inv = 1.0F / std::sqrt(static_cast<float>(sum2 / H) + 1e-5F);
  std::vector<float> u(H);
  for (size_t c = 0; c < H; ++c) u[c] = mPrev[c] * inv * norm[c];

  std::vector<float> low(rank, 0.0F);
  for (uint32_t r = 0; r < rank; ++r) {
    double acc = 0.0;
    for (size_t c = 0; c < H; ++c) acc += double(u[c]) * mixA[uint64_t{r} * H + c];
    low[r] = static_cast<float>(acc);
  }
  for (size_t c = 0; c < H; ++c) {
    double delta = 0.0;
    for (uint32_t r = 0; r < rank; ++r) delta += double(low[r]) * mixB[uint64_t{c} * rank + r];
    out[c] = x[c] * onePlusDk[c] + gEff[c] * static_cast<float>(delta);
  }
}

void loopCdHidden(std::span<const float> mFinal, std::span<const float> mRef, float omega, bool rmsMatch,
                  std::span<float> out) {
  const size_t H = mFinal.size();
  double sumF2 = 0.0, sumCd2 = 0.0;
  for (size_t c = 0; c < H; ++c) {
    const float cd = mFinal[c] + omega * (mFinal[c] - mRef[c]);
    out[c] = cd;
    if (rmsMatch) {
      sumF2 += double(mFinal[c]) * mFinal[c];
      sumCd2 += double(cd) * cd;
    }
  }
  if (rmsMatch) {
    const float scale = std::sqrt(static_cast<float>(sumF2 / H) + 1e-6F) /
                        std::sqrt(static_cast<float>(sumCd2 / H) + 1e-6F);
    for (size_t c = 0; c < H; ++c) out[c] *= scale;
  }
}

} // namespace looped_ref
} // namespace splash::model
