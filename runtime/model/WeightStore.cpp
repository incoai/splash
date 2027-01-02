#include "WeightStore.hpp"

#include "Checked.hpp"
#include "metal/abi/Gguf.h"
#include "model/Exl3Image.hpp"
#include "model/GgufFile.hpp"
#include "model/GgufImage.hpp"
#include "model/GgufImageLayout.hpp"
#include "ops/Trellis.hpp"

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <cstring>
#include <sstream>
#include <tuple>
#include <utility>

namespace splash::model {

namespace {

constexpr uint64_t kHeaderBytes = std::tuple_size_v<decltype(weightFileHeader({}, 0, 0))>;

uint64_t sectionStart(uint64_t offset) {
    static_cast<void>(
        checkedAdd<WeightStoreError>(offset, kWeightFileAlignment - 1, "weight image section offset"));
    return alignWeightOffset(offset);
}

} // namespace

struct WeightFile::Impl {
    metal::MetalBackend *backend = nullptr;
    metal::MetalBuffer base;
    std::shared_ptr<const std::vector<gguf::Fill>> planned;
    WeightFileRecord record;
    uint64_t offset = kHeaderBytes;

    // The image's bytes from its memory or, while it holds none, from its plan; null where neither holds them.
    [[nodiscard]] const uint8_t *parsed(uint64_t at, uint64_t bytes) const {
        if (const auto *contents = static_cast<const uint8_t *>(base.contents())) return contents + at;
        if (planned)
            for (const gguf::Fill &fill : *planned)
                if (fill.offset == at && fill.bytes.size() == bytes) return fill.bytes.data();
        return nullptr;
    }
};

namespace {
void checkWeightHeader(const uint8_t *header, uint64_t bytes, std::string_view expectedMagic,
                       uint32_t expectedLayer, uint32_t expectedType,
                       const std::string &what) {
    const auto expected = weightFileHeader(expectedMagic, expectedLayer, expectedType);
    if (bytes < expected.size() || bytes % kWeightFileAlignment) {
        throw WeightStoreError("weight image size is not 16 KiB-aligned: " + what);
    }
    if (std::memcmp(header, expected.data(), expected.size()) != 0) {
        throw WeightStoreError("weight image header mismatch: " + what);
    }
}
} // namespace

WeightFile::WeightFile(metal::MetalBackend &backend, metal::MetalBuffer image,
                       std::string relativePath, std::string_view expectedMagic,
                       uint32_t expectedLayer, uint32_t expectedType,
                       uint64_t declaredBytes, std::string contentIdentity,
                       std::shared_ptr<const std::vector<gguf::Fill>> planned, std::string formats)
    : impl_(std::make_unique<Impl>()) {
    impl_->base = std::move(image);
    impl_->planned = std::move(planned);
    const uint8_t *header = impl_->parsed(0, kHeaderBytes);
    if (!header) throw WeightStoreError("weight image is not host visible: " + relativePath);
    checkWeightHeader(header, impl_->base.sizeBytes(), expectedMagic, expectedLayer, expectedType, relativePath);
    impl_->backend = &backend;
    impl_->record = {std::move(relativePath), std::string(expectedMagic), expectedLayer, expectedType,
                     declaredBytes, std::move(contentIdentity), std::move(formats)};
}

WeightFile::WeightFile(WeightFile &&) noexcept = default;
WeightFile &WeightFile::operator=(WeightFile &&) noexcept = default;

WeightFile::~WeightFile() = default;

metal::MetalBuffer WeightFile::section(uint64_t bytes,
                                       std::string_view label) {
    if (!bytes) throw WeightStoreError("weight image section must not be empty");
    uint64_t start = sectionStart(impl_->offset);
    uint64_t end = checkedAdd<WeightStoreError>(start, bytes, "weight image section end");
    if (start % kWeightFileAlignment || end > impl_->base.sizeBytes()) {
        throw WeightStoreError("weight image " + impl_->record.relativePath +
                               " is truncated at section " + std::string(label));
    }
    impl_->offset = end;
    return impl_->backend->view(impl_->base, start, bytes);
}

metal::MetalBuffer WeightFile::view(const metal::MetalBuffer &section, uint64_t offset, uint64_t bytes) const {
    return impl_->backend->view(section, offset, bytes);
}

std::span<const uint8_t> WeightFile::read(uint64_t bytes, std::string_view label) {
    const uint64_t start = sectionStart(impl_->offset);
    static_cast<void>(section(bytes, label));
    const uint8_t *parsed = impl_->parsed(start, bytes);
    if (!parsed) throw WeightStoreError("weight image section is not host visible: " + std::string(label));
    return {parsed, bytes};
}

const WeightFileRecord &WeightFile::finish() {
    uint64_t consumed = sectionStart(impl_->offset);
    if (consumed != impl_->base.sizeBytes()) {
        throw WeightStoreError(
            "weight image has unconsumed or missing bytes: " +
            impl_->record.relativePath);
    }
    return impl_->record;
}

ops::NormWeights readNorm(WeightFile &file, uint32_t width, bool float32,
                          std::string_view label, double epsilon) {
    ops::NormWeights norm{{}, float32, epsilon};
    norm.buffer = file.section(norm.bytes(width), label);
    return norm;
}

namespace {
GgufTensorDescriptor readGgufDescriptor(WeightFile &file, std::string_view label) {
    const std::span<const uint8_t> bytes = file.read(GgufTensorDescriptor::kBytes, std::string(label) + "-desc");
    const GgufTensorDescriptor d =
        GgufTensorDescriptor::decode(bytes.first<GgufTensorDescriptor::kBytes>());
    if (!d.outputSize || !d.inputSize) throw WeightStoreError("GGUF tensor is empty: " + std::string(label));
    return d;
}

// A tensor's rows as stored; their descriptor names no planes or meta units (model/GgufImageLayout.hpp).
metal::MetalBuffer readRows(WeightFile &file, const GgufTensorDescriptor &d, uint64_t rowBytes,
                            std::string_view label) {
    if (!rowBytes || d.p0 || d.p1 || d.metaBytes || d.metaGroups || d.plane1Bytes || d.metaTotalBytes ||
        d.plane0Bytes != uint64_t{d.outputSize} * rowBytes)
        throw WeightStoreError("GGUF rows are inconsistent: " + std::string(label));
    return file.section(d.plane0Bytes, std::string(label) + "-rows");
}

// F32 or BF16 values, or the native blocks of a quantized type.
ops::QuantizedSegment readFloatRows(WeightFile &file, const GgufTensorDescriptor &d, std::string_view label) {
    const uint32_t format = d.type == ggml::kF32 ? ops::QuantizedSegment::kFloat32 : gguf_format_of(d.type);
    const uint64_t rowBytes = ops::QuantizedSegment::rowBytes(format, d.inputSize);
    if (!rowBytes)
        throw WeightStoreError("GGUF tensor type " + std::to_string(d.type) + " has no float rows of " +
                               std::to_string(d.inputSize) + " values: " + std::string(label));
    return ops::QuantizedSegment::rows(format, d.outputSize, d.inputSize, readRows(file, d, rowBytes, label));
}

ops::QuantizedSegment readTrellis(WeightFile &file, const GgufTensorDescriptor &d, uint32_t experts,
                                  std::string_view label) {
    const auto expected = oqhDescriptor(d.p0, d.outputSize, d.inputSize, experts, d.metaBytes, d.metaGroups);
    if (!expected || expected->encode() != d.encode())
        throw WeightStoreError("inconsistent oQh descriptor: " + std::string(label));
    auto words = file.section(d.plane0Bytes, std::string(label) + "-words");
    auto signs = file.section(d.plane1Bytes, std::string(label) + "-signs");
    auto scales = file.section(d.metaTotalBytes, std::string(label) + "-scales");
    return ops::QuantizedSegment::trellis(d.p0, d.metaBytes, d.metaGroups, d.outputSize, d.inputSize,
                                          std::move(words), std::move(signs), std::move(scales));
}

ops::QuantizedSegment readExl3(WeightFile &file, const GgufTensorDescriptor &d, uint32_t experts,
                               std::string_view label) {
    const auto expected = exl3Descriptor(d.metaBytes, d.p0, d.outputSize, d.inputSize, experts);
    if (!expected || expected->encode() != d.encode())
        throw WeightStoreError("inconsistent EXL3 descriptor: " + std::string(label));
    auto trellis = file.section(d.plane0Bytes, std::string(label) + "-trellis");
    auto suh = file.section(d.plane1Bytes, std::string(label) + "-suh");
    auto svh = file.section(d.metaTotalBytes, std::string(label) + "-svh");
    ops::QuantizedSegment seg{std::move(trellis), std::move(suh), std::move(svh), d.outputSize, d.inputSize, 0,
                              GGUF_FMT_COUNT, ops::QuantizedSegment::Layout::Exl3, d.p0, EXL3_HAD_DIM, EXL3_HAD_DIM,
                              d.metaBytes};
    ops::requireExl3(seg, experts, label);
    return seg;
}

ops::Projection projectionOf(ops::QuantizedSegment segment, uint32_t outputSize, uint32_t inputSize,
                             std::string_view label) {
    if (segment.outputSize != outputSize || segment.inputSize != inputSize)
        throw WeightStoreError("GGUF tensor does not match the layout: " + std::string(label));
    return {outputSize, inputSize, ops::BlockWeights{{std::move(segment)}}};
}
} // namespace

ops::QuantizedSegment readQuantizedSegment(WeightFile &file, std::string_view label, uint32_t experts) {
    const GgufTensorDescriptor d = readGgufDescriptor(file, label);
    if (d.type == kOqhImageType) return readTrellis(file, d, experts, label);
    if (d.type == kExl3ImageType) return readExl3(file, d, experts, label);
    // BF16 values as stored have no meta units; a repacked BF16 tensor has planes.
    if (d.type == ggml::kF32 || (d.type == ggml::kBF16 && !d.metaGroups)) return readFloatRows(file, d, label);
    const uint32_t format = gguf_format_of(d.type);
    if (format == GGUF_FMT_COUNT)
        throw WeightStoreError("unsupported GGUF tensor type " + std::to_string(d.type));
    const bool uniform = format == GGUF_FMT_Q4K && d.metaBytes == QUANT_UNIFORM_META_BYTES;
    const QuantFormat layout = quant_planes(uniform ? GGUF_FMT_Q4K_UNIFORM : format);
    if (d.outputSize % QUANT_TILE_ROWS || d.inputSize % ggufColumnUnit(layout))
        throw WeightStoreError("GGUF tensor shape is not tile aligned: " + std::string(label));
    const GgufPlaneBytes planes = ggufPlaneBytes(layout, d.outputSize, d.inputSize);
    if (d.p0 != layout.plane0_bytes || d.p1 != layout.plane1_bytes ||
        d.metaBytes != layout.meta_bytes || d.metaGroups != layout.meta_groups ||
        d.plane0Bytes != planes.plane0 || d.plane1Bytes != planes.plane1 || d.metaTotalBytes != planes.meta)
        throw WeightStoreError("GGUF section sizes are inconsistent: " + std::string(label));
    metal::MetalBuffer plane0 = file.section(d.plane0Bytes, std::string(label) + "-plane0");
    metal::MetalBuffer plane1 =
        d.plane1Bytes ? file.section(d.plane1Bytes, std::string(label) + "-plane1") : metal::MetalBuffer{};
    metal::MetalBuffer meta = file.section(d.metaTotalBytes, std::string(label) + "-meta");
    auto result = ops::QuantizedSegment::planes(format, d.outputSize, d.inputSize, std::move(plane0),
                                                std::move(plane1), std::move(meta));
    if (uniform) result.codes = ops::QuantizedSegment::Codes::Uniform;
    return result;
}

ops::QuantizedSegment readFloatSegment(WeightFile &file, std::string_view label) {
    const GgufTensorDescriptor d = readGgufDescriptor(file, label);
    if (d.type == kOqhImageType) return readTrellis(file, d, 1, label);
    if (d.type == kExl3ImageType) return readExl3(file, d, 1, label);
    return readFloatRows(file, d, label);
}

ops::Projection readBlockProjection(WeightFile &file, uint32_t outputSize, uint32_t inputSize,
                                    std::string_view label) {
    return projectionOf(readQuantizedSegment(file, label), outputSize, inputSize, label);
}

ops::Projection readFloatProjection(WeightFile &file, uint32_t outputSize, uint32_t inputSize,
                                    std::string_view label) {
    ops::Projection projection = projectionOf(readFloatSegment(file, label), outputSize, inputSize, label);
    projection.destination = ops::FloatOutput::Float32;
    return projection;
}

ops::Projection readHead(WeightFile &file, uint32_t vocabulary, uint32_t inputSize) {
    ops::QuantizedSegment segment = readQuantizedSegment(file, "logits");
    if (segment.outputSize != vocabulary || segment.inputSize != inputSize)
        throw WeightStoreError("the head does not match the layout");
    if (file.splitHead) {
        const uint64_t groups = uint64_t{vocabulary} * inputSize / 32, leading = groups * QUANT_LEADING_BYTES;
        const metal::MetalBuffer planes = segment.plane0;
        segment.codes = ops::QuantizedSegment::Codes::Split;
        segment.plane0 = file.view(planes, 0, leading);
        segment.plane1 = file.view(planes, leading, groups * QUANT_TRAILING_BYTES);
        segment.norms = file.section(uint64_t{vocabulary} * sizeof(float), "logits-norms");
    }
    ops::Projection head{vocabulary, inputSize, ops::BlockWeights{{std::move(segment)}}};
    // bf16 logits would round near-ties together: their spacing is 0.125 at logits of 16 to 32.
    head.destination = ops::FloatOutput::Float32;
    return head;
}

ops::EmbeddingWeights readBlockEmbedding(WeightFile &file, uint32_t outputSize, uint32_t inputSize,
                                         std::string_view label) {
    const GgufTensorDescriptor d = readGgufDescriptor(file, label);
    if (d.outputSize != outputSize || d.inputSize != inputSize)
        throw WeightStoreError("GGUF embedding does not match the layout: " + std::string(label));
    if (d.type == kExl3EmbedImageType) {
        const auto expected = exl3EmbedDescriptor(outputSize, inputSize, d.p0, d.p1);
        if (!expected || expected->encode() != d.encode())
            throw WeightStoreError("inconsistent EXL3 embedding descriptor: " + std::string(label));
        auto rows = file.section(d.plane0Bytes, std::string(label) + "-trellis");
        auto signs = file.section(d.metaTotalBytes, std::string(label) + "-signs");
        return {outputSize, inputSize, ops::StoredRows::exl3(std::move(rows), std::move(signs), d.p0, d.p1)};
    }
    const uint32_t format = gguf_format_of(d.type);
    const uint64_t rowBytes = quant_stored_row_bytes(format, d.inputSize);
    if (!rowBytes)
        throw WeightStoreError("GGUF embedding rows are not whole blocks of a GGUF format: " + std::string(label));
    return {outputSize, inputSize, ops::StoredRows(readRows(file, d, rowBytes, label), format)};
}

std::string weightManifestFingerprint(
    std::span<const WeightFileRecord> records) {
    std::vector<WeightFileRecord> sorted(records.begin(), records.end());
    std::sort(sorted.begin(), sorted.end(),
              [](const WeightFileRecord &left,
                 const WeightFileRecord &right) {
                  return left.relativePath < right.relativePath;
              });
    std::ostringstream canonical;
    // v2 names each image's loaded formats, so builds that load a source in other formats share no persistent cache.
    canonical << "splash-packed-manifest-v2\n";
    for (const WeightFileRecord &record : sorted) {
        canonical << record.relativePath << '\t' << record.declaredBytes
                  << '\t' << record.magic << '\t' << record.layer << '\t'
                  << record.type << '\t' << record.contentIdentity << '\t'
                  << weightDigest(record.formats) << '\n';
    }
    return weightDigest(canonical.str());
}

std::string weightDigest(std::span<const uint8_t> bytes) {
    CC_SHA256_CTX context;
    CC_SHA256_Init(&context);
    // CommonCrypto takes 32-bit lengths.
    constexpr size_t kPieceBytes = size_t(1) << 30;
    for (size_t at = 0; at < bytes.size(); at += kPieceBytes)
        CC_SHA256_Update(&context, bytes.data() + at,
                         static_cast<CC_LONG>(std::min(kPieceBytes, bytes.size() - at)));
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &context);
    return digestHex(digest);
}

std::string weightDigest(std::string_view text) {
    return weightDigest({reinterpret_cast<const uint8_t *>(text.data()), text.size()});
}

} // namespace splash::model
