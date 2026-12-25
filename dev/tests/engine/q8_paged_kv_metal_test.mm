#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "Q8PageFormatReference.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace splash::kv;

namespace {

id<MTLBuffer> buffer(id<MTLDevice> device, uint64_t bytes) {
    id<MTLBuffer> result = [device
        newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!result) throw std::runtime_error("Metal buffer allocation failed");
    return result;
}

id<MTLComputePipelineState> pipeline(id<MTLDevice> device,
                                     id<MTLLibrary> library,
                                     const char *name) {
    NSString *functionName = [NSString stringWithUTF8String:name];
    id<MTLFunction> function = [library newFunctionWithName:functionName];
    if (!function) throw std::runtime_error(std::string("missing kernel: ") + name);
    NSError *error = nil;
    id<MTLComputePipelineState> result =
        [device newComputePipelineStateWithFunction:function error:&error];
    if (!result) {
        throw std::runtime_error(error.localizedDescription.UTF8String);
    }
    return result;
}

void finish(id<MTLCommandBuffer> command) {
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
        std::string message = "Metal command failed";
        if (command.error) {
            message += ": ";
            message += command.error.localizedDescription.UTF8String;
        }
        throw std::runtime_error(message);
    }
}

void requireEqual(const void *left, const void *right, uint64_t bytes,
                  const char *name) {
    const auto *observed = static_cast<const uint8_t *>(left);
    const auto *expected = static_cast<const uint8_t *>(right);
    for (uint64_t index = 0; index < bytes; ++index) {
        if (observed[index] != expected[index]) {
            throw std::runtime_error(
                std::string(name) + " differs from CPU reference at byte " +
                std::to_string(index) + " (Metal=" +
                std::to_string(observed[index]) + ", CPU=" +
                std::to_string(expected[index]) + ", Metal-u16=" +
                std::to_string(static_cast<const uint16_t *>(left)[index / 2]) +
                ", CPU-u16=" +
                std::to_string(static_cast<const uint16_t *>(right)[index / 2]) +
                ")");
        }
    }
}

void requireFloatClose(const float *left, const float *right, uint64_t count,
                       const char *name) {
    for (uint64_t index = 0; index < count; ++index) {
        float tolerance = std::max(1.0e-8f, std::abs(right[index]) * 2.0e-6f);
        if (!std::isfinite(left[index]) ||
            std::abs(left[index] - right[index]) > tolerance) {
            throw std::runtime_error(
                std::string(name) + " differs from CPU reference at " +
                std::to_string(index));
        }
    }
}

void dispatchRows(id<MTLCommandQueue> queue, id<MTLComputePipelineState> state,
                  std::array<id<MTLBuffer>, 3> buffers, uint32_t tokens) {
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:state];
    for (uint32_t index = 0; index < buffers.size(); ++index)
        [encoder setBuffer:buffers[index] offset:0 atIndex:index];
    [encoder dispatchThreadgroups:MTLSizeMake(tokens, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [encoder endEncoding];
    finish(command);
}

// A shared key-value latent row (kv_latent.h) per format of one width, a
// 576-wide key's 512 latent values and 64 RoPE values, a page of tokens
// whose four scale groups take magnitudes from 0.03 to 17 in a token's own
// order. INT8 rows are the CPU encoder's bytes (codes, RoPE part, scales); a
// reader gives back each value as its levels times its scale, exactly the
// CPU's for INT8 and within the format's rounding of the latent for the
// rotated ones, rotated back; the RoPE part as stored.
void testLatentRows(id<MTLDevice> device, id<MTLLibrary> library,
                    id<MTLCommandQueue> queue) {
    constexpr uint32_t latentWidth = 512, rope = SPLASH_KV_LATENT_ROPE;
    constexpr uint32_t group = SPLASH_KV_LATENT_GROUP;
    constexpr uint32_t tokens = kPageTokens;
    constexpr std::array<float, 4> magnitudes{0.03f, 0.4f, 2.5f, 17.0f};
    std::vector<float> latent(uint64_t{tokens} * latentWidth);
    std::vector<BFloat16Bits> ropeBits(uint64_t{tokens} * rope);
    for (uint32_t token = 0; token < tokens; ++token) {
        for (uint32_t d = 0; d < latentWidth; ++d) {
            const float unit = float(int((token * 131 + d * 37) % 255) - 127) / 127.0f;
            latent[uint64_t{token} * latentWidth + d] =
                unit * magnitudes[(d / group + token) % magnitudes.size()];
        }
        for (uint32_t i = 0; i < rope; ++i)
            ropeBits[uint64_t{token} * rope + i] = floatToBFloat16(
                float(int((token * 7 + i * 13) % 97) - 48) / 16.0f + 0.03125f);
    }
    id<MTLBuffer> latentBuffer = buffer(device, latent.size() * sizeof(float));
    id<MTLBuffer> ropeBuffer = buffer(device, ropeBits.size() * sizeof(BFloat16Bits));
    std::memcpy(latentBuffer.contents, latent.data(), latentBuffer.length);
    std::memcpy(ropeBuffer.contents, ropeBits.data(), ropeBuffer.length);

    struct Case {
        const char *name;
        Format format;
        float bound;
    };
    for (const Case &c : {Case{"q8", Format::Int8, 0.0f}, Case{"r8", Format::Rotated8, 0.015f},
                          Case{"r4", Format::Rotated4, 0.15f}}) {
        const Layout layout{.attentionLayers = 1, .kvHeads = 1, .headDimension = latentWidth + rope,
                            .format = c.format, .sharedKeyValue = true};
        if (!layout.valid() || !layout.latentRows() ||
            layout.dataBytesPerLayerPage() != kPageTokens * SPLASH_KV_LATENT_ROW_BYTES(uint64_t{latentWidth + rope},
                                                                                      formatFacts(c.format)->dataBits))
            throw std::runtime_error(std::string(c.name) + " latent rows are not a layout's page");
        const uint64_t rowBytes = SPLASH_KV_LATENT_ROW_BYTES(uint64_t{latentWidth + rope},
                                                             formatFacts(c.format)->dataBits);
        id<MTLBuffer> rows = buffer(device, tokens * rowBytes);
        dispatchRows(queue, pipeline(device, library, (std::string("test_latent_store_") + c.name).c_str()),
                     {latentBuffer, ropeBuffer, rows}, tokens);
        const auto read = [&](id<MTLBuffer> source, std::vector<float> &values,
                              std::vector<BFloat16Bits> &ropeOut) {
            id<MTLBuffer> decoded = buffer(device, latent.size() * sizeof(float));
            id<MTLBuffer> decodedRope = buffer(device, ropeBits.size() * sizeof(BFloat16Bits));
            dispatchRows(queue, pipeline(device, library, (std::string("test_latent_read_") + c.name).c_str()),
                         {source, decoded, decodedRope}, tokens);
            values.assign(static_cast<const float *>(decoded.contents),
                          static_cast<const float *>(decoded.contents) + latent.size());
            ropeOut.assign(static_cast<const BFloat16Bits *>(decodedRope.contents),
                           static_cast<const BFloat16Bits *>(decodedRope.contents) + ropeBits.size());
        };
        std::vector<float> values;
        std::vector<BFloat16Bits> ropeOut;
        read(rows, values, ropeOut);
        requireEqual(ropeOut.data(), ropeBits.data(), ropeBits.size() * sizeof(BFloat16Bits),
                     (std::string(c.name) + " latent rows' RoPE part").c_str());
        if (c.format == Format::Int8) {
            std::vector<uint8_t> expected(tokens * rowBytes);
            std::vector<float> expectedValues(latent.size());
            for (uint32_t token = 0; token < tokens; ++token) {
                uint8_t *row = expected.data() + token * rowBytes;
                for (uint32_t g = 0; g < latentWidth / group; ++g) {
                    const float *x = latent.data() + uint64_t{token} * latentWidth + g * group;
                    float maximum = 0.0f;
                    for (uint32_t i = 0; i < group; ++i) maximum = std::max(maximum, std::abs(x[i]));
                    const float scale = maximum / 127.0f;
                    std::memcpy(row + latentWidth + 2 * rope + 4 * g, &scale, sizeof(float));
                    for (uint32_t i = 0; i < group; ++i) {
                        const int8_t code = int8_t(std::clamp(int(std::nearbyint(x[i] * 127.0f / maximum)), -127, 127));
                        row[g * group + i] = uint8_t(code);
                        expectedValues[uint64_t{token} * latentWidth + g * group + i] = float(code) * scale;
                    }
                }
                std::memcpy(row + latentWidth, ropeBits.data() + uint64_t{token} * rope, 2 * rope);
            }
            requireEqual(rows.contents, expected.data(), expected.size(), "INT8 latent rows");
            requireEqual(values.data(), expectedValues.data(), values.size() * sizeof(float),
                         "INT8 latent rows' read values");
        } else {
            for (uint32_t token = 0; token < tokens; ++token) {
                double error = 0.0, norm = 0.0;
                for (uint32_t d = 0; d < latentWidth; ++d) {
                    const double x = latent[uint64_t{token} * latentWidth + d];
                    const double y = values[uint64_t{token} * latentWidth + d];
                    error += (y - x) * (y - x);
                    norm += x * x;
                }
                if (!std::isfinite(error) || std::sqrt(error / norm) > c.bound)
                    throw std::runtime_error(std::string(c.name) + " latent row " + std::to_string(token) +
                                             " reads back at relative RMS error " +
                                             std::to_string(std::sqrt(error / norm)));
            }
        }
    }
}

void run(const char *libraryPath) {
    constexpr uint32_t validTokens = 17;
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) throw std::runtime_error("Metal device unavailable");
    NSError *error = nil;
    NSURL *url = [NSURL fileURLWithPath:
        [NSString stringWithUTF8String:libraryPath]];
    id<MTLLibrary> library = [device newLibraryWithURL:url error:&error];
    if (!library) {
        throw std::runtime_error(error.localizedDescription.UTF8String);
    }
    auto quantize = pipeline(
        device, library, "splash_q8_quantize_kv_page");
    auto dequantize = pipeline(
        device, library, "splash_q8_dequantize_kv_page");
    auto gather = pipeline(
        device, library, "splash_q8_gather_logical_kv_page");
    testLatentRows(device, library, [device newCommandQueue]);

    std::vector<float> logicalKeys(
        uint64_t{validTokens} * kKvHeads * kHeadDimension);
    std::vector<float> logicalValues(logicalKeys.size());
    std::vector<BFloat16Bits> physicalKeys(kElementsPerLayerPage);
    std::vector<BFloat16Bits> physicalValues(kElementsPerLayerPage);
    for (uint32_t token = 0; token < validTokens; ++token) {
        for (uint32_t head = 0; head < kKvHeads; ++head) {
            for (uint32_t dimension = 0; dimension < kHeadDimension;
                 ++dimension) {
                uint64_t logical = logicalIndex(token, head, dimension);
                float key = float(int((token * 17 + head * 23 + dimension * 7) %
                                      1009) - 504) / 113.0f;
                float value = float(int((token * 29 + head * 13 + dimension * 11) %
                                        1013) - 506) / 97.0f;
                BFloat16Bits keyBits = floatToBFloat16(key);
                BFloat16Bits valueBits = floatToBFloat16(value);
                logicalKeys[logical] = bfloat16ToFloat(keyBits);
                logicalValues[logical] = bfloat16ToFloat(valueBits);
                physicalKeys[splash_kv_key_element(head, token, dimension, kHeadDimension)] = keyBits;
                physicalValues[splash_kv_value_element(head, token, dimension, kHeadDimension)] = valueBits;
            }
        }
    }

    auto reference = std::make_unique<Q8LayerPage>();
    quantizeLayerPage(
        logicalKeys, logicalValues, validTokens, *reference);

    id<MTLBuffer> sourceKeys = buffer(
        device, kElementsPerLayerPage * sizeof(BFloat16Bits));
    id<MTLBuffer> sourceValues = buffer(
        device, kElementsPerLayerPage * sizeof(BFloat16Bits));
    id<MTLBuffer> q8Keys = buffer(device, kKeyDataBytesPerLayerPage);
    id<MTLBuffer> keyScales = buffer(device, kKeyScaleBytesPerLayerPage);
    id<MTLBuffer> q8Values = buffer(device, kValueDataBytesPerLayerPage);
    id<MTLBuffer> valueScales = buffer(device, kValueScaleBytesPerLayerPage);
    std::memcpy(sourceKeys.contents, physicalKeys.data(), sourceKeys.length);
    std::memcpy(sourceValues.contents, physicalValues.data(), sourceValues.length);

    Q8KVMetalPageParams params{0, 0, validTokens, 0};
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLCommandBuffer> quantizeCommand = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder =
        [quantizeCommand computeCommandEncoder];
    [encoder setComputePipelineState:quantize];
    [encoder setBuffer:sourceKeys offset:0 atIndex:0];
    [encoder setBuffer:sourceValues offset:0 atIndex:1];
    [encoder setBuffer:q8Keys offset:0 atIndex:2];
    [encoder setBuffer:keyScales offset:0 atIndex:3];
    [encoder setBuffer:q8Values offset:0 atIndex:4];
    [encoder setBuffer:valueScales offset:0 atIndex:5];
    [encoder setBytes:&params length:sizeof(params) atIndex:6];
    [encoder dispatchThreadgroups:
                 MTLSizeMake(2 * kScalesPerTensorLayerPage, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(kHeadDimension, 1, 1)];
    [encoder endEncoding];
    finish(quantizeCommand);

    requireEqual(q8Keys.contents, reference->keys.data(), q8Keys.length,
                 "Q8 keys");
    requireFloatClose(static_cast<const float *>(keyScales.contents),
                      reference->keyScales.data(),
                      kScalesPerTensorLayerPage, "Q8 key scales");
    requireFloatClose(static_cast<const float *>(valueScales.contents),
                      reference->valueScales.data(),
                      kScalesPerTensorLayerPage, "Q8 value scales");
    requireEqual(q8Values.contents, reference->values.data(), q8Values.length,
                 "Q8 values");

    id<MTLBuffer> decodedKeys = buffer(device, sourceKeys.length);
    id<MTLBuffer> decodedValues = buffer(device, sourceValues.length);
    id<MTLBuffer> logicalGatherKeys = buffer(device, sourceKeys.length);
    id<MTLBuffer> logicalGatherValues = buffer(device, sourceValues.length);
    id<MTLCommandBuffer> decodeCommand = [queue commandBuffer];
    encoder = [decodeCommand computeCommandEncoder];
    [encoder setComputePipelineState:dequantize];
    [encoder setBuffer:q8Keys offset:0 atIndex:0];
    [encoder setBuffer:keyScales offset:0 atIndex:1];
    [encoder setBuffer:q8Values offset:0 atIndex:2];
    [encoder setBuffer:valueScales offset:0 atIndex:3];
    [encoder setBuffer:decodedKeys offset:0 atIndex:4];
    [encoder setBuffer:decodedValues offset:0 atIndex:5];
    [encoder setBytes:&params length:sizeof(params) atIndex:6];
    [encoder dispatchThreads:MTLSizeMake(2 * kElementsPerLayerPage, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [encoder setComputePipelineState:gather];
    [encoder setBuffer:q8Keys offset:0 atIndex:0];
    [encoder setBuffer:keyScales offset:0 atIndex:1];
    [encoder setBuffer:q8Values offset:0 atIndex:2];
    [encoder setBuffer:valueScales offset:0 atIndex:3];
    [encoder setBuffer:logicalGatherKeys offset:0 atIndex:4];
    [encoder setBuffer:logicalGatherValues offset:0 atIndex:5];
    [encoder setBytes:&params length:sizeof(params) atIndex:6];
    [encoder dispatchThreads:MTLSizeMake(kElementsPerLayerPage, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [encoder endEncoding];
    finish(decodeCommand);

    std::vector<float> decodedLogicalKeys(kElementsPerLayerPage);
    std::vector<float> decodedLogicalValues(kElementsPerLayerPage);
    dequantizeLayerPage(*reference, validTokens,
                        decodedLogicalKeys, decodedLogicalValues);
    std::vector<BFloat16Bits> expectedLogicalKeys(kElementsPerLayerPage);
    std::vector<BFloat16Bits> expectedLogicalValues(kElementsPerLayerPage);
    std::vector<BFloat16Bits> expectedPhysicalKeys(kElementsPerLayerPage);
    std::vector<BFloat16Bits> expectedPhysicalValues(kElementsPerLayerPage);
    for (uint32_t token = 0; token < kPageTokens; ++token) {
        for (uint32_t head = 0; head < kKvHeads; ++head) {
            for (uint32_t dimension = 0; dimension < kHeadDimension;
                 ++dimension) {
                uint64_t logical = logicalIndex(token, head, dimension);
                BFloat16Bits key = floatToBFloat16(decodedLogicalKeys[logical]);
                BFloat16Bits value =
                    floatToBFloat16(decodedLogicalValues[logical]);
                expectedLogicalKeys[logical] = key;
                expectedLogicalValues[logical] = value;
                expectedPhysicalKeys[
                    splash_kv_key_element(head, token, dimension, kHeadDimension)] = key;
                expectedPhysicalValues[
                    splash_kv_value_element(head, token, dimension, kHeadDimension)] = value;
            }
        }
    }
    requireEqual(decodedKeys.contents, expectedPhysicalKeys.data(),
                 decodedKeys.length, "dequantized physical keys");
    requireEqual(decodedValues.contents, expectedPhysicalValues.data(),
                 decodedValues.length, "dequantized physical values");
    requireEqual(logicalGatherKeys.contents, expectedLogicalKeys.data(),
                 logicalGatherKeys.length, "gathered logical keys");
    requireEqual(logicalGatherValues.contents, expectedLogicalValues.data(),
                 logicalGatherValues.length, "gathered logical values");

    // A uniform tensor, whose scale and saturation the CPU and Metal agree on exactly.
    std::fill(logicalValues.begin(), logicalValues.end(), 1.0f);
    std::fill(physicalValues.begin(), physicalValues.end(), BFloat16Bits{0});
    for (uint32_t token = 0; token < validTokens; ++token) {
        for (uint32_t head = 0; head < kKvHeads; ++head) {
            for (uint32_t dimension = 0; dimension < kHeadDimension;
                 ++dimension) {
                physicalValues[splash_kv_value_element(head, token, dimension, kHeadDimension)] =
                    floatToBFloat16(1.0f);
            }
        }
    }
    quantizeLayerPage(logicalKeys, logicalValues, validTokens, *reference);
    std::memcpy(sourceValues.contents, physicalValues.data(), sourceValues.length);
    quantizeCommand = [queue commandBuffer];
    encoder = [quantizeCommand computeCommandEncoder];
    [encoder setComputePipelineState:quantize];
    [encoder setBuffer:sourceKeys offset:0 atIndex:0];
    [encoder setBuffer:sourceValues offset:0 atIndex:1];
    [encoder setBuffer:q8Keys offset:0 atIndex:2];
    [encoder setBuffer:keyScales offset:0 atIndex:3];
    [encoder setBuffer:q8Values offset:0 atIndex:4];
    [encoder setBuffer:valueScales offset:0 atIndex:5];
    [encoder setBytes:&params length:sizeof(params) atIndex:6];
    [encoder dispatchThreadgroups:
                 MTLSizeMake(2 * kScalesPerTensorLayerPage, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(kHeadDimension, 1, 1)];
    [encoder endEncoding];
    finish(quantizeCommand);
    requireEqual(q8Values.contents, reference->values.data(), q8Values.length,
                 "same-sign maximum Q8 values");
    requireFloatClose(static_cast<const float *>(valueScales.contents),
                      reference->valueScales.data(),
                      kScalesPerTensorLayerPage,
                      "same-sign maximum Q8 value scales");
}

}  // namespace

int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            if (argc != 2) {
                std::cerr << "usage: q8_paged_kv_metal_test METALLIB\n";
                return 2;
            }
            run(argv[1]);
            std::cout << "q8_paged_kv_metal_test: ok\n";
        } catch (const std::exception &error) {
            std::cerr << "q8_paged_kv_metal_test: " << error.what() << "\n";
            return 1;
        }
    }
    return 0;
}
