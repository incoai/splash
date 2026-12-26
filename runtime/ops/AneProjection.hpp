#pragma once

#include "ane/Program.hpp"

#include <cstdint>
#include <string>

namespace splash::ops {

// A dense projection on the Neural Engine: output = weights @ input, all fp16,
// for NemoChonk's delta input projection beside the GPU's routed experts.
// Nothing in the engine calls it yet (dev/tests/engine/ane_projection_test.mm
// does): the weights' staging from the layer's rows and the handoff are not
// built.
//
// The surfaces are channel-major: weights [outputs][inputs], as a GGUF's rows
// lie, input [inputs][rows] and output [outputs][rows]. The outputs of one
// evaluation stay within AneFfn::kMostAneChannels, so a caller of more binds
// the one function once a block of them.
inline constexpr const char *kAneProjectionFunction = "projection";

[[nodiscard]] inline std::string aneProjectionProgram(const ane::Surface &weights, const ane::Surface &input,
                                                      const ane::Surface &output, uint32_t outputs, uint32_t inputs,
                                                      uint32_t rows) {
  const auto tensor = [](uint32_t height, uint32_t width) {
    return "tensor<fp16, [1, 1, " + std::to_string(height) + ", " + std::to_string(width) + "]>";
  };
  return "program(1.3)\n{\n    func " + std::string(kAneProjectionFunction) + "<ios18>(" +
         weights.bufferType(outputs, inputs) + " w, " + input.bufferType(inputs, rows) + " x) {\n        " +
         tensor(outputs, inputs) + " w_t = tensor_buffer_to_tensor<ios17>(input = w);\n        " +
         tensor(inputs, rows) + " x_t = tensor_buffer_to_tensor<ios17>(input = x);\n        " + tensor(outputs, rows) +
         " p = matmul(transpose_x = bool(false), transpose_y = bool(false), x = w_t, y = x_t);\n        " +
         output.bufferType(outputs, rows) +
         " y = tensor_to_tensor_buffer<ios17>(input = p, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), "
         "strides = tensor<int64, [4]>(" +
         output.strides(outputs) + "));\n    } -> (y);\n}\n";
}

} // namespace splash::ops
