#include "diffusion/AneProgram.hpp"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <stdexcept>

namespace splash::diffusion {
namespace {

using ane::dimensions;
using ane::fp16;
using ane::Surface;
using Element = Surface::Element;

// The most inputs of a matrix product: wider projections sum the products of
// segments.
constexpr uint32_t kSegment = 7168;
// The values a gated value is divided by, against overflow in fp16.
constexpr double kHeadroom = 4.0;
constexpr double kMostCode = 127.0;
// The least peak of a row of gated values that its codes are made for.
constexpr double kLeastPeak = 0x1p-14;

std::string number(uint64_t value) { return std::to_string(value); }
std::string shape4(uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
  return "tensor<int32, [4]>([" + number(a) + ", " + number(b) + ", " + number(c) + ", " + number(d) + "])";
}

struct Segment final {
  uint32_t first = 0, count = 0;
};
// Of up to `most` each, even ones but for the last.
std::vector<Segment> segments(uint32_t count, uint32_t most) {
  const uint32_t parts = (count + most - 1) / most, step = (count / parts + 63) / 64 * 64;
  std::vector<Segment> result;
  for (uint32_t first = 0; first < count; first += step) result.push_back({first, std::min(step, count - first)});
  return result;
}

// A matrix in a function's text: channels by rows, the transpose of what the
// GPU lays out, as the Neural Engine multiplies.
struct Value final {
  std::string name;
  uint32_t height = 0, width = 0;
};
// The int8 weights of each equal part of a matrix's outputs, and their scales, a
// column each.
struct Factor final {
  std::vector<Value> codes, scales;
};
// A projection's inputs of a function, and what they are to compute.
struct Factors final {
  AneProjection of;
  Factor whole, down, up;  // the last two of an update
};

class Writer final {
public:
  explicit Writer(const std::string &name) { function_.name = name; }

  // The next input, as it lies in its surface.
  Value input(Element element, uint32_t rows, uint32_t width) {
    const AneMatrix matrix{"i" + number(function_.inputs.size()), element, rows, width};
    parameters_ += (parameters_.empty() ? "" : ", ") + surface(matrix).bufferType(rows, width) + " " + matrix.name;
    function_.inputs.push_back(matrix);
    return add(element, rows, width, "tensor_buffer_to_tensor<ios17>(input = " + matrix.name + ")");
  }
  // The next input, whose rows become columns.
  Value inputColumns(Element element, uint32_t rows, uint32_t width) {
    return transposed(element, input(element, rows, width));
  }
  // The next inputs, a projection's.
  Factors factors(const AneProjection &p) {
    Factors result{.of = p, .whole = factor(p.outputs, p.inputs, p.parts)};
    if (!p.values) return result;
    result.down = factor(p.values, p.inputs, 1);
    result.up = factor(p.outputs, p.valueInputs, p.parts);
    return result;
  }

  Value apply(const std::string &operation, const Value &x) {
    return add(Element::Float16, x.height, x.width, operation + "(x = " + x.name + ")");
  }
  Value scaled(const Value &x, const std::string &by) {
    return add(Element::Float16, x.height, x.width, "mul(x = " + x.name + ", y = " + by + ")");
  }
  Value shifted(const Value &x, const std::string &by) {
    return add(Element::Float16, x.height, x.width, "add(x = " + x.name + ", y = " + by + ")");
  }
  Value sum(const Value &x, const Value &y) {
    return add(Element::Float16, x.height, x.width, "add(x = " + x.name + ", y = " + y.name + ")");
  }
  Value slice(Element element, const Value &x, Segment rows, Segment columns) {
    return add(element, rows.count, columns.count,
               "slice_by_size(x = " + x.name + ", begin = " + shape4(0, 0, rows.first, columns.first) +
                   ", size = " + shape4(1, 1, rows.count, columns.count) + ")");
  }

  // Columns of `x`, of all its rows.
  Value columns(Element element, const Value &x, Segment columns) { return slice(element, x, {0, x.height}, columns); }

  // int8 columns in the segments that products take.
  std::vector<Value> segmented(const Value &codes) {
    std::vector<Value> result;
    for (const Segment &segment : segments(codes.height, kSegment))
      result.push_back(dequantized(slice(Element::Int8, codes, segment, {0, codes.width})));
    return result;
  }
  // The sums of each part of a projection's outputs, over the segments of its rows.
  std::vector<Value> projected(const std::vector<Value> &values, const Factors &factors) {
    std::vector<Value> sums = products(factors.whole, values);
    if (!factors.of.values) return sums;
    const Value down = products(factors.down, values).front();
    for (uint32_t part = 0; part < sums.size(); ++part) {
      const auto [first, count] = factors.of.reads[part];
      const Value update = matmul(dequantized(columns(Element::Int8, factors.up.codes[part], {0, count})),
                                  slice(Element::Float16, down, {first, count}, {0, down.width}));
      sums[part] = sum(sums[part], scaled(update, factors.up.scales[part].name));
    }
    return sums;
  }

  // The matrix that int8 weights are stored under, for each group of
  // DIFFUSION_ROTATION of `channels`.
  void rotationMatrix(uint32_t channels) { line(ane::rotationConstant(channels, DIFFUSION_ROTATION)); }
  Value rotated(const Value &x) {
    const std::string from = "from_" + x.name, turned = "turned_" + x.name;
    line("tensor<fp16, [1, " + number(x.height) + ", 1, " + number(x.width) + "]> " + from +
         " = reshape(x = " + x.name + ", shape = " + shape4(1, x.height, 1, x.width) + ")");
    line(ane::rotationProduct(turned, from, x.height, DIFFUSION_ROTATION, x.width));
    return add(Element::Float16, x.height, x.width,
               "reshape(x = " + turned + ", shape = " + shape4(1, 1, x.height, x.width) + ")");
  }
  // The greatest magnitude of each column.
  Value peaks(const Value &x) {
    const Value peak = add(Element::Float16, 1, x.width,
                           "reduce_max(x = " + apply("abs", x).name +
                               ", axes = tensor<int32, [1]>([2]), keep_dims = bool(true))");
    return add(Element::Float16, 1, x.width, "maximum(x = " + peak.name + ", y = " + fp16(kLeastPeak) + ")");
  }
  // Codes of the columns whose greatest magnitudes are `peaks`.
  Value quantized(const Value &x, const Value &peaks) {
    // In two steps, as 127 over the least peak overflows.
    const Value half = add(Element::Float16, 1, x.width,
                           "real_div(x = " + fp16(kMostCode * 0x1p-8) + ", y = " + peaks.name + ")");
    const Value codes = scaled(scaled(x, half.name), fp16(0x1p8));
    return add(Element::Int8, x.height, x.width,
               "quantize(input = " + codes.name + ", scale = " + fp16(1.0) + ", output_dtype = string(\"int8\"))");
  }

  // The next output: the columns of `parts`, each one's scale to follow it, as rows.
  void output(std::vector<Value> parts, const Value &scales) {
    parts.push_back(add(Element::Float16, DIFFUSION_ANE_ROW_END, scales.width,
                        "tile(x = " + scales.name + ", reps = " + shape4(1, 1, DIFFUSION_ANE_ROW_END, 1) + ")"));
    uint32_t height = 0;
    std::string names;
    for (const Value &part : parts) {
      names += (height ? ", " : "") + part.name;
      height += part.height;
    }
    const Value rows = transposed(
        Element::Float16, add(Element::Float16, height, scales.width,
                              "concat(axis = int32(2), interleave = bool(false), values = (" + names + "))"));
    const AneMatrix matrix{"o" + number(function_.outputs.size()), Element::Float16, rows.height, rows.width};
    const Surface to = surface(matrix);
    line(to.bufferType(rows.height, rows.width) + " " + matrix.name + " = tensor_to_tensor_buffer<ios17>(input = " +
         rows.name + ", interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" +
         to.strides(rows.height) + "))");
    results_ += (results_.empty() ? "" : ", ") + matrix.name;
    function_.outputs.push_back(matrix);
  }
  AneFunction finish() {
    function_.text =
        "    func " + function_.name + "<ios18>(" + parameters_ + ") {\n" + body_ + "    } -> (" + results_ + ");\n";
    return std::move(function_);
  }

private:
  // A matrix's surface, without memory.
  static Surface surface(const AneMatrix &matrix) {
    Surface result;
    result.element = matrix.element;
    result.strideBytes = Surface::rowBytes(matrix.width, matrix.element);
    return result;
  }
  void line(const std::string &text) { body_ += "        " + text + ";\n"; }
  Value add(Element element, uint32_t height, uint32_t width, const std::string &expression) {
    const std::string name = "t" + number(values_++);
    line(std::string("tensor<") + Surface::milType(element) + ", " + dimensions(height, width) + "> " + name + " = " +
         expression);
    return {name, height, width};
  }
  Value transposed(Element element, const Value &x) {
    return add(element, x.width, x.height, "transpose(x = " + x.name + ", perm = " + shape4(0, 1, 3, 2) + ")");
  }
  Value dequantized(const Value &codes) {
    return add(Element::Float16, codes.height, codes.width,
               "dequantize(input = " + codes.name + ", scale = " + fp16(1.0 / DIFFUSION_ANE_UNIT) + ")");
  }
  Value matmul(const Value &weights, const Value &values) {
    return add(Element::Float16, weights.height, values.width,
               "matmul(transpose_x = bool(false), transpose_y = bool(false), x = " + weights.name +
                   ", y = " + values.name + ")");
  }
  // The next inputs: the int8 weights of each part of the outputs, and their scales.
  Factor factor(uint32_t outputs, uint32_t inputs, uint32_t parts) {
    Factor result;
    for (uint32_t part = 0; part < parts; ++part)
      result.codes.push_back(input(Element::Int8, outputs / parts, inputs));
    const Value scales = inputColumns(Element::Float16, parts, outputs / parts);
    for (uint32_t part = 0; part < parts; ++part)
      result.scales.push_back(parts == 1 ? scales : columns(Element::Float16, scales, {part, 1}));
    return result;
  }
  // Each part's weights times `values`, times its scales.
  std::vector<Value> products(const Factor &factor, const std::vector<Value> &values) {
    std::vector<Value> result;
    for (uint32_t part = 0; part < factor.codes.size(); ++part) {
      Value total;
      uint32_t first = 0;
      for (const Value &segment : values) {
        const Value term =
            matmul(dequantized(columns(Element::Int8, factor.codes[part], {first, segment.height})), segment);
        total = first ? sum(total, term) : term;
        first += segment.height;
      }
      result.push_back(scaled(total, factor.scales[part].name));
    }
    return result;
  }

  AneFunction function_;
  std::string parameters_, body_, results_;
  uint32_t values_ = 0;
};

// The rotation of each channel, for a convolution in groups: H4 / 2 along each
// base-4 digit of an index, H4 = 1 - 2 antidiag(1).
std::vector<_Float16> rotation(uint32_t channels) {
  std::vector<_Float16> values(uint64_t{channels} * DIFFUSION_ROTATION);
  for (uint32_t channel = 0; channel < channels; ++channel)
    for (uint32_t input = 0; input < DIFFUSION_ROTATION; ++input) {
      // The digits of input and output that add up to 3 are the antidiagonal's.
      const uint32_t sums = (channel ^ input) & (DIFFUSION_ROTATION - 1), antidiagonal = sums & (sums >> 1) & 0x55u;
      values[uint64_t{channel} * DIFFUSION_ROTATION + input] =
          static_cast<_Float16>(std::popcount(antidiagonal) % 2 ? -0x1p-4 : 0x1p-4);
    }
  return values;
}

} // namespace

AneFunction aneFunction(const std::string &name, uint32_t rows, const AneProjection &projection) {
  Writer writer(name);
  const Value codes = writer.inputColumns(Element::Int8, rows, projection.inputs),
              scales = writer.input(Element::Float16, 1, rows);
  const Factors factors = writer.factors(projection);
  for (const Segment &piece : segments(rows, kAnePiece))
    writer.output(writer.projected(writer.segmented(writer.columns(Element::Int8, codes, piece)), factors),
                  writer.columns(Element::Float16, scales, piece));
  return writer.finish();
}

AneFunction aneFunction(const std::string &name, uint32_t rows, const AneProjection &up, const AneProjection &down) {
  if (up.parts != 2 || up.outputs != 2 * down.inputs || down.inputs % DIFFUSION_ROTATION)
    throw std::invalid_argument("gates and what they gate are two halves, which rotate in whole groups");
  Writer writer(name);
  const Value codes = writer.inputColumns(Element::Int8, rows, up.inputs),
              scales = writer.input(Element::Float16, 1, rows);
  const Factors ups = writer.factors(up), downs = writer.factors(down);
  writer.rotationMatrix(down.inputs);
  for (const Segment &piece : segments(rows, kAnePiece)) {
    const Value scale = writer.columns(Element::Float16, scales, piece);
    const std::vector<Value> halves =
        writer.projected(writer.segmented(writer.columns(Element::Int8, codes, piece)), ups);
    // silu(g) = g/2 (1 + tanh(g/2)), as ops/AneFfn.cpp has it: the Neural Engine's own
    // is off by about 0.005 whatever the gate, which is much of a small one. Neither
    // factor takes its row's scale, but the scale that follows the row takes it twice,
    // so that fp16 holds their products in rows of any size.
    const Value half = writer.scaled(halves[0], writer.scaled(scale, fp16(0.5)).name),
                open = writer.shifted(writer.apply("tanh", half), fp16(1.0)),
                gates = writer.scaled(halves[0], open.name), values = writer.scaled(halves[1], fp16(0.5 / kHeadroom)),
                gated = writer.rotated(writer.scaled(gates, values.name)), peaks = writer.peaks(gated);
    const std::vector<Value> sums = writer.projected(writer.segmented(writer.quantized(gated, peaks)), downs);
    writer.output({writer.scaled(sums.front(), fp16(kHeadroom * DIFFUSION_ANE_UNIT / kMostCode))},
                  writer.scaled(writer.scaled(peaks, scale.name), scale.name));
  }
  return writer.finish();
}

AneSource aneProgram(std::span<const AneFunction> functions, uint32_t feedForward) {
  std::string text = "program(1.3)\n{\n";
  for (const AneFunction &function : functions) text += function.text;
  return {text + "}\n", ane::constantBlob(rotation(feedForward))};
}

} // namespace splash::diffusion
