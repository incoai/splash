#pragma once

#include <chrono>
#include <cstdint>

namespace splash::cpu {

class MatrixFfn;

// Fault controls for instrumented MatrixFfn jobs.
struct MatrixFfnInstrumentation final {
  // Job index within its share, starting at 1; 0 disables the fault.
  struct Faults final {
    uint64_t stalledJob = 0;  // neither runs nor ends
    uint64_t delayedJob = 0;  // starts `delay` late
    uint64_t poisonedJob = 0; // leaves an infinity in its output
    // Product index within the share, starting at 1.
    uint64_t delayedProduct = 0;  // starts `delay` late
    uint64_t stalledProduct = 0;  // neither runs nor ends
    std::chrono::milliseconds delay{0};
  };
  // Apply `faults` to the next MatrixFfn constructed.
  static void arm(Faults faults);
  // Counts job pieces a thread takes while a product still has pieces; at most one per thread and product, chosen when
  // that product opens.
  static uint64_t overtaken(const MatrixFfn &share);
};

} // namespace splash::cpu
