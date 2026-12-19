import contextlib
import io
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dev.tools import check_kernel_memory

ROOT = Path(__file__).resolve().parents[3]

# Threadgroups that hand a value over in one dispatch, as the kernels' split
# reduction does (kernels/common/split_reduce.h), and the ways to get it wrong.
KERNELS = """
#include "metal/kernels/common/lane_table.h"
#include "metal/kernels/common/split_reduce.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

#define HANDOFF(Name, Coherent)                                                 \\
  kernel void Name(device Coherent float *partials [[buffer(0)]],               \\
                   device atomic_uint *counter [[buffer(1)]],                   \\
                   device float *output [[buffer(2)]],                          \\
                   uint group [[threadgroup_position_in_grid]],                 \\
                   uint tid [[thread_index_in_threadgroup]])
#define PUBLISH                                                                 \\
  threadgroup uint arrival;                                                     \\
  partials[group * 32 + tid] = tid;                                             \\
  if (!split_arrive_last(counter, 2, tid, &arrival)) return;
#define PLAIN

HANDOFF(both_coherent, coherent(device)) {
  PUBLISH
  output[tid] = partials[tid] + partials[32 + tid];
}
HANDOFF(plain, PLAIN) {
  PUBLISH
  output[tid] = partials[tid] + partials[32 + tid];
}
// The read's cast drops what the kernel declares.
HANDOFF(cast, coherent(device)) {
  PUBLISH
  output[tid] = reinterpret_cast<device const float4 *>(partials)[tid / 4][tid % 4];
}
// A pointer to constant memory made from the address.
HANDOFF(as_constant, PLAIN) {
  PUBLISH
  output[tid] = reinterpret_cast<constant float *>(
      reinterpret_cast<ulong>(partials))[32 + tid];
}
// The thread that writes fences, and the one that reads does not.
HANDOFF(fenced_once, coherent(device)) {
  partials[group * 32 + tid] = tid;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
  if (atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed) == 63)
    output[tid] = partials[tid] + partials[32 + tid];
}
// Nothing orders two relaxed atomics.
HANDOFF(atomics_unfenced, PLAIN) {
  device atomic_float *values = reinterpret_cast<device atomic_float *>(partials);
  atomic_store_explicit(values + group * 32 + tid, float(tid), memory_order_relaxed);
  if (atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed) == 63)
    output[tid] = atomic_load_explicit(values + 32 + tid, memory_order_relaxed);
}
// Atomics a fence orders on each side: the writer's before its count, the
// last arrival's after it.
HANDOFF(atomics_fenced, PLAIN) {
  device atomic_float *values = reinterpret_cast<device atomic_float *>(partials);
  atomic_store_explicit(values + group * 32 + tid, float(tid), memory_order_relaxed);
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                      thread_scope_device);
  if (atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed) == 63) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst,
                        thread_scope_device);
    output[tid] = atomic_load_explicit(values + 32 + tid, memory_order_relaxed);
  }
}

// The pointer reaches the read through a lambda, in a function of its own.
template <class At>
__attribute__((noinline)) float sum(At at, uint tid) {
  return at(tid) + at(32 + tid);
}
HANDOFF(captured, PLAIN) {
  PUBLISH
  output[tid] = sum([&](uint i) { return partials[i]; }, tid);
}

// A matrix product of tensors over device memory, which reads the partials or
// writes them.
#define PRODUCT(Name, Left)                                                     \\
  kernel void Name(device float *partials [[buffer(0)]],                        \\
                   device bfloat *weights [[buffer(1)]],                        \\
                   device atomic_uint *counter [[buffer(2)]],                   \\
                   device float *output [[buffer(3)]],                          \\
                   uint group [[threadgroup_position_in_grid]],                 \\
                   uint tid [[thread_index_in_threadgroup]]) {                  \\
    constexpr auto shape = matmul2d_descriptor(                                 \\
        16, 8, 32, false, true, false, matmul2d_descriptor::mode::multiply);    \\
    matmul2d<shape, execution_simdgroup> product;                               \\
    auto left = tensor(Left, extents<int, 32, 16>(), array<int, 2>{1, 32});     \\
    auto right = tensor(weights, extents<int, 32, 8>(), array<int, 2>{1, 32});
PRODUCT(multiplied, reinterpret_cast<device bfloat *>(partials))
  PUBLISH
  auto sums = product.get_destination_cooperative_tensor<
      decltype(left), decltype(right), float>();
  product.run(left, right, sums);
  output[tid] = sums[0];
}
PRODUCT(product, weights)
  auto sums = tensor(partials + group * 128, extents<int, 8, 16>(),
                     array<int, 2>{1, 8});
  product.run(left, right, sums);
  threadgroup uint arrival;
  if (!split_arrive_last(counter, 2, tid, &arrival)) return;
  output[tid] = partials[tid] + partials[128 + tid];
}

// Each lane's state before and after, two buffers of a table of addresses.
kernel void lanes_apart(constant ulong *lanes [[buffer(0)]],
                        uint lane [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
  splash_lane_buffer<float>(lanes, lane, 2, 1)[tid] =
      splash_lane_buffer<const float>(lanes, lane, 2, 0)[tid + 32];
}
kernel void lanes_in_place(constant ulong *lanes [[buffer(0)]],
                           uint lane [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  splash_lane_buffer<float>(lanes, lane, 2, 1)[tid] =
      splash_lane_buffer<const float>(lanes, lane, 2, 1)[tid + 32];
}

// An entry past the lane's own is the next lane's.
kernel void lanes_next(constant ulong *lanes [[buffer(0)]],
                       uint lane [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
  splash_lane_buffer<float>(lanes, lane, 2, 0)[tid] =
      splash_lane_buffer<const float>(lanes, lane, 2, 2)[tid];
}
// The entry read varies, so it may be the one written.
kernel void lanes_in_turn(constant ulong *lanes [[buffer(0)]],
                          constant uint &count [[buffer(1)]],
                          uint tid [[thread_index_in_threadgroup]]) {
  float sum = 0.0f;
  for (uint lane = 0; lane < count; ++lane)
    sum += splash_lane_buffer<const float>(lanes, lane)[tid + 32];
  splash_lane_buffer<float>(lanes, 0, 2, 1)[tid] = sum;
}

// The first entry is handed over rightly. Any entry is written too, so also the
// second, which is read plainly.
kernel void lanes_crossed(constant ulong *lanes [[buffer(0)]],
                          constant uint &any [[buffer(1)]],
                          device atomic_uint *counter [[buffer(2)]],
                          device float *output [[buffer(3)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
  device coherent(device) float *partials = splash_lane_buffer<float>(lanes, 0);
  PUBLISH
  device coherent(device) float *written = splash_lane_buffer<float>(lanes, any);
  written[tid] = partials[32 + tid];
  output[tid] = splash_lane_buffer<const float>(lanes, 1)[tid];
}

// An address that the check does not follow.
kernel void untold(device float *values [[buffer(0)]],
                   uint index [[thread_position_in_grid]]) {
  const uint2 address = as_type<uint2>(reinterpret_cast<ulong>(values));
  reinterpret_cast<device float *>(
      as_type<ulong>(simd_broadcast_first(address)))[index] = 1.0f;
}

kernel void own_element(device float *values [[buffer(0)]],
                        uint index [[thread_position_in_grid]]) {
  values[index] *= 2.0f;
}
"""


class CheckKernelMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        source = Path(directory.name) / "handoffs.metal"
        source.write_text(KERNELS)
        cls.air = source.with_suffix(".air")
        subprocess.run(
            ["xcrun", "-sdk", "macosx", "metal", "-std=metal4.0", "-O3", "-Iruntime"]
            + ["-mmacosx-version-min=26.4", "-c", str(source), "-o", str(cls.air)],
            cwd=ROOT,
            check=True,
        )

    def test_kernels_that_hand_over_without_coherence_are_found(self):
        count, found = check_kernel_memory.check(self.air)
        self.assertEqual(count, 17)
        self.assertEqual(
            sorted(found),
            [
                ("as_constant", "partials (fenced)", "reads plainly, writes plainly"),
                (
                    "atomics_unfenced",
                    "partials (unfenced)",
                    "reads atomically, writes atomically",
                ),
                (
                    "captured",
                    "partials (fenced)",
                    "reads plainly in sum, writes plainly",
                ),
                ("cast", "partials (fenced)", "reads plainly, writes coherently"),
                (
                    "fenced_once",
                    "partials (unfenced)",
                    "reads coherently, writes coherently",
                ),
                (
                    "lanes_crossed",
                    "*lanes (handed over)",
                    "reads coherently, reads plainly, writes coherently",
                ),
                ("lanes_in_place", "*(lanes + 1)", "reads plainly, writes plainly"),
                ("lanes_in_turn", "*(lanes + 1)", "reads plainly, writes plainly"),
                ("lanes_next", "*lanes", "reads plainly, writes plainly"),
                ("multiplied", "partials (fenced)", "reads plainly, writes plainly"),
                ("own_element", "values", "reads plainly, writes plainly"),
                ("plain", "partials (fenced)", "reads plainly, writes plainly"),
                ("product", "partials (fenced)", "reads plainly, writes plainly"),
                ("untold", "nothing", "no write that this check sees"),
                ("untold", "unknown", "a device pointer in untold"),
            ],
        )

    def run_main(self, own, air=None):
        output = io.StringIO()
        with (
            mock.patch.object(check_kernel_memory, "OWN", own),
            contextlib.redirect_stdout(output),
        ):
            status = check_kernel_memory.main([str(air or self.air)])
        return status, output.getvalue().splitlines()

    def test_a_file_that_metal_opt_does_not_read_fails_with_its_reason(self):
        broken = self.air.with_name("broken.air")
        broken.write_bytes(b"no bitcode")
        status, lines = self.run_main((), broken)
        self.assertEqual(status, 1)
        self.assertIn(f"metal-opt does not read {broken}: ", lines[0])

    def test_the_listed_memory_passes_and_an_entry_without_a_kernel_fails(self):
        own = (
            ("as_* ca* multiplied plain product", "partials (fenced)", "a test"),
            ("atomics_* fenced_once", "partials (unfenced)", "a test"),
            ("lanes_crossed", "*lanes (handed over)", "a test"),
            ("lanes_in_*", "*(lanes + 1)", "a test"),
            ("lanes_next", "*lanes", "a test"),
            ("own_*", "values", "each thread its own"),
            ("untold", "nothing, unknown", "a test"),
        )
        status, lines = self.run_main(own)
        self.assertEqual((status, lines), (0, ["kernel memory: 17 kernels of 1 files"]))
        # Each pattern with each memory, not an entry as a whole, has to be needed.
        status, lines = self.run_main((*own, ("gone_* own_*", "values", "a test")))
        self.assertEqual(status, 1)
        self.assertEqual(
            lines[0], "OWN: no kernel needs the entry for values of gone_*"
        )
        # Memory that a kernel uses alone is not listed for one that hands over.
        status, lines = self.run_main((*own[1:], ("plain", "partials", "a test")))
        self.assertEqual(status, 1)
        self.assertEqual(
            lines[0],
            "handoffs.metal: captured: partials (fenced): reads plainly in sum,"
            " writes plainly",
        )


if __name__ == "__main__":
    unittest.main()
