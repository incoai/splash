#!/usr/bin/env python3
"""Params UBO member offsets: SPIR-V vs the C structs they memcpy.

CommandGraph::add copies each packed C params struct raw into a UBO binding,
so a kernel's uniform block must put every member at the C offset. std140
re-aligns vec and scalar-array members and broke ten entries' reads; the
blocks are scalar-layout now, and this check fails if an offset ever drifts
again. The expected column is offsetof() of the abi/ struct's fields, field
order matching the GLSL member list (a repacked member covers its field's
bytes: `uvec4 top_k[2]` stands for `uint32_t top_k[8]`).

A kernel whose Params mirrors a new struct joins the table with its fields'
offsets; `dev/tools/check_vulkan_params.py` compiles each entry exactly as
the Makefile does and reports every member whose SPIR-V offset is not the
expected one.
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
KERNELS = ROOT / "runtime" / "metal" / "kernels"
INCLUDE = KERNELS / "glsl"

# entry: (source.comp, defines, expected member offsets)
# Offsets against abi/Sampling.h, abi/Gguf.h, abi/RoPE.h, abi/NgramEmbedding.h.
CHECKS = {
    "decode_sample_argmax_reduce": ("decode_sample_argmax_reduce.comp", "",
                                  [0, 4, 8, 12, 44, 76, 108, 140, 144, 148, 152, 168]),
    "decode_sample_argmax_sharded": ("decode_sample_argmax_sharded.comp", "",
                                   [0, 4, 8, 12, 44, 76, 108, 140, 144, 148, 152, 168]),
    "decode_sample_mass_sharded": ("decode_sample_mass_sharded.comp", "",
                                 [0, 4, 8, 12, 44, 76, 108, 140, 144, 148, 152, 168]),
    "decode_sample_vocabulary_search": ("decode_sample_vocabulary_search.comp", "",
                                        [0, 4, 8, 12, 44, 76, 108, 140, 144, 148, 152, 168]),
    "decode_sample_vocabulary_draw": ("decode_sample_vocabulary_draw.comp", "",
                                    [0, 4, 8, 12, 44, 76, 108, 140, 144, 148, 152, 168]),
    "decode_sample_penalize": ("decode_sample_penalize.comp", "",
                             [0, 4, 8, 40, 72, 104, 136, 168]),
    "gguf_column_fused": ("gguf_column_fused.comp", "",
                        [0, 4, 8, 12, 24, 36, 48]),
    "gguf_prefill_af8g64_a": ("gguf_prefill.comp", "-DAF_BITS=8 -DAF_MG=2",
                            [0, 4, 8, 12, 24]),
    "rope_build_tree_tables": ("rope_build_tree_tables.comp", "",
                             [0, 4, 8, 12]),
    "ngram_embedding_hash": ("ngram_embedding_hash.comp", "",
                           [0, 4, 8, 12, 16, 20, 24, 32, 40, 48, 112]),
}


def uniform_member_offsets(spv: Path) -> list[int]:
    """Member offsets of the struct behind the Uniform variable."""
    dis = subprocess.run(["spirv-dis", str(spv)], capture_output=True, text=True, check=True)
    structs = set()
    for line in dis.stdout.splitlines():
        m = re.match(r"\s*%\w+ = OpTypePointer Uniform %(\w+)", line)
        if m:
            structs.add(m.group(1))
    offsets = []
    for line in dis.stdout.splitlines():
        m = re.match(r"\s*OpMemberDecorate %(\w+) (\d+) Offset (\d+)", line)
        if m and m.group(1) in structs:
            offsets.append((int(m.group(2)), int(m.group(3))))
    return [off for _, off in sorted(offsets)]


def main() -> int:
    build = ROOT / "build" / "param-check"
    build.mkdir(parents=True, exist_ok=True)
    failures = []
    for entry, (source, defines, expected) in CHECKS.items():
        spv = build / f"{entry}.spv"
        cmd = ["glslc", "--target-env=vulkan1.3", f"-I{INCLUDE}", *defines.split(),
               "-o", str(spv), str(KERNELS / source)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode:
            failures.append(f"{entry}: glslc failed\n{result.stderr.strip()}")
            continue
        actual = uniform_member_offsets(spv)
        if actual != expected:
            failures.append(f"{entry}: member offsets {actual}, expected {expected}")
    for failure in failures:
        print(failure)
    print(f"params layout: {'PASS' if not failures else 'FAIL'} "
          f"({len(CHECKS) - len(failures)}/{len(CHECKS)} entries match their C structs)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
