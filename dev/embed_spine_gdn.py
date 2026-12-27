"""Embed the direct-chain GDN variant for a standalone native executable."""
from pathlib import Path
import re

root = Path(__file__).resolve().parents[1] / 'runtime'
seen = set()

def expand(path):
    path = path.resolve()
    if path in seen:
        return
    seen.add(path)
    for line in path.read_text().splitlines():
        if path.name == 'gdn_sg16.metal' and line.startswith('#undef GDN_DECODE_SHAPES'):
            break
        inc = re.match(r'\s*#include "([^"]+)"', line)
        if inc:
            local = path.parent / inc[1]
            expand(local if local.exists() else root / inc[1])
        elif line != '#pragma once':
            print(line)

print('static constexpr char spineGdnSource[] = R"spine(')
print('#define SPLASH_DIRECT_CHAIN_8 1')
for name in ('gdn_sg16.metal', 'gdn.metal'):
    expand(root / 'metal/kernels/decode' / name)
expand(root / 'metal/kernels/shared/sparse_attention.metal')
print(')spine";')
