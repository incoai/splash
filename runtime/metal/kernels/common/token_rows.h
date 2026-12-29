#pragma once

#include "metal/kernels/common/verify_tree.h"
#include <metal_stdlib>
using namespace metal;

// The tokens a row sees, by slot: the `before` first ones, then those of its path after them. They ascend with depth,
// as the same rows' in a chain.
struct SplashTokenRow {
  uint before;
  uint path;

  uint count() const { return before + popcount(path); }
  uint slot(uint index) const { return index < before ? index : before + splash_path_row(path, index - before); }
  // The bits of the slots 32 `word` on that it sees.
  uint seen(uint word) const {
    const ulong after = ((ulong(path) + 1) << before % 32) - 1;
    return word < before / 32 ? ~0u : word > before / 32 + 1 ? 0u : uint(after >> (word - before / 32) * 32);
  }
};

// Row `row` of a sequence whose first row has slot `first`; without a tree its rows are a chain.
inline SplashTokenRow splash_token_row(uint first, uint row, device const SplashTreeRow *tree) {
  if (tree) return {first, tree[row].ancestors};
  return {first + row + 1, 0u};
}
