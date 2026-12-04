#include "metal/kernels/common/attention_sequence.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/kv_path_commit.h"
#include "metal/kernels/common/lane_bindings.h"

// The path commit (kernels/common/kv_path_commit.h) of the pages of each
// layout the paged attention stores, in every format (SPLASH_KV_FORMATS).
#define PAGED_ATTENTION_FORMAT_COMMIT(Format, CacheElement, Suffix, KVHeads, HeadDim, ValuesTokenMajor)          \
  PAGED_ATTENTION_PATH_COMMIT(attention_##Format##_commit##Suffix, KVHeads, HeadDim, CacheElement, ValuesTokenMajor)
#define PAGED_ATTENTION_COMMITS(Suffix, KVHeads, HeadDim, ValuesTokenMajor)                                     \
  SPLASH_KV_FORMATS(PAGED_ATTENTION_FORMAT_COMMIT, Suffix, KVHeads, HeadDim, ValuesTokenMajor)
PAGED_ATTENTION_COMMITS(, 4, 256, false)
PAGED_ATTENTION_COMMITS(_kv2_g8, 2, 256, false)
PAGED_ATTENTION_COMMITS(_kv4_d128, 4, 128, false)
PAGED_ATTENTION_COMMITS(_kv2_d128, 2, 128, false)
PAGED_ATTENTION_COMMITS(_kv2_vt, 2, 256, true)
#undef PAGED_ATTENTION_COMMITS
#undef PAGED_ATTENTION_FORMAT_COMMIT
#undef PAGED_ATTENTION_PATH_COMMIT
