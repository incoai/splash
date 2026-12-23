#include "metal/kernels/common/attention_sequence.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/kv_path_commit.h"

// The path commit (kernels/common/kv_path_commit.h) of the pages of each
// layout the paged attention stores.
PAGED_ATTENTION_PATH_COMMIT(attention_q8_commit, 4, 256, int8_t, false)
PAGED_ATTENTION_PATH_COMMIT(attention_q8_commit_kv2_g8, 2, 256, int8_t, false)
PAGED_ATTENTION_PATH_COMMIT(attention_bf16_commit, 4, 256, bfloat, false)
PAGED_ATTENTION_PATH_COMMIT(attention_bf16_commit_kv2_g8, 2, 256, bfloat, false)
PAGED_ATTENTION_PATH_COMMIT(attention_q8_commit_kv4_d128, 4, 128, int8_t, false)
PAGED_ATTENTION_PATH_COMMIT(attention_bf16_commit_kv4_d128, 4, 128, bfloat, false)
PAGED_ATTENTION_PATH_COMMIT(attention_q8_commit_kv2_d128, 2, 128, int8_t, false)
PAGED_ATTENTION_PATH_COMMIT(attention_bf16_commit_kv2_d128, 2, 128, bfloat, false)
PAGED_ATTENTION_PATH_COMMIT(attention_q4_commit_kv2_d128, 2, 128, SplashKvQ4, false)
PAGED_ATTENTION_PATH_COMMIT(attention_q8_commit_kv2_vt, 2, 256, int8_t, true)
PAGED_ATTENTION_PATH_COMMIT(attention_bf16_commit_kv2_vt, 2, 256, bfloat, true)
PAGED_ATTENTION_PATH_COMMIT(attention_nvfp4_commit_kv2_vt, 2, 256, SplashKvNvfp4, true)
// Gemma 4's pages, 8 KV heads of 256: its sliding layers' (the
// window pages), and its full layers' view of 2 heads of 512 in them (the
// base page, kv::Layout::pageLayout).
PAGED_ATTENTION_PATH_COMMIT(attention_q8_commit_kv8, 8, 256, int8_t, false)
PAGED_ATTENTION_PATH_COMMIT(attention_bf16_commit_kv8, 8, 256, bfloat, false)
PAGED_ATTENTION_PATH_COMMIT_VIEW(attention_q8_commit_kv2_d512_view, 2, 512, 8, 256, int8_t)
PAGED_ATTENTION_PATH_COMMIT_VIEW(attention_bf16_commit_kv2_d512_view, 2, 512, 8, 256, bfloat)
// The packed base page (kv::Layout::packedBase): both places' heads.
PAGED_ATTENTION_PATH_COMMIT_VIEW(attention_q8_commit_kv4_d512_view, 4, 512, 8, 256, int8_t)
PAGED_ATTENTION_PATH_COMMIT_VIEW(attention_bf16_commit_kv4_d512_view, 4, 512, 8, 256, bfloat)
#undef PAGED_ATTENTION_PATH_COMMIT_VIEW
#undef PAGED_ATTENTION_PATH_COMMIT
