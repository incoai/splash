#pragma once

// Parameters of the n-gram embedding kernels (kernels/shared/ngram_embedding.metal, ops/NgramEmbedding.cpp),
// Qwen4's PLE.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/HyperConnection.h"

// The gate and the dilated convolution: `taps` taps `dilation` rows apart, whose history is the
// (taps - 1) * dilation rows before a sequence's first. With `tree` set, taps follow a row's path (VerifyTree.h);
// without, the convolution also writes the next history.
struct NgramEmbeddingParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t streams;
  uint32_t taps;
  uint32_t dilation;
  uint32_t tree;
  uint32_t sequences;
  uint32_t fold_rows;
};

static_assert(sizeof(NgramEmbeddingParams) == 32,
              "n-gram embedding parameters are 32 bytes on both sides");

// The table rows of a verify step's tokens: the hash mixes n-grams of 2 to `ngram` tokens along each row's path;
// each head takes it modulo its row count past its offset.
#define NGRAM_EMBEDDING_NONE 0xffffffffu
#define NGRAM_EMBEDDING_MAXIMUM_NGRAM 3u
#define NGRAM_EMBEDDING_MAXIMUM_HEADS 16u
struct NgramHashParams {
  uint32_t lanes;
  uint32_t rows;
  uint32_t ngram;
  uint32_t heads_per_ngram;
  uint32_t eos;
  uint32_t padding;
  uint64_t multipliers[NGRAM_EMBEDDING_MAXIMUM_NGRAM];
  uint32_t vocabularies[NGRAM_EMBEDDING_MAXIMUM_HEADS];
  uint32_t offsets[NGRAM_EMBEDDING_MAXIMUM_HEADS];
};

static_assert(sizeof(NgramHashParams) == 176,
              "n-gram hash parameters are 176 bytes on both sides");
