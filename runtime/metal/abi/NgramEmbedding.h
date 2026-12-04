#pragma once

// Parameters of the n-gram embedding kernels (kernels/shared/ngram_embedding.metal,
// ops/NgramEmbedding.cpp), the Qwen4 architecture's PLE: the hashes of each
// token's 2- to n-gram select rows of a table, whose key and value
// projections gate a value per stream of a hyper-connected residual
// (metal/abi/HyperConnection.h), added to the streams through a dilated
// convolution.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/HyperConnection.h"

// The gate (ngram_embedding_gate) of `rows` rows over `streams` streams of
// `hidden` values, and the dilated convolution (ngram_embedding_conv) of a
// command's `sequences` sequences of its `rows` rows: `taps` taps `dilation`
// rows apart, whose history is the (taps - 1) * dilation rows before a
// sequence's first. Sequence s's rows are entry s of the command's layout
// (SplashLaneRows, metal/abi/VerifyTree.h): a prompt chunk's sequences' as its
// host writes them, a verify step's lanes' as its proposer does.
// ngram_embedding_conv writes each sequence's history after its rows when
// write_history is set; ngram_embedding_history writes the history after a
// sequence's first `rows` rows, and ngram_embedding_commit the history after
// a lane's accepted path of its verify block, a row mask the GPU wrote. With
// `tree` set the convolution's sequences are verify blocks of at most 32
// rows, trees (metal/abi/VerifyTree.h) whose row's taps follow its path: the
// input `back` rows before a row is its path's row at its depth less back,
// or before the block's anchor the history's.
struct NgramEmbeddingParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t streams;
  uint32_t taps;
  uint32_t dilation;
  uint32_t write_history;
  uint32_t tree;
  uint32_t sequences;
};

static_assert(sizeof(NgramEmbeddingParams) == 32,
              "n-gram embedding parameters are 32 bytes on both sides");

// Capturing a page boundary inside a retained verify path. The QSA
// index has no partial block at this position.
struct NgramPageFoldParams {
  NgramEmbeddingParams shape;
  uint32_t path_rows;
  uint32_t pending_values;
};

// The table rows (the n-gram hash, model/Qwen4Steps.hpp qwen4PleRows) of each
// of `lanes` lanes' rows of a verify step on the GPU (ngram_embedding_hash):
// lane l's rows as the step's proposer lays them out (SplashLaneRows,
// metal/abi/VerifyTree.h), each row's from its token and the ngram - 1 tokens
// before it on its path, its tree row's parents' and then the tokens before
// the lane's first row, nearest first (NGRAM_EMBEDDING_NONE for none), and a
// row of no lane's lane 0's anchor's (metal/abi/Sampling.h
// VerifyRowsParams). The hash mixes the n-grams of 2 to `ngram` tokens, at most
// NGRAM_EMBEDDING_MAXIMUM_NGRAM, with a multiplier per n-gram position; each
// n-gram's heads_per_ngram heads take its hash modulo their row counts
// (`vocabularies`) past their `offsets`.
#define NGRAM_EMBEDDING_NONE 0xffffffffu
#define NGRAM_EMBEDDING_MAXIMUM_NGRAM 3u
#define NGRAM_EMBEDDING_MAXIMUM_HEADS 16u
struct NgramHashParams {
  uint32_t lanes;
  uint32_t ngram;
  uint32_t heads_per_ngram;
  uint32_t eos;
  uint64_t multipliers[NGRAM_EMBEDDING_MAXIMUM_NGRAM];
  uint32_t vocabularies[NGRAM_EMBEDDING_MAXIMUM_HEADS];
  uint32_t offsets[NGRAM_EMBEDDING_MAXIMUM_HEADS];
};

static_assert(sizeof(NgramHashParams) == 168,
              "n-gram hash parameters are 168 bytes on both sides");
