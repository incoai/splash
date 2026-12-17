#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define GDP_HEADS 24u
#define GDP_KEY 128u
#define GDP_VALUE 64u
#define GDP_STEPS 3u
#define GDP_TAPS 4u
#define GDP_Q (GDP_HEADS * GDP_KEY)
#define GDP_K (GDP_HEADS * GDP_STEPS * GDP_KEY)
#define GDP_V (GDP_HEADS * GDP_STEPS * GDP_VALUE)
#define GDP_OUTPUT (GDP_HEADS * GDP_VALUE)

struct DeltaScanParams {
  uint32_t rows;
  uint32_t snapshots;
};

struct DeltaConvParams {
  uint32_t rows;
  uint32_t width;
  uint32_t head_width;
  float query_scale;
  uint32_t snapshots;
};
