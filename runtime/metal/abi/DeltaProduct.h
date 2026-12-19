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

#define GDP_PACKED_WIDTH 18560u
#define GDP_PACKED_Q_OFFSET 0u
#define GDP_PACKED_K_OFFSET GDP_Q
#define GDP_PACKED_V_OFFSET (GDP_Q + GDP_K)
#define GDP_PACKED_GATE_OFFSET (GDP_Q + GDP_K + GDP_V)
#define GDP_PACKED_BETA_OFFSET (GDP_PACKED_GATE_OFFSET + GDP_OUTPUT)
#define GDP_PACKED_DECAY_OFFSET (GDP_PACKED_BETA_OFFSET + GDP_HEADS * GDP_STEPS)

struct DeltaScanParams {
  uint32_t rows;
  uint32_t snapshots;
  uint32_t read_slot;
  uint32_t strength_stride;
  uint32_t strength_offset;
  uint32_t decay_stride;
  uint32_t decay_offset;
  uint32_t gate_stride;
  uint32_t gate_offset;
};

struct DeltaConvParams {
  uint32_t rows;
  uint32_t width;
  uint32_t head_width;
  float query_scale;
  uint32_t snapshots;
  uint32_t read_slot;
  uint32_t input_stride;
  uint32_t input_offset;
};

struct DeltaGateParams {
  uint32_t gate_stride;
  uint32_t gate_offset;
};

#define GDP_MAX_BATCH_LANES 8u

struct DeltaLaneMeta {
  uint32_t row_offset;
  uint32_t rows;
  uint32_t snapshots;
  uint32_t read_slot;
};

struct DeltaBatchConvParams {
  uint32_t lanes;
  float query_scale;
  DeltaLaneMeta lane[GDP_MAX_BATCH_LANES];
};

struct DeltaBatchScanParams {
  uint32_t lanes;
  DeltaLaneMeta lane[GDP_MAX_BATCH_LANES];
};
