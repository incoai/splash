// The GDN decode kernels of sixteen simdgroups a threadgroup (_sg16,
// GDN::decodeSimdgroups), gdn.metal's of eight: a library module of their
// own, so that gdn.metal's kernels, and the helpers they leave for the other
// modules' (gguf_sg::write_input), compile as they do without them.
#include "metal/kernels/common/gdn_decode.h"

#define GDN_DECODE_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, W) \
  GDN_DECODE_STATES(GDN_DECODE_KERNEL, Name##_sg16, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, 16, W)
#define GDN_DECODE_TABLE_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Layout, W) \
  GDN_DECODE_STATES(GDN_DECODE_TABLE_KERNEL, Name##_sg16, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, 16, \
                    Layout, W)
GDN_DECODE_SHAPES(GDN_DECODE_ENTRY, GDN_DECODE_TABLE_ENTRY)

#undef GDN_DECODE_ENTRY
#undef GDN_DECODE_TABLE_ENTRY
#undef GDN_DECODE_SHAPES
#undef GDN_DECODE_STATES
#undef GDN_DECODE_KERNEL
#undef GDN_DECODE_TABLE_KERNEL
#undef GDN_DECODE_BODY
#undef GDN_DECODE_THREADS
#undef GDN_DECODE_BUFFERS
