#pragma once
#include "metal/abi/LatentExperts.h"
#include "metal/kernels/common/quant_formats.h"

// NemoChonk routed experts in the GGUF grid formats of 1 to 3 bits. A unit is
// eight consecutive weights of a row, one grid entry of the format: unit u is
// entry u & 3 of the row's group u >> 2. unit() gives its weights divided by
// their scale, elements 0..3 in a and 4..7 in b: exact in half, at most 62. The planes are the row's.
inline half4 latent_signed4(uint magnitudes, uint signs) {
  const ushort4 sign = (ushort4(ushort(signs)) << ushort4(15, 14, 13, 12)) & ushort(0x8000);
  return as_type<half4>(as_type<ushort4>(half4(as_type<uchar4>(magnitudes))) | sign);
}

struct LatentIQ2XXS {
  enum : uint { P0 = 8, P1 = 0, Meta = 2 };
  static void unit(device const uchar *p0, device const uchar *, device const uchar *m, uint u,
                   thread half4 &a, thread half4 &b, thread float &s) {
    const uint2 q = reinterpret_cast<device const uint2 *>(p0)[u >> 2];
    const uint l = u & 3u;
    const uint2 grid = as_type<uint2>(kIQ2XXSGrid[(q.x >> (8u * l)) & 0xFFu]);
    const uint sg = quant_signs7((q.y >> (7u * l)) & 127u);
    a = latent_signed4(grid.x, sg);
    b = latent_signed4(grid.y, sg >> 4);
    s = float(as_type<half>(reinterpret_cast<device const ushort *>(m)[u >> 5])) * float(1u + 2u * (q.y >> 28)) * 0.125f;
  }
  static void group(device const uchar *p0, device const uchar *, device const uchar *m, uint g,
                    thread half4 *a, thread half4 *b, thread float2 &s) {
    const uint2 q = reinterpret_cast<device const uint2 *>(p0)[g];
#pragma unroll
    for (uint l = 0; l < 4u; ++l) {
      const uint2 grid = as_type<uint2>(kIQ2XXSGrid[(q.x >> (8u * l)) & 0xFFu]);
      const uint sg = quant_signs7((q.y >> (7u * l)) & 127u);
      a[l] = latent_signed4(grid.x, sg);
      b[l] = latent_signed4(grid.y, sg >> 4);
    }
    s = float(as_type<half>(reinterpret_cast<device const ushort *>(m)[g >> 3])) * float(1u + 2u * (q.y >> 28)) * 0.125f;
  }
};

struct LatentIQ2XS {
  enum : uint { P0 = 8, P1 = 1, Meta = 2 };
  static void unit(device const uchar *p0, device const uchar *p1, device const uchar *m, uint u,
                   thread half4 &a, thread half4 &b, thread float &s) {
    const uint q = reinterpret_cast<device const ushort *>(p0)[u];
    const uint2 grid = as_type<uint2>(kIQ2XSGrid[q & 511u]);
    const uint sg = quant_signs7(q >> 9);
    a = latent_signed4(grid.x, sg);
    b = latent_signed4(grid.y, sg >> 4);
    const uint scale = (uint(p1[u >> 2]) >> (2u * (u & 2u))) & 0xFu;
    s = float(as_type<half>(reinterpret_cast<device const ushort *>(m)[u >> 5])) * float(1u + 2u * scale) * 0.125f;
  }
  static void group(device const uchar *p0, device const uchar *p1, device const uchar *m, uint g,
                    thread half4 *a, thread half4 *b, thread float2 &s) {
    const ushort4 q = reinterpret_cast<device const ushort4 *>(p0)[g];
#pragma unroll
    for (uint l = 0; l < 4u; ++l) {
      const uint2 grid = as_type<uint2>(kIQ2XSGrid[q[l] & 511u]);
      const uint sg = quant_signs7(uint(q[l]) >> 9);
      a[l] = latent_signed4(grid.x, sg);
      b[l] = latent_signed4(grid.y, sg >> 4);
    }
    const uint scales = p1[g];
    s = float(as_type<half>(reinterpret_cast<device const ushort *>(m)[g >> 3])) * 0.125f *
        float2(float(1u + 2u * (scales & 15u)), float(1u + 2u * (scales >> 4)));
  }
};

struct LatentIQ2S {
  enum : uint { P0 = 8, P1 = 2, Meta = 2 };
  static void unit(device const uchar *p0, device const uchar *p1, device const uchar *m, uint u,
                   thread half4 &a, thread half4 &b, thread float &s) {
    const uint2 q = reinterpret_cast<device const uint2 *>(p0)[u >> 2];
    const uint qh = reinterpret_cast<device const ushort *>(p1)[u >> 2], l = u & 3u;
    const uint2 grid = as_type<uint2>(kIQ2SGrid[((q.x >> (8u * l)) & 0xFFu) | ((qh >> (2u * l)) & 3u) << 8]);
    const uint sg = (q.y >> (8u * l)) & 0xFFu;
    a = latent_signed4(grid.x, sg);
    b = latent_signed4(grid.y, sg >> 4);
    const uint scale = (qh >> (8u + 2u * (u & 2u))) & 0xFu;
    s = float(as_type<half>(reinterpret_cast<device const ushort *>(m)[u >> 5])) * float(1u + 2u * scale) * 0.125f;
  }
  static void group(device const uchar *p0, device const uchar *p1, device const uchar *m, uint g,
                    thread half4 *a, thread half4 *b, thread float2 &s) {
    const uint2 q = reinterpret_cast<device const uint2 *>(p0)[g];
    const uint qh = reinterpret_cast<device const ushort *>(p1)[g];
#pragma unroll
    for (uint l = 0; l < 4u; ++l) {
      const uint2 grid = as_type<uint2>(kIQ2SGrid[((q.x >> (8u * l)) & 0xFFu) | ((qh >> (2u * l)) & 3u) << 8]);
      const uint sg = (q.y >> (8u * l)) & 0xFFu;
      a[l] = latent_signed4(grid.x, sg);
      b[l] = latent_signed4(grid.y, sg >> 4);
    }
    s = float(as_type<half>(reinterpret_cast<device const ushort *>(m)[g >> 3])) * 0.125f *
        float2(float(1u + 2u * ((qh >> 8) & 15u)), float(1u + 2u * (qh >> 12)));
  }
};

struct LatentIQ3XXS {
  enum : uint { P0 = 8, P1 = 4, Meta = 2 };
  static void unit(device const uchar *p0, device const uchar *p1, device const uchar *m, uint u,
                   thread half4 &a, thread half4 &b, thread float &s) {
    const uint q = reinterpret_cast<device const ushort *>(p0)[u];
    const uint w = reinterpret_cast<device const uint *>(p1)[u >> 2];
    const uint sg = quant_signs7((w >> (7u * (u & 3u))) & 127u);
    a = latent_signed4(kIQ3XXSGrid[q & 0xFFu], sg);
    b = latent_signed4(kIQ3XXSGrid[q >> 8], sg >> 4);
    s = float(as_type<half>(reinterpret_cast<device const ushort *>(m)[u >> 5])) * float(1u + 2u * (w >> 28)) * 0.25f;
  }
  static void group(device const uchar *p0, device const uchar *p1, device const uchar *m, uint g,
                    thread half4 *a, thread half4 *b, thread float2 &s) {
    const uint2 q = reinterpret_cast<device const uint2 *>(p0)[g];
    const uint w = reinterpret_cast<device const uint *>(p1)[g];
#pragma unroll
    for (uint l = 0; l < 4u; ++l) {
      const uint at = 16u * (l & 1u), pair = (l < 2u ? q.x : q.y) >> at;
      const uint sg = quant_signs7((w >> (7u * l)) & 127u);
      a[l] = latent_signed4(kIQ3XXSGrid[pair & 0xFFu], sg);
      b[l] = latent_signed4(kIQ3XXSGrid[(pair >> 8) & 0xFFu], sg >> 4);
    }
    s = float(as_type<half>(reinterpret_cast<device const ushort *>(m)[g >> 3])) * float(1u + 2u * (w >> 28)) * 0.25f;
  }
};

// The ternary entries of IQ1 (kIQ1SGrid holds grid value + 1, elements 0..3 in
// the low nibbles and 4..7 in the high ones), moved by a delta of 1/8.
inline void latent_iq1_unit(uint index, bool negative, thread half4 &a, thread half4 &b) {
  const uint g = kIQ1SGrid[index];
  const half base = negative ? -1.125h : -0.875h;
  a = half4(as_type<uchar4>(g & 0x0F0F0F0Fu)) + base;
  b = half4(as_type<uchar4>((g >> 4) & 0x0F0F0F0Fu)) + base;
}

struct LatentIQ1S {
  enum : uint { P0 = 4, P1 = 2, Meta = 2 };
  static void unit(device const uchar *p0, device const uchar *p1, device const uchar *m, uint u,
                   thread half4 &a, thread half4 &b, thread float &s) {
    const uint qh = reinterpret_cast<device const ushort *>(p1)[u >> 2];
    latent_iq1_unit(uint(p0[u]) | ((qh >> (3u * (u & 3u))) & 7u) << 8, (qh >> 15) != 0u, a, b);
    s = float(as_type<half>(reinterpret_cast<device const ushort *>(m)[u >> 5])) * float(1u + 2u * ((qh >> 12) & 7u));
  }
  static void group(device const uchar *p0, device const uchar *p1, device const uchar *m, uint g,
                    thread half4 *a, thread half4 *b, thread float2 &s) {
    const uint q = reinterpret_cast<device const uint *>(p0)[g], qh = reinterpret_cast<device const ushort *>(p1)[g];
#pragma unroll
    for (uint l = 0; l < 4u; ++l)
      latent_iq1_unit(((q >> (8u * l)) & 0xFFu) | ((qh >> (3u * l)) & 7u) << 8, (qh >> 15) != 0u, a[l], b[l]);
    s = float(as_type<half>(reinterpret_cast<device const ushort *>(m)[g >> 3])) * float(1u + 2u * ((qh >> 12) & 7u));
  }
};

struct LatentIQ1M {
  enum : uint { P0 = 4, P1 = 2, Meta = 8 };
  static void unit(device const uchar *p0, device const uchar *p1, device const uchar *m, uint u,
                   thread half4 &a, thread half4 &b, thread float &s) {
    const uint h = uint(reinterpret_cast<device const ushort *>(p1)[u >> 2]) >> (4u * (u & 3u));
    latent_iq1_unit(uint(p0[u]) | (h & 7u) << 8, (h & 8u) != 0u, a, b);
    const ushort4 sc = as_type<ushort4>(reinterpret_cast<device const uint2 *>(m)[u >> 5]);
    const uint4 top = uint4(sc) >> 12;
    const ushort d = ushort(top.x | top.y << 4 | top.z << 8 | top.w << 12);
    // Four 3-bit scales a halfword, one for every two entries.
    const uint k = (u >> 1) & 15u;
    s = float(as_type<half>(d)) * float(1u + 2u * ((uint(sc[k >> 2]) >> (3u * (k & 3u))) & 7u));
  }
  static void group(device const uchar *p0, device const uchar *p1, device const uchar *m, uint g,
                    thread half4 *a, thread half4 *b, thread float2 &s) {
    const uint q = reinterpret_cast<device const uint *>(p0)[g], qh = reinterpret_cast<device const ushort *>(p1)[g];
#pragma unroll
    for (uint l = 0; l < 4u; ++l) {
      const uint h = qh >> (4u * l);
      latent_iq1_unit(((q >> (8u * l)) & 0xFFu) | (h & 7u) << 8, (h & 8u) != 0u, a[l], b[l]);
    }
    const uint2 sc = reinterpret_cast<device const uint2 *>(m)[g >> 3];
    const uint d = ((sc.x >> 12) & 0xFu) | ((sc.x >> 24) & 0xF0u) | ((sc.y >> 4) & 0xF00u) | ((sc.y >> 16) & 0xF000u);
    const uint k = g & 7u, scales = ((k < 4u ? sc.x : sc.y) >> (16u * ((k >> 1) & 1u) + 6u * (k & 1u)));
    s = float(as_type<half>(ushort(d))) * float2(float(1u + 2u * (scales & 7u)), float(1u + 2u * ((scales >> 3) & 7u)));
  }
};

template <class F> struct LatentPlanes {
  device const uchar *p0, *p1, *m;
  LatentPlanes(device const uchar *slot, constant LatentSlotParams &at)
      : p0(slot + at.plane0), p1(slot + at.plane1), m(slot + at.meta) {}
  // Column `row` of the product: a row of `inputs` weights.
  LatentPlanes(LatentPlanes<F> base, uint row, uint inputs)
      : p0(base.p0 + ulong(row) * (inputs / 32u) * F::P0), p1(base.p1 + ulong(row) * (inputs / 32u) * F::P1),
        m(base.m + ulong(row) * (inputs / 256u) * F::Meta) {}
  void unit(uint u, thread half4 &a, thread half4 &b, thread float &s) const { F::unit(p0, p1, m, u, a, b, s); }
  // A whole group of 32 weights, its entries as unit()'s and the scales of its
  // first and last 16.
  void group(uint g, thread half4 *a, thread half4 *b, thread float2 &s) const { F::group(p0, p1, m, g, a, b, s); }
};
