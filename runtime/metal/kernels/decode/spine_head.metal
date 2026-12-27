#include <metal_stdlib>
using namespace metal;

// Seven-row Q8_0 LM head extracted from metalHead in runtime/model/DSpine2Metal.mm.
// Vocabulary 248320, hidden width 2048, 64 blocks of (FP16 scale + 32 int8) = 34 bytes.
// Fast path is spine_head_tiles + spine_head_tiled; spine_head_ref is the untiled oracle.
// Buffers bind in declaration order (0..n-1); CommandGraph params bytes bind at index n.
// Keep the reference accumulation order and BF16 rounding under the metallib math mode.
#pragma clang fp reassociate(off)

inline uint spine_head_encode_rank(float x) {
  float v=float(bfloat(x));
  uint u=v==0?0:as_type<uint>(v)>>16;
  return u&32768?65535-u:u+32768;
}

// From head_tiles (DSpine2Metal.mm:1652-1655). Raw ushort view of packed Q8_0 rows ->
// 32-token interleaved ushort tiles. One thread per ushort, 270172160 threads total.
kernel void spine_head_tiles(device const ushort *src,device ushort *dst,uint i [[thread_position_in_grid]]){
  uint id=i/1088,j=i%1088;
  dst[(id/32*1088+j)*32+id%32]=src[i];
}

// From tiled_head (DSpine2Metal.mm:1656-1685). One thread per token id; 248320 threads.
// Buffers without AUDIT_RANK: 0=head(tiles), 1=hidden(float[depth*2048]), 2=logits(float[depth*248320]);
// depth is constant uint at buffer 3 (raw moves depth to buffer 4 when AUDIT_RANK).
// Default metallib build (no FUSED_RANK) writes raw FP32 sums; FUSED_RANK needs source compile
// with preprocessorMacros and a matching FUSED_RANK top-k consumer.
kernel void spine_head_tiled(device const ushort *head,device const float *hidden,device float *logits,
#ifdef AUDIT_RANK
                      device float *raw,
#endif
                      constant uint &depth,uint id [[thread_position_in_grid]]) {
  float sums[7]={};
  device const ushort *p=head+(id/32)*34816+id%32;
  for(uint b=0;b<64;++b,p+=544){
    float scale=float(as_type<half>(p[0]));
    for(uint j=0;j<16;++j){
      char2 pair=as_type<char2>(p[(j+1)*32]);
      float2 w=float2(bfloat2(float2(pair)*scale));
      #pragma unroll
      for(uint i=0;i<7;++i)if(i<depth){
        uint k=i*2048+b*32+j*2;
        sums[i]=fma(w.y,hidden[k+1],fma(w.x,hidden[k],sums[i]));
      }
    }
  }
  for(uint i=0;i<depth;++i){
#ifdef FUSED_RANK
#ifdef AUDIT_RANK
    raw[i*248320+id]=sums[i];
#endif
    logits[i*248320+id]=float(spine_head_encode_rank(sums[i]));
#else
    logits[i*248320+id]=sums[i];
#endif
  }
}

// From spine_head (DSpine2Metal.mm:1686-1698). Untiled oracle over raw Q8_0 bytes.
// Buffers: 0=head(raw uchar packed), 1=hidden(float[depth*2048]), 2=logits(float[depth*248320]);
// depth is constant uint at buffer 3. Always writes raw FP32 sums (no FUSED_RANK branch).
kernel void spine_head_ref(device const uchar *head,device const float *hidden,device float *logits,
                      constant uint &depth,uint id [[thread_position_in_grid]]) {
  float sums[7]={};
  for(uint b=0;b<64;++b) {
    device const uchar *p=head+id*2176+b*34;
    float scale=float(as_type<half>(ushort(uint(p[0])|(uint(p[1])<<8))));
    for(uint j=0;j<32;++j) {
      float w=float(bfloat(scale*float(as_type<char>(p[j+2]))));
      for(uint i=0;i<depth;++i) sums[i]=fma(w,hidden[i*2048+b*32+j],sums[i]);
    }
  }
  for(uint i=0;i<depth;++i) logits[i*248320+id]=sums[i];
}

kernel void spine_shortlist1024(device const float *scores,device uint *result,
    uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
  scores+=row*248320; result+=row*1024;
  threadgroup atomic_uint hist[256];
  threadgroup uint threshold,needed,ids[1024],scan[256];
  if(!lane){ threshold=0;needed=1024; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint pass=0;pass<2;++pass){
    atomic_store_explicit(hist+lane,0,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=lane;i<248320;i+=256){
      uint k=spine_head_encode_rank(scores[i]);
      if(!pass || (k&65280)==threshold) atomic_fetch_add_explicit(hist+(pass?k&255:k>>8),1,memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!lane) for(int j=255;j>=0;--j){
      uint n=atomic_load_explicit(hist+j,memory_order_relaxed);
      if(n>=needed){threshold|=uint(j)<<(pass?0:8);break;}
      needed-=n;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Contiguous stripes preserve token-id order at the cutoff.
  uint start=lane*970,higher=0,tied=0;
  for(uint i=start;i<start+970;++i){uint k=spine_head_encode_rank(scores[i]);higher+=uint(k>threshold);tied+=uint(k==threshold);}
  scan[lane]=higher+(tied<<16);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if(!lane){uint a=0,b=1024-needed;for(uint j=0;j<256;++j){uint v=scan[j];scan[j]=a|(b<<16);a+=v&65535;b=min(1024u,b+(v>>16));}}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint a=scan[lane]&65535,b=scan[lane]>>16;
  for(uint i=start;i<start+970;++i){uint k=spine_head_encode_rank(scores[i]);if(k>threshold)ids[a++]=i;else if(k==threshold && b<1024)ids[b++]=i;}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint size=2;size<=1024;size*=2)for(uint d=size/2;d;d/=2){
    for(uint p=lane;p<512;p+=256){uint i=2*p-(p&(d-1)),j=i+d,x=ids[i],y=ids[j];
      uint k=spine_head_encode_rank(scores[x]),l=spine_head_encode_rank(scores[y]);
      if((k>l || (k==l && x<y))==bool(i&size)){ids[i]=y;ids[j]=x;}}
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for(uint i=lane;i<1024;i+=256)result[i]=ids[i];
}
