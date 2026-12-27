#include <metal_stdlib>
using namespace metal;

kernel void spine_fusion(device const float *taps, device const float *base, device const float *a,
                         device float *out, uint i [[thread_position_in_grid]]) {
  uint col=i%2048;
  float s=0;
  for(uint j=0;j<6;++j)s=fma(a[i/2048*6+j],taps[j*2048+col],s);
  out[i]=float(bfloat(base[col]+float(bfloat(s))));
}

// Reassociation can erase the low word and change BF16 rounding at ties.
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
inline float2 spine_sum(float2 a,float2 b){
  float s=a.x+b.x,z=s-a.x;
  float e=((a.x-(s-z))+(b.x-z))+(a.y+b.y);
  float hi=s+e;
  return float2(hi,e-(hi-s));
}
kernel void spine_entry_rms(device const float *x,device const float *scale,device float *out,
                            uint row [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]) {
  threadgroup float2 sums[256];float2 sum=0;
  for(uint i=t;i<2048;i+=256){float v=x[row*2048+i];sum=spine_sum(sum,float2(v*v,0));}
  sums[t]=sum;threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint d=128;d;d/=2){if(t<d)sums[t]=spine_sum(sums[t],sums[t+d]);threadgroup_barrier(mem_flags::mem_threadgroup);}
  float inv=precise::divide(1.f,precise::sqrt(sums[0].x/2048+1e-6f));
  for(uint i=t;i<2048;i+=256)out[row*2048+i]=float(bfloat(x[row*2048+i]*inv*scale[i]));
}
kernel void spine_tail_pack(device const float *emb,device const float *spine,device const float *hidden,
    device const float *scales,device const uint *ids,device float *out,constant uint &anchor,
    uint row [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]){
  out+=row*19970;
  threadgroup float2 sums[256];float2 sum=0;
  for(uint i=t;i<512;i+=256){float v=float(bfloat(spine[row*512+i]));sum=spine_sum(sum,float2(v*v,0));}
  sums[t]=sum;threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint d=128;d;d/=2){if(t<d)sums[t]=spine_sum(sums[t],sums[t+d]);threadgroup_barrier(mem_flags::mem_threadgroup);}
  float inv=precise::divide(1.f,precise::sqrt(sums[0].x/512+1e-6f));
  for(uint i=t;i<512;i+=256)out[2048+i]=float(bfloat(float(bfloat(spine[row*512+i]))*inv*scales[i]));
  for(uint i=t;i<2048;i+=256){
    out[i]=emb[row*2048+i];out[2560+i]=hidden[row*2048+i];
    out[4608+i]=0;out[6656+i]=0;out[17921+i]=scales[8704+i];
  }
  for(uint i=t;i<8192;i+=256)out[8704+i]=scales[512+i];
  for(uint i=t;i<1024;i+=256)out[16897+i]=as_type<float>(ids[row*1024+i]);
  if(!t){out[16896]=float(row);out[19969]=as_type<float>(anchor);}
}
kernel void spine_inject(device const bfloat *w,device const float *x,device float *y,
                         uint tid [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
  uint row=tid/32;
  float sum=0;
  for(uint j=lane;j<2048;j+=32)sum=fma(float(w[row*2048+j]),x[row/2048*2048+j],sum);
  float value=simd_sum(sum);
  if(!lane)y[row]=float(bfloat(value));
}
kernel void spine_residual(device const float *slots,device const float *first,device const float *ctx,
                           device float *hidden,constant float &rms,uint i [[thread_position_in_grid]]) {
  float v=i<2048?first[i]:float(bfloat(rms*slots[i-2048]));
  hidden[i]=float(bfloat(v+ctx[i%2048]));
}

// One SIMD group per output, matching parallel_dot's lane and reduction order.
kernel void spine_front_dot(device const bfloat *w,device const float *x,device float *y,
                            constant uint &shape,uint tid [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
  uint rows=shape&255;
  uint r=tid/32;
  float a[7]={};
  for(uint j=lane;j<2048;j+=32){
    float v=float(w[r*2048+j]);
    for(uint s=0;s<rows;++s)a[s]=fma(v,x[s*2048+j],a[s]);
  }
  uint width=r<8192?8192:512,base=r<8192?0:r<8704?8192:8704;
  if(shape&256)width=512;
  for(uint s=0;s<rows;++s){
    float value=simd_sum(a[s]);
    if(!lane)y[base*rows+s*width+r-base]=value;
  }
}
kernel void spine_qsa_steer(device const float *h,device const float *s,device float *q,device float *kv,
                            uint i [[thread_position_in_grid]]){
  q[i]=float(bfloat(h[i]+s[i]));
  kv[i]=float(bfloat(h[i]+.5f*s[i]));
}
kernel void spine_front_dot7(device const bfloat *w,device const float *x,device float *y,
                             constant uint &shape,uint tid [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
  uint r=tid/32;
  float a[7]={};
  for(uint j=lane;j<2048;j+=32){
    float v=float(w[r*2048+j]);
    #pragma unroll
    for(uint s=0;s<7;++s)a[s]=fma(v,x[s*2048+j],a[s]);
  }
  uint width=(shape&256) || r>=8192?512:8192,base=r<8192?0:r<8704?8192:8704;
  #pragma unroll
  for(uint s=0;s<7;++s){
    float value=simd_sum(a[s]);
    if(!lane)y[base*7+s*width+r-base]=value;
  }
}
kernel void spine_front_conv(device const float *x,device const float *base,device const float *coeff,
                             device float *h,uint i [[thread_position_in_grid]]) {
  uint col=i%2048,c=i/2048*512+col/16;
  float prev=i<2048?0:x[i-2048];
  h[i]=float(bfloat(fma(base[col]+float(bfloat(coeff[c])),x[i],(base[col+2048]+float(bfloat(coeff[c+128])))*prev)));
}
kernel void spine_entry_dot(device const bfloat *w [[buffer(0)]], device const float *x [[buffer(1)]],
                            device float *y [[buffer(2)]], constant uint &width [[buffer(3)]],
                            uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  uint row = tid / 32;
  float sum = 0;
  for (uint j = lane; j < width; j += 32) sum = fma(float(w[row * width + j]), x[j], sum);
  float value = simd_sum(sum);
  if (!lane) y[row] = float(bfloat(value));
}

kernel void spine_entry_silu(device float *x [[buffer(0)]], device const float *lut [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) {
  x[i] = lut[as_type<ushort>(bfloat(x[i]))];
}

kernel void spine_entry_up(device const bfloat *w [[buffer(0)]], device const float *x [[buffer(1)]],
                           device const float *input [[buffer(2)]], device float *y [[buffer(3)]],
                           constant uint &audit [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  uint base = i / 2048 * 512;
  float sum = 0;
  for (uint j = base; j < base + 512; ++j) sum = fma(x[j], float(w[j * 2048 + i % 2048]), sum);
  y[i] = input[4096 + i] + float(bfloat(sum));
  if (audit) y[12288 + i] = sum;
}
