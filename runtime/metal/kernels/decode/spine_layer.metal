#include <metal_stdlib>
using namespace metal;
kernel void spine_layer_transition(device const float *src,device const float *context,device float *dst,
                                   constant uint &layer,uint i [[thread_position_in_grid]]){
  dst[i]=float(bfloat(src[i]+context[layer*2048+i%2048]));
}

// Seven rows, one SIMD group per output. Preserve the existing BF16 boundaries.
kernel void spine_layer_dot7(device const bfloat *w,device const float *x,device float *y,
                             constant uint2 &shape,uint tid [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
  uint r=tid/32;
  float a[7]={};
  for(uint j=lane;j<shape.x;j+=32){
    float v=float(w[r*shape.x+j]);
    #pragma unroll
    for(uint s=0;s<7;++s)a[s]=fma(v,x[s*shape.x+j],a[s]);
  }
  #pragma unroll
  for(uint s=0;s<7;++s){
    float v=simd_sum(a[s]);
    if(!lane)y[s*shape.y+r]=float(bfloat(v));
  }
}
kernel void spine_layer_silu(device float *x,device const float *lut,uint i [[thread_position_in_grid]]){
  x[i]=lut[as_type<uint>(x[i])>>16];
}
kernel void spine_layer_add(device const float *x,device const float *delta,device float *y,uint i [[thread_position_in_grid]]){
  y[i]=float(bfloat(x[i]+delta[i]));
}
kernel void spine_layer_swiglu(device const float *gate,device const float *up,device float *y,uint i [[thread_position_in_grid]]){
  float g=gate[i];
  y[i]=float(bfloat(g/(1.f+precise::exp(-g))*up[i]));
}
kernel void spine_layer_residual(device const float *x,device const float *base,device const float *coeff,
                                 device const float *skip,device float *y,uint i [[thread_position_in_grid]]){
  uint col=i%2048,c=i/2048*512+256+col/16;
  float prev=i<2048?0:x[i-2048];
  float v=fma(base[4096+col]+float(bfloat(coeff[c])),x[i],(base[6144+col]+float(bfloat(coeff[c+128])))*prev);
  y[i]=float(bfloat(skip[i]+float(bfloat(v))));
}
