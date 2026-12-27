#include <metal_stdlib>
using namespace metal;
#pragma clang fp reassociate(off)
inline float2 tail_add(float2 a,float2 b){
  float s=a.x+b.x,z=s-a.x;
  float e=((a.x-(s-z))+(b.x-z))+(a.y+b.y);
  float hi=s+e;
  return float2(hi,e-(hi-s));
}
inline float prefix_exp(float x){
  if(x < -103.f) return 0;
  float n=rint(x*1.4426950408889634f);
  float r=fma(-n,0.693145751953125f,x);
  float lo=-n*1.4286068203094172e-6f;
  float z=r+lo;
  float p=1.f/362880;
  p=fma(p,z,1.f/40320);p=fma(p,z,1.f/5040);p=fma(p,z,1.f/720);
  p=fma(p,z,1.f/120);p=fma(p,z,1.f/24);p=fma(p,z,1.f/6);p=fma(p,z,.5f);
  float2 a=tail_add(float2(1,0),float2(r,lo));
  float sq=z*z;
  float prod=sq*p;
  float correction=fma(sq,p,-prod)+fma(z,z,-sq)*p;
  return ldexp(tail_add(a,float2(prod,correction)).x,int(n));
}
inline float bridge_exp(float x,device const float *table){
  if(x < -103.f)return 0;
  if(x > 89.f)return INFINITY;
  float hi=x*table[0],lo=fma(x,table[0],-hi)+x*table[1];
  int k=int(rint(hi));
  float2 rem=tail_add(float2(hi-float(k),lo),float2(0));
  if(abs(rem.x)>.5f){int d=rem.x>0?1:-1;k+=d;rem=tail_add(rem,float2(-float(d),0));}
  float a=rem.x;
  uint i=2+2*(uint(k)&127u);
  float v=table[i];
  float b=table[258],c=table[260];
  float2 m=tail_add(float2(b,table[259]),float2(a*c,fma(a,c,-(a*c))+rem.y*c+a*table[261]));
  float delta=a*m.x;
  float e=fma(a,m.x,-delta)+a*m.y+rem.y*m.x;
  float prod=v*delta;
  float2 z=tail_add(float2(v,table[i+1]),float2(prod,fma(v,delta,-prod)+v*e+table[i+1]*delta));
  return ldexp(z.x,k>>7);
}
kernel void spine_tail_copy(device const uint *src,device uint *dst,uint i [[thread_position_in_grid]]){
  if(i<7*19970)dst[i]=src[i];
}
inline float scale16(device const uchar *p) {
  return float(as_type<half>(ushort(uint(p[0])|(uint(p[1])<<8))));
}
kernel void spine_native_chain_norm(device float *x,uint t [[thread_index_in_threadgroup]]){
  threadgroup float2 sums[256];float2 s=0;
  for(uint j=t;j<2048;j+=256){float v=x[j];s=tail_add(s,float2(v*v,0));}
  sums[t]=s;threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint d=128;d;d/=2){if(t<d)sums[t]=tail_add(sums[t],sums[t+d]);threadgroup_barrier(mem_flags::mem_threadgroup);}
  float inv=precise::divide(1.f,precise::sqrt(sums[0].x/2048+1e-6f));
  for(uint j=t;j<2048;j+=256)x[j]=float(bfloat(x[j]*inv*x[17921+j]));
}
kernel void spine_native_tail_silu(device float *a,uint i [[thread_position_in_grid]]) {
  float g=float(bfloat(a[i])); a[i]=float(bfloat(precise::divide(g,1+prefix_exp(-g))));
}
kernel void spine_native_tail_norm(device const float *x,device const float *delta,device const float *scale,
                      device float *residual,device float *dst,constant uint &last,
                      uint row [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]) {
  threadgroup float2 sums[256];
  float vals[8];float2 s=0;
  for(uint j=0;j<8;++j){
    uint i=t+256*j;
    float a=x[row*2048+i];
    if(row==0){a=float(bfloat(a+float(bfloat(delta[i]))));residual[i]=a;}
    vals[j]=a;s=tail_add(s,float2(a*a,0));
  }
  sums[t]=s;threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint d=128;d;d/=2){if(t<d)sums[t]=tail_add(sums[t],sums[t+d]);threadgroup_barrier(mem_flags::mem_threadgroup);}
  float inv=precise::divide(1.f,precise::sqrt(sums[0].x/2048+1e-6f));
  for(uint j=0;j<8;++j){uint i=row*2048+t+256*j;dst[i]=float(bfloat(vals[j]*inv*scale[last*6144+i]));}
}
kernel void spine_native_swiglu(device const float *gate,device const float *up,device float *dst,uint i [[thread_position_in_grid]]) {
  float g=float(bfloat(gate[i]));
  dst[i]=float(bfloat(g/(1.f+precise::exp(-g))*float(bfloat(up[i]))));
}
kernel void spine_native_tail_prefix(device float *y,device float *cache,device const float *bias,device const float *table,constant uint &s,uint h [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]) {
  threadgroup float weights[7];
  uint i=h*128+t;
  cache[s*4096+i]=float(bfloat(y[4096+i]));
  cache[s*4096+2048+i]=float(bfloat(y[6144+i]));
  threadgroup_barrier(mem_flags::mem_device);
  if(t<=s){
    float dot=0;
    for(uint j=h*128;j<h*128+128;++j)dot=fma(float(bfloat(y[2048+j])),cache[t*4096+j],dot);
    float denom=precise::sqrt(128.f),scaled=precise::divide(dot,denom);
    scaled+=precise::divide(fma(-scaled,denom,dot),denom);
    // Round the distance product only after subtracting it from the score.
    weights[t]=fma(-bias[h],float(s-t),scaled);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if(!t){
    float peak=weights[0];for(uint j=1;j<=s;++j)peak=max(peak,weights[j]);
    float2 sum=0;
    for(uint j=0;j<=s;++j){weights[j]=bridge_exp(weights[j]-peak,table);sum=tail_add(sum,float2(weights[j],0));}
    for(uint j=0;j<=s;++j){
      float q=precise::divide(weights[j],sum.x);
      weights[j]=q+precise::divide(fma(-q,sum.x,weights[j])-q*sum.y,sum.x);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float a=0;for(uint j=0;j<=s;++j)a=fma(weights[j],cache[j*4096+2048+i],a);
  y[8192+i]=float(bfloat(a));
}
kernel void spine_native_tail_finish(device float *y,uint i [[thread_position_in_grid]]) {
  y[10240+i]=float(bfloat(y[i]+float(bfloat(y[10240+i]))));
}
kernel void spine_native_chain_rows(device const uchar *emb,device const uchar *head,device float *x,device const float *previous,uint i [[thread_position_in_grid]]){
  uint id=x[16896]==0?as_type<uint>(x[19969]):uint(max(0.f,previous[0]));
  uint g=(i/32)%8,j=i%32;
  device const uchar *p=emb+id*1408+(i/256)*176;
  device const uchar *sc=p+4;
  uint s=g<4?sc[g]&63:(sc[g+4]&15)|((sc[g-4]>>6)<<4);
  uint m=g<4?sc[g+4]&63:(sc[g+4]>>4)|((sc[g]>>6)<<4);
  uint code=((p[48+32*(g/2)+j]>>(4*(g%2)))&15)|(((p[16+j]>>g)&1)<<4);
  float e=float(bfloat(fma(scale16(p)*s,float(code),-scale16(p+2)*m)));
  p=head+id*2176+(i/32)*34;
  x[4608+i]=e;x[6656+i]=float(bfloat(scale16(p)*float(as_type<char>(p[2+j]))));
  x[i]=float(bfloat(e-x[i]));
}
kernel void spine_native_chain_pick(device const uint *ids,device float *y,device float *winner,uint t [[thread_index_in_threadgroup]]){
  threadgroup uint winners[256];device float *scores=y+12288;
  uint best=t;for(uint j=t+256;j<1024;j+=256)if(!isfinite(scores[j]) || (isfinite(scores[best]) && scores[j]>scores[best]))best=j;
  winners[t]=best;threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint d=128;d;d/=2){if(t<d){uint a=winners[t],b=winners[t+d];if(!isfinite(scores[b]) || (isfinite(scores[a]) && (scores[b]>scores[a] || (scores[b]==scores[a] && b<a))))winners[t]=b;}threadgroup_barrier(mem_flags::mem_threadgroup);}
  if(!t)winner[0]=isfinite(scores[winners[0]])?float(ids[winners[0]]):-1.f;
}
kernel void spine_native_export_chain(device const float *p,device uint *ids,device uint *bad,constant uint2 &shape){
  uint error=0;
  for(uint i=0;i<shape.x;++i){
    bool valid=p[i]>=0 && p[i]<248320 && floor(p[i])==p[i];
    error|=uint(!valid);
    if(i<shape.y)ids[i]=valid?uint(p[i]):0;
  }
  *bad=error;
}
kernel void spine_tail_dot(device const bfloat *w,device const float *x,device float *y,constant uint &width,
    uint tid [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
  uint r=tid/32;float a=0;
  for(uint j=lane;j<width;j+=128){
    #pragma unroll
    for(uint k=0;k<4;++k)a=fma(float(w[r*width+j+k*32]),x[j+k*32],a);
  }
  float sum=simd_sum(a);if(!lane)y[r]=sum;
}
