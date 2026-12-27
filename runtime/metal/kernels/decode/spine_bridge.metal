#include <metal_stdlib>
using namespace metal;
float spine_scale16(device const uchar *p) {
  return float(as_type<half>(ushort(uint(p[0])|(uint(p[1])<<8))));
}
inline float spine_bridge_q5(device const uchar *emb,uint token,uint i){
  uint g=(i/32)%8,j=i%32;
  device const uchar *p=emb+token*1408+(i/256)*176;
  device const uchar *sc=p+4;
  uint s=g<4?sc[g]&63:(sc[g+4]&15)|((sc[g-4]>>6)<<4);
  uint m=g<4?sc[g+4]&63:(sc[g+4]>>4)|((sc[g]>>6)<<4);
  uint low=(p[48+32*(g/2)+j]>>(4*(g%2)))&15;
  uint code=low|(((p[16+j]>>g)&1)<<4);
  return float(bfloat(fma(spine_scale16(p)*s,float(code),-spine_scale16(p+2)*m)));
}
kernel void spine_bridge_prepare(device const float *aggregate,device const uchar *emb,
                                 device float *embeddings,constant uint &anchor,uint i [[thread_position_in_grid]]){
  uint row=i>>11,col=i&2047u;
  if(!row){embeddings[i]=spine_bridge_q5(emb,anchor,col);return;}
  uint src=(row-1)*4096u+col;
  float core=float(bfloat(aggregate[src]));
  embeddings[i]=float(bfloat(core+aggregate[src+2048u]));
}
kernel void spine_bridge_score(device const uchar *head,device const uint *ids,device const float *q,
                         device float *out,uint r [[thread_position_in_grid]]) {
  q+=(r/8704)*2048;
  float sum=0;
  for(uint b=0;b<64;++b) {
    device const uchar *p=head+ids[r]*2176+b*34;
    float d=spine_scale16(p);
    for(uint j=0;j<32;++j) sum=fma(float(bfloat(d*float(as_type<char>(p[2+j])))),q[b*32+j],sum);
  }
  out[r]=sum;
}
kernel void spine_bridge_softmax(device const float *scores,device float *prob,device const uint *counts,constant float &beta,
    uint row [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float tmp[256];
  uint n=counts[row]; scores+=row*8704;prob+=row*8704;
  float peak=-INFINITY;
  for(uint j=tid;j<n;j+=256){float v=beta*(j<8192?float(bfloat(scores[j])):scores[j]);prob[j]=v;peak=max(peak,v);}
  tmp[tid]=peak;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint d=128;d;d/=2){if(tid<d)tmp[tid]=max(tmp[tid],tmp[tid+d]);threadgroup_barrier(mem_flags::mem_threadgroup);}
  peak=tmp[0];float sum=0;
  for(uint j=tid;j<n;j+=256){float v=precise::exp(prob[j]-peak);prob[j]=v;sum+=v;}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tmp[tid]=sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint d=128;d;d/=2){if(tid<d)tmp[tid]+=tmp[tid+d];threadgroup_barrier(mem_flags::mem_threadgroup);}
  for(uint j=tid;j<8704;j+=256)prob[j]=j<n?float(bfloat(prob[j]/tmp[0])):0;
}
kernel void spine_bridge_embed(device const uchar *emb,device const uint *ids,device const float *prob,
                         device float *out,constant uint2 &shape,uint r [[thread_position_in_grid]]) {
  uint part=r/shape.x;
  r%=shape.x;
  uint dst=r;
  ids+=(r/4096)*8704;
  prob+=(r/4096)*8704;
  r%=4096;
  uint i=r%2048;
  float sum=0;
  uint width=(r<2048?8192:512)/shape.y;
  uint first=(r<2048?0:8192)+part*width;
  for(uint k=first;k<first+width;++k) {
    if(prob[k]==0) continue;
    float w=spine_bridge_q5(emb,ids[k],i);
    sum=fma(prob[k],w,sum);
  }
  out[dst+part*shape.x]=sum;
}
kernel void spine_bridge_reduce(device const float *parts,device float *out,constant uint2 &shape,uint i [[thread_position_in_grid]]) {
  float s=0;
  for(uint j=0;j<shape.y;++j) s+=parts[i+j*shape.x];
  out[i]=s;
}
