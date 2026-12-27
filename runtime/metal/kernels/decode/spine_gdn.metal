#include <metal_stdlib>
using namespace metal;
// Match the safe math and reduction order of the runtime Metal reference.
inline float2 tail_add(float2 a,float2 b){
  float s=a.x+b.x,z=s-a.x;
  float e=((a.x-(s-z))+(b.x-z))+(a.y+b.y);
  float hi=s+e;
  return float2(hi,e-(hi-s));
}
kernel void spine_bridge_residual(device const float *x,device const float *proj,device float *out,
    constant float &gain,uint row [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]){
  threadgroup float2 sums[256];
  float2 sum=0;
  for(uint j=t;j<2048;j+=256){float v=x[row*2048+j];sum=tail_add(sum,float2(v*v,0));}
  sums[t]=sum;threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint d=128;d;d/=2){
    if(t<d)sums[t]=tail_add(sums[t],sums[t+d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float scale=precise::sqrt(max(sums[0].x/2048,1e-30f))*gain;
  for(uint j=t;j<2048;j+=256){uint i=row*2048+j;out[i]=float(bfloat(fma(scale,proj[i],x[i])));}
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
kernel void spine_wy_hidden(device const float *h,device float *src,uint i [[thread_position_in_grid]]){
  src[6144+i]=h[i];
}
// Seven slots, eight heads. features are already BF16-rounded by spine_layer_dot7.
kernel void spine_bridge_prefix(device const float *y,device const float *p,device const float *table,
    device float *spine,device float *steering,device float *mods,device const float *previous,constant uint &recur,
    uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
  constexpr uint n=7*512;
  uint t=group/8,h=group%8,i=group*64+lane;
  threadgroup float a[7];
  if(lane<=t){
    float dot=0;
    for(uint j=0;j<64;++j)dot=fma(y[group*64+j],y[3*n+lane*512+h*64+j],dot);
    a[lane]=fma(-p[512+h],float(t-lane),dot/8);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if(!lane){
    float peak=a[0];for(uint j=1;j<=t;++j)peak=max(peak,a[j]);
    float2 sum=0;
    for(uint j=0;j<=t;++j){a[j]=bridge_exp(a[j]-peak,table+65536);sum=tail_add(sum,float2(a[j],0));}
    for(uint j=0;j<=t;++j){float q=precise::divide(a[j],sum.x);a[j]=q+precise::divide(fma(-q,sum.x,a[j])-q*sum.y,sum.x);}
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float agg=0;
  for(uint j=0;j<=t;++j)agg=fma(a[j],y[4*n+j*512+i%512],agg);
  float gate=y[n+i]+y[5*n+i]+p[i%512];
  float denom=1.f+bridge_exp(-gate,table+65536);
  float inv=precise::divide(1.f,denom);
  inv=fma(inv,fma(-inv,denom,1.f),inv);
  float u=inv*(agg+y[6*n+i]);
  if(recur)u=fma(p[520+i%512],previous[i],u);
  spine[i]=u;
  mods[i]=float(bfloat(u*(1+table[as_type<uint>(y[2*n+i])>>16])));
  steering[t*1024+i%512]=y[7*n+i];steering[t*1024+512+i%512]=float(bfloat(u));
}
kernel void spine_bridge_dot6(device const bfloat *w,device const float *x,device float *y,constant uint2 &shape,
                              uint tid [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
  uint r=tid/32;float a[6]={};
  for(uint j=lane;j<shape.x;j+=32){
    float v=float(w[r*shape.x+j]);
    for(uint s=0;s<6;++s)a[s]=fma(v,x[s*shape.x+j],a[s]);
  }
  for(uint s=0;s<6;++s){float v=simd_sum(a[s]);if(!lane)y[s*shape.y+r]=float(bfloat(v));}
}
kernel void spine_bridge_gate(device float *g,device const float *d,uint i [[thread_position_in_grid]]){
  g[i]=float(bfloat(g[i]*precise::divide(1.f,1.f+prefix_exp(-g[i]))*d[i]));
}
kernel void spine_bridge_pack(device const float *router,device const uint *core,device const uint *novel,
                              device uint *ids,device uint *counts,uint t [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]){
  ids+=t*8704;router+=t*1024;
  for(uint j=lane;j<8192;j+=256)ids[j]=core[j];
  if(lane)return;
  uint n=8192,prev=1024;
  for(uint k=0;k<2;++k){
    uint top=prev==0?1:0;
    for(uint j=0;j<1024;++j)if(j!=prev && router[j]>router[top])top=j;
    prev=top;
    for(uint j=0;j<256;++j){uint id=novel[top*256+j];if(id!=0xffffffffu)ids[n++]=id;}
  }
  counts[t]=n;while(n<8704)ids[n++]=0;
}
kernel void spine_wy_qkv(device const bfloat *qw,device const bfloat *kvw,device const float *src,
                        device const float *steer,device float *dst,uint tid [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
  uint r=tid/32;float a[10]={};
  device const bfloat *w=r<2048?qw+r*2048:kvw+(r-2048)*2048;
  for(uint j=lane;j<2048;j+=32){
    float v=float(w[j]);
    #pragma unroll
    for(uint t=0;t<10;++t){
      float h=src[t*2048+j];
      if(r<2048 && t>=3)h=float(bfloat(h+steer[(t-3)*2048+j]));
      a[t]=fma(v,h,a[t]);
    }
  }
  for(uint t=0;t<10;++t){float v=simd_sum(a[t]);if(!lane)dst[t*8192+r]=float(bfloat(v));}
}
kernel void spine_wy_soft(device const float *a,device const float *lut,device float *s,uint i [[thread_position_in_grid]]){
  if(i<32)s[i]=lut[32*65536+i];
  s[32+i]=lut[(i%32)*65536+(as_type<uint>(a[i])>>16)];
}
kernel void spine_wy_params(device const float *s,device const float *z,device const float *den,
                            device const float *table,device float *params,device float *factors,uint i [[thread_position_in_grid]]){
  params[3712+i]=den[as_type<uint>(z[i])>>16];
  if(i>=32)return;
  float decay[7];
  for(uint t=0;t<7;++t){
    uint row=t*32+i;
    decay[t]=fma(-s[i],s[32+row],t?decay[t-1]:0.f);
    params[row*16]=bridge_exp(decay[t],table);
    params[row*16+1]=precise::divide(1.f,den[as_type<uint>(s[256+row])>>16]);
    for(uint j=0;j<7;++j)factors[row*7+j]=j<=t?bridge_exp(decay[t]-decay[j],table):0.f;
  }
}
kernel void spine_wy_conv(device const float *x,device const float *conv,device const float *table,
                          device float *y,constant uint &mask,uint i [[thread_position_in_grid]]){
  uint t=i/8192,c=i%8192;float u=0;
  for(uint j=0;j<4;++j)if(t+j>=3 || (mask&(1u<<(t+j))))u=fma(x[i+j*8192],conv[4*c+j],u);
  y[i]=precise::divide(u,1+bridge_exp(-u,table));
}
kernel void spine_wy_unit(device float *y,uint i [[thread_position_in_grid]]){
  y+=(i/32)*8192+(i%32)*128;float sum=0;
  for(uint j=0;j<128;++j){volatile float square=y[j]*y[j];sum+=square;}
  float inv=precise::divide(1.f,precise::sqrt(sum+1e-6f));
  for(uint j=0;j<128;++j)y[j]*=inv;
}
kernel void spine_wy_coeff(device const float *y,device const float *factors,device float *params,uint i [[thread_position_in_grid]]){
  uint row=i/7,t=row/32,j=i%7;if(j>t)return;
  device const float *q=y+t*8192+(row%32/2)*128;
  device const float *k=y+j*8192+2048+(row%32/2)*128;
  float qk=0,kk=0;
  for(uint d=0;d<128;++d){volatile float a=q[d]*k[d],b=q[2048+d]*k[d];qk+=a;kk+=b;}
  params[row*16+2+j]=factors[i]*qk;
  if(j<t)params[row*16+9+j]=params[row*16+1]*factors[i]*kk;
}
kernel void spine_ro_gdn_front(device const float *proj,device const float *conv,device const float *table,
                      device float *y,device float *params,constant uint &n,uint i [[thread_position_in_grid]]){
  if(i<128)params[n*512+i]=conv[8192+i];
  if(i<n*32)params[i*16]=1;
  params[n*512+128+i]=1+bridge_exp(-float(bfloat(proj[(n+3)*2048+i])),table);
  if(i>=n*2048)return;
  uint t=i/2048,c=i%2048,mask=uint(conv[8320]);float v=0;
  for(uint j=0;j<4;++j)if(t+j>=3 || (mask&(1u<<(t+j))))v+=float(bfloat(proj[i+j*2048]))*conv[4*c+j];
  y[i]=precise::divide(v,1+bridge_exp(-v,table));
}
kernel void spine_ro_gdn_unit(device float *y,uint i [[thread_position_in_grid]]){
  y+=128*i;float sum=0;
  for(uint j=0;j<128;++j){volatile float square=y[j]*y[j];sum+=square;}
  float inv=precise::divide(1.f,precise::sqrt(sum+1e-6f));
  for(uint j=0;j<128;++j)y[j]*=inv;
}
kernel void spine_ro_recurrent(device const float *products,device const float *y,device const float *params,
                      device float *dst,constant uint2 &shape,uint h [[threadgroup_position_in_grid]],uint d [[thread_index_in_threadgroup]]) {
  float delta[7];threadgroup float2 squares[128];
  for(uint t=0;t<shape.x;++t){
    device const float *p=params+(t*32+h)*16;
    uint i=t*4096+h*128+d;float sum=products[i]*p[0];
    if(shape.y==8192){
      float r=fma(-products[shape.x*4096+i],p[0],y[t*8192+4096+h*128+d])*p[1];
      for(uint j=0;j<t;++j)r=fma(-p[9+j],delta[j],r);
      delta[t]=r;
      for(uint j=0;j<=t;++j)sum=fma(p[2+j],delta[j],sum);
    }
    float u=precise::divide(sum,precise::sqrt(128.f));
    squares[d]=float2(u*u,0);threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=64;j;j/=2){if(d<j)squares[d]=tail_add(squares[d],squares[d+j]);threadgroup_barrier(mem_flags::mem_threadgroup);}
    float inv=precise::divide(1.f,precise::sqrt(squares[0].x/128+1e-6f));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float *gain=params+shape.x*512;
    dst[i]=float(bfloat(precise::divide(u*inv*gain[d],gain[128+i])));
  }
}
kernel void spine_ro_state_products(device const float *cell,device const float *y,device float *out,
    constant uint2 &shape,uint i [[thread_position_in_grid]]) {
  uint d=i%4096,t=i/4096%shape.x,plane=i/(4096*shape.x);
  uint offset=t*shape.y+plane*2048+(d/256)*128;
  float sum=0;
  for(uint j=0;j<128;++j)sum=fma(float(bfloat(cell[d*128+j])),float(bfloat(y[offset+j])),sum);
  out[i]=sum;
}
kernel void spine_ro_q(device const bfloat *w,device const float *boundary,device const float *h,
                       device float *q,uint tid [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
  uint r=tid/32;float a[10]={};
  for(uint j=lane;j<2048;j+=32){
    float v=float(w[r*2048+j]);
    #pragma unroll
    for(uint s=0;s<10;++s)a[s]=fma(v,s<3?boundary[s*2048+j]:h[(s-3)*2048+j],a[s]);
  }
  for(uint s=0;s<10;++s){float v=simd_sum(a[s]);if(!lane)q[s*2048+r]=float(bfloat(v));}
}
// CLSM matches the scalar reference: reducing lane partial sums changes BF16 ties.
kernel void spine_ro_clsm(device const bfloat *w,device const float *x,device float *out,
                           constant uint2 &shape,uint i [[thread_position_in_grid]]){
  uint r=i%shape.y,s=i/shape.y;float a=0;
  for(uint j=0;j<shape.x;++j)a=fma(float(w[r*shape.x+j]),x[s*shape.x+j],a);
  out[i]=float(bfloat(a));
}
kernel void spine_ro_gate(device const float *lat,device const float *s,device const float *bias,
                          device const float *merged,device float *act,uint i [[thread_position_in_grid]]){
  #pragma clang fp contract(off)
  float sum=0;
  for(uint j=0;j<32;++j)sum+=s[i%128*32+j]*merged[28672+i/128*32+j];
  float z=lat[i]+(sum+bias[i%128]);
  act[i]=float(bfloat(precise::divide(z,1+prefix_exp(-z))));
}
kernel void spine_ro_mix(device float *mixed,device const float *go,device const float *dyn,
                         device const float *base,device const float *lut,uint i [[thread_position_in_grid]]){
  float scale=base[i%2048]+.5f*lut[as_type<uint>(dyn[i])>>16];
  mixed[i]=float(bfloat(mixed[i]+float(bfloat(go[i]*scale))));
}
