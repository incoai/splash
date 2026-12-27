#include <metal_stdlib>
using namespace metal;

// Same tile order and tie break as the independent select_history oracle.
kernel void spine_select_history(device const ushort *q,device const ushort *k,device uint *out,
                                 constant uint &position,uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float scores[2048];
  threadgroup uint ids[2048];
  for(uint base=0;base<position/4;base+=base?1536:2048){
    uint keep=base?512:0;
    for(uint i=tid+keep;i<2048;i+=256){
      uint block=base+i-keep;
      float score=0;
      if(block<position/4){
        for(uint h=0;h<4;++h){
          float dot=0;
          for(uint j=0;j<128;++j)dot=fma(as_type<float>(uint(q[h*128+j])<<16),as_type<float>(uint(k[block*128+j])<<16),dot);
          score+=max(0.f,dot);
        }
      }else score=-INFINITY;
      scores[i]=score;ids[i]=block;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint size=2;size<=2048;size*=2)for(uint d=size/2;d;d/=2){
      for(uint p=tid;p<1024;p+=256){
        uint i=2*p-(p&(d-1)),j=i+d;
        bool earlier=scores[i]>scores[j] || (scores[i]==scores[j] && ids[i]<ids[j]);
        if(earlier==bool(i&size)){
          float tmp=scores[i];scores[i]=scores[j];scores[j]=tmp;
          uint id=ids[i];ids[i]=ids[j];ids[j]=id;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  for(uint j=tid;j<512;j+=256)out[1536+j]=position-512+j;
  if(!tid){
    uint n=0;
    for(uint b=0;b<512;++b)for(uint j=0;j<4;++j){
      uint t=ids[b]*4+j;
      if(t<position-512 && n<1536)out[n++]=t;
    }
  }
}

struct SpinePage { device const uchar *planes[4]; uint token,major; };
constant float spine_mag[8]={0,.5,1,1.5,2,3,4,6};
kernel void spine_gather_nv(device const SpinePage *rows,device half *kv,device const uint *positions,
                            constant uint &n,uint i [[thread_position_in_grid]]) {
  uint pos=positions[i/1024];
  device const SpinePage &p=rows[pos/32];
  uint v=i/512%2,h=i/256%2,d=i%256,t=pos%32;
  uint j=v&&!p.major?(h*128+d/2)*32+t:(h*32+t)*128+d/2;
  uint code=(p.planes[2*v][j]>>(4*(d%2)))&15;
  uint b=p.planes[2*v+1][(h*32+t)*16+d/16];
  float m=b>=127?NAN:ldexp(float(b<8?b:8+(b&7)),b<8?-9:int(b>>3)-10);
  uint dst=v?n*512+(i/1024)*512+i%512:(i%512)*n+i/1024;
  kv[dst]=half((code&8?-m:m)*spine_mag[code&7]);
}

kernel void spine_qsa_prepare(device const float *src,device float *q,device float *kv,device float *aux,
                              constant uint &rows,uint h [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]){
  bool query=h<rows*16;
  uint j=query?h:h-rows*16,idx=query?j*512+t:rows*8192+j*256+t;
  float v=float(bfloat(src[idx]));
  if(query)aux[4560+j*512+256+t]=float(bfloat(src[idx+256]));
  else kv[3584+j*256+t]=float(bfloat(src[idx+rows*512]));
  threadgroup float2 sums[256];sums[t]=float2(v*v,0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint d=128;d;d/=2){
    if(t<d){
      float2 a=sums[t],b=sums[t+d];float s=a.x+b.x,z=s-a.x;
      float e=((a.x-(s-z))+(b.x-z))+(a.y+b.y),hi=s+e;
      sums[t]=float2(hi,e-(hi-s));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float inv=precise::divide(1.f,precise::sqrt(sums[0].x/256+1e-6f));
  (query?q:kv)[j*256+t]=float(bfloat(v*inv*(1+aux[61904+(query?0:256)+t])));
}
kernel void spine_qsa_rotate(device float *q,device float *k,device const float *aux,uint i [[thread_position_in_grid]]) {
  uint r=i/2304,h=i%2304/128,d=i%128;
  device float *p=h<16?q+(r*16+h)*256:k+(r*2+h-16)*256;
  float a=(d<32 || d>=64)?p[d]:0,b=p[d+128];
  if(d<32){float c=aux[r*64+d*2],s=aux[r*64+d*2+1],v=p[d+32];
    float u=float(bfloat(fma(v,c,a*s)));a=float(bfloat(fma(a,c,-v*s)));
    p[d+32]=h<16?float(bfloat(u*float(bfloat(1+aux[448+h*256+d+32])))):u;}
  if(h<16){
    if(d<32 || d>=64)p[d]=float(bfloat(a*float(bfloat(1+aux[448+h*256+d]))));
    p[d+128]=float(bfloat(b*float(bfloat(1+aux[448+h*256+d+128]))));
  }else if(d<32)p[d]=a;
}
kernel void spine_qsa_dot(device const half *kv,device const float *q,device float *scores,
                          constant uint &n,uint i [[thread_position_in_grid]]){
  uint h=i/n;device const half *k=kv+(h/8%2)*256*n+i%n;
  float s=0;
  for(uint j=0;j<256;++j)s=fma(q[h*256+j],float(k[j*n]),s);
  scores[i]=s/16;
}
kernel void spine_qsa_softmax(device float *scores,device float *logs,constant uint &n,
                              uint h [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]){
  threadgroup float values[2048],peaks[256];
  device float *p=scores+h*n;float peak=-INFINITY;
  for(uint j=t;j<n;j+=256){values[j]=p[j];peak=max(peak,p[j]);}
  peaks[t]=peak;threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint d=128;d;d/=2){if(t<d)peaks[t]=max(peaks[t],peaks[t+d]);threadgroup_barrier(mem_flags::mem_threadgroup);}
  peak=peaks[0];
  for(uint j=t;j<n;j+=256)values[j]=precise::exp(values[j]-peak);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if(!t){float total=0;for(uint j=0;j<n;++j)total+=values[j];peaks[0]=total;logs[h]=peak+precise::log(total);}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint j=t;j<n;j+=256)p[j]=float(bfloat(values[j]/peaks[0]));
}
kernel void spine_qsa_acc(device const half *kv,device const float *scores,device float *out,
                          constant uint &n,uint i [[thread_position_in_grid]]){
  uint h=i/256;float s=0;
  device const half *v=kv+n*512+(h/8%2)*256+i%256;
  for(uint j=0;j<n;++j)s=fma(scores[h*n+j],float(v[j*512]),s);
  out[i]=s;
}
kernel void spine_qsa_local(device const float *q,device float *data,
                            uint h [[threadgroup_position_in_grid]],uint d [[thread_index_in_threadgroup]]){
  threadgroup float weights[7];uint last=h/16,base=(h/8%2)*256;
  if(d<=last){float dot=0;for(uint j=0;j<256;++j)dot=fma(q[h*256+j],data[d*512+base+j],dot);weights[d]=dot/16;}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if(!d){
    float peak=weights[0],sum=0;for(uint j=1;j<=last;++j)peak=max(peak,weights[j]);
    for(uint j=0;j<=last;++j){weights[j]=precise::exp(weights[j]-peak);sum+=weights[j];}
    for(uint j=0;j<=last;++j)weights[j]=precise::divide(weights[j],sum);
    data[7168+h]=peak+precise::log(sum);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float val=0;for(uint j=0;j<=last;++j)val=fma(weights[j],data[3584+j*512+base+d],val);
  data[7280+h*256+d]=val;
}
inline float spine_logpair(float a,float b){return max(a,b)+precise::log(1+precise::exp(-abs(a-b)));}
kernel void spine_qsa_merge(device const float *prefix,device const float *logs,device const float *data,
                            device const float *aux,device float *merged,uint i [[thread_position_in_grid]]){
  uint h=i/256,d=i%256,r=h/16;
  float lp=logs[h],lb=data[7168+h],sink=aux[4544+h%16];
  float l=spine_logpair(lb,lp),total=spine_logpair(l,sink);
  float a=precise::exp(lb-total)*data[7280+i]+precise::exp(lp-total)*prefix[i];
  merged[i]=float(bfloat(a/(1+precise::exp(-aux[4560+h*512+256+d]))));
  if(!d){merged[28672+r*32+h%16]=1/(1+precise::exp(l-sink));merged[28672+r*32+16+h%16]=precise::tanh(.1f*l);}
}
