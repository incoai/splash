#import <Metal/Metal.h>
#include <time.h>
#include "DSpine2Session.hpp"

namespace splash::model::spine_cpu {
static void submitSpine(id<MTLCommandBuffer> cmd,const char *op,const std::function<void()> *work=nullptr) {
  const bool trace=std::getenv("SPLASH_SPINE_OPS");
  auto start=std::chrono::steady_clock::now();
  const bool schedule=std::getenv("SPLASH_SPINE_SCHEDULE");
  auto clock=[](){return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-9;};
  double before=schedule?clock():0;
  [cmd commit];
  double committed=schedule?clock():0;
  // History owns a separate queue and scratch buffers. Drain before unwinding
  // so the next request cannot overwrite its mapped pages while still in use.
  auto joinStart=start;
  if(work && *work){
    try { (*work)(); } catch (...) { [cmd waitUntilCompleted];throw; }
    if(trace)joinStart=std::chrono::steady_clock::now();
  }
  [cmd waitUntilCompleted];
  if(trace && work && *work)std::fprintf(stderr,"spine_join_wait %s %.6f\n",op,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-joinStart).count());
  if(schedule){
    double done=clock();
    if(done-before>.005)std::fprintf(stderr,"slow_cmd %s commit=%.3f start=%.3f gpu=%.3f wake=%.3f\n",op,1000*(committed-before),1000*(cmd.GPUStartTime-before),1000*(cmd.GPUEndTime-cmd.GPUStartTime),1000*(done-cmd.GPUEndTime));
  }
  if (trace) {
    if(std::getenv("SPLASH_SPINE_TIMELINE"))std::fprintf(stderr,"gpu_interval %s %.9f %.9f\n",op,cmd.GPUStartTime,cmd.GPUEndTime);
    double elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    std::fprintf(stderr,"spine_cmd %s %.6f %.6f\n",op,elapsed,1000*(cmd.GPUEndTime-cmd.GPUStartTime));
  }
}
// Separate from batch scratch: overlapped GDN can overwrite that scratch.
struct QkvStorage { id<MTLBuffer> data; id<MTLBuffer> front=nil; };
decltype(QsaHistory::attendGpu) metalHistory(DeviceBytes bytes,QkvLink link) {
  static_assert(sizeof(QsaHistory::Source)==40);
  auto device=MTLCreateSystemDefaultDevice();
  auto queue=[device newCommandQueue];
  NSString *src=@R"msl(
#include <metal_stdlib>
using namespace metal;
struct Source { device const uchar *planes[4]; uint token,major; };
#ifdef COMPACT_HISTORY
typedef half KvScalar;
#else
typedef float KvScalar;
#endif
constant float mag[8]={0,.5,1,1.5,2,3,4,6};
kernel void gather_nv(device const Source *rows,device KvScalar *kv,device const uint *positions,constant uint &stride,uint i [[thread_position_in_grid]]) {
  uint pos=positions[i/1024];
  device const Source &p=rows[pos/32];
  uint v=i/512%2,h=i/256%2,d=i%256,t=pos%32;
  uint j=v&&!p.major?(h*128+d/2)*32+t:(h*32+t)*128+d/2;
  uint code=(p.planes[2*v][j]>>(4*(d%2)))&15;
  uint b=p.planes[2*v+1][(h*32+t)*16+d/16];
  float m=b>=127?NAN:ldexp(float(b<8?b:8+(b&7)),b<8?-9:int(b>>3)-10);
  uint dst=!stride?i:v?stride*512+(i/1024)*512+i%512:(i%512)*stride+i/1024;
  kv[dst]=KvScalar((code&8?-m:m)*mag[code&7]);
}
kernel void dots_kmajor(device const KvScalar *kv,device const float *q,device float *scores,constant uint &n,uint i [[thread_position_in_grid]]) {
  uint h=i/n;device const KvScalar *k=kv+(h/8%2)*256*n+i%n;
  float s=0;
  for(uint j=0;j<256;++j)s=fma(q[h*256+j],float(k[j*n]),s);
  scores[i]=s/16;
}
kernel void acc_kmajor(device const KvScalar *kv,device const float *scores,device float *out,constant uint &n,uint i [[thread_position_in_grid]]){
  uint h=i/256;float s=0;
  device const KvScalar *v=kv+n*512+(h/8%2)*256+i%256;
  for(uint j=0;j<n;++j)s=fma(scores[h*n+j],float(v[j*512]),s);
  out[i]=s;
}
kernel void dots(device const float *kv,device const float *q,device float *scores,constant uint &n,uint i [[thread_position_in_grid]]) {
  uint h=i/n;
  float s=0;
  for(uint j=0;j<256;++j) s=fma(q[h*256+j],kv[(i%n)*1024+(h/8%2)*256+j],s);
  scores[i]=s/16;
}
kernel void normalize_block(device float *scores,device float *logs,constant uint &n,uint h [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]) {
  threadgroup float values[2048],peaks[256];
  device float *p=scores+h*n;float peak=-INFINITY;
  for(uint j=t;j<n;j+=256){values[j]=p[j];peak=max(peak,p[j]);}
  peaks[t]=peak;threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint d=128;d;d/=2){if(t<d)peaks[t]=max(peaks[t],peaks[t+d]);threadgroup_barrier(mem_flags::mem_threadgroup);}
  peak=peaks[0];
  for(uint j=t;j<n;j+=256)values[j]=precise::exp(values[j]-peak);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Keep the original order at the BF16 rounding boundary.
  if(!t){float total=0;for(uint j=0;j<n;++j)total+=values[j];peaks[0]=total;logs[h]=peak+precise::log(total);}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint j=t;j<n;j+=256)p[j]=float(bfloat(values[j]/peaks[0]));
}
kernel void normalize_scores(device float *scores,device float *logs,constant uint &n,uint h [[thread_position_in_grid]]) {
  device float *p=scores+h*n;
  float peak=-INFINITY,total=0;
  for(uint j=0;j<n;++j) peak=max(peak,p[j]);
  for(uint j=0;j<n;++j) { p[j]=precise::exp(p[j]-peak); total+=p[j]; }
  for(uint j=0;j<n;++j) p[j]=float(bfloat(p[j]/total));
  logs[h]=peak+precise::log(total);
}
kernel void prepare_qsa(device const float *src,device float *q,device float *kv,device float *aux,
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
kernel void rotate_qsa(device float *q,device float *k,device const float *aux,uint i [[thread_position_in_grid]]) {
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
inline float logpair(float a,float b){return max(a,b)+precise::log(1+precise::exp(-abs(a-b)));}
kernel void combine_qsa(device const float *prefix,device const float *logs,device float *local,device const float *aux,device float *merged,uint i [[thread_position_in_grid]]){
  uint h=i/256,d=i%256,r=h/16;
  float lp=logs[h],lb=local[7168+h],sink=aux[4544+h%16];
  float l=logpair(lb,lp),all=logpair(l,sink);
  float a=precise::exp(lb-all)*local[7280+i]+precise::exp(lp-all)*prefix[i];
  merged[i]=float(bfloat(a/(1+precise::exp(-aux[4560+h*512+256+d]))));
  if(!d){merged[28672+r*32+h%16]=1/(1+precise::exp(l-sink));merged[28672+r*32+16+h%16]=precise::tanh(.1f*l);}
}
kernel void local_qsa(device const float *q,device const float *k,device const float *v,device float *logs,device float *out,
                      uint h [[threadgroup_position_in_grid]],uint d [[thread_index_in_threadgroup]]) {
  threadgroup float weights[7];uint last=h/16,base=(h/8%2)*256;
  if(d<=last){float dot=0;for(uint j=0;j<256;++j)dot=fma(q[h*256+j],k[d*512+base+j],dot);weights[d]=dot/16;}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if(!d){
    float peak=weights[0],sum=0;for(uint j=1;j<=last;++j)peak=max(peak,weights[j]);
    for(uint j=0;j<=last;++j){weights[j]=precise::exp(weights[j]-peak);sum+=weights[j];}
    for(uint j=0;j<=last;++j)weights[j]=precise::divide(weights[j],sum);
    logs[h]=peak+precise::log(sum);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float val=0;for(uint j=0;j<=last;++j)val=fma(weights[j],v[j*512+base+d],val);
  out[h*256+d]=val;
}
kernel void accumulate_v(device const float *kv,device const float *scores,device float *out,constant uint &n,uint i [[thread_position_in_grid]]) {
  uint h=i/256;
  float s=0;
  for(uint j=0;j<n;++j) s=fma(scores[h*n+j],kv[j*1024+512+(h/8%2)*256+i%256],s);
  out[i]=s;
}
)msl";
  NSError *err=nil;
  auto opts=[MTLCompileOptions new]; opts.mathMode=MTLMathModeSafe;
  const bool compact=std::getenv("SPLASH_SPINE_KMAJOR") && std::getenv("SPLASH_SPINE_COMPACT_HISTORY");
  if(compact)opts.preprocessorMacros=@{@"COMPACT_HISTORY":@1};
  auto lib=[device newLibraryWithSource:src options:opts error:&err];
  if (!lib) throw std::runtime_error(err.localizedDescription.UTF8String);
  auto pipeline=[&](NSString *name){
    NSError *error=nil;
    auto p=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
    if (!p) throw std::runtime_error(error.localizedDescription.UTF8String);
    return p;
  };
  const bool kmajor=std::getenv("SPLASH_SPINE_KMAJOR");
  auto blockSoft=pipeline(@"normalize_block");
  auto gather=pipeline(@"gather_nv"),dot=pipeline(kmajor?@"dots_kmajor":@"dots"),soft=pipeline(@"normalize_scores"),acc=pipeline(kmajor?@"acc_kmajor":@"accumulate_v");
  auto alloc=[&](size_t n){
    auto b=[device newBufferWithLength:n options:MTLResourceStorageModeShared];
    if (!b) throw std::bad_alloc();
    *bytes+=b.allocatedSize;
    return b;
  };
  const unsigned pages=historyLimit()/32;
  auto rows=alloc(pages*40),kv=alloc(2048*1024*(compact?2:4)),q=alloc(112*256*4),scores=alloc(112*2048*4),logs=alloc(112*4),out=alloc(112*256*4);
  auto positions=alloc(2048*4);
  auto local=pipeline(@"local_qsa");
  auto rotate=pipeline(@"rotate_qsa"),combine=pipeline(@"combine_qsa");
  auto prep=pipeline(@"prepare_qsa");
  auto aux=alloc((4560+7*8192+512)*4);
  const bool useLocal=std::getenv("SPLASH_SPINE_LOCAL_GPU");
  auto localData=alloc((7*1024+112+112*256)*4);
  return [=](const QsaHistory &hist,View queries,Row &lse,Row &prefix,View k,View v,Row &localLogs,Row &localValues,QsaFusion *fusion) {
    @autoreleasepool {
      if (hist.sources.empty() || hist.sources.size()>pages || queries.size()>112*256 || queries.size()%256)
        throw std::invalid_argument("QSA GPU shape");
      if (!hist.encodeIndex && (hist.positions.empty() || hist.positions.size()>2048 || *std::max_element(hist.positions.begin(),hist.positions.end())/32>=hist.sources.size())) throw std::invalid_argument("invalid QSA positions");
      unsigned n=hist.encodeIndex?2048:hist.positions.size(), heads=queries.size()/256;
      auto native=(__bridge id<MTLBuffer>)hist.nativeKv;
      const bool auditNative=native && (std::getenv("SPLASH_SPINE_CHECK_HISTORY") || std::getenv("SPLASH_SPINE_CHECK_INDEX"));
      if(native && (!compact || !kmajor || !hist.nativePositions || native.length<n*2048))throw std::logic_error("native KV layout");
      const auto &attention=hist.nativeAttention;
      auto activeKv=native && !auditNative?native:kv;
      if(std::getenv("SPLASH_SPINE_COSTS"))std::fprintf(stderr,"history_cost %u %u\n",n,heads);
      if(!native || auditNative){
        std::memcpy(rows.contents,hist.sources.data(),hist.sources.size()*40);
        if (!hist.encodeIndex) std::memcpy(positions.contents,hist.positions.data(),n*4);
      }
      const bool direct=fusion && !fusion->qn.empty();
      if(direct)heads=fusion->angles.size()/64*16;
      auto consumeNative=[&]{
        auto data=attention.merged.data();
        fusion->heads.assign(data,data+heads*256);
        fusion->stats.assign(data+28672,data+28672+heads*2);
        if(hist.guided.buffer && std::getenv("SPLASH_SPINE_TRACE_CONTEXT")){
          if(!auditNative)std::fprintf(stderr,"spine_fifth_qkv fast\n");
          std::fprintf(stderr,"spine_fifth_attn %s\n",auditNative?"strict":"fast");
        }
        if(std::getenv("SPLASH_SPINE_TRACE_CONTEXT"))std::fprintf(stderr,"spine_native_qsa rows=%u audit=%d\n",attention.rows,int(auditNative));
      };
      if(attention.rows){
        const bool guided=hist.guided.buffer && link && !link->front && attention.rows==7 && hist.guided.audit==auditNative;
        if(!native || !direct || !link || (hist.guided.buffer?!guided:(!link->front && !(auditNative && !hist.nativeInput.empty()))) || attention.rows*16!=heads || fusion->parallelWork)
          throw std::logic_error("native QSA handoff");
        if(auditNative && !std::equal(attention.angles.begin(),attention.angles.end(),fusion->angles.begin(),fusion->angles.end()))
          throw std::logic_error("native QSA RoPE input angles mismatch");
        if(!auditNative){
          if(!queries.empty())throw std::logic_error("native QSA audit requires history checks");
          link->front=nil;
          consumeNative();
          if(std::getenv("SPLASH_SPINE_TRACE_CONTEXT"))std::fprintf(stderr,"%sspine_native_gather indexed=%d n=%u audit=0\n",guided?"":"spine_front_consumed\n",int(bool(hist.encodeIndex)),n);
          return;
        }
      }
      if(!direct)std::memcpy(q.contents,queries.data(),queries.size_bytes());
      auto cmd=[queue commandBuffer]; auto enc=[cmd computeCommandEncoder];
      if(!native || auditNative){
        for (auto resource:hist.resources) [enc useResource:(__bridge id<MTLBuffer>)resource usage:MTLResourceUsageRead];
        if (hist.encodeIndex) hist.encodeIndex((__bridge void *)enc,(__bridge void *)positions,hist);
      }
      auto run=[&](id<MTLComputePipelineState> p,unsigned count,std::initializer_list<id<MTLBuffer>> args){
        [enc setComputePipelineState:p];
        unsigned i=0;
        for (auto b:args) [enc setBuffer:b offset:0 atIndex:i++];
        unsigned param=p==gather && !kmajor?0:n;
        [enc setBytes:&param length:4 atIndex:i];
        [enc dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
      };
      if(fusion){
        auto a=static_cast<float *>(aux.contents);
        std::copy(fusion->angles.begin(),fusion->angles.end(),a);std::copy(fusion->scale.begin(),fusion->scale.end(),a+448);
        std::copy(fusion->sink.begin(),fusion->sink.end(),a+4544);
        if(direct){
          if(!link || fusion->qn.size()!=256 || fusion->kn.size()!=256)throw std::invalid_argument("QKV link");
          std::copy_n(fusion->qn.begin(),256,a+61904);std::copy_n(fusion->kn.begin(),256,a+62160);
          unsigned count=heads/16;
          auto source=link->front?link->front:link->data;
          if(hist.guided.buffer){
            if(link->front || count!=7)throw std::logic_error("guided QKV handoff");
            if(!hist.guided.audit)source=(__bridge id<MTLBuffer>)hist.guided.buffer;
            if(std::getenv("SPLASH_SPINE_TRACE_CONTEXT"))std::fprintf(stderr,"spine_fifth_qkv %s\n",hist.guided.audit?"strict":"fast");
          }
          [enc setComputePipelineState:prep];[enc setBuffer:source offset:0 atIndex:0];[enc setBuffer:q offset:0 atIndex:1];
          if(link->front){
            link->front=nil;
            if(std::getenv("SPLASH_SPINE_TRACE_CONTEXT"))std::fprintf(stderr,"spine_front_consumed\n");
          }
          [enc setBuffer:localData offset:0 atIndex:2];[enc setBuffer:aux offset:0 atIndex:3];[enc setBytes:&count length:4 atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(count*18,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        }else{
          std::copy(fusion->qg.begin(),fusion->qg.end(),a+4560);
          std::memcpy(localData.contents,k.data(),k.size_bytes());
        }
        [enc setComputePipelineState:rotate];[enc setBuffer:q offset:0 atIndex:0];[enc setBuffer:localData offset:0 atIndex:1];[enc setBuffer:aux offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(heads/16*2304,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
      }
      if(!native || auditNative)run(gather,n*1024,{rows,kv,positions});
      run(dot,n*heads,{activeKv,q,scores});
      if(kmajor && n>=256){
        [enc setComputePipelineState:blockSoft];[enc setBuffer:scores offset:0 atIndex:0];[enc setBuffer:logs offset:0 atIndex:1];
        [enc setBytes:&n length:4 atIndex:2];[enc dispatchThreadgroups:MTLSizeMake(heads,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
      }else run(soft,heads,{scores,logs});
      run(acc,heads*256,{activeKv,scores,out});
      if(useLocal || fusion){
        if(!heads || heads%16 || (!direct && (k.size()!=heads*32 || v.size()!=k.size())))throw std::invalid_argument("local QSA shape");
        auto base=static_cast<float *>(localData.contents);
        if(!fusion)std::copy(k.begin(),k.end(),base);
        if(!direct)std::copy(v.begin(),v.end(),base+3584);
        [enc setComputePipelineState:local];[enc setBuffer:q offset:0 atIndex:0];
        unsigned offsets[]={0,3584,7168,7280};
        for(unsigned i=0;i<4;++i)[enc setBuffer:localData offset:offsets[i]*4 atIndex:i+1];
        [enc dispatchThreadgroups:MTLSizeMake(heads,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
      }
      if(fusion){
        [enc setComputePipelineState:combine];[enc setBuffer:out offset:0 atIndex:0];[enc setBuffer:logs offset:0 atIndex:1];[enc setBuffer:localData offset:0 atIndex:2];[enc setBuffer:aux offset:0 atIndex:3];
        [enc setBuffer:scores offset:0 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(heads*256,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
      }
      [enc endEncoding]; submitSpine(cmd,fusion && fusion->parallelWork?"history_join":"history",fusion?&fusion->parallelWork:nullptr);
      if (cmd.status!=MTLCommandBufferStatusCompleted) throw std::runtime_error("QSA GPU dispatch failed");
      if(auditNative){
        if(std::memcmp(hist.nativePositions,positions.contents,n*4))throw std::runtime_error("native index order mismatch");
        if(std::memcmp(native.contents,kv.contents,n*2048))throw std::runtime_error("native compact KV mismatch");
      }
      if(native && std::getenv("SPLASH_SPINE_TRACE_CONTEXT"))std::fprintf(stderr,"spine_native_gather indexed=%d n=%u audit=%d\n",int(bool(hist.encodeIndex)),n,int(auditNative));
      if(fusion){
        auto data=static_cast<const float *>(scores.contents),stats=data+28672;
        auto checkRotation=[](View ref,const void *ptr,const char *name){
          auto got=static_cast<const float *>(ptr);
          for(size_t i=0;i<ref.size();++i)if(ref[i]!=got[i])throw std::runtime_error(std::string(name)+" RoPE mismatch "+std::to_string(i)+" "+std::to_string(ref[i])+" / "+std::to_string(got[i]));
        };
        checkRotation(fusion->expectedQ,q.contents,"Q");checkRotation(fusion->expectedK,localData.contents,"K");
        fusion->heads.assign(data,data+heads*256);fusion->stats.assign(stats,stats+heads*2);
        if(attention.rows){
          auto compare=[](const char *stage,View got,const void *expected,size_t count){
            auto ref=static_cast<const float *>(expected);
            for(size_t i=0;i<count;++i)if(!std::isfinite(got[i]) || got[i]!=ref[i])
              throw std::runtime_error(std::string("native QSA mismatch ")+stage+" "+std::to_string(i)+" "+std::to_string(got[i])+" / "+std::to_string(ref[i]));
          };
          auto loc=static_cast<const float *>(localData.contents);
          compare("Q",attention.query,q.contents,heads*256);
          compare("K",attention.localData,loc,heads*32);
          compare("V",attention.localData.subspan(3584),loc+3584,heads*32);
          compare("LSE",attention.logs,logs.contents,heads);
          compare("prefix",attention.prefix,out.contents,heads*256);
          compare("local LSE",attention.localData.subspan(7168),loc+7168,heads);
          compare("local values",attention.localData.subspan(7280),loc+7280,heads*256);
          compare("heads",attention.merged,data,heads*256);
          compare("stats",attention.merged.subspan(28672),stats,heads*2);
          consumeNative();
        }
        if(direct && queries.empty() && hist.keys.empty() && (!hist.encodeIndex || hist.positions.empty()))return;
        if(!std::getenv("SPLASH_SPINE_CHECK_LOCAL") && hist.keys.empty() && hist.positions.empty())return;
      }
      if(useLocal || fusion){
        auto base=static_cast<const float *>(localData.contents);
        localLogs.assign(base+7168,base+7168+heads);localValues.assign(base+7280,base+7280+queries.size());
      }
      if (hist.encodeIndex && !hist.positions.empty() && !std::equal(hist.positions.begin(),hist.positions.end(),static_cast<const unsigned *>(positions.contents)))
        throw std::runtime_error("combined index mismatch");
      if (!hist.keys.empty()) {
        auto data=[&](size_t j){return compact?float(static_cast<const _Float16 *>(kv.contents)[j]):static_cast<const float *>(kv.contents)[j];};
        if(hist.keys.size()!=n*512 || hist.values.size()!=n*512)throw std::runtime_error("history audit dimensions");
        for (size_t i=0;i<n*512;++i) {
          size_t j=i/512*1024+i%512;
          if (data(kmajor?(i%512)*n+i/512:j)!=hist.keys[i] || data(kmajor?n*512+i:j+512)!=hist.values[i]) throw std::runtime_error("NVFP4 gather mismatch");
        }
      }
      lse.resize(heads); prefix.resize(queries.size());
      std::memcpy(lse.data(),logs.contents,heads*4);
      std::memcpy(prefix.data(),out.contents,queries.size_bytes());
    }
  };
}
IndexSelect metalIndex(DeviceBytes bytes,decltype(QsaHistory::encodeIndex) &encode) {
  auto device=MTLCreateSystemDefaultDevice();
  auto queue=[device newCommandQueue];
  NSString *src=@R"msl(
#include <metal_stdlib>
using namespace metal;
kernel void select_history(device const ushort *q,device const ushort *k,device uint *out,
                           constant uint &position,uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float scores[2048];
  threadgroup uint ids[2048];
  // Retain the best 512 across tiles. A discarded block cannot enter the global top 512.
  for(uint base=0;base<position/4;base+=base?1536:2048){
  uint keep=base?512:0;
  for(uint i=tid+keep;i<2048;i+=256) {
    uint block=base+i-keep;
    float score=0;
    if(block<position/4) {
      for(uint h=0;h<4;++h) {
        float dot=0;
        for(uint j=0;j<128;++j) dot=fma(as_type<float>(uint(q[h*128+j])<<16),as_type<float>(uint(k[block*128+j])<<16),dot);
        score+=max(0.f,dot);
      }
    } else score=-INFINITY;
    scores[i]=score; ids[i]=block;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint size=2;size<=2048;size*=2) for(uint d=size/2;d;d/=2) {
    for(uint p=tid;p<1024;p+=256) {
      uint i=2*p-(p&(d-1)),j=i+d;
      bool earlier=scores[i]>scores[j] || (scores[i]==scores[j] && ids[i]<ids[j]);
      if(earlier==bool(i&size)) {
        float tmp=scores[i];scores[i]=scores[j];scores[j]=tmp;
        uint id=ids[i];ids[i]=ids[j];ids[j]=id;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  }
  for(uint j=tid;j<512;j+=256) out[1536+j]=position-512+j;
  if(!tid) {
    uint n=0;
    for(uint b=0;b<512;++b) for(uint j=0;j<4;++j) {
      uint t=ids[b]*4+j;
      if(t<position-512 && n<1536) out[n++]=t;
    }
  }
}
)msl";
  NSError *err=nil;
  auto opts=[MTLCompileOptions new];
  opts.mathMode=MTLMathModeSafe;
  auto lib=[device newLibraryWithSource:src options:opts error:&err];
  if (!lib) throw std::runtime_error(err.localizedDescription.UTF8String);
  auto pipeline=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"select_history"] error:&err];
  if (!pipeline) throw std::runtime_error(err.localizedDescription.UTF8String);
  const unsigned limit=historyLimit();
  auto keys=[device newBufferWithLength:limit/4*256 options:MTLResourceStorageModeShared];
  auto output=[device newBufferWithLength:2048*4 options:MTLResourceStorageModeShared];
  if (!keys || !output || !queue) throw std::bad_alloc();
  *bytes+=keys.allocatedSize+output.allocatedSize;
  encode=[=](void *encoder,void *dst,const QsaHistory &hist) {
    auto enc=(__bridge id<MTLComputeCommandEncoder>)encoder;
    unsigned pos=hist.indexPosition;
    if (pos<=2048 || pos>limit || hist.indexKeys.size()!=pos/4*128 || hist.indexQuery.size()!=512 || hist.sources.size()!=(pos+31)/32)
      throw std::invalid_argument("combined index dimensions");
    std::memcpy(keys.contents,hist.indexKeys.data(),hist.indexKeys.size()*2);
    [enc setComputePipelineState:pipeline];
    [enc setBytes:hist.indexQuery.data() length:1024 atIndex:0];
    [enc setBuffer:keys offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)dst offset:0 atIndex:2];
    [enc setBytes:&pos length:4 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
  };
  return [=](const uint16_t *q,std::span<const uint16_t> k,unsigned pos) {
    @autoreleasepool {
      if (pos<=2048 || pos>limit || k.size()!=pos/4*128) throw std::invalid_argument("index size");
      std::memcpy(keys.contents,k.data(),k.size_bytes());
      auto cmd=[queue commandBuffer];
      auto enc=[cmd computeCommandEncoder];
      [enc setComputePipelineState:pipeline];
      [enc setBytes:q length:1024 atIndex:0];
      [enc setBuffer:keys offset:0 atIndex:1];
      [enc setBuffer:output offset:0 atIndex:2];
      [enc setBytes:&pos length:4 atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
      [enc endEncoding]; submitSpine(cmd,"index");
      if (cmd.status!=MTLCommandBufferStatusCompleted) throw std::runtime_error("index dispatch failed");
      auto p=static_cast<const unsigned *>(output.contents);
      return std::vector<unsigned>(p,p+1536);
    }
  };
}
DSpine2Weights::Batch metalBatch(DeviceBytes allocated,DSpine2Weights::TailScore scoreTail,DSpine2Weights::StateRead &read,DSpine2Weights::GdnGraph &gdn,QkvLink &link,std::shared_ptr<ChainSink> sink) {
  auto device=MTLCreateSystemDefaultDevice();
  auto queue=[device newCommandQueue];
  NSString *src=@R"msl(
#include <metal_stdlib>
using namespace metal;
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
kernel void slot_silu(device float *x,device const float *lut,uint i [[thread_position_in_grid]]){
  x[i]=lut[as_type<ushort>(bfloat(x[i]))];
}
kernel void slot_up(device const bfloat *w,device const float *x,device float *y,device const float *embed,constant uint &mode,uint i [[thread_position_in_grid]]){
  uint base=(i/2048)*512;
  float sum=0;
  for(uint r=0;r<512;++r)sum=fma(x[base+r],float(w[(base+r)*2048+i%2048]),sum);
  y[i]=mode?embed[i]+float(bfloat(sum)):sum;
  if(mode==2)y[12288+i]=sum;
}
kernel void pad_mlp(device const float *x,device bfloat *y,constant uint &n,uint i [[thread_position_in_grid]]){
  y[i]=i<n?bfloat(x[i]):bfloat(0.f);
}
kernel void tile8(device bfloat *w,device bfloat *x,device float *y,constant uint2 &dim,uint g [[threadgroup_position_in_grid]]){
 constexpr auto desc=matmul2d_descriptor(8,16,64,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
 matmul2d<desc,execution_simdgroup> op;
 array<int,2> stride{1,int(dim.x)};
 auto a=tensor(x,extents<int,64,8>(),stride);
 auto b=tensor(w,extents<int,64,16>(),stride);
 auto c=op.get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
 for(uint i=0;i<c.get_capacity();++i)c[i]=0;
 for(uint j=0;j<dim.x;j+=64){
   auto l=tensor(x+j,extents<int,64,8>(),stride);
   auto r=tensor(w+g*16*dim.x+j,extents<int,64,16>(),stride);
   op.run(l,r,c);
 }
 c.store(tensor(y+g*16,extents<int,16,8>(),array<int,2>{1,int(dim.y)}));
}
// The two reduction orders can straddle BF16 rounding boundaries. Until a
// cheaper exact bound is available, verify every element before SwiGLU.
kernel void reconcile_tile(device const float *ref,device float *tile,device atomic_uint *changed,uint i [[thread_position_in_grid]]){
  if(as_type<ushort>(bfloat(ref[i]))!=as_type<ushort>(bfloat(tile[i]))){
    tile[i]=ref[i];atomic_fetch_add_explicit(changed,1u,memory_order_relaxed);
  }
}
inline float2 tail_add(float2 a,float2 b);
kernel void chain_norm(device float *x,uint t [[thread_index_in_threadgroup]]){
  threadgroup float2 sums[256];float2 s=0;
  for(uint j=t;j<2048;j+=256){float v=x[j];s=tail_add(s,float2(v*v,0));}
  sums[t]=s;threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint d=128;d;d/=2){if(t<d)sums[t]=tail_add(sums[t],sums[t+d]);threadgroup_barrier(mem_flags::mem_threadgroup);}
  float inv=precise::divide(1.f,precise::sqrt(sums[0].x/2048+1e-6f));
  for(uint j=t;j<2048;j+=256)x[j]=float(bfloat(x[j]*inv*x[17921+j]));
}
kernel void recurrent(device const float *products,device const float *y,device const float *params,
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
kernel void state_products(device const float *cell,device const float *y,device float *out,
    constant uint2 &shape,uint i [[thread_position_in_grid]]) {
  uint d=i%4096,t=i/4096%shape.x,plane=i/(4096*shape.x);
  uint offset=t*shape.y+plane*2048+(d/256)*128;
  float sum=0;
  for(uint j=0;j<128;++j)sum=fma(float(bfloat(cell[d*128+j])),float(bfloat(y[offset+j])),sum);
  out[i]=sum;
}
// Reduce by ln(2) in two parts, preserving the low bits before exponentiation.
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
kernel void bridge_mix(device float *a,device const float *x,constant uint &width,uint i [[thread_position_in_grid]]){
  if(!width){a[i]=float(bfloat(x[i]+float(bfloat(a[i]))));return;}
  float g=float(bfloat(a[i])),v=float(bfloat(a[width+i]));
  a[i]=float(bfloat(g*precise::divide(1.f,1.f+prefix_exp(-g))*v));
}
// Match the host expf reduction on a 1/128 log2 grid. Keep the residual
// and table low parts until the final FP32 rounding of recurrent gates.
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
kernel void gdn_front(device const float *proj,device const float *conv,device const float *table,
                      device float *y,device float *params,constant uint &n,uint i [[thread_position_in_grid]]){
  if(i<128)params[n*512+i]=conv[8192+i];
  if(i<n*32)params[i*16]=1;
  params[n*512+128+i]=1+bridge_exp(-float(bfloat(proj[(n+3)*2048+i])),table);
  if(i>=n*2048)return;
  uint t=i/2048,c=i%2048,mask=uint(conv[8320]);float v=0;
  for(uint j=0;j<4;++j)if(t+j>=3 || (mask&(1u<<(t+j))))v+=float(bfloat(proj[i+j*2048]))*conv[4*c+j];
  y[i]=precise::divide(v,1+bridge_exp(-v,table));
}
kernel void gdn_unit(device float *y,uint i [[thread_position_in_grid]]){
  y+=128*i;float sum=0;
  for(uint j=0;j<128;++j){volatile float square=y[j]*y[j];sum+=square;}
  float inv=precise::divide(1.f,precise::sqrt(sum+1e-6f));
  for(uint j=0;j<128;++j)y[j]*=inv;
}
kernel void bridge_end(device float *y,device float *x,device const float *table,constant uint &n,
                     uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
  uint t=group/8,h=group%8,i=group*64+lane;
  device const float *p=x+8*n;
  threadgroup float a[7];
  if(lane<=t){
    float dot=0;
    for(uint j=0;j<64;++j)dot=fma(float(bfloat(y[group*64+j])),float(bfloat(y[3*n+lane*512+h*64+j])),dot);
    a[lane]=fma(-p[1024+h],float(t-lane),dot/8);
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
  for(uint j=0;j<=t;++j)agg=fma(a[j],float(bfloat(y[4*n+j*512+i%512])),agg);
  float gate=float(bfloat(y[n+i]))+float(bfloat(y[5*n+i]))+p[i%512];
  float denom=1.f+bridge_exp(-gate,table+65536);
  float inv=precise::divide(1.f,denom);
  inv=fma(inv,fma(-inv,denom,1.f),inv);
  float u=inv*(agg+float(bfloat(y[6*n+i])));
  u=fma(p[512+i%512],p[1032+i],u);y[16*n+i]=u;
  x[2*n+i]=float(bfloat(u*(1+table[as_type<uint>(float(bfloat(y[2*n+i])))>>16])));
  x[t*1024+i%512]=float(bfloat(y[7*n+i]));x[t*1024+512+i%512]=float(bfloat(u));
}
kernel void tail_prefix(device float *y,device float *cache,constant uint &s,constant float *bias,device const float *table,uint h [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]) {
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
kernel void tail_finish(device float *y,uint i [[thread_position_in_grid]]) {
  y[10240+i]=float(bfloat(y[i]+float(bfloat(y[10240+i]))));
}
kernel void layer_rms(device const float *x,device float *y,constant uint &n,uint row [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]]) {
  threadgroup float2 sums[256];float2 sum=0;
  for(uint i=t;i<2048;i+=256){float v=x[row*2048+i];sum=tail_add(sum,float2(v*v,0));}
  sums[t]=sum;threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint d=128;d;d/=2){if(t<d)sums[t]=tail_add(sums[t],sums[t+d]);threadgroup_barrier(mem_flags::mem_threadgroup);}
  float inv=precise::divide(1.f,precise::sqrt(sums[0].x/2048+1e-6f));
  for(uint i=t;i<2048;i+=256)y[row*2048+i]=float(bfloat(x[row*2048+i]*inv*x[n+i]));
}
kernel void layer_mix(device const float *x,device float *a,device float *y,constant uint2 &shape,device const float *tanhTable,uint i [[thread_position_in_grid]]) {
  uint n=shape.x,op=shape.y,col=i%2048,c=i/2048*512+col/16;
  uint off=2*n+n/4+8192;
  if(op==7){
    uint stride=n+6144;
    if(i<6144){a[i]=a[stride+i]=x[2*n+10240+i];}
    else {uint j=i-6144;a[i]=float(bfloat(y[j]+x[n+10240+j]));a[stride+i]=y[j];}
    return;
  }
  if(op==5){
    float steer=x[n+10240+i];
    a[i]=float(bfloat(y[i]+steer));a[n+i]=float(bfloat(y[i]+.5f*steer));return;
  }
  if(op==6){
    device const float *base=x+n+2048+4096,*coef=y+n+256;
    float prev=i<2048?0:float(bfloat(a[i-2048]));
    float v=fma(base[col]+float(bfloat(coef[c])),float(bfloat(a[i])),(base[col+2048]+float(bfloat(coef[c+128])))*prev);
    y[i]=float(bfloat(x[i]+float(bfloat(v))));return;
  }
  if(op==2){
    float z=float(bfloat(a[i]))+x[off+2*n+i];a[i]=float(bfloat(precise::divide(z,1+prefix_exp(-z))));return;
  }
  if(op==3 || op==4){
    float z=float(bfloat(x[i]+float(bfloat(a[i]))));
    if(op==4){float scale=x[off+2*n+n/16+col];float gate=tanhTable[as_type<uint>(float(bfloat(a[n+i])))>>16];z=float(bfloat(z+float(bfloat(x[off+n+i]*(scale+.5f*gate)))));}
    a[i]=z;return;
  }
  device const float *base=x+(op==0?n+2048:2*n+n/4+4096);
  device const float *coef=op==0?y+n:x+2*n+256;
  float prev=i<2048?0:a[i-2048];
  float v=float(bfloat(fma(base[col]+float(bfloat(coef[c])),a[i],(base[col+2048]+float(bfloat(coef[c+128])))*prev)));
  y[i]=op==0?v:float(bfloat(x[n+i]+v));
}
kernel void tail_silu(device float *a,uint i [[thread_position_in_grid]]) {
  float g=float(bfloat(a[i])); a[i]=float(bfloat(precise::divide(g,1+prefix_exp(-g))));
}
// Accumulate BF16 squares with a low word, matching the host double RMS sum.
inline float2 tail_add(float2 a,float2 b){
  float s=a.x+b.x,z=s-a.x;
  float e=((a.x-(s-z))+(b.x-z))+(a.y+b.y);
  float hi=s+e;
  return float2(hi,e-(hi-s));
}
kernel void tail_norm(device const float *x,device const float *delta,device const float *scale,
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
kernel void swiglu(device const float *gate,device const float *up,device float *dst,uint i [[thread_position_in_grid]]) {
  float g=float(bfloat(gate[i]));
  dst[i]=float(bfloat(g/(1.f+precise::exp(-g))*float(bfloat(up[i]))));
}
kernel void round_output(device float *x,uint i [[thread_position_in_grid]]){x[i]=float(bfloat(x[i]));}
// One thread per output element. Keep the reference FMA order across channels.
kernel void clsm_dot(device const ushort *w,device const float *x,device float *y,
                     constant uint4 &shape,uint i [[thread_position_in_grid]]){
  uint r=i%shape.y; x+=(i/shape.y)*shape.x;
  w+=(r/32)*shape.x*32+r%32;
  float a=0;
  for(uint j=0;j<shape.x;++j)a=fma(as_type<float>(uint(w[j*32])<<16),x[j],a);
  y[i]=a;
}
kernel void batch7(device const ushort *w,device const float *x,device float *y,
                    constant uint4 &shape,uint r [[thread_position_in_grid]]) {
  float a[10]={};
  for(uint j=0;j<shape.x;++j) {
    float v=as_type<float>(uint(w[r*shape.x+j])<<16);
    for(uint s=0;s<shape.z;++s) a[s]=fma(v,x[s*shape.x+j],a[s]);
  }
  for(uint s=0;s<shape.z;++s) y[s*shape.y+r]=a[s];
}
kernel void check_mlp(device const float *a,device const float *b,device atomic_uint *bad,uint i [[thread_position_in_grid]]){
  if(as_type<uint>(a[i])!=as_type<uint>(b[i]))atomic_store_explicit(bad,1u,memory_order_relaxed);
}
// One SIMD group per output channel. Preserve the BF16 reference's lane order.
struct MlpQ8 { float scale; char codes[64]; };
template<uint Rows> inline void mlp_q8_rows(device const MlpQ8 *w,device const float *x,device float *y,
                   uint4 shape,uint tid,uint lane){
  uint r=tid/32;float a[Rows]={};
  w+=r*(shape.x/64);
  for(uint j=0;j<shape.x;j+=64){
    float scale=w[j/64].scale;
    float lo=float(bfloat(float(w[j/64].codes[lane])*scale));
    float hi=float(bfloat(float(w[j/64].codes[lane+32])*scale));
    #pragma unroll
    for(uint s=0;s<Rows;++s){
      uint i=s*shape.x+j+lane;
      a[s]=fma(hi,x[i+32],fma(lo,x[i],a[s]));
    }
  }
  for(uint s=0;s<Rows;++s){float sum=simd_sum(a[s]);if(!lane)y[s*shape.y+r]=sum;}
}
kernel void mlp_q8(device const MlpQ8 *w,device const float *x,device float *y,
                   constant uint4 &shape,uint tid [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
  switch(shape.z){
    case 1:return mlp_q8_rows<1>(w,x,y,shape,tid,lane);
    case 2:return mlp_q8_rows<2>(w,x,y,shape,tid,lane);
    case 3:return mlp_q8_rows<3>(w,x,y,shape,tid,lane);
    case 4:return mlp_q8_rows<4>(w,x,y,shape,tid,lane);
    case 5:return mlp_q8_rows<5>(w,x,y,shape,tid,lane);
    case 6:return mlp_q8_rows<6>(w,x,y,shape,tid,lane);
    case 7:return mlp_q8_rows<7>(w,x,y,shape,tid,lane);
  }
}
kernel void export_chain(device const float *p,device uint *ids,device uint *bad,constant uint2 &shape){
  uint error=0;
  for(uint i=0;i<shape.x;++i){
    bool valid=p[i]>=0 && p[i]<248320 && floor(p[i])==p[i];
    error|=uint(!valid);
    if(i<shape.y)ids[i]=valid?uint(p[i]):0;
  }
  *bad=error;
}
template<uint Rows> inline void fixed_dot(device const ushort *w,device const float *x,device float *y,uint4 shape,uint r,uint lane){
    float a[Rows]={};
    for(uint j=lane;j<shape.x;j+=32){
      float v=as_type<float>(uint(w[r*shape.x+j])<<16);
      #pragma unroll
      for(uint s=0;s<Rows;++s)a[s]=fma(v,x[s*shape.x+j],a[s]);
    }
    #pragma unroll
    for(uint s=0;s<Rows;++s){float sum=simd_sum(a[s]);if(!lane)y[s*shape.y+r]=sum;}
}
kernel void parallel_dot(device const ushort *w,device const float *x,device float *y,
                         constant uint4 &shape,uint tid [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
  uint r=tid/32;
  switch(shape.z){
    case 5:return fixed_dot<5>(w,x,y,shape,r,lane);
    case 6:return fixed_dot<6>(w,x,y,shape,r,lane);
    case 7:return fixed_dot<7>(w,x,y,shape,r,lane);
    case 9:return fixed_dot<9>(w,x,y,shape,r,lane);
    case 10:return fixed_dot<10>(w,x,y,shape,r,lane);
  }
  if(shape.z==1){
#ifdef SPINE_WIDTH
#ifdef SPINE_SCOPE
    if(shape.w!=SPINE_SCOPE){
      float v=0;for(uint j=lane;j<shape.x;j+=32)v=fma(as_type<float>(uint(w[r*shape.x+j])<<16),x[j],v);
      float sum=simd_sum(v);if(!lane)y[r]=sum;return;
    }
#endif
    // Load four stripes independently; preserve the original per-lane FMA chain.
    float v=0;uint j=lane;
#if SPINE_WIDTH == 4
    for(;j+96<shape.x;j+=128){
      device const ushort *p=w+r*shape.x+j;
      float4 a=as_type<float4>(uint4(p[0],p[32],p[64],p[96])<<16);
      float4 b=float4(x[j],x[j+32],x[j+64],x[j+96]);
      v=fma(a.x,b.x,v);v=fma(a.y,b.y,v);v=fma(a.z,b.z,v);v=fma(a.w,b.w,v);
    }
#else
    for(;j+32*(SPINE_WIDTH-1)<shape.x;j+=32*SPINE_WIDTH){
      float a[SPINE_WIDTH],b[SPINE_WIDTH];
      #pragma unroll
      for(uint i=0;i<SPINE_WIDTH;++i){uint k=j+i*32;a[i]=as_type<float>(uint(w[r*shape.x+k])<<16);b[i]=x[k];}
      #pragma unroll
      for(uint i=0;i<SPINE_WIDTH;++i)v=fma(a[i],b[i],v);
    }
#endif
    for(;j<shape.x;j+=32)v=fma(as_type<float>(uint(w[r*shape.x+j])<<16),x[j],v);
#else
    float v=0;for(uint j=lane;j<shape.x;j+=32)v=fma(as_type<float>(uint(w[r*shape.x+j])<<16),x[j],v);
#endif
    float sum=simd_sum(v);if(!lane)y[r]=sum;return;
  }
  float a[10]={};
  for(uint j=lane;j<shape.x;j+=32) {
    float v=as_type<float>(uint(w[r*shape.x+j])<<16);
    #pragma unroll
    for(uint s=0;s<10;++s) if(s<shape.z) a[s]=fma(v,x[s*shape.x+j],a[s]);
  }
  #pragma unroll
  for(uint s=0;s<10;++s) if(s<shape.z) {
    float sum=simd_sum(a[s]);
    if (!lane) y[s*shape.y+r]=sum;
  }
}
)msl";
  NSError *error=nil;
  auto options=[MTLCompileOptions new];
  options.mathMode=MTLMathModeSafe;
  if(auto mode=std::getenv("SPLASH_SPINE_UNROLL")){
    std::string_view m(mode);
    if(m=="tail" || m=="other")options.preprocessorMacros=@{@"SPINE_WIDTH":@4,@"SPINE_SCOPE":@(m=="tail"?1:0)};
    else if(m=="2" || m=="4" || m=="8")options.preprocessorMacros=@{@"SPINE_WIDTH":@(mode[0]-'0')};
    else throw std::invalid_argument("invalid single-row unroll mode");
  }else if(std::getenv("SPLASH_SPINE_PREFETCH4"))options.preprocessorMacros=@{@"SPINE_WIDTH":@4};
  auto lib=[device newLibraryWithSource:src options:options error:&error];
  if (!lib) throw std::runtime_error(error.localizedDescription.UTF8String);
  bool parallel=std::getenv("SPLASH_SPINE_SIMD")!=nullptr;
  unsigned mlpBits=0;
  if(auto value=std::getenv("SPLASH_SPINE_MLP_BITS")){
    std::string_view bits(value);
    if(bits!="4" && bits!="6" && bits!="8")throw std::invalid_argument("MLP bits must be 4, 6 or 8");
    mlpBits=bits.front()-'0';
  }
  auto pipeline=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:parallel?@"parallel_dot":@"batch7"] error:&error];
  const bool tensorMlp=std::getenv("SPLASH_SPINE_TENSOR_MLP");
  const bool entryGraph=std::getenv("SPLASH_SPINE_SLOT_GRAPH");
  auto slotPS=(entryGraph || std::getenv("SPLASH_SPINE_SLOT_GPU"))?[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"slot_up"] error:&error]:nil;
  auto slotSilu=entryGraph?[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"slot_silu"] error:&error]:nil;
  auto tilePS=tensorMlp?[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"tile8"] error:&error]:nil;
  auto padPS=tensorMlp?[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"pad_mlp"] error:&error]:nil;
  if(tensorMlp && (!tilePS || !padPS || mlpBits))throw std::invalid_argument("tensor MLP requires BF16 weights");
  const bool pack8=std::getenv("SPLASH_SPINE_MLP_PACK8");
  unsigned mlpGroup=64;
  if(auto value=std::getenv("SPLASH_SPINE_MLP_GROUP")){
    std::string_view group(value);
    if(group=="32")mlpGroup=32;
    else if(group=="128")mlpGroup=128;
    else if(group!="64")throw std::invalid_argument("MLP group must be 32, 64 or 128");
  }
  if(pack8 && mlpGroup!=64)throw std::invalid_argument("packed Q8 requires group 64");
  auto q8PS=pack8?[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mlp_q8"] error:&error]:nil;
  if(pack8 && (!parallel || mlpBits!=8 || !q8PS))throw std::invalid_argument("packed MLP requires SIMD and 8 bits");
  if (!pipeline) throw std::runtime_error(error.localizedDescription.UTF8String);
  if (parallel && pipeline.threadExecutionWidth!=32) throw std::runtime_error("expected 32-wide SIMD");
  auto serialPS=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"batch7"] error:&error];
  if(!serialPS)throw std::runtime_error("CLSM projection setup");
  auto activation=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"swiglu"] error:&error];
  if (!activation) throw std::runtime_error(error.localizedDescription.UTF8String);
  auto siluPS=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"tail_silu"] error:&error];
  auto normPS=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"tail_norm"] error:&error];
  if (!siluPS || !normPS) throw std::runtime_error("tail graph setup");
  auto prefixPS=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"tail_prefix"] error:&error];
  auto finishPS=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"tail_finish"] error:&error];
  if (!prefixPS || !finishPS) throw std::runtime_error("tail prefix setup");
  auto rmsPS=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"layer_rms"] error:&error];
  auto mixPS=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"layer_mix"] error:&error];
  if(!rmsPS || !mixPS)throw std::runtime_error("layer graph setup");
  auto buffer=[&](size_t bytes){
    auto b=[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) throw std::bad_alloc();
    *allocated+=b.allocatedSize;
    return b;
  };
  auto input=buffer(13*8192*4),output=buffer((std::getenv("SPLASH_SPINE_JOIN_WY")?24576+7*24128:10*8192+7*4160)*4);
  auto clsmPS=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"clsm_dot"] error:&error];
  auto roundPS=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"round_output"] error:&error];
  if(!clsmPS || !roundPS)throw std::runtime_error("adapter pipeline setup");
  const bool tileClsm=std::getenv("SPLASH_SPINE_TILE_CLSM");
  auto sharedMatrices=std::make_shared<std::unordered_map<const SourceTensor *,id<MTLBuffer>>>();
  const bool check8=pack8 && std::getenv("SPLASH_SPINE_CHECK_GROUP");
  auto references=std::make_shared<std::unordered_map<const SourceTensor *,id<MTLBuffer>>>();
  auto checkPS=check8?[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"check_mlp"] error:&error]:nil;
  auto checkOutput=check8?buffer(7*6144*4):nil,bad=check8?buffer(4):nil;
  if(check8 && !checkPS)throw std::runtime_error("MLP audit setup");
  auto auditRead=std::make_shared<std::vector<float>>();
  if(std::getenv("SPLASH_SPINE_STATE_GPU")) {
    auto statePS=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"state_products"] error:&error];
    if(!statePS)throw std::runtime_error("GDN state setup");
    auto cell=buffer(4096*128*4);
    if(std::getenv("SPLASH_SPINE_GDN_GRAPH")){
      auto recur=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"recurrent"] error:&error];
      if(!recur)throw std::runtime_error("GDN recurrence pipeline");
      auto temp=buffer(7*4096*4),coeff=buffer((7*4608+128)*4);
      gdn=[=](bool wy,View state,View y,View params,const SourceTensor &t,std::span<float> gated,std::span<float> projected) {
        @autoreleasepool {
          unsigned n=gated.size()/4096,width=wy?8192:2048;
          if(!n || n>7 || gated.size()!=n*4096 || projected.size()!=n*2048 || state.size()!=4096*128 || y.size()!=n*width || params.size()!=n*4608+128 || t.bytes!=2048*4096*2 || t.dtype!="BF16")throw std::invalid_argument("GDN graph dimensions");
          auto &mat=(*sharedMatrices)[&t];
          if(!mat){auto b=[device newBufferWithLength:t.bytes options:MTLResourceStorageModeShared];if(!b)throw std::bad_alloc();t.read(0,{static_cast<uint8_t *>(b.contents),t.bytes});mat=b;*allocated+=b.allocatedSize;}
          std::memcpy(cell.contents,state.data(),state.size_bytes());std::memcpy(input.contents,y.data(),y.size_bytes());std::memcpy(coeff.contents,params.data(),params.size_bytes());
          if(!wy && !auditRead->empty()){
            unsigned d=0,b=0;for(unsigned i=0;i<y.size();++i){d+=y[i]!=(*auditRead)[i];b+=bf(y[i])!=bf((*auditRead)[i]);}
            if(d)throw std::runtime_error("actual y mismatch "+std::to_string(d)+" bf "+std::to_string(b));
          }
          auto cmd=[queue commandBuffer];auto enc=[cmd computeCommandEncoder];
          uint32_t shape[]={n,width};
          [enc setComputePipelineState:statePS];[enc setBuffer:cell offset:0 atIndex:0];[enc setBuffer:input offset:0 atIndex:1];[enc setBuffer:output offset:0 atIndex:2];[enc setBytes:shape length:8 atIndex:3];
          [enc dispatchThreads:MTLSizeMake(n*4096*(wy?2:1),1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
          [enc setComputePipelineState:recur];[enc setBuffer:output offset:0 atIndex:0];[enc setBuffer:coeff offset:0 atIndex:2];[enc setBuffer:temp offset:0 atIndex:3];[enc setBytes:shape length:8 atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(32,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
          uint32_t dims[]={4096,2048,n,0};
          [enc setComputePipelineState:pipeline];[enc setBuffer:mat offset:0 atIndex:0];[enc setBuffer:temp offset:0 atIndex:1];[enc setBuffer:output offset:0 atIndex:2];[enc setBytes:dims length:16 atIndex:3];
          [enc dispatchThreads:MTLSizeMake(2048*(parallel?32:1),1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
          [enc endEncoding];submitSpine(cmd,"gdn_graph");
          if(cmd.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error("GDN graph dispatch");
          if(std::getenv("SPLASH_SPINE_CHECK_STATE"))std::memcpy(gated.data(),temp.contents,gated.size_bytes());
          auto p=static_cast<const float *>(output.contents);for(auto &v:projected)v=bf(*p++);
        }
      };
    }
    read=[=](bool wy,View state,View y,std::span<float> products){
      @autoreleasepool {
        unsigned width=wy?8192:2048,rows=y.size()/width;
        if(!rows || rows>7 || y.size()!=rows*width || state.size()!=4096*128 || products.size()!=rows*4096*(wy?2:1))throw std::invalid_argument("GDN state dimensions");
        std::memcpy(cell.contents,state.data(),state.size_bytes());
        std::memcpy(input.contents,y.data(),y.size_bytes());
        auto cmd=[queue commandBuffer];auto enc=[cmd computeCommandEncoder];
        [enc setComputePipelineState:statePS];[enc setBuffer:cell offset:0 atIndex:0];
        [enc setBuffer:input offset:0 atIndex:1];[enc setBuffer:output offset:0 atIndex:2];
        uint32_t shape[]={rows,width};[enc setBytes:shape length:8 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(products.size(),1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc endEncoding];submitSpine(cmd,"gdn_state");
        if(cmd.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error("GDN state dispatch");
        std::memcpy(products.data(),output.contents,products.size_bytes());
      }
    };
  }
  auto tanhTable=buffer((65536+262)*4);
  auto expTable=static_cast<float *>(tanhTable.contents)+65536;
  for(unsigned i=0;i<=130;++i){
    double v=i==129?0.005415217308896754:i==130?1.4662262378543872e-05:i?std::exp2(double(i-1)/128):128/std::log(2.);
    expTable[2*i]=float(v);expTable[2*i+1]=float(v-expTable[2*i]);
  }
  for(uint32_t i=0;i<65536;++i)static_cast<float *>(tanhTable.contents)[i]=std::tanh(std::bit_cast<float>(i<<16));
  auto intermediate=buffer((tensorMlp?15:14)*6144*4),activated=buffer(7*6144*4);
  auto reconcile=tensorMlp?[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"reconcile_tile"] error:&error]:nil;
  auto changed=tensorMlp?buffer(4):nil;
  if(tensorMlp && (!parallel || !reconcile))throw std::invalid_argument("tensor MLP needs SIMD reconciliation");
  auto chainIn=buffer(7*19970*4),chainOut=buffer(7*13312*4);
  auto exportPS=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"export_chain"] error:&error];
  auto chainError=buffer(4);
  if(std::getenv("SPLASH_SPINE_QKV_LINK"))link=std::make_shared<QkvStorage>(QkvStorage{buffer(7*9216*4)});
  auto slotLut=entryGraph?buffer(65536*4):nil;
  if(entryGraph){
    if(!slotSilu || !slotPS)throw std::runtime_error("slot graph setup");
    for(uint32_t i=0;i<65536;++i){
      float x=std::bit_cast<float>(i<<16);
      static_cast<float *>(slotLut.contents)[i]=bf(x/(1.f+std::exp(-x)));
    }
  }
  auto frontPS=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gdn_front"] error:&error];
  auto unitPS=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gdn_unit"] error:&error];
  auto productPS=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"state_products"] error:&error];
  auto recurrentPS=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"recurrent"] error:&error];
  auto readCell=std::getenv("SPLASH_SPINE_GDN_END")?buffer(4096*128*4):nil;
  auto chainNorm=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"chain_norm"] error:&error];
  auto bridgeMix=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bridge_mix"] error:&error];
  auto endPS=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bridge_end"] error:&error];
  if(!endPS)throw std::runtime_error("bridge end setup");
  if(!bridgeMix)throw std::runtime_error("bridge mix setup");
  if(!chainNorm)throw std::runtime_error("chain norm setup");
  return [=]
      (std::span<const SourceTensor *const> matrices,View x,std::span<float> y,bool fused,View gain,std::span<const DSpine2Weights::InputRange> ranges,const char *label) mutable {
    @autoreleasepool {
      auto &cache=*sharedMatrices;
      if(std::string_view(label)=="gdn_read_end"){
        unsigned n=y.size()/2048,base=4096*(n+3);
        if(!readCell || !frontPS || !unitPS || !productPS || !recurrentPS || !n || n>7 || y.size()!=n*2048 || x.size()!=base+8321 || gain.size()!=4096*128 || matrices.size()!=3 || ranges.size()!=2)throw std::invalid_argument("GDN read end shape");
        std::memcpy(input.contents,x.data(),x.size_bytes());std::memcpy(readCell.contents,gain.data(),gain.size_bytes());
        auto cmd=[queue commandBuffer];auto enc=[cmd computeCommandEncoder];
        auto run=[&](unsigned count){[enc dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];};
        auto dot=[&](unsigned i,unsigned rows,unsigned width,unsigned cols){
          auto &t=*matrices[i];auto &m=cache[&t];
          if(t.shape[0]!=cols || t.shape[1]!=width)throw std::invalid_argument("GDN read matrix");
          if(!m){auto b=[device newBufferWithLength:t.bytes options:MTLResourceStorageModeShared];if(!b)throw std::bad_alloc();t.read(0,{static_cast<uint8_t *>(b.contents),t.bytes});m=b;*allocated+=b.allocatedSize;}
          unsigned dims[]={width,cols,rows,0};
          [enc setComputePipelineState:pipeline];[enc setBuffer:m offset:0 atIndex:0];
          [enc setBuffer:i==2?activated:input offset:i==1?2048*(n+6)*4:0 atIndex:1];
          [enc setBuffer:output offset:i==1?2048*(n+3)*4:0 atIndex:2];[enc setBytes:dims length:16 atIndex:3];run(cols*(parallel?32:1));
        };
        dot(0,n+3,2048,2048);dot(1,n,2048,4096);
        if(std::getenv("SPLASH_SPINE_CHECK_STATE")){
          [enc endEncoding];auto blit=[cmd blitCommandEncoder];[blit copyFromBuffer:output sourceOffset:0 toBuffer:chainOut destinationOffset:n*2048*4 size:((n+3)*2048+n*4096)*4];[blit endEncoding];enc=[cmd computeCommandEncoder];
        }
        [enc setComputePipelineState:frontPS];[enc setBuffer:output offset:0 atIndex:0];[enc setBuffer:input offset:base*4 atIndex:1];
        [enc setBuffer:tanhTable offset:65536*4 atIndex:2];[enc setBuffer:chainOut offset:0 atIndex:3];[enc setBuffer:chainIn offset:0 atIndex:4];[enc setBytes:&n length:4 atIndex:5];run(n*4096);
        [enc setComputePipelineState:unitPS];[enc setBuffer:chainOut offset:0 atIndex:0];run(n*16);
        unsigned shape[]={n,2048};
        [enc setComputePipelineState:productPS];[enc setBuffer:readCell offset:0 atIndex:0];[enc setBuffer:chainOut offset:0 atIndex:1];[enc setBuffer:intermediate offset:0 atIndex:2];[enc setBytes:shape length:8 atIndex:3];run(n*4096);
        [enc setComputePipelineState:recurrentPS];[enc setBuffer:intermediate offset:0 atIndex:0];[enc setBuffer:chainIn offset:0 atIndex:2];[enc setBuffer:activated offset:0 atIndex:3];[enc setBytes:shape length:8 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(32,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        dot(2,n,4096,2048);[enc endEncoding];submitSpine(cmd,label);
        if(cmd.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error("GDN read end dispatch");
        if(std::getenv("SPLASH_SPINE_CHECK_STATE")){
          auto u=static_cast<const float *>(chainOut.contents),q=u+n*2048;unsigned zd=0;
          auditRead->assign(u,q+(n+3)*2048);
          for(unsigned j=0;j<n*4096;++j)zd+=1+std::exp(-bf(q[(n+3)*2048+j]))!=static_cast<const float *>(chainIn.contents)[n*512+128+j];
          if(zd)throw std::runtime_error("front z mismatch");
        }
        auto p=static_cast<const float *>(output.contents);for(auto &v:y)v=bf(*p++);return;
      }
      const bool picks=std::string_view(label)=="chain_tokens";
      const bool chain=picks || std::string_view(label)=="chain";
      const bool readGraph=std::string_view(label)=="bridge_read";
      const bool bridgeEnd=std::string_view(label)=="bridge_end";
      const unsigned bn=bridgeEnd?y.size()/17:0;
      if(bridgeEnd && (!bn || bn%512 || bn>7*512 || y.size()!=17*bn || x.size()!=9*bn+1032 || matrices.size()!=10 || ranges.size()!=10 || gain.size()!=2048 || fused))throw std::invalid_argument("bridge end dimensions");
      if(readGraph && (matrices.size()!=4 || !x.size() || x.size()%2048 || x.size()>6*2048 || y.size()!=x.size()*3/2 || gain.size()!=2048 || fused || !ranges.empty()))throw std::invalid_argument("bridge read dimensions");
      const unsigned depth=picks?y.size():chain?y.size()/13312:1;
      auto nativePack=(__bridge id<MTLBuffer>)(picks?sink->tailPack:nullptr);
      if(chain && (!fused || matrices.size()!=9 || !depth || depth>7 || (!(nativePack && x.empty()) && x.size()!=depth*19970) || y.size()!=depth*(picks?1:13312)))throw std::invalid_argument("chain shape");
      if(nativePack){
        if(depth!=7 || nativePack.length<depth*19970*4 || !sink->tailIds)throw std::logic_error("Tail pack layout");
        if(!x.empty() && std::memcmp(nativePack.contents,x.data(),x.size_bytes())){
          auto a=static_cast<const uint32_t *>(nativePack.contents);size_t i=0;
          while(i<x.size() && a[i]==std::bit_cast<uint32_t>(x[i]))++i;
          throw std::logic_error("Tail pack mismatch at "+std::to_string(i));
        }
      }
      const bool layerEnd=std::string_view(label)=="layer_end";
      if (matrices.empty() || (!chain && (x.size_bytes()>input.length+(layerEnd?10240*4:0) || y.size_bytes()>output.length)))
        throw std::invalid_argument("batch7 dimensions");
      auto plan=matrices;auto packed=x;auto result=y;
      if(sink->qkv && matrices.front()==sink->conv){
        const bool resident=std::string_view(label)=="resident_qkv";
        size_t rows=y.size()/11776;
        if(!rows || rows>7 || rows*11776!=y.size() || rows!=sink->frontRows || matrices.size()!=4 ||
           (!resident && std::string_view(label)!="joined_qkv") || (resident && (!link || link->front)) ||
           !fused || !gain.empty() || !ranges.empty() || x.size()!=rows*4096+10240)
          throw std::logic_error("native front requires joined QKV");
        if(matrices[1]!=sink->q || matrices[2]!=sink->k || matrices[3]!=sink->v || !sink->q || !sink->k || !sink->v)
          throw std::logic_error("native front QKV tensor identity");
        constexpr uint64_t qkvWidth[3]={8192,512,512};
        for(unsigned i=0;i<3;++i){
          const auto &t=*matrices[i+1];
          if(t.dtype!="BF16" || t.shape.size()!=2 || t.shape[0]!=qkvWidth[i] || t.shape[1]!=2048 || t.bytes!=qkvWidth[i]*2048*2)
            throw std::logic_error("native front QKV tensor shape");
        }
        const size_t n=rows*2048;
        for(size_t i=0;i<n;++i)
          if(x[n+10240+i]!=0.f)throw std::logic_error("native front ignores non-zero steer");
        auto src=(__bridge id<MTLBuffer>)sink->qkv;
        if(!src || src.length<rows*9216*sizeof(float) || !sink->frontH || !sink->frontCoeff)
          throw std::logic_error("native front buffer");
        if(resident)link->front=src;
        std::copy_n(sink->frontH,n,y.begin());
        for(size_t i=0;i<rows*512;++i)y[n+i]=bf(sink->frontCoeff[i]);
        if(!resident || std::getenv("SPLASH_SPINE_CHECK_LOCAL") || std::getenv("SPLASH_SPINE_CHECK_GROUP")){
          auto p=static_cast<const float *>(src.contents);
          for(size_t i=0;i<rows*9216;++i)y[rows*2560+i]=bf(p[i]);
        }
        sink->normalized=nullptr;sink->qkv=nullptr;sink->frontRows=0;
        return;
      }
      if(layerEnd && (!fused || (plan.size()!=7 && plan.size()!=9) || x.size()<10240 || !y.size() || y.size()%4096 || y.size()>7*4096))throw std::invalid_argument("layer end plan");
      if(layerEnd){
        x=packed.first(packed.size()-10240);matrices=plan.first(plan.size()-4);y=result.first(result.size()/2);label="joined_adapter";
        std::memcpy(chainOut.contents,packed.data()+x.size(),10240*4);
      }
      if(!nativePack)std::memcpy(chain?chainIn.contents:input.contents,x.data(),x.size_bytes());
      auto cmd=[queue commandBuffer];
      const bool entryNorm=sink->normalized && matrices.front()==sink->conv;
      const bool entryResidual=sink->hidden && std::find(matrices.begin(),matrices.end(),sink->adapter)!=matrices.end();
      if(entryResidual && link && link->front)throw std::logic_error("unconsumed native QKV");
      if(entryNorm || entryResidual){
        const bool wy=matrices.size()==9;
        size_t bytes=entryResidual?y.size_bytes():(wy?(y.size()-24576)/24128:y.size()/11776)*2048*4;
        if(!bytes || bytes>14336*4 || (entryResidual && (!layerEnd || sink->normalized)))
          throw std::logic_error("native context needs joined QKV and layer end");
        auto copy=[cmd blitCommandEncoder];
        auto src=(__bridge id<MTLBuffer>)(entryNorm?sink->normalized:sink->hidden);
        [copy copyFromBuffer:src sourceOffset:0 toBuffer:entryNorm?intermediate:input destinationOffset:entryNorm?0:bytes size:bytes];
        [copy endEncoding];
        if(entryNorm)sink->normalized=nullptr;else sink->hidden=nullptr;
      }
      for(unsigned phase=0;phase<(layerEnd?2u:1u);++phase){
      if(phase){
        label="joined_mlp";matrices=plan.last(4);x=packed.first(y.size()+10240);y=result.last(result.size()/2);
        auto copy=[cmd blitCommandEncoder];
        [copy copyFromBuffer:output sourceOffset:0 toBuffer:input destinationOffset:0 size:y.size_bytes()];
        [copy copyFromBuffer:chainOut sourceOffset:0 toBuffer:input destinationOffset:y.size_bytes() size:10240*4];
        [copy endEncoding];
      }
      const bool serialTail=picks && std::getenv("SPLASH_SPINE_SERIAL_TAIL");
      id<MTLComputeCommandEncoder> sharedEncoder=serialTail?[cmd computeCommandEncoder]:nil;
      for(unsigned slot=0;slot<depth;++slot){
      const unsigned slotBytes=serialTail?slot*19970*4:0;
      auto chainSource=nativePack?nativePack:chainIn;
      auto tailInput=serialTail?chainSource:input;
      if(chain && !serialTail){
        auto blit=[cmd blitCommandEncoder];
        [blit copyFromBuffer:chainSource sourceOffset:slot*19970*4 toBuffer:input destinationOffset:0 size:19970*4];[blit endEncoding];
      }
      auto enc=serialTail?sharedEncoder:[cmd computeCommandEncoder];
      if(chain){
        scoreTail((__bridge void *)enc,(__bridge void *)tailInput,(__bridge void *)output,true,slotBytes,nullptr,nullptr,slot);
        [enc setComputePipelineState:chainNorm];[enc setBuffer:tailInput offset:slotBytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
      }
      [enc setComputePipelineState:pipeline];
      [enc setBuffer:input offset:0 atIndex:1];
      size_t offset=0;
      const bool full=fused && matrices.size()==9 && std::string_view(label)!="joined_wy" && std::string_view(label)!="resident_wy";
      const bool joinedMlp=std::string_view(label)=="joined_mlp";
      if(joinedMlp && (!fused || matrices.size()!=4))throw std::invalid_argument("joined MLP plan");
      const bool direct=std::string_view(label)=="resident_wy" || std::string_view(label)=="resident_qkv";
      if(direct && !link)throw std::invalid_argument("missing QKV buffer");
      const bool wy=std::string_view(label)=="joined_wy" || std::string_view(label)=="resident_wy";
      const bool joinedQkv=direct || wy || std::string_view(label)=="joined_qkv";
      if(joinedQkv && (!fused || matrices.size()!=(wy?9:4) || (wy?(y.size()<=24576 || (y.size()-24576)%24128):y.size()%11776)))throw std::invalid_argument("joined QKV plan");
      const bool prepare=joinedMlp || joinedQkv || (fused && matrices.size()==1);
      const bool join=std::string_view(label)=="joined_adapter";
      if(join && (!fused || (matrices.size()!=3 && matrices.size()!=5)))throw std::invalid_argument("joined adapter");
      const bool adapter=join || (!prepare && fused && (matrices.size()==2 || matrices.size()==4));
      const bool layer=prepare || adapter;
      const bool inspect=adapter && !layerEnd && std::getenv("SPLASH_SPINE_CHECK_LAYER");
      const unsigned n=wy?(y.size()-24576)/24128*2048:joinedQkv?y.size()/11776*2048:joinedMlp?y.size():prepare?y.size()*4/5:inspect?y.size()/4:y.size();
      const bool gated=adapter && matrices.size()==4+unsigned(join);
      if(layer && (!n || n>7*2048 || n%2048 || x.size()!=(prepare?n+10240+(joinedQkv?n:0)+(wy?6144:0):2*n+n/4+8192+(gated?2*n+n/16+2048:0)+(join?2*n:0)))) throw std::invalid_argument("layer graph shape");
      const bool tail=!wy && (full || (fused && matrices.size()==8));
      if (tail && !chain && (x.size()!=16896+(full?1025:0) || y.size()!=(full?13312:8192))) throw std::invalid_argument("tail graph dimensions");
      if (fused && !tail && !layer && (matrices.size()!=3 || x.size()!=y.size() || x.size()>7*2048 || x.size()%2048))
        throw std::invalid_argument("fused MLP dimensions");
      if(!ranges.empty() && (ranges.size()!=matrices.size() || fused))throw std::invalid_argument("projection ranges");
      size_t gainOffset=0;
      unsigned index=0;
      for (auto ptr:matrices) {
      const auto &t=*ptr;
      const bool mlpStage=joinedMlp && ptr!=matrices.front();
      const size_t hidden=joinedMlp?n:x.size();
      bool down=fused && !tail && (!layer || mlpStage) && ptr==matrices.back();
      if(mlpStage && (t.shape[0]!=(down?2048:6144) || t.shape[1]!=(down?6144:2048)))throw std::invalid_argument("joined MLP matrix");
      if (down) {
        if (offset!=6*hidden) throw std::invalid_argument("MLP intermediate shape");
        [enc setComputePipelineState:activation];
        [enc setBuffer:intermediate offset:0 atIndex:0];
        [enc setBuffer:intermediate offset:offset/2*sizeof(float) atIndex:1];
        [enc setBuffer:activated offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(offset/2,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:activated offset:0 atIndex:1];
        offset=0;
      }
      const bool slotGraph=std::string_view(label)=="slot_graph";
      if(slotGraph && (!entryGraph || matrices.size()!=2 || fused || !ranges.empty() || !gain.empty() || x.size()!=16384 || (y.size()!=12288 && y.size()!=24576)))throw std::invalid_argument("slot graph dimensions");
      if(slotGraph && ptr==matrices.front() && (t.shape.size()!=2 || t.shape[0]!=3072 || t.shape[1]!=4096 || t.dtype!="BF16"))throw std::invalid_argument("slot down shape");
      size_t count=slotGraph?4096:down?3*hidden:hidden;
      if(!ranges.empty()){
        auto r=ranges[index++];count=r.rows*t.shape[1];
        if(r.first+count>x.size())throw std::invalid_argument("projection input range");
        [enc setBuffer:input offset:r.first*4 atIndex:1];
      }
      if(std::string_view(label)=="slot_up" || (slotGraph && ptr==matrices.back())){
        if(!slotPS || fused || (!slotGraph && (matrices.size()!=1 || x.size()!=3072 || y.size()!=12288)) || !ranges.empty() || !gain.empty() || t.dtype!="BF16" || t.shape.size()!=3 || t.shape[0]!=6 || t.shape[1]!=512 || t.shape[2]!=2048 || t.bytes!=12582912)throw std::invalid_argument("slot projection layout");
        auto &weights=cache[&t];
        if(!weights){
          auto b=[device newBufferWithLength:t.bytes options:MTLResourceStorageModeShared];
          if(!b)throw std::bad_alloc();
          t.read(0,{static_cast<uint8_t *>(b.contents),t.bytes});
          weights=b;*allocated+=b.allocatedSize;
        }
        uint32_t mode=slotGraph?y.size()/12288:0;
        if(slotGraph){
          [enc setComputePipelineState:slotSilu];[enc setBuffer:intermediate offset:0 atIndex:0];[enc setBuffer:slotLut offset:0 atIndex:1];
          [enc dispatchThreads:MTLSizeMake(3072,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
          [enc setBuffer:intermediate offset:0 atIndex:1];
        }
        [enc setComputePipelineState:slotPS];[enc setBuffer:weights offset:0 atIndex:0];
        [enc setBuffer:input offset:slotGraph?4096*4:0 atIndex:3];[enc setBytes:&mode length:4 atIndex:4];
        [enc setBuffer:output offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(12288,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        offset=y.size();continue;
      }
      auto rows=readGraph?x.size()/2048:count/t.shape[1];
      if (!tail && !layer && !readGraph && (!rows || rows>10 || count!=rows*t.shape[1] || offset+rows*t.shape[0]>(fused&&!down?6*x.size():y.size())))
        throw std::invalid_argument("batch7 matrix shape");
      const bool scaled=bridgeEnd?index==9:readGraph?index==2:gainOffset<gain.size();
      if(bridgeEnd && index==9){
        [enc setComputePipelineState:endPS];[enc setBuffer:output offset:0 atIndex:0];
        [enc setBuffer:input offset:0 atIndex:1];[enc setBuffer:tanhTable offset:0 atIndex:2];
        [enc setBytes:&bn length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(bn/64,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [enc setComputePipelineState:pipeline];
      }
      if(scaled && gain.size()-gainOffset<t.shape[0])throw std::invalid_argument("projection gain");
      if(std::getenv("SPLASH_SPINE_COSTS"))std::fprintf(stderr,"weight_cost %llu %llu %zu\n",(unsigned long long)t.offset,(unsigned long long)t.bytes,tail?size_t(1):layer?size_t(n/2048):size_t(rows));
      const bool tiled=tileClsm && gated && offset>=2+unsigned(join);
      const bool quant=mlpBits && (mlpStage || (fused && !layer && !tail && matrices.size()==3));
      if(quant && (scaled || tiled || t.dtype!="BF16" || t.bytes!=2048*6144*2 || t.shape[1]%64))throw std::invalid_argument("MLP quantization shape");
      auto &matrix=cache[&t];
      if (!matrix) {
        auto b=[device newBufferWithLength:t.bytes options:MTLResourceStorageModeShared];
        if (!b) throw std::bad_alloc();
        t.read(0,{static_cast<uint8_t *>(b.contents),t.bytes});
        if(quant){
          auto data=static_cast<uint16_t *>(b.contents);
          auto compressed=pack8?[device newBufferWithLength:t.bytes/128*68 options:MTLResourceStorageModeShared]:nil;
          if(pack8 && !compressed)throw std::bad_alloc();
          const int limit=(1<<(mlpBits-1))-1;
          for(size_t at=0;at<t.bytes/2;at+=mlpGroup){
            float values[128],peak=0;
            for(unsigned j=0;j<mlpGroup;++j){
              values[j]=std::bit_cast<float>(uint32_t(data[at+j])<<16);
              peak=std::max(peak,std::abs(values[j]));
            }
            float scale=peak/limit;
            auto dst=pack8?static_cast<int8_t *>(compressed.contents)+at/64*68:nullptr;
            if(dst)std::memcpy(dst,&scale,4);
            for(unsigned j=0;j<mlpGroup;++j){
              int q=scale?int(std::nearbyint(values[j]/scale)):0;
              if(dst)dst[4+j]=int8_t(q);
              if(!dst || check8)data[at+j]=std::bit_cast<uint32_t>(bf(float(q)*scale))>>16;
            }
          }
          if(check8){(*references)[&t]=b;*allocated+=b.allocatedSize;}
          if(pack8)b=compressed;
        }
        // Each gated projection has a fixed checkpoint gain per output row.
        if (scaled) {
          auto data=static_cast<uint16_t *>(b.contents);
          for (size_t i=0;i<t.bytes/2;++i) {
            float value=std::bit_cast<float>(uint32_t(data[i])<<16);
            data[i]=std::bit_cast<uint32_t>(bf(value * gain[gainOffset+i/t.shape[1]]))>>16;
          }
        }
        if(tiled){
          auto data=static_cast<uint16_t *>(b.contents);
          std::vector<uint16_t> original(data,data+t.bytes/2);
          for(size_t i=0;i<original.size();++i){
            size_t r=i/t.shape[1],j=i%t.shape[1];
            data[(r/32*t.shape[1]+j)*32+r%32]=original[i];
          }
        }
        matrix=b;
        *allocated+=b.allocatedSize;
      }
      if(scaled)gainOffset+=t.shape[0];
      if(readGraph){
        unsigned i=index++;
        uint32_t shape[]={i==2?384u:2048u,i<2?384u:i==2?2048u:1024u,unsigned(rows),0};
        if(t.shape[0]!=shape[1] || t.shape[1]!=shape[0])throw std::invalid_argument("bridge matrix");
        if(i>=2){
          unsigned width=i==2?rows*384:0;
          [enc setComputePipelineState:bridgeMix];[enc setBuffer:i==2?intermediate:output offset:0 atIndex:0];
          [enc setBuffer:input offset:0 atIndex:1];[enc setBytes:&width length:4 atIndex:2];
          [enc dispatchThreads:MTLSizeMake(width?width:x.size(),1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        }
        [enc setComputePipelineState:pipeline];[enc setBuffer:matrix offset:0 atIndex:0];
        [enc setBuffer:i<2?input:i==2?intermediate:output offset:0 atIndex:1];
        [enc setBuffer:i<2?intermediate:output offset:(i==1?384*rows:i==3?x.size():0)*4 atIndex:2];
        [enc setBytes:shape length:16 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(shape[1]*(parallel?32:1),1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        offset=y.size();continue;
      }
      if(layer && !mlpStage){
        if(wy && offset>=4){
          unsigned i=offset-4,r=n/2048,all=r+3;
          if(!i){
            uint32_t params[]={n,7};[enc setComputePipelineState:mixPS];
            [enc setBuffer:input offset:0 atIndex:0];[enc setBuffer:intermediate offset:0 atIndex:1];
            [enc setBuffer:output offset:0 atIndex:2];[enc setBytes:params length:8 atIndex:3];[enc setBuffer:tanhTable offset:0 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(n+6144,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
          }
          const unsigned widths[]={2048,4096,6144,32,32};
          const unsigned starts[]={0,all*2048,all*2048+r*4096,all*8192+r*4096,all*8192+r*4128};
          if(t.shape[0]!=widths[i] || t.shape[1]!=2048)throw std::invalid_argument("WY input matrix");
          uint32_t dims[]={2048,widths[i],i==0 || i==2?all:r,0};
          [enc setComputePipelineState:pipeline];[enc setBuffer:matrix offset:0 atIndex:0];
          [enc setBuffer:intermediate offset:(i==0?0:i==2?n+6144:n+12288)*4 atIndex:1];
          [enc setBuffer:output offset:(11776*r+starts[i])*4 atIndex:2];[enc setBytes:dims length:16 atIndex:3];
          [enc dispatchThreads:MTLSizeMake(widths[i]*(parallel?32:1),1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
          ++offset;continue;
        }
        if(joinedQkv && offset){
          const unsigned width=offset==1?8192:512;
          if(t.shape[1]!=2048 || t.shape[0]!=width)throw std::invalid_argument("QKV matrix");
          unsigned start=(2560+(offset==1?0:offset==2?8192:8704))*(n/2048);
          uint32_t dims[]={2048,width,n/2048,0};
          [enc setComputePipelineState:pipeline];[enc setBuffer:matrix offset:0 atIndex:0];
          [enc setBuffer:intermediate offset:offset==1?0:n*4 atIndex:1];[enc setBuffer:direct?link->data:output offset:(direct?start-2560*(n/2048):start)*4 atIndex:2];
          [enc setBytes:dims length:16 atIndex:3];
          [enc dispatchThreads:MTLSizeMake(width*(parallel?32:1),1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
          ++offset;continue;
        }
        if(join && offset==0){
          if(t.shape[0]!=2048 || t.shape[1]!=4096)throw std::invalid_argument("QSA output shape");
          uint32_t dims[]={4096,2048,n/2048,0};
          [enc setComputePipelineState:pipeline];[enc setBuffer:matrix offset:0 atIndex:0];
          [enc setBuffer:input offset:(x.size()-2*n)*4 atIndex:1];[enc setBuffer:input offset:0 atIndex:2];[enc setBytes:dims length:16 atIndex:3];
          [enc dispatchThreads:MTLSizeMake(2048*(parallel?32:1),1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
          [enc setComputePipelineState:roundPS];[enc setBuffer:input offset:0 atIndex:0];
          [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
          ++offset;continue;
        }
        unsigned i=offset++-unsigned(join),width=matrices[unsigned(join)]->shape[0];
        const unsigned ins[]={2048,width,2048,128},outs[]={width,2048,128,2048};
        if(t.shape[1]!=ins[i] || t.shape[0]!=outs[i] || width>2048 || (prepare && width!=512))throw std::invalid_argument("adapter dimensions");
        auto run=[&](unsigned size){[enc dispatchThreads:MTLSizeMake(size,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];};
        auto mix=[&](unsigned op){
          uint32_t params[]={n,op};[enc setComputePipelineState:mixPS];
          [enc setBuffer:input offset:0 atIndex:0];[enc setBuffer:intermediate offset:op==2?2*n*4:0 atIndex:1];
          [enc setBuffer:output offset:0 atIndex:2];[enc setBytes:params length:8 atIndex:3];[enc setBuffer:tanhTable offset:0 atIndex:4];run(op==2?n/16:n);
        };
        if(prepare){
          if(!entryNorm){
          [enc setComputePipelineState:rmsPS];[enc setBuffer:input offset:0 atIndex:0];[enc setBuffer:intermediate offset:0 atIndex:1];
          [enc setBytes:&n length:4 atIndex:2];[enc dispatchThreadgroups:MTLSizeMake(n/2048,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
          }
        } else if(i==1){[enc setComputePipelineState:siluPS];[enc setBuffer:intermediate offset:2*n*4 atIndex:0];run(width*(n/2048));}
        else if(i==3)mix(2);
        uint32_t dims[]={ins[i],outs[i],n/2048,0};
        [enc setComputePipelineState:tiled?clsmPS:i>=2?serialPS:pipeline];[enc setBuffer:matrix offset:0 atIndex:0];
        [enc setBuffer:prepare || i%2?intermediate:input offset:(prepare?0:i%2?2*n:i==2?2*n+n/4+8192:0)*4 atIndex:1];
        [enc setBuffer:prepare?output:intermediate offset:(prepare?n:i%2?i==3?n:0:2*n)*4 atIndex:2];
        [enc setBytes:dims length:16 atIndex:3];run(outs[i]*(tiled?n/2048:parallel && i<2?32:1));
        if(prepare)mix(0);else if(offset==matrices.size()){mix(gated?4:3);mix(1);}
        if(joinedQkv)mix(5);
        if(joinedMlp){
          // Gate and up consume the convolution output before down reuses its first n elements.
          offset=0;[enc setComputePipelineState:pipeline];[enc setBuffer:output offset:0 atIndex:1];
        }
        continue;
      }
      if (tail) {
        // Reuse MLP scratch: gate/up at 0/2048, residual at 4096, delta at 6144.
        unsigned i=offset++,latent=matrices[0]->shape[0];
        const unsigned widths[]={2560,latent,6144,6144,2048,2048,2048,2048,2048};
        if (!latent || latent>6144 || t.shape[1]!=widths[i] || (i && t.shape[0]!=2048)) throw std::invalid_argument("tail projection shape");
        if(i==8){
          unsigned s=chain?slot:x[16896];
          if(s>=7 || !scoreTail) throw std::invalid_argument("tail prefix slot");
          [enc setComputePipelineState:prefixPS];[enc setBuffer:output offset:0 atIndex:0];
          [enc setBuffer:intermediate offset:8192*4 atIndex:1];[enc setBytes:&s length:4 atIndex:2];
          static const auto bias=[](){std::array<float,16> a{};for(unsigned h=0;h<16;++h)a[h]=.25f*std::exp2(float(h)/15);return a;}();
          [enc setBytes:bias.data() length:sizeof(bias) atIndex:3];
          [enc setBuffer:tanhTable offset:65536*4 atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(16,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        } else if (i==1) {
          [enc setComputePipelineState:siluPS]; [enc setBuffer:activated offset:0 atIndex:0];
          [enc dispatchThreads:MTLSizeMake(latent,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        } else if (i==2 || i==5) {
          unsigned last=i==5;
          [enc setComputePipelineState:normPS];
          [enc setBuffer:last?intermediate:tailInput offset:last?4096*4:slotBytes+2560*4 atIndex:0];
          [enc setBuffer:intermediate offset:6144*4 atIndex:1];
          [enc setBuffer:tailInput offset:slotBytes+(2560+6144)*4 atIndex:2];
          [enc setBuffer:last?output:intermediate offset:last?0:4096*4 atIndex:3];
          [enc setBuffer:activated offset:0 atIndex:4]; [enc setBytes:&last length:4 atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(last?1:3,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        } else if(i==4) {
          [enc setComputePipelineState:activation];
          [enc setBuffer:intermediate offset:0 atIndex:0]; [enc setBuffer:intermediate offset:2048*4 atIndex:1];
          [enc setBuffer:activated offset:0 atIndex:2];
          [enc dispatchThreads:MTLSizeMake(2048,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        }
        unsigned dst[]={0,6144,0,2048,6144,2048,4096,6144,10240};
        uint32_t dims[]={widths[i],uint32_t(t.shape[0]),1,1};
        [enc setComputePipelineState:pipeline]; [enc setBuffer:matrix offset:0 atIndex:0];
        [enc setBuffer:i==8?output:(i?activated:tailInput) offset:i==8?8192*4:i?0:slotBytes atIndex:1];
        [enc setBuffer:i>=5?output:(i?intermediate:activated) offset:dst[i]*4 atIndex:2];
        [enc setBytes:dims length:sizeof(dims) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(dims[1]*(parallel?32:1),1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        continue;
      }
      uint32_t shape[]={uint32_t(t.shape[1]),uint32_t(t.shape[0]),uint32_t(rows),0};
      if(tensorMlp && mlpStage && !down){
        // Gate's padding is overwritten by up. Both real outputs remain contiguous.
        if(!offset){
          [enc setComputePipelineState:padPS];[enc setBuffer:output offset:0 atIndex:0];
          [enc setBuffer:chainIn offset:0 atIndex:1];[enc setBytes:&n length:4 atIndex:2];
          [enc dispatchThreads:MTLSizeMake(8*2048,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        }
        [enc setComputePipelineState:tilePS];[enc setBuffer:matrix offset:0 atIndex:0];
        [enc setBuffer:chainIn offset:0 atIndex:1];[enc setBuffer:intermediate offset:offset*4 atIndex:2];
        [enc setBytes:shape length:8 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(6144/16,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc setComputePipelineState:pipeline];[enc setBuffer:output offset:0 atIndex:1];
        [enc setBuffer:activated offset:0 atIndex:2];[enc setBytes:shape length:16 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(6144*32,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [enc setComputePipelineState:reconcile];[enc setBuffer:activated offset:0 atIndex:0];
        [enc setBuffer:intermediate offset:offset*4 atIndex:1];[enc setBuffer:changed offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(rows*6144,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        offset+=rows*6144;continue;
      }
      if(quant && pack8){
        if(rows>7)throw std::invalid_argument("packed MLP rows");
        [enc setComputePipelineState:q8PS];
      }
      [enc setBuffer:matrix offset:0 atIndex:0];
      [enc setBuffer:slotGraph || joinedMlp || (fused&&!down)?intermediate:output offset:offset*sizeof(float) atIndex:2];
      [enc setBytes:shape length:sizeof(shape) atIndex:3];
      [enc dispatchThreads:MTLSizeMake(shape[1]*(parallel?32:1),1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
      if(quant && check8){
        [enc setComputePipelineState:pipeline];[enc setBuffer:references->at(&t) offset:0 atIndex:0];[enc setBuffer:checkOutput offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(shape[1]*32,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [enc setComputePipelineState:checkPS];[enc setBuffer:checkOutput offset:0 atIndex:0];
        [enc setBuffer:joinedMlp || !down?intermediate:output offset:offset*4 atIndex:1];[enc setBuffer:bad offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(rows*shape[1],1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [enc setBuffer:joinedMlp?output:input offset:0 atIndex:1];
      }
      offset+=rows*t.shape[0];
      }
      if (gainOffset!=gain.size() || offset!=(bridgeEnd?16*bn:joinedMlp?n:(tail||layer)?matrices.size():y.size())) throw std::invalid_argument("batch7 output size");
      if(joinedMlp){
        uint32_t params[]={n,6};[enc setComputePipelineState:mixPS];
        [enc setBuffer:input offset:0 atIndex:0];[enc setBuffer:intermediate offset:0 atIndex:1];
        [enc setBuffer:output offset:0 atIndex:2];[enc setBytes:params length:8 atIndex:3];[enc setBuffer:tanhTable offset:0 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
      }
      if(full){
        [enc setComputePipelineState:finishPS];[enc setBuffer:output offset:0 atIndex:0];
        [enc dispatchThreads:MTLSizeMake(2048,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        scoreTail((__bridge void *)enc,(__bridge void *)tailInput,(__bridge void *)output,false,slotBytes,serialTail?(__bridge void *)chainOut:nullptr,picks?sink->tailIds:nullptr,slot);
      }
      if(serialTail && slot+1<depth)continue;
      [enc endEncoding];
      if(chain && !serialTail){
        auto blit=[cmd blitCommandEncoder];
        if(picks)[blit copyFromBuffer:output sourceOffset:13312*4 toBuffer:chainOut destinationOffset:slot*4 size:4];
        else [blit copyFromBuffer:output sourceOffset:0 toBuffer:chainOut destinationOffset:slot*13312*4 size:13312*4];
        [blit endEncoding];
        if(slot+1<depth)continue;
      }
      if(layerEnd && !phase)continue;
      if(picks && sink->count){
        auto dst=(__bridge id<MTLBuffer>)sink->resource;
        const auto offset=uintptr_t(sink->view)-uintptr_t(dst.contents);
        if(!exportPS || !dst.contents || sink->count>depth || offset%4 || offset>dst.length || dst.length-offset<sink->count*4)
          throw std::logic_error("invalid GPU chain view");
        auto copy=[cmd computeCommandEncoder];uint32_t dims[]={depth,sink->count};
        [copy setComputePipelineState:exportPS];[copy setBuffer:chainOut offset:0 atIndex:0];
        [copy setBuffer:dst offset:offset atIndex:1];[copy setBuffer:chainError offset:0 atIndex:2];
        [copy setBytes:dims length:8 atIndex:3];
        [copy dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];[copy endEncoding];
      }
      submitSpine(cmd,layerEnd?"layer_end":wy?"joined_wy":joinedQkv?"joined_qkv":joinedMlp?"joined_mlp":chain?"tail_chain":tail?"tail":prepare?"norm_conv":adapter?"adapter":fused?"mlp":label);
      if (cmd.status!=MTLCommandBufferStatusCompleted) throw std::runtime_error("batch7 dispatch failed");
      if(nativePack && std::getenv("SPLASH_SPINE_TRACE_CONTEXT"))std::fprintf(stderr,"spine_tail_pack %s\n",x.empty()?"fast":"strict");
      if(entryResidual && std::getenv("SPLASH_SPINE_TRACE_CONTEXT"))std::fprintf(stderr,"spine_context_linked\n");
      if(picks && sink->count){
        if(*static_cast<const uint32_t *>(chainError.contents))throw std::domain_error("invalid GPU chain winner");
        sink->written=true;
        if(!std::getenv("SPLASH_SPINE_CHECK_TAIL"))return;
      }
      if(tensorMlp && joinedMlp && std::getenv("SPLASH_SPINE_CHECK_LAYER")){
        auto count=static_cast<unsigned *>(changed.contents);
        std::fprintf(stderr,"tile_corrections %u %u\n",*count,6*n);*count=0;
      }
      if(check8 && *static_cast<const unsigned *>(bad.contents))throw std::runtime_error("packed MLP FP32 mismatch");
      if(direct){
        size_t first=n*5/4,end=first+9216*(n/2048);
        std::memcpy(y.data(),output.contents,first*4);
        if(end<y.size())std::memcpy(y.data()+end,static_cast<const float *>(output.contents)+end,(y.size()-end)*4);
        if(std::getenv("SPLASH_SPINE_CHECK_LOCAL") || std::getenv("SPLASH_SPINE_CHECK_GROUP"))std::memcpy(y.data()+first,link->data.contents,(end-first)*4);
      }else std::memcpy(y.data(),chain?chainOut.contents:output.contents,y.size_bytes());
      if(std::string_view(label)=="gdn_inputs" && matrices.size()==2 && !auditRead->empty())for(unsigned i=0;i<ranges[0].rows*2048;++i)if(bf(y[i])!=bf((*auditRead)[(ranges[0].rows-3)*2048+i]))throw std::runtime_error("raw q mismatch");
      if(layerEnd)std::memcpy(result.data(),input.contents,y.size_bytes());
      if(prepare)for(size_t i=n;i<y.size();++i){
        if(direct && i==n*5/4 && !std::getenv("SPLASH_SPINE_CHECK_LOCAL") && !std::getenv("SPLASH_SPINE_CHECK_GROUP"))i+=9216*(n/2048);
        if(i<y.size())y[i]=bf(y[i]);
      }
      if(inspect)std::copy_n(static_cast<const float *>(intermediate.contents),3*n,y.data()+n);
      if (!fused && !readGraph && ranges.empty() && parallel && std::getenv("SPLASH_SPINE_AUDIT")) {
        double err=0,energy=0;
        size_t changed=0,pos=0;
        for (auto ptr:matrices) {
          auto m=static_cast<const uint16_t *>(cache.at(ptr).contents);
          size_t width=ptr->shape[1];
          for (size_t s=0;s<x.size();s+=width) for (size_t i=0;i<ptr->shape[0];++i) {
            float ref=0;
            for (size_t j=0;j<width;++j) ref=std::fma(x[s+j],std::bit_cast<float>(uint32_t(m[i*width+j])<<16),ref);
            float v=y[pos++];
            if (!std::isfinite(v) || !std::isfinite(ref)) throw std::runtime_error("nonfinite projection");
            changed+=bf(ref)!=bf(v);
            err+=double(v-ref)*(v-ref);
            energy+=double(ref)*ref;
          }
        }
        std::fprintf(stderr,"audit %zu %zu %.12g %.12g\n",pos,changed,err,energy);
      }
      }
      }
    }
  };
}
HeadScores metalHead(std::span<const uint8_t> packed,std::span<const uint8_t> embedding,DSpine2Weights::Gather &gather,DSpine2Weights::BridgeBatch &bridge,DeviceBytes allocated,DSpine2Weights::TailScore &tailScore,DSpine2Weights::BridgeBuffers &buffers) {
  @autoreleasepool {
    if (packed.size()!=248320*2176) throw std::invalid_argument("DSpine2 Q8_0 head size");
    auto device=MTLCreateSystemDefaultDevice();
    auto queue=[device newCommandQueue];
    NSString *src=@R"msl(
#include <metal_stdlib>
using namespace metal;
float scale16(device const uchar *p) {
  return float(as_type<half>(ushort(uint(p[0])|(uint(p[1])<<8))));
}
kernel void chain_pick(device const uint *ids,device float *y,device float *winner,uint t [[thread_index_in_threadgroup]]){
  threadgroup uint winners[256];device float *scores=y+12288;
  uint best=t;for(uint j=t+256;j<1024;j+=256)if(!isfinite(scores[j]) || (isfinite(scores[best]) && scores[j]>scores[best]))best=j;
  winners[t]=best;threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint d=128;d;d/=2){if(t<d){uint a=winners[t],b=winners[t+d];if(!isfinite(scores[b]) || (isfinite(scores[a]) && (scores[b]>scores[a] || (scores[b]==scores[a] && b<a))))winners[t]=b;}threadgroup_barrier(mem_flags::mem_threadgroup);}
  if(!t){float v=isfinite(scores[winners[0]])?float(ids[winners[0]]):-1.f;y[13312]=v;winner[0]=v;}
}
kernel void chain_rows(device const uchar *emb,device const uchar *head,device float *x,device const float *y,uint i [[thread_position_in_grid]]){
  uint id=x[16896]==0?as_type<uint>(x[19969]):uint(max(0.f,y[13312]));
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
kernel void bridge_score(device const uchar *head,device const uint *ids,device const float *q,
                         device float *out,uint r [[thread_position_in_grid]]) {
  q+=(r/8704)*2048;
  float sum=0;
  for(uint b=0;b<64;++b) {
    device const uchar *p=head+ids[r]*2176+b*34;
    float d=scale16(p);
    for(uint j=0;j<32;++j) sum=fma(float(bfloat(d*float(as_type<char>(p[2+j])))),q[b*32+j],sum);
  }
  out[r]=sum;
}
kernel void bridge_softmax(device const float *scores,device float *prob,constant uint *counts,constant float &beta,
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
kernel void bridge_embed(device const uchar *emb,device const uint *ids,device const float *prob,
                         device float *out,constant uint2 &shape,uint r [[thread_position_in_grid]]) {
  uint part=r/shape.x;
  r%=shape.x;
  uint dst=r;
  ids+=(r/4096)*8704;
  prob+=(r/4096)*8704;
  r%=4096;
  uint i=r%2048,g=(i/32)%8,j=i%32;
  float sum=0;
  uint width=(r<2048?8192:512)/shape.y;
  uint first=(r<2048?0:8192)+part*width;
  for(uint k=first;k<first+width;++k) {
    if(prob[k]==0) continue;
    device const uchar *p=emb+ids[k]*1408+(i/256)*176;
    device const uchar *sc=p+4;
    uint s=g<4?sc[g]&63:(sc[g+4]&15)|((sc[g-4]>>6)<<4);
    uint m=g<4?sc[g+4]&63:(sc[g+4]>>4)|((sc[g]>>6)<<4);
    uint low=(p[48+32*(g/2)+j]>>(4*(g%2)))&15;
    uint code=low|(((p[16+j]>>g)&1)<<4);
    float w=float(bfloat(fma(scale16(p)*s,float(code),-scale16(p+2)*m)));
    sum=fma(prob[k],w,sum);
  }
  out[dst+part*shape.x]=sum;
}
kernel void bridge_reduce(device const float *parts,device float *out,constant uint2 &shape,uint i [[thread_position_in_grid]]) {
  float s=0;
  for(uint j=0;j<shape.y;++j) s+=parts[i+j*shape.x];
  out[i]=s;
}
inline uint encode_rank(float x) {
  float v=float(bfloat(x));
  uint u=v==0?0:as_type<uint>(v)>>16;
  return u&32768?65535-u:u+32768;
}
#ifdef FUSED_RANK
inline uint rank_key(float x){return uint(x);}
#else
inline uint rank_key(float x){return encode_rank(x);}
#endif
kernel void shortlist1024(device const float *scores,device uint *result,
    uint row [[threadgroup_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
  scores+=row*248320; result+=row*1024;
  threadgroup atomic_uint hist[256];
  threadgroup uint threshold,needed,ids[1024],scan[256],base;
  if(!lane){ threshold=0;needed=1024;base=0; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint pass=0;pass<2;++pass){
    atomic_store_explicit(hist+lane,0,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=lane;i<248320;i+=256){
      uint k=rank_key(scores[i]);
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
  for(uint i=start;i<start+970;++i){uint k=rank_key(scores[i]);higher+=uint(k>threshold);tied+=uint(k==threshold);}
  scan[lane]=higher+(tied<<16);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if(!lane){uint a=0,b=1024-needed;for(uint j=0;j<256;++j){uint v=scan[j];scan[j]=a|(b<<16);a+=v&65535;b=min(1024u,b+(v>>16));}}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint a=scan[lane]&65535,b=scan[lane]>>16;
  for(uint i=start;i<start+970;++i){uint k=rank_key(scores[i]);if(k>threshold)ids[a++]=i;else if(k==threshold && b<1024)ids[b++]=i;}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint size=2;size<=1024;size*=2)for(uint d=size/2;d;d/=2){
    for(uint p=lane;p<512;p+=256){uint i=2*p-(p&(d-1)),j=i+d,x=ids[i],y=ids[j];
      uint k=rank_key(scores[x]),l=rank_key(scores[y]);
      if((k>l || (k==l && x<y))==bool(i&size)){ids[i]=y;ids[j]=x;}}
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for(uint i=lane;i<1024;i+=256)result[i]=ids[i];
}
// Interleave 32 token rows per SIMD group without changing Q8_0 values or dot order.
kernel void head_tiles(device const ushort *src,device ushort *dst,uint i [[thread_position_in_grid]]){
  uint id=i/1088,j=i%1088;
  dst[(id/32*1088+j)*32+id%32]=src[i];
}
kernel void tiled_head(device const ushort *head,device const float *hidden,device float *logits,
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
    logits[i*248320+id]=float(encode_rank(sums[i]));
#else
    logits[i*248320+id]=sums[i];
#endif
  }
}
kernel void spine_head(device const uchar *head,device const float *hidden,device float *logits,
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
)msl";
    NSError *err=nil;
    const bool rank=std::getenv("SPLASH_SPINE_FUSED_RANK");
    auto opts=[MTLCompileOptions new];
    if(rank){
      if(!std::getenv("SPLASH_SPINE_TOPK") || !std::getenv("SPLASH_SPINE_TILED_HEAD"))throw std::invalid_argument("rank requires tiled topk");
      opts.preprocessorMacros=std::getenv("SPLASH_SPINE_CHECK_HEAD")?@{@"FUSED_RANK":@1,@"AUDIT_RANK":@1}:@{@"FUSED_RANK":@1};
    }
    auto lib=[device newLibraryWithSource:src options:opts error:&err];
    if (!lib) throw std::runtime_error(err.localizedDescription.UTF8String);
    auto pipeline=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"spine_head"] error:&err];
    if (!pipeline) throw std::runtime_error(err.localizedDescription.UTF8String);
    auto head=[device newBufferWithBytes:packed.data() length:packed.size() options:MTLResourceStorageModeShared];
    auto input=[device newBufferWithLength:6*8704*4 options:MTLResourceStorageModeShared];
    auto output=[device newBufferWithLength:7*248320*4 options:MTLResourceStorageModeShared];
    if (!head || !input || !output || !queue) throw std::runtime_error("DSpine2 Metal allocation");
    if (embedding.size()!=248320*1408) throw std::invalid_argument("Q5 embedding size");
    auto emb=[device newBufferWithBytes:embedding.data() length:embedding.size() options:MTLResourceStorageModeShared];
    auto ids=[device newBufferWithLength:6*8704*4 options:MTLResourceStorageModeShared];
    auto score=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bridge_score"] error:&err];
    auto aggregate=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bridge_embed"] error:&err];
    auto reduce=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bridge_reduce"] error:&err];
    if (!reduce) throw std::runtime_error("Bridge reduction setup failed");
    const unsigned parts=std::getenv("SPLASH_SPINE_PARALLEL_BRIDGE")?16:1;
    if (std::getenv("SPLASH_SPINE_BRIDGE_BATCH")) {
      auto soft=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bridge_softmax"] error:&err];
      if (!soft) throw std::runtime_error("Bridge softmax pipeline");
      buffers={(__bridge void *)head,(__bridge void *)emb};
      bridge=[=](std::span<const int64_t> tokens,View x,std::span<const size_t> counts,float beta,std::span<float> y,View scores,View probs) {
        @autoreleasepool {
          unsigned rows=counts.size();
          if (!rows || rows>6 || tokens.size()!=8704*rows || x.size()!=2048*rows || y.size()!=4096*rows) throw std::invalid_argument("Bridge batch dimensions");
          uint32_t sizes[6]{};
          for(unsigned i=0;i<rows;++i){
            if(counts[i]<8192 || counts[i]>8704) throw std::invalid_argument("Bridge count");
            sizes[i]=counts[i];
          }
          std::copy(tokens.begin(),tokens.end(),static_cast<uint32_t *>(ids.contents));
          std::memcpy(input.contents,x.data(),x.size_bytes());
          auto cmd=[queue commandBuffer]; auto enc=[cmd computeCommandEncoder];
          auto run=[&](id<MTLComputePipelineState> ps,std::initializer_list<id<MTLBuffer>> args,unsigned n){
            [enc setComputePipelineState:ps]; unsigned i=0;
            for(auto b:args) [enc setBuffer:b offset:0 atIndex:i++];
            [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
          };
          run(score,{head,ids,input,output},tokens.size());
          [enc setComputePipelineState:soft];
          [enc setBuffer:output offset:0 atIndex:0]; [enc setBuffer:input offset:0 atIndex:1];
          [enc setBytes:sizes length:sizeof(sizes) atIndex:2]; [enc setBytes:&beta length:4 atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
          if(!scores.empty()){
            [enc endEncoding];submitSpine(cmd,"bridge_audit");
            if(cmd.status!=MTLCommandBufferStatusCompleted || scores.size()!=tokens.size() || probs.size()!=tokens.size() || std::memcmp(scores.data(),output.contents,scores.size_bytes()))throw std::runtime_error("bridge native scores mismatch");
            if(std::memcmp(probs.data(),input.contents,probs.size_bytes()))throw std::runtime_error("bridge native probabilities mismatch");
            cmd=[queue commandBuffer];enc=[cmd computeCommandEncoder];
          }
          uint32_t shape[]={uint32_t(y.size()),parts};
          [enc setBytes:shape length:8 atIndex:4];
          run(aggregate,{emb,ids,input,output},y.size()*parts);
          if(parts>1){[enc setBytes:shape length:8 atIndex:2];run(reduce,{output,input},y.size());}
          [enc endEncoding];submitSpine(cmd,"bridge");
          if(cmd.status!=MTLCommandBufferStatusCompleted) throw std::runtime_error("Bridge batch dispatch failed");
          std::memcpy(y.data(),parts>1?input.contents:output.contents,y.size_bytes());
        }
      };
    }
    if (!emb || !ids || !score || !aggregate) throw std::runtime_error("Bridge Metal setup failed");
    auto pick=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"chain_pick"] error:&err];
    auto rowsPS=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"chain_rows"] error:&err];
    if(!pick || !rowsPS)throw std::runtime_error("Tail chain setup");
    const bool chained=std::getenv("SPLASH_SPINE_CHAIN");
    tailScore=[=](void *encoder,void *src,void *dst,bool prepare,unsigned base,void *winners,void *nativeIds,unsigned slot){
      auto enc=(__bridge id<MTLComputeCommandEncoder>)encoder;
      if(prepare){
        [enc setComputePipelineState:rowsPS];[enc setBuffer:emb offset:0 atIndex:0];[enc setBuffer:head offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)src offset:base atIndex:2];[enc setBuffer:(__bridge id<MTLBuffer>)dst offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(2048,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];return;
      }
      [enc setComputePipelineState:score];[enc setBuffer:head offset:0 atIndex:0];
      auto shortlist=(__bridge id<MTLBuffer>)(nativeIds?nativeIds:src);
      unsigned offset=nativeIds?slot*1024*4:base+16897*4;
      if(nativeIds && (slot>=7 || shortlist.length<offset+4096))throw std::logic_error("Tail shortlist bounds");
      [enc setBuffer:shortlist offset:offset atIndex:1];
      [enc setBuffer:(__bridge id<MTLBuffer>)dst offset:10240*4 atIndex:2];
      [enc setBuffer:(__bridge id<MTLBuffer>)dst offset:12288*4 atIndex:3];
      [enc dispatchThreads:MTLSizeMake(1024,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
      if(chained){
        [enc setComputePipelineState:pick];[enc setBuffer:shortlist offset:offset atIndex:0];
        if(nativeIds && std::getenv("SPLASH_SPINE_TRACE_CONTEXT"))std::fprintf(stderr,"spine_tail_ids %u\n",slot);
        [enc setBuffer:(__bridge id<MTLBuffer>)(winners?winners:dst) offset:winners?base/19970:13313*4 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)dst offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
      }
    };
    *allocated+=head.allocatedSize+input.allocatedSize+output.allocatedSize+emb.allocatedSize+ids.allocatedSize;
    gather=[=](bool scoring,std::span<const int64_t> tokens,View x,std::span<float> y) {
      @autoreleasepool {
        uint32_t n=tokens.size();
        uint32_t rows=n==1024?1:n/8704;
        if (tokens.size()>6*8704 || !rows || (n%8704 && !(scoring && n==1024)) || x.size()!=(scoring?2048*rows:n) || y.size()!=(scoring?n:4096*rows))
          throw std::invalid_argument("Bridge Metal dimensions");
        std::copy(tokens.begin(),tokens.end(),static_cast<uint32_t *>(ids.contents));
        std::memcpy(input.contents,x.data(),x.size_bytes());
        auto cmd=[queue commandBuffer];
        auto enc=[cmd computeCommandEncoder];
        [enc setComputePipelineState:scoring?score:aggregate];
        [enc setBuffer:scoring?head:emb offset:0 atIndex:0];
        [enc setBuffer:ids offset:0 atIndex:1];
        [enc setBuffer:input offset:0 atIndex:2];
        [enc setBuffer:output offset:0 atIndex:3];
        uint32_t shape[]={uint32_t(y.size()),scoring?1u:parts};
        if (!scoring) [enc setBytes:shape length:sizeof(shape) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(y.size()*shape[1],1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        if (shape[1]>1) {
          [enc setComputePipelineState:reduce];
          [enc setBuffer:output offset:0 atIndex:0];
          [enc setBuffer:input offset:0 atIndex:1];
          [enc setBytes:shape length:sizeof(shape) atIndex:2];
          [enc dispatchThreads:MTLSizeMake(y.size(),1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        }
        [enc endEncoding];
        submitSpine(cmd,scoring?"score":"aggregate");
        if (cmd.status!=MTLCommandBufferStatusCompleted) throw std::runtime_error("Bridge Metal dispatch failed");
        std::memcpy(y.data(),shape[1]>1?input.contents:output.contents,y.size_bytes());
      }
    };
    auto top=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"shortlist1024"] error:&err];
    id<MTLBuffer> tiles=nil;
    id<MTLComputePipelineState> tiled=nil;
    if(std::getenv("SPLASH_SPINE_TILED_HEAD")){
      auto pack=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"head_tiles"] error:&err];
      tiled=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"tiled_head"] error:&err];
      tiles=[device newBufferWithLength:packed.size() options:MTLResourceStorageModePrivate];
      if(!tiles || !pack || !tiled || packed.size()!=248320*2176)throw std::runtime_error("tiled head setup");
      *allocated+=tiles.allocatedSize;
      auto cmd=[queue commandBuffer];auto e=[cmd computeCommandEncoder];
      [e setComputePipelineState:pack];[e setBuffer:head offset:0 atIndex:0];[e setBuffer:tiles offset:0 atIndex:1];
      [e dispatchThreads:MTLSizeMake(packed.size()/2,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
      [e endEncoding];submitSpine(cmd,"pack_head");
      if(cmd.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error("head tile packing");
      buffers.tiles=(__bridge void *)tiles;
    }
    if (!top) throw std::runtime_error("shortlist pipeline");
    auto raw=rank && std::getenv("SPLASH_SPINE_CHECK_HEAD")?[device newBufferWithLength:output.length options:MTLResourceStorageModeShared]:nil;
    if(rank && std::getenv("SPLASH_SPINE_CHECK_HEAD") && !raw)throw std::bad_alloc();
    if(raw)*allocated+=raw.allocatedSize;
    return [=](View x,std::array<Row,7> &scores,Shortlist &fast,GraphHead graphHead) {
      @autoreleasepool {
        unsigned depth=x.size()/2048;
        if (!depth || depth>7 || x.size()%2048) throw std::invalid_argument("DSpine2 Metal head input");
        id<MTLBuffer> native=(__bridge id<MTLBuffer>)graphHead.logits;
        if(native && (rank || depth!=7 || native.length<7*248320*4 || !tiles))throw std::logic_error("graph head layout");
        if(!native || graphHead.audit)std::memcpy(input.contents,x.data(),x.size_bytes());
        auto command=[queue commandBuffer];
        auto encoder=[command computeCommandEncoder];
        if(!native || graphHead.audit){
        [encoder setComputePipelineState:tiles?tiled:pipeline];
        [encoder setBuffer:tiles?tiles:head offset:0 atIndex:0];
        [encoder setBuffer:input offset:0 atIndex:1];
        [encoder setBuffer:output offset:0 atIndex:2];
        if(raw)[encoder setBuffer:raw offset:0 atIndex:3];
        [encoder setBytes:&depth length:4 atIndex:raw?4:3];
        [encoder dispatchThreads:MTLSizeMake(248320,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        }
        const bool compact=std::getenv("SPLASH_SPINE_TOPK");
        if (compact) {
          [encoder setComputePipelineState:top];
          [encoder setBuffer:native?native:output offset:0 atIndex:0];
          [encoder setBuffer:ids offset:0 atIndex:1];
          [encoder dispatchThreadgroups:MTLSizeMake(depth,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        }
        [encoder endEncoding];
        submitSpine(command,native?"graph_topk":"head");
        if (command.status!=MTLCommandBufferStatusCompleted) throw std::runtime_error("DSpine2 Metal head failed");
        id<MTLBuffer> reference=nil;
        if(tiles && (native?graphHead.audit:(std::getenv("SPLASH_SPINE_CHECK_HEAD") || (rank && std::getenv("SPLASH_SPINE_CHECK_TOPK"))))){
          auto ref=[device newBufferWithLength:output.length options:MTLResourceStorageModeShared];
          if(!ref)throw std::bad_alloc();
          auto cmd=[queue commandBuffer];auto e=[cmd computeCommandEncoder];
          [e setComputePipelineState:pipeline];[e setBuffer:head offset:0 atIndex:0];[e setBuffer:input offset:0 atIndex:1];
          [e setBuffer:ref offset:0 atIndex:2];[e setBytes:&depth length:4 atIndex:3];
          [e dispatchThreads:MTLSizeMake(248320,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
          [e endEncoding];submitSpine(cmd,"head_reference");
          if(cmd.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error("head reference dispatch");
          reference=ref;
          if(native && std::memcmp(native.contents,ref.contents,depth*248320*4))throw std::runtime_error("native head logits mismatch");
          if(raw && std::memcmp(raw.contents,ref.contents,depth*248320*4))throw std::runtime_error("raw tiled logits mismatch");
          if(rank){
            for(unsigned j=0;j<depth*248320;++j){
              float v=bf(static_cast<const float *>(ref.contents)[j]);
              unsigned u=v==0?0:std::bit_cast<unsigned>(v)>>16;
              if(!std::isfinite(v) || static_cast<const float *>(output.contents)[j]!=float(u&32768?65535-u:u+32768))throw std::runtime_error("head rank mismatch");
            }
          }else if(std::memcmp(output.contents,ref.contents,depth*248320*4))throw std::runtime_error("tiled head logits mismatch");
        }
        for (unsigned i=0;i<depth;++i) {
          auto p=static_cast<const float *>(reference?reference.contents:native?native.contents:output.contents)+i*248320;
          if (compact) {
            auto first=static_cast<const unsigned *>(ids.contents)+i*1024;
            fast[i].assign(first,first+1024);
            if (std::getenv("SPLASH_SPINE_CHECK_TOPK")) {
              std::vector<unsigned> ref(248320);
              std::iota(ref.begin(),ref.end(),0u);
              std::partial_sort(ref.begin(),ref.begin()+1024,ref.end(),[&](unsigned a,unsigned b){return bf(p[a])==bf(p[b])?a<b:bf(p[a])>bf(p[b]);});
              if (!std::equal(fast[i].begin(),fast[i].end(),ref.begin())) throw std::runtime_error("GPU shortlist mismatch");
            }
            continue;
          }
          scores[i].assign(p,p+248320);
        }
        if(native && std::getenv("SPLASH_SPINE_TRACE_CONTEXT"))std::fprintf(stderr,"spine_graph_head %s\n",graphHead.audit?"strict":"fast");
      }
    };
  }
}
}
