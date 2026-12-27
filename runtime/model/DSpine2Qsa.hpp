#pragma once
#include "DSpine2Entry.hpp"
#include "ops/PagedKv.hpp"
#include "metal/abi/KvExtent.h"
#include <cstring>
#include <functional>
namespace splash::model::spine_cpu {
struct QsaPage {
  kv::Format format;
  bool valuesTokenMajor;
  std::span<const uint8_t> keys, values, keyScales, valueScales;
};
struct QsaFusion { View qg,scale,sink; Row angles,heads,stats; View expectedQ{},expectedK{}; std::function<void()> parallelWork{}; View qn{},kn{}; };
struct QsaHistory {
  Row keys, values;
  struct Source { std::array<uint64_t,4> planes; uint32_t token,major; };
  std::vector<Source> sources;
  std::vector<unsigned> positions;
  std::vector<uint16_t> indexKeys,indexQuery;
  unsigned indexPosition=0;
  std::function<void(void *,void *,const QsaHistory &)> encodeIndex;
  std::vector<void *> resources;
  void *nativeKv=nullptr;
  const unsigned *nativePositions=nullptr;
  struct NativeAttention {
    View query,localData,logs,prefix,merged,angles;
    unsigned rows=0;
  } nativeAttention;
  struct NativeLayer {
    View output,mixed,mid,normalized,conv,down,hidden;
    bool audit=false;
  } nativeLayer;
  View nativeInput;
  struct GuidedFront {
    View normalized,coeff,h,hq,hkv,qkv;
    void *buffer=nullptr;
    bool audit=false;
  } guided;
  View nativeGdn,nativeAct,nativeDyn,nativeState;
  std::function<void(const QsaHistory &,View,Row &,Row &,View,View,Row &,Row &,QsaFusion *)> attendGpu;
  // One selected row of one layer. The caller resolves the extent/page and
  // supplies its four slabs, not a GPU address or a whole pool.
  void append(const QsaPage &p, unsigned token) {
    const bool nv = p.format == kv::Format::Nvfp4;
    constexpr unsigned tokens = SPLASH_TARGET_KV_BLOCK_TOKENS;
    const unsigned width = nv ? 128 : 256, scales = nv ? 16 : 4;
    if ((!nv && p.format != kv::Format::Int8) || token >= tokens ||
        p.keys.size()!=2*tokens*width || p.values.size()!=p.keys.size() ||
        p.keyScales.size()!=2*tokens*scales || p.valueScales.size()!=p.keyScales.size())
      throw std::invalid_argument("invalid QSA KV page");
    auto decode = [&](bool value, Row &dst) {
      auto data = value ? p.values : p.keys;
      auto scale = value ? p.valueScales : p.keyScales;
      for (unsigned h=0; h<2; ++h) {
        const auto *s = scale.data()+splash_kv_scale_element(h,token)*scales;
        float factor = 0;
        if (!nv) std::memcpy(&factor,s,4);
        for (unsigned d=0; d<256; ++d) {
          unsigned col = nv ? d/2 : d;
          auto byte = data[value && !p.valuesTokenMajor ? splash_kv_value_element(h,token,col,width)
                                                        : splash_kv_key_element(h,token,col,width)];
          if (!nv) {
            dst.push_back(bf(std::bit_cast<int8_t>(byte)*factor));
            continue;
          }
          constexpr float magnitude[]{0,.5f,1,1.5f,2,3,4,6};
          unsigned code = (byte >> (4*(d%2))) & 15;
          int b = s[d/16], exponent = b>>3;
          if (b>=127) throw std::domain_error("nonfinite or negative NVFP4 scale");
          float m = exponent ? std::ldexp(float(8+(b&7)),exponent-10) : std::ldexp(float(b),-9);
          dst.push_back((code&8 ? -m : m)*magnitude[code&7]);
        }
      }
    };
    Row k,v;
    decode(false,k); decode(true,v);
    spine_cpu::append(keys,k); spine_cpu::append(values,v);
  }
};
struct QsaResult { Row heads,stats; };
inline Row qsaAngles(unsigned position,size_t rows){
  Row angles;
  for(size_t r=0;r<rows;++r)for(unsigned i=0;i<32;++i){
    float angle=float(position+r)*(1.f/std::pow(1e7f,float(i)/32));
    angles.push_back(std::cos(angle));angles.push_back(std::sin(angle));
  }
  return angles;
}
inline QsaResult qsaAttention(View qg,View k,View v,View qn,View kn,View scale,View sink,
                              unsigned position,const QsaHistory &history,std::function<void()> parallelWork={},size_t resident=0) {
  size_t rows = resident?resident:qg.size()/8192;
  if (!rows || rows>7 || ((!resident || !qg.empty()) && (qg.size()!=rows*8192 || k.size()!=rows*512 || v.size()!=k.size())) ||
      qn.size()!=256 || kn.size()!=256 || scale.size()!=4096 || sink.size()!=16 ||
      history.keys.size()%512 || history.values.size()!=history.keys.size())
    throw std::invalid_argument("QSA attention shape");
  const bool fuse=history.attendGpu && std::getenv("SPLASH_SPINE_QSA_GRAPH");
  const bool audit=std::getenv("SPLASH_SPINE_CHECK_LOCAL");
  QsaFusion fusion{qg,scale,sink,{},{},{}};
  fusion.parallelWork=std::move(parallelWork);
  if(resident){fusion.qn=qn;fusion.kn=kn;}
  fusion.angles=qsaAngles(position,rows);
  if(resident && !audit){
    Row logs,prefixes,localLogs,localValues;
    history.attendGpu(history,{},logs,prefixes,{},{},localLogs,localValues,&fusion);
    return {std::move(fusion.heads),std::move(fusion.stats)};
  }
  auto prep = [&](View x,View w,size_t row) {
    Row gain(w.begin(),w.end());
    for (auto &a : gain) a+=1;
    Row y = norm(x,gain);
    if(fuse && !audit)return y;
    for (unsigned i=0;i<32;++i) {
      float c=fusion.angles[row*64+i*2], s=fusion.angles[row*64+i*2+1], a=y[i], b=y[i+32];
      y[i]=bf(std::fma(a,c,-b*s)); y[i+32]=bf(std::fma(b,c,a*s));
    }
    return y;
  };
  Row keys;
  for (size_t i=0;i<rows*2;++i) append(keys,prep(k.subspan(i*256,256),kn,i/2));
  QsaResult out{Row(rows*4096),Row(rows*32)};
  Row queries,logs,prefixes;
  double err=0,energy=0,maxLog=0,maxAbs=0;
  size_t changed=0;
  for (size_t r=0;r<rows;++r) for (size_t h=0;h<16;++h) {
    auto q=prep(qg.subspan((r*16+h)*512,256),qn,r);
    for (size_t d=0;d<256;++d) queries.push_back(fuse && !audit?q[d]:bf(q[d]*bf(1+scale[h*256+d])));
  }
  Row localLogs,localValues;
  if(fuse && audit){
    fusion.expectedQ=queries;fusion.expectedK=keys;
    Row rawQ,rawK;
    for(auto gain:{qn,kn}){
      bool isQ=gain.data()==qn.data();Row g(gain.begin(),gain.end());for(auto &a:g)a+=1;
      for(unsigned j=0;j<rows*(isQ?16:2);++j)append(isQ?rawQ:rawK,norm(isQ?qg.subspan(j*512,256):k.subspan(j*256,256),g));
    }
    history.attendGpu(history,rawQ,logs,prefixes,rawK,v,localLogs,localValues,&fusion);
  }else if(history.attendGpu)history.attendGpu(history,queries,logs,prefixes,keys,v,localLogs,localValues,fuse?&fusion:nullptr);
  if(fuse && !audit)return {std::move(fusion.heads),std::move(fusion.stats)};
  for (size_t r=0;r<rows;++r) for (size_t h=0;h<16;++h) {
    View pair=qg.subspan((r*16+h)*512,512);
    auto q=View(queries).subspan((r*16+h)*256,256);
    auto attend = [&](View ks,View vs,size_t n,bool prefix) {
      Row scores(n), sum(256);
      if (!n) return std::pair{-INFINITY,sum};
      for (size_t j=0;j<n;++j) {
        auto start=j*512+(h/8)*256;
        scores[j]=std::inner_product(q.begin(),q.end(),ks.begin()+start,0.f)/16;
      }
      float peak=*std::max_element(scores.begin(),scores.end()), total=0;
      for (auto &a:scores) { a=std::exp(a-peak); total+=a; }
      for (size_t j=0;j<n;++j) {
        float p=scores[j]/total;
        if (prefix) p=bf(p);
        for (size_t d=0;d<256;++d) sum[d]+=p*vs[j*512+(h/8)*256+d];
      }
      return std::pair{peak+std::log(total),sum};
    };
    float lb; Row block;
    if(localLogs.empty())std::tie(lb,block)=attend(keys,v,r+1,false);
    else {
      size_t i=r*16+h;lb=localLogs[i];block.assign(localValues.begin()+i*256,localValues.begin()+(i+1)*256);
      if(std::getenv("SPLASH_SPINE_CHECK_LOCAL")){
        auto [ref,values]=attend(keys,v,r+1,false);
        if(!std::isfinite(lb) || std::abs(lb-ref)>1e-5f)throw std::runtime_error("QSA local normalizer mismatch");
        for(unsigned j=0;j<256;++j)if(!std::isfinite(block[j]) || std::abs(block[j]-values[j])>1e-5f*(1+std::abs(values[j])))throw std::runtime_error("QSA local output mismatch");
      }
    }
    auto [lp,prefix]=attend(history.keys,history.values,history.keys.size()/512,true);
    if (history.attendGpu) {
      size_t i=r*16+h;
      auto start=prefixes.begin()+i*256;
      if (!std::isfinite(logs[i])) throw std::runtime_error("invalid GPU QSA normalizer");
      if (!history.keys.empty()) {
        maxLog=std::max(maxLog,std::abs(double(logs[i])-lp));
        for (unsigned j=0;j<256;++j) {
          double diff=double(start[j])-prefix[j];
          if (!std::isfinite(diff)) throw std::runtime_error("invalid QSA prefix");
          maxAbs=std::max(maxAbs,std::abs(diff));
          changed+=diff!=0; err+=diff*diff; energy+=double(prefix[j])*prefix[j];
        }
      }
      lp=logs[i]; std::copy_n(start,256,prefix.begin());
    }
    auto addLog=[](float a,float b){return std::max(a,b)+std::log1p(std::exp(-std::abs(a-b)));};
    float l=addLog(lb,lp), all=addLog(l,sink[h]);
    float wb=std::exp(lb-all), wp=std::exp(lp-all);
    for (size_t d=0;d<256;++d)
      out.heads[(r*16+h)*256+d]=bf((wb*block[d]+wp*prefix[d])/(1+std::exp(-pair[256+d])));
    out.stats[r*32+h]=1/(1+std::exp(l-sink[h]));
    out.stats[r*32+16+h]=std::tanh(.1f*l);
  }
  if (history.attendGpu && !history.keys.empty()) {
    double rel=std::sqrt(err/std::max(energy,1e-30));
    std::fprintf(stderr,"QSAcheck %zu %zu %g %g %g\n",prefixes.size(),changed,maxAbs,maxLog,rel);
    if (maxLog>1e-4 || rel>1e-3) throw std::runtime_error("QSA prefix mismatch");
  }
  if(fuse){
    double err=0,energy=0;
    for(size_t i=0;i<out.heads.size();++i){double d=out.heads[i]-fusion.heads[i];err+=d*d;energy+=double(out.heads[i])*out.heads[i];}
    if(!std::isfinite(err) || err>1e-6*std::max(energy,1e-30))throw std::runtime_error("QSA merged heads mismatch");
    for(size_t i=0;i<out.stats.size();++i)if(!std::isfinite(fusion.stats[i]) || std::abs(out.stats[i]-fusion.stats[i])>1e-5f)throw std::runtime_error("QSA stats mismatch");
    return {std::move(fusion.heads),std::move(fusion.stats)};
  }
  return out;
}

// Returns the projected hidden rows and the per-head CLSM statistics.
inline QsaResult qsaReader(const DSpine2Weights &weights,unsigned layer,View hidden,View steer,
                           unsigned position,const QsaHistory &history,bool deferOutput=false,Row projected={},std::function<void()> parallelWork={},bool resident=false) {
  if (layer>=5 || hidden.empty() || hidden.size()%2048 || hidden.size()>7*2048 ||
      (!steer.empty() && steer.size()!=hidden.size())) throw std::invalid_argument("QSA reader input");
  const std::string p="layers."+std::to_string(layer)+".qsa_reader.";
  if(resident && projected.empty()){
    const auto n=hidden.size()/2048;
    auto out=qsaAttention({},{},{},load(weights,p+"q_norm.weight"),load(weights,p+"k_norm.weight"),load(weights,p+"q_scale"),load(weights,p+"sink_logits"),position,history,std::move(parallelWork),n);
    if(!deferOutput)out.heads=project(weights,p+"o_proj.weight",out.heads);
    return out;
  }
  const bool joined=!projected.empty();
  const bool needInputs=!joined || std::getenv("SPLASH_SPINE_CHECK_GROUP");
  Row hq(needInputs?hidden.size():0),hkv(hq.size());
  for (size_t d=0;d<hq.size();++d) {
    float s=steer.empty()?0:steer[d];
    hq[d]=bf(hidden[d]+s); hkv[d]=bf(hidden[d]+.5f*s);
  }
  Row q,k,v;
  bool grouped=weights.batch && std::getenv("SPLASH_SPINE_GROUP_QKV");
  if(grouped){
    unsigned n=hidden.size()/2048;
    Row y=std::move(projected);
    if(!joined){
    Row packed=hq;append(packed,hkv);y.resize(n*9216);
    using R=DSpine2Weights::InputRange;
    weights.batch(std::array{&weights.tensor(p+"q_proj.weight"),&weights.tensor(p+"k_proj.weight"),&weights.tensor(p+"v_proj.weight")},packed,y,false,{},std::array{R{0,n},R{2048*n,n},R{2048*n,n}},"qsa_qkv");
    for(auto &z:y)z=bf(z);
    }
    if(y.size()!=n*9216)throw std::invalid_argument("joined QKV shape");
    q.assign(y.begin(),y.begin()+8192*n);k.assign(q.size()+y.begin(),y.end()-512*n);v.assign(y.end()-512*n,y.end());
  }
  if(!grouped || std::getenv("SPLASH_SPINE_CHECK_GROUP")){
    auto qr=project(weights,p+"q_proj.weight",hq);
    auto [kr,vr]=paired(weights,p+"k_proj.weight",p+"v_proj.weight",hkv);
    if(grouped && (q!=qr || k!=kr || v!=vr))throw std::runtime_error("QSA grouped projection mismatch");
    q=std::move(qr);k=std::move(kr);v=std::move(vr);
  }
  auto out=[&]{OpTime time{"qsa",p}; return qsaAttention(q,k,v,load(weights,p+"q_norm.weight"),load(weights,p+"k_norm.weight"),
                        load(weights,p+"q_scale"),load(weights,p+"sink_logits"),position,history,std::move(parallelWork),resident?hidden.size()/2048:0);}();
  if(!deferOutput)out.heads=project(weights,p+"o_proj.weight",out.heads);
  return out;
}
}
