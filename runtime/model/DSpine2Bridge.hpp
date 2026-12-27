#pragma once
#include "DSpine2Entry.hpp"
#include <functional>
namespace splash::model::spine_cpu {
using TargetRow = std::function<void(bool, unsigned, std::span<float>)>;
struct BridgeOutput { Row embeddings,spine,hidden,steer; };
template<class T> inline std::vector<T> bridgeTable(const DSpine2Weights &w,std::string_view key) {
  auto bytes=w.tensor(key).bytes;
  if (bytes%sizeof(T)) throw std::invalid_argument("bridge index width");
  std::vector<T> result(bytes/sizeof(T));
  w.read(key,0,{reinterpret_cast<uint8_t *>(result.data()),bytes});
  return result;
}
inline void softmax(Row &scores) {
  float peak=*std::max_element(scores.begin(),scores.end());
  double sum=0;
  for (auto &s:scores) { s=std::exp(s-peak); sum+=s; }
  for (auto &s:scores) s/=sum;
}
// TargetRow supplies one decoded output.weight (true) or token_embd.weight
// (false) row at a time; no full floating-point vocabulary allocation.
struct BridgeConstants {
  Row gates,rec;
  struct Hop { Row state,emb,read,steer,recGain; float beta,write; };
  std::array<Hop,4> hops;
  explicit BridgeConstants(const DSpine2Weights &w):gates(load(w,"bridge.gate_biases")),rec(load(w,"bridge.rec_gate_biases")) {
    auto temp=load(w,"bridge.raw_inv_temp"),read=load(w,"bridge.read_res_scales"),steer=load(w,"bridge.steer_scales"),write=load(w,"bridge.write_scales");
    for(unsigned i=0;i<4;++i){
      auto &p=hops[i];auto suffix="."+std::to_string(i)+".weight";
      p.state=load(w,"bridge.state_norms"+suffix);p.emb=load(w,"bridge.emb_norms"+suffix);
      p.read.assign(2048,read.at(i));p.steer.assign(2048,steer.at(i));
      p.beta=.5f+11.5f*(1.f/(1+std::exp(-temp.at(i))));p.write=write.at(i);
      p.recGain.resize(512);
      if(i)for(unsigned j=0;j<512;++j)p.recGain[j]=1.f/(1+std::exp(-rec.at((i-1)*512+j)));
    }
  }
  uint64_t bytes() const {
    size_t n=gates.capacity()+rec.capacity();
    for(auto &p:hops)n+=p.state.capacity()+p.emb.capacity()+p.read.capacity()+p.steer.capacity()+p.recGain.capacity();
    return sizeof(*this)+n*sizeof(float);
  }
};
struct BridgeReadView {
  View queries,routers;
  std::span<const uint32_t> ids,counts;
  bool audit=false;
  View scores{},prob{},aggregates{};
  View embeddings{},hn{},en{};
  View features{},spine{},steer{},write{};
  View residual{},fifthInput{};
  unsigned hop=4;
  View finalNorm{};
  void *logits=nullptr;
  std::span<const unsigned> topIds{};
  bool directIds=false;
  void *tailPack=nullptr;
  View nativeTail{},nativePicks{};
  View previous{};
};
inline BridgeOutput bridgeHop(const DSpine2Weights &w,unsigned hop,View h,View raw,View previous,const TargetRow &table,BridgeReadView read={}) {
  constexpr size_t H=2048,D=512;
  size_t B=h.size()/H;
  if (hop>=4 || !B || B>7 || h.size()!=B*H || raw.size()!=H ||
      previous.size()!=(hop?B*D:0)) throw std::invalid_argument("QSP bridge inputs");
  auto key=[&](std::string name){return "bridge."+name+"."+std::to_string(hop)+".weight";};
  auto sigmoid=[](float a){return 1.f/(1+std::exp(-a));};
  auto constants=w.bridgeConstants.get();
  std::unique_ptr<BridgeConstants> fallback;
  if(!constants){fallback=std::make_unique<BridgeConstants>(w);constants=fallback.get();}
  const auto &p=constants->hops[hop];
  const bool native=!read.queries.empty(),score=!read.aggregates.empty(),reference=!native || read.audit;
  if(native && (hop!=read.hop || B!=7 || read.queries.size()!=12288 || read.routers.size()!=6144 || read.counts.size()!=6 || read.ids.size()!=6*8704))throw std::logic_error("bridge native shape");
  const float beta=p.beta,write=p.write;
  const auto &readGain=p.read,&steerGain=p.steer;
  const bool prepared=!read.embeddings.empty();
  if(prepared && (!score || read.embeddings.size()!=B*H || read.hn.size()!=B*H || read.en.size()!=B*H))throw std::logic_error("bridge prepare shape");
  const bool borrowed=!read.fifthInput.empty() && !read.audit;
  if(borrowed && (!prepared || read.residual.size()!=h.size() || read.features.empty() || hop!=3))throw std::logic_error("fifth input contract");
  BridgeOutput out{{},Row(borrowed?0:B*D),Row(borrowed?0:h.size()),{}};
  Row queries,routers;
  if (B>1 && reference) {
    auto gain=load(w,key("read_norms"));
    for (size_t t=0;t+1<B;++t) append(queries,norm(h.subspan(t*H,H),gain));
    const bool graph=w.batch && std::getenv("SPLASH_SPINE_BRIDGE_GRAPH");
    Row joined;
    if(graph){
      joined.resize((B-1)*3072);
      w.batch(std::array{&w.tensor(key("read_gate")),&w.tensor(key("read_down")),&w.tensor(key("read_up")),&w.tensor(key("cluster_routers"))},queries,joined,false,readGain,{},"bridge_read");
      for(auto &v:joined)v=bf(v);
    }
    if(!graph || std::getenv("SPLASH_SPINE_CHECK_GROUP")){
    auto [g,down]=paired(w,key("read_gate"),key("read_down"),queries);
    for (size_t i=0;i<g.size();++i) g[i]=bf(g[i]*sigmoid(g[i])*down[i]);
    auto up=project(w,key("read_up"),g,readGain);
    for (size_t i=0;i<queries.size();++i) queries[i]=bf(queries[i]+up[i]);
    routers=project(w,key("cluster_routers"),queries);
    if(graph && (!std::equal(queries.begin(),queries.end(),joined.begin()) || !std::equal(routers.begin(),routers.end(),joined.begin()+queries.size())))throw std::runtime_error("Bridge read mismatch");
    }
    if(graph){routers.assign(joined.begin()+queries.size(),joined.end());std::copy_n(joined.begin(),queries.size(),queries.begin());}
  }
  constexpr size_t stride=8704;
  const bool fast=score && !read.audit;
  std::vector<int64_t> packed(fast?0:(B-1)*stride);
  std::vector<size_t> counts(fast?0:B-1);
  Row probabilities(packed.size()),aggregates(fast?0:(B-1)*2*H);
  if(reference){
  auto ids=bridgeTable<int64_t>(w,"bridge.core_ids");
  auto clusters=bridgeTable<int32_t>(w,"bridge.cluster_token_ids");
  auto novel=bridgeTable<uint8_t>(w,"bridge.cluster_is_novel");
  auto valid=bridgeTable<uint8_t>(w,"bridge.cluster_valid_mask");
  if(native && (!std::ranges::equal(queries,read.queries) || !std::ranges::equal(routers,read.routers)))throw std::logic_error("native bridge read mismatch");
  for (size_t t=0;t+1<B;++t) {
    auto router=std::span<float>(routers).subspan(t*1024,1024);
    auto candidates=ids;
    for (unsigned j=0;j<2;++j) {
      auto top=std::max_element(router.begin(),router.end());
      size_t start=(top-router.begin())*256;
      *top=-INFINITY;
      for (size_t i=start;i<start+256;++i)
        if (valid[i] && novel[i]) candidates.push_back(clusters[i]);
    }
    for (auto id:candidates) if (id<0 || id>=248320) throw std::invalid_argument("QSP vocabulary id");
    counts[t]=candidates.size();
    std::copy(candidates.begin(),candidates.end(),packed.begin()+t*stride);
  }
  }
  if(native){
    if(read.audit && (!std::ranges::equal(packed,read.ids) || !std::ranges::equal(counts,read.counts)))throw std::logic_error("native bridge pack mismatch");
    if(!fast){
    for(auto n:read.counts)if(n<8192 || n>stride)throw std::logic_error("bridge count");
    queries.assign(read.queries.begin(),read.queries.end());
    std::copy(read.ids.begin(),read.ids.end(),packed.begin());std::copy(read.counts.begin(),read.counts.end(),counts.begin());
    }
    if(std::getenv("SPLASH_SPINE_TRACE_CONTEXT"))std::fprintf(stderr,"spine_bridge_read_consumed %s\nspine_bridge_hop %u\n",read.audit?"strict":"fast",read.hop);
  }
  const bool check=std::getenv("SPLASH_SPINE_CHECK_BRIDGE");
  const bool cpu=!w.gather || check;
  Row row(cpu?H:0);
  if(score){
    if(!w.bridgeBatch || cpu || read.aggregates.size()!=(B-1)*2*H)throw std::logic_error("bridge score contract");
    if(read.audit){
      w.bridgeBatch(packed,queries,counts,beta,aggregates,read.scores,read.prob);
      if(std::memcmp(aggregates.data(),read.aggregates.data(),read.aggregates.size_bytes()))throw std::runtime_error("bridge native aggregate mismatch");
    }
    if(std::getenv("SPLASH_SPINE_TRACE_CONTEXT"))std::fprintf(stderr,"spine_bridge_score_consumed\n");
  }else if (B>1 && w.bridgeBatch && !check) {
    w.bridgeBatch(packed,queries,counts,beta,aggregates,{},{});
  } else {
  if (B>1 && w.gather) w.gather(true,packed,queries,probabilities);
  for (size_t t=0;t+1<B;++t) {
    auto candidates=std::span(packed).subspan(t*stride,counts[t]);
    auto q=View(queries).subspan(t*H,H);
    Row scores(counts[t]);
    std::copy_n(probabilities.begin()+t*stride,counts[t],scores.begin());
    for (size_t j=0;j<candidates.size();++j) {
      if (!w.gather || check) {
        table(true,candidates[j],row);
        float s=std::inner_product(q.begin(),q.end(),row.begin(),0.f);
        if (w.gather && scores[j]!=s) throw std::runtime_error("Bridge Q8 score mismatch");
        scores[j]=s;
      }
      scores[j]=beta*(j<8192?bf(scores[j]):scores[j]);
    }
    softmax(scores);
    for (auto &prob:scores) prob=bf(prob);
    auto dst=probabilities.begin()+t*stride;
    std::copy(scores.begin(),scores.end(),dst);
    std::fill(dst+counts[t],dst+stride,0.f);
  }
  if (B>1 && w.gather) w.gather(false,packed,probabilities,aggregates);
  }
  Row hostH,hostE,mods,steering;
  if(!prepared || read.audit){
  out.embeddings.reserve(B*H);append(out.embeddings,raw);
  for (size_t t=0;t+1<B;++t) {
    auto gpu=(score?read.aggregates:View(aggregates)).subspan(t*2*H,2*H);
    if(!cpu){
      for(size_t i=0;i<H;++i)out.embeddings.push_back(bf(bf(gpu[i])+gpu[H+i]));
      continue;
    }
    auto candidates=std::span(packed).subspan(t*stride,counts[t]);
    auto scores=View(probabilities).subspan(t*stride,counts[t]);
    Row core(H),dynamic(H);
    for (size_t j=0;j<scores.size();++j) {
      float prob=scores[j];
      if (!prob) continue;
      table(false,candidates[j],row);
      auto &sum=j<8192?core:dynamic;
      for (size_t i=0;i<H;++i) sum[i]+=prob*row[i];
    }
    for (size_t i=0;i<H;++i) {
      if (w.gather && check && (core[i]!=gpu[i] || dynamic[i]!=gpu[H+i]))
        throw std::runtime_error("Bridge Q5 aggregation mismatch");
      out.embeddings.push_back(w.gather?bf(bf(gpu[i])+gpu[H+i]):bf(bf(core[i])+dynamic[i]));
    }
  }
  const auto &hg=p.state,&eg=p.emb;
  for (size_t t=0;t<B;++t) {
    append(hostH,norm(h.subspan(t*H,H),hg));
    append(hostE,norm(View(out.embeddings).subspan(t*H,H),eg));
  }
  }
  if(prepared){
    if(read.audit){
      if(std::memcmp(out.embeddings.data(),read.embeddings.data(),read.embeddings.size_bytes()))throw std::logic_error("bridge embeddings mismatch");
      if(std::memcmp(hostH.data(),read.hn.data(),read.hn.size_bytes()))throw std::logic_error("bridge state RMS mismatch");
      if(std::memcmp(hostE.data(),read.en.data(),read.en.size_bytes()))throw std::logic_error("bridge embedding RMS mismatch");
    }
    if(!borrowed)out.embeddings.assign(read.embeddings.begin(),read.embeddings.end());
    if(std::getenv("SPLASH_SPINE_TRACE_CONTEXT"))std::fprintf(stderr,"spine_bridge_prepare_consumed %s\n",read.audit?"strict":"fast");
  }
  const View hn=prepared?read.hn:View(hostH),en=prepared?read.en:View(hostE);
  const auto &gates=constants->gates,&rec=constants->rec;
  auto group=[&]<size_t N>(View x,const std::array<std::string,N> &names) {
    std::array<Row,N> result;
    std::array<const SourceTensor *,N> matrices;
    size_t total=0;
    for (size_t i=0;i<N;++i) {
      auto &t=w.tensor(names[i]);
      if (t.shape.size()!=2 || t.shape[1]*B!=x.size() || t.dtype!="BF16") throw std::invalid_argument("Bridge projection shape");
      matrices[i]=&t;
      total+=B*t.shape[0];
    }
    if (!w.batch || std::getenv("SPLASH_SPINE_CHECK_LINEAR")) {
      for (size_t i=0;i<N;++i) result[i]=project(w,names[i],x);
      return result;
    }
    Row y(total);
    w.batch(matrices,x,y,false,{},{},names[0].c_str());
    size_t offset=0;
    for (size_t i=0;i<N;++i) {
      size_t count=B*matrices[i]->shape[0];
      result[i].resize(count);
      for (auto &v:result[i]) v=bf(y[offset++]);
    }
    return result;
  };
  const std::array<std::string,3> hiddenNames{"bridge.pfx_q.weight","bridge.gate_q.weight",key("ctx_mods")};
  const std::array<std::string,5> embedNames{"bridge.pfx_k.weight","bridge.pfx_v.weight","bridge.gate_e.weight","bridge.adj_v.weight",key("steer_e_projs")};
  std::array<Row,8> outputs;
  const bool joined=w.batch && std::getenv("SPLASH_SPINE_BRIDGE_END");
  const bool auditEnd=joined && std::getenv("SPLASH_SPINE_CHECK_GROUP");
  Row projections,deviceSpine;
  const bool nativeEnd=!read.features.empty();
  if(nativeEnd && (!prepared || read.features.size()!=8*B*D || read.spine.size()!=B*D || read.steer.size()!=B*H || read.write.size()!=B*H ||
      (read.previous.empty()?std::ranges::any_of(previous,[](float v){return v!=0.f;}):
       read.previous.size()!=previous.size() || std::memcmp(read.previous.data(),previous.data(),previous.size_bytes()))))throw std::logic_error("bridge features contract");
  if(!nativeEnd || read.audit){
  if(joined){
    Row inputs(hn.begin(),hn.end()),y(17*B*D);append(inputs,en);
    append(inputs,View(gates).subspan(hop*D,D));
    append(inputs,p.recGain);
    for(unsigned i=0;i<8;++i)inputs.push_back(.25f*std::exp2(float(i)/7));
    if(hop)append(inputs,previous);else inputs.resize(inputs.size()+B*D);
    std::array<const SourceTensor *,10> matrices;
    std::array<DSpine2Weights::InputRange,10> ranges;
    for(unsigned i=0;i<8;++i){
      matrices[i]=&w.tensor(i<3?hiddenNames[i]:embedNames[i-3]);
      ranges[i]={i<3?0u:unsigned(hn.size()),unsigned(B)};
    }
    matrices[8]=&w.tensor(key("steer_out_projs"));matrices[9]=&w.tensor(key("write_projs"));
    ranges[8]={0,unsigned(B)};ranges[9]={unsigned(2*B*D),unsigned(B)};
    w.batch(matrices,inputs,y,false,steerGain,ranges,"bridge_end");
    deviceSpine.assign(y.begin()+16*B*D,y.end());
    for(auto &v:y)v=bf(v);
    out.steer.assign(y.begin()+8*B*D,y.begin()+12*B*D);
    projections.assign(y.begin()+12*B*D,y.begin()+16*B*D);
    if(auditEnd)for(unsigned i=0;i<8;++i){
      outputs[i].assign(y.begin()+i*B*D,y.begin()+(i+1)*B*D);
      if(outputs[i]!=project(w,i<3?hiddenNames[i]:embedNames[i-3],i<3?hn:en))throw std::runtime_error("Bridge feature mismatch");
    }
  }else if(w.batch && std::getenv("SPLASH_SPINE_BRIDGE_GRAPH")){
    Row inputs(hn.begin(),hn.end()),y(8*B*D);append(inputs,en);
    std::array<const SourceTensor *,8> matrices;
    std::array<DSpine2Weights::InputRange,8> ranges;
    for(unsigned i=0;i<8;++i){
      matrices[i]=&w.tensor(i<3?hiddenNames[i]:embedNames[i-3]);
      ranges[i]={i<3?0u:unsigned(hn.size()),unsigned(B)};
    }
    w.batch(matrices,inputs,y,false,{},ranges,"bridge_features");
    for(auto &v:y)v=bf(v);
    for(unsigned i=0;i<8;++i){
      outputs[i].assign(y.begin()+i*B*D,y.begin()+(i+1)*B*D);
      if(std::getenv("SPLASH_SPINE_CHECK_GROUP") && outputs[i]!=project(w,i<3?hiddenNames[i]:embedNames[i-3],i<3?hn:en))throw std::runtime_error("Bridge feature mismatch");
    }
  }else{
    auto a=group(hn,hiddenNames);auto b=group(en,embedNames);
    std::move(a.begin(),a.end(),outputs.begin());std::move(b.begin(),b.end(),outputs.begin()+3);
  }
  auto &[qs,gqs,cxs,keys,values,ges,adjs,steers]=outputs;
  if(!joined || auditEnd)for (size_t t=0;t<B;++t) {
    auto slice=[&](View v){return v.subspan(t*D,D);};
    auto q=slice(qs),gq=slice(gqs),ge=slice(ges),adj=slice(adjs),cx=slice(cxs);
    auto se=slice(steers);
    Row steer(se.begin(),se.end());
    Row mod(D);
    for (size_t head=0;head<8;++head) {
      size_t start=head*64;
      Row scores;
      for (size_t j=0;j<=t;++j) {
        float dot=std::inner_product(q.begin()+start,q.begin()+start+64,keys.begin()+j*D+start,0.f);
        scores.push_back(dot/8-.25f*std::exp2(float(head)/7)*float(t-j));
      }
      softmax(scores);
      for (size_t i=start;i<start+64;++i) {
        float agg=0;
        for (size_t j=0;j<=t;++j) agg+=scores[j]*values[j*D+i];
        float u=sigmoid(gq[i]+ge[i]+gates[hop*D+i])*(agg+adj[i]);
        if (hop) u+=sigmoid(rec[(hop-1)*D+i])*previous[t*D+i];
        out.spine[t*D+i]=u;
        mod[i]=bf(u*(1+std::tanh(cx[i])));
        steer.push_back(bf(u));
      }
    }
    append(mods,mod);
    append(steering,steer);
  }
  if(joined){
    if(auditEnd && deviceSpine!=out.spine){
      size_t count=0;float err=0;for(size_t i=0;i<deviceSpine.size();++i)if(deviceSpine[i]!=out.spine[i]){++count;err=std::max(err,std::abs(deviceSpine[i]-out.spine[i]));}
      std::string rows;for(unsigned t=0;t<B;++t){unsigned c=0;for(unsigned j=t*D;j<(t+1)*D;++j)c+=deviceSpine[j]!=out.spine[j];rows+=" "+std::to_string(c);}
      throw std::runtime_error("bridge recurrent mismatch "+std::to_string(hop)+" "+std::to_string(count)+rows);
    }
    if(auditEnd && (out.steer!=project(w,key("steer_out_projs"),steering,steerGain) || projections!=project(w,key("write_projs"),mods)))throw std::runtime_error("bridge end mismatch");
    out.spine=std::move(deviceSpine);
  }else if(w.batch && std::getenv("SPLASH_SPINE_GROUP_EXTRA")){
    using R=DSpine2Weights::InputRange;
    Row packed=steering,y(2*B*H);append(packed,mods);
    w.batch(std::array{&w.tensor(key("steer_out_projs")),&w.tensor(key("write_projs"))},packed,y,false,steerGain,
            std::array{R{0,unsigned(B)},R{unsigned(steering.size()),unsigned(B)}},"bridge_outputs");
    for(auto &v:y)v=bf(v);
    out.steer.assign(y.begin(),y.begin()+B*H);projections.assign(y.begin()+B*H,y.end());
    if(std::getenv("SPLASH_SPINE_CHECK_GROUP") && (out.steer!=project(w,key("steer_out_projs"),steering,steerGain) || projections!=project(w,key("write_projs"),mods)))throw std::runtime_error("bridge outputs mismatch");
  }else{
    out.steer=project(w,key("steer_out_projs"),steering,steerGain);
    projections=project(w,key("write_projs"),mods);
  }
  }
  if(nativeEnd){
    if(read.audit){
      for(unsigned i=0;i<8;++i)if(outputs[i].size()!=B*D || std::memcmp(outputs[i].data(),read.features.data()+i*B*D,B*D*4))throw std::logic_error("bridge feature mismatch "+std::to_string(i));
      if(std::memcmp(out.spine.data(),read.spine.data(),B*D*4))throw std::logic_error("native spine mismatch");
      if(std::memcmp(out.steer.data(),read.steer.data(),B*H*4))throw std::logic_error("native steer mismatch");
      if(std::memcmp(projections.data(),read.write.data(),B*H*4))throw std::logic_error("native write mismatch");
    }
    if(!borrowed){out.spine.assign(read.spine.begin(),read.spine.end());out.steer.assign(read.steer.begin(),read.steer.end());}
    if(std::getenv("SPLASH_SPINE_TRACE_CONTEXT"))std::fprintf(stderr,"spine_bridge_features_consumed %s\n",read.audit?"strict":"fast");
  }
  const bool residual=!read.residual.empty();
  if(residual && (!nativeEnd || read.residual.size()!=h.size()))throw std::logic_error("bridge residual shape");
  if(!residual || read.audit)for (size_t t=0;t<B;++t) {
    auto src=h.subspan(t*H,H),proj=(nativeEnd?read.write:View(projections)).subspan(t*H,H);
    float rms=std::sqrt(std::max(squareMean(src),1e-30f));
    for (size_t i=0;i<H;++i) out.hidden[t*H+i]=bf(src[i]+rms*write*proj[i]);
  }
  if(residual){
    if(read.audit && std::memcmp(out.hidden.data(),read.residual.data(),h.size_bytes()))throw std::logic_error("bridge residual mismatch");
    if(!borrowed)out.hidden.assign(read.residual.begin(),read.residual.end());
    if(std::getenv("SPLASH_SPINE_TRACE_CONTEXT"))std::fprintf(stderr,"spine_bridge_residual_consumed %s\n",read.audit?"strict":"fast");
  }
  return out;
}
}
