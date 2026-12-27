#pragma once
#include "DSpine2Layer.hpp"
#include "DSpine2Bridge.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
namespace splash::model::spine_cpu {
struct DraftTimer {
  using Clock=std::chrono::steady_clock;
  bool enabled=std::getenv("SPLASH_SPINE_PROFILE")!=nullptr;
  Clock::time_point start=Clock::now();
  void mark(const char *phase,unsigned index=0) {
    if (!enabled) return;
    auto end=Clock::now();
    std::fprintf(stderr,"spine %s%u %.3f ms\n",phase,index,std::chrono::duration<double,std::milli>(end-start).count());
    start=end;
  }
};
struct DraftInputs {
  std::array<BridgeReadView,4> bridgeRead{};
  unsigned anchor=0, position=0, boundaryMask=0;
  unsigned depth=7;
  bool valid=false;
  Row previous=Row(2048), auxiliary=Row(5*2048);
  std::array<QsaHistory,5> history;
  std::array<Row,2> boundary{Row(3*2048),Row(3*2048)}, state;
};
struct GreedyStep { unsigned token=0; float confidence=0; Row corrected=Row(2048); };
// Score all seven rows together so the quantized head is read only once.
using Shortlist = std::array<std::vector<unsigned>,7>;
struct GraphHead { View normalized{}; void *logits=nullptr; bool audit=false,directIds=false,packed=false; View tail{},picks{}; };
using HeadScores=std::function<void(View,std::array<Row,7>&,Shortlist&,GraphHead)>;
inline Shortlist shortlist(View hidden,const TargetRow &table,const HeadScores &gpu={},GraphHead head={}) {
  constexpr unsigned vocab=248320, count=1024;
  std::array<Row,7> logits;
  const unsigned depth=hidden.size()/2048;
  if (!depth || depth>7 || hidden.size()%2048) throw std::invalid_argument("shortlist depth");
  if (!gpu) for (unsigned i=0;i<depth;++i) logits[i].resize(vocab);
  Row row(2048);
  if (gpu) {
    Shortlist fast;
    gpu(hidden,logits,fast,head);
    if (!fast[0].empty()) return fast;
    for (auto &scores:logits) for (auto &score:scores) {
      score=bf(score);
      if (!std::isfinite(score)) throw std::domain_error("nonfinite Metal shortlist score");
    }
  } else for (unsigned id=0;id<vocab;++id) {
    table(true,id,row);
    for (unsigned s=0;s<depth;++s) {
      float score=bf(std::inner_product(row.begin(),row.end(),hidden.begin()+s*2048,0.f));
      if (!std::isfinite(score)) throw std::domain_error("nonfinite DSpine2 shortlist score");
      logits[s][id]=score;
    }
  }
  Shortlist ids;
  for (unsigned s=0;s<depth;++s) {
    auto &v=ids[s];
    v.resize(vocab);
    std::iota(v.begin(),v.end(),0u);
    std::partial_sort(v.begin(),v.begin()+count,v.end(),[&](unsigned a,unsigned b){
      return logits[s][a]==logits[s][b]?a<b:logits[s][a]>logits[s][b];
    });
    v.resize(count);
  }
  return ids;
}

inline std::array<GreedyStep,7> causalTail(const DSpine2Weights &w,View hidden,View embeddings,
                                          View spine,unsigned cur,const TargetRow &table,const HeadScores &gpu={},GraphHead head={}) {
  constexpr size_t H=2048;
  const size_t depth=hidden.size()/H;
  if (!depth || depth>7 || hidden.size()!=depth*H || embeddings.size()!=depth*H || spine.size()!=depth*512 || cur>=248320)
    throw std::invalid_argument("DSpine2 tail inputs");
  DraftTimer timer;
  Shortlist ids;
  if(std::getenv("SPLASH_SPINE_CORE_HEAD")){
    auto core=bridgeTable<int64_t>(w,"bridge.core_ids");
    if(!w.gather || core.size()!=8192)throw std::logic_error("core head layout");
    for(size_t start=0;start<depth;start+=6){
      size_t rows=std::min<size_t>(6,depth-start);
      std::vector<int64_t> tokens(rows*8704);Row scores(tokens.size());
      for(size_t r=0;r<rows;++r)std::copy(core.begin(),core.end(),tokens.begin()+r*8704);
      w.gather(true,tokens,hidden.subspan(start*H,rows*H),scores);
      for(size_t r=0;r<rows;++r){
        auto &v=ids[start+r];v.resize(core.size());std::iota(v.begin(),v.end(),0u);
        auto p=scores.data()+r*8704;
        std::partial_sort(v.begin(),v.begin()+1024,v.end(),[&](unsigned i,unsigned j){return bf(p[i])==bf(p[j])?core[i]<core[j]:bf(p[i])>bf(p[j]);});
        v.resize(1024);for(auto &id:v)id=core[id];
      }
    }
  }else if(head.directIds && !head.audit && !std::getenv("SPLASH_SPINE_CHECK_TAIL")){
    if(std::getenv("SPLASH_SPINE_TRACE_CONTEXT"))std::fprintf(stderr,"spine_graph_head fast\nspine_graph_topk fast\n");
  }else ids=shortlist(hidden,table,gpu,head);
  timer.mark("shortlist");
  std::array<GreedyStep,7> result;
  if(std::getenv("SPLASH_SPINE_NO_TAIL")){
    for(size_t i=0;i<depth;++i)result[i].token=ids[i].front();
    return result;
  }
  Row keys,values,e(H),lm(H);
  const std::string p="tail_corrector.";
  const bool chain=w.batch && w.tailScore && std::getenv("SPLASH_SPINE_TAIL_FULL") && std::getenv("SPLASH_SPINE_TAIL_GRAPH") && std::getenv("SPLASH_SPINE_CHAIN");
  Row chained;
  if(chain){
    // Each slot has the normal Tail layout plus a gain for the innovation RMS.
    Row packed;
    if(!head.packed || head.audit || std::getenv("SPLASH_SPINE_CHECK_TAIL"))for(size_t s=0;s<depth;++s){
      append(packed,embeddings.subspan(s*H,H));
      Row u(512);for(size_t i=0;i<512;++i)u[i]=bf(spine[s*512+i]);
      append(packed,norm(u,load(w,"bridge.spine_norm.weight")));
      append(packed,hidden.subspan(s*H,H));packed.resize(packed.size()+2*H);
      for(auto name:{"h_norm.weight","embed_norm.weight","lm_norm.weight","pfx_norm.weight"})append(packed,load(w,p+name));
      packed.push_back(float(s));
      if(head.directIds && ids[s].empty())packed.resize(packed.size()+1024);
      else for(unsigned id:ids[s])packed.push_back(std::bit_cast<float>(id));
      append(packed,load(w,"bridge.innov_norm.weight"));packed.push_back(std::bit_cast<float>(cur));
    }
    auto matrices=std::array{&w.tensor("bridge.innov_down.weight"),&w.tensor("bridge.innov_up.weight"),
        &w.tensor(p+"gate_proj.weight"),&w.tensor(p+"up_proj.weight"),&w.tensor(p+"down_proj.weight"),
        &w.tensor(p+"pfx_q.weight"),&w.tensor(p+"pfx_k.weight"),&w.tensor(p+"pfx_v.weight"),&w.tensor(p+"pfx_o.weight")};
    const bool tokensOnly=std::getenv("SPLASH_SPINE_TOKENS_ONLY");
    if(tokensOnly){
      Row picks(depth);w.batch(matrices,packed,picks,true,{},{},"chain_tokens");
      for(size_t s=0;s<depth;++s){
        if(!(picks[s]>=0 && picks[s]<248320))throw std::domain_error("invalid chain winner");
        result[s].token=unsigned(picks[s]);
      }
      if(!std::getenv("SPLASH_SPINE_CHECK_TAIL"))return result;
    }
    chained.resize(depth*13312);
    w.batch(matrices,packed,chained,true,{},{},"chain");
    if(!head.tail.empty()){
      if(head.tail.size()!=chained.size())throw std::logic_error("Tail audit size");
      for(size_t i=0;i<chained.size();++i)if(std::bit_cast<unsigned>(chained[i])!=std::bit_cast<unsigned>(head.tail[i]))throw std::logic_error("native Tail mismatch at "+std::to_string(i));
      for(unsigned i=0;i<7;++i)if(head.picks[i]!=float(result[i].token))throw std::logic_error("native Tail winner mismatch");
      if(std::getenv("SPLASH_SPINE_TRACE_CONTEXT"))std::fprintf(stderr,"spine_tail_native strict\n");
    }
    if(tokensOnly)for(size_t s=0;s<depth;++s){
      auto first=chained.begin()+s*13312+12288;
      if(result[s].token!=ids[s][std::max_element(first,first+1024)-first])throw std::runtime_error("chain winner mismatch");
    }
  }
  for (size_t s=0;s<depth;++s) {
    if(chain && !std::getenv("SPLASH_SPINE_CHECK_TAIL")){
      auto slot=chained.begin()+s*13312;
      std::copy_n(slot+10240,H,result[s].corrected.begin());
      Row scores(slot+12288,slot+13312);
      for(float v:scores)if(!std::isfinite(v))throw std::domain_error("nonfinite chained score");
      auto winner=std::max_element(scores.begin(),scores.end())-scores.begin();
      softmax(scores);result[s].token=ids[s][winner];result[s].confidence=scores[winner];continue;
    }
    table(false,cur,e); table(true,cur,lm);
    Row diff(H),u(512);
    for (size_t i=0;i<H;++i) diff[i]=bf(e[i]-embeddings[s*H+i]);
    for (size_t i=0;i<512;++i) u[i]=bf(spine[s*512+i]);
    auto innov=norm(diff,load(w,"bridge.innov_norm.weight"));
    append(innov,norm(u,load(w,"bridge.spine_norm.weight")));
    Row m,q,k,v;
    const bool graph=w.batch && std::getenv("SPLASH_SPINE_TAIL_GRAPH");
    const bool full=graph && w.tailScore && std::getenv("SPLASH_SPINE_TAIL_FULL");
    const bool audit=std::getenv("SPLASH_SPINE_CHECK_TAIL");
    auto &step=result[s];
    Row scores(ids[s].size()),y;
    if (graph) {
      Row packed=innov;
      append(packed,hidden.subspan(s*H,H)); append(packed,e); append(packed,lm);
      for(auto name:{"h_norm.weight","embed_norm.weight","lm_norm.weight","pfx_norm.weight"}) append(packed,load(w,p+name));
      y.resize(full?13312:4*H);
      if(full){
        packed.push_back(float(s));
        for(unsigned id:ids[s]) packed.push_back(std::bit_cast<float>(id));
      }
      std::array matrices{&w.tensor("bridge.innov_down.weight"),&w.tensor("bridge.innov_up.weight"),
        &w.tensor(p+"gate_proj.weight"),&w.tensor(p+"up_proj.weight"),&w.tensor(p+"down_proj.weight"),
        &w.tensor(p+"pfx_q.weight"),&w.tensor(p+"pfx_k.weight"),&w.tensor(p+"pfx_v.weight"),&w.tensor(p+"pfx_o.weight")};
      w.batch(std::span(matrices).first(full?9:8),packed,y,true,{});
      if(chain && !std::equal(y.begin(),y.end(),chained.begin()+s*13312))throw std::runtime_error("chained Tail mismatch at "+std::to_string(s));
      if(!full || audit){
      auto it=y.begin();
      for(auto dst:{&m,&q,&k,&v}) { dst->assign(it,it+H); it+=H; for(auto &z:*dst) z=bf(z); }
      }
    }
    if (!graph || std::getenv("SPLASH_SPINE_CHECK_TAIL")) {
    auto prior=m;
    auto latent=silu(project(w,"bridge.innov_down.weight",innov));
    m=project(w,"bridge.innov_up.weight",latent);
    for (size_t i=0;i<H;++i) m[i]=bf(m[i]+hidden[s*H+i]);
    auto cat=norm(m,load(w,p+"h_norm.weight"));
    append(cat,norm(e,load(w,p+"embed_norm.weight")));
    append(cat,norm(lm,load(w,p+"lm_norm.weight")));
    auto [gate,up]=tailGroup(w,cat,std::array{p+"gate_proj.weight",p+"up_proj.weight"});
    for (size_t i=0;i<H;++i) gate[i]=bf(gate[i]/(1+std::exp(-gate[i]))*up[i]);
    auto sw=project(w,p+"down_proj.weight",gate);
    for (size_t i=0;i<H;++i) m[i]=bf(m[i]+sw[i]);
    auto mn=norm(m,load(w,p+"pfx_norm.weight"));
    auto refs=tailGroup(w,mn,std::array{p+"pfx_q.weight",p+"pfx_k.weight",p+"pfx_v.weight"});
    if (graph && (prior!=m || refs[0]!=q || refs[1]!=k || refs[2]!=v)) throw std::runtime_error("tail graph mismatch");
    q=std::move(refs[0]); k=std::move(refs[1]); v=std::move(refs[2]);
    }
    if(!full || audit){
    append(keys,k);
    append(values,v);
    Row attention(H);
    for (size_t head=0;head<16;++head) {
      size_t offset=head*128;
      Row scores(s+1);
      for (size_t j=0;j<=s;++j) {
        auto first=q.begin()+offset;
        float dot=std::inner_product(first,first+128,keys.begin()+j*H+offset,0.f);
        scores[j]=std::fma(-.25f*std::exp2(float(head)/15),float(s-j),dot/std::sqrt(128.f));
      }
      softmax(scores);
      for (size_t i=offset;i<offset+128;++i) {
        float sum=0;
        for (size_t j=0;j<=s;++j) sum+=scores[j]*values[j*H+i];
        attention[i]=bf(sum);
      }
    }
    auto correction=project(w,p+"pfx_o.weight",attention);
    for (size_t i=0;i<H;++i) step.corrected[i]=bf(m[i]+correction[i]);
    if (w.gather) {
      std::vector<int64_t> candidates(ids[s].begin(),ids[s].end());
      w.gather(true,candidates,step.corrected,scores);
    }
    if(full){
      if(std::getenv("SPLASH_SPINE_AUDIT_PREFIX")) {
        auto report=[&](View ref,unsigned at){
          double err=0,energy=0,peak=0;unsigned changed=0;
          for(float x:ref){double d=double(x)-y[at++];if(!std::isfinite(d))throw std::runtime_error("invalid prefix");changed+=d!=0;peak=std::max(peak,std::abs(d));err+=d*d;energy+=double(x)*x;}
          std::fprintf(stderr,"prefix_audit %u %zu %u %.9g %.9g %.9g\n",at,ref.size(),changed,peak,err,energy);
        };
        report(attention,8192);report(step.corrected,10240);report(scores,12288);
      } else {
      if(!std::equal(attention.begin(),attention.end(),y.begin()+8192)) throw std::runtime_error("prefix attention mismatch");
      if(!std::equal(step.corrected.begin(),step.corrected.end(),y.begin()+10240)) throw std::runtime_error("prefix corrected mismatch");
      if(!std::equal(scores.begin(),scores.end(),y.begin()+12288)) throw std::runtime_error("prefix scores mismatch");
      }
    }
    } else {
      std::copy_n(y.begin()+10240,H,step.corrected.begin());
      std::copy_n(y.begin()+12288,1024,scores.begin());
    }
    const bool check=std::getenv("SPLASH_SPINE_CHECK_LINEAR");
    for (size_t j=0;j<scores.size();++j) {
      if (!w.gather || check) {
        table(true,ids[s][j],lm);
        float score=std::inner_product(lm.begin(),lm.end(),step.corrected.begin(),0.f);
        if (w.gather && scores[j]!=score) throw std::runtime_error("tail score mismatch");
        scores[j]=score;
      }
      if (!std::isfinite(scores[j])) throw std::domain_error("nonfinite DSpine2 tail score");
    }
    auto winner=std::max_element(scores.begin(),scores.end())-scores.begin();
    softmax(scores);
    step.token=cur=ids[s][winner];
    step.confidence=scores[winner];
  }
  timer.mark("tail");
  return result;
}

inline std::array<GreedyStep,7> draftGreedy(const DSpine2Weights &w,const DraftInputs &in,const TargetRow &table,const HeadScores &gpu={}) {
  if (in.anchor>=248320 || in.previous.size()!=2048 || in.auxiliary.size()!=5*2048)
    throw std::invalid_argument("DSpine2 draft inputs");
  DraftTimer timer;
  Row raw(2048);
  table(false,in.anchor,raw);
  Row inputs=raw;
  append(inputs,in.previous); append(inputs,in.auxiliary);
  auto entry=dspineEntry(w,inputs,in.valid);
  Row hidden=std::move(entry.slots),spine,steer,embeddings;
  if (!in.depth || in.depth>7) throw std::invalid_argument("draft depth");
  hidden.resize(in.depth*2048);
  const QsaHistory empty;
  timer.mark("entry");
  const bool dual=in.valid && in.bridgeRead[0].queries.empty() && !in.history[1].nativeInput.empty() && !in.history[1].nativeLayer.audit;
  const unsigned start=dual?(!in.history[3].nativeGdn.empty()?3:!in.history[2].nativeGdn.empty()?2:1):0;
  if(dual){
    if(entry.link.context.size()!=5*2048 || in.history[1].nativeLayer.hidden.size()!=hidden.size())throw std::logic_error("dual layer handoff");
    if(std::getenv("SPLASH_SPINE_TRACE_CONTEXT"))for(unsigned i=0;i<start;++i)std::fprintf(stderr,"spine_layer%u_consumed fast\n",i);
    spine.resize(in.depth*512);embeddings.resize(in.depth*2048);
    std::copy(entry.link.context.begin()+(start+1)*2048,entry.link.context.end(),entry.context.begin()+(start+1)*2048);
  }
  // Bridge buffers live through the synchronous fifth layer and causal Tail.
  const auto &link=in.bridgeRead[3];
  const bool borrowed=!link.fifthInput.empty() && !link.audit;
  for (unsigned l=start;l<5;++l) {
    unsigned index=DSpine2Layout::gdnLayers[l]==38?1:0;
    auto omit=std::getenv("SPLASH_SPINE_SKIP_LAYER");
    bool bypass=omit && std::string_view(omit).find(char('0'+l))!=std::string_view::npos;
    const bool direct=l==4 && borrowed;
    if(direct && bypass)throw std::logic_error("cannot bypass linked fifth layer");
    auto layer=bypass?LayerOutput{{},std::move(hidden)}:draftLayer(w,l,direct?link.fifthInput:View(hidden),direct?link.steer:View(steer),in.valid?in.history[l]:empty,in.boundary[index],
                          in.valid?in.boundaryMask:0,in.valid?View(in.state[index]):View{},in.position);
    timer.mark("layer",l);
    if(!l && !entry.link.context.empty()){
      if(bypass)throw std::logic_error("native entry requires layer zero");
      std::copy_n(entry.link.context.begin()+2048,4*2048,entry.context.begin()+2048);
    }
    if (l==4) {
      GraphHead head{link.finalNorm,link.logits,link.audit,link.directIds,link.directIds && link.tailPack,link.nativeTail,link.nativePicks};
      if(!head.picks.empty() && !head.audit){
        std::array<GreedyStep,7> result{};
        for(unsigned i=0;i<7;++i)result[i].token=unsigned(head.picks[i]);
        if(std::getenv("SPLASH_SPINE_TRACE_CONTEXT"))std::fprintf(stderr,"spine_graph_head fast\nspine_graph_topk fast\nspine_tail_pack fast\nspine_tail_native fast\n");
        return result;
      }
      Row reference;
      if(!head.logits || head.audit)reference=layerInput(w,l,layer.hidden,{}).normalized;
      if(head.logits && (head.normalized.size()!=14336 || (head.audit && (reference.size()!=14336 || std::memcmp(reference.data(),head.normalized.data(),14336*4)))))throw std::logic_error("final RMS mismatch");
      HeadScores native;
      if(!link.topIds.empty()){
        if(!head.logits || link.topIds.size()!=7*1024)throw std::logic_error("graph shortlist shape");
        native=[&](View x,std::array<Row,7> &scores,Shortlist &ids,GraphHead h){
          if(h.audit)gpu(x,scores,ids,h);
          for(unsigned i=0;i<7;++i){
            auto row=link.topIds.subspan(i*1024,1024);
            if(h.audit && !std::ranges::equal(row,ids[i]))throw std::logic_error("graph shortlist mismatch");
            ids[i].assign(row.begin(),row.end());
          }
          if(std::getenv("SPLASH_SPINE_TRACE_CONTEXT")){
            if(!h.audit)std::fprintf(stderr,"spine_graph_head fast\n");
            std::fprintf(stderr,"spine_graph_topk %s\n",h.audit?"strict":"fast");
          }
        };
      }
      return causalTail(w,head.logits?head.normalized:View(reference),direct?link.embeddings:View(embeddings),direct?link.spine:View(spine),in.anchor,table,native?native:gpu,head);
    }
    auto skip=std::getenv("SPLASH_SPINE_SKIP_BRIDGE");
    if(skip && std::string_view(skip).find(char('0'+l))!=std::string_view::npos){
      if(spine.empty())spine.resize(in.depth*512);
      steer.clear();
      if(embeddings.empty())embeddings.resize(in.depth*2048);
      hidden=layerInput(w,l,layer.hidden,View(entry.context).subspan((l+1)*2048,2048)).hidden;
      continue;
    }
    auto bridge=bridgeHop(w,l,layer.hidden,raw,spine,table,in.bridgeRead.at(l));
    spine=std::move(bridge.spine); steer=std::move(bridge.steer);
    embeddings=std::move(bridge.embeddings);
    auto ctx=View(entry.context).subspan((l+1)*2048,2048);
    if(l!=3 || !borrowed)hidden=layerInput(w,l,bridge.hidden,ctx).hidden;
    if(l==3 && !link.fifthInput.empty()){
      if(link.fifthInput.size()!=7*2048 || (link.audit && (hidden.size()!=link.fifthInput.size() || std::memcmp(hidden.data(),link.fifthInput.data(),link.fifthInput.size_bytes()))))throw std::logic_error("fifth transition mismatch");
      if(std::getenv("SPLASH_SPINE_TRACE_CONTEXT"))std::fprintf(stderr,"spine_fifth_input %s\n",link.audit?"strict":"fast");
    }
    timer.mark("bridge",l);
  }
  throw std::logic_error("missing DSpine2 final layer");
}
}
