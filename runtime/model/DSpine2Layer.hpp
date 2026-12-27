#pragma once
#include "DSpine2Gdn.hpp"
#include "DSpine2Qsa.hpp"
namespace splash::model::spine_cpu {
struct LayerOutput { Row mixed,hidden; };
struct LayerInput { Row hidden,normalized; };
inline Row layerNorm(const DSpine2Weights &w,const std::string &key,View x) {
  auto gain=load(w,key);
  Row result;
  for (size_t i=0;i<x.size();i+=2048) append(result,norm(x.subspan(i,2048),gain));
  return result;
}

// Both halves reuse the dynamic coefficients computed from the pre-norm rows.
struct SublayerConv {
  Row base,coeff;
  SublayerConv(Row b,Row c):base(std::move(b)),coeff(std::move(c)){}
  SublayerConv(const DSpine2Weights &w,const std::string &p,View hn)
      : base(load(w,p+"base_kernel")) {
    coeff=project(w,p+"kernel_projection.weight",hn);
  }
  Row apply(View x,View residual={}) const {
    const size_t half=residual.empty()?0:1;
    if (x.size()!=coeff.size()*4 || (half && residual.size()!=x.size()))
      throw std::invalid_argument("SDCB row count");
    Row y(x.size());
    for (size_t i=0;i<x.size();++i) {
      size_t col=i%2048, b=half*4096+col, c=i/2048*512+half*256+col/16;
      float prev=i<2048?0:x[i-2048];
      float value=bf((base[b]+coeff[c])*x[i]+(base[b+2048]+coeff[c+128])*prev);
      y[i]=half?bf(residual[i]+value):value;
    }
    return y;
  }
};

inline LayerOutput draftLayer(const DSpine2Weights &w,unsigned layer,View x,View steer,
                              const QsaHistory &history,View boundary,unsigned mask,View state,
                              unsigned position) {
  if (layer>=5 || x.empty() || x.size()%2048 || x.size()>7*2048)
    throw std::invalid_argument("DSpine2 layer input");
  const auto p="layers."+std::to_string(layer)+".";
  const bool graph=w.batch && std::getenv("SPLASH_SPINE_LAYER_GRAPH");
  const bool check=std::getenv("SPLASH_SPINE_CHECK_LAYER");
  const auto &native=history.nativeLayer;
  const bool layer0=!native.hidden.empty();
  auto compare=[&](const char *stage,View got,View ref){
    if(!layer0)return;
    if(got.size()!=ref.size())throw std::logic_error("native layer shape");
    for(size_t j=0;j<got.size();++j)if(!std::isfinite(got[j]) || got[j]!=ref[j])
      throw std::runtime_error(std::string("native layer mismatch ")+stage+" "+std::to_string(j)+" "+std::to_string(got[j])+" / "+std::to_string(ref[j]));
  };
  if(layer0){
    const bool guided=(layer>=1 && layer<=4) && history.guided.buffer && steer.size()==x.size() && history.nativeAttention.rows==7;
    if((history.nativeGdn.empty()?layer!=unsigned(!history.nativeInput.empty()):(layer!=2 && layer!=3 && !guided)) || (!guided && !steer.empty()) || x.size()!=7*2048 || !graph)throw std::logic_error("native layer contract");
    if(layer && native.audit)compare("transition",history.nativeInput,x);
    if(!native.audit){
      if(std::getenv("SPLASH_SPINE_TRACE_CONTEXT"))std::fprintf(stderr,"spine_layer%u_consumed fast\n",layer);
      return {{},Row(native.hidden.begin(),native.hidden.end())};
    }
  }
  Row h;
  Row projected;
  Row wyInputs;
  bool resident=false;
  const bool joinQkv=graph && std::getenv("SPLASH_SPINE_JOIN_QKV") && std::getenv("SPLASH_SPINE_GROUP_QKV");
  if(joinQkv && !steer.empty() && steer.size()!=x.size())throw std::invalid_argument("attention steer shape");
  auto prepare=[&](View src,std::string normName,std::string conv){
    if (!graph) {
      auto hn=layerNorm(w,p+normName,src);
      SublayerConv c(w,p+conv,hn);h=c.apply(hn);return c;
    }
    Row packed(src.begin(),src.end()),base=load(w,p+conv+"base_kernel");
    append(packed,load(w,p+normName));append(packed,base);
    Row y(src.size()+src.size()/4);
    auto kernel=&w.tensor(p+conv+"kernel_projection.weight");
    if(joinQkv && conv=="attn_conv."){
      resident=history.attendGpu && std::getenv("SPLASH_SPINE_QSA_GRAPH") && std::getenv("SPLASH_SPINE_QKV_LINK");
      auto q=p+"qsa_reader.";
      if(steer.empty())packed.resize(packed.size()+src.size());else append(packed,steer);
      const auto start=y.size();y.resize(start+src.size()/2048*9216);
      std::vector<const SourceTensor *> plan{kernel,&w.tensor(q+"q_proj.weight"),&w.tensor(q+"k_proj.weight"),&w.tensor(q+"v_proj.weight")};
      if(std::getenv("SPLASH_SPINE_JOIN_WY") && (!w.wyInput || std::getenv("SPLASH_SPINE_CHECK_STATE")) && DSpine2Layout::modes[layer]==DSpine2Layout::Mode::InBlockWY){
        if(boundary.size()!=6144)throw std::invalid_argument("WY boundary");
        append(packed,boundary);
        for(auto name:{"q_proj.weight","in_proj_z.weight","kv_proj.weight","in_proj_a.weight","in_proj_b.weight"})plan.push_back(&w.tensor(p+"gdn_reader."+name));
        auto end=y.size();y.resize(end+24576+src.size()/2048*12352);
        w.batch(plan,packed,y,true,{},{},resident?"resident_wy":"joined_wy");
        wyInputs.assign(y.begin()+end,y.end());y.resize(end);
      }else w.batch(plan,packed,y,true,{},{},resident?"resident_qkv":"joined_qkv");
      if(!resident || std::getenv("SPLASH_SPINE_CHECK_LOCAL") || std::getenv("SPLASH_SPINE_CHECK_GROUP"))projected.assign(y.begin()+start,y.end());
      y.resize(start);
    }else w.batch(std::array{kernel},packed,y,true,{});
    h.assign(y.begin(),y.begin()+src.size());
    Row coeff(y.begin()+src.size(),y.end());
    if(check){auto hn=layerNorm(w,p+normName,src);SublayerConv c(w,p+conv,hn);
      if(c.coeff!=coeff || c.apply(hn)!=h) throw std::runtime_error("SDCB mismatch "+p+conv);}
    return SublayerConv(std::move(base),std::move(coeff));
  };
  const auto &f=history.guided;
  auto attn=[&]{
    if(!f.buffer)return prepare(x,"input_layernorm.weight","attn_conv.");
    if((layer<1 || layer>4) || !joinQkv || !history.attendGpu || !std::getenv("SPLASH_SPINE_QSA_GRAPH") || !std::getenv("SPLASH_SPINE_QKV_LINK") ||
       x.size()!=14336 || steer.size()!=x.size() || f.h.size()!=x.size() || f.coeff.size()!=3584 || f.qkv.size()!=64512)throw std::logic_error("guided front contract");
    if(f.audit){
      auto ref=prepare(x,"input_layernorm.weight","attn_conv.");
      auto checkView=[](View a,View b,const char *stage){if(a.size()!=b.size() || std::memcmp(a.data(),b.data(),a.size_bytes()))throw std::logic_error(stage);};
      checkView(f.normalized,layerNorm(w,p+"input_layernorm.weight",x),"fifth RMS");
      checkView(f.h,h,"fifth SDCB");
      if(f.hq.size()!=h.size() || f.hkv.size()!=h.size())throw std::logic_error("fifth steer shape");
      for(size_t i=0;i<h.size();++i)if(bf(f.coeff[i/4])!=ref.coeff[i/4] || f.hq[i]!=bf(h[i]+steer[i]) || f.hkv[i]!=bf(h[i]+.5f*steer[i]))throw std::logic_error("fifth coeff/steer");
      checkView(f.qkv,projected,"fifth QKV");
      return ref;
    }
    resident=true;h.assign(f.h.begin(),f.h.end());
    Row coeff(f.coeff.begin(),f.coeff.end());for(auto &v:coeff)v=bf(v);
    return SublayerConv(load(w,p+"attn_conv.base_kernel"),std::move(coeff));
  }();
  const bool join=graph && std::getenv("SPLASH_SPINE_JOIN_OUTPUT");
  const bool gated=DSpine2Layout::modes[layer]!=DSpine2Layout::Mode::None;
  Row go,mid;
  std::function<void()> parallelWork;
  if(gated && !layer0 && !history.nativeAttention.rows && history.attendGpu && std::getenv("SPLASH_SPINE_QSA_GRAPH") && std::getenv("SPLASH_SPINE_OVERLAP_GDN")){
    parallelWork=[&]{go=gdnReader(w,layer,h,steer,boundary,mask,state,std::move(wyInputs));};
  }
  auto [ao,stats]=qsaReader(w,layer,h,steer,position,history,join,std::move(projected),std::move(parallelWork),resident);
  if(layer==4 && !history.nativeGdn.empty()){
    if(!f.buffer || history.nativeGdn.size()!=x.size() || history.nativeState.size()!=state.size())throw std::logic_error("fifth WY contract");
    if(f.audit){
      auto ref=gdnReader(w,layer,h,steer,boundary,mask,state,std::move(wyInputs));
      if(ref.size()!=x.size() || std::memcmp(ref.data(),history.nativeGdn.data(),x.size_bytes()) || std::memcmp(state.data(),history.nativeState.data(),state.size_bytes()))throw std::logic_error("fifth WY mismatch");
    }
    go.assign(history.nativeGdn.begin(),history.nativeGdn.end());
    if(std::getenv("SPLASH_SPINE_TRACE_CONTEXT"))std::fprintf(stderr,"spine_fifth_wy %s\n",f.audit?"strict":"fast");
  }
  if(gated && go.empty())go=gdnReader(w,layer,h,steer,boundary,mask,state,std::move(wyInputs));
  if(gated && layer0){compare("state",history.nativeState,state);compare("read GDN",history.nativeGdn,go);}
  if(graph){
    Row packed=join?Row(x.size()):ao;append(packed,x);append(packed,attn.coeff);append(packed,attn.base);
    auto g=p+"clsm_gate.";
    auto down=&w.tensor(p+"qsa_reader.o_adapt_down.weight"),up=&w.tensor(p+"qsa_reader.o_adapt_up.weight");
    mid.resize(x.size()*(check?4:1));
    std::vector<const SourceTensor *> mats{down,up};
    if(gated){
      append(packed,h);append(packed,go);
      auto sw=load(w,g+"s_down.weight"),bias=load(w,g+"s_down.bias");
      for(size_t i=0;i<stats.size();i+=32)for(unsigned j=0;j<128;++j){
        auto row=sw.begin()+j*32;
        packed.push_back(std::inner_product(row,row+32,stats.begin()+i,0.f)+bias[j]);
      }
      append(packed,load(w,g+"base_scale"));
      mats.insert(mats.end(),{&w.tensor(g+"h_down.weight"),&w.tensor(g+"gate_up.weight")});
    }
    if(join){append(packed,ao);mats.insert(mats.begin(),&w.tensor(p+"qsa_reader.o_proj.weight"));}
    if(join && std::getenv("SPLASH_SPINE_LAYER_END") && std::getenv("SPLASH_SPINE_JOIN_MLP") && std::getenv("SPLASH_SPINE_FUSED")){
      append(packed,load(w,p+"post_attention_layernorm.weight"));append(packed,load(w,p+"mlp_conv.base_kernel"));
      mats.insert(mats.end(),{&w.tensor(p+"mlp_conv.kernel_projection.weight"),&w.tensor(p+"mlp.gate_proj.weight"),
                              &w.tensor(p+"mlp.up_proj.weight"),&w.tensor(p+"mlp.down_proj.weight")});
      Row both(2*x.size());w.batch(mats,packed,both,true,{},{},"layer_end");
      Row first(both.begin(),both.begin()+x.size()),last(both.begin()+x.size(),both.end());
      if(!check && !std::getenv("SPLASH_SPINE_CHECK_LINEAR"))return {std::move(first),std::move(last)};
      packed.resize(packed.size()-10240);mats.resize(mats.size()-4);
      w.batch(mats,packed,mid,true,{},{},"joined_adapter");
      if(!std::equal(first.begin(),first.end(),mid.begin()))throw std::runtime_error("layer mid mismatch");
      projected=std::move(last);
    }else w.batch(mats,packed,mid,true,{},{},join?"joined_adapter":"adapter");
    if(join && check)ao=project(w,p+"qsa_reader.o_proj.weight",ao);
    if(check)compare("output",native.output,ao);
  }
  if(!graph || check){
  auto latent=silu(project(w,p+"qsa_reader.o_adapt_down.weight",ao));
  auto delta=project(w,p+"qsa_reader.o_adapt_up.weight",latent);
  for (size_t j=0;j<ao.size();++j) ao[j]=bf(ao[j]+delta[j]);
  if (DSpine2Layout::modes[layer]!=DSpine2Layout::Mode::None) {
    auto g=p+"clsm_gate.";
    auto sw=load(w,g+"s_down.weight"), bias=load(w,g+"s_down.bias"), base=load(w,g+"base_scale");
    for (size_t i=0;i<x.size();i+=2048) {
      auto lat=linear(w,g+"h_down.weight",View(h).subspan(i,2048));
      for (size_t j=0;j<128;++j) {
        auto row=sw.begin()+j*32;
        lat[j]+=std::inner_product(row,row+32,stats.begin()+i/2048*32,0.f)+bias[j];
      }
      auto act=silu(std::move(lat));
      if(graph)for(size_t j=0;j<128;++j)if(act[j]!=mid[3*x.size()+i/16+j])throw std::runtime_error("activation mismatch "+p+std::to_string(act[j])+" vs "+std::to_string(mid[3*x.size()+i/16+j]));
      auto dyn=linear(w,g+"gate_up.weight",act);
      if(layer0){compare("CLSM activation",history.nativeAct.subspan(i/16,128),act);compare("CLSM gate",history.nativeDyn.subspan(i,2048),dyn);}
      if(graph)for(size_t j=0;j<2048;++j)if(dyn[j]!=bf(mid[2*x.size()+i+j]))throw std::runtime_error("dynamic mismatch "+p);
      for (size_t j=0;j<2048;++j)
        ao[i+j]=bf(ao[i+j]+bf(go[i+j]*(base[j]+.5f*std::tanh(dyn[j]))));
    }
  }
  compare("mixed",native.mixed,ao);
  auto ref=attn.apply(ao,x);
  compare("residual",native.mid,ref);
  if(graph){if(!std::equal(ao.begin(),ao.end(),mid.begin()+x.size()))throw std::runtime_error("mixed mismatch "+p);mid.resize(x.size());}
  if(graph && ref!=mid)throw std::runtime_error("adapter mismatch "+p);
  mid=std::move(ref);
  }
  Row joinedMlp;
  if(graph && std::getenv("SPLASH_SPINE_JOIN_MLP") && std::getenv("SPLASH_SPINE_FUSED")){
    Row packed=mid,base=load(w,p+"mlp_conv.base_kernel");
    append(packed,load(w,p+"post_attention_layernorm.weight"));append(packed,base);
    Row y(mid.size());
    w.batch(std::array{&w.tensor(p+"mlp_conv.kernel_projection.weight"),&w.tensor(p+"mlp.gate_proj.weight"),
                       &w.tensor(p+"mlp.up_proj.weight"),&w.tensor(p+"mlp.down_proj.weight")},packed,y,true,{},{},"joined_mlp");
    joinedMlp=std::move(y);
    if(!projected.empty() && projected!=joinedMlp)throw std::runtime_error("layer end mismatch");
    if(!check && !std::getenv("SPLASH_SPINE_CHECK_LINEAR"))return {mid,std::move(joinedMlp)};
  }
  auto mlp=prepare(mid,"post_attention_layernorm.weight","mlp_conv.");
  if(layer0){compare("norm",native.normalized,layerNorm(w,p+"post_attention_layernorm.weight",mid));compare("conv",native.conv,h);}
  Row fused;
  if (w.batch && std::getenv("SPLASH_SPINE_FUSED")) {
    fused.resize(h.size());
    w.batch(std::array{&w.tensor(p+"mlp.gate_proj.weight"),&w.tensor(p+"mlp.up_proj.weight"),
                       &w.tensor(p+"mlp.down_proj.weight")},h,fused,true,{});
    for (auto &v:fused) v=bf(v);
    if(layer0){
      compare("down",native.down,fused);compare("hidden",native.hidden,mlp.apply(fused,mid));
      if(std::getenv("SPLASH_SPINE_TRACE_CONTEXT"))std::fprintf(stderr,"spine_layer%u_consumed strict\n",layer);
    }
    if(!joinedMlp.empty() && joinedMlp!=mlp.apply(fused,mid))throw std::runtime_error("joined MLP mismatch "+p);
    if (!std::getenv("SPLASH_SPINE_CHECK_LINEAR")) return {mid,mlp.apply(fused,mid)};
  }
  auto gate=project(w,p+"mlp.gate_proj.weight",h);
  auto up=project(w,p+"mlp.up_proj.weight",h);
    for (size_t j=0;j<gate.size();++j)
      gate[j]=bf(gate[j]/(1+std::exp(-gate[j]))*up[j]);
  auto mo=project(w,p+"mlp.down_proj.weight",gate);
  if (!fused.empty() && fused!=mo) throw std::runtime_error("fused MLP mismatch");
  return {mid,mlp.apply(mo,mid)};
}

// For layers 0..3 the caller supplies the hidden rows AFTER the QSP write.
inline LayerInput layerInput(const DSpine2Weights &w,unsigned completed,View x,View context) {
  if (completed>=5 || x.empty() || x.size()%2048 || x.size()>7*2048 ||
      (!context.empty() && context.size()!=2048)) throw std::invalid_argument("DSpine2 layer transition");
  Row h(x.begin(),x.end());
  if (completed<4 && !context.empty())
    for (size_t i=0;i<h.size();++i) h[i]=bf(h[i]+context[i%2048]);
  auto key=completed==4?"norm.weight":"layers."+std::to_string(completed+1)+".input_layernorm.weight";
  return {h,layerNorm(w,key,h)};
}
}
