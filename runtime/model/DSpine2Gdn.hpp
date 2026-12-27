#pragma once
#include "DSpine2Entry.hpp"
#include "DSpine2.hpp"
#include "Qwen4Exp.hpp"
#include <cstring>
namespace splash::model::spine_cpu {
struct GdnOutput { Row raw,gated; };
// The caller supplies a synchronized running cell, never a compressed cache
// entry. The boundary hidden rows are separate from the target's conv history.
inline Row gdnSnapshot(std::span<const uint8_t> cell, unsigned draftLayer) {
  constexpr auto &target = kQwen4_35BLayout;
  constexpr auto layout = target.gdnStateLayout();
  static_assert(layout.recurrentGroups==32 && layout.recurrentRows==128 &&
                layout.recurrentColumns==128 && layout.format==ops::GdnStateFormat::Float32);
  if (draftLayer<2 || draftLayer>=5 || cell.size()!=layout.runningCellBytes())
    throw std::invalid_argument("invalid Qwen4 running cell");
  unsigned layer=DSpine2Layout::gdnLayers[draftLayer], index=0;
  for (unsigned i=0;i<layer;++i) index+=!target.isFullAttentionLayer(i);
  const auto offset=layout.convolutionBytes()+index*layout.recurrentLayerBytes();
  Row snapshot(32*128*128);
  std::memcpy(snapshot.data(),cell.data()+offset,snapshot.size()*sizeof(float));
  return snapshot;
}
// Projected sequence starts with three oldest-to-newest boundary rows.
// State is the committed [value head, value channel, key channel] snapshot.
inline GdnOutput gdnCore(bool wy, View x, View conv, unsigned mask, View state,
                         View z, View gain, View a, View b, View bias, View logA,
                         const DSpine2Weights::StateRead &read={},const DSpine2Weights::GdnGraph &graph={},
                         const SourceTensor *projection=nullptr,Row *projected=nullptr,const DSpine2Weights::WyFront &front={}) {
  constexpr size_t D=128, V=4096;
  const size_t C=wy?8192:2048, B=z.size()/V;
  if (!B || B>7 || z.size()!=B*V || mask>7 || x.size()!=(B+3)*C || conv.size()!=4*C ||
      gain.size()!=D || (!state.empty() && state.size()!=V*D) ||
      (wy && (a.size()!=B*32 || b.size()!=B*32 || bias.size()!=32 || logA.size()!=32)))
    throw std::invalid_argument("invalid DSpine2 GDN shape");
  const bool native=wy && B==7 && front && graph && projection && projected && !state.empty();
  const bool bypass=native && !std::getenv("SPLASH_SPINE_CHECK_STATE");
  const bool gpuParams=native && std::getenv("SPLASH_SPINE_GRAPH_WY_PARAMS");
  Row factors(native && !(gpuParams && bypass)?B*32*7:0),scalars;
  if(gpuParams){
    for(float v:logA)scalars.push_back(std::exp(v));
    for(size_t i=0;i<a.size();++i){float u=a[i]+bias[i%32];scalars.push_back(u>20?u:std::log1p(std::exp(u)));}
    append(scalars,b);
  }
  Row y(bypass?0:B*C);
  if(!bypass)for (size_t t=0;t<B;++t) {
    for (size_t c=0;c<C;++c) {
      float u=0;
      for (size_t j=0;j<4;++j)
        if (t+j>=3 || (mask & (1u<<(t+j)))) u+=x[(t+j)*C+c]*conv[4*c+j];
      y[t*C+c]=u/(1+std::exp(-u));
    }
    for (size_t c=0;c<(wy?4096:2048);c+=D) {
      auto r=std::span(y).subspan(t*C+c,D);
      float inv=1/std::sqrt(std::inner_product(r.begin(),r.end(),r.begin(),0.f)+1e-6f);
      for (float &u:r) u*=inv;
    }
  }
  GdnOutput result{Row(B*V),Row(B*V)};
  const bool fused=graph && projection && projected && !state.empty();
  const bool check=std::getenv("SPLASH_SPINE_CHECK_STATE");
  Row params;
  if(fused){
    params.resize(B*32*16);
    append(params,gain);
    if(!(gpuParams && bypass))for(float v:z)params.push_back(1+std::exp(-v));
  }
  Row products;
  if(read && !state.empty() && (!fused || check)) {
    products.resize(B*V*(wy?2:1));
    read(wy,state,y,products);
  }
  if(!(gpuParams && bypass))for (size_t h=0;h<32;++h) {
    Row decay(B),delta(B*D);
    for (size_t t=0;t<B;++t) {
      const size_t at=t*C+(h/2)*D;
      auto q=bypass?View{}:View(y).subspan(at,D);
      float beta=0;
      if (wy) {
        float u=a[t*32+h]+bias[h];
        float soft=u>20?u:std::log1p(std::exp(u));
        decay[t]=(t?decay[t-1]:0)-std::exp(logA[h])*soft;
        beta=1/(1+std::exp(-b[t*32+h]));
      }
      // Solve (I+L) delta = rhs by forward substitution. Only these
      // block-local deltas change; never apply them to the target state.
      Row qk(t+1),kk(t+1);
      if (wy) for (size_t j=0;j<=t;++j) {
        float factor=std::exp(decay[t]-decay[j]);
        if(native)factors[(t*32+h)*7+j]=factor;
        if(bypass)continue;
        auto key=y.begin()+j*C+2048+(h/2)*D;
        qk[j]=factor*std::inner_product(q.begin(),q.end(),key,0.f);
        if (j<t) {
          auto current=View(y).subspan(at+2048,D);
          kk[j]=beta*factor*std::inner_product(current.begin(),current.end(),key,0.f);
        }
      }
      if(fused){
        auto dst=params.begin()+(t*32+h)*16;
        dst[0]=std::exp(decay[t]);dst[1]=beta;
        std::copy(qk.begin(),qk.end(),dst+2);std::copy(kk.begin(),kk.end(),dst+9);
        if(!check)continue;
      }
      auto out=std::span(result.raw).subspan(t*V+h*D,D);
      for (size_t d=0;d<D;++d) {
        float rq=0,rk=0;
        if (!state.empty() && (products.empty() || check)) for (size_t i=0;i<D;++i) {
          float s=bf(state[(h*D+d)*D+i]);
          rq+=s*bf(q[i]);
          if (wy) rk+=s*bf(y[at+2048+i]);
        }
        if(!products.empty()){
          const auto i=t*V+h*D+d;
          if(check && (rq!=products[i] || (wy && rk!=products[B*V+i]))) throw std::runtime_error("GDN state product mismatch");
          rq=products[i]; if(wy)rk=products[B*V+i];
        }
        float e=std::exp(decay[t]);
        float sum=rq*e;
        if (wy) {
          float r=(y[t*C+4096+h*D+d]-rk*e)*beta;
          for (size_t j=0;j<t;++j) r-=kk[j]*delta[j*D+d];
          delta[t*D+d]=r;
          for (size_t j=0;j<=t;++j) sum+=qk[j]*delta[j*D+d];
        }
        out[d]=sum/std::sqrt(float(D));
      }
      float inv=1/std::sqrt(squareMean(out)+1e-6f);
      for (size_t d=0;d<D;++d) {
        size_t idx=t*V+h*D+d;
        result.gated[idx]=bf(out[d]*inv*gain[d]/(1+std::exp(-z[idx])));
      }
    }
  }
  if(fused){
    Row gated(B*V);projected->resize(B*2048);
    if(native)front(x,conv,mask,factors,scalars,z);
    graph(wy,state,y,params,*projection,gated,*projected);
    if(check && gated!=result.gated)throw std::runtime_error("GDN recurrence mismatch");
    result.gated=std::move(gated);
  }
  return result;
}

inline Row gdnReader(const DSpine2Weights &w,unsigned layer,View hidden,View steer,
                     View boundary,unsigned mask,View state,Row precomputed={}) {
  if (layer<2 || layer>=5 || hidden.empty() || hidden.size()%2048 || hidden.size()>7*2048 ||
      boundary.size()!=3*2048 || (!steer.empty() && steer.size()!=hidden.size()))
    throw std::invalid_argument("DSpine2 GDN reader inputs");
  const bool wy=DSpine2Layout::modes[layer]==DSpine2Layout::Mode::InBlockWY;
  const auto p="layers."+std::to_string(layer)+".gdn_reader.";
  Row x,z,a,b,bias,logA;
  auto conv=load(w,p+"conv_q_weight");
  if (wy) {
    append(conv,load(w,p+"conv_kv_weight"));
    if(w.wyInput && !state.empty() && !std::getenv("SPLASH_SPINE_CHECK_STATE")){
      w.wyInput(layer,hidden,steer,boundary,{});
      w.wyFront({},conv,mask,{},{},{});
      Row params(3584),gate(7*4096),out(7*2048);
      append(params,load(w,p+"norm.weight"));
      w.gdnGraph(true,state,{},params,w.tensor(p+"out_proj.weight"),gate,out);
      return out;
    }
    bias=load(w,p+"dt_bias"); logA=load(w,p+"A_log");
  }
  Row src(boundary.begin(),boundary.end());
  append(src,hidden);
  auto query=src;
  for (size_t i=0;i<steer.size();++i) query[boundary.size()+i]=bf(hidden[i]+steer[i]);
  Row q,kv;
  const bool grouped=w.batch && std::getenv("SPLASH_SPINE_GROUP_QKV");
  Row joined;
  if(grouped){
    unsigned n=hidden.size()/2048,all=n+3;
    Row packed;
    if(precomputed.empty()){packed=query;append(packed,src);}
    using R=DSpine2Weights::InputRange;
    R h{2048*(all+3),n};
    std::vector<R> ranges{{0,all},h};
    std::vector<const SourceTensor *> mats{&w.tensor(p+"q_proj.weight"),&w.tensor(p+"in_proj_z.weight")};
    if(wy){
      ranges.insert(ranges.end(),{R{2048*all,all},h,h});
      for(auto name:{"kv_proj.weight","in_proj_a.weight","in_proj_b.weight"})mats.push_back(&w.tensor(p+name));
    }
    if(!wy && w.gdnGraph && !state.empty() && std::getenv("SPLASH_SPINE_GDN_END")){
      if(mask>7 || conv.size()!=8192 || state.size()!=4096*128)throw std::invalid_argument("GDN read graph");
      Row inputs=packed;append(inputs,conv);append(inputs,load(w,p+"norm.weight"));inputs.push_back(float(mask));
      joined.resize(n*2048);
      w.batch(std::array{mats[0],mats[1],&w.tensor(p+"out_proj.weight")},inputs,joined,false,state,ranges,"gdn_read_end");
      if(!std::getenv("SPLASH_SPINE_CHECK_STATE") && !std::getenv("SPLASH_SPINE_CHECK_GROUP"))return joined;
    }
    const size_t size=all*2048+n*4096+(wy?all*6144+n*64:0);
    Row y=std::move(precomputed);
    if(y.empty()){y.resize(size);w.batch(mats,packed,y,false,{},ranges,"gdn_inputs");}
    else if(!wy || y.size()!=size)throw std::invalid_argument("WY projection size");
    for(auto &v:y)v=bf(v);
    auto it=y.begin();auto take=[&](Row &r,unsigned count){r.assign(it,it+count);it+=count;};
    take(q,all*2048);take(z,n*4096);
    if(wy){take(kv,all*6144);take(a,n*32);take(b,n*32);}
  }
  if(!grouped || std::getenv("SPLASH_SPINE_CHECK_GROUP")){
    auto verify=[&](Row &r,Row ref){if(grouped && r!=ref)throw std::runtime_error("GDN grouped projection mismatch");r=std::move(ref);};
    verify(q,project(w,p+"q_proj.weight",query));verify(z,project(w,p+"in_proj_z.weight",hidden));
    if(wy){
      verify(kv,project(w,p+"kv_proj.weight",src));
      auto [ar,br]=paired(w,p+"in_proj_a.weight",p+"in_proj_b.weight",hidden);
      verify(a,std::move(ar));verify(b,std::move(br));
    }
  }
  if (wy) {
    if(w.wyInput && !state.empty())w.wyInput(layer,hidden,steer,boundary,a);
    for (size_t t=0;t<src.size()/2048;++t) {
      append(x,View(q).subspan(t*2048,2048));
      append(x,View(kv).subspan(t*6144,6144));
    }
  } else x=std::move(q);
  Row projected;
  auto g=[&]{OpTime time{"gdn",p}; return gdnCore(wy,x,conv,mask,state,z,load(w,p+"norm.weight"),a,b,bias,logA,w.stateRead,w.gdnGraph,&w.tensor(p+"out_proj.weight"),&projected,w.wyFront);}();
  if(!projected.empty()){
    if(!joined.empty() && joined!=projected){unsigned diff=0;for(size_t i=0;i<joined.size();++i)diff+=joined[i]!=projected[i];throw std::runtime_error("joined GDN read mismatch "+std::to_string(diff)+" "+std::to_string(joined[0])+" "+std::to_string(projected[0]));}
    if(std::getenv("SPLASH_SPINE_CHECK_STATE") && projected!=project(w,p+"out_proj.weight",g.gated))throw std::runtime_error("GDN out mismatch");
    return projected;
  }
  return project(w,p+"out_proj.weight",g.gated);
}
}
