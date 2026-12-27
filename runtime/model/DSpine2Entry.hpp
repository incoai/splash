#pragma once
#include "DSpine2Weights.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <chrono>
#include <cstdio>
#include <cstdlib>
namespace splash::model {
struct DSpineEntry {
  DSpine2Weights::EntryLink link;
  std::vector<float> fused, context, slots, normalized;
};
namespace spine_cpu {
using Row = std::vector<float>;
using View = std::span<const float>;
struct OpTime {
  using Clock=std::chrono::steady_clock;
  const char *op;
  std::string_view name;
  bool enabled=std::getenv("SPLASH_SPINE_OPS")!=nullptr;
  Clock::time_point start=enabled?Clock::now():Clock::time_point{};
  ~OpTime(){
    if (enabled) std::fprintf(stderr,"op %s %.4f %.*s\n",op,std::chrono::duration<double,std::milli>(Clock::now()-start).count(),int(name.size()),name.data());
  }
};
inline float bf(float x) {
  auto bits = std::bit_cast<uint32_t>(x);
  return std::bit_cast<float>((bits + 32767u + ((bits >> 16) & 1u)) & 0xffff0000u);
}
inline Row load(const DSpine2Weights &weights, std::string_view name) {
  OpTime time{"expand",name};
  const auto &t = weights.tensor(name);
  if (t.dtype == "F32") {
    Row values(t.bytes / 4);
    weights.read(name, 0, {reinterpret_cast<uint8_t *>(values.data()), t.bytes});
    return values;
  }
  if (t.dtype != "BF16") throw WeightStoreError("expected floating-point DSpine2 tensor");
  std::vector<uint16_t> bits(t.bytes / 2);
  weights.read(name, 0, {reinterpret_cast<uint8_t *>(bits.data()), t.bytes});
  Row values(bits.size());
  std::transform(bits.begin(), bits.end(), values.begin(), [](uint32_t b) { return std::bit_cast<float>(b << 16); });
  return values;
}
inline float squareMean(View x) {
  return std::inner_product(x.begin(), x.end(), x.begin(), 0.0) / x.size();
}
inline Row norm(View x, View scale) {
  if (scale.size() != x.size() || x.empty()) throw std::invalid_argument("DSpine2 RMS width");
  Row out(x.size());
  const float inv = 1.f / std::sqrt(squareMean(x) + 1e-6f);
  for (size_t i = 0; i < x.size(); ++i) out[i] = bf(x[i] * inv * scale[i]);
  return out;
}
inline Row linear(const DSpine2Weights &w, std::string_view name, View x, View gate = {}) {
  OpTime time{"linear",name};
  const auto &shape = w.tensor(name).shape;
  if (shape.size() != 2 || shape[1] != x.size() || (!gate.empty() && gate.size() != shape[0]))
    throw std::invalid_argument("DSpine2 projection shape");
  const auto matrix = load(w, name);
  Row out(shape[0]);
  for (size_t i = 0; i < out.size(); ++i) {
    float sum = 0;
    for (size_t j = 0; j < x.size(); ++j) {
      const float v = matrix[i*x.size()+j];
      sum += x[j] * (gate.empty() ? v : bf(v * gate[i]));
    }
    out[i] = bf(sum);
  }
  return out;
}
inline Row project(const DSpine2Weights &w,std::string_view name,View x,View gain={}) {
  const auto &t=w.tensor(name);
  if (t.shape.size()!=2 || !t.shape[1] || x.empty() || x.size()%t.shape[1])
    throw std::invalid_argument("DSpine2 batch shape");
  size_t n=x.size()/t.shape[1];
  Row y(n*t.shape[0]);
  if (w.batch && n<=10 && t.dtype=="BF16") {
    const auto *ptr=&t;
    if (!gain.empty() && gain.size()!=t.shape[0]) throw std::invalid_argument("projection gain shape");
    w.batch({&ptr,1},x,y,false,gain,{},std::string(name).c_str());
    for (auto &v:y) v=bf(v);
    if (!std::getenv("SPLASH_SPINE_CHECK_LINEAR")) return y;
  } else n=0;
  for (size_t i=0;i<x.size()/t.shape[1];++i) {
    auto ref=linear(w,name,x.subspan(i*t.shape[1],t.shape[1]),gain);
    auto dst=y.begin()+i*t.shape[0];
    if (n && !std::equal(ref.begin(),ref.end(),dst)) throw std::runtime_error("Metal mismatch: "+std::string(name));
    std::copy(ref.begin(),ref.end(),dst);
  }
  return y;
}
// Tail projections sharing a single input row need just one GPU fence.
template<size_t N> inline std::array<Row,N> tailGroup(const DSpine2Weights &w,View x,const std::array<std::string,N> &names) {
  std::array<Row,N> result;
  std::array<const SourceTensor *,N> matrices;
  for (size_t i=0;i<N;++i) {
    const auto &t=w.tensor(names[i]);
    if (t.dtype!="BF16" || t.shape.size()!=2 || t.shape[1]!=x.size() || t.shape[0]!=2048)
      throw std::invalid_argument("tail projection geometry");
    matrices[i]=&t;
  }
  Row y(N*2048);
  if (w.batch) w.batch(matrices,x,y,false,{});
  for (size_t i=0;i<N;++i) {
    if (!w.batch) result[i]=linear(w,names[i],x);
    else {
      for (float v:View(y).subspan(i*2048,2048)) result[i].push_back(bf(v));
      if (std::getenv("SPLASH_SPINE_CHECK_LINEAR") && result[i]!=linear(w,names[i],x))
        throw std::runtime_error("tail projection mismatch: "+names[i]);
    }
  }
  return result;
}
inline std::pair<Row,Row> paired(const DSpine2Weights &w,const std::string &a,const std::string &b,View x) {
  if (!w.batch) return {project(w,a,x),project(w,b,x)};
  const auto &t=w.tensor(a), &u=w.tensor(b);
  if (t.shape!=u.shape || t.shape.size()!=2 || t.dtype!="BF16" || u.dtype!="BF16" || x.size()%t.shape[1])
    throw std::invalid_argument("paired projection");
  size_t n=x.size()/t.shape[1]*t.shape[0];
  Row y(2*n);
  w.batch(std::array{&t,&u},x,y,false,{},{},a.c_str());
  for (auto &v:y) v=bf(v);
  Row z(y.begin()+n,y.end());
  y.resize(n);
  if (std::getenv("SPLASH_SPINE_CHECK_LINEAR") && (y!=project(w,a,x) || z!=project(w,b,x)))
    throw std::runtime_error("paired projection mismatch");
  return {std::move(y),std::move(z)};
}
inline Row silu(Row x) {
  for (auto &v : x) v = bf(v / (1.f + std::exp(-v)));
  return x;
}
inline void append(Row &out, View x) { out.insert(out.end(), x.begin(), x.end()); }
}

// CPU reference. Input rows: anchor embedding, previous hidden, five mixer taps.
// Context stores the five projected injection deltas, not target KV.
inline DSpineEntry dspineEntry(const DSpine2Weights &w, std::span<const float> input, bool valid) {
  using namespace spine_cpu;
  constexpr size_t H = 2048, R = 512;
  if (input.size() != 7*H) throw std::invalid_argument("DSpine2 entry needs seven rows");
  Row data(input.size());
  std::transform(input.begin(), input.end(), data.begin(), bf);
  const auto e = View(data).first(H), prev = View(data).subspan(H,H), aux = View(data).subspan(2*H);
  DSpineEntry out;
  out.fused.assign(prev.begin(), prev.end());
  out.context.resize(5*H);
  out.slots.resize(7*H);
  std::copy(e.begin(), e.end(), out.slots.begin());
  const float rms = std::sqrt(std::max(squareMean(e), 1e-6f));
  auto embed = load(w, "slot_init.slot_embed");
  if (valid) {
    Row cat;
    for (size_t l = 0; l < 5; ++l)
      append(cat, norm(aux.subspan(l*H,H), load(w,"aux_fusion.norms." + std::to_string(l) + ".weight")));
    auto latent = silu(project(w,"aux_fusion.down.weight",cat));
    auto change = project(w,"aux_fusion.up.weight",latent);
    for (size_t i = 0; i < H; ++i) out.fused[i] = bf(prev[i] + change[i]);
    auto pair = [&](std::string prefix) {
      Row x = norm(e,load(w,prefix+".enorm.weight"));
      append(x,norm(out.fused,load(w,prefix+".hnorm.weight")));
      return x;
    };
    auto mtp = project(w,"mtp_slot0.eh_proj.weight",pair("mtp_slot0"),load(w,"mtp_slot0.gate"));
    for (size_t i = 0; i < H; ++i) out.slots[i] = bf(e[i]+mtp[i]);
    const bool graph=w.batch && std::getenv("SPLASH_SPINE_SLOT_GRAPH");
    const bool audit=std::getenv("SPLASH_SPINE_CHECK_GROUP");
    Row slots,base,taps(aux.begin(),aux.end());
    append(taps,prev);
    if(graph){
      Row packed=pair("slot_init");append(packed,embed);
      slots.resize((audit?12:6)*H);
      if(w.nativeEntry){
        base.resize(H);
        out.link=w.nativeEntry(packed,taps,slots,base,View(out.slots).first(H),rms);
        if(!out.link.hidden.empty() && !audit)return out;
        if(audit && base!=project(w,"context_proj.weight",taps))throw std::runtime_error("native context projection mismatch");
      }else w.batch(std::array{&w.tensor("slot_init.down.weight"),&w.tensor("slot_init.up")},packed,slots,false,{},{},"slot_graph");
    }
    if(!graph || audit){
    auto down = silu(project(w,"slot_init.down.weight",pair("slot_init")));
    const bool gpuSlot=w.batch && std::getenv("SPLASH_SPINE_SLOT_GPU");
    Row delta(6*H);
    if(gpuSlot)w.batch(std::array{&w.tensor("slot_init.up")},down,delta,false,{},{},"slot_up");
    if(!gpuSlot || std::getenv("SPLASH_SPINE_CHECK_GROUP")){
      auto up=load(w,"slot_init.up");
      for(size_t s=0;s<6;++s){
        Row ref(H);
        for(size_t r=0;r<R;++r)
          for(size_t i=0;i<H;++i)ref[i]+=down[s*R+r]*up[(s*R+r)*H+i];
        if(gpuSlot && !std::equal(ref.begin(),ref.end(),delta.begin()+s*H))throw std::runtime_error("slot up mismatch");
        if(!gpuSlot)std::copy(ref.begin(),ref.end(),delta.begin()+s*H);
      }
    }
    for(size_t i=0;i<delta.size();++i)embed[i]+=bf(delta[i]);
    if(graph && (!std::equal(delta.begin(),delta.end(),slots.begin()+6*H) || !std::equal(embed.begin(),embed.end(),slots.begin())))throw std::runtime_error("slot graph projection/residual mismatch");
    }
    if(graph){slots.resize(6*H);embed=std::move(slots);}
    if(base.empty())base = project(w,"context_proj.weight",taps);
    auto logits = load(w,"layer_fusion_weights");
    auto scale = load(w,"context_norm.weight");
    const bool group=w.batch && std::getenv("SPLASH_SPINE_GROUP_EXTRA");
    Row inputs,gains;
    std::array<const SourceTensor *,5> matrices;
    std::array<DSpine2Weights::InputRange,5> ranges;
    for (size_t l = 0; l < 5; ++l) {
      auto p = std::span(logits).subspan(l*6,6);
      const float peak = *std::max_element(p.begin(),p.end());
      float sum = 0;
      for (auto &v : p) { v = std::exp(v-peak); sum += v; }
      Row ctx(H);
      for (size_t j = 0; j < 6; ++j) {
        const float a = bf(p[j]/sum);
        for (size_t i = 0; i < H; ++i) ctx[i] += a*taps[j*H+i];
      }
      for (size_t i = 0; i < H; ++i) ctx[i] = bf(base[i]+bf(ctx[i]));
      const auto prefix = "layers."+std::to_string(l)+".ctx_inject_";
      auto input=norm(ctx,scale),gain=load(w,prefix+"gate");
      if(!out.link.hidden.empty()){
        auto check=[&](View ref,View actual,const char *stage){
          for(size_t i=0;i<H;++i)if(ref[i]!=actual[l*H+i]){
            std::fprintf(stderr,"context %s layer=%zu col=%zu ref=%a gpu=%a\n",stage,l,i,ref[i],actual[l*H+i]);
            throw std::runtime_error(std::string("native context mismatch: ")+stage);
          }
        };
        check(ctx,out.link.fused,"fusion");check(input,out.link.inputs,"norm");
      }
      if(group){
        matrices[l]=&w.tensor(prefix+"proj.weight");ranges[l]={unsigned(inputs.size()),1};
        append(inputs,input);append(gains,gain);
      }
      if(!group || std::getenv("SPLASH_SPINE_CHECK_GROUP")){
        auto delta=project(w,prefix+"proj.weight",input,gain);
        std::copy(delta.begin(),delta.end(),out.context.begin()+l*H);
      }
    }
    if(group){
      Row result(5*H);w.batch(matrices,inputs,result,false,gains,ranges,"ctx_inject");
      for(auto &v:result)v=bf(v);
      if(std::getenv("SPLASH_SPINE_CHECK_GROUP") && result!=out.context)throw std::runtime_error("context inject mismatch");
      out.context=std::move(result);
    }
  }
  for (size_t i = 0; i < embed.size(); ++i) out.slots[H+i] = bf(rms*embed[i]);
  if (valid)
    for (size_t i = 0; i < out.slots.size(); ++i) out.slots[i] = bf(out.slots[i]+out.context[i%H]);
  const auto ln = load(w,"layers.0.input_layernorm.weight");
  for (size_t i = 0; i < 7; ++i) append(out.normalized,norm(View(out.slots).subspan(i*H,H),ln));
  if(!out.link.hidden.empty()){
    if(!std::equal(out.context.begin(),out.context.end(),out.link.context.begin()))throw std::runtime_error("native injection mismatch");
    if(!std::equal(out.slots.begin(),out.slots.end(),out.link.hidden.begin()))throw std::runtime_error("native residual mismatch");
    if(!std::equal(out.normalized.begin(),out.normalized.end(),out.link.normalized.begin()))throw std::runtime_error("native RMS mismatch");
  }
  return out;
}
}
