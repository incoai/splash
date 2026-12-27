#pragma once
#include "DSpine2Forward.hpp"
namespace splash::model::spine_cpu {
struct VerifyPlan { unsigned retainedRows=0,pending=0; std::vector<unsigned> output; };
// Qwen4ExpTarget captures mixer input i under id i-1. The final mixer
// output is a separate BF16 row (DecodeTensor::FinalHidden).
inline constexpr std::array<unsigned,7> captureIds{19,23,27,31,33,35,37};
inline VerifyPlan verifyGreedy(unsigned anchor,std::span<const unsigned> proposals,
                               std::span<const unsigned> selected,unsigned limit) {
  if (anchor>=248320 || proposals.size()>7 || selected.size()!=proposals.size()+1 || !limit)
    throw std::invalid_argument("DSpine2 verification shape");
  VerifyPlan plan;
  plan.output.push_back(anchor);
  for (size_t i=0;i<selected.size();++i) {
    if (selected[i]>=248320) throw std::invalid_argument("invalid target selection");
    plan.retainedRows|=1u<<i;
    plan.pending=selected[i];
    if (i+1==limit || i==proposals.size() || selected[i]!=proposals[i]) break;
    plan.output.push_back(selected[i]);
  }
  return plan;
}

using BfRows=std::span<const uint16_t>;
// swapDecodeParity publishes a pending path. Fold it into a private copy;
// the next target step still needs the original cell and its tape.
inline void foldSpineTape(Row &state,std::span<const uint8_t> tape,unsigned path) {
  constexpr auto layout=kQwen4_35BLayout.gdnStateLayout();
  static_assert(layout.convolutionChannels==8192 && layout.tapeKvWidth()==6144);
  if (state.size()!=32*128*128 || tape.size()!=layout.tapeLayerBytes() ||
      path>255 || !(path&1)) throw std::invalid_argument("invalid Qwen4 GDN tape");
  auto read=[&](size_t at) {
    uint16_t v;
    std::memcpy(&v,tape.data()+at,2);
    return std::bit_cast<float>(uint32_t(v)<<16);
  };
  for (;path;path&=path-1) {
    unsigned t=std::countr_zero(path);
    size_t kv=gdn_tape_kv_offset(8192)+t*6144*2;
    for (unsigned h=0;h<32;++h) {
      float decay;
      std::memcpy(&decay,tape.data()+gdn_tape_decay_offset(8192,6144)+(32*t+h)*4,4);
      float beta=read(gdn_tape_beta_offset(8192,6144,32)+(32*t+h)*2);
      std::array<float,128> key;
      for (unsigned j=0;j<128;++j) key[j]=read(kv+2*(h/2*128+j));
      for (unsigned d=0;d<128;++d) {
        float *row=state.data()+(h*128+d)*128;
        float v=read(kv+2*(2048+h*128+d));
        float delta=std::fma(-decay,std::inner_product(key.begin(),key.end(),row,0.f),v)*beta;
        for (unsigned j=0;j<128;++j) row[j]=std::fma(row[j],decay,key[j]*delta);
      }
    }
  }
}
inline void captureRows(DraftInputs &in,BfRows mix,BfRows hidden,unsigned retained,unsigned pending) {
  constexpr size_t H=2048;
  if (!(retained&1) || retained>255 || pending>=248320 || mix.size()!=hidden.size()*7 ||
      hidden.size()%H || hidden.size()/H<size_t(std::bit_width(retained)) || in.position>1048576u-std::popcount(retained) ||
      in.boundary[0].size()!=3*H || in.boundary[1].size()!=3*H)
    throw std::invalid_argument("invalid DSpine2 retained capture");
  auto convert=[](BfRows src, std::span<float> dst) {
    std::transform(src.begin(),src.end(),dst.begin(),[](uint32_t v){return std::bit_cast<float>(v<<16);});
  };
  DraftInputs next;
  next.boundary=in.boundary;
  next.boundaryMask=in.boundaryMask;
  next.position=in.position+std::popcount(retained);
  next.anchor=pending;
  next.valid=true;
  for (unsigned bits=retained;bits;bits&=bits-1) {
    size_t r=std::countr_zero(bits);
    for (unsigned i=0;i<2;++i) {
      auto &b=next.boundary[i];
      std::move(b.begin()+H,b.end(),b.begin());
      convert(mix.subspan((r*7+4+2*i)*H,H),std::span(b).last(H));
    }
    next.boundaryMask=(next.boundaryMask>>1)|4;
  }
  size_t last=std::bit_width(retained)-1;
  convert(hidden.subspan(last*H,H),next.previous);
  convert(mix.subspan(last*7*H,4*H),std::span(next.auxiliary).first(4*H));
  convert(mix.subspan((last*7+5)*H,H),std::span(next.auxiliary).last(H));
  // Never carry a previous cycle's KV selection or recurrent snapshot forward.
  in=std::move(next);
}
inline void commitDraft(DraftInputs &in,const VerifyPlan &plan,BfRows mix,BfRows hidden) {
  if (plan.output.empty() || plan.output.front()!=in.anchor ||
      plan.output.size()!=size_t(std::popcount(plan.retainedRows)))
    throw std::invalid_argument("DSpine2 commit does not match current anchor");
  captureRows(in,mix,hidden,plan.retainedRows,plan.pending);
}
}
