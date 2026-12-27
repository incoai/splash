#include "model/DSpine2Commit.hpp"
#include "model/DSpine2Target.hpp"
#include <iostream>
using namespace splash::model;
using namespace splash::model::spine_cpu;
int main(int argc,char **argv) {
  if (argc!=4) return 2;
  OpenGguf target({argv[2],argv[3]});
  DSpine2Weights weights(argv[1],SourceContents::Files);
  TargetRow table=GgufRows(target.file());
  DraftInputs inputs;
  inputs.anchor=12345;
  auto result=draftGreedy(weights,inputs,table);
  for (unsigned i=0;i<7;++i) {
    auto &r=result[i];
    if (r.token>=248320 || !(r.confidence>0 && r.confidence<=1) ||
        !std::ranges::all_of(r.corrected,[](float x){return std::isfinite(x);})) return 3;
    std::cout<<i<<" token="<<r.token<<" confidence="<<r.confidence<<'\n';
  }
  target.checkUnchanged();
  std::cout<<"cold draft only: no target verification\n";
  // Exercise the full recurrence with real weights and synthetic taps. Only
  // the first three proposals match this injected selector, not model logits.
  std::array<unsigned,7> proposed;
  for (unsigned i=0;i<7;++i) proposed[i]=result[i].token;
  std::array<unsigned,8> selected{};
  std::copy_n(proposed.begin(),3,selected.begin());
  selected[3]=(proposed[3]+1)%248320;
  auto plan=verifyGreedy(inputs.anchor,proposed,selected,8);
  std::vector<uint16_t> mix(8*7*2048),final(8*2048);
  for (size_t i=0;i<mix.size();++i) mix[i]=uint16_t(0x3c00+(i%127));
  for (size_t i=0;i<final.size();++i) final[i]=uint16_t(0x3d00+(i%83));
  auto replay=inputs;
  commitDraft(inputs,plan,mix,final);
  std::fill(mix.begin()+4*7*2048,mix.end(),0x7fc0);
  std::fill(final.begin()+4*2048,final.end(),0x7fc0);
  captureRows(replay,std::span(mix).first(4*7*2048),std::span(final).first(4*2048),15,selected[3]);
  if (inputs.previous!=replay.previous || inputs.auxiliary!=replay.auxiliary ||
      inputs.boundary!=replay.boundary || inputs.position!=4 || inputs.anchor!=selected[3]) return 4;
  for (auto *in:{&inputs,&replay}) {
    for (auto &state:in->state) state.assign(32*128*128,.001f);
    for (auto &kv:in->history) {
      kv.keys.assign(4*512,.03125f);
      kv.values.assign(4*512,.0625f);
    }
  }
  auto warm=draftGreedy(weights,inputs,table);
  auto clean=draftGreedy(weights,replay,table);
  for (size_t i=0;i<7;++i) {
    if (warm[i].token!=clean[i].token || warm[i].confidence!=clean[i].confidence ||
        warm[i].corrected!=clean[i].corrected || !(warm[i].confidence>0 && warm[i].confidence<=1)) return 5;
    std::cout<<"synthetic history "<<i<<" token="<<warm[i].token<<" confidence="<<warm[i].confidence<<'\n';
  }
  target.checkUnchanged();
  std::cout<<"partial commit vs retained-only replay: 7 tokens and 14336 coordinates identical\n";
}
