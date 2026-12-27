#include "model/DSpine2Forward.hpp"
#include <iostream>
using namespace splash::model;
using namespace splash::model::spine_cpu;
int main(int argc,char **argv) {
  if (argc!=2) return 2;
  DSpine2Weights w(argv[1],SourceContents::Files);
  auto table=[](bool head,unsigned id,std::span<float> row) {
    std::fill(row.begin(),row.end(),0.f);
    if (!head || id<8) row[id%8]=1;
  };
  DraftInputs inputs;
  inputs.anchor=7;
  auto result=draftGreedy(w,inputs,table);
  for (const auto &step:result) {
    std::cout<<step.token<<' '<<step.confidence;
    for (unsigned i=0;i<8;++i) std::cout<<' '<<step.corrected[i];
    std::cout<<'\n';
  }
}
