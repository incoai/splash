#include "model/DSpine2Layer.hpp"
#include <iostream>
using namespace splash::model;
using namespace splash::model::spine_cpu;
int main(int argc,char **argv) {
  if (argc!=2) return 2;
  DSpine2Weights w(argv[1],SourceContents::Files);
  Row x(3*2048),ctx(2048),boundary(3*2048),state(32*128*128,.125f);
  for (auto *r:{&x,&ctx}) if (!std::cin.read(reinterpret_cast<char *>(r->data()),4*r->size())) return 3;
  auto original=state;
  QsaHistory history{Row(512),Row(512,.25f)};
  for (unsigned l=0;l<5;++l) {
    auto out=draftLayer(w,l,x,{},history,boundary,0,state,42);
    auto next=layerInput(w,l,out.hidden,ctx);
    for (auto *r:{&out.mixed,&out.hidden,&next.hidden,&next.normalized})
      std::cout.write(reinterpret_cast<char *>(r->data()),4*r->size());
    if (state!=original || history.values!=Row(512,.25f) || history.keys!=Row(512)) return 4;
  }
}
