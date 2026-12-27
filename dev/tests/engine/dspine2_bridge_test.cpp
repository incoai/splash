#include "model/DSpine2Bridge.hpp"
#include <iostream>
using namespace splash::model;
using namespace splash::model::spine_cpu;
int main(int argc,char **argv) {
  if (argc!=2) return 2;
  DSpine2Weights w(argv[1],SourceContents::Files);
  Row raw(2048,.5f), h(3*2048), u;
  if (!std::cin.read(reinterpret_cast<char *>(h.data()),h.size()*4)) return 3;
  auto table=[](bool head,unsigned token,std::span<float> row) {
    if (token>=8192 && token!=9200 && token!=9300) throw std::runtime_error("masked token read");
    std::fill(row.begin(),row.end(),head?0.f:float(int(token%7)-3)/8);
    if (head) row[0]=token==9200?3.f:token==9300?2.f:0.f;
    else row[0]=1;
  };
  for (unsigned hop=0;hop<4;++hop) {
    auto out=bridgeHop(w,hop,h,raw,u,table);
    for (const auto *r:{&out.embeddings,&out.spine,&out.hidden,&out.steer})
      std::cout.write(reinterpret_cast<const char *>(r->data()),r->size()*4);
    h=std::move(out.hidden); u=std::move(out.spine);
  }
}
