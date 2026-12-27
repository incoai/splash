#include "model/DSpine2Target.hpp"
#include <iostream>
using namespace splash::model;
using namespace splash::model::spine_cpu;
int main(int argc,char **argv) {
  if (argc!=3) return 2;
  OpenGguf gguf({argv[1],argv[2]});
  TargetRow table=GgufRows(gguf.file());
  Row x(2048),anchor(2048);
  table(false,12345,anchor);
  for (bool head:{false,true}) {
    auto &t=gguf.file().require(head?"output.weight":"token_embd.weight");
    std::cerr<<t.name<<" type="<<t.type<<" bytes="<<t.bytes<<"\n";
    for (unsigned id:{0,1,12345,65537,248077,248319}) {
      table(head,id,x);
      std::cout.write(reinterpret_cast<char *>(x.data()),8192);
    }
  }
  Row scores;
  for (unsigned j=0;j<1024;++j) {
    table(true,(j*237+19)%248320,x);
    scores.push_back(std::inner_product(anchor.begin(),anchor.end(),x.begin(),0.f));
  }
  std::cout.write(reinterpret_cast<char *>(scores.data()),4096);
  try { table(false,248320,x); return 3; } catch (const std::out_of_range &) {}
  gguf.checkUnchanged();
}
