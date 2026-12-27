#include "model/DSpine2Session.hpp"
#include <iostream>
using namespace splash::model::spine_cpu;
int main(int argc,char **argv) {
  if(argc!=4) return 2;
  DraftSession session(argv[1],{argv[2],argv[3]});
  DraftInputs in;
  in.anchor=12345;
  DraftTimer timer;
  auto result=session.propose(in);
  timer.mark("total");
  std::array<unsigned,7> expected{42064,7701,198,91,220,17,735};
  for(unsigned i=0;i<7;++i) if(result[i].token!=expected[i]) return 3;
  std::cout<<"PASS cold draft 7/7\n";
}
