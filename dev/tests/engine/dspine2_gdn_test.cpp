#include "model/DSpine2Gdn.hpp"
#include <iostream>
#include <cstring>
using namespace splash::model::spine_cpu;
int main() {
  constexpr auto layout=splash::model::kQwen4_35BLayout.gdnStateLayout();
  std::vector<uint8_t> cell(layout.runningCellBytes());
  for (unsigned index : {26,29}) {
    float marker=float(index);
    std::memcpy(cell.data()+layout.convolutionBytes()+index*layout.recurrentLayerBytes(),&marker,4);
  }
  if (gdnSnapshot(cell,2)[0]!=26 || gdnSnapshot(cell,3)[0]!=26 || gdnSnapshot(cell,4)[0]!=29) return 2;
  std::cerr << "Qwen4 GDN cell 34/38 -> 26/29 OK\n";
  auto read=[](size_t n) {
    Row x(n);
    if (!std::cin.read(reinterpret_cast<char *>(x.data()),n*4)) throw std::runtime_error("short input");
    return x;
  };
  auto state=read(32*128*128), original=state;
  for (bool wy : {false,true}) {
    unsigned c=wy?8192:2048;
    auto x=read(10*c), conv=read(4*c), z=read(7*4096), norm=read(128);
    auto a=read(224), b=read(224), bias=read(32), logA=read(32);
    for (unsigned mask : {0u,4u,6u,7u}) {
      auto result=gdnCore(wy, x, conv, mask, mask?View(state):View{}, z, norm, a,b,bias,logA);
      if (std::memcmp(state.data(),original.data(),state.size()*4)) return 1;
      for (const auto *v : {&result.raw,&result.gated})
        std::cout.write(reinterpret_cast<const char *>(v->data()),v->size()*4);
    }
  }
}
