#include "model/DSpine2Qsa.hpp"
#include <iostream>
using namespace splash::model::spine_cpu;
int main() {
  auto read = [](auto &v) {
    if (!std::cin.read(reinterpret_cast<char *>(v.data()), v.size()*sizeof(v[0]))) throw std::runtime_error("short fixture");
  };
  Row q(7*8192), k(7*512), v(k.size()), qn(256), kn(256), scale(4096), sink(16);
  for (auto *r : {&q,&k,&v,&qn,&kn,&scale,&sink}) read(*r);
  for (bool nv : {true,false}) for (bool major : {true,false}) {
    std::vector<uint8_t> keys(64*(nv?128:256)), values(keys.size()), ks(64*(nv?16:4)), vs(ks.size());
    for (auto *r : {&keys,&values,&ks,&vs}) read(*r);
    QsaHistory history;
    QsaPage page{nv?splash::kv::Format::Nvfp4:splash::kv::Format::Int8,major,keys,values,ks,vs};
    for (unsigned t : {31,0,13}) history.append(page,t);
    for (bool warm : {false,true}) {
      auto out = qsaAttention(q,k,v,qn,kn,scale,sink,131070,warm?history:QsaHistory{});
      for (auto *r : {&out.heads,&out.stats}) std::cout.write(reinterpret_cast<char *>(r->data()),r->size()*4);
    }
  }
}
