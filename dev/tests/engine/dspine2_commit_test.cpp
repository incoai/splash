#include "model/DSpine2Commit.hpp"
#include <cassert>
#include <iostream>
using namespace splash::model::spine_cpu;
int main() {
  std::array<unsigned,7> proposals{11,12,13,14,15,16,17};
  std::array<unsigned,8> target{11,12,13,14,15,16,17,18};
  auto captures=[](unsigned start) {
    std::vector<uint16_t> data(8*7*2048);
    for (unsigned r=0;r<8;++r) for(unsigned slot=0;slot<7;++slot)
      std::fill_n(data.begin()+(r*7+slot)*2048,2048,std::bit_cast<uint32_t>(float(start+r+slot*16))>>16);
    return data;
  };
  auto mix=captures(10), prompt=captures(1);
  std::vector<uint16_t> hidden(8*2048);
  for(unsigned i=0;i<8;++i) hidden[i*2048]=std::bit_cast<uint32_t>(float(50+i))>>16;
  for(unsigned accepted:{0,1,3,7}) {
    auto selected=target;
    selected[accepted]=99;
    auto plan=verifyGreedy(10,proposals,selected,8);
    assert(plan.retainedRows==(2u<<accepted)-1 && plan.pending==99);
    assert(plan.output.size()==accepted+1 && plan.output.front()==10 && plan.output.back()==10+accepted);
    DraftInputs in;
    captureRows(in,prompt,hidden,7,10);
    assert(in.boundaryMask==7 && in.position==3);
    auto before=in;
    try { commitDraft(in,plan,mix,std::span(hidden).first(10)); return 1; }
    catch(const std::invalid_argument &) {}
    assert(in.boundary==before.boundary && in.position==before.position);
    commitDraft(in,plan,mix,hidden);
    assert(in.anchor==99 && in.position==4+accepted && in.previous[0]==50+accepted);
    for(unsigned j=0;j<5;++j) assert(in.auxiliary[j*2048]==10+accepted+16*(j==4?5:j));
    for(unsigned j=0;j<2;++j) for(int k=0;k<3;++k) {
      int r=int(accepted)+k-2;
      assert(in.boundary[j][k*2048]==(r<0?4+r:10+r)+16*(4+2*j));
    }
    std::cout<<"accepted="<<accepted<<" retained="<<plan.retainedRows<<" next="<<in.anchor<<" position="<<in.position<<'\n';
  }
  auto clipped=verifyGreedy(10,proposals,target,2);
  assert(clipped.pending==12 && clipped.retainedRows==3);
  DraftInputs in;
  captureRows(in,mix,hidden,0b10101,88);
  assert(in.boundary[0][2048]==76 && in.previous[0]==54 && in.position==3);
  std::cout<<"clipping, noncontiguous retained path, invalid capture rollback OK\n";
  constexpr auto layout=splash::model::kQwen4_35BLayout.gdnStateLayout();
  std::vector<uint8_t> tape(layout.tapeLayerBytes());
  auto put=[&](size_t at,auto v){std::memcpy(tape.data()+at,&v,sizeof(v));};
  for (unsigned t=0;t<3;++t) {
    put(gdn_tape_kv_offset(8192)+t*6144*2,uint16_t(0x3f80));
    put(gdn_tape_kv_offset(8192)+(t*6144+2048)*2,uint16_t(t==1?0x7fc0:0x4000));
    put(gdn_tape_decay_offset(8192,6144)+t*32*4,.5f);
    put(gdn_tape_beta_offset(8192,6144,32)+t*32*2,uint16_t(0x3f00));
  }
  Row recurrent(32*128*128);
  foldSpineTape(recurrent,tape,5);
  assert(recurrent[0]==1.25f);
  std::cout<<"retained tape 0,2 skipped poisoned row 1 OK\n";
}
