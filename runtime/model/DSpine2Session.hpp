#pragma once
#include "DSpine2Forward.hpp"
#include "DSpine2Target.hpp"

namespace splash::model::spine_cpu {
using DeviceBytes=std::shared_ptr<uint64_t>;
HeadScores metalHead(std::span<const uint8_t> packed,std::span<const uint8_t> embedding,DSpine2Weights::Gather &gather,DSpine2Weights::BridgeBatch &bridge,DeviceBytes bytes,DSpine2Weights::TailScore &score,DSpine2Weights::BridgeBuffers &buffers);
struct QkvStorage;
inline unsigned historyLimit(){return std::getenv("SPLASH_SPINE_INDEX_128K")?131072u:65536u;}
using QkvLink=std::shared_ptr<QkvStorage>;
struct ChainSink {
  void *resource=nullptr; void *view=nullptr; unsigned count=0; bool written=false;
  void *tailIds=nullptr;
  void *tailPack=nullptr;
  void *normalized=nullptr,*hidden=nullptr;
  void *qkv=nullptr;
  const float *frontH=nullptr,*frontCoeff=nullptr;
  const SourceTensor *conv=nullptr,*adapter=nullptr;
  unsigned frontRows=0;
  const SourceTensor *q=nullptr,*k=nullptr,*v=nullptr;
};
DSpine2Weights::Batch metalBatch(DeviceBytes bytes,DSpine2Weights::TailScore score,DSpine2Weights::StateRead &read,DSpine2Weights::GdnGraph &gdn,QkvLink &link,std::shared_ptr<ChainSink> sink);
using IndexSelect=std::function<std::vector<unsigned>(const uint16_t *,std::span<const uint16_t>,unsigned)>;
IndexSelect metalIndex(DeviceBytes bytes,decltype(QsaHistory::encodeIndex) &encode);
decltype(QsaHistory::attendGpu) metalHistory(DeviceBytes bytes,QkvLink link);
// One serial CPU worker. The row windows borrow the GGUF file and its tensors.
class DraftSession final {
  OpenGguf target_;
  DSpine2Weights weights_;
  TargetRow rows_;
  HeadScores gpu_;
  DeviceBytes device_=std::make_shared<uint64_t>(0);
  uint64_t packed_=0;
  std::shared_ptr<ChainSink> sink_=std::make_shared<ChainSink>();
public:
  IndexSelect select;
  DSpine2Weights &entryWeights() { return weights_; }
  ChainSink &entrySink() { return *sink_; }
  decltype(QsaHistory::encodeIndex) encodeIndex;
  decltype(QsaHistory::attendGpu) history;
  DraftSession(const std::filesystem::path &draft,const std::vector<std::filesystem::path> &target)
      :target_(target),weights_(draft,SourceContents::Files),rows_(GgufRows(target_.file())) {
    weights_.preload();
    weights_.bridgeConstants=std::make_shared<BridgeConstants>(weights_);
    if (std::getenv("SPLASH_SPINE_METAL")) {
      auto &reader=*rows_.target<GgufRows>();
      reader.preload();
      packed_=reader.headBytes().size()+reader.embeddingBytes().size();
      gpu_=metalHead(reader.headBytes(),reader.embeddingBytes(),weights_.gather,weights_.bridgeBatch,device_,weights_.tailScore,weights_.bridgeBuffers);
      QkvLink link;
      weights_.batch=metalBatch(device_,weights_.tailScore,weights_.stateRead,weights_.gdnGraph,link,sink_);
      if (std::getenv("SPLASH_SPINE_HISTORY")) history=metalHistory(device_,link);
      if (std::getenv("SPLASH_SPINE_INDEX")) select=metalIndex(device_,encodeIndex);
    }
    target_.checkUnchanged();
  }
  DraftSession(const DraftSession &)=delete;
  uint64_t bytes() const noexcept { return weights_.bytes(); }
  uint64_t hostBytes() const { return bytes()+packed_+weights_.bridgeConstants->bytes(); }
  uint64_t deviceBytes() const { return *device_; }
  uint64_t plannedBytes() const {
    // Lazy Metal matrices are a subset of the 244 tensors, plus page rounding.
    // The packed audit retains the BF16 simulation alongside 15 Q8 matrices.
    const uint64_t audit=gpu_ && std::getenv("SPLASH_SPINE_MLP_PACK8") && std::getenv("SPLASH_SPINE_CHECK_GROUP")
        ?15ull*(2048*6144/64*68+16384):0;
    // Native LayerEnd keeps independent BF16 projections alongside the audit path.
    uint64_t native=0;
    if(gpu_ && std::getenv("SPLASH_SPINE_GRAPH_TAIL_NATIVE"))native+=2ull*(384*2560+2048*384+2*2048*6144+5*2048*2048);
    if(gpu_ && std::getenv("SPLASH_SPINE_GRAPH_ENTRY"))for(unsigned l=0;l<5;++l){
      if(!std::getenv(("SPLASH_SPINE_GRAPH_LAYER"+std::to_string(l)).c_str()))break;
      native+=(92ull<<20)+(l>=2?1ull<<20:0)+(l==2?40ull<<20:0);
    }
    if(gpu_ && std::getenv("SPLASH_SPINE_GRAPH_ENTRY") && std::getenv("SPLASH_SPINE_GRAPH_BRIDGE_READ")){
      unsigned hops=1;
      if(!std::getenv("SPLASH_SPINE_SKIP_BRIDGE") && std::getenv("SPLASH_SPINE_GRAPH_HOP0"))
        while(hops<4 && std::getenv(("SPLASH_SPINE_GRAPH_HOP"+std::to_string(hops)).c_str()))++hops;
      native+=hops*2ull*2048*(3*384+1024);
      if(std::getenv("SPLASH_SPINE_GRAPH_BRIDGE_FEATURES"))native+=hops*2ull*2048*(8*512+1024+512);
    }
    return hostBytes()+deviceBytes()+(gpu_?bytes()+244*16384:0)+audit+native;
  }
  std::string fingerprint() const { return weights_.fingerprint(); }
  DraftSession &operator=(const DraftSession &)=delete;
  std::array<GreedyStep,7> propose(const DraftInputs &in,ChainSink sink={}) const {
    struct Reset { ChainSink &s; ~Reset(){s={};} } reset{*sink_};
    *sink_=sink;
    weights_.checkUnchanged();
    target_.checkUnchanged();
    auto result=draftGreedy(weights_,in,rows_,gpu_);
    if(sink_->normalized || sink_->hidden || sink_->qkv || sink_->frontRows)throw std::logic_error("incomplete first layer handoff");
    if(sink.count && !sink_->written)throw std::logic_error("missing GPU chain output");
    target_.checkUnchanged();
    weights_.checkUnchanged();
    return result;
  }
};
}
