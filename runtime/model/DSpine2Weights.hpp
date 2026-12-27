#pragma once
#include "SafetensorsCheckpoint.hpp"
#include "WeightStore.hpp"
#include <unordered_map>
#include <cstring>
#include <functional>
#include <memory>

namespace splash::model {
namespace spine_cpu { struct BridgeConstants; }
class DSpine2Weights final {
  SafetensorsCheckpoint checkpoint_;
  uint64_t bytes_ = 0;
  std::unordered_map<const SourceTensor *,std::vector<uint8_t>> resident_;

  void bind(std::string_view name, std::string_view dtype, const std::vector<uint64_t> &shape) {
    const auto &tensor = checkpoint_.require(name);
    if (tensor.dtype != dtype || tensor.shape != shape)
      throw WeightStoreError("incompatible DSpine2 tensor: " + std::string(name));
    bytes_ += tensor.bytes;
  }

public:
  struct InputRange { unsigned first,rows; };
  struct Batch : std::function<void(std::span<const SourceTensor *const>,std::span<const float>,std::span<float>,bool,std::span<const float>,std::span<const InputRange>,const char *)> {
    using function::function;
    void operator()(std::span<const SourceTensor *const> m,std::span<const float> x,std::span<float> y,bool fused,std::span<const float> gain,std::span<const InputRange> ranges={},const char *label="projection") const {
      function::operator()(m,x,y,fused,gain,ranges,label);
    }
  };
  Batch batch;
  struct EntryLink {
    std::span<const float> fused, inputs, context, hidden, normalized;
  };
  std::function<EntryLink(std::span<const float>,std::span<const float>,std::span<float>,std::span<float>,std::span<const float>,float)> nativeEntry;
  using StateRead=std::function<void(bool,std::span<const float>,std::span<const float>,std::span<float>)>;
  StateRead stateRead;
  using GdnGraph=std::function<void(bool,std::span<const float>,std::span<const float>,std::span<const float>,const SourceTensor &,std::span<float>,std::span<float>)>;
  GdnGraph gdnGraph;
  using WyFront=std::function<void(std::span<const float>,std::span<const float>,unsigned,std::span<const float>,std::span<const float>,std::span<const float>)>;
  WyFront wyFront;
  std::function<void(unsigned,std::span<const float>,std::span<const float>,std::span<const float>,std::span<const float>)> wyInput;
  using TailScore=std::function<void(void *,void *,void *,bool,unsigned,void *,void *,unsigned)>;
  TailScore tailScore;
  using Gather=std::function<void(bool,std::span<const int64_t>,std::span<const float>,std::span<float>)>;
  Gather gather;
  struct BridgeBuffers {void *head=nullptr,*embedding=nullptr,*tiles=nullptr;};
  BridgeBuffers bridgeBuffers;
  std::shared_ptr<const spine_cpu::BridgeConstants> bridgeConstants;
  using BridgeBatch=std::function<void(std::span<const int64_t>,std::span<const float>,std::span<const size_t>,float,std::span<float>,std::span<const float>,std::span<const float>)>;
  BridgeBatch bridgeBatch;
  explicit DSpine2Weights(const std::filesystem::path &root, SourceContents contents)
      : checkpoint_(root, contents) {
#include "DSpine2Schema.inc"
    if (checkpoint_.names("").size() != 244)
      throw WeightStoreError("unexpected extra DSpine2 tensor");
    checkpoint_.checkUnchanged();
  }
  [[nodiscard]] uint64_t bytes() const noexcept { return bytes_; }
  void checkUnchanged() const { checkpoint_.checkUnchanged(); }
  std::string fingerprint() const {
    std::string manifest;
    for (const auto &name:checkpoint_.names(""))
      manifest+=std::string(name)+":"+weightDigest(resident_.at(&tensor(name)))+"\n";
    return weightDigest(manifest);
  }
  void preload() {
    if (!resident_.empty()) return;
    decltype(resident_) data;
    for (const auto &name:checkpoint_.names("")) {
      const auto &t=tensor(name);
      auto &buffer=data[&t];
      buffer.resize(t.bytes);
      t.read(0,buffer);
    }
    checkUnchanged();
    resident_.swap(data);
  }
  [[nodiscard]] const SourceTensor &tensor(std::string_view name) const {
    if (!checkpoint_.holdsValues()) throw WeightStoreError("DSpine2 headers have no values");
    return checkpoint_.require(name);
  }
  void read(std::string_view name, uint64_t offset, std::span<uint8_t> out) const {
    const auto &source = tensor(name);
    if (!resident_.empty()) {
      const auto &data=resident_.at(&source);
      if (offset>data.size() || out.size()>data.size()-offset) throw WeightStoreError("DSpine2 tensor range");
      if (!out.empty()) std::memcpy(out.data(),data.data()+offset,out.size());
      return;
    }
    source.file->checkUnchanged();
    source.read(offset, out);
    source.file->checkUnchanged();
  }
};
}
