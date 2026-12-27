#pragma once
#include "DSpine2Bridge.hpp"
#include "GgufFile.hpp"
namespace splash::model::spine_cpu {
class GgufRows {
  // Per-reader compressed windows. Keep the OpenGguf alive for the whole
  // draft; one reader per CPU worker. The two tables are not tied.
  struct Table {
    const WeightSource &source;
    const GgufTensor &tensor;
    size_t stride;
    mutable std::vector<uint8_t> window;
    mutable unsigned first=248320;
    std::shared_ptr<std::vector<uint8_t>> packed;
    void preload() {
      auto data=std::make_shared<std::vector<uint8_t>>(tensor.bytes);
      source.readData(tensor.offset,*data);
      packed=std::move(data);
    }
    Table(const GgufFile &file,const GgufTensor &t,unsigned type,size_t bytes)
        :source(file.source(t.file)),tensor(t),stride(bytes),window(64*bytes) {
      if (file.rotation() || t.type!=type || t.dims!=std::vector<uint64_t>{2048,248320} ||
          t.bytes!=248320*stride) throw GgufError("unexpected Qwen4 vocabulary layout: "+t.name);
    }
    const uint8_t *row(unsigned id) const {
      if (packed) return packed->data()+id*stride;
      unsigned start=id/64*64;
      if (start!=first) {
        first=248320;
        source.readData(tensor.offset+start*stride,window);
        first=start;
      }
      return window.data()+(id-first)*stride;
    }
  } embedding,output;
  static float half(const uint8_t *p) {
    return float(std::bit_cast<_Float16>(uint16_t(p[0]|(p[1]<<8))));
  }
public:
  void preload() { embedding.preload(); output.preload(); }
  std::span<const uint8_t> headBytes() const { return *output.packed; }
  std::span<const uint8_t> embeddingBytes() const { return *embedding.packed; }
  explicit GgufRows(const GgufFile &source)
      :embedding(source,source.require("token_embd.weight"),13,8*176),
       output(source,source.require("output.weight"),8 /* GGML Q8_0 */,64*34) {}
  void operator()(bool head,unsigned id,std::span<float> out) const {
    if (id>=248320) throw std::out_of_range("Qwen4 token");
    if (out.size()!=2048) throw std::invalid_argument("Qwen4 vocabulary row width");
    if (head) {
      auto p=output.row(id);
      for (unsigned b=0;b<64;++b,p+=34) {
        float d=half(p);
        for (unsigned j=0;j<32;++j) out[b*32+j]=bf(d*std::bit_cast<int8_t>(p[2+j]));
      }
      return;
    }
    // CPU counterpart of gguf_embedding_formats.h GgufEmbedK<true>.
    auto p=embedding.row(id);
    for (unsigned b=0;b<8;++b,p+=176) {
      const auto *sc=p+4;
      for (unsigned g=0;g<8;++g) {
        unsigned s=g<4?sc[g]&63:(sc[g+4]&15)|((sc[g-4]>>6)<<4);
        unsigned m=g<4?sc[g+4]&63:(sc[g+4]>>4)|((sc[g]>>6)<<4);
        float d=half(p)*s, minimum=half(p+2)*m;
        for (unsigned j=0;j<32;++j) {
          unsigned low=(p[48+32*(g/2)+j]>>(4*(g%2)))&15;
          unsigned code=low|(((p[16+j]>>g)&1)<<4);
          out[b*256+g*32+j]=bf(std::fma(d,float(code),-minimum));
        }
      }
    }
  }
};
}
