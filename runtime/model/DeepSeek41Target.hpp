#pragma once

// DeepSeek-V4.1-Flash's target (model/DeepSeek41.hpp): its layers over the
// QwenTarget interface, with steps of its own, as its attention reads its
// window and compressed groups and not the pages' K/V of the shared blocks.
// Each sublayer reads the mix of the four fp32 residual streams and adds its
// output back to each (ops::ManifoldHyperConnection); the Engram layers gate
// their table rows into the streams first; the head reads the last mix
// through the final norm.
//
// A sequence's state (QwenHybridLayout::gdnStateLayout's auxiliary bytes)
// holds each layer's ring of its window's last latents and each paired KV
// source's open group; its pages (kvLayout) hold each KV source's compressed
// groups, a group's latent as the key of the place of the position that
// completes it and its index key in the place's value. A step's rows attend
// their window, of the ring before the step and the step's own latents, and
// the groups their indexer selects, through the sequence's page table
// (ops::LatentAttention, ops::LatentIndex). A prefill writes each
// sequence's state after its rows, and each state it captures, as it goes; a
// decode step leaves it to its commit, which writes the state after each
// lane's retained rows from the step's latents and projections.
//
// A decode step runs through its own layer loop (addPrefill with a decode
// chunk), its lanes' rows a chain each (DSpark's proposals, or a host chain
// beside none: each row's path every earlier row of its lane, as the ring
// and the open groups assume), in a layout of its own: lane l's rows from
// row l * deepSeek41LaneStride(step), which addVerifyInput gathers from the
// packed layout the step's proposer wrote, with each row's position, each
// lane's row count, past which its rows attend nothing and route no expert,
// and its groups' positions. Its head reads the final norm's rows scattered
// back to the packed layout.
//
// Its step scratch beside the runtime's arenas: per prefill chunk what lives
// across its layers (its streams, mixes, the indexers' selections and the
// candidate layer's blocks, its staged Engram rows and its MoE output), the
// work of a layer shared by the chunks in tiles of rows, and a decode step's.

#include "model/DeepSeek41.hpp"
#include "model/PrefillHelperWire.hpp"
#include "ops/ManifoldHyperConnection.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace splash::model {

struct RemotePrefillChunk;

class DeepSeek41Target final : public QwenTarget {
public:
  // A target whose prefill commands run up to `prefillChunks` chunks.
  DeepSeek41Target(const DeepSeek41Weights &weights, const QwenTargetGeometry &geometry, metal::MetalBackend &backend,
                   const ops::ExecutionPlans &operators, uint32_t prefillChunks);
  ~DeepSeek41Target() override;

  [[nodiscard]] QwenTargetScratchBytes allocatedScratchBytes() const noexcept override;
  [[nodiscard]] std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph,
                                                           std::span<const QwenTargetPrefillChunk> chunks,
                                                           const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                           QwenPrefillLayers layers, ops::AneFfn *aneFfn) override;
  // Each lane's prior tokens, which the GPU hashes its verify rows' Engram
  // rows of.
  void prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request) override;
  // The step's rows in the target's own layout, and the Engram rows the GPU
  // hashes of them, which a host step of the command stages from the
  // tables' file before the step gathers them.
  void addVerifyInput(metal::CommandGraph &graph, const QwenVerifyInput &input) const override;
  // The hidden rows are the final norm's of the last mix, which the head
  // reads as they are.
  void addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer finalHidden,
                    metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const override;
  // Each lane's rings and open groups after its retained rows, from the
  // step's latents and projections.
  void addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                      const ops::StepRows &step) const override;

  // 功能：判断在 splitLayer 处切分预填充时，后半段是否需要跨界传输 indexer 选中的压缩组索引（selected）。
  // 参数：splitLayer 切分层号 K（Stage 1 执行 [0, K)，Stage 2 执行 [K, layers)）。
  // 返回值：当第 K 层属于压缩层且自身不带 indexer 时返回 true。
  [[nodiscard]] bool stageSplitNeedsSelected(uint32_t splitLayer) const noexcept;

  // 功能：返回在 [0, splitLayer) 内执行了压缩器并写入 KV 页的 KV source 索引列表。
  // 参数：splitLayer 切分层号 K。
  // 返回值：所有满足 sourceLayer < splitLayer 的 KV source 序号列表。
  [[nodiscard]] std::vector<uint32_t> kvSourcesBefore(uint32_t splitLayer) const;

  // 功能：从 Stage 1（[0, splitLayer)）结束后的预填充暂存区导出跨界张量（h、pre 及按需 selected）用于网络传输。
  // 参数：chunkRows 本次预填充命令各分块的有效行数；splitLayer 切分层号 K；bf16Streams 是否将 4 路 fp32 流压缩为 bf16 传输。
  // 返回值：符合 PrefillHelperWire 协议的张量数组列表。
  [[nodiscard]] std::vector<helper::WireArray> exportPrefillStage(std::span<const uint32_t> chunkRows,
                                                                  uint32_t splitLayer, bool bf16Streams) const;

  // 功能：先彻底污染 Stage 2 本地 GPU 暂存区（防隐式残留），再将网络收到的跨界张量导入暂存区以续跑 [splitLayer, layers)。
  // 参数：chunkRows 各分块有效行数；splitLayer 切分层号 K；arrays 从远端或回环接收的跨界张量列表。
  // 返回值：无（缺张量或尺寸不匹配时抛出 std::invalid_argument）。
  void importPrefillStage(std::span<const uint32_t> chunkRows, uint32_t splitLayer,
                          std::span<const helper::WireArray> arrays);

  // 功能：返回 DeepSeek-V4.1 权重只读引用（供远端 Prefill Helper 协调器计算表 0 Engram 哈希与布局）。
  // 返回值：DeepSeek41Weights 常量引用。
  [[nodiscard]] const DeepSeek41Weights &weights() const noexcept { return weights_; }

  // 功能：无副作用预检远端跨界结果包是否完整覆盖本次预填充命令所需的全部张量、KV 增量与块内状态捕获环。
  // 参数：chunks 本次预填充命令的子分块列表（单序列）；remote 从 GX10 收到的跨界结果包。
  // 返回值：完整且可直接导入返回 true；任一必需张量缺失或不匹配返回 false（触发无缝回退本地）。
  [[nodiscard]] bool canApplyRemoteStage(std::span<const QwenTargetPrefillChunk> chunks,
                                         const RemotePrefillChunk &remote) const noexcept;

  // 功能：将 GX10 执行完 [0, remote.layersRan) 的跨界激活、FP4 KV 页增量、滑动窗口环与未闭合分组写入本地暂存区与状态缓冲，
  //      并仅为层号 >= remote.layersRan 的 Engram 表（如第 14 层）准备暂存行，以便后续 addPrefill 直接续跑 [K, layers)。
  // 参数：chunks 本次预填充命令的子分块列表（单序列）；kv 本地分页 KV 存储；pageTable 该序列的物理页表；remote GX10 跨界结果包。
  // 返回值：无。
  void applyRemoteStage(std::span<const QwenTargetPrefillChunk> chunks, const kv::PageStorage &kv,
                        std::span<const uint32_t> pageTable, const RemotePrefillChunk &remote);

  // 功能：计算 DeepSeek-V4.1 目标模型自持的预填充与解码暂存缓冲总字节数（含可选的跨分块合并 MoE 暂存区）。
  // 参数：layout DeepSeek-V4.1 模型结构；mhc 流形超连接形状；prefillChunks 预填充组最大分块数；
  //      tableRowBytes Engram 单行字节数；groupedMoe 是否启用跨分块合并 MoE；moeInt8Experts 是否为合并 MoE 预留 INT8 缓冲。
  // 返回值：预填充与解码各自的暂存区字节数。
  [[nodiscard]] static QwenTargetScratchBytes scratchBytes(const DeepSeek41Layout &layout,
                                                           const ops::ManifoldHyperShape &mhc, uint32_t prefillChunks,
                                                           uint64_t tableRowBytes, bool groupedMoe = false,
                                                           bool moeInt8Experts = false);

private:
  struct Scratch;
  struct Rows;

  // A chunk's or a decode step's rows through a layer's Engram and attention
  // (the FFN's mix, routing and experts are addPrefill's and addDecode's).
  void addEngram(metal::CommandGraph &graph, const Scratch &s, const ops::LinearScratch &linear, bool decode,
                 uint32_t index, uint32_t rows, uint32_t staged, bool hasVisual = false) const;
  void addAttention(metal::CommandGraph &graph, const Scratch &s, const ops::LinearScratch &linear, bool decode,
                    uint32_t index, std::span<const Rows> sequences, uint32_t rows,
                    const metal::MetalBuffer &normalized, const metal::MetalBuffer &previousMixes,
                    std::span<const SplashKvLayer> kvLayers, uint32_t rowOffset = 0,
                    bool skipCompressor = false) const;
  // A decode step's forward (addPrefill with a decode chunk).
  [[nodiscard]] std::vector<metal::MetalBuffer> addDecode(metal::CommandGraph &graph,
                                                          const QwenTargetPrefillChunk &chunk,
                                                          const kv::PageStorage &kv) const;
  void addSourceGroups(metal::CommandGraph &graph, const Scratch &s, uint32_t index, const Rows &sequence,
                       const metal::MetalBuffer &normalized, std::span<const SplashKvLayer> kvLayers) const;
  void addIndexer(metal::CommandGraph &graph, const Scratch &s, uint32_t index, const Rows &sequence, uint32_t begin,
                  uint32_t first, uint32_t count, const metal::MetalBuffer &normalized,
                  const metal::MetalBuffer &positionsAll, const metal::MetalBuffer &selectedAll,
                  const metal::MetalBuffer &keptAll, std::span<const SplashKvLayer> kvLayers,
                  bool hoisted = false) const;
  // The Engram rows of the next prefill command, read ahead from the tables'
  // file while this one runs (Qwen4Steps::readAhead): each lane's prompt
  // after its last sequence of `chunks`, a command's chunks of rows at most.
  void readAhead(std::span<const QwenTargetPrefillChunk> chunks) const;
  // The rows' projection through ops::Linear, on the plans of `rows` rows.
  // 功能：按预填充或解码阶段选择对应线性投影器（decode=true 走 decodeLinear()，支持 5–8 路 65–128 行解码瓦片）并追加投影派发。
  // 参数：graph 计算图；input 输入缓冲；projection 投影权重；output 输出缓冲；rows 行数；linear 线性算子暂存；decode 是否为解码步。
  // 返回值：无。
  void project(metal::CommandGraph &graph, metal::MetalBuffer input, const ops::Projection &projection,
               metal::MetalBuffer output, uint32_t rows, const ops::LinearScratch &linear, bool decode = false) const;
  // The KV source of layer `index`: the last compressor layer at or before
  // it, by its index among them, and its ratio.
  [[nodiscard]] uint32_t sourceOf(uint32_t index) const;
  [[nodiscard]] uint32_t ratioOf(uint32_t source) const;
  // The mean of the four streams of `rows` rows (`streams`, from the first
  // row of the capture on), into capture slot `slot` of the captured hidden
  // rows from row `destinationRow`: what DSpark reads at the input of each
  // of its target layers.
  void addStreamCapture(metal::CommandGraph &graph, const metal::MetalBuffer &streams, uint32_t slot,
                        const metal::MetalBuffer &captured, uint32_t destinationRow, uint32_t rows) const;
  // A sequence's state: layer `layer`'s ring, and paired source `paired`'s
  // open group.
  [[nodiscard]] metal::MetalBuffer ring(const metal::MetalBuffer &state, uint32_t layer) const;
  [[nodiscard]] metal::MetalBuffer openGroup(const metal::MetalBuffer &state, uint32_t paired) const;
  // Buffer `buffer` from row `row` of `width` values of `bytes` each to its
  // end: what a prefill projection of a tile from that row reads or writes,
  // whole tiles past its rows.
  [[nodiscard]] metal::MetalBuffer fromRow(const metal::MetalBuffer &buffer, uint32_t row, uint32_t width,
                                           uint32_t bytes) const;

  const DeepSeek41Weights &weights_;
  const DeepSeek41Dimensions &d_;
  ops::ManifoldHyperShape mhc_{};
  ops::MoeShape moeShape_{};
  uint32_t prefillChunks_ = 0;
  // The RoPE inverse frequencies of the uncompressed layers and, YaRN's, of
  // the compressed ones; the first mix's weights of a step's rows (stream 0
  // alone); each Engram layer's gate weights (engram_gate, its weights'
  // buffer); zeros a MoE adds its routes to.
  std::array<metal::MetalBuffer, 2> frequencies_;
  metal::MetalBuffer firstMixes_, zeros_;
  std::vector<metal::MetalBuffer> engramGates_;
  // Each KV source's layer (the compressor layers, ascending).
  std::vector<uint32_t> sources_;
  std::vector<uint32_t> pairedOf_;
  // The scratch of each prefill chunk and of the decode step, and the lanes'
  // positions a decode step was prepared for.
  std::vector<Scratch> prefill_;
  // 记录各预填充子分块当前批次是否包含视觉 token，跨多层分段预填充保持一致。
  std::vector<uint8_t> chunkHasVisual_;
  // 跨分块合并 MoE（最多 prefillChunks_ * kPrefillRows 行）共用的输入、输出、编码/解码视觉掩码及专家暂存缓冲。
  metal::MetalBuffer groupedMoeInput_, groupedMoeOutput_;
  std::array<metal::MetalBuffer, 2> groupedMoeVisualMask_;
  ops::MoeScratch groupedMoeScratch_{};
  std::unique_ptr<Scratch> verify_;
  std::array<uint64_t, ExecutionLimits::maximumBatchWidth> preparedPositions_{};
  uint64_t allocatedPrefill_ = 0, allocatedDecode_ = 0;
};

} // namespace splash::model
