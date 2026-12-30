#pragma once

#include "model/WeightImages.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace splash::benchmark {

// Logical bytes of the bound views. An absent plane can alias another binding of the same dispatch.
struct WeightCensus final {
  struct View final {
    const void *data;
    uint64_t bytes;
    bool operator==(const View &) const = default;
  };

  uint64_t layers = 0, head = 0, draft = 0, routed = 0;
  [[nodiscard]] uint64_t total() const { return layers + head + draft + routed; }

  void addDispatch(std::span<const model::WeightImages::Contents> images, std::span<const View> views) {
    for (size_t i = 0; i < views.size(); ++i) {
      const View view = views[i];
      const auto previous = views.first(i);
      if (!view.data || std::ranges::find(previous, view) != previous.end()) continue;
      for (const auto &[name, bytes] : images) {
        const auto offset = reinterpret_cast<uintptr_t>(view.data) - reinterpret_cast<uintptr_t>(bytes.data());
        if (offset >= bytes.size()) continue;
        if (view.bytes > bytes.size() - offset) throw std::runtime_error("weight view exceeds its image");
        if (name.starts_with("target/layer-") || name == "loop/adapter.bin") layers += view.bytes;
        else if (name == "target/head.bin") head += view.bytes;
        else if (name.starts_with("draft/")) draft += view.bytes;
        break;
      }
    }
  }
};

} // namespace splash::benchmark
