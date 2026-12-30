#pragma once

#include <cstdint>
#include <stdexcept>

namespace splash::model {

// Use Split for oversized prompt chunks when the split has its own arena backed by lent memory
// (RuntimeContext::splitArena).
enum class PromptArena : uint8_t {
  Usual,
  Split,
  // SplitUnwritten means the lender has reused memory since the split last wrote its constants.
  SplitUnwritten,
};

// Arena selection depends on arena placement and ownership, the current and written split turns (ops::AneFfn::turns),
// and whether a reply keeps shared workspace state (Runtime::borrowReply).
struct PromptArenaState final {
  bool placed = false, held = false, replyInWorkspace = false;
  uint64_t turn = 0, writtenTurn = 0;
};

// Use the split arena only when rows exceed usualRows and it is placed. Throw std::logic_error if a reply owns the
// workspace or the split no longer holds the arena.
[[nodiscard]] inline PromptArena promptArenaOf(uint32_t rows, uint32_t usualRows, const PromptArenaState &state) {
  if (state.replyInWorkspace) throw std::logic_error("a prompt command found a reply's state in its workspace");
  if (rows <= usualRows || !state.placed) return PromptArena::Usual;
  if (!state.held) throw std::logic_error("a command of the split's rows found its arena lent back");
  return state.turn == state.writtenTurn ? PromptArena::Split : PromptArena::SplitUnwritten;
}

} // namespace splash::model
