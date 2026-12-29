#pragma once

#include <cstdint>

namespace splash::engine {

// Ordinary: what no request in service uses. InUse: also what unfinished requests restore through, oldest first.
enum class ReclaimClass : uint8_t { Ordinary, InUse };

} // namespace splash::engine
