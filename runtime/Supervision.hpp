#pragma once

#include <chrono>

// Every time limit a Splash process holds another or itself to; server/protocol.py SUPERVISION and the app's
// Supervision.stop mirror them, and dev/tests/engine/protocol_golden.txt pins them.
namespace splash::supervision {

using std::chrono::milliseconds;

// Metal's own limit: it fails an event wait still unmet this long after its queue reached it, and the command with it.
inline constexpr milliseconds kGpuWaitLimit{5'000};
// A command that makes no progress this long fails the engine (metal::CommandWatchdog).
inline constexpr milliseconds kCommandTimeout{120'000};
// The longest one iteration of the native loop takes (FdTransport::run).
inline constexpr milliseconds kLoopStall{30'000};
// A token-mask answer later than this fails the request; a decode cycle's command is held meanwhile.
inline constexpr milliseconds kMaskWait{5'000};
// What a clean stop gives the newest restore points of a persistent cache to reach the disk.
inline constexpr milliseconds kFlush{6'000};
// What a clean stop then gives the KV copies no state needs to be freed; the next start frees those left.
inline constexpr milliseconds kDrain{2'000};
// From a stop signal to the engine's exit, its flush included; the server kills it after that.
inline constexpr milliseconds kStop{15'000};
// A failure this soon after a start doubles the server's relaunch backoff; two in a row empty the persistent cache.
inline constexpr milliseconds kProbation{60'000};
// How long a start waits for memory the host or Metal refused before it fails.
inline constexpr milliseconds kStartRetryWindow{30'000};

static_assert(kGpuWaitLimit < kCommandTimeout);
static_assert(kMaskWait < kCommandTimeout);
static_assert(kFlush + kDrain < kStop);
static_assert(kLoopStall < kProbation);
static_assert(kStartRetryWindow < kProbation);

} // namespace splash::supervision
