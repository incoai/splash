#!/usr/bin/env python3
"""Enforce production dependency boundaries, keep notes that live outside the
repository out of it, bound the engine's size, and keep Hugging Face tokens
out of CI."""

from __future__ import annotations

import ast
import io
import posixpath
import re
import subprocess
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".h", ".hpp", ".m", ".mm", ".metal"}
INCLUDE = re.compile(r'^\s*#\s*(?:include|import)\s*(["<])([^">]+)[">]', re.MULTILINE)
# Tile, split and kernel-configuration names runtime/ops owns: model/ and
# engine/ size workspaces through the operators, never through these.
OPERATOR_WORKSPACE_POLICY_NAMES: tuple[str, ...] = (
    "attentionTiles",
    "kAttentionTileRows",
    "kAttentionMaximumSplits",
    "kAttentionSequenceSplits",
    "moeMaximumTiles",
    "LinearTile",
    "LinearConfig",
    "MoeExpertTile",
    "MoeConfig",
)
OPERATOR_WORKSPACE_POLICY = re.compile(
    r"\b(?:" + "|".join(OPERATOR_WORKSPACE_POLICY_NAMES) + r")\b"
)
# The standard library's steady clocks, which count sleep on macOS, and the
# timed waits that measure on them; production measures durations on
# AwakeClock and wall-clock instants on system_clock.
SLEEP_COUNTING_CLOCK = re.compile(
    r"\b(?:steady_clock|high_resolution_clock|wait_for|try_lock_for"
    r"|try_acquire_for)\b"
)
# Residency sets attached to a command queue or a command buffer: Metal makes
# all of one resident before each command buffer starts, so every command
# would wait for memory it does not use. A command makes resident what its
# encoders use (MetalBackend::setTableReach, AddressTable).
ATTACHED_RESIDENCY_SET = re.compile(r"\b(?:addResidencySets?|useResidencySets?)\b")
# A GPU address written into a table: the backend declares the memory a table
# reaches only as its writer names it (MetalBackend::setTableReach), so page
# storage is the one production writer of addresses.
GPU_ADDRESS = re.compile(r"\bgpuAddress\s*\(\s*\)")
GPU_ADDRESS_WRITERS = frozenset({"runtime/ops/PageStorage.cpp"})
# The variables huggingface_hub reads a token from, and the repository
# secrets a workflow would pass one in.
HUGGING_FACE_TOKEN = re.compile(
    r"\b(?:HF_TOKEN|HUGGING_FACE_HUB_TOKEN)\b|\bsecrets\s*(?:\.\s*|\[\s*['\"])HF_"
)
# Engine files that assemble concrete models or parse their options: they may
# name models and mechanisms. Every other engine file but the status writer
# (ENGINE_REPORTING, ruled in check()) is policy.
ENGINE_ASSEMBLY = frozenset(
    {
        "runtime/engine/Bootstrap.hpp",
        "runtime/engine/Bootstrap.mm",
        "runtime/engine/RuntimeResources.hpp",
        "runtime/engine/RuntimeResources.mm",
        "runtime/engine/StreamedMemoryPlan.hpp",
        "runtime/engine/StreamedMemoryPlan.cpp",
        "runtime/engine/NativeArguments.hpp",
        "runtime/engine/NativeArguments.cpp",
    }
)
ENGINE_REPORTING = frozenset({"runtime/engine/Status.hpp", "runtime/engine/Status.cpp"})
# Identifier word parts (identifier_parts): engine policy decides from what
# the model reports (costs, pools, shape), never from which model
# (MODEL_FAMILY_PARTS, below) or mechanism serves it. An identifier names a
# mechanism when it holds every word of one of these, in any order
# (names_mechanism).
MODEL_MECHANISM_WORDS = (
    ("expert",),
    ("indexer",),
    ("ple",),
    ("history", "stream"),
    ("history", "staging"),
    ("block", "cache"),
    ("sparse", "row"),
    ("hyper", "connection"),
    ("values", "token", "major"),
)
# The model headers engine policy may include: the boundary, the types it
# exposes, and the storage the KV tier uses.
ENGINE_MODEL_BOUNDARY = frozenset(
    {
        "model/Model.hpp",
        "model/CommandCost.hpp",
        "model/ElasticPool.hpp",
        "model/LatencyHistogram.hpp",
        "model/SlotFile.hpp",
        "model/SsdReaders.hpp",
        "model/KvCopyRead.hpp",
        "model/StateTransfer.hpp",
        "model/WeightMemory.hpp",
    }
)
# The concrete models' headers: their names hold the words a model family
# goes by (family_words), and startup and the status writer name none of the
# types they define (concrete_model_types).
CONCRETE_MODEL_HEADERS = (
    "model/DFlashDraft.hpp",
    "model/Flint.hpp",
    "model/Inkling2Loop.hpp",
    "model/Inkling2LoopSteps.hpp",
    "model/Inkling2LoopTarget.hpp",
    "model/ModelFactory.hpp",
    "model/Qwen3_6Moe.hpp",
    "model/Qwen3_8.hpp",
    "model/Qwen4Exp.hpp",
    "model/Qwen4ExpTarget.hpp",
    "model/Qwen4Steps.hpp",
    "model/QwenHybridLayout.hpp",
    "model/QwenState.hpp",
    "model/QwenTarget.hpp",
    "model/QwenTargetFiles.hpp",
    "model/QwenTargetLoader.hpp",
    "model/Runtime.hpp",
    "model/WeightStore.hpp",
)
# The layers, top down: each layer's sources (a directory, a file, or with
# "/*" the files directly in a directory) and the layers they may include or
# import besides their own. A source is in the layer of the most specific
# member that holds it, so a file listed in a layer leaves its directory's.
# The frontend reaches the engine through the wire protocol alone; engine
# assembly, which builds the concrete model and its operators, is the one
# part of the engine that reaches below the model's interface; the interface
# exposes no model internals; ANE programs run on Metal's buffers; kernels
# are the shaders and their ABI headers. The video engine (runtime/video) is
# a stack of its own beside the engine, which startup runs for a video model:
# its runtime above its stages, the stage interface, its model, its operators
# and its Metal encoding, each on the layers of runtime/ its namesake may use;
# its wire protocol (runtime/video/protocol) is its own stream on the engine
# protocol's codec, and the stage interface speaks its phases and outputs.
# The image model's pieces (runtime/video/image) sit beside the video model,
# on its model, operators and Metal encoding.
# The image model's runtime (its serve loop and stages), which startup runs
# for an image model, sits above them, on the image stream's codec.
LAYERS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("frontend", ("server/", "splash", "install/", "app/"), ()),
    (
        "startup",
        ("runtime/main.mm",),
        ("engine assembly", "engine", "video", "video image runtime", "shared"),
    ),
    (
        "engine assembly",
        tuple(sorted(ENGINE_ASSEMBLY)),
        ("engine", "model interface", "model", "ops", "metal", "kernels", "shared"),
    ),
    ("engine", ("runtime/engine/",), ("model interface", "shared")),
    (
        "video",
        ("runtime/video/*",),
        (
            "video stages",
            "video pipeline",
            "video protocol",
            "video model",
            "video ops",
            "engine assembly",
            "engine",
            "metal",
            "shared",
        ),
    ),
    (
        "video stages",
        ("runtime/video/stages/",),
        (
            "video pipeline",
            "video protocol",
            "video model",
            "video ops",
            "video metal",
            "kernels",
            "shared",
        ),
    ),
    (
        "video pipeline",
        ("runtime/video/pipeline/",),
        ("video model", "video ops", "video protocol"),
    ),
    ("video protocol", ("runtime/video/protocol/",), ("engine", "shared")),
    (
        "video image runtime",
        (
            "runtime/video/image/ImageRuntime.hpp",
            "runtime/video/image/ImageRuntime.mm",
            "runtime/video/image/ImageServer.mm",
        ),
        (
            "video image",
            "video protocol",
            "video model",
            "video ops",
            "video metal",
            "engine assembly",
            "engine",
            "metal",
            "kernels",
            "shared",
        ),
    ),
    (
        "video image",
        ("runtime/video/image/",),
        (
            "video model",
            "video ops",
            "video metal",
            "model interface",
            "model",
            "ops",
            "metal",
            "kernels",
            "shared",
        ),
    ),
    (
        "video model",
        ("runtime/video/model/",),
        (
            "video ops",
            "video metal",
            "model interface",
            "model",
            "ops",
            "metal",
            "kernels",
            "shared",
        ),
    ),
    (
        "video ops",
        ("runtime/video/ops/",),
        ("video metal", "metal", "kernels", "shared"),
    ),
    ("video metal", ("runtime/video/metal/",), ("metal", "kernels")),
    (
        "model interface",
        tuple(sorted(f"runtime/{header}" for header in ENGINE_MODEL_BOUNDARY)),
        ("ops", "metal", "kernels", "shared"),
    ),
    (
        "model",
        ("runtime/model/",),
        ("model interface", "ops", "metal", "kernels", "shared"),
    ),
    ("ops", ("runtime/ops/",), ("ane", "metal", "kernels", "shared")),
    ("ane", ("runtime/ane/",), ("metal", "shared")),
    ("metal", ("runtime/metal/",), ("kernels", "shared")),
    ("kernels", ("runtime/metal/kernels/", "runtime/metal/abi/"), ()),
    ("shared", ("runtime/*",), ()),
)
# The includes that cross a layer today, as (source, include): this list only
# shrinks. An entry goes when the dependency goes, not only its include (an
# interface header may still bring the same header in), and an entry whose
# include is gone or no longer crosses a layer is an error.
LAYER_EXCEPTIONS: frozenset[tuple[str, str]] = frozenset(
    {
        # Types the model interface exposes from below it: model/Model.hpp
        # includes ops/PagedKv.hpp and ops/Vision.hpp, ElasticPool.hpp and
        # WeightMemory.hpp include metal/Allocation.hpp.
        ("runtime/engine/Engine.hpp", "ops/Vision.hpp"),
        ("runtime/engine/KvCache.hpp", "ops/PagedKv.hpp"),
        ("runtime/engine/KvPool.hpp", "ops/PagedKv.hpp"),
        ("runtime/engine/MemoryLedger.hpp", "ops/PagedKv.hpp"),
        ("runtime/engine/MemoryPlan.hpp", "ops/PagedKv.hpp"),
        ("runtime/engine/MemoryControl.hpp", "metal/MetalBackend.hpp"),
        ("runtime/engine/MemoryGovernor.hpp", "metal/MetalBackend.hpp"),
        ("runtime/engine/NativeRuntime.cpp", "metal/MetalBackend.hpp"),
        ("runtime/engine/WeightResidency.hpp", "metal/Allocation.hpp"),
        # Operator and device facts the engine reads past the interface.
        ("runtime/engine/AneFfnStartup.cpp", "ane/Program.hpp"),
        ("runtime/engine/AneFfnStartup.hpp", "ops/AneFfn.hpp"),
        ("runtime/engine/AneFfnStartup.hpp", "ops/AneFfnCalibration.hpp"),
        ("runtime/engine/KvPageTier.hpp", "ops/KvSlotFormat.hpp"),
        ("runtime/engine/KvPageTier.hpp", "ops/PageStorage.hpp"),
        ("runtime/engine/MemoryPlan.hpp", "metal/DeviceCapabilities.hpp"),
        ("runtime/engine/MemoryPlan.hpp", "ops/GDN.hpp"),
        # The status writer renders model, device and assembly telemetry.
        ("runtime/engine/Status.cpp", "engine/RuntimeResources.hpp"),
        ("runtime/engine/Status.hpp", "metal/MetalBackend.hpp"),
        ("runtime/engine/Status.hpp", "model/ExpertStoreStats.hpp"),
        ("runtime/engine/Status.hpp", "model/KvReadStats.hpp"),
        ("runtime/engine/Status.hpp", "model/SparseRowStore.hpp"),
        # Startup reads the model's descriptor past engine assembly.
        ("runtime/main.mm", "model/ModelDescriptor.hpp"),
    }
)
# A runtime source a frontend file names outside its comments, as a path to
# read or build from.
RUNTIME_PATH = re.compile(r"(?<![\w.-])runtime/[\w./-]*\w")
# References to notes kept outside the repository: amendments, design drafts,
# attempt logs, reports of a merge and rulings stamped with a time, the stamp
# a few words after whose ruling it is. Code, comments and docs carry their
# own reasons.
OUTSIDE_NOTE = re.compile(
    r"\bamend/|\bDESIGN(?:-\w|[ ]§|[ ]section\b)|\bAMENDMENTS\b|\bATTEMPTS\b"
    r"|(?i:\bmerge[ ]report)"
    r"|\b(?i:owner|coordinator)(?:'s)?(?:[^\W\d_]|[ ]){1,12}?\(?"
    r"(?:\d{1,2}-\d{2}[ ])?\d{1,2}:\d{2}\b"
)
# A path in prose (comments, docstrings, docs) whose first directory is the
# repository's, at its root or an include root: it names a file that exists.
PROSE_PATH = re.compile(
    r"(?<![\w./~:@$-])((?:\.\.?/)*(?:[A-Za-z_][\w.-]*/)+[\w.-]*\w\."
    r"(?:md|py|hpp|h|cpp|cc|c|mm|m|metal|swift|json|jsonl|txt|sh|mk|yml|toml"
    r"|js|css|html|jinja|tsv))(?![\w/])"
)
# The files that hold such references today, and how many: the list only
# shrinks, a file above or below its count is an error, and the check is
# strict once the list is empty.
NOTE_ALLOWANCE: dict[str, int] = {
    "dev/tests/engine/TimingProfile.cpp": 6,
    "dev/tests/engine/native_loop_memory_test.cpp": 1,
    "dev/tests/engine/pressure_serving_test.mm": 3,
    "dev/tests/engine/q8_page_storage_test.mm": 1,
    "dev/tests/engine/qwen_state_storage_test.mm": 1,
    "dev/tests/engine/runtime_resources_test.mm": 1,
    "dev/tests/engine/timing_profile_test.cpp": 1,
}
# runtime/engine's production lines: the budget only goes down, unless the
# owner raises it. 30,746 is 1.7.0's 30,594 and 152 more, for the SSD
# cache's off reason, its reads and a request's reuse in /status and usage,
# the automatic budget's unwired tenth, a state at a prompt's head,
# forgetting a lane count's step costs, and the lanes a start asks for in its
# memory plan, warmups, scheduler, refusal, log line and /status. 30,980
# adds 234 for the Neural Engine split's two steps: the start's second share
# and record, each kind of command on its own evidence, and the split set up
# as the warmup's last step, at the least memory the engine holds, with the
# GPU time of its prefill of a full chunk, which gives the mixer without a
# runtime of its own (the start's pending split, its resources, the warmup's
# step, stage and second audit, and the scheduler's limits). 31,000 adds 20
# for a recalled calibration taken on a busier Mac, which the start's mixer
# shows and calibrates again.
# 30,996 takes 4 away: the refit reads its own GPU alone beside its split.
# 31,008 adds 12 for the start that calibrates the split again
# (--ane-calibration again, splash serve --recalibrate-ane).
# 31,035 adds 27 for a head's state that keeps the lane's last prefill
# checkpoint cached, as the prompt's replay point does (Engine::keepsCheckpoint,
# headBoundary), and captures the checkpoint a command reaches on its way to it.
# 31,085 adds 50 for a Background request that ages to Normal after 10 s and
# still yields memory and its lane as Background. 31,088 adds 3 for a
# suspended lane's reply state, kept by an ended one's measure. 31,096 adds 8
# for a head's state, which a persistent tier copies ahead though its
# conversation went on. 31,103 adds 7 for the split's warmup, which holds only
# the pages its rows use and allocates again an extent the first audit
# released. 31,104 adds 1 for an image's patch side, which the protocol takes
# from the model's tower (Inkling 2's 20 pixels, Qwen's 16). 31,107 adds 3 for
# an image span's own height and width, which Inkling 2's encoder pads past as
# its reference does, and the span's layout in the frame. 31,110 adds 3 for
# that size in a KV block's identity, as the image cache keys it. 31,209 adds
# 99 for the tails behind a lane, which a windowed cache gives up where the
# budget refuses: the states that pin them leave, oldest first, and a Full
# extent their trims empty beyond the lanes' floors pays for the Slim ones
# (Cache::releaseTails). 31,388 adds 179 for a windowed copy's two parts
# (254 lines over the 31,134 its uniform pages left), each a slot of its own
# file with its own quota, write budget and presence: a tier interface that
# names the parts of each call, writes and restores that end once their
# parts have, the pairing of parts at a restart, and the files per component.
# 31,920 adds 532 for a window unit with a lifetime of its own: a block holds
# it while a state's tail does, a lane while its window reaches the block
# (Cache::cutPageTable), a publication attaches the units of its tail
# (Cache::tailUnits), and the walk releases states for their units in
# c4630c80's order (Cache::tailReleases), its count and its take one
# predicate (KvCache::freedBy). 32,010 adds 90 for a copy that holds what its
# block holds: the parts a write gives it (Cache::copyParts), a part added
# later under its copy's serial, a restore of the parts a tail reads, and a
# start that takes back a base part alone. 32,069 adds 59 for the plan's
# window floor: a lane's floor of blocks priced whole and base pages past it
# (kvWindowFloorBlocks), in the capacity and in the streamed stores'
# allowance, whose floor's command is a streamed group's where experts stream.
# 32,070 adds 2 for the status fields a plan check reads: the lanes' page
# tables of a page of a block, and each streamed expert size's slot bytes.
# 32,067 takes 3 back: a publication carries its tail's units from its lane
# down to the pins (Cache::tailUnits, KvCache::countState), no offers kept.
# 32,068 adds 1: the plan reports what the window's lane tables add.
# 32,072 adds 4: the plan reports the layout's smallest extent, which the
# startup runway rounds up to, for a plan check that computes the minimum.
# 32,163 adds 91 for the fixes this branch merges beside the storage stages:
# 60 for the wait for memory (a lone request refused again waits and counts
# afresh, and once one has waited requests are served in arrival order:
# Engine::noteMemoryWait, queuedThrough_), 20 for the SSD cache's state
# staging held only while its tier takes writes (MemoryLedger), and 11 for a
# start that names a part of a model that is not installed (weightRefusal).
# 32,088 adds 16: a write that does not start gives back the parts it acquired
# into its block's copy (Cache::giveSlotBack). 32,108 adds 20: a take nets a
# release only against the landing its claim was credited
# (VictimQuery::landingCredited). 32,904 adds 796 for a point on the SSD that
# holds its window K/V as window parts or as units until those are written:
# the copy pins and the unit rule (KvCache::copyPins, needsUnit), the
# unwritten units, their phase, write and count (Unit::Unwritten), the tails'
# demotions counted a release at a time, the lane's reads of window parts
# (Cache::startUnitRead), a point's parts and landing (Cache::pointParts,
# pointLanded) and the window parts' replacement.
# 1.7.4's other changes were made on branches of their own and joined here,
# so each is given by what it adds, not by a running total.
# Serving and the plan: 58 for an image start refused before it takes any
# memory where its vision scratch and its prompt's KV cannot fit together
# (Engine::imagesFit, EngineMemoryPlan::residentTokensBeside); 82 for the
# requests the planned memory runs at once, what one more needs and the
# start's line that says so (EngineMemoryPlan::noteConcurrentRequests,
# reportConcurrentRequests); 26 for a persistent cache file found cut short,
# said at the start, and the damage the files showed counted in /status
# (disk.damage, StatusSample::cacheDamage); 6 for admission.stalled_wait_ms,
# which the serving benchmark's G9 bounds; 93 for the token hit rate, why a
# start's reuse stopped (ReuseEnd), the SSD restored tokens
# (Cache::diskOnlyTokens) and what the quota gave up by kind; 50 for the room
# a plan whose experts stream keeps for the cached states its K/V capacity
# holds the tails of (kvCachedStates, cached_states_bytes) and 15 for a
# streamed request's allowance priced as the plan prices it (kvPagesCost).
# The SSD's orders: 17 for a full temporary quota that gives up copies no
# state needs, then history and redundant copies together, the least
# recently used first, and newest points' only copies last
# (Cache::nextDiskReplacement, KvCache::orders); 7 for a full persistent
# quota whose copy ahead takes only copies no state needs and history, and a
# request's restore that refreshes its chain's copies (Cache::persist,
# KvCache::refreshCopies), 5 for its give-up of a copy under a state counted
# as one of a state, and 3 for the state copies refreshed with the K/V
# copies (StateCache::refreshCopy); 21 for a write's room that passes over
# the copy it adds parts to (KvCache::PassOver); 12 for a tier write that
# allocates its ticket and spans before its first IO starts
# (BasicKvPageTier::demote); 6 for a disk subtree that waits only for a
# state's write within it (Cache::dropDiskSubtree).
# The count and the take: 3 for a take whose unit waited for a transfer in
# flight, which says Pending; 11 and 316 for the count of tail releases,
# which judges history and the lanes' points against the states its own
# releases evicted or left on the SSD alone and walks no chain per block
# (Cache::SupersededMemo, followGone, chainLanded); 11 for the units a
# release with no write frees after the quota gave up a state; 76 for a
# count that stops once it covers its walk's need and one take's most
# (Cache::reach, releasedUnits, nextTailRelease); 63 and 18 for a take that
# goes on up to the claim's lack within its unit's count, in the later
# phases while no step frees a state
# (Cache::take, reclaimStep, stepMost); 7 for a need in place that keeps the
# pages of its form it frees (Cache::releaseExtent, landingFill); 366 for
# the answers of history, of a tail's unit and of a lane's deepest point the
# cache keeps and drops by path (Cache::dropKept), the rule that a prompt's
# replay point supersedes the states above it only once a request went on
# from it (Cache::supersededNow); 87 for
# a take's walk that resumes at the phase of the leaf the walk before it
# took, its states where they were, while nothing made room on the SSD or
# started a write (Cache::takeOldest, diskCalls_); 44 for a step past the
# first that takes a unit only if what it frees at most fits what is left of
# the count (Cache::unitMost, stepBudget_); 23 for a device need in place
# whose steps past its first keep every page they free (Cache::keepsExtents_);
# 20 for a take that reports the landing its release netted and the part of
# it that stood for the claim's own credit (FreeResult::nettedBytes,
# nettedCredited); 115 for a tail release's search that keeps the states
# within a window below each block of a tail as it goes up (nextTailRelease's
# tailFrees), the walk afresh kept as the test oracle checkTails; 31 for a
# count that releases in the walk's order and takes what its phases take
# (Cache::ordinaryTakes); 3 for landing pages that complete extents beside
# the free pages past those a claim keeps (Cache::landingExtents); 42 for what leaves at no loss going before what is lost where the tier
# takes no writes (WalkCursor::lost, Cache::lostOnLeaving); 14 for the
# order written once, a table the walk's phaseAfter and the count both read;
# 14 for a take's walk that resumes past a state it passes over for a write
# it starts none of (Cache::takeOldest). Joined with them: the SSD's order of
# giving up as one table, which the writer's worth reads too; 3 for the
# states a lost leaf takes with it leaving as every released state does; 13
# for a refused room request that searches the SSD's orders once and counts
# as a refused demotion. Joined, with the lines the joins themselves took and
# gave, they came to 34,761. The finish's branches add 96 for a capacity
# failure's limit and what fits, which its error frame carries, and the
# engine's stop signals, moved in from the command's main, less the admission
# rule that gave a cached prefix up only where it could not fit alone; 19 for
# the form a start loads 16-bit weights in; 233 for one order of giving up, a
# table the walk and its count both read, what leaves at no loss first and
# what running requests use last, every state given up leaving through one
# exit, which marks each release no count foresees as it leaves rather than
# every release after the quota gave a state up, one answer whether a point's
# copy on the SSD stays as it leaves memory, one worth a write gives the
# quota, and history written sparsely, a chain's first point and then one
# point per spacing, a kept point's window parts written ahead; and none, net,
# for one SSD quota order on both tiers, a waiting point's base found again
# only where its chain lost a copy and a window part's read that keeps its
# block's base page in place without holding it and finds its spans under the
# lock its extents' allocations and releases take, less the quota's read-only
# answer whether it takes a write, which nothing asked, and a copy's own reuse
# test, which the reuse a queued request or the resume point is certain to
# make answers. 35,122 adds 13, raised by the owner on 2026-11-27, for a start
# that creates the decode pipelines of the lane counts memory kept from their
# warmup, with no step run, so that such a count's first cycle compiles
# nothing while its requests wait (Bootstrap.mm, RuntimeModel::
# prepareDecodeBatch). 35,135 adds 13, approved by the owner on 2026-12-01
# with the 1.7.5 review, for an engine whose weights are released, which
# gives back its cache as well: each control pass is then the host's pass for
# the whole cache, certain reuse too (MemoryGovernor::setReleased). 35,157
# adds 22, raised by the owner on 2026-12-01, for sparse history's spacing as
# an option (--cache-history-spacing), which the engine's arguments read and
# its start gives the cache, from a floor the tail search keeps to its bounds
# (Cache::kSparseHistoryFloorTokens). 35,175 adds 18, raised by the owner on
# 2026-12-01, for a starved request's count, which gains the time between
# ticks that find work above it in service, waiting for its mask too, and
# starts again only once a command serves it or it is promoted
# (Scheduler::promoteStarved), admission that seeks lanes and holds refused
# starts' followers back by each start's own priority, and the priority a
# request is scheduled at in its snapshot, which engine-sim's release guard
# reads. 35,196 adds 21, raised by the owner on 2026-12-03, for the hot block
# cache's automatic target, which grows into the readers' memory the history
# staging already sets aside (planParts' growHotTarget). 35,201 adds 5, raised
# by the owner on 2026-12-05, for serve-native's --loop-adapter, which the
# model's inspection applies (model::withLoopAdapter). 35,206 adds 5 for a
# lane free to run, which keeps no retry time (Engine::tick). 35,212 adds 6 for
# a lane's window-part read that has not started when a failed read poisons
# its block, which fails with it (Cache::pollTierTransfers). 35,218 adds 6 for
# the native protocol's check of a strictly thinking request, which needs an
# unconstrained one with a thinking budget (RequestStrictThinking). 35,229 adds
# 11 for admission that plans, while every lane is resident, only the starts
# with a lane below their own priority to take, so that a promoted start with
# none no longer leads them (Engine::admitQueued). 35,240 adds 11 for an image
# start that spills where its images cannot fit beside its KV in memory, short
# of the SSD cache's quota too, and is refused at once where it starts in
# memory, however placed (Engine::placement, Engine::admitSpill,
# Engine::admit). 35,268 adds 28 for the requests a spilling target's plan runs
# at once, counted beside a request of a served context past its resident one
# with its KV on the SSD cache, as the engine runs it
# (EngineMemoryPlan::noteConcurrentRequests). 35,272 adds 4 for the Neural
# Engine's refusals counted in a row: a start whose split serves keeps its
# record with none (engine::finishAneFfn). 35,321 adds 49 for a state's tail
# held through its publication, which its lane's retired checkpoint and the
# room made for it left without units of blocks another writer took over
# (Cache::TailHold). 35,347 adds 26 for a thinking budget's start, the tokens
# a model that opens its reasoning itself opens it with, and the flag that
# says it opens it again after text, which the native protocol carries from
# version 18 and the engine checks (RequestFrame::thinkingBudget,
# RequestThinkingReturns, Engine::submit). 35,377 adds 30 for a split whose
# functions some Neural Engines refuse, past the 16,384 channels an M3 Max's
# compiles (#1062): its start takes the units within them before the refusal
# counts, where an M6's keeps the 33 units it compiles (engine::finishAneFfn,
# withinLimit). 35,378 adds 1 for /status's KV identity, which reads a format's
# words from its facts (kv::formatFacts). 35,382 adds 4 for a KV format the
# model's family does not take, which stops a start before anything is planned
# of it (RuntimeResources::create, model::kvFormatRefusal). 35,591 adds 209 for
# KV cache bookkeeping that places, counts and scans once where it did twice
# (#1045): a block's disk slot read once a reindex (KvCache::SlotView), relinks
# of only the orders a touch or a restore moves, the counts a release frees
# without its lists (KvCache::freedCounts), a price of the present alone and
# counted writes (Cache::price, Cache::writes). 35,602 adds 11 for a lane's
# growth that lets go of the window units it passed before it takes its new
# blocks', so that a prefill's next chunk holds no more than the plan's floor
# (Cache::leavePassedUnits). 35,600 takes 2 back: the six lines of #1045's
# accessors nothing called (KvCache::hasChildren, the one-argument
# KvCache::copyBytes) less four for a plan that holds sharded selection's
# scratch only where a lane's history may reach that selection, and sizes
# the stores beside it where --max-context does
# (model::ModelMemoryPlan::holdShardedSelection). 35,611 adds 11 for
# --ple-file-cache, off unless given, which lets a streamed MLX table read its
# scales and biases through the file cache while the host has room for them
# (RuntimeResourcesConfig::pleFileCache).
ENGINE_LINE_BUDGET = 35_611
C_LIKE_SUFFIXES = SOURCE_SUFFIXES | {".swift"}
HASH_COMMENT_SUFFIXES = {"", ".sh", ".bash", ".fish", ".mk", ".yml", ".yaml", ".toml"}
C_LIKE_COMMENT = re.compile(
    r"\"(?:\\.|[^\"\\\n])*\"|(?<!\w)'(?:\\.|[^'\\\n])*'|(//[^\n]*|/\*.*?\*/)", re.S
)
HASH_COMMENT = re.compile(r"(?:^|(?<=\s))#[^\n]*", re.M)
# Comments and string and character literals, which the identifier rules do
# not read; a quote after a word character separates digits.
NOT_CODE = re.compile(
    r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\\n])*\"|(?<!\w)'(?:\\.|[^'\\\n])*'", re.S
)
IDENTIFIER = re.compile(r"\b[A-Za-z_]\w*")
# A word of an identifier: an uppercase run before a capitalized word, a
# capitalized or lowercase word, an uppercase run, or a number.
IDENTIFIER_PART = re.compile(r"[A-Z]{2,}(?=[A-Z][a-z])|[A-Z]*[a-z]+|[A-Z]+|\d+")


def production_sources() -> list[Path]:
    return sorted(
        path
        for path in (ROOT / "runtime").rglob("*")
        if path.is_file() and path.suffix in SOURCE_SUFFIXES
    )


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def include_paths(path: Path, text: str) -> list[str]:
    """Each include of a runtime source as the path below runtime/ the
    compiler reads: a quoted include beside the including file if it is
    there, else on -Iruntime."""
    result = []
    for delimiter, include in INCLUDE.findall(text):
        beside = posixpath.normpath((path.parent / include).as_posix())
        if delimiter == '"' and Path(beside).is_file():
            include = posixpath.relpath(beside, (ROOT / "runtime").as_posix())
        result.append(posixpath.normpath(include))
    return result


def holds(member: str, path: str) -> bool:
    """Whether a layer's member holds a repository path: the file itself, a
    directory and what it contains, or with "/*" a file directly in the
    directory that exists, since a standard header's name (<cstdint>) would
    look like one."""
    if member.endswith("/*"):
        return posixpath.dirname(path) == member[:-2] and (ROOT / path).is_file()
    return path in (member, member.rstrip("/")) or (
        member.endswith("/") and path.startswith(member)
    )


def layer_of(path: str) -> str | None:
    """The layer of the most specific, longest, member that holds a path."""
    return max(
        (
            (len(member), layer)
            for layer, members, _ in LAYERS
            for member in members
            if holds(member, path)
        ),
        default=(0, None),
    )[1]


def crossing(name: str, dependency: str) -> str | None:
    """The layer a source's dependency, as a repository path, is on when the
    source's own layer may not depend on it."""
    layer, target = layer_of(name), layer_of(dependency)
    edges = next((edges for each, _, edges in LAYERS if each == layer), ())
    if target is None or target in (layer, *edges):
        return None
    return target


def check_layers(name: str, dependencies: list[str]) -> list[str]:
    """A source's dependencies, as repository paths, on layers its own may not
    depend on, besides the exceptions; a source in no layer is one error."""
    layer = layer_of(name)
    if layer is None:
        return [f"{name}: belongs to no layer"]
    return [
        f"{name}: {layer} depends on {target} ({dependency.removeprefix('runtime/')})"
        for dependency in dependencies
        if (target := crossing(name, dependency)) is not None
        and (name, dependency.removeprefix("runtime/")) not in LAYER_EXCEPTIONS
    ]


def stale_layer_exceptions() -> list[tuple[str, str]]:
    """The layer exceptions whose source no longer includes the header, or
    whose include no longer crosses a layer."""
    return sorted(
        (source, include)
        for source, include in LAYER_EXCEPTIONS
        if not (ROOT / source).is_file()
        or include not in include_paths(ROOT / source, (ROOT / source).read_text())
        or crossing(source, f"runtime/{include}") is None
    )


def split_prose(name: str, text: str) -> tuple[str, str]:
    """A file's code, and its prose: comments, Python docstrings, and the
    whole of a Markdown document. Data files have no prose."""
    suffix = Path(name).suffix
    if suffix == ".md":
        return "", text
    if suffix == ".py":
        code, prose = [], []
        statement_start = True
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type == tokenize.COMMENT or (
                token.type == tokenize.STRING and statement_start
            ):
                prose.append(token.string)
            else:
                code.append(token.string)
            if token.type not in (tokenize.NL, tokenize.COMMENT):
                statement_start = token.type in (
                    tokenize.NEWLINE,
                    tokenize.INDENT,
                    tokenize.DEDENT,
                )
        return "\n".join(code), "\n".join(prose)
    if suffix in C_LIKE_SUFFIXES:
        comments = [match for match in C_LIKE_COMMENT.finditer(text) if match[1]]
    elif suffix in HASH_COMMENT_SUFFIXES:
        comments = list(HASH_COMMENT.finditer(text))
    else:
        return text, ""
    code, start = [], 0
    for comment in comments:
        code.append(text[start : comment.start()])
        start = comment.end()
    code.append(text[start:])
    return " ".join(code), "\n".join(comment.group() for comment in comments)


def repository_files() -> list[str]:
    """The checkout's files that git does not ignore, which leaves out builds,
    downloaded models and tokens."""
    listing = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout.decode()
    return sorted(name for name in listing.split("\0") if (ROOT / name).is_file())


def note_references(
    name: str, text: str, files: set[str], directories: set[str]
) -> list[str]:
    """A file's references to notes outside the repository: their names
    anywhere, and paths in its prose that name no repository file."""
    found = [
        f"refers to a note outside the repository ({match.group()})"
        for match in OUTSIDE_NOTE.finditer(text)
    ]
    _, prose = split_prose(name, text)
    # The checkout's root and the include roots (-Iruntime, -Idev).
    bases = ("", "runtime/", "dev/")
    here = posixpath.dirname(name)
    for match in PROSE_PATH.finditer(prose):
        path = match[1]
        if OUTSIDE_NOTE.search(path):
            continue
        candidates = [posixpath.normpath(posixpath.join(here, path))]
        if not path.startswith("."):
            # A document is the repository's wherever it is named; another
            # file is when its first directory is.
            if not path.endswith(".md") and not any(
                base + path.split("/")[0] in directories for base in bases
            ):
                continue
            candidates += [posixpath.normpath(base + path) for base in bases]
        if not any(each in files or each in directories for each in candidates):
            found.append(f"names a missing repository file ({path})")
    return found


def check_note_references() -> list[str]:
    """Every file's references to notes outside the repository beyond its
    allowance, and allowances above what their files hold."""
    files = repository_files()
    known = set(files)
    directories = {
        parent.as_posix()
        for name in files
        for parent in Path(name).parents
        if parent != Path(".")
    }
    errors = []
    for name in files:
        try:
            text = (ROOT / name).read_text()
        except UnicodeDecodeError:
            continue
        found = note_references(name, text, known, directories)
        allowance = NOTE_ALLOWANCE.get(name, 0)
        if len(found) > allowance:
            errors += [f"{name}: {reference}" for reference in found]
        elif len(found) < allowance:
            errors.append(
                f"{name}: holds {len(found)} references to notes outside the "
                f"repository, its allowance {allowance}: lower it"
            )
    errors += [
        f"{name}: has a note allowance but is not in the repository"
        for name in sorted(set(NOTE_ALLOWANCE) - set(files))
    ]
    return errors


def engine_lines() -> int:
    """runtime/engine's production lines."""
    return sum(
        len(path.read_text(errors="replace").splitlines())
        for path in production_sources()
        if relative(path).startswith("runtime/engine/")
    )


def check_engine_size(lines: int) -> list[str]:
    """runtime/engine's lines over its budget."""
    if lines <= ENGINE_LINE_BUDGET:
        return []
    return [
        f"runtime/engine holds {lines} production lines, over its budget "
        f"{ENGINE_LINE_BUDGET}"
    ]


def identifier_parts(identifier: str) -> list[str]:
    """The lower-cased words of an identifier, split at underscores, numbers
    and case changes. An uppercase run before a capitalized word is a word of
    its own (PLERows: ple, rows); a single capital is the start of the word
    after it (DFlashDraft: dflash, draft)."""
    return [part.lower() for part in IDENTIFIER_PART.findall(identifier)]


def family_names(path: Path) -> list[tuple[str, str]]:
    """The name and the draft's repository of each family the installer
    serves (FAMILIES in install/families.py)."""
    families = next(
        node.value
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.Assign)
        and any(getattr(target, "id", None) == "FAMILIES" for target in node.targets)
    )
    return [(family.args[0].value, family.args[1].value) for family in families.elts]


def family_words(
    families: list[tuple[str, str]], headers: tuple[str, ...]
) -> frozenset[str]:
    """The words a family goes by: the first word of a family's name and of
    its draft's repository after the owner, the model's brand (Qwen, Ornith,
    Flint), and those of either that a concrete model header's name holds
    too (DFlash). Numbers are not words, and a name's other words (Flash,
    Next, a size, the repository's owner) are no family's."""
    header_words = {
        part for header in headers for part in identifier_parts(Path(header).stem)
    }

    def words(name: str) -> list[str]:
        return [part for part in identifier_parts(name) if part.isalpha()]

    return frozenset(
        part
        for family, repository in families
        for name in (words(family), words(repository.rpartition("/")[2]))
        for part in name
        if part == name[0] or part in header_words
    )


MODEL_FAMILY_PARTS = family_words(
    family_names(ROOT / "install/families.py"), CONCRETE_MODEL_HEADERS
)
TYPE_DEFINITION = re.compile(
    r"^\s*(?:class|struct|enum\s+class)\s+(\w+)(?:\s+final)?\s*[:{]", re.MULTILINE
)
MODEL_SYMBOL = re.compile(r"\bmodel::(\w+)")


def concrete_model_types(headers: tuple[str, ...]) -> frozenset[str]:
    """The types the concrete model headers define, nested ones included."""
    return frozenset(
        symbol
        for header in headers
        if (path := ROOT / "runtime" / header).is_file()
        for symbol in TYPE_DEFINITION.findall(path.read_text())
    )


CONCRETE_MODEL_TYPES = concrete_model_types(CONCRETE_MODEL_HEADERS)


def singular(word: str) -> str:
    """A word without a trailing s, so that a plural names what its singular
    does."""
    return word.removesuffix("s")


def names_mechanism(parts: list[str]) -> bool:
    """Whether an identifier of these words holds every word of a model
    mechanism, in any order, singular or plural."""
    words = {singular(part) for part in parts}
    return any(
        all(singular(word) in words for word in mechanism)
        for mechanism in MODEL_MECHANISM_WORDS
    )


def code_identifiers(text: str) -> list[str]:
    """The identifiers of a source, without its comments, literals and
    include paths."""
    return IDENTIFIER.findall(NOT_CODE.sub(" ", INCLUDE.sub(" ", text)))


def check_model_names(
    name: str, text: str, role: str = "engine policy", mechanisms: bool = True
) -> list[str]:
    """A source's identifiers that name a model family, or with mechanisms a
    model mechanism, which its role may not."""
    errors = []
    for identifier in dict.fromkeys(code_identifiers(text)):
        parts = identifier_parts(identifier)
        if MODEL_FAMILY_PARTS.intersection(parts):
            errors.append(f"{name}: {role} names a model family ({identifier})")
        elif mechanisms and names_mechanism(parts):
            errors.append(f"{name}: {role} names a model mechanism ({identifier})")
    return errors


def check_concrete_types(name: str, text: str, role: str) -> list[str]:
    """The concrete model types a source names in the model's namespace, those
    that name a family aside (check_model_names reports them)."""
    return [
        f"{name}: {role} names a concrete model type ({symbol})"
        for symbol in dict.fromkeys(MODEL_SYMBOL.findall(NOT_CODE.sub(" ", text)))
        if symbol in CONCRETE_MODEL_TYPES
        and not MODEL_FAMILY_PARTS.intersection(identifier_parts(symbol))
    ]


def imported_module(call: ast.Call) -> str | None:
    """The module an importlib.import_module or __import__ call names."""
    name = getattr(call.func, "attr", getattr(call.func, "id", None))
    if name in ("import_module", "__import__") and call.args:
        argument = call.args[0]
        if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
            return argument.value
    return None


def absolute_module(name: str, package: str) -> str:
    """The full name of a module that a module of package names, relatively
    or not."""
    level = len(name) - len(name.lstrip("."))
    if not level:
        return name
    base = package.rsplit(".", level - 1)[0]
    return f"{base}.{name[level:]}" if name[level:] else base


def imported_modules(tree: ast.AST, package: str) -> set[str]:
    """The full names of the modules a module of package imports. A name
    imported from a module may be a submodule of it, so it counts as one."""
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base = absolute_module("." * node.level + (node.module or ""), package)
            modules.add(base)
            modules.update(f"{base}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Call) and (module := imported_module(node)):
            modules.add(absolute_module(module, package))
    return modules


def check_server_dependencies() -> list[str]:
    # Request bridges and model-output handling must not import HTTP, prompt
    # preparation or the dialects that render answers. The wire transport
    # stays independent of those adapters. The dialects (server/dialects)
    # read a request and render a generation the handler collects, and reach
    # the engine through nothing else. Each API has one owner: a dialect
    # imports no other dialect, and frontend and chat_messages, which every
    # dialect reaches, import none.
    upper = {"frontend", "chat_messages", "dialects"}
    forbidden = {
        "backend": upper,
        "constraints": {*upper, "backend", "output"},
        "output": {*upper, "backend", "constraints"},
        "runtime": {*upper, "backend", "constraints", "output"},
        "frontend": {"dialects"},
        "chat_messages": {"frontend", "dialects"},
        "dialects": {"frontend", "backend", "runtime"},
    }
    errors = []
    for path in sorted((ROOT / "server").rglob("*.py")):
        # A module of a subpackage is held to its subpackage's rule.
        layer = path.relative_to(ROOT / "server").with_suffix("").parts[0]
        if layer == "server":
            continue
        blocked = {"server", *forbidden.get(layer, ())}
        package = ".".join(path.relative_to(ROOT).parent.parts)
        modules = imported_modules(ast.parse(path.read_text()), package)
        if layer == "dialects" and path.name != "__init__.py":
            dialects = {
                module.split(".")[2]
                for module in modules
                if module.startswith("server.dialects.")
            }
            errors.extend(
                f"{relative(path)}: imports sibling dialect {name}"
                for name in sorted(dialects)
            )
        # With server/ on the path a bare name imports a server module too.
        dependencies = {
            module.removeprefix("server.").split(".")[0]
            for module in modules
            if module != "server"
        }
        for dependency in sorted(dependencies & blocked):
            errors.append(f"{relative(path)}: imports upper serving layer {dependency}")
    return errors


def check_package_imports() -> list[str]:
    # The server and the installer each import their own modules one way,
    # relatively, never by their package's name. The installer's script
    # entry points name their package in a PEP 366 header, their one use of
    # __package__.
    header = ast.dump(
        ast.parse('__name__ == "__main__" and not __package__', mode="eval").body
    )
    entry_points = {
        "install/launcher.py",
        "install/models.py",
        "install/local.py",
        "install/cached.py",
        "install/families.py",
    }
    errors = []
    for package in ("server", "install"):
        # A package's subpackages are its own modules too.
        paths = sorted((ROOT / package).rglob("*.py"))
        own_names = {
            package,
            *(
                path.relative_to(ROOT / package).with_suffix("").parts[0]
                for path in paths
            ),
        }
        for path in paths:
            name = relative(path)
            tree = ast.parse(path.read_text())
            allowed = set()
            if name in entry_points:
                allowed = {
                    id(node)
                    for statement in tree.body
                    if isinstance(statement, ast.If)
                    and ast.dump(statement.test) == header
                    for node in ast.walk(statement)
                }
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and not node.level:
                    modules = [node.module]
                elif isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                else:
                    modules = []
                for module in modules:
                    if module.split(".")[0] in own_names:
                        errors.append(
                            f"{name}: imports {module} without a relative import"
                        )
                if (
                    isinstance(node, ast.Name)
                    and node.id == "__package__"
                    and id(node) not in allowed
                ):
                    errors.append(f"{name}: reads __package__")
    return errors


def check_workflows() -> list[str]:
    # CI installs public models alone, which need no token, and a token a
    # workflow passes reaches every program its job runs.
    return [
        f"{relative(path)}: passes a Hugging Face token ({match.group()})"
        for path in sorted((ROOT / ".github/workflows").glob("*.y*ml"))
        if (match := HUGGING_FACE_TOKEN.search(path.read_text()))
    ]


def check_frontend() -> list[str]:
    """The includes and named paths into the runtime of the frontend's files
    git does not ignore."""
    errors = []
    for name in repository_files():
        if layer_of(name) != "frontend":
            continue
        path = ROOT / name
        text = path.read_text(errors="replace")
        if path.suffix in SOURCE_SUFFIXES:
            dependencies = [
                f"runtime/{include}" for include in include_paths(path, text)
            ]
        else:
            code, _ = split_prose(name, text)
            dependencies = [match.group() for match in RUNTIME_PATH.finditer(code)]
        errors += check_layers(
            name, [posixpath.normpath(each) for each in dependencies]
        )
    return errors


def check() -> list[str]:
    errors = check_server_dependencies() + check_package_imports() + check_workflows()
    client_names = re.compile(r"\b(?:Claude Code|OpenCode|Codex|Hermes)\b", re.I)

    for path in production_sources():
        name = relative(path)
        text = path.read_text(errors="replace")
        includes = include_paths(path, text)
        for include in includes:
            if include.startswith("tests/"):
                errors.append(f"{name}: production depends on test code {include}")
        errors += check_layers(name, [f"runtime/{include}" for include in includes])
        if name.startswith("runtime/model/"):
            if re.search(r"\b(?:graph|commandGraph)\.add\s*\(", text):
                errors.append(f"{name}: model dispatches a Metal pipeline directly")
        if name.startswith(("runtime/model/", "runtime/engine/")):
            if OPERATOR_WORKSPACE_POLICY.search(text):
                layer = name.split("/")[1]
                errors.append(f"{name}: {layer} owns an operator workspace policy")
        if name.startswith("runtime/engine/") and name not in (
            ENGINE_ASSEMBLY | ENGINE_REPORTING
        ):
            errors.extend(check_model_names(name, text))
        # Startup passes the model's options through and the status writer
        # renders its telemetry: both may name mechanisms, but neither a family
        # nor a concrete model's type.
        if name == "runtime/main.mm" or name in ENGINE_REPORTING:
            role = "startup" if name == "runtime/main.mm" else "status writer"
            errors.extend(check_model_names(name, text, role, mechanisms=False))
            errors.extend(check_concrete_types(name, text, role))
        if name.startswith("runtime/engine/") and re.search(
            r"^namespace splash\s*\{", text, re.MULTILINE
        ):
            errors.append(f"{name}: engine declarations leak into root namespace")
        if client_names.search(text):
            errors.append(
                f"{name}: production backend contains client-specific behavior"
            )
        # Every timeout and duration counts time the Mac is awake, as the
        # server's time.monotonic() does.
        if SLEEP_COUNTING_CLOCK.search(text):
            errors.append(f"{name}: measures time on a clock that counts sleep")
        if ATTACHED_RESIDENCY_SET.search(text):
            errors.append(
                f"{name}: attaches a residency set to a queue or command buffer"
            )
        if (
            not name.startswith("runtime/metal/")
            and name not in GPU_ADDRESS_WRITERS
            and GPU_ADDRESS.search(text)
        ):
            errors.append(f"{name}: writes a GPU address outside page storage")
    return errors


def stale_policy_names() -> list[str]:
    """The guarded operator policy names no source under runtime/ops uses,
    which the rule would keep guarding for nothing."""
    operators = [
        path.read_text(errors="replace")
        for path in production_sources()
        if relative(path).startswith("runtime/ops/")
    ]
    return [
        name
        for name in OPERATOR_WORKSPACE_POLICY_NAMES
        if not any(re.search(rf"\b{name}\b", text) for text in operators)
    ]


def missing_listed_paths() -> list[str]:
    """The paths the rules name, as layer members, the status writer or
    concrete model headers, that are not in the repository."""
    listed = {
        member.removesuffix("/*").rstrip("/")
        for _, members, _ in LAYERS
        for member in members
    }
    listed |= ENGINE_REPORTING
    listed |= {f"runtime/{header}" for header in CONCRETE_MODEL_HEADERS}
    return sorted(path for path in listed if not (ROOT / path).exists())


def main() -> int:
    errors = check() + check_frontend() + check_note_references()
    errors += [
        f"rule guards vanished operator policy symbol {name}"
        for name in stale_policy_names()
    ]
    errors += [
        f"layer exception {source} -> {include} no longer crosses a layer: remove it"
        for source, include in stale_layer_exceptions()
    ]
    errors += [
        f"rule names {path}, which is not in the repository: remove it"
        for path in missing_listed_paths()
    ]
    lines = engine_lines()
    print(f"runtime/engine: {lines} production lines, budget {ENGINE_LINE_BUDGET}")
    errors += check_engine_size(lines)
    if errors:
        for error in errors:
            print(f"architecture error: {error}", file=sys.stderr)
        return 1
    print("backend architecture: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
