SYSTEM_NAME := $(shell uname -s)
SYSTEM_ARCH := $(shell uname -m)
ifeq ($(SYSTEM_NAME),Darwin)
XCRUN := xcrun
CXX := $(XCRUN) -sdk macosx clang++
METAL := $(XCRUN) -sdk macosx metal
METALLIB := $(XCRUN) -sdk macosx metallib
AR := $(XCRUN) -sdk macosx ar
# .mm files compile as Objective-C++; .cpp and .mm carry the platform parts.
MM_LANGUAGE_FLAG :=
# lockf waits silently for the environment lock; each wait is announced.
INSTALL_LOCK = $(VENV).install.lock
ANNOUNCE_INSTALL_WAIT = /usr/bin/lockf -s -k -t 0 "$(INSTALL_LOCK)" true \
	|| echo "Another setup of $(VENV) is running; waiting..."
INSTALL_WITH_LOCK = /usr/bin/lockf -k
else
# Linux builds the engine's portable source only: no Metal toolchain, and
# g++ over the C++20 the .mm files compile as (-x c++).
CXX := g++
AR := ar
MM_LANGUAGE_FLAG := -x c++
INSTALL_LOCK = $(VENV).install.lock
ANNOUNCE_INSTALL_WAIT = flock -n "$(INSTALL_LOCK)" true \
	|| echo "Another setup of $(VENV) is running; waiting..."
INSTALL_WITH_LOCK = flock
endif
VENV := .venv
PYTHON = $(VENV)/bin/python
# Holds the hash of the requirements the environment was last installed from.
VENV_STAMP = $(VENV)/.requirements-installed
REQUIREMENTS := install/requirements.txt
PYTHON_CANDIDATES ?= python3.13 python3 python3.12 python3.14
BUILD_ID_PYTHON ?= python3
SPLASH_MAKEFILE := $(abspath $(firstword $(MAKEFILE_LIST)))
MODEL ?=
# MODEL with the installer's source options selects one installation
# (docs/models.md, Upstream model loading); every model target passes them.
# LANGUAGE_ONLY=1 selects the text-only installation; 0 or empty, the one
# with vision.
REVISION ?=
DRAFT_MODEL ?=
DRAFT_REVISION ?=
LANGUAGE_ONLY ?=
MODEL_ARGS = --model "$(MODEL)" $(if $(REVISION),--revision "$(REVISION)") \
	$(if $(DRAFT_MODEL),--draft-model "$(DRAFT_MODEL)") \
	$(if $(DRAFT_REVISION),--draft-revision "$(DRAFT_REVISION)") \
	$(if $(filter 1,$(LANGUAGE_ONLY)),--language-only)
MODEL_INSTALL = $(PYTHON) install/models.py $(MODEL_ARGS)
# The installation's selection link, as the installer names it.
MODEL_ROOT = $(if $(MODEL),$(shell $(MODEL_INSTALL) link))
# Where the release targets record the model's results. No ':' in the name:
# CI's artifact upload refuses paths holding one.
MODEL_RESULTS = build/release/$(subst :,--,$(subst /,--,$(MODEL)))

BUILD := build
TARGET := $(BUILD)/splash
METAL_BUILD := $(BUILD)/metal
# Production kernels are grouped by execution phase under
# runtime/metal/kernels/{prefill,decode,shared}; every .metal file there is
# compiled into the metallib. Templates both phases instantiate live in
# kernels/common/, the host/shader contract in runtime/metal/abi/;
# kernels/host_step.metal builds into a library of its own (HOST_STEP_LIB).
PRODUCTION_KERNEL_SOURCES := $(sort $(wildcard \
	runtime/metal/kernels/prefill/*.metal \
	runtime/metal/kernels/decode/*.metal \
	runtime/metal/kernels/shared/*.metal))
PRODUCTION_KERNEL_NAMES := \
	$(patsubst runtime/metal/kernels/%.metal,%,$(PRODUCTION_KERNEL_SOURCES))
PRODUCTION_AIRS := $(addprefix $(METAL_BUILD)/, \
	$(addsuffix .air,$(PRODUCTION_KERNEL_NAMES)))
KERNEL_HEADERS := $(sort $(wildcard runtime/metal/abi/*.h \
	runtime/metal/kernels/common/*.h))
# macOS 26.4 is the tested floor: the engine refuses older systems at
# startup, and every binary and metallib records it. The MPP kernels need
# macOS 26.2 or newer, and MPP chooses its code path by this target.
MACOS_MIN_VERSION := 26.4
ifeq ($(SYSTEM_NAME),Darwin)
MACOS_TARGET_FLAG := -mmacosx-version-min=$(MACOS_MIN_VERSION)
else
MACOS_TARGET_FLAG :=
endif
PROD_METALFLAGS := -std=metal4.0 -O3 -Wall -Wextra -Werror -Iruntime \
	$(MACOS_TARGET_FLAG)
ENGINE_CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Werror -Iruntime \
	$(MACOS_TARGET_FLAG)
ifeq ($(SYSTEM_NAME),Darwin)
ENGINE_OBJCXXFLAGS := $(ENGINE_CXXFLAGS) -fobjc-arc
else
# CRC32C has a hardware path: SSE4.2 on x86_64, ARMv8 CRC on aarch64.
ifeq ($(SYSTEM_ARCH),x86_64)
ENGINE_CXXFLAGS += -msse4.2
endif
ifeq ($(SYSTEM_ARCH),aarch64)
ENGINE_CXXFLAGS += -march=armv8-a+crc
endif
# GCC warns where a designated initializer names only some members, which
# Apple clang accepts and the sources use throughout; and GCC 12 fires
# -Wrestrict/-Wmaybe-uninitialized false positives inside libstdc++'s
# std::string and std::optional (fixed in GCC 13).
ENGINE_CXXFLAGS += -Wno-missing-field-initializers -Wno-restrict \
	-Wno-maybe-uninitialized
ENGINE_OBJCXXFLAGS := $(ENGINE_CXXFLAGS)
endif
LIB := $(BUILD)/splash.metallib
# The spin of awake host steps reaches a memory scope through Metal's internals
# (#pragma METAL internals), which a later Metal compiler may refuse. It builds
# beside the metallib, and a compiler that refuses it only warns: the engine
# then runs awake host steps as plain ones (metal/MetalBackend.hpp, EventStep).
HOST_STEP_SOURCE := runtime/metal/kernels/host_step.metal
HOST_STEP_LIB := $(BUILD)/host-step.metallib
.PHONY: all clean force-build-identity install \
	install-environment _install-environment \
	platform-check model-selection preflight

all: $(TARGET)

# The installer checks a model's configuration with the engine (build/splash
# model-check) before it downloads any weight. It takes the models' own lock
# for what it writes; the download holds up no other setup of the
# environment.
install: model-selection platform-check install-environment $(TARGET)
	$(MODEL_INSTALL) prepare

model-selection:
	@test -n "$(MODEL)" || { \
		echo "error: set MODEL to a model ID as splash serve --model takes it (OWNER/REPO[:VARIANT])" >&2; \
		exit 1; \
	}
	@case "$(LANGUAGE_ONLY)" in ""|0|1) ;; *) \
		echo "error: LANGUAGE_ONLY is 1 (text only) or 0" >&2; \
		exit 1;; \
	esac

platform-check:
ifeq ($(SYSTEM_NAME),Darwin)
	@test "$(SYSTEM_ARCH)" = arm64 || { \
		echo "error: Splash requires an Apple Silicon Mac" >&2; \
		exit 1; \
	}
	@command -v "$(XCRUN)" >/dev/null 2>&1 || { \
		echo "error: Xcode with Metal tools is required" >&2; \
		exit 1; \
	}
	@for tool in clang++ metal metallib; do \
		"$(XCRUN)" -sdk macosx -f "$$tool" >/dev/null 2>&1 || { \
			echo "error: Xcode with Metal tools is required (missing $$tool)" >&2; \
			exit 1; \
		}; \
	done
else
	@command -v "$(CXX)" >/dev/null 2>&1 || { \
		echo "error: Splash's engine builds with g++ (missing $(CXX))" >&2; \
		exit 1; \
	}
endif

install-environment:
	@$(ANNOUNCE_INSTALL_WAIT)
	@$(INSTALL_WITH_LOCK) "$(INSTALL_LOCK)" $(MAKE) --no-print-directory \
		-f "$(SPLASH_MAKEFILE)" _install-environment

# The environment is created from the interpreter under the candidate's
# installation prefix (sys.base_prefix). A symlinked launcher, such as uv's,
# names a directory without the standard library, and a resolved path names a
# versioned Homebrew keg that brew upgrade deletes; Homebrew's prefix is its
# stable opt path.
_install-environment:
	@set -eu; \
	if test -f "$(VENV)/pyvenv.cfg" && test -x "$(PYTHON)" \
		&& "$(PYTHON)" -c 'import sys; raise SystemExit(not ((3, 12) <= sys.version_info[:2] < (3, 15) and sys.prefix != sys.base_prefix))' \
			>/dev/null 2>&1 \
		&& "$(PYTHON)" -m pip --version >/dev/null 2>&1; then \
		:; \
	else \
		bootstrap=; \
		for candidate in $(PYTHON_CANDIDATES); do \
			command -v "$$candidate" >/dev/null 2>&1 || continue; \
			base=$$("$$candidate" -c 'import os, sys; path = os.path.join(sys.base_prefix, "bin", "python%d.%d" % sys.version_info[:2]); print(path if os.path.exists(path) else getattr(sys, "_base_executable", sys.executable))') \
				|| continue; \
			"$$base" -c 'import sys; raise SystemExit(not ((3, 12) <= sys.version_info[:2] < (3, 15)))' \
				>/dev/null 2>&1 || continue; \
			bootstrap=$$base; \
			break; \
		done; \
		test -n "$$bootstrap" || { \
			echo "error: Python 3.12, 3.13, or 3.14 is required" >&2; \
			exit 1; \
		}; \
		if test -L "$(VENV)"; then \
			echo "error: refusing to rebuild symlinked environment $(VENV)" >&2; \
			exit 1; \
		fi; \
		if test -e "$(VENV)"; then \
			test -d "$(VENV)" && test -f "$(VENV)/pyvenv.cfg" || { \
				echo "error: refusing to clear non-venv path $(VENV)" >&2; \
				exit 1; \
			}; \
			echo "Rebuilding unsupported or broken environment in $(VENV)..."; \
			"$$bootstrap" -m venv --clear "$(VENV)"; \
		else \
			"$$bootstrap" -m venv "$(VENV)"; \
		fi; \
	fi; \
	$(call install-requirements,--only-binary=:all:,$(REQUIREMENTS),$(VENV_STAMP))

# Shell steps that pip install $(1) -r $(2) unless stamp $(3) holds the file's
# digest. The stamp is written whole and only after pip check passes, so an
# interrupted or conflicting install is retried.
install-requirements = \
	hash=$$($(SHA256) "$(2)" | awk '{print $$1}'); \
	if test "$$(cat "$(3)" 2>/dev/null)" != "$$hash"; then \
		rm -f "$(3)"; \
		"$(PYTHON)" -m pip install $(1) -r "$(2)"; \
		"$(PYTHON)" -m pip check; \
		tmp=$$(mktemp "$(3).tmp.XXXXXX"); \
		trap 'rm -f "$$tmp"' EXIT INT TERM; \
		echo "$$hash" > "$$tmp"; \
		mv "$$tmp" "$(3)"; \
		trap - EXIT INT TERM; \
	fi

preflight: model-selection
	@test -x $(PYTHON) || { \
		echo "error: Splash is not installed; run 'make install MODEL=$(MODEL)' first" >&2; \
		exit 1; \
	}
	@$(MODEL_INSTALL) verify
	@$(PYTHON) -m pip check >/dev/null
	@TRANSFORMERS_VERBOSITY=error $(PYTHON) -c 'import server.server'

$(BUILD):
	mkdir -p $(BUILD)

$(METAL_BUILD): | $(BUILD)
	mkdir -p $@

$(METAL_BUILD)/%.air: runtime/metal/kernels/%.metal $(KERNEL_HEADERS) \
		| $(METAL_BUILD)
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(METAL) $(PROD_METALFLAGS) -c $< -o $@

# On Linux the same path holds the production SPIR-V module, linked below.
ifneq ($(SYSTEM_NAME),Linux)
$(LIB): $(PRODUCTION_AIRS)
	$(RUN_CONFIGURED) $(METALLIB) $(BUILD_INPUTS) -o $@
endif

$(HOST_STEP_LIB): $(HOST_STEP_SOURCE) | $(BUILD)
	$(RUN_CONFIGURED) $(METAL) $(PROD_METALFLAGS) $< -o $@ || { rm -f $@; \
		echo "warning: Metal did not build $@; awake host steps will run as plain ones" >&2; }

ENGINE_BUILD := $(BUILD)/engine
ENGINE_LIBRARY := $(ENGINE_BUILD)/libsplash.a
ifeq ($(SYSTEM_NAME),Darwin)
ENGINE_LINKFLAGS := -framework Foundation -framework Metal -framework IOKit \
	-framework IOSurface
else
ENGINE_LINKFLAGS := -lpthread -ldl
endif
ENGINE_DEPFLAGS := -MMD -MP
# Configuration belongs to each successful output, not to a shared timestamp:
# macOS make can treat a new stamp and an old binary in the same second as equal.
BUILD_CONFIG_TOOL := dev/tools/build_config.py
# sha256 of an output's recorded configuration: shasum is the macOS spelling,
# sha256sum the Linux one.
SHA256 = shasum -a 256
ifeq ($(SYSTEM_NAME),Linux)
SHA256 = sha256sum
endif
# Production outputs record only the production rules and their own tools'
# flags: a test rule in dev/native.mk or a C++ flag does not rebuild the
# kernels, nor a Metal flag the engine objects.
BUILD_RULES_DIGEST := $(shell $(SHA256) Makefile $(BUILD_CONFIG_TOOL) \
	| $(SHA256) | cut -c1-16)
shell-quote = '$(subst ','"'"',$(1))'
CONFIG_DIGEST := $(shell printf '%s\0' $(BUILD_RULES_DIGEST) \
	$(call shell-quote,$(CXX)) $(call shell-quote,$(ENGINE_CXXFLAGS)) \
	$(call shell-quote,$(ENGINE_OBJCXXFLAGS)) $(call shell-quote,$(ENGINE_DEPFLAGS)) \
	$(call shell-quote,$(ENGINE_LINKFLAGS)) $(call shell-quote,$(AR)) \
	| $(SHA256) | cut -c1-16)
METAL_CONFIG_DIGEST := $(shell printf '%s\0' $(BUILD_RULES_DIGEST) \
	$(call shell-quote,$(METAL)) $(call shell-quote,$(PROD_METALFLAGS)) \
	$(call shell-quote,$(METALLIB)) | $(SHA256) | cut -c1-16)
RUN_CONFIGURED = $(BUILD_ID_PYTHON) $(BUILD_CONFIG_TOOL) record \
	--output $(call shell-quote,$@) --config $(BUILD_CONFIG) --
BUILD_INPUTS = $(filter-out force-build-config,$^)
BUILD_ID_SCRIPT := dev/tools/build_identity.py
BUILD_ID_HEADER := $(ENGINE_BUILD)/BuildIdentity.hpp
BUILD_ID_STAMP := $(ENGINE_BUILD)/build-identity.json
PRODUCTION_ENGINE_INPUTS := $(sort $(shell find runtime -type f \
	\( -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.h' \
		-o -name '*.hpp' -o -name '*.m' -o -name '*.mm' \) \
	-print))
BUILD_ID_CONSTANT_ARGS = \
	--constant 'runtime=qwen-hybrid-dflash8' \
	--constant 'engine_cxxflags=$(ENGINE_CXXFLAGS)' \
	--constant 'engine_objcxxflags=$(ENGINE_OBJCXXFLAGS)' \
	--constant 'engine_linkflags=$(ENGINE_LINKFLAGS)' \
	--constant 'production_metalflags=$(PROD_METALFLAGS)'
ENGINE_MAIN_OBJECT := $(ENGINE_BUILD)/main.o
ENGINE_METAL_RUNTIME_OBJECT := $(ENGINE_BUILD)/metal/MetalBackend.o
# MetalBackend with the test seam metal/BackendInstrumentation.hpp declares.
# Only tests and benchmarks link it, ahead of the engine library, whose own
# MetalBackend object the linker then never pulls.
ENGINE_INSTRUMENTED_METAL_OBJECT := $(ENGINE_BUILD)/metal/MetalBackendInstrumented.o
# Program with the fault seam ane/ProgramInstrumentation.hpp declares, linked
# the same way.
ENGINE_INSTRUMENTED_ANE_OBJECT := $(ENGINE_BUILD)/ane/ProgramInstrumented.o
# Runtime with the test seam model/RuntimeInstrumentation.hpp declares, linked
# the same way.
ENGINE_INSTRUMENTED_RUNTIME_OBJECT := $(ENGINE_BUILD)/model/RuntimeInstrumented.o
ENGINE_CPP_SOURCES := \
	runtime/ops/AneFfn.cpp \
	runtime/ops/AneFfnCalibration.cpp \
	runtime/ops/AneFfnMeasurement.cpp \
	runtime/ops/DenseAttention.cpp \
	runtime/ops/DenseLinear.cpp \
	runtime/ops/DraftAttention.cpp \
	runtime/ops/DraftSelector.cpp \
	runtime/ops/Embedding.cpp \
	runtime/ops/ExecutionPlans.cpp \
	runtime/ops/GDN.cpp \
	runtime/ops/InklingVision.cpp \
	runtime/ops/Linear.cpp \
	runtime/ops/LinearGguf.cpp \
	runtime/ops/KernelSelection.cpp \
	runtime/ops/MoE.cpp \
	runtime/ops/Normalization.cpp \
	runtime/ops/HyperConnection.cpp \
	runtime/ops/NgramEmbedding.cpp \
	runtime/ops/ShortConvolution.cpp \
	runtime/ops/BlockResidualMix.cpp \
	runtime/ops/MessageGate.cpp \
	runtime/ops/LogitFinish.cpp \
	runtime/ops/RelativeAttention.cpp \
	runtime/ops/BlockIndexer.cpp \
	runtime/ops/PagedAttention.cpp \
	runtime/ops/PageStorage.cpp \
	runtime/ops/KvSlotFormat.cpp \
	runtime/ops/RoPE.cpp \
	runtime/ops/RowCopy.cpp \
	runtime/ops/Sampling.cpp \
	runtime/ops/StateCodec.cpp \
	runtime/ops/Vision.cpp \
	runtime/metal/DeviceCapabilities.cpp \
	runtime/metal/VulkanBackend.cpp \
	runtime/metal/VulkanChecks.cpp \
	runtime/engine/MemoryPlan.cpp \
	runtime/engine/StreamedMemoryPlan.cpp \
	runtime/engine/AneFfnStartup.cpp \
	runtime/engine/Scheduler.cpp \
	runtime/engine/Cache.cpp \
	runtime/engine/WriteBehind.cpp \
	runtime/engine/Engine.cpp \
	runtime/engine/EngineMemory.cpp \
	runtime/engine/PassCommand.cpp \
	runtime/engine/WeightResidency.cpp \
	runtime/engine/MemoryGovernor.cpp \
	runtime/engine/MemoryLedger.cpp \
	runtime/engine/MemoryControl.cpp \
	runtime/engine/KvPool.cpp \
	runtime/engine/KvCache.cpp \
	runtime/engine/KvPageTier.cpp \
	runtime/engine/CacheDirectory.cpp \
	runtime/engine/DiskSpace.cpp \
	runtime/engine/StateCache.cpp \
	runtime/model/DraftContextPlan.cpp \
	runtime/engine/Protocol.cpp \
	runtime/engine/NativeRuntime.cpp \
	runtime/engine/NativeArguments.cpp \
	runtime/engine/FdTransport.cpp \
	runtime/engine/MemoryAudit.cpp \
	runtime/engine/Status.cpp \
	runtime/model/WeightStore.cpp \
	runtime/model/GgufFile.cpp \
	runtime/model/GgufImage.cpp \
	runtime/model/GgufTarget.cpp \
	runtime/model/SafetensorsImage.cpp \
	runtime/model/SafetensorsTarget.cpp \
	runtime/model/DraftCheckpoint.cpp \
	runtime/model/WeightSource.cpp \
	runtime/model/SsdReaders.cpp \
	runtime/model/SparseRowStore.cpp \
	runtime/model/WeightImages.cpp \
	runtime/model/GgufPreparation.cpp \
	runtime/model/SlotRecycler.cpp \
	runtime/model/ExpertStore.cpp \
	runtime/model/StepCosts.cpp \
	runtime/model/VerifyBudget.cpp \
	runtime/model/LookupProposals.cpp \
	runtime/model/Qwen3_6Moe.cpp \
	runtime/model/Qwen3_8.cpp \
	runtime/model/Qwen4Exp.cpp \
	runtime/model/Qwen4Loop.cpp \
	runtime/model/Qwen4Steps.cpp \
	runtime/model/Qwen4ExpTarget.cpp \
	runtime/model/Flint.cpp \
	runtime/model/Inkling2Loop.cpp \
	runtime/model/Inkling2LoopGguf.cpp \
	runtime/model/Inkling2LoopSafetensors.cpp \
	runtime/model/Inkling2LoopSteps.cpp \
	runtime/model/Inkling2LoopTarget.cpp \
	runtime/model/InklingVision.cpp \
	runtime/model/QwenVision.cpp \
	runtime/model/VisionPreparation.cpp \
	runtime/model/VisionLoader.cpp \
	runtime/model/QwenTarget.cpp \
	runtime/model/QwenTargetLoader.cpp \
	runtime/model/DFlashDraft.cpp \
	runtime/model/ModelFactory.cpp \
	runtime/model/ModelSizing.cpp \
	runtime/model/SlotFile.cpp \
	runtime/model/KvCopyRead.cpp \
	runtime/model/KvBlockCache.cpp \
	runtime/model/KvHistoryStream.cpp \
	runtime/model/SpilledKvReads.cpp \
	runtime/model/QwenState.cpp \
	runtime/model/Runtime.cpp \
	runtime/model/RuntimeArenas.cpp
ENGINE_MM_SOURCES := \
	runtime/ane/Handoff.mm \
	runtime/ane/Program.mm \
	runtime/model/SafetensorsCheckpoint.mm \
	runtime/model/ModelDescriptor.mm \
	runtime/engine/ThermalState.mm \
	runtime/engine/RuntimeResources.mm \
	runtime/engine/Bootstrap.mm
ENGINE_OBJECTS := \
	$(patsubst runtime/%.cpp,$(ENGINE_BUILD)/%.o,$(ENGINE_CPP_SOURCES)) \
	$(patsubst runtime/%.mm,$(ENGINE_BUILD)/%.o,$(ENGINE_MM_SOURCES)) \
	$(ENGINE_METAL_RUNTIME_OBJECT)
PRODUCTION_CONFIG_TARGETS := $(ENGINE_OBJECTS) $(ENGINE_MAIN_OBJECT) \
	$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_INSTRUMENTED_ANE_OBJECT) \
	$(ENGINE_INSTRUMENTED_RUNTIME_OBJECT) \
	$(ENGINE_LIBRARY) $(TARGET)
ENGINE_DEPFILES := $(ENGINE_OBJECTS:.o=.d) $(ENGINE_MAIN_OBJECT:.o=.d) \
	$(ENGINE_INSTRUMENTED_METAL_OBJECT:.o=.d) $(ENGINE_INSTRUMENTED_ANE_OBJECT:.o=.d) \
	$(ENGINE_INSTRUMENTED_RUNTIME_OBJECT:.o=.d)

-include $(ENGINE_DEPFILES)

force-build-identity:

$(ENGINE_BUILD): | $(BUILD)
	mkdir -p $@

$(BUILD_ID_STAMP): force-build-identity | $(ENGINE_BUILD)
	@$(BUILD_ID_PYTHON) $(BUILD_ID_SCRIPT) write --root . \
		--header $(BUILD_ID_HEADER) --stamp $(BUILD_ID_STAMP) \
		$(BUILD_ID_CONSTANT_ARGS) >/dev/null

$(BUILD_ID_HEADER): $(BUILD_ID_STAMP)
	@:

$(ENGINE_BUILD)/%.o: runtime/%.cpp
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_BUILD)/%.o: runtime/%.mm
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(MM_LANGUAGE_FLAG) $(ENGINE_OBJCXXFLAGS) \
		$(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_METAL_RUNTIME_OBJECT): runtime/metal/MetalBackend.mm
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(MM_LANGUAGE_FLAG) $(ENGINE_OBJCXXFLAGS) \
		$(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_INSTRUMENTED_METAL_OBJECT): runtime/metal/MetalBackend.mm
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(MM_LANGUAGE_FLAG) $(ENGINE_OBJCXXFLAGS) \
		$(ENGINE_DEPFLAGS) \
		-DSPLASH_BACKEND_INSTRUMENTATION=1 -c $< -o $@

$(ENGINE_INSTRUMENTED_ANE_OBJECT): runtime/ane/Program.mm
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(MM_LANGUAGE_FLAG) $(ENGINE_OBJCXXFLAGS) \
		$(ENGINE_DEPFLAGS) \
		-DSPLASH_ANE_INSTRUMENTATION=1 -c $< -o $@

$(ENGINE_INSTRUMENTED_RUNTIME_OBJECT): runtime/model/Runtime.cpp
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) \
		-DSPLASH_RUNTIME_INSTRUMENTATION=1 -c $< -o $@

$(ENGINE_MAIN_OBJECT): runtime/main.mm $(BUILD_ID_HEADER)
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(MM_LANGUAGE_FLAG) $(ENGINE_OBJCXXFLAGS) \
		$(ENGINE_DEPFLAGS) \
		-include $(BUILD_ID_HEADER) -c $< -o $@

$(ENGINE_LIBRARY): $(ENGINE_OBJECTS)
	@mkdir -p $(dir $@)
	$(RM) $@
	$(RUN_CONFIGURED) $(AR) rcs $@ $(BUILD_INPUTS)

# The Vulkan backend's smoke kernel (vulkan-check), SPIR-V from GLSL where
# glslc is installed; the check names the module it dispatches.
ifeq ($(SYSTEM_NAME),Linux)
ifneq ($(shell command -v glslc 2>/dev/null),)
SMOKE_SPV := $(ENGINE_BUILD)/smoke.spv $(ENGINE_BUILD)/dense_linear.spv $(ENGINE_BUILD)/rms_norm.spv $(ENGINE_BUILD)/dense_linear_tiled.spv $(ENGINE_BUILD)/silu_gate.spv $(ENGINE_BUILD)/rope_tables.spv $(ENGINE_BUILD)/dense_attention.spv $(ENGINE_BUILD)/gguf_linear.spv $(ENGINE_BUILD)/gdn_decode.spv
$(ENGINE_BUILD)/%.spv: runtime/metal/kernels/%.comp
	@mkdir -p $(dir $@)
	glslc -o $@ $<
# The multi-kernel block module: every kernel recompiled at SPIR-V 1.3 with
# its entry renamed (one "main" per module cannot link five), then linked
# into one library the checks select by pipelineName.
BLOCK_KERNELS := rms_norm dense_linear silu_gate rope_tables dense_attention add_rows
BLOCK_PARTS := $(foreach k,$(BLOCK_KERNELS),$(ENGINE_BUILD)/block/$(k).entry.spv)
$(ENGINE_BUILD)/block/%.entry.spv: runtime/metal/kernels/%.comp
	@mkdir -p $(dir $@)
	glslc --target-env=vulkan1.1 -o $(ENGINE_BUILD)/block/$*.raw.spv $<
	spirv-dis $(ENGINE_BUILD)/block/$*.raw.spv | sed 's/%main/%$*/g; s/"main"/"$*"/g' | spirv-as --target-env spv1.3 -o $@ -
$(ENGINE_BUILD)/block.spv: $(BLOCK_PARTS)
	spirv-link --target-env vulkan1.1 $(BLOCK_PARTS) -o $@
# The two-entry MoE module (expert pass + partial reduce), same link path.
MOE_KERNELS := moe_gguf moe_reduce
MOE_PARTS := $(foreach k,$(MOE_KERNELS),$(ENGINE_BUILD)/block/$(k).entry.spv)
$(ENGINE_BUILD)/moe.spv: $(MOE_PARTS)
	spirv-link --target-env vulkan1.1 $(MOE_PARTS) -o $@
# The two-entry GDN module (decode batch + fold), same link path.
GDN_KERNELS := gdn_decode gdn_fold
GDN_PARTS := $(foreach k,$(GDN_KERNELS),$(ENGINE_BUILD)/block/$(k).entry.spv)
$(ENGINE_BUILD)/gdn.spv: $(GDN_PARTS)
	spirv-link --target-env vulkan1.1 $(GDN_PARTS) -o $@
# The three-entry sparse-attention module (block lists + split + reduce).
SPARSE_KERNELS := sparse_block_lists sparse_split_g8 sparse_reduce_g8
SPARSE_PARTS := $(foreach k,$(SPARSE_KERNELS),$(ENGINE_BUILD)/block/$(k).entry.spv)
$(ENGINE_BUILD)/sparse.spv: $(SPARSE_PARTS)
	spirv-link --target-env vulkan1.1 $(SPARSE_PARTS) -o $@
# The five-entry block-indexer module (project/pool/pending/score/select).
# The five-entry block-indexer module (project/pool/pending/score/select).
INDEXER_KERNELS := bi_project bi_pool bi_pending bi_score bi_select
INDEXER_PARTS := $(foreach k,$(INDEXER_KERNELS),$(ENGINE_BUILD)/block/$(k).entry.spv)
$(ENGINE_BUILD)/blockindexer.spv: $(INDEXER_PARTS)
	spirv-link --target-env vulkan1.1 $(INDEXER_PARTS) -o $@
# The production module the Vulkan backend loads at build/splash.metallib:
# one entry per dispatched pipelineName, each compiled from the .comp of
# <entry>_SRC (default: <entry>) renamed by the same sed step as above, with
# <entry>_DEFS for the macro-variant kernels. All entries share
# local_size_x: lavapipe applies the module's last LocalSize to every entry.
SPLASH_ENTRIES := gguf_repack copy_rows_bf16 \
	gguf_embed_af4g32 gguf_embed_af8g64 gguf_embed_f32_af8g64 \
	gguf_embed_q4k gguf_embed_q6k gguf_embed_f32_q4k gguf_embed_f32_q6k \
	rope_build_tables rope_build_draft_range_tables rope_build_tree_tables \
	decode_sample_first_rows \
	hyper_connection_init hyper_connection_low hyper_connection_mix \
	hyper_connection_combine hyper_connection_norm_loaded_2048 \
	hyper_connection_norm_loaded_2560 hyper_connection_combine_norm_loaded_2048 \
	hyper_connection_combine_norm_loaded_2560 \
	gguf_float_bf16_f32 gguf_float_bf16_bf16 gguf_float_af8g64_f32 \
	decode_sample_penalize decode_sample_argmax_sharded \
	decode_sample_argmax_reduce decode_sample_mass_sharded \
	decode_sample_vocabulary_search decode_sample_vocabulary_draw \
	decode_sample_thinking_cutoff \
	gguf_prefill_af8g64_a gguf_prefill_af4g64_a \
	gguf_prefill_af8g64_r gguf_prefill_af4g64_r \
	gguf_prefill_af8g64_g gguf_prefill_af4g64_g \
	moe_route_select_f32 moe_route_select_f32_sigmoid_biased_s0 moe_gather_rows moe_combine \
	state_quantize state_dequantize state_copy logit_finish paged_kv_stage_layer \
	gguf_column_a gguf_column_a_f32 gguf_column_r gguf_column_l \
	gguf_column_gate_up gguf_column_fused \
	norm_rms norm_rms_f32 norm_rms_staged norm_rms_staged_f32 \
	prefill_draft_context_store prefill_draft_context_load \
	prefill_gdn_prepare_vh32 prefill_gdn_scan_vh32 prefill_gdn_gate_vh32_f32 \
	prefill_gdn_prepare prefill_gdn_scan prefill_gdn_gate_f32 verify_gdn_fold verify_gdn_fold_exact \
	verify_gdn_fold_vh32 verify_gdn_fold_exact_vh32 \
	verify_gdn_fold_vh64 verify_gdn_fold_exact_vh64 \
	moe_expert_gguf_m32_gate_up moe_expert_gguf_m32_down moe_expert_load \
	moe_expert_gguf_m8_gate_up moe_expert_gguf_m8_down \
	moe_expert_gguf_m32_down_s0 moe_expert_gguf_m32_gate_up_s0_softcap4_25 \
	moe_group_routes moe_group_routes_verified moe_group_routes_s0 \
	block_residual_mix_rows block_residual_mix_rows_f32 \
	block_residual_mix_norm_rows block_residual_mix_norm_rows_f32 \
	short_convolution short_convolution_sum \
	message_gate_rows_bf16 message_gate_rows_f32 \
	relative_attention_bf16_prepare relative_attention_bf16_prepare_scaled \
	relative_attention_bf16_direct_r16 relative_attention_bf16_direct_r16_w1023 \
	ngram_embedding_gate ngram_embedding_conv ngram_embedding_history \
	ngram_embedding_commit ngram_embedding_hash prefill_draft_context_kv_kv2 \
	block_indexer_project block_indexer_pool block_indexer_pending \
	block_indexer_score block_indexer_select \
	attention_block_lists attention_sparse_reduce_kv2_g8_vt \
	attention_q8_qkv_kv2_g8_vt_f32 attention_q8_qkv_f32 \
	attention_q8_split attention_reduce attention_reduce_table16 \
	hyper_connection_norm_quarters_2048 hyper_connection_norm_quarters_2560 \
	hyper_connection_combine_norm_quarters_2048 \
	hyper_connection_combine_norm_quarters_2560 decode_linear_gguf_prepare \
	hyper_connection_low_table16 hyper_connection_mix_table16 \
	norm_rms_table16_decode norm_rms_table16_decode_f32 \
	decode_accept_tree \
	attention_q8_commit attention_q8_commit_kv2_vt draft_context_kv_commit_kv2 \
	draft_verify_rows draft_conv \
	block_indexer_commit block_indexer_pool_tree \
	block_indexer_score_tree block_indexer_select_tree \
	gguf_decode_af8g64_m48_a gguf_decode_af8g64_m64_a \
	gguf_decode_af4g64_m48_a gguf_decode_af4g64_m64_a \
	gguf_decode_af8g64_m48_r gguf_decode_af8g64_m64_r \
	gguf_decode_af4g64_m48_r gguf_decode_af4g64_m64_r \
	gguf_decode_af8g64_m48_g gguf_decode_af8g64_m64_g \
	gguf_decode_af4g64_m48_g gguf_decode_af4g64_m64_g \
	gguf_decode_af8g64_m48_l gguf_decode_af8g64_m64_l \
	gguf_decode_af4g64_m48_l gguf_decode_af4g64_m64_l \
	gguf_decode_af6g64_m48_a_f32 gguf_decode_af6g64_m64_a_f32 \
	gguf_decode_sg_af8g64_l1_a gguf_decode_sg_af8g64_l2_a \
	gguf_decode_sg_af8g64_l3_a gguf_decode_sg_af8g64_l4_a \
	gguf_decode_sg_af4g64_l1_a gguf_decode_sg_af4g64_l2_a \
	gguf_decode_sg_af4g64_l3_a gguf_decode_sg_af4g64_l4_a \
	gguf_decode_sg_af4g64_l1_g gguf_decode_sg_af4g64_l2_g \
	gguf_decode_sg_af4g64_l3_g gguf_decode_sg_af4g64_l4_g \
	gguf_decode_sg_af6g64_l1_a_f32 gguf_decode_sg_af6g64_l2_a_f32 \
	gguf_decode_sg_af6g64_l3_a_f32 gguf_decode_sg_af6g64_l4_a_f32 \
	gguf_decode_sg_fused_l1 gguf_decode_sg_fused_l2 \
	gguf_decode_sg_fused_l3 gguf_decode_sg_fused_l4 \
	gguf_decode_sg_q4k_l1_a gguf_decode_sg_q4k_l2_a \
	gguf_decode_sg_q4k_l3_a gguf_decode_sg_q4k_l4_a \
	gguf_decode_sg_q4k_l1_a_f32 gguf_decode_sg_q4k_l2_a_f32 \
	gguf_decode_sg_q4k_l3_a_f32 gguf_decode_sg_q4k_l4_a_f32 \
	gguf_decode_sg_q4k_l1_r gguf_decode_sg_q4k_l2_r \
	gguf_decode_sg_q4k_l3_r gguf_decode_sg_q4k_l4_r \
	gguf_decode_sg_q4k_l1_g gguf_decode_sg_q4k_l2_g \
	gguf_decode_sg_q4k_l3_g gguf_decode_sg_q4k_l4_g \
	gguf_decode_sg_q6k_l1_a gguf_decode_sg_q6k_l2_a \
	gguf_decode_sg_q6k_l3_a gguf_decode_sg_q6k_l4_a \
	gguf_decode_sg_q6k_l1_a_f32 gguf_decode_sg_q6k_l2_a_f32 \
	gguf_decode_sg_q6k_l3_a_f32 gguf_decode_sg_q6k_l4_a_f32 \
	gguf_decode_sg_q6k_l1_r gguf_decode_sg_q6k_l2_r \
	gguf_decode_sg_q6k_l3_r gguf_decode_sg_q6k_l4_r \
	gguf_decode_sg_q6k_l1_g gguf_decode_sg_q6k_l2_g \
	gguf_decode_sg_q6k_l3_g gguf_decode_sg_q6k_l4_g \
	gguf_decode_fused_m8 gguf_decode_fused_m16 \
	gguf_decode_fused_m32 gguf_decode_fused_m48 \
	gguf_decode_fused_m64 \
	gguf_decode_q4k_m48_a gguf_decode_q4k_m64_a \
	gguf_decode_q6k_m48_a gguf_decode_q6k_m64_a \
	gguf_decode_q4k_m48_r gguf_decode_q4k_m64_r \
	gguf_decode_q6k_m48_r gguf_decode_q6k_m64_r \
	gguf_decode_q4k_m48_g gguf_decode_q4k_m64_g \
	gguf_decode_q6k_m48_g gguf_decode_q6k_m64_g \
	gguf_decode_q4k_m48_l gguf_decode_q4k_m64_l \
	gguf_decode_q6k_m48_l gguf_decode_q6k_m64_l \
	gguf_decode_q4k_m8_a gguf_decode_q4k_m16_a \
	gguf_decode_q4k_m32_a gguf_decode_q6k_m8_a \
	gguf_decode_q6k_m16_a gguf_decode_q6k_m32_a \
	gguf_decode_q4k_m8_a_f32 gguf_decode_q4k_m16_a_f32 \
	gguf_decode_q4k_m32_a_f32 gguf_decode_q4k_m48_a_f32 \
	gguf_decode_q4k_m64_a_f32 gguf_decode_q6k_m8_a_f32 \
	gguf_decode_q6k_m16_a_f32 gguf_decode_q6k_m32_a_f32 \
	gguf_decode_q6k_m48_a_f32 gguf_decode_q6k_m64_a_f32 \
	gguf_decode_q4k_m8_r gguf_decode_q4k_m16_r \
	gguf_decode_q4k_m32_r gguf_decode_q6k_m8_r \
	gguf_decode_q6k_m16_r gguf_decode_q6k_m32_r \
	gguf_decode_q4k_m8_g gguf_decode_q4k_m16_g \
	gguf_decode_q4k_m32_g gguf_decode_q6k_m8_g \
	gguf_decode_q6k_m16_g gguf_decode_q6k_m32_g \
	gguf_decode_q4k_m8_gate_up gguf_decode_q4k_m16_gate_up \
	gguf_decode_q4k_m32_gate_up gguf_decode_q6k_m8_gate_up \
	gguf_decode_q6k_m16_gate_up gguf_decode_q6k_m32_gate_up \
	gguf_decode_af4g64_m8_gate_up gguf_decode_af4g64_m16_gate_up \
	gguf_decode_af4g64_m32_gate_up gguf_decode_af8g64_m8_gate_up \
	gguf_decode_af8g64_m16_gate_up gguf_decode_af8g64_m32_gate_up \
	gguf_decode_af4g64_m8_a gguf_decode_af4g64_m16_a \
	gguf_decode_af4g64_m32_a gguf_decode_af8g64_m8_a \
	gguf_decode_af8g64_m16_a gguf_decode_af8g64_m32_a \
	gguf_decode_af4g64_m8_a_f32 gguf_decode_af4g64_m16_a_f32 \
	gguf_decode_af4g64_m32_a_f32 gguf_decode_af4g64_m48_a_f32 \
	gguf_decode_af4g64_m64_a_f32 gguf_decode_af8g64_m8_a_f32 \
	gguf_decode_af8g64_m16_a_f32 gguf_decode_af8g64_m32_a_f32 \
	gguf_decode_af8g64_m48_a_f32 gguf_decode_af8g64_m64_a_f32 \
	gguf_decode_af4g64_m8_r gguf_decode_af4g64_m16_r \
	gguf_decode_af4g64_m32_r gguf_decode_af8g64_m8_r \
	gguf_decode_af8g64_m16_r gguf_decode_af8g64_m32_r \
	gguf_decode_af4g64_m8_g gguf_decode_af4g64_m16_g \
	gguf_decode_af4g64_m32_g gguf_decode_af8g64_m8_g \
	gguf_decode_af8g64_m16_g gguf_decode_af8g64_m32_g \
	gguf_decode_sg_af8g64_l1_a_f32 gguf_decode_sg_af8g64_l2_a_f32 \
	gguf_decode_sg_af8g64_l3_a_f32 gguf_decode_sg_af8g64_l4_a_f32 \
	gguf_decode_sg_af8g64_l1_r gguf_decode_sg_af8g64_l2_r \
	gguf_decode_sg_af8g64_l3_r gguf_decode_sg_af8g64_l4_r \
	gguf_decode_sg_af8g64_l1_g gguf_decode_sg_af8g64_l2_g \
	gguf_decode_sg_af8g64_l3_g gguf_decode_sg_af8g64_l4_g \
	gguf_decode_sg_af4g64_l1_a_f32 gguf_decode_sg_af4g64_l2_a_f32 \
	gguf_decode_sg_af4g64_l3_a_f32 gguf_decode_sg_af4g64_l4_a_f32 \
	gguf_decode_sg_af4g64_l1_r gguf_decode_sg_af4g64_l2_r \
	gguf_decode_sg_af4g64_l3_r gguf_decode_sg_af4g64_l4_r \
	gguf_decode_sg_af6g64_l1_a gguf_decode_sg_af6g64_l2_a \
	gguf_decode_sg_af6g64_l3_a gguf_decode_sg_af6g64_l4_a \
	gguf_decode_sg_af6g64_l1_r gguf_decode_sg_af6g64_l2_r \
	gguf_decode_sg_af6g64_l3_r gguf_decode_sg_af6g64_l4_r \
	gguf_decode_sg_af6g64_l1_g gguf_decode_sg_af6g64_l2_g \
	gguf_decode_sg_af6g64_l3_g gguf_decode_sg_af6g64_l4_g \
	gguf_prefill_q4k_a gguf_prefill_q6k_a gguf_prefill_q5k_a gguf_prefill_q80_a \
	gguf_prefill_q4k_r gguf_prefill_q6k_r \
	gguf_prefill_q4k_g gguf_prefill_q6k_g \
	verify_gdn_fused_vh32_f32 verify_gdn_fused_vh32_f32_r16 \
	verify_gdn_fused_table16_vh32_f32 verify_gdn_fused_table16_vh32_f32_r16 \
	verify_gdn_fused_f32 verify_gdn_fused_f32_r16 \
	verify_gdn_fused_table16_f32 verify_gdn_fused_table16_f32_r16 \
	draft_select_top16_sharded draft_select_edges \
	attention_sparse_reduce_kv2_g8_vt_table16 \
	draft_attention_bf16_reduce_q16kv2 draft_attention_qkv_q16kv2 draft_attention_bf16_split_q16kv2_causal draft_attention_bf16_split_q16kv2 \
	draft_attention_bf16_reduce draft_attention_qkv draft_attention_bf16_split_causal draft_attention_bf16_split \
	prefill_draft_context_kv draft_context_kv_commit \
	attention_q8_sparse_kv2_g8_vt draft_select_tree draft_context_window_commit draft_mask_rows
attention_q8_sparse_kv2_g8_vt_SRC := sparse_split_q8_g8
draft_attention_qkv_q16kv2_SRC := draft_attention_qkv
draft_attention_bf16_split_q16kv2_causal_SRC := draft_attention_split
draft_attention_bf16_split_q16kv2_causal_DEFS := -DCAUSAL
draft_attention_bf16_split_q16kv2_SRC := draft_attention_split
draft_attention_bf16_reduce_q16kv2_SRC := draft_attention_bf16_reduce
draft_attention_bf16_reduce_SRC := draft_attention_bf16_reduce
draft_attention_bf16_reduce_DEFS := -DQHEADS=32u -DGROUPS=8u
draft_attention_qkv_SRC := draft_attention_qkv
draft_attention_qkv_DEFS := -DQHEADS=32u -DKVHEADS=8u
draft_attention_bf16_split_causal_SRC := draft_attention_split
draft_attention_bf16_split_causal_DEFS := -DQHEADS=32u -DKVHEADS=8u -DGROUPS=8u -DCAUSAL
draft_attention_bf16_split_SRC := draft_attention_split
draft_attention_bf16_split_DEFS := -DQHEADS=32u -DKVHEADS=8u -DGROUPS=8u
prefill_draft_context_kv_SRC := prefill_draft_context_kv_kv2
prefill_draft_context_kv_DEFS := -DKVHEADS=8u
draft_context_kv_commit_SRC := draft_context_kv_commit
draft_context_kv_commit_DEFS := -DKVH=8u
draft_context_window_commit_SRC := draft_context_window_commit
draft_mask_rows_SRC := draft_mask_rows
hyper_connection_norm_loaded_2048_SRC := hyper_connection_norm_loaded
hyper_connection_norm_loaded_2048_DEFS := -DNHIDDEN=2048u
hyper_connection_combine_norm_loaded_2048_SRC := hyper_connection_norm_loaded
hyper_connection_combine_norm_loaded_2048_DEFS := -DNHIDDEN=2048u -DCOMBINE
hyper_connection_norm_loaded_2560_SRC := hyper_connection_norm_loaded
hyper_connection_norm_loaded_2560_DEFS := -DNHIDDEN=2560u
hyper_connection_combine_norm_loaded_2560_SRC := hyper_connection_norm_loaded
hyper_connection_combine_norm_loaded_2560_DEFS := -DNHIDDEN=2560u -DCOMBINE
hyper_connection_norm_quarters_2048_SRC := hyper_connection_norm_quarters
hyper_connection_norm_quarters_2048_DEFS := -DNHIDDEN=2048u
hyper_connection_combine_norm_quarters_2048_SRC := hyper_connection_norm_quarters
hyper_connection_combine_norm_quarters_2048_DEFS := -DNHIDDEN=2048u -DCOMBINE
hyper_connection_norm_quarters_2560_SRC := hyper_connection_norm_quarters
hyper_connection_norm_quarters_2560_DEFS := -DNHIDDEN=2560u
hyper_connection_combine_norm_quarters_2560_SRC := hyper_connection_norm_quarters
hyper_connection_combine_norm_quarters_2560_DEFS := -DNHIDDEN=2560u -DCOMBINE
attention_sparse_reduce_kv2_g8_vt_table16_SRC := sparse_reduce_g8
attention_sparse_reduce_kv2_g8_vt_table16_DEFS := -DTABLE16
gguf_decode_af8g64_m48_a_SRC := gguf_decode_staged
gguf_decode_af8g64_m48_a_DEFS := -DBITS=8 -DMG=2 -DR=48
gguf_decode_af8g64_m64_a_SRC := gguf_decode_staged
gguf_decode_af8g64_m64_a_DEFS := -DBITS=8 -DMG=2 -DR=64
gguf_decode_af4g64_m48_a_SRC := gguf_decode_staged
gguf_decode_af4g64_m48_a_DEFS := -DBITS=4 -DMG=2 -DR=48
gguf_decode_af4g64_m64_a_SRC := gguf_decode_staged
gguf_decode_af4g64_m64_a_DEFS := -DBITS=4 -DMG=2 -DR=64
gguf_decode_af8g64_m48_r_SRC := gguf_decode_staged
gguf_decode_af8g64_m48_r_DEFS := -DBITS=8 -DMG=2 -DR=48 -DEP_R
gguf_decode_af8g64_m64_r_SRC := gguf_decode_staged
gguf_decode_af8g64_m64_r_DEFS := -DBITS=8 -DMG=2 -DR=64 -DEP_R
gguf_decode_af4g64_m48_r_SRC := gguf_decode_staged
gguf_decode_af4g64_m48_r_DEFS := -DBITS=4 -DMG=2 -DR=48 -DEP_R
gguf_decode_af4g64_m64_r_SRC := gguf_decode_staged
gguf_decode_af4g64_m64_r_DEFS := -DBITS=4 -DMG=2 -DR=64 -DEP_R
gguf_decode_af8g64_m48_g_SRC := gguf_decode_staged
gguf_decode_af8g64_m48_g_DEFS := -DBITS=8 -DMG=2 -DR=48 -DEP_G
gguf_decode_af8g64_m64_g_SRC := gguf_decode_staged
gguf_decode_af8g64_m64_g_DEFS := -DBITS=8 -DMG=2 -DR=64 -DEP_G
gguf_decode_af4g64_m48_g_SRC := gguf_decode_staged
gguf_decode_af4g64_m48_g_DEFS := -DBITS=4 -DMG=2 -DR=48 -DEP_G
gguf_decode_af4g64_m64_g_SRC := gguf_decode_staged
gguf_decode_af4g64_m64_g_DEFS := -DBITS=4 -DMG=2 -DR=64 -DEP_G
gguf_decode_af8g64_m48_l_SRC := gguf_decode_staged
gguf_decode_af8g64_m48_l_DEFS := -DBITS=8 -DMG=2 -DR=48 -DEP_L
gguf_decode_af8g64_m64_l_SRC := gguf_decode_staged
gguf_decode_af8g64_m64_l_DEFS := -DBITS=8 -DMG=2 -DR=64 -DEP_L
gguf_decode_af4g64_m48_l_SRC := gguf_decode_staged
gguf_decode_af4g64_m48_l_DEFS := -DBITS=4 -DMG=2 -DR=48 -DEP_L
gguf_decode_af4g64_m64_l_SRC := gguf_decode_staged
gguf_decode_af4g64_m64_l_DEFS := -DBITS=4 -DMG=2 -DR=64 -DEP_L
gguf_decode_af6g64_m48_a_f32_SRC := gguf_decode_staged
gguf_decode_af6g64_m48_a_f32_DEFS := -DBITS=6 -DMG=2 -DR=48 -DOUT_F32
gguf_decode_af6g64_m64_a_f32_SRC := gguf_decode_staged
gguf_decode_af6g64_m64_a_f32_DEFS := -DBITS=6 -DMG=2 -DR=64 -DOUT_F32
gguf_decode_q4k_m48_a_SRC := gguf_decode_staged
gguf_decode_q4k_m48_a_DEFS := -DR=48 -DKFMT=0
gguf_decode_q4k_m64_a_SRC := gguf_decode_staged
gguf_decode_q4k_m64_a_DEFS := -DR=64 -DKFMT=0
gguf_decode_q6k_m48_a_SRC := gguf_decode_staged
gguf_decode_q6k_m48_a_DEFS := -DR=48 -DKFMT=4
gguf_decode_q6k_m64_a_SRC := gguf_decode_staged
gguf_decode_q6k_m64_a_DEFS := -DR=64 -DKFMT=4
gguf_decode_q4k_m48_r_SRC := gguf_decode_staged
gguf_decode_q4k_m48_r_DEFS := -DR=48 -DKFMT=0 -DEP_R
gguf_decode_q4k_m64_r_SRC := gguf_decode_staged
gguf_decode_q4k_m64_r_DEFS := -DR=64 -DKFMT=0 -DEP_R
gguf_decode_q6k_m48_r_SRC := gguf_decode_staged
gguf_decode_q6k_m48_r_DEFS := -DR=48 -DKFMT=4 -DEP_R
gguf_decode_q6k_m64_r_SRC := gguf_decode_staged
gguf_decode_q6k_m64_r_DEFS := -DR=64 -DKFMT=4 -DEP_R
gguf_decode_q4k_m48_g_SRC := gguf_decode_staged
gguf_decode_q4k_m48_g_DEFS := -DR=48 -DKFMT=0 -DEP_G
gguf_decode_q4k_m64_g_SRC := gguf_decode_staged
gguf_decode_q4k_m64_g_DEFS := -DR=64 -DKFMT=0 -DEP_G
gguf_decode_q6k_m48_g_SRC := gguf_decode_staged
gguf_decode_q6k_m48_g_DEFS := -DR=48 -DKFMT=4 -DEP_G
gguf_decode_q6k_m64_g_SRC := gguf_decode_staged
gguf_decode_q6k_m64_g_DEFS := -DR=64 -DKFMT=4 -DEP_G
gguf_decode_q4k_m48_l_SRC := gguf_decode_staged
gguf_decode_q4k_m48_l_DEFS := -DR=48 -DKFMT=0 -DEP_L
gguf_decode_q4k_m64_l_SRC := gguf_decode_staged
gguf_decode_q4k_m64_l_DEFS := -DR=64 -DKFMT=0 -DEP_L
gguf_decode_q6k_m48_l_SRC := gguf_decode_staged
gguf_decode_q6k_m48_l_DEFS := -DR=48 -DKFMT=4 -DEP_L
gguf_decode_q6k_m64_l_SRC := gguf_decode_staged
gguf_decode_q6k_m64_l_DEFS := -DR=64 -DKFMT=4 -DEP_L
gguf_decode_q4k_m8_a_SRC := gguf_decode_staged
gguf_decode_q4k_m8_a_DEFS := -DR=8 -DKFMT=0
gguf_decode_q4k_m16_a_SRC := gguf_decode_staged
gguf_decode_q4k_m16_a_DEFS := -DR=16 -DKFMT=0
gguf_decode_q4k_m32_a_SRC := gguf_decode_staged
gguf_decode_q4k_m32_a_DEFS := -DR=32 -DKFMT=0
gguf_decode_q6k_m8_a_SRC := gguf_decode_staged
gguf_decode_q6k_m8_a_DEFS := -DR=8 -DKFMT=4
gguf_decode_q6k_m16_a_SRC := gguf_decode_staged
gguf_decode_q6k_m16_a_DEFS := -DR=16 -DKFMT=4
gguf_decode_q6k_m32_a_SRC := gguf_decode_staged
gguf_decode_q6k_m32_a_DEFS := -DR=32 -DKFMT=4
gguf_decode_q4k_m8_a_f32_SRC := gguf_decode_staged
gguf_decode_q4k_m8_a_f32_DEFS := -DR=8 -DKFMT=0 -DOUT_F32
gguf_decode_q4k_m16_a_f32_SRC := gguf_decode_staged
gguf_decode_q4k_m16_a_f32_DEFS := -DR=16 -DKFMT=0 -DOUT_F32
gguf_decode_q4k_m32_a_f32_SRC := gguf_decode_staged
gguf_decode_q4k_m32_a_f32_DEFS := -DR=32 -DKFMT=0 -DOUT_F32
gguf_decode_q4k_m48_a_f32_SRC := gguf_decode_staged
gguf_decode_q4k_m48_a_f32_DEFS := -DR=48 -DKFMT=0 -DOUT_F32
gguf_decode_q4k_m64_a_f32_SRC := gguf_decode_staged
gguf_decode_q4k_m64_a_f32_DEFS := -DR=64 -DKFMT=0 -DOUT_F32
gguf_decode_q6k_m8_a_f32_SRC := gguf_decode_staged
gguf_decode_q6k_m8_a_f32_DEFS := -DR=8 -DKFMT=4 -DOUT_F32
gguf_decode_q6k_m16_a_f32_SRC := gguf_decode_staged
gguf_decode_q6k_m16_a_f32_DEFS := -DR=16 -DKFMT=4 -DOUT_F32
gguf_decode_q6k_m32_a_f32_SRC := gguf_decode_staged
gguf_decode_q6k_m32_a_f32_DEFS := -DR=32 -DKFMT=4 -DOUT_F32
gguf_decode_q6k_m48_a_f32_SRC := gguf_decode_staged
gguf_decode_q6k_m48_a_f32_DEFS := -DR=48 -DKFMT=4 -DOUT_F32
gguf_decode_q6k_m64_a_f32_SRC := gguf_decode_staged
gguf_decode_q6k_m64_a_f32_DEFS := -DR=64 -DKFMT=4 -DOUT_F32
gguf_decode_q4k_m8_r_SRC := gguf_decode_staged
gguf_decode_q4k_m8_r_DEFS := -DR=8 -DKFMT=0 -DEP_R
gguf_decode_q4k_m16_r_SRC := gguf_decode_staged
gguf_decode_q4k_m16_r_DEFS := -DR=16 -DKFMT=0 -DEP_R
gguf_decode_q4k_m32_r_SRC := gguf_decode_staged
gguf_decode_q4k_m32_r_DEFS := -DR=32 -DKFMT=0 -DEP_R
gguf_decode_q6k_m8_r_SRC := gguf_decode_staged
gguf_decode_q6k_m8_r_DEFS := -DR=8 -DKFMT=4 -DEP_R
gguf_decode_q6k_m16_r_SRC := gguf_decode_staged
gguf_decode_q6k_m16_r_DEFS := -DR=16 -DKFMT=4 -DEP_R
gguf_decode_q6k_m32_r_SRC := gguf_decode_staged
gguf_decode_q6k_m32_r_DEFS := -DR=32 -DKFMT=4 -DEP_R
gguf_decode_q4k_m8_g_SRC := gguf_decode_staged
gguf_decode_q4k_m8_g_DEFS := -DR=8 -DKFMT=0 -DEP_G
gguf_decode_q4k_m16_g_SRC := gguf_decode_staged
gguf_decode_q4k_m16_g_DEFS := -DR=16 -DKFMT=0 -DEP_G
gguf_decode_q4k_m32_g_SRC := gguf_decode_staged
gguf_decode_q4k_m32_g_DEFS := -DR=32 -DKFMT=0 -DEP_G
gguf_decode_q6k_m8_g_SRC := gguf_decode_staged
gguf_decode_q6k_m8_g_DEFS := -DR=8 -DKFMT=4 -DEP_G
gguf_decode_q6k_m16_g_SRC := gguf_decode_staged
gguf_decode_q6k_m16_g_DEFS := -DR=16 -DKFMT=4 -DEP_G
gguf_decode_q6k_m32_g_SRC := gguf_decode_staged
gguf_decode_q6k_m32_g_DEFS := -DR=32 -DKFMT=4 -DEP_G
gguf_decode_q4k_m8_gate_up_SRC := gguf_decode_gate_up
gguf_decode_q4k_m8_gate_up_DEFS := -DR=8 -DKFMT=0
gguf_decode_q4k_m16_gate_up_SRC := gguf_decode_gate_up
gguf_decode_q4k_m16_gate_up_DEFS := -DR=16 -DKFMT=0
gguf_decode_q4k_m32_gate_up_SRC := gguf_decode_gate_up
gguf_decode_q4k_m32_gate_up_DEFS := -DR=32 -DKFMT=0
gguf_decode_q6k_m8_gate_up_SRC := gguf_decode_gate_up
gguf_decode_q6k_m8_gate_up_DEFS := -DR=8 -DKFMT=4
gguf_decode_q6k_m16_gate_up_SRC := gguf_decode_gate_up
gguf_decode_q6k_m16_gate_up_DEFS := -DR=16 -DKFMT=4
gguf_decode_q6k_m32_gate_up_SRC := gguf_decode_gate_up
gguf_decode_q6k_m32_gate_up_DEFS := -DR=32 -DKFMT=4
gguf_prefill_q4k_a_SRC := gguf_prefill
gguf_prefill_q4k_a_DEFS := -DKFMT=0
gguf_prefill_q6k_a_SRC := gguf_prefill
gguf_prefill_q6k_a_DEFS := -DKFMT=4
gguf_prefill_q5k_a_SRC := gguf_prefill
gguf_prefill_q5k_a_DEFS := -DKFMT=5
gguf_prefill_q80_a_SRC := gguf_prefill
gguf_prefill_q80_a_DEFS := -DKFMT=8
gguf_prefill_q4k_r_SRC := gguf_prefill
gguf_prefill_q4k_r_DEFS := -DKFMT=0 -DEP_R
gguf_prefill_q6k_r_SRC := gguf_prefill
gguf_prefill_q6k_r_DEFS := -DKFMT=4 -DEP_R
gguf_prefill_q4k_g_SRC := gguf_prefill
gguf_prefill_q4k_g_DEFS := -DKFMT=0 -DEP_G
gguf_prefill_q6k_g_SRC := gguf_prefill
gguf_prefill_q6k_g_DEFS := -DKFMT=4 -DEP_G
gguf_decode_sg_af8g64_l1_a_SRC := gguf_decode_sg
gguf_decode_sg_af8g64_l1_a_DEFS := -DBITS=8 -DMG=2 -DL=1
gguf_decode_sg_af8g64_l2_a_SRC := gguf_decode_sg
gguf_decode_sg_af8g64_l2_a_DEFS := -DBITS=8 -DMG=2 -DL=2
gguf_decode_sg_af8g64_l3_a_SRC := gguf_decode_sg
gguf_decode_sg_af8g64_l3_a_DEFS := -DBITS=8 -DMG=2 -DL=3
gguf_decode_sg_af8g64_l4_a_SRC := gguf_decode_sg
gguf_decode_sg_af8g64_l4_a_DEFS := -DBITS=8 -DMG=2 -DL=4
gguf_decode_sg_af4g64_l1_a_SRC := gguf_decode_sg
gguf_decode_sg_af4g64_l1_a_DEFS := -DBITS=4 -DMG=2 -DL=1
gguf_decode_sg_af4g64_l1_g_SRC := gguf_decode_sg
gguf_decode_sg_af4g64_l1_g_DEFS := -DBITS=4 -DMG=2 -DL=1 -DGATE
gguf_decode_sg_af4g64_l2_a_SRC := gguf_decode_sg
gguf_decode_sg_af4g64_l2_a_DEFS := -DBITS=4 -DMG=2 -DL=2
gguf_decode_sg_af4g64_l2_g_SRC := gguf_decode_sg
gguf_decode_sg_af4g64_l2_g_DEFS := -DBITS=4 -DMG=2 -DL=2 -DGATE
gguf_decode_sg_af4g64_l3_a_SRC := gguf_decode_sg
gguf_decode_sg_af4g64_l3_a_DEFS := -DBITS=4 -DMG=2 -DL=3
gguf_decode_sg_af4g64_l3_g_SRC := gguf_decode_sg
gguf_decode_sg_af4g64_l3_g_DEFS := -DBITS=4 -DMG=2 -DL=3 -DGATE
gguf_decode_sg_af4g64_l4_a_SRC := gguf_decode_sg
gguf_decode_sg_af4g64_l4_a_DEFS := -DBITS=4 -DMG=2 -DL=4
gguf_decode_sg_af4g64_l4_g_SRC := gguf_decode_sg
gguf_decode_sg_af4g64_l4_g_DEFS := -DBITS=4 -DMG=2 -DL=4 -DGATE
gguf_decode_sg_af6g64_l1_a_f32_SRC := gguf_decode_sg
gguf_decode_sg_af6g64_l1_a_f32_DEFS := -DBITS=6 -DMG=2 -DL=1 -DOUT_F32
gguf_decode_sg_fused_l1_SRC := gguf_decode_sg
gguf_decode_sg_fused_l1_DEFS := -DFUSED -DL=1
gguf_decode_sg_af6g64_l2_a_f32_SRC := gguf_decode_sg
gguf_decode_sg_af6g64_l2_a_f32_DEFS := -DBITS=6 -DMG=2 -DL=2 -DOUT_F32
gguf_decode_sg_fused_l2_SRC := gguf_decode_sg
gguf_decode_sg_fused_l2_DEFS := -DFUSED -DL=2
gguf_decode_sg_af6g64_l3_a_f32_SRC := gguf_decode_sg
gguf_decode_sg_af6g64_l3_a_f32_DEFS := -DBITS=6 -DMG=2 -DL=3 -DOUT_F32
gguf_decode_sg_fused_l3_SRC := gguf_decode_sg
gguf_decode_sg_fused_l3_DEFS := -DFUSED -DL=3
gguf_decode_sg_af6g64_l4_a_f32_SRC := gguf_decode_sg
gguf_decode_sg_af6g64_l4_a_f32_DEFS := -DBITS=6 -DMG=2 -DL=4 -DOUT_F32
gguf_decode_sg_fused_l4_SRC := gguf_decode_sg
gguf_decode_sg_fused_l4_DEFS := -DFUSED -DL=4
gguf_decode_sg_q4k_l1_a_SRC := gguf_decode_sg
gguf_decode_sg_q4k_l1_a_DEFS := -DKFMT=0 -DL=1
gguf_decode_sg_q4k_l2_a_SRC := gguf_decode_sg
gguf_decode_sg_q4k_l2_a_DEFS := -DKFMT=0 -DL=2
gguf_decode_sg_q4k_l3_a_SRC := gguf_decode_sg
gguf_decode_sg_q4k_l3_a_DEFS := -DKFMT=0 -DL=3
gguf_decode_sg_q4k_l4_a_SRC := gguf_decode_sg
gguf_decode_sg_q4k_l4_a_DEFS := -DKFMT=0 -DL=4
gguf_decode_sg_q4k_l1_a_f32_SRC := gguf_decode_sg
gguf_decode_sg_q4k_l1_a_f32_DEFS := -DKFMT=0 -DL=1 -DOUT_F32
gguf_decode_sg_q4k_l2_a_f32_SRC := gguf_decode_sg
gguf_decode_sg_q4k_l2_a_f32_DEFS := -DKFMT=0 -DL=2 -DOUT_F32
gguf_decode_sg_q4k_l3_a_f32_SRC := gguf_decode_sg
gguf_decode_sg_q4k_l3_a_f32_DEFS := -DKFMT=0 -DL=3 -DOUT_F32
gguf_decode_sg_q4k_l4_a_f32_SRC := gguf_decode_sg
gguf_decode_sg_q4k_l4_a_f32_DEFS := -DKFMT=0 -DL=4 -DOUT_F32
gguf_decode_sg_q4k_l1_r_SRC := gguf_decode_sg
gguf_decode_sg_q4k_l1_r_DEFS := -DKFMT=0 -DL=1 -DRESID
gguf_decode_sg_q4k_l2_r_SRC := gguf_decode_sg
gguf_decode_sg_q4k_l2_r_DEFS := -DKFMT=0 -DL=2 -DRESID
gguf_decode_sg_q4k_l3_r_SRC := gguf_decode_sg
gguf_decode_sg_q4k_l3_r_DEFS := -DKFMT=0 -DL=3 -DRESID
gguf_decode_sg_q4k_l4_r_SRC := gguf_decode_sg
gguf_decode_sg_q4k_l4_r_DEFS := -DKFMT=0 -DL=4 -DRESID
gguf_decode_sg_q4k_l1_g_SRC := gguf_decode_sg
gguf_decode_sg_q4k_l1_g_DEFS := -DKFMT=0 -DL=1 -DGATE
gguf_decode_sg_q4k_l2_g_SRC := gguf_decode_sg
gguf_decode_sg_q4k_l2_g_DEFS := -DKFMT=0 -DL=2 -DGATE
gguf_decode_sg_q4k_l3_g_SRC := gguf_decode_sg
gguf_decode_sg_q4k_l3_g_DEFS := -DKFMT=0 -DL=3 -DGATE
gguf_decode_sg_q4k_l4_g_SRC := gguf_decode_sg
gguf_decode_sg_q4k_l4_g_DEFS := -DKFMT=0 -DL=4 -DGATE
gguf_decode_sg_q6k_l1_a_SRC := gguf_decode_sg
gguf_decode_sg_q6k_l1_a_DEFS := -DKFMT=4 -DL=1
gguf_decode_sg_q6k_l2_a_SRC := gguf_decode_sg
gguf_decode_sg_q6k_l2_a_DEFS := -DKFMT=4 -DL=2
gguf_decode_sg_q6k_l3_a_SRC := gguf_decode_sg
gguf_decode_sg_q6k_l3_a_DEFS := -DKFMT=4 -DL=3
gguf_decode_sg_q6k_l4_a_SRC := gguf_decode_sg
gguf_decode_sg_q6k_l4_a_DEFS := -DKFMT=4 -DL=4
gguf_decode_sg_q6k_l1_a_f32_SRC := gguf_decode_sg
gguf_decode_sg_q6k_l1_a_f32_DEFS := -DKFMT=4 -DL=1 -DOUT_F32
gguf_decode_sg_q6k_l2_a_f32_SRC := gguf_decode_sg
gguf_decode_sg_q6k_l2_a_f32_DEFS := -DKFMT=4 -DL=2 -DOUT_F32
gguf_decode_sg_q6k_l3_a_f32_SRC := gguf_decode_sg
gguf_decode_sg_q6k_l3_a_f32_DEFS := -DKFMT=4 -DL=3 -DOUT_F32
gguf_decode_sg_q6k_l4_a_f32_SRC := gguf_decode_sg
gguf_decode_sg_q6k_l4_a_f32_DEFS := -DKFMT=4 -DL=4 -DOUT_F32
gguf_decode_sg_q6k_l1_r_SRC := gguf_decode_sg
gguf_decode_sg_q6k_l1_r_DEFS := -DKFMT=4 -DL=1 -DRESID
gguf_decode_sg_q6k_l2_r_SRC := gguf_decode_sg
gguf_decode_sg_q6k_l2_r_DEFS := -DKFMT=4 -DL=2 -DRESID
gguf_decode_sg_q6k_l3_r_SRC := gguf_decode_sg
gguf_decode_sg_q6k_l3_r_DEFS := -DKFMT=4 -DL=3 -DRESID
gguf_decode_sg_q6k_l4_r_SRC := gguf_decode_sg
gguf_decode_sg_q6k_l4_r_DEFS := -DKFMT=4 -DL=4 -DRESID
gguf_decode_sg_q6k_l1_g_SRC := gguf_decode_sg
gguf_decode_sg_q6k_l1_g_DEFS := -DKFMT=4 -DL=1 -DGATE
gguf_decode_sg_q6k_l2_g_SRC := gguf_decode_sg
gguf_decode_sg_q6k_l2_g_DEFS := -DKFMT=4 -DL=2 -DGATE
gguf_decode_sg_q6k_l3_g_SRC := gguf_decode_sg
gguf_decode_sg_q6k_l3_g_DEFS := -DKFMT=4 -DL=3 -DGATE
gguf_decode_sg_q6k_l4_g_SRC := gguf_decode_sg
gguf_decode_sg_q6k_l4_g_DEFS := -DKFMT=4 -DL=4 -DGATE
verify_gdn_fused_vh32_f32_SRC := verify_gdn_fused
verify_gdn_fused_vh32_f32_DEFS := -DVH=32u -DCONV=8192u -DPW=12544u -DROWS_=8u
verify_gdn_fused_vh32_f32_r16_SRC := verify_gdn_fused
verify_gdn_fused_vh32_f32_r16_DEFS := -DVH=32u -DCONV=8192u -DPW=12544u -DROWS_=16u
verify_gdn_fused_table16_vh32_f32_SRC := verify_gdn_fused
verify_gdn_fused_table16_vh32_f32_DEFS := -DTABLE16 -DVH=32u -DCONV=8192u -DPW=12544u -DROWS_=8u
verify_gdn_fused_table16_vh32_f32_r16_SRC := verify_gdn_fused
verify_gdn_fused_table16_vh32_f32_r16_DEFS := -DTABLE16 -DVH=32u -DCONV=8192u -DPW=12544u -DROWS_=16u
verify_gdn_fused_f32_SRC := verify_gdn_fused
verify_gdn_fused_f32_DEFS := -DVH=48u -DCONV=10240u -DPW=16640u -DROWS_=8u
verify_gdn_fused_f32_r16_SRC := verify_gdn_fused
verify_gdn_fused_f32_r16_DEFS := -DVH=48u -DCONV=10240u -DPW=16640u -DROWS_=16u
verify_gdn_fused_table16_f32_SRC := verify_gdn_fused
verify_gdn_fused_table16_f32_DEFS := -DTABLE16 -DVH=48u -DCONV=10240u -DPW=16640u -DROWS_=8u
verify_gdn_fused_table16_f32_r16_SRC := verify_gdn_fused
verify_gdn_fused_table16_f32_r16_DEFS := -DTABLE16 -DVH=48u -DCONV=10240u -DPW=16640u -DROWS_=16u
gguf_decode_fused_m8_SRC := gguf_decode_staged
gguf_decode_fused_m8_DEFS := -DFUSED -DR=8
gguf_decode_fused_m16_SRC := gguf_decode_staged
gguf_decode_fused_m16_DEFS := -DFUSED -DR=16
gguf_decode_fused_m32_SRC := gguf_decode_staged
gguf_decode_fused_m32_DEFS := -DFUSED -DR=32
gguf_decode_fused_m48_SRC := gguf_decode_staged
gguf_decode_fused_m48_DEFS := -DFUSED -DR=48
gguf_decode_fused_m64_SRC := gguf_decode_staged
gguf_decode_fused_m64_DEFS := -DFUSED -DR=64
attention_q8_commit_SRC := attention_q8_commit
attention_q8_commit_DEFS := -DHEADS=4u
attention_q8_commit_kv2_vt_SRC := attention_q8_commit
attention_q8_commit_kv2_vt_DEFS := -DHEADS=2u -DVT
draft_context_kv_commit_kv2_SRC := draft_context_kv_commit
gguf_embed_af4g32_SRC := gguf_embed
gguf_embed_af4g32_DEFS := -DGGUF_BITS=4 -DGGUF_GROUP=32
gguf_embed_af8g64_SRC := gguf_embed
gguf_embed_af8g64_DEFS := -DGGUF_BITS=8 -DGGUF_GROUP=64
gguf_embed_f32_af8g64_SRC := gguf_embed
gguf_embed_f32_af8g64_DEFS := -DGGUF_BITS=8 -DGGUF_GROUP=64 -DGGUF_F32=1
gguf_embed_q4k_SRC := gguf_embed
gguf_embed_q4k_DEFS := -DGGUF_FORMAT=1
gguf_embed_q6k_SRC := gguf_embed
gguf_embed_q6k_DEFS := -DGGUF_FORMAT=2
gguf_embed_f32_q4k_SRC := gguf_embed
gguf_embed_f32_q4k_DEFS := -DGGUF_FORMAT=1 -DGGUF_F32=1
gguf_embed_f32_q6k_SRC := gguf_embed
gguf_embed_f32_q6k_DEFS := -DGGUF_FORMAT=2 -DGGUF_F32=1
SPLASH_PARTS := $(foreach e,$(SPLASH_ENTRIES),$(ENGINE_BUILD)/prod/$(e).entry.spv)
# Every entry follows every kernel source: the whole module recompiles in
# seconds, and no edited .comp is left out of build/splash.metallib (a stale
# draft_verify_rows entry hid its fix on 2026-12-06).
$(ENGINE_BUILD)/prod/%.entry.spv: $(wildcard runtime/metal/kernels/*.comp) $(wildcard runtime/metal/kernels/glsl/*.glsl)
	@mkdir -p $(dir $@)
	glslc --target-env=vulkan1.1 -Iruntime/metal/kernels/glsl $($*_DEFS) \
		-o $(ENGINE_BUILD)/prod/$*.raw.spv runtime/metal/kernels/$(or $($*_SRC),$*).comp
	spirv-dis $(ENGINE_BUILD)/prod/$*.raw.spv | \
		sed -e 's/%main/%$*/g; s/"main"/"$*"/g' \
			-e '/OpCapability PhysicalStorageBufferAddresses/d' \
			-e 's/OpMemoryModel Logical GLSL450/OpMemoryModel PhysicalStorageBuffer64 GLSL450/' \
			-e 's/OpCapability Shader/&\n               OpCapability PhysicalStorageBufferAddresses/' | \
		spirv-as --target-env spv1.3 -o $@ -
$(LIB): $(SPLASH_PARTS)
	spirv-link --target-env vulkan1.1 $(SPLASH_PARTS) -o $@
.PHONY: smoke block moe gdn sparse blockindexer splashlib
smoke: $(SMOKE_SPV)
block: $(ENGINE_BUILD)/block.spv
moe: $(ENGINE_BUILD)/moe.spv
gdn: $(ENGINE_BUILD)/gdn.spv
sparse: $(ENGINE_BUILD)/sparse.spv
blockindexer: $(ENGINE_BUILD)/blockindexer.spv
splashlib: $(LIB)
endif
endif

# The Metal libraries the engine binary loads join its link on macOS; Linux
# has none to record.
ifeq ($(SYSTEM_NAME),Darwin)
TARGET_METALLIBS := $(LIB)
TARGET_ORDER_ONLY := $(BUILD) $(HOST_STEP_LIB)
else
TARGET_METALLIBS :=
TARGET_ORDER_ONLY := $(BUILD)
endif

$(TARGET): $(ENGINE_MAIN_OBJECT) $(ENGINE_LIBRARY) $(TARGET_METALLIBS) \
		| $(TARGET_ORDER_ONLY)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_MAIN_OBJECT) $(ENGINE_LIBRARY) \
		$(ENGINE_LINKFLAGS) -o $@

clean:
	rm -rf $(BUILD)

-include dev/Makefile

# The dev include defines the test, sanitizer and tool output sets. Check each
# set in one read-only process; a mismatched output has a real force dependency even within one
# timestamp tick. Only its successful recipe updates its .config record.
.PHONY: force-build-config
force-build-config:

# Removing a wildcard input removes its timestamp dependency too. Record the
# input names with the affected Metal outputs: header changes recompile AIRs,
# while source-set changes only relink the production metallib.
KERNEL_HEADER_NAMES_DIGEST := $(shell printf '%s\0' $(sort $(KERNEL_HEADERS)) \
	| $(SHA256) | cut -c1-16)
KERNEL_SOURCE_NAMES_DIGEST := $(shell printf '%s\0' $(sort $(PRODUCTION_KERNEL_SOURCES)) \
	| $(SHA256) | cut -c1-16)
PRODUCTION_AIR_CONFIG := $(METAL_CONFIG_DIGEST)-$(KERNEL_HEADER_NAMES_DIGEST)
PRODUCTION_LIB_CONFIG := $(PRODUCTION_AIR_CONFIG)-$(KERNEL_SOURCE_NAMES_DIGEST)
TEST_KERNEL_CONFIG := $(TEST_CONFIG_DIGEST)-$(KERNEL_HEADER_NAMES_DIGEST)
TEST_KERNEL_CONFIG_TARGETS := $(TEST_Q8_KERNEL_AIRS) $(TEST_RESIDENCY_AIR) \
	$(TEST_Q8_ATTENTION_LIB) $(TEST_GGUF_DEQUANT_AIR) $(TEST_GGUF_DEQUANT_LIB) $(TEST_GGUF_MOE_AIR) \
	$(TEST_ATTENTION_STORE_AIR)
TEST_CONFIG_TARGETS := $(filter-out $(TEST_KERNEL_CONFIG_TARGETS),$(TEST_CONFIG_TARGETS))

$(PRODUCTION_CONFIG_TARGETS): BUILD_CONFIG := $(CONFIG_DIGEST)
$(HOST_STEP_LIB): BUILD_CONFIG := $(METAL_CONFIG_DIGEST)
$(PRODUCTION_AIRS): BUILD_CONFIG := $(PRODUCTION_AIR_CONFIG)
$(LIB): BUILD_CONFIG := $(PRODUCTION_LIB_CONFIG)
$(PRODUCTION_FLAG_TOOLS): BUILD_CONFIG := $(NATIVE_CONFIG_DIGEST)
$(TEST_CONFIG_TARGETS): BUILD_CONFIG := $(TEST_CONFIG_DIGEST)
$(SANITIZER_CONFIG_TARGETS): BUILD_CONFIG := $(SANITIZER_CONFIG_DIGEST)
$(TEST_KERNEL_CONFIG_TARGETS): BUILD_CONFIG := $(TEST_KERNEL_CONFIG)
# Each output named with the configuration it was built with, all in one call
# of the tool: every make parses this, the launcher's start three times.
config-pairs = $(foreach output,$(2),$(1)=$(output))
STALE_CONFIG_TARGETS := $(shell $(BUILD_ID_PYTHON) $(BUILD_CONFIG_TOOL) stale \
	$(call config-pairs,$(CONFIG_DIGEST),$(PRODUCTION_CONFIG_TARGETS)) \
	$(call config-pairs,$(METAL_CONFIG_DIGEST),$(HOST_STEP_LIB)) \
	$(call config-pairs,$(PRODUCTION_AIR_CONFIG),$(PRODUCTION_AIRS)) \
	$(call config-pairs,$(PRODUCTION_LIB_CONFIG),$(LIB)) \
	$(call config-pairs,$(NATIVE_CONFIG_DIGEST),$(PRODUCTION_FLAG_TOOLS)) \
	$(call config-pairs,$(TEST_CONFIG_DIGEST),$(TEST_CONFIG_TARGETS)) \
	$(call config-pairs,$(SANITIZER_CONFIG_DIGEST),$(SANITIZER_CONFIG_TARGETS)) \
	$(call config-pairs,$(TEST_KERNEL_CONFIG),$(TEST_KERNEL_CONFIG_TARGETS)))
ifneq ($(strip $(STALE_CONFIG_TARGETS)),)
$(STALE_CONFIG_TARGETS): force-build-config
endif
gguf_float_bf16_f32_SRC := gguf_float
gguf_float_bf16_f32_DEFS := -DGGUF_WEIGHT=1
gguf_float_bf16_bf16_SRC := gguf_float
gguf_float_bf16_bf16_DEFS := -DGGUF_WEIGHT=1 -DOUT_BF16
gguf_float_af8g64_f32_SRC := gguf_float
gguf_float_af8g64_f32_DEFS := -DGGUF_WEIGHT=2
gguf_prefill_af8g64_a_SRC := gguf_prefill
gguf_prefill_af8g64_a_DEFS := -DAF_BITS=8 -DAF_MG=2
gguf_prefill_af4g64_a_SRC := gguf_prefill
gguf_prefill_af4g64_a_DEFS := -DAF_BITS=4 -DAF_MG=2
gguf_prefill_af8g64_r_SRC := gguf_prefill
gguf_prefill_af8g64_r_DEFS := -DAF_BITS=8 -DAF_MG=2 -DEP_R
gguf_prefill_af4g64_r_SRC := gguf_prefill
gguf_prefill_af4g64_r_DEFS := -DAF_BITS=4 -DAF_MG=2 -DEP_R
gguf_prefill_af8g64_g_SRC := gguf_prefill
gguf_prefill_af8g64_g_DEFS := -DAF_BITS=8 -DAF_MG=2 -DEP_G
gguf_prefill_af4g64_g_SRC := gguf_prefill
gguf_prefill_af4g64_g_DEFS := -DAF_BITS=4 -DAF_MG=2 -DEP_G
moe_route_select_f32_SRC := moe_route_select
moe_gather_rows_SRC := moe_gather_rows
moe_combine_SRC := moe_combine
state_quantize_SRC := state_codec
state_quantize_DEFS := -DSTATE_QUANT=1
state_dequantize_SRC := state_codec
state_dequantize_DEFS := -DSTATE_DEQUANT=1
gguf_column_a_SRC := gguf_column
gguf_column_a_f32_SRC := gguf_column
gguf_column_a_f32_DEFS := -DOUT_F32=1
gguf_column_r_SRC := gguf_column
gguf_column_r_DEFS := -DEP_R
gguf_column_l_SRC := gguf_column
gguf_column_l_DEFS := -DEP_L
gguf_column_gate_up_SRC := gguf_column
gguf_column_gate_up_DEFS := -DGATE_UP
gguf_column_fused_SRC := gguf_column_fused
norm_rms_SRC := rms_norm
norm_rms_f32_SRC := rms_norm
norm_rms_f32_DEFS := -DW_F32
norm_rms_staged_f32_SRC := norm_rms_staged
norm_rms_staged_f32_DEFS := -DW_F32
norm_rms_table16_decode_f32_SRC := norm_rms_table16_decode
norm_rms_table16_decode_f32_DEFS := -DW_F32
prefill_draft_context_store_SRC := prefill_draft_context_window
prefill_draft_context_store_DEFS := -DCTX_STORE=1
prefill_draft_context_load_SRC := prefill_draft_context_window
prefill_draft_context_load_DEFS := -DCTX_LOAD=1
prefill_gdn_prepare_vh32_SRC := prefill_gdn_prepare
prefill_gdn_scan_vh32_SRC := prefill_gdn_scan
prefill_gdn_gate_vh32_f32_SRC := prefill_gdn_gate
prefill_gdn_prepare_SRC := prefill_gdn_prepare
prefill_gdn_prepare_DEFS := -DVH=48u -DCONV=10240u -DPW=16640u
prefill_gdn_scan_SRC := prefill_gdn_scan
prefill_gdn_scan_DEFS := -DVH=48u
prefill_gdn_gate_f32_SRC := prefill_gdn_gate
prefill_gdn_gate_f32_DEFS := -DVH=48u -DCONV=10240u -DPW=16640u
verify_gdn_fold_SRC := gdn_fold
verify_gdn_fold_exact_SRC := gdn_fold
verify_gdn_fold_exact_DEFS := -DEXACT
verify_gdn_fold_vh32_SRC := gdn_fold
verify_gdn_fold_vh32_DEFS := -DVH=32u -DCONV=8192u
verify_gdn_fold_exact_vh32_SRC := gdn_fold
verify_gdn_fold_exact_vh32_DEFS := -DVH=32u -DCONV=8192u -DEXACT
verify_gdn_fold_vh64_SRC := gdn_fold
verify_gdn_fold_vh64_DEFS := -DVH=64u -DCONV=12288u
verify_gdn_fold_exact_vh64_SRC := gdn_fold
verify_gdn_fold_exact_vh64_DEFS := -DVH=64u -DCONV=12288u -DEXACT
moe_expert_gguf_m32_gate_up_SRC := moe_expert_gguf_gate_up
moe_expert_gguf_m32_down_SRC := moe_expert_gguf_down
moe_expert_gguf_m8_gate_up_SRC := moe_expert_gguf_gate_up
moe_expert_gguf_m8_down_SRC := moe_expert_gguf_down
attention_block_lists_SRC := sparse_block_lists
attention_sparse_reduce_kv2_g8_vt_SRC := sparse_reduce_g8
attention_q8_qkv_kv2_g8_vt_f32_SRC := attention_q8_qkv
attention_q8_qkv_kv2_g8_vt_f32_DEFS := -DVT
attention_q8_qkv_f32_SRC := attention_q8_qkv
attention_q8_qkv_f32_DEFS := -DQHEADS=24u -DKHEADS=4u
moe_group_routes_verified_SRC := moe_group_routes
moe_group_routes_verified_DEFS := -DVERIFIED
moe_group_routes_s0_SRC := moe_group_routes
moe_group_routes_s0_DEFS := -DSHARED=0u
moe_route_select_f32_sigmoid_biased_s0_SRC := moe_route_select_sigmoid_biased
moe_expert_gguf_m32_down_s0_SRC := moe_expert_gguf_down
moe_expert_gguf_m32_gate_up_s0_softcap4_25_SRC := moe_expert_gguf_gate_up
moe_expert_gguf_m32_gate_up_s0_softcap4_25_DEFS := -DSOFTCAP -DGATE_CAP=4.0f -DUP_CAP=25.0f
block_residual_mix_rows_f32_SRC := block_residual_mix_rows
block_residual_mix_rows_f32_DEFS := -DCURRENT_F32
block_residual_mix_norm_rows_SRC := block_residual_mix_rows
block_residual_mix_norm_rows_DEFS := -DNORM
block_residual_mix_norm_rows_f32_SRC := block_residual_mix_rows
block_residual_mix_norm_rows_f32_DEFS := -DNORM -DCURRENT_F32
short_convolution_sum_SRC := short_convolution
short_convolution_sum_DEFS := -DSUM
relative_attention_bf16_prepare_SRC := relative_attention_prepare
relative_attention_bf16_prepare_scaled_SRC := relative_attention_prepare
relative_attention_bf16_prepare_scaled_DEFS := -DSCALED
relative_attention_bf16_direct_r16_SRC := relative_attention_direct
relative_attention_bf16_direct_r16_w1023_SRC := relative_attention_direct
relative_attention_bf16_direct_r16_w1023_DEFS := -DWINDOW=1023u
message_gate_rows_bf16_SRC := message_gate_rows
message_gate_rows_f32_SRC := message_gate_rows
message_gate_rows_f32_DEFS := -DWEIGHT_F32
attention_reduce_table16_SRC := attention_reduce
attention_reduce_table16_DEFS := -DTABLE
gguf_decode_af4g64_m8_gate_up_SRC := gguf_decode_gate_up
gguf_decode_af4g64_m8_gate_up_DEFS := -DR=8 -DBITS=4 -DMG=2
gguf_decode_af4g64_m16_gate_up_SRC := gguf_decode_gate_up
gguf_decode_af4g64_m16_gate_up_DEFS := -DR=16 -DBITS=4 -DMG=2
gguf_decode_af4g64_m32_gate_up_SRC := gguf_decode_gate_up
gguf_decode_af4g64_m32_gate_up_DEFS := -DR=32 -DBITS=4 -DMG=2
gguf_decode_af8g64_m8_gate_up_SRC := gguf_decode_gate_up
gguf_decode_af8g64_m8_gate_up_DEFS := -DR=8 -DBITS=8 -DMG=2
gguf_decode_af8g64_m16_gate_up_SRC := gguf_decode_gate_up
gguf_decode_af8g64_m16_gate_up_DEFS := -DR=16 -DBITS=8 -DMG=2
gguf_decode_af8g64_m32_gate_up_SRC := gguf_decode_gate_up
gguf_decode_af8g64_m32_gate_up_DEFS := -DR=32 -DBITS=8 -DMG=2
gguf_decode_af4g64_m8_a_SRC := gguf_decode_staged
gguf_decode_af4g64_m8_a_DEFS := -DR=8 -DBITS=4 -DMG=2
gguf_decode_af4g64_m8_a_f32_SRC := gguf_decode_staged
gguf_decode_af4g64_m8_a_f32_DEFS := -DR=8 -DBITS=4 -DMG=2 -DOUT_F32
gguf_decode_af4g64_m8_r_SRC := gguf_decode_staged
gguf_decode_af4g64_m8_r_DEFS := -DR=8 -DBITS=4 -DMG=2 -DEP_R
gguf_decode_af4g64_m8_g_SRC := gguf_decode_staged
gguf_decode_af4g64_m8_g_DEFS := -DR=8 -DBITS=4 -DMG=2 -DEP_G
gguf_decode_af4g64_m16_a_SRC := gguf_decode_staged
gguf_decode_af4g64_m16_a_DEFS := -DR=16 -DBITS=4 -DMG=2
gguf_decode_af4g64_m16_a_f32_SRC := gguf_decode_staged
gguf_decode_af4g64_m16_a_f32_DEFS := -DR=16 -DBITS=4 -DMG=2 -DOUT_F32
gguf_decode_af4g64_m16_r_SRC := gguf_decode_staged
gguf_decode_af4g64_m16_r_DEFS := -DR=16 -DBITS=4 -DMG=2 -DEP_R
gguf_decode_af4g64_m16_g_SRC := gguf_decode_staged
gguf_decode_af4g64_m16_g_DEFS := -DR=16 -DBITS=4 -DMG=2 -DEP_G
gguf_decode_af4g64_m32_a_SRC := gguf_decode_staged
gguf_decode_af4g64_m32_a_DEFS := -DR=32 -DBITS=4 -DMG=2
gguf_decode_af4g64_m32_a_f32_SRC := gguf_decode_staged
gguf_decode_af4g64_m32_a_f32_DEFS := -DR=32 -DBITS=4 -DMG=2 -DOUT_F32
gguf_decode_af4g64_m32_r_SRC := gguf_decode_staged
gguf_decode_af4g64_m32_r_DEFS := -DR=32 -DBITS=4 -DMG=2 -DEP_R
gguf_decode_af4g64_m32_g_SRC := gguf_decode_staged
gguf_decode_af4g64_m32_g_DEFS := -DR=32 -DBITS=4 -DMG=2 -DEP_G
gguf_decode_af4g64_m48_a_f32_SRC := gguf_decode_staged
gguf_decode_af4g64_m48_a_f32_DEFS := -DR=48 -DBITS=4 -DMG=2 -DOUT_F32
gguf_decode_af4g64_m64_a_f32_SRC := gguf_decode_staged
gguf_decode_af4g64_m64_a_f32_DEFS := -DR=64 -DBITS=4 -DMG=2 -DOUT_F32
gguf_decode_af8g64_m8_a_SRC := gguf_decode_staged
gguf_decode_af8g64_m8_a_DEFS := -DR=8 -DBITS=8 -DMG=2
gguf_decode_af8g64_m8_a_f32_SRC := gguf_decode_staged
gguf_decode_af8g64_m8_a_f32_DEFS := -DR=8 -DBITS=8 -DMG=2 -DOUT_F32
gguf_decode_af8g64_m8_r_SRC := gguf_decode_staged
gguf_decode_af8g64_m8_r_DEFS := -DR=8 -DBITS=8 -DMG=2 -DEP_R
gguf_decode_af8g64_m8_g_SRC := gguf_decode_staged
gguf_decode_af8g64_m8_g_DEFS := -DR=8 -DBITS=8 -DMG=2 -DEP_G
gguf_decode_af8g64_m16_a_SRC := gguf_decode_staged
gguf_decode_af8g64_m16_a_DEFS := -DR=16 -DBITS=8 -DMG=2
gguf_decode_af8g64_m16_a_f32_SRC := gguf_decode_staged
gguf_decode_af8g64_m16_a_f32_DEFS := -DR=16 -DBITS=8 -DMG=2 -DOUT_F32
gguf_decode_af8g64_m16_r_SRC := gguf_decode_staged
gguf_decode_af8g64_m16_r_DEFS := -DR=16 -DBITS=8 -DMG=2 -DEP_R
gguf_decode_af8g64_m16_g_SRC := gguf_decode_staged
gguf_decode_af8g64_m16_g_DEFS := -DR=16 -DBITS=8 -DMG=2 -DEP_G
gguf_decode_af8g64_m32_a_SRC := gguf_decode_staged
gguf_decode_af8g64_m32_a_DEFS := -DR=32 -DBITS=8 -DMG=2
gguf_decode_af8g64_m32_a_f32_SRC := gguf_decode_staged
gguf_decode_af8g64_m32_a_f32_DEFS := -DR=32 -DBITS=8 -DMG=2 -DOUT_F32
gguf_decode_af8g64_m32_r_SRC := gguf_decode_staged
gguf_decode_af8g64_m32_r_DEFS := -DR=32 -DBITS=8 -DMG=2 -DEP_R
gguf_decode_af8g64_m32_g_SRC := gguf_decode_staged
gguf_decode_af8g64_m32_g_DEFS := -DR=32 -DBITS=8 -DMG=2 -DEP_G
gguf_decode_af8g64_m48_a_f32_SRC := gguf_decode_staged
gguf_decode_af8g64_m48_a_f32_DEFS := -DR=48 -DBITS=8 -DMG=2 -DOUT_F32
gguf_decode_af8g64_m64_a_f32_SRC := gguf_decode_staged
gguf_decode_af8g64_m64_a_f32_DEFS := -DR=64 -DBITS=8 -DMG=2 -DOUT_F32
gguf_decode_sg_af8g64_l1_a_f32_SRC := gguf_decode_sg
gguf_decode_sg_af8g64_l1_a_f32_DEFS := -DBITS=8 -DMG=2 -DL=1 -DOUT_F32
gguf_decode_sg_af8g64_l1_r_SRC := gguf_decode_sg
gguf_decode_sg_af8g64_l1_r_DEFS := -DBITS=8 -DMG=2 -DL=1 -DRESID
gguf_decode_sg_af8g64_l1_g_SRC := gguf_decode_sg
gguf_decode_sg_af8g64_l1_g_DEFS := -DBITS=8 -DMG=2 -DL=1 -DGATE
gguf_decode_sg_af8g64_l2_a_f32_SRC := gguf_decode_sg
gguf_decode_sg_af8g64_l2_a_f32_DEFS := -DBITS=8 -DMG=2 -DL=2 -DOUT_F32
gguf_decode_sg_af8g64_l2_r_SRC := gguf_decode_sg
gguf_decode_sg_af8g64_l2_r_DEFS := -DBITS=8 -DMG=2 -DL=2 -DRESID
gguf_decode_sg_af8g64_l2_g_SRC := gguf_decode_sg
gguf_decode_sg_af8g64_l2_g_DEFS := -DBITS=8 -DMG=2 -DL=2 -DGATE
gguf_decode_sg_af8g64_l3_a_f32_SRC := gguf_decode_sg
gguf_decode_sg_af8g64_l3_a_f32_DEFS := -DBITS=8 -DMG=2 -DL=3 -DOUT_F32
gguf_decode_sg_af8g64_l3_r_SRC := gguf_decode_sg
gguf_decode_sg_af8g64_l3_r_DEFS := -DBITS=8 -DMG=2 -DL=3 -DRESID
gguf_decode_sg_af8g64_l3_g_SRC := gguf_decode_sg
gguf_decode_sg_af8g64_l3_g_DEFS := -DBITS=8 -DMG=2 -DL=3 -DGATE
gguf_decode_sg_af8g64_l4_a_f32_SRC := gguf_decode_sg
gguf_decode_sg_af8g64_l4_a_f32_DEFS := -DBITS=8 -DMG=2 -DL=4 -DOUT_F32
gguf_decode_sg_af8g64_l4_r_SRC := gguf_decode_sg
gguf_decode_sg_af8g64_l4_r_DEFS := -DBITS=8 -DMG=2 -DL=4 -DRESID
gguf_decode_sg_af8g64_l4_g_SRC := gguf_decode_sg
gguf_decode_sg_af8g64_l4_g_DEFS := -DBITS=8 -DMG=2 -DL=4 -DGATE
gguf_decode_sg_af4g64_l1_a_f32_SRC := gguf_decode_sg
gguf_decode_sg_af4g64_l1_a_f32_DEFS := -DBITS=4 -DMG=2 -DL=1 -DOUT_F32
gguf_decode_sg_af4g64_l1_r_SRC := gguf_decode_sg
gguf_decode_sg_af4g64_l1_r_DEFS := -DBITS=4 -DMG=2 -DL=1 -DRESID
gguf_decode_sg_af4g64_l2_a_f32_SRC := gguf_decode_sg
gguf_decode_sg_af4g64_l2_a_f32_DEFS := -DBITS=4 -DMG=2 -DL=2 -DOUT_F32
gguf_decode_sg_af4g64_l2_r_SRC := gguf_decode_sg
gguf_decode_sg_af4g64_l2_r_DEFS := -DBITS=4 -DMG=2 -DL=2 -DRESID
gguf_decode_sg_af4g64_l3_a_f32_SRC := gguf_decode_sg
gguf_decode_sg_af4g64_l3_a_f32_DEFS := -DBITS=4 -DMG=2 -DL=3 -DOUT_F32
gguf_decode_sg_af4g64_l3_r_SRC := gguf_decode_sg
gguf_decode_sg_af4g64_l3_r_DEFS := -DBITS=4 -DMG=2 -DL=3 -DRESID
gguf_decode_sg_af4g64_l4_a_f32_SRC := gguf_decode_sg
gguf_decode_sg_af4g64_l4_a_f32_DEFS := -DBITS=4 -DMG=2 -DL=4 -DOUT_F32
gguf_decode_sg_af4g64_l4_r_SRC := gguf_decode_sg
gguf_decode_sg_af4g64_l4_r_DEFS := -DBITS=4 -DMG=2 -DL=4 -DRESID
gguf_decode_sg_af6g64_l1_a_SRC := gguf_decode_sg
gguf_decode_sg_af6g64_l1_a_DEFS := -DBITS=6 -DMG=2 -DL=1
gguf_decode_sg_af6g64_l1_r_SRC := gguf_decode_sg
gguf_decode_sg_af6g64_l1_r_DEFS := -DBITS=6 -DMG=2 -DL=1 -DRESID
gguf_decode_sg_af6g64_l1_g_SRC := gguf_decode_sg
gguf_decode_sg_af6g64_l1_g_DEFS := -DBITS=6 -DMG=2 -DL=1 -DGATE
gguf_decode_sg_af6g64_l2_a_SRC := gguf_decode_sg
gguf_decode_sg_af6g64_l2_a_DEFS := -DBITS=6 -DMG=2 -DL=2
gguf_decode_sg_af6g64_l2_r_SRC := gguf_decode_sg
gguf_decode_sg_af6g64_l2_r_DEFS := -DBITS=6 -DMG=2 -DL=2 -DRESID
gguf_decode_sg_af6g64_l2_g_SRC := gguf_decode_sg
gguf_decode_sg_af6g64_l2_g_DEFS := -DBITS=6 -DMG=2 -DL=2 -DGATE
gguf_decode_sg_af6g64_l3_a_SRC := gguf_decode_sg
gguf_decode_sg_af6g64_l3_a_DEFS := -DBITS=6 -DMG=2 -DL=3
gguf_decode_sg_af6g64_l3_r_SRC := gguf_decode_sg
gguf_decode_sg_af6g64_l3_r_DEFS := -DBITS=6 -DMG=2 -DL=3 -DRESID
gguf_decode_sg_af6g64_l3_g_SRC := gguf_decode_sg
gguf_decode_sg_af6g64_l3_g_DEFS := -DBITS=6 -DMG=2 -DL=3 -DGATE
gguf_decode_sg_af6g64_l4_a_SRC := gguf_decode_sg
gguf_decode_sg_af6g64_l4_a_DEFS := -DBITS=6 -DMG=2 -DL=4
gguf_decode_sg_af6g64_l4_r_SRC := gguf_decode_sg
gguf_decode_sg_af6g64_l4_r_DEFS := -DBITS=6 -DMG=2 -DL=4 -DRESID
gguf_decode_sg_af6g64_l4_g_SRC := gguf_decode_sg
gguf_decode_sg_af6g64_l4_g_DEFS := -DBITS=6 -DMG=2 -DL=4 -DGATE
