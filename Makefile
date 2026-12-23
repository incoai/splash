XCRUN := xcrun
CXX := $(XCRUN) -sdk macosx clang++
METAL := $(XCRUN) -sdk macosx metal
METALLIB := $(XCRUN) -sdk macosx metallib
AR := $(XCRUN) -sdk macosx ar
SYSTEM_NAME := $(shell uname -s)
SYSTEM_ARCH := $(shell uname -m)
VENV := .venv
PYTHON = $(VENV)/bin/python
# Holds the hash of the requirements the environment was last installed from.
VENV_STAMP = $(VENV)/.requirements-installed
# Held while the environment is set up. lockf waits for it without a word, so
# each wait for it is announced first.
INSTALL_LOCK = $(VENV).install.lock
ANNOUNCE_INSTALL_WAIT = /usr/bin/lockf -s -k -t 0 "$(INSTALL_LOCK)" true \
	|| echo "Another setup of $(VENV) is running; waiting..."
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
# runtime/metal/kernels/{prefill,decode,shared}, those of image and video
# generation under kernels/diffusion; every .metal file there is
# compiled into the metallib. Templates both phases instantiate live in
# kernels/common/, the diffusion kernels' own beside them, and the
# host/shader contract in runtime/metal/abi/;
# kernels/host_step.metal builds into a library of its own (HOST_STEP_LIB).
PRODUCTION_KERNEL_SOURCES := $(sort $(wildcard \
	runtime/metal/kernels/prefill/*.metal \
	runtime/metal/kernels/decode/*.metal \
	runtime/metal/kernels/shared/*.metal \
	runtime/metal/kernels/diffusion/*.metal))
PRODUCTION_KERNEL_NAMES := \
	$(patsubst runtime/metal/kernels/%.metal,%,$(PRODUCTION_KERNEL_SOURCES))
PRODUCTION_AIRS := $(addprefix $(METAL_BUILD)/, \
	$(addsuffix .air,$(PRODUCTION_KERNEL_NAMES)))
KERNEL_HEADERS := $(sort $(wildcard runtime/metal/abi/*.h \
	runtime/metal/kernels/common/*.h))
DIFFUSION_KERNEL_HEADERS := $(sort $(wildcard runtime/metal/kernels/diffusion/*.h))
# macOS 26.4 is the tested floor: the engine refuses older systems at
# startup, and every binary and metallib records it. The MPP kernels need
# macOS 26.2 or newer, and MPP chooses its code path by this target.
MACOS_MIN_VERSION := 26.4
MACOS_TARGET_FLAG := -mmacosx-version-min=$(MACOS_MIN_VERSION)
PROD_METALFLAGS := -std=metal4.0 -O3 -Wall -Wextra -Werror -Iruntime \
	$(MACOS_TARGET_FLAG)
ENGINE_CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Werror -Iruntime \
	$(MACOS_TARGET_FLAG)
ENGINE_OBJCXXFLAGS := $(ENGINE_CXXFLAGS) -fobjc-arc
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
	@test "$(SYSTEM_NAME)" = Darwin && test "$(SYSTEM_ARCH)" = arm64 || { \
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

install-environment:
	@$(ANNOUNCE_INSTALL_WAIT)
	@/usr/bin/lockf -k "$(INSTALL_LOCK)" $(MAKE) --no-print-directory \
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
	hash=$$(shasum -a 256 "$(2)" | awk '{print $$1}'); \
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

$(filter $(METAL_BUILD)/diffusion/%,$(PRODUCTION_AIRS)): $(DIFFUSION_KERNEL_HEADERS)

$(LIB): $(PRODUCTION_AIRS)
	$(RUN_CONFIGURED) $(METALLIB) $(BUILD_INPUTS) -o $@

$(HOST_STEP_LIB): $(HOST_STEP_SOURCE) | $(BUILD)
	$(RUN_CONFIGURED) $(METAL) $(PROD_METALFLAGS) $< -o $@ || { rm -f $@; \
		echo "warning: Metal did not build $@; awake host steps will run as plain ones" >&2; }

ENGINE_BUILD := $(BUILD)/engine
ENGINE_LIBRARY := $(ENGINE_BUILD)/libsplash.a
ENGINE_LINKFLAGS := -framework Foundation -framework Metal -framework IOKit \
	-framework IOSurface -framework AVFoundation -framework AudioToolbox -framework CoreMedia \
	-framework CoreVideo -framework VideoToolbox -framework Accelerate \
	-framework CoreGraphics -framework ImageIO
ENGINE_DEPFLAGS := -MMD -MP
# Configuration belongs to each successful output, not to a shared timestamp:
# macOS make can treat a new stamp and an old binary in the same second as equal.
BUILD_CONFIG_TOOL := dev/tools/build_config.py
# Production outputs record only the production rules and their own tools'
# flags: a test rule in dev/native.mk or a C++ flag does not rebuild the
# kernels, nor a Metal flag the engine objects.
BUILD_RULES_DIGEST := $(shell shasum -a 256 Makefile $(BUILD_CONFIG_TOOL) \
	| shasum -a 256 | cut -c1-16)
shell-quote = '$(subst ','"'"',$(1))'
CONFIG_DIGEST := $(shell printf '%s\0' $(BUILD_RULES_DIGEST) \
	$(call shell-quote,$(CXX)) $(call shell-quote,$(ENGINE_CXXFLAGS)) \
	$(call shell-quote,$(ENGINE_OBJCXXFLAGS)) $(call shell-quote,$(ENGINE_DEPFLAGS)) \
	$(call shell-quote,$(ENGINE_LINKFLAGS)) $(call shell-quote,$(AR)) \
	| shasum -a 256 | cut -c1-16)
METAL_CONFIG_DIGEST := $(shell printf '%s\0' $(BUILD_RULES_DIGEST) \
	$(call shell-quote,$(METAL)) $(call shell-quote,$(PROD_METALFLAGS)) \
	$(call shell-quote,$(METALLIB)) | shasum -a 256 | cut -c1-16)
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
	runtime/ops/MuseGlimmerVision.cpp \
	runtime/ops/Linear.cpp \
	runtime/ops/LinearGguf.cpp \
	runtime/ops/Trellis.cpp \
	runtime/ops/Lora.cpp \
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
	runtime/diffusion/Adapter.cpp \
	runtime/diffusion/AffineMap.cpp \
	runtime/diffusion/AneBlock.cpp \
	runtime/diffusion/AneProgram.cpp \
	runtime/diffusion/AneShare.cpp \
	runtime/diffusion/Attention.cpp \
	runtime/diffusion/AudioConvolution.cpp \
	runtime/diffusion/AudioDecoder.cpp \
	runtime/diffusion/AudioEncoder.cpp \
	runtime/diffusion/Autoencoder.cpp \
	runtime/diffusion/Block.cpp \
	runtime/diffusion/BlockStack.cpp \
	runtime/diffusion/Checkpoint.cpp \
	runtime/diffusion/ControlNet.cpp \
	runtime/diffusion/Convolution.cpp \
	runtime/diffusion/Denoiser.cpp \
	runtime/diffusion/FluxCodec.cpp \
	runtime/diffusion/Generator.cpp \
	runtime/diffusion/IdeogramDenoiser.cpp \
	runtime/diffusion/IdeogramSequence.cpp \
	runtime/diffusion/ImageAttention.cpp \
	runtime/diffusion/Latent.cpp \
	runtime/diffusion/LevelModulation.cpp \
	runtime/diffusion/MiniMaxDenoiser.cpp \
	runtime/diffusion/MiniMaxSequence.cpp \
	runtime/diffusion/Noise.cpp \
	runtime/diffusion/Operators.cpp \
	runtime/diffusion/PixelDecoder.cpp \
	runtime/diffusion/PixelEncoder.cpp \
	runtime/diffusion/PixelTransformer.cpp \
	runtime/diffusion/Preview.cpp \
	runtime/diffusion/QwenImageDenoiser.cpp \
	runtime/diffusion/QwenImageSequence.cpp \
	runtime/diffusion/RgbaCodec.cpp \
	runtime/diffusion/Rotary.cpp \
	runtime/diffusion/Sampling.cpp \
	runtime/diffusion/Snapback.cpp \
	runtime/diffusion/SparseAttention.cpp \
	runtime/diffusion/StoredWeights.cpp \
	runtime/diffusion/TextEncoder.cpp \
	runtime/diffusion/TextRefiner.cpp \
	runtime/diffusion/TiledDecoder.cpp \
	runtime/diffusion/TiledEncoder.cpp \
	runtime/diffusion/Tiling.cpp \
	runtime/diffusion/WindowedDecoder.cpp \
	runtime/diffusion/ZImageDenoiser.cpp \
	runtime/diffusion/ZImageSequence.cpp \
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
	runtime/model/OqhImage.cpp \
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
	runtime/model/MuseGlimmer.cpp \
	runtime/model/MuseGlimmerGguf.cpp \
	runtime/model/MuseGlimmerSafetensors.cpp \
	runtime/model/MuseGlimmerTarget.cpp \
	runtime/model/InklingVision.cpp \
	runtime/model/MuseGlimmerVision.cpp \
	runtime/model/QwenVision.cpp \
	runtime/model/VisionPreparation.cpp \
	runtime/model/VisionLoader.cpp \
	runtime/model/QwenTarget.cpp \
	runtime/model/QwenTargetLoader.cpp \
	runtime/model/DFlashDraft.cpp \
	runtime/model/ModelFactory.cpp \
	runtime/model/LoraAdapter.cpp \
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
	runtime/engine/Bootstrap.mm \
	runtime/diffusion/AttentionChoice.mm \
	runtime/diffusion/Command.mm \
	runtime/diffusion/Json.mm \
	runtime/diffusion/MediaWriter.mm \
	runtime/diffusion/Steps.mm \
	runtime/diffusion/StepsDenoiser.mm \
	runtime/diffusion/StepsPipe.mm \
	runtime/MediaReader.mm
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
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_METAL_RUNTIME_OBJECT): runtime/metal/MetalBackend.mm
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_INSTRUMENTED_METAL_OBJECT): runtime/metal/MetalBackend.mm
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) \
		-DSPLASH_BACKEND_INSTRUMENTATION=1 -c $< -o $@

$(ENGINE_INSTRUMENTED_ANE_OBJECT): runtime/ane/Program.mm
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) \
		-DSPLASH_ANE_INSTRUMENTATION=1 -c $< -o $@

$(ENGINE_INSTRUMENTED_RUNTIME_OBJECT): runtime/model/Runtime.cpp
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) \
		-DSPLASH_RUNTIME_INSTRUMENTATION=1 -c $< -o $@

$(ENGINE_MAIN_OBJECT): runtime/main.mm $(BUILD_ID_HEADER)
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) \
		-include $(BUILD_ID_HEADER) -c $< -o $@

$(ENGINE_LIBRARY): $(ENGINE_OBJECTS)
	@mkdir -p $(dir $@)
	$(RM) $@
	$(RUN_CONFIGURED) $(AR) rcs $@ $(BUILD_INPUTS)

$(TARGET): $(ENGINE_MAIN_OBJECT) $(ENGINE_LIBRARY) $(LIB) \
		| $(BUILD) $(HOST_STEP_LIB)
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
KERNEL_HEADER_NAMES_DIGEST := $(shell printf '%s\0' $(sort $(KERNEL_HEADERS) $(DIFFUSION_KERNEL_HEADERS)) \
	| shasum -a 256 | cut -c1-16)
KERNEL_SOURCE_NAMES_DIGEST := $(shell printf '%s\0' $(sort $(PRODUCTION_KERNEL_SOURCES)) \
	| shasum -a 256 | cut -c1-16)
PRODUCTION_AIR_CONFIG := $(METAL_CONFIG_DIGEST)-$(KERNEL_HEADER_NAMES_DIGEST)
PRODUCTION_LIB_CONFIG := $(PRODUCTION_AIR_CONFIG)-$(KERNEL_SOURCE_NAMES_DIGEST)
TEST_KERNEL_CONFIG := $(TEST_CONFIG_DIGEST)-$(KERNEL_HEADER_NAMES_DIGEST)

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
