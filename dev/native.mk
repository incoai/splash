ENGINE_TEST_BUILD := $(BUILD)/engine-tests
ENGINE_TEST_CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -Werror -Iruntime -Idev \
	$(MACOS_TARGET_FLAG)
# Production flags less -O3, so Metal optimizes at its default -O2. With
# metal 32023 the kernels built with them get the same AIR as at -O3, but
# three production kernels do not (shared/gguf_linear, moe_gguf,
# normalization): a test that recompiles those needs PROD_METALFLAGS.
TEST_METALFLAGS := $(filter-out -O3,$(PROD_METALFLAGS))
# Outputs of this file's rules record its digest and the production C++
# configuration; those built with the production C++ flags record no more
# (PRODUCTION_FLAG_TOOLS).
NATIVE_CONFIG_DIGEST := $(shell printf '%s\0' $(CONFIG_DIGEST) \
	"$$(shasum -a 256 dev/native.mk)" | shasum -a 256 | cut -c1-16)
# Test kernels build with METAL and METALLIB, and six with PROD_METALFLAGS
# (above), so the production Metal configuration is part of theirs.
TEST_CONFIG_DIGEST := $(shell printf '%s\0' $(NATIVE_CONFIG_DIGEST) \
	$(METAL_CONFIG_DIGEST) $(call shell-quote,$(ENGINE_TEST_CXXFLAGS)) \
	$(call shell-quote,$(TEST_METALFLAGS)) | shasum -a 256 | cut -c1-16)
ENGINE_SANITIZER_BUILD := $(BUILD)/sanitizers
ENGINE_SANITIZER_CXXFLAGS := -std=c++20 -O1 -g -fno-omit-frame-pointer \
	-Wall -Wextra -Werror -Iruntime -Idev $(MACOS_TARGET_FLAG)
SANITIZER_CONFIG_DIGEST := $(shell printf '%s\0' $(NATIVE_CONFIG_DIGEST) \
	$(call shell-quote,$(ENGINE_SANITIZER_CXXFLAGS)) \
	| shasum -a 256 | cut -c1-16)
# Control-plane tests compile the runtime sources they check: their sanitizer
# builds cannot use the unsanitized engine library, and none links a framework.
CACHE_SOURCES := \
	runtime/engine/KvPool.cpp \
	runtime/engine/KvCache.cpp \
	runtime/engine/StateCache.cpp \
	runtime/engine/Cache.cpp \
	runtime/engine/WriteBehind.cpp
BACKEND_CONTROL_SOURCES := \
	runtime/engine/Scheduler.cpp \
	runtime/model/DraftContextPlan.cpp \
	$(CACHE_SOURCES) \
	runtime/engine/Engine.cpp \
	runtime/engine/EngineMemory.cpp \
	runtime/engine/PassCommand.cpp \
	runtime/engine/WeightResidency.cpp
NATIVE_RUNTIME_SOURCES := $(BACKEND_CONTROL_SOURCES) \
	runtime/engine/Protocol.cpp \
	runtime/engine/NativeRuntime.cpp
TEST_SLOT_FILE_ASAN := $(ENGINE_SANITIZER_BUILD)/slot-file-asan-ubsan
TEST_SLOT_FILE_TSAN := $(ENGINE_SANITIZER_BUILD)/slot-file-tsan
TEST_KV_SLOT_FORMAT_ASAN := $(ENGINE_SANITIZER_BUILD)/kv-slot-format-asan-ubsan
TEST_MOE_FORMATS_ASAN := $(ENGINE_SANITIZER_BUILD)/moe-formats-asan-ubsan
TEST_KV_PAGE_TIER_HOST_ASAN := $(ENGINE_SANITIZER_BUILD)/kv-page-tier-host-asan-ubsan
TEST_KV_PAGE_TIER_HOST_TSAN := $(ENGINE_SANITIZER_BUILD)/kv-page-tier-host-tsan
TEST_DISK_SPACE_ASAN := $(ENGINE_SANITIZER_BUILD)/disk-space-asan-ubsan
TEST_DISK_SPACE_TSAN := $(ENGINE_SANITIZER_BUILD)/disk-space-tsan
TEST_CACHE_DIRECTORY_ASAN := $(ENGINE_SANITIZER_BUILD)/cache-directory-asan-ubsan
TEST_CACHE_DIRECTORY_TSAN := $(ENGINE_SANITIZER_BUILD)/cache-directory-tsan
TEST_PERSISTENT_CACHE_ASAN := $(ENGINE_SANITIZER_BUILD)/persistent-cache-asan-ubsan
TEST_PERSISTENT_CACHE_TSAN := $(ENGINE_SANITIZER_BUILD)/persistent-cache-tsan
TEST_ENGINE_CACHE_ASAN := $(ENGINE_SANITIZER_BUILD)/engine-cache-asan-ubsan
TEST_ENGINE_CACHE_TSAN := $(ENGINE_SANITIZER_BUILD)/engine-cache-tsan
TEST_CACHE_PROPERTY_ASAN := $(ENGINE_SANITIZER_BUILD)/cache-property-asan-ubsan
TEST_CACHE_PROPERTY_TSAN := $(ENGINE_SANITIZER_BUILD)/cache-property-tsan
TEST_PROTOCOL_ASAN := $(ENGINE_SANITIZER_BUILD)/protocol-asan-ubsan
TEST_PROTOCOL_TSAN := $(ENGINE_SANITIZER_BUILD)/protocol-tsan
TEST_ENGINE_ASAN := $(ENGINE_SANITIZER_BUILD)/engine-asan-ubsan
TEST_ENGINE_TSAN := $(ENGINE_SANITIZER_BUILD)/engine-tsan
TEST_RAGGED_SCHEDULER_ASAN := $(ENGINE_SANITIZER_BUILD)/ragged-scheduler-asan-ubsan
TEST_RAGGED_SCHEDULER_TSAN := $(ENGINE_SANITIZER_BUILD)/ragged-scheduler-tsan
TEST_MODEL_BOUNDARY_ASAN := $(ENGINE_SANITIZER_BUILD)/model-boundary-asan-ubsan
TEST_MODEL_BOUNDARY_TSAN := $(ENGINE_SANITIZER_BUILD)/model-boundary-tsan
TEST_FAKE_MEMORY_ASAN := $(ENGINE_SANITIZER_BUILD)/fake-memory-asan-ubsan
TEST_FAKE_MEMORY_TSAN := $(ENGINE_SANITIZER_BUILD)/fake-memory-tsan
TEST_TIMING_PROFILE_ASAN := $(ENGINE_SANITIZER_BUILD)/timing-profile-asan-ubsan
TEST_TIMING_PROFILE_TSAN := $(ENGINE_SANITIZER_BUILD)/timing-profile-tsan
TEST_FD_TRANSPORT_ASAN := $(ENGINE_SANITIZER_BUILD)/native-fd-asan-ubsan
TEST_FD_TRANSPORT_TSAN := $(ENGINE_SANITIZER_BUILD)/native-fd-tsan
TEST_NATIVE_LOOP_ASAN := $(ENGINE_SANITIZER_BUILD)/native-engine-loop-asan-ubsan
TEST_NATIVE_LOOP_TSAN := $(ENGINE_SANITIZER_BUILD)/native-engine-loop-tsan
TEST_ENGINE_SIM_ASAN := $(ENGINE_SANITIZER_BUILD)/engine-sim-asan-ubsan
TEST_ENGINE_SIM_TSAN := $(ENGINE_SANITIZER_BUILD)/engine-sim-tsan
TEST_ANE_FFN_CALIBRATION_ASAN := $(ENGINE_SANITIZER_BUILD)/ane-ffn-calibration-asan-ubsan
TEST_ANE_FFN_CALIBRATION_TSAN := $(ENGINE_SANITIZER_BUILD)/ane-ffn-calibration-tsan
TEST_ANE_FFN_BREAKER_ASAN := $(ENGINE_SANITIZER_BUILD)/ane-ffn-breaker-asan-ubsan
TEST_SPARSE_ROW_STORE_ASAN := $(ENGINE_SANITIZER_BUILD)/sparse-row-store-asan-ubsan
TEST_SPARSE_ROW_STORE_TSAN := $(ENGINE_SANITIZER_BUILD)/sparse-row-store-tsan
TEST_SSD_READERS_ASAN := $(ENGINE_SANITIZER_BUILD)/ssd-readers-asan-ubsan
TEST_SSD_READERS_TSAN := $(ENGINE_SANITIZER_BUILD)/ssd-readers-tsan
TEST_ELASTIC_KV_ASAN := $(ENGINE_SANITIZER_BUILD)/elastic-kv-pool-asan-ubsan
TEST_ELASTIC_KV_TSAN := $(ENGINE_SANITIZER_BUILD)/elastic-kv-pool-tsan
TEST_SLOT_RECYCLER_ASAN := $(ENGINE_SANITIZER_BUILD)/slot-recycler-asan-ubsan
TEST_SLOT_RECYCLER_TSAN := $(ENGINE_SANITIZER_BUILD)/slot-recycler-tsan
# The memory plan, its audit and /status: arithmetic and JSON on one thread.
TEST_MEMORY_PLAN_ASAN := $(ENGINE_SANITIZER_BUILD)/engine-memory-plan-asan-ubsan
TEST_MEMORY_AUDIT_ASAN := $(ENGINE_SANITIZER_BUILD)/memory-audit-asan-ubsan
TEST_STATUS_ASAN := $(ENGINE_SANITIZER_BUILD)/runtime-status-asan-ubsan
TEST_JSON_WRITER_ASAN := $(ENGINE_SANITIZER_BUILD)/json-writer-asan-ubsan
TEST_MEMORY_LEDGER_ASAN := $(ENGINE_SANITIZER_BUILD)/memory-ledger-asan-ubsan
TEST_MEMORY_TEST := $(ENGINE_TEST_BUILD)/engine-memory-plan
TEST_VISION_PREPARATION := $(ENGINE_TEST_BUILD)/vision-preparation
TEST_DRAFT_PREPARATION := $(ENGINE_TEST_BUILD)/draft-preparation
TEST_SAFETENSORS_CHECKPOINT := $(ENGINE_TEST_BUILD)/safetensors-checkpoint
TEST_MODEL_CONFIGURATION := $(ENGINE_TEST_BUILD)/model-configuration
TEST_FAMILY_VALUES := $(ENGINE_TEST_BUILD)/family-values
TEST_WEIGHT_SOURCE := $(ENGINE_TEST_BUILD)/weight-source
TEST_LEGACY_WEIGHT_CACHE := $(ENGINE_TEST_BUILD)/legacy-weight-cache
TEST_GGUF_FILE := $(ENGINE_TEST_BUILD)/gguf-file
TEST_GGUF_PROJECTION := $(ENGINE_TEST_BUILD)/gguf-projection
TEST_TRELLIS := $(ENGINE_TEST_BUILD)/trellis
TEST_TRELLIS_LINEAR := $(ENGINE_TEST_BUILD)/trellis-linear
TEST_TRELLIS_MOE := $(ENGINE_TEST_BUILD)/trellis-moe
TEST_LORA_PROJECTION := $(ENGINE_TEST_BUILD)/lora-projection
TEST_LORA_PEFT := $(ENGINE_TEST_BUILD)/lora-peft
TEST_ANE_FFN := $(ENGINE_TEST_BUILD)/ane-ffn
TEST_ANE_ATTENTION := $(ENGINE_TEST_BUILD)/ane-attention
TEST_ANE_FFN_CALIBRATION := $(ENGINE_TEST_BUILD)/ane-ffn-calibration
TEST_ANE_FFN_BREAKER := $(ENGINE_TEST_BUILD)/ane-ffn-breaker
TEST_ANE_FFN_STARTUP := $(ENGINE_TEST_BUILD)/ane-ffn-startup
TEST_ANE_PROGRAM_FAULTS := $(ENGINE_TEST_BUILD)/ane-program-faults
TEST_GGUF_DEQUANT := $(ENGINE_TEST_BUILD)/gguf-dequant
TEST_GGUF_ROTATION := $(ENGINE_TEST_BUILD)/gguf-rotation
TEST_GGUF_MOE := $(ENGINE_TEST_BUILD)/gguf-moe
TEST_GGUF_MOE_E512 := $(ENGINE_TEST_BUILD)/gguf-moe-e512
TEST_GGUF_MOE_SIGMOID := $(ENGINE_TEST_BUILD)/gguf-moe-sigmoid
TEST_GGUF_MOE_BIASED := $(ENGINE_TEST_BUILD)/gguf-moe-biased
TEST_GGUF_MOE_GEMMA := $(ENGINE_TEST_BUILD)/gguf-moe-gemma
TEST_GGUF_MOE_GEMMA_N4_MASS := $(ENGINE_TEST_BUILD)/gguf-moe-gemma-n4-mass
TEST_GGUF_MOE_GEMMA_N16_MASS := $(ENGINE_TEST_BUILD)/gguf-moe-gemma-n16-mass
TEST_EXPERT_STORE := $(ENGINE_TEST_BUILD)/expert-store
TEST_KV_BLOCK_CACHE := $(ENGINE_TEST_BUILD)/kv-block-cache
TEST_KV_HISTORY_STREAM := $(ENGINE_TEST_BUILD)/kv-history-stream
TEST_QWEN4_KERNELS := $(ENGINE_TEST_BUILD)/qwen4-kernels
TEST_INKLING2_TARGET := $(ENGINE_TEST_BUILD)/inkling2-target
TEST_MUSE_GLIMMER_TARGET := $(ENGINE_TEST_BUILD)/muse-glimmer-target
TEST_CONVOLUTION_MIX_KERNELS := $(ENGINE_TEST_BUILD)/convolution-mix-kernels
TEST_GGUF_REFERENCE := $(ENGINE_TEST_BUILD)/gguf-reference
TEST_GGUF_PLANNER := $(ENGINE_TEST_BUILD)/gguf-planner
# Gemma 4's layout and GGUF plan (model/Gemma4.hpp); given the QAT Q4_0 GGUF, its header too.
TEST_GEMMA4_LOADER := $(ENGINE_TEST_BUILD)/gemma4-loader
TEST_GEMMA4_ATTENTION := $(ENGINE_TEST_BUILD)/gemma4-attention
# Gemma 4's FFN block and sandwich norms (ops/Gemma4Ffn.hpp, its MoE routing): the op plan's math
# against llama.cpp's op order on the CPU; given the metallib, the kernels it names.
TEST_GEMMA4_FFN := $(ENGINE_TEST_BUILD)/gemma4-ffn
# Its kernels on the GPU against the CPU mirrors (Gemma4FfnReference.hpp).
TEST_GEMMA4_FFN_METAL := $(ENGINE_TEST_BUILD)/gemma4-ffn-metal
# A draftless Gemma 4's decode cycles on a small seeded checkpoint: the same tokens whatever rows they take.
TEST_GEMMA4_DECODE := $(ENGINE_TEST_BUILD)/gemma4-decode
TEST_GGUF_PREPARATION := $(ENGINE_TEST_BUILD)/gguf-preparation
TEST_GGUF_DEQUANT_AIR := $(ENGINE_TEST_BUILD)/gguf-dequant.air
TEST_GGUF_DEQUANT_LIB := $(ENGINE_TEST_BUILD)/gguf-dequant.metallib
TEST_GGUF_MOE_AIR := $(ENGINE_TEST_BUILD)/gguf-moe.air
# Every hash the weight tests compare against, and how to update them.
WEIGHT_GOLDENS := dev/tests/fixtures/weight-goldens/goldens.json
MLX_QUANTIZATION_FIXTURE := dev/tests/fixtures/mlx-quantization/fixture.json
# An MLX config.json and a DFlash2 draft config built like each family's.
MODEL_CONFIGS := dev/tests/fixtures/model-configs
TEST_KV_PAGE_CACHE_TEST := $(ENGINE_TEST_BUILD)/kv-page-cache
TEST_ENGINE_CACHE_TEST := $(ENGINE_TEST_BUILD)/engine-cache
TEST_CACHE_PROPERTY := $(ENGINE_TEST_BUILD)/cache-property
TEST_DRAFT_CONTEXT_PLAN_TEST := $(ENGINE_TEST_BUILD)/draft-context-plan
TEST_RAGGED_SCHEDULER_TEST := $(ENGINE_TEST_BUILD)/ragged-scheduler
TEST_MODEL_BOUNDARY_TEST := $(ENGINE_TEST_BUILD)/model-boundary
TEST_WEIGHT_RESIDENCY := $(ENGINE_TEST_BUILD)/weight-residency
TEST_FAKE_MEMORY := $(ENGINE_TEST_BUILD)/fake-memory
TEST_TIMING_PROFILE := $(ENGINE_TEST_BUILD)/timing-profile
TEST_ENGINE_TEST := $(ENGINE_TEST_BUILD)/engine
TEST_ELASTIC_KV_TEST := $(ENGINE_TEST_BUILD)/elastic-kv-pool
TEST_PROTOCOL_TEST := $(ENGINE_TEST_BUILD)/protocol
TEST_NATIVE_LOOP_TEST := $(ENGINE_TEST_BUILD)/native-engine-loop
TEST_ENGINE_SIM := $(ENGINE_TEST_BUILD)/engine-sim
TEST_PRESSURE_SERVING := $(ENGINE_TEST_BUILD)/pressure-serving
TEST_FD_TRANSPORT_TEST := $(ENGINE_TEST_BUILD)/native-fd-transport
TEST_BOOTSTRAP_TEST := $(ENGINE_TEST_BUILD)/runtime-bootstrap
TEST_NATIVE_ARGUMENTS_TEST := $(ENGINE_TEST_BUILD)/native-arguments
TEST_RESOURCES_TEST := $(ENGINE_TEST_BUILD)/runtime-resources
TEST_KV_PAGE_TIER_TEST := $(ENGINE_TEST_BUILD)/kv-page-tier
TEST_METRICS_TEST := $(ENGINE_TEST_BUILD)/runtime-metrics
TEST_MODEL_LOADING_TEST := $(ENGINE_TEST_BUILD)/model-loading
TEST_MEMORY_AUDIT_TEST := $(ENGINE_TEST_BUILD)/memory-audit
TEST_MEMORY_GOVERNOR_TEST := $(ENGINE_TEST_BUILD)/memory-governor
TEST_MEMORY_LEDGER := $(ENGINE_TEST_BUILD)/memory-ledger
TEST_QWEN_STATE_TEST := $(ENGINE_TEST_BUILD)/qwen-state-storage
TEST_STATUS_TEST := $(ENGINE_TEST_BUILD)/runtime-status
TEST_JSON_WRITER := $(ENGINE_TEST_BUILD)/json-writer
TEST_Q8_CPU_TEST := $(ENGINE_TEST_BUILD)/q8-paged-kv
TEST_Q8_METAL_TEST := $(ENGINE_TEST_BUILD)/q8-paged-kv-metal
TEST_Q8_STORAGE_TEST := $(ENGINE_TEST_BUILD)/q8-page-storage
TEST_Q8_ATTENTION_TEST := $(ENGINE_TEST_BUILD)/q8-flash-attention
TEST_Q8_PREFILL_TEST := $(ENGINE_TEST_BUILD)/q8-chunked-prefill
TEST_GDN_METAL_TEST := $(ENGINE_TEST_BUILD)/gdn-metal
TEST_STATE_CODEC_TEST := $(ENGINE_TEST_BUILD)/state-codec-metal
TEST_OPERATOR_WORKSPACE := $(ENGINE_TEST_BUILD)/operator-workspace
TEST_EXECUTION_PLANS := $(ENGINE_TEST_BUILD)/execution-plans
TEST_KERNEL_SELECTION := $(ENGINE_TEST_BUILD)/kernel-selection
TEST_MODEL_EXECUTION_PLANS := $(ENGINE_TEST_BUILD)/model-execution-plans
TEST_DRAFT_VOCABULARY := $(ENGINE_TEST_BUILD)/draft-vocabulary
TEST_COMMAND_LIMITS := $(ENGINE_TEST_BUILD)/command-limits
TEST_ATTENTION_PLAN := $(ENGINE_TEST_BUILD)/paged-attention-plan
TEST_ATTENTION_VARIANTS := $(ENGINE_TEST_BUILD)/attention-variants
TEST_GEMMA4_ATTENTION_METAL := $(ENGINE_TEST_BUILD)/gemma4-attention-metal
TEST_ATTENTION_VARIANTS_KV2 := $(ENGINE_TEST_BUILD)/attention-variants-kv2
TEST_RELATIVE_ATTENTION := $(ENGINE_TEST_BUILD)/relative-attention
TEST_ROPE_TABLES := $(ENGINE_TEST_BUILD)/rope-tables
TEST_NORMALIZATION := $(ENGINE_TEST_BUILD)/normalization
TEST_LINEAR_PLAN := $(ENGINE_TEST_BUILD)/linear-plan
TEST_DFLASH_BATCH_CONTROL_TEST := $(ENGINE_TEST_BUILD)/dflash-batch-control
TEST_DRAFT_ATTENTION_TEST := $(ENGINE_TEST_BUILD)/draft-attention
TEST_GDN_DECODE_TEST := $(ENGINE_TEST_BUILD)/gdn-decode
TEST_DRAFT_SELECTOR_TEST := $(ENGINE_TEST_BUILD)/draft-selector
TEST_DRAFT_HEAD_TEST := $(ENGINE_TEST_BUILD)/draft-head
TEST_TARGET_SAMPLING_TEST := $(ENGINE_TEST_BUILD)/target-sampling
TEST_TARGET_SAMPLING_WIDE_TEST := $(ENGINE_TEST_BUILD)/target-sampling-16
TEST_VISION_METAL_TEST := $(ENGINE_TEST_BUILD)/vision-metal
TEST_DENSE_ATTENTION_TEST := $(ENGINE_TEST_BUILD)/dense-attention
TEST_DENSE_LINEAR_TEST := $(ENGINE_TEST_BUILD)/dense-linear
TEST_INKLING_VISION_METAL_TEST := $(ENGINE_TEST_BUILD)/inkling-vision-metal
# Run only with a fixture, by dev/tools/gemma4_vision_gpu_window.py.
TEST_GEMMA4_VISION_METAL_TEST := $(ENGINE_TEST_BUILD)/gemma4-vision-metal
TEST_MUSE_GLIMMER_VISION_METAL_TEST := $(ENGINE_TEST_BUILD)/muse-glimmer-vision-metal
TEST_MUSE_GLIMMER_IMAGE_ROWS := $(ENGINE_TEST_BUILD)/muse-glimmer-image-rows
TEST_BACKEND_BENCHMARK := $(ENGINE_TEST_BUILD)/backend-benchmark
TEST_EXPERT_ROUTING := $(ENGINE_TEST_BUILD)/expert-routing
TEST_DECODE_PROFILE := $(ENGINE_TEST_BUILD)/decode-profile
TEST_TEACHER_LOGITS := $(ENGINE_TEST_BUILD)/teacher-logits
TEST_ATTENTION_SWEEP := $(ENGINE_TEST_BUILD)/attention-sweep
TEST_DRAFT_ATTENTION_SWEEP := $(ENGINE_TEST_BUILD)/draft-attention-sweep
TEST_DRAFT_SELECTOR_SWEEP := $(ENGINE_TEST_BUILD)/draft-selector-sweep
TEST_GRAPH_ENCODE_BENCHMARK := $(ENGINE_TEST_BUILD)/graph-encode-benchmark
TEST_GGUF_PROJECTION_BENCHMARK := $(ENGINE_TEST_BUILD)/gguf-projection-benchmark
TEST_VISION_TOWER_BENCHMARK := $(ENGINE_TEST_BUILD)/vision-tower-benchmark
TEST_DENSE_LINEAR_BENCHMARK := $(ENGINE_TEST_BUILD)/dense-linear-benchmark
TEST_GGUF_MOE_BENCHMARK := $(ENGINE_TEST_BUILD)/gguf-moe-benchmark
TEST_MESSAGE_GATE_BENCHMARK := $(ENGINE_TEST_BUILD)/message-gate-benchmark
TEST_MODEL_RUNTIME_ORACLE := $(ENGINE_TEST_BUILD)/model-runtime-oracle
WEIGHT_DIGESTS := $(ENGINE_TEST_BUILD)/weight-digests
WRITE_TEST_CLIP := $(ENGINE_TEST_BUILD)/write-test-clip
TEST_VISION_ENCODER_TEST := $(ENGINE_TEST_BUILD)/vision-encoder
TEST_Q8_AIR := $(ENGINE_TEST_BUILD)/q8-paged-kv.air
# The attention tests' store of K/V they stage themselves, over the
# production store routine (the q/k projection's): in the Q8 tests' library
# and the production-and-test one.
TEST_ATTENTION_STORE_AIR := $(ENGINE_TEST_BUILD)/attention-store-test.air
# The codes the decode fold stores of a state (state_code_pair), which the
# state codec's test checks beside the codec's own: in the production-and-test
# library.
TEST_STATE_CODEC_AIR := $(ENGINE_TEST_BUILD)/state-codec-test.air
# The message gate's reference path (message_gate_test.metal), which
# convolution-mix-kernels checks the gates' kernels against: in the
# production-and-test library.
TEST_MESSAGE_GATE_AIR := $(ENGINE_TEST_BUILD)/message-gate-test.air
TEST_RMS_NORM_EPILOGUE_AIR := $(ENGINE_TEST_BUILD)/rms-norm-epilogue-test.air
# The NVFP4 KV codec's steps one input a thread (kv_nvfp4_test.metal), which
# paged-attention-plan checks against its fp64 reference: in the
# production-and-test library.
TEST_KV_NVFP4_AIR := $(ENGINE_TEST_BUILD)/kv-nvfp4-test.air
TEST_MIX_CONV_PRECISION_AIR := $(ENGINE_TEST_BUILD)/mix-conv-precision-test.air
TEST_Q8_LIB := $(ENGINE_TEST_BUILD)/q8-paged-kv.metallib
# Both Q8 tests share the attention kernels, a prompt chunk's and the sparse
# ones included, and the path commit, beside the tests' store.
TEST_Q8_KERNEL_SOURCES := \
	runtime/metal/kernels/shared/paged_attention.metal \
	runtime/metal/kernels/prefill/chunk_attention.metal \
	runtime/metal/kernels/shared/attention_splits.metal \
	runtime/metal/kernels/shared/kv_path_commit.metal \
	runtime/metal/kernels/shared/sparse_attention.metal
TEST_Q8_KERNEL_AIRS := $(patsubst runtime/metal/kernels/%.metal,$(ENGINE_TEST_BUILD)/kernels/%.air,$(TEST_Q8_KERNEL_SOURCES))
# Every library a MetalBackend loads has the kernel that ends its residency;
# the test libraries built without the production kernels link it in.
TEST_RESIDENCY_AIR := $(ENGINE_TEST_BUILD)/kernels/shared/residency.air
# The host-step library beside the test libraries (HOST_STEP_LIB), which
# unlike the engine's must build: the Metal suite checks the spin.
TEST_HOST_STEP_AIR := $(ENGINE_TEST_BUILD)/kernels/host_step.air
TEST_HOST_STEP_LIB := $(ENGINE_TEST_BUILD)/host-step.metallib
TEST_Q8_ATTENTION_LIB := $(ENGINE_TEST_BUILD)/q8-attention.metallib
TEST_METAL_BACKEND_TEST := $(ENGINE_TEST_BUILD)/metal-backend
TEST_HANDOFF_TEST := $(ENGINE_TEST_BUILD)/handoff
TEST_METAL_BACKEND_AIR := $(ENGINE_TEST_BUILD)/metal-backend.air
TEST_METAL_BACKEND_LIB := $(ENGINE_TEST_BUILD)/metal-backend.metallib
TEST_PRODUCTION_LIB := $(ENGINE_TEST_BUILD)/production-and-test.metallib

TEST_SLOT_FILE := $(ENGINE_TEST_BUILD)/slot-file
TEST_KV_SLOT_FORMAT := $(ENGINE_TEST_BUILD)/kv-slot-format
TEST_MOE_FORMATS := $(ENGINE_TEST_BUILD)/moe-formats
TEST_KV_PAGE_TIER_HOST := $(ENGINE_TEST_BUILD)/kv-page-tier-host
TEST_MTP_DUMP := $(ENGINE_TEST_BUILD)/mtp-dump
TEST_SPARSE_ROW_STORE := $(ENGINE_TEST_BUILD)/sparse-row-store
TEST_SSD_READERS := $(ENGINE_TEST_BUILD)/ssd-readers
TEST_SLOT_RECYCLER := $(ENGINE_TEST_BUILD)/slot-recycler
TEST_EXPERT_CHUNK_LAYOUT := $(ENGINE_TEST_BUILD)/expert-chunk-layout
TEST_VERIFY_BUDGET := $(ENGINE_TEST_BUILD)/verify-budget
TEST_LOOKUP_PROPOSALS := $(ENGINE_TEST_BUILD)/lookup-proposals
TEST_THINKING := $(ENGINE_TEST_BUILD)/thinking
TEST_CACHE_DIRECTORY := $(ENGINE_TEST_BUILD)/cache-directory
TEST_DISK_SPACE := $(ENGINE_TEST_BUILD)/disk-space
TEST_PERSISTENT_CACHE := $(ENGINE_TEST_BUILD)/persistent-cache
TEST_VIDEO_FRAMES := $(ENGINE_TEST_BUILD)/video-frames

TEST_CPU_TARGETS := $(TEST_SLOT_FILE) $(TEST_SPARSE_ROW_STORE) $(TEST_SSD_READERS) $(TEST_SLOT_RECYCLER) \
	$(TEST_EXPERT_CHUNK_LAYOUT) $(TEST_EXPERT_ROUTING) $(TEST_VERIFY_BUDGET) $(TEST_LOOKUP_PROPOSALS) $(TEST_THINKING) \
	$(TEST_CACHE_DIRECTORY) $(TEST_DISK_SPACE) $(TEST_LEGACY_WEIGHT_CACHE) $(TEST_VISION_PREPARATION) $(TEST_SAFETENSORS_CHECKPOINT) $(TEST_WEIGHT_SOURCE) $(TEST_OPERATOR_WORKSPACE) \
	$(TEST_MODEL_CONFIGURATION) $(TEST_FAMILY_VALUES) \
	$(TEST_KV_SLOT_FORMAT) $(TEST_KV_PAGE_TIER_HOST) $(TEST_MOE_FORMATS) $(TEST_MTP_DUMP) \
	$(TEST_GGUF_FILE) \
	$(TEST_GGUF_REFERENCE) $(TEST_GGUF_PLANNER) $(TEST_GEMMA4_LOADER) $(TEST_GEMMA4_ATTENTION) $(TEST_GEMMA4_FFN) \
	$(TEST_LINEAR_PLAN) \
	$(TEST_ANE_FFN_CALIBRATION) $(TEST_ANE_FFN_BREAKER) \
	$(TEST_ANE_FFN_STARTUP) \
	$(TEST_EXECUTION_PLANS) \
	$(TEST_KERNEL_SELECTION) \
	$(TEST_MODEL_EXECUTION_PLANS) \
	$(TEST_DRAFT_VOCABULARY) \
	$(TEST_COMMAND_LIMITS) \
	$(TEST_MEMORY_TEST) \
	$(TEST_KV_PAGE_CACHE_TEST) \
	$(TEST_ENGINE_CACHE_TEST) \
	$(TEST_CACHE_PROPERTY) \
	$(TEST_PERSISTENT_CACHE) \
	$(TEST_DRAFT_CONTEXT_PLAN_TEST) \
	$(TEST_RAGGED_SCHEDULER_TEST) \
	$(TEST_MODEL_BOUNDARY_TEST) \
	$(TEST_WEIGHT_RESIDENCY) \
	$(TEST_FAKE_MEMORY) \
	$(TEST_TIMING_PROFILE) \
	$(TEST_ENGINE_TEST) \
	$(TEST_ELASTIC_KV_TEST) \
	$(TEST_PROTOCOL_TEST) \
	$(TEST_NATIVE_LOOP_TEST) \
	$(TEST_ENGINE_SIM) \
	$(TEST_FD_TRANSPORT_TEST) \
	$(TEST_BOOTSTRAP_TEST) \
	$(TEST_NATIVE_ARGUMENTS_TEST) \
	$(TEST_METRICS_TEST) \
	$(TEST_MEMORY_AUDIT_TEST) \
	$(TEST_MEMORY_GOVERNOR_TEST) \
	$(TEST_MEMORY_LEDGER) \
	$(TEST_STATUS_TEST) \
	$(TEST_JSON_WRITER) \
	$(TEST_Q8_CPU_TEST) \
	$(TEST_VIDEO_FRAMES)

TEST_METAL_TARGETS := $(TEST_DRAFT_PREPARATION) \
	$(TEST_GGUF_PROJECTION) \
	$(TEST_TRELLIS) $(TEST_TRELLIS_LINEAR) $(TEST_TRELLIS_MOE) \
	$(TEST_LORA_PROJECTION) \
	$(TEST_LORA_PEFT) \
	$(TEST_ANE_FFN) \
	$(TEST_ANE_ATTENTION) \
	$(TEST_ANE_PROGRAM_FAULTS) \
	$(TEST_GGUF_DEQUANT) \
	$(TEST_GGUF_ROTATION) \
	$(TEST_GGUF_MOE) \
	$(TEST_GGUF_MOE_E512) \
	$(TEST_GGUF_MOE_SIGMOID) \
	$(TEST_GGUF_MOE_BIASED) \
	$(TEST_GGUF_MOE_GEMMA) \
	$(TEST_GGUF_MOE_GEMMA_N4_MASS) \
	$(TEST_GGUF_MOE_GEMMA_N16_MASS) \
	$(TEST_GEMMA4_FFN_METAL) \
	$(TEST_EXPERT_STORE) \
	$(TEST_KV_BLOCK_CACHE) \
	$(TEST_KV_HISTORY_STREAM) \
	$(TEST_QWEN4_KERNELS) \
	$(TEST_INKLING2_TARGET) \
	$(TEST_GEMMA4_DECODE) \
	$(TEST_MUSE_GLIMMER_TARGET) \
	$(TEST_CONVOLUTION_MIX_KERNELS) \
	$(TEST_GGUF_PREPARATION) \
	$(TEST_ATTENTION_PLAN) \
	$(TEST_ATTENTION_VARIANTS) \
	$(TEST_GEMMA4_ATTENTION_METAL) \
	$(TEST_ATTENTION_VARIANTS_KV2) \
	$(TEST_RELATIVE_ATTENTION) \
	$(TEST_KERNEL_SELECTION) \
	$(TEST_ROPE_TABLES) \
	$(TEST_NORMALIZATION) \
	$(TEST_LINEAR_PLAN) \
	$(TEST_RESOURCES_TEST) \
	$(TEST_KV_PAGE_TIER_TEST) \
	$(TEST_MODEL_LOADING_TEST) \
	$(TEST_QWEN_STATE_TEST) \
	$(TEST_Q8_METAL_TEST) \
	$(TEST_Q8_STORAGE_TEST) \
	$(TEST_Q8_ATTENTION_TEST) \
	$(TEST_Q8_PREFILL_TEST) \
	$(TEST_GDN_METAL_TEST) \
	$(TEST_STATE_CODEC_TEST) \
	$(TEST_DFLASH_BATCH_CONTROL_TEST) \
	$(TEST_DRAFT_ATTENTION_TEST) \
	$(TEST_GDN_DECODE_TEST) \
	$(TEST_DRAFT_SELECTOR_TEST) \
	$(TEST_DRAFT_HEAD_TEST) \
	$(TEST_TARGET_SAMPLING_TEST) \
	$(TEST_TARGET_SAMPLING_WIDE_TEST) \
	$(TEST_VISION_METAL_TEST) \
	$(TEST_DENSE_ATTENTION_TEST) \
	$(TEST_DENSE_LINEAR_TEST) \
	$(TEST_INKLING_VISION_METAL_TEST) \
	$(TEST_GEMMA4_VISION_METAL_TEST) \
	$(TEST_MUSE_GLIMMER_VISION_METAL_TEST) \
	$(TEST_MUSE_GLIMMER_IMAGE_ROWS) \
	$(TEST_METAL_BACKEND_TEST) \
	$(TEST_HANDOFF_TEST) \
	$(TEST_PRESSURE_SERVING) \
	$(LIB) $(HOST_STEP_LIB) $(TEST_METAL_BACKEND_LIB) $(TEST_PRODUCTION_LIB) $(TEST_HOST_STEP_LIB) \
	$(TEST_Q8_LIB) $(TEST_Q8_ATTENTION_LIB) $(TEST_GGUF_DEQUANT_LIB)

# Test AIRs compiled over the kernel headers, and the libraries linked from
# those alone, record the headers' names (TEST_KERNEL_CONFIG), as
# production's AIRs do, so that a removed or renamed header recompiles them;
# host_step's records none, as HOST_STEP_LIB.
TEST_KERNEL_CONFIG_TARGETS := $(TEST_Q8_KERNEL_AIRS) $(TEST_RESIDENCY_AIR) \
	$(TEST_Q8_ATTENTION_LIB) $(TEST_GGUF_DEQUANT_AIR) $(TEST_GGUF_DEQUANT_LIB) $(TEST_GGUF_MOE_AIR) \
	$(TEST_ATTENTION_STORE_AIR) $(TEST_STATE_CODEC_AIR) $(TEST_MESSAGE_GATE_AIR) \
	$(TEST_RMS_NORM_EPILOGUE_AIR) $(TEST_MIX_CONV_PRECISION_AIR) $(TEST_KV_NVFP4_AIR)
# Every other output that records the test configuration, including
# standalone benchmarks, real-model tests and intermediate test AIRs/metallibs.
TEST_CONFIG_TARGETS := $(filter-out $(LIB) $(HOST_STEP_LIB) $(TEST_KERNEL_CONFIG_TARGETS), \
	$(sort $(TEST_CPU_TARGETS) $(TEST_METAL_TARGETS))) \
	$(TEST_MODEL_RUNTIME_ORACLE) $(TEST_VISION_ENCODER_TEST) \
	$(TEST_DECODE_PROFILE) $(TEST_TEACHER_LOGITS) $(TEST_ATTENTION_SWEEP) $(TEST_DRAFT_ATTENTION_SWEEP) \
	$(TEST_DRAFT_SELECTOR_SWEEP) $(TEST_GRAPH_ENCODE_BENCHMARK) \
	$(TEST_GGUF_PROJECTION_BENCHMARK) $(TEST_GGUF_MOE_BENCHMARK) $(TEST_VISION_TOWER_BENCHMARK) $(TEST_DENSE_LINEAR_BENCHMARK) \
	$(TEST_MESSAGE_GATE_BENCHMARK) \
	$(TEST_Q8_AIR) $(TEST_HOST_STEP_AIR) $(TEST_METAL_BACKEND_AIR)
# Benchmarks and tools that build with the production flags.
PRODUCTION_FLAG_TOOLS := $(TEST_BACKEND_BENCHMARK) $(WEIGHT_DIGESTS) $(WRITE_TEST_CLIP)
SANITIZER_CONFIG_TARGETS := $(TEST_SLOT_FILE_ASAN) $(TEST_SLOT_FILE_TSAN) \
	$(TEST_KV_SLOT_FORMAT_ASAN) $(TEST_MOE_FORMATS_ASAN) \
	$(TEST_KV_PAGE_TIER_HOST_ASAN) $(TEST_KV_PAGE_TIER_HOST_TSAN) \
	$(TEST_DISK_SPACE_ASAN) $(TEST_DISK_SPACE_TSAN) \
	$(TEST_CACHE_DIRECTORY_ASAN) $(TEST_CACHE_DIRECTORY_TSAN) \
	$(TEST_PERSISTENT_CACHE_ASAN) $(TEST_PERSISTENT_CACHE_TSAN) \
	$(TEST_ENGINE_CACHE_ASAN) $(TEST_ENGINE_CACHE_TSAN) \
	$(TEST_CACHE_PROPERTY_ASAN) $(TEST_CACHE_PROPERTY_TSAN) \
	$(TEST_PROTOCOL_ASAN) $(TEST_PROTOCOL_TSAN) \
	$(TEST_ENGINE_ASAN) $(TEST_ENGINE_TSAN) \
	$(TEST_RAGGED_SCHEDULER_ASAN) $(TEST_RAGGED_SCHEDULER_TSAN) \
	$(TEST_MODEL_BOUNDARY_ASAN) $(TEST_MODEL_BOUNDARY_TSAN) \
	$(TEST_FAKE_MEMORY_ASAN) $(TEST_FAKE_MEMORY_TSAN) \
	$(TEST_TIMING_PROFILE_ASAN) $(TEST_TIMING_PROFILE_TSAN) \
	$(TEST_FD_TRANSPORT_ASAN) $(TEST_FD_TRANSPORT_TSAN) \
	$(TEST_NATIVE_LOOP_ASAN) $(TEST_NATIVE_LOOP_TSAN) \
	$(TEST_ENGINE_SIM_ASAN) $(TEST_ENGINE_SIM_TSAN) \
	$(TEST_ANE_FFN_CALIBRATION_ASAN) $(TEST_ANE_FFN_CALIBRATION_TSAN) $(TEST_ANE_FFN_BREAKER_ASAN) \
	$(TEST_SPARSE_ROW_STORE_ASAN) $(TEST_SPARSE_ROW_STORE_TSAN) \
	$(TEST_SSD_READERS_ASAN) $(TEST_SSD_READERS_TSAN) \
	$(TEST_ELASTIC_KV_ASAN) $(TEST_ELASTIC_KV_TSAN) \
	$(TEST_SLOT_RECYCLER_ASAN) $(TEST_SLOT_RECYCLER_TSAN) \
	$(TEST_MEMORY_PLAN_ASAN) $(TEST_MEMORY_AUDIT_ASAN) $(TEST_STATUS_ASAN) $(TEST_JSON_WRITER_ASAN) \
	$(TEST_MEMORY_LEDGER_ASAN)

# Every native test, benchmark and tool depends on the engine's and the tests'
# headers, and compiles and links its other prerequisites in the order it
# lists them: sources, objects and the engine library. A Metal library it
# loads at run time and the force dependency are not compiler inputs either.
ENGINE_TEST_HEADERS := $(filter %.h %.hpp,$(PRODUCTION_ENGINE_INPUTS)) \
	$(wildcard dev/tests/engine/*.hpp)
TEST_INPUTS = $(filter-out %.h %.hpp %.metallib,$(BUILD_INPUTS))
$(filter-out %.air %.metallib,$(TEST_CONFIG_TARGETS)) $(PRODUCTION_FLAG_TOOLS) \
	$(SANITIZER_CONFIG_TARGETS): $(ENGINE_TEST_HEADERS)

$(ENGINE_TEST_BUILD) $(ENGINE_SANITIZER_BUILD):
	mkdir -p $@

# CPU tests built from the runtime sources they check, without the engine
# library or a framework. Those that also run under the sanitizers list their
# sources with the sanitizer builds.
$(TEST_WEIGHT_SOURCE): dev/tests/engine/weight_source_test.cpp runtime/model/WeightSource.cpp
$(TEST_VERIFY_BUDGET): dev/tests/engine/verify_budget_test.cpp runtime/model/VerifyBudget.cpp \
		runtime/model/StepCosts.cpp
$(TEST_LOOKUP_PROPOSALS): dev/tests/engine/lookup_proposals_test.cpp runtime/model/LookupProposals.cpp
$(TEST_THINKING): dev/tests/engine/thinking_test.cpp
$(TEST_EXPERT_CHUNK_LAYOUT): dev/tests/engine/expert_chunk_layout_test.cpp
$(TEST_EXPERT_ROUTING): dev/tests/engine/expert_routing_test.cpp dev/benchmarks/ExpertRouting.hpp
$(TEST_GGUF_FILE): dev/tests/engine/gguf_file_test.cpp runtime/model/GgufFile.cpp \
		runtime/model/WeightSource.cpp
$(TEST_KV_PAGE_CACHE_TEST): runtime/engine/KvPool.cpp \
		runtime/engine/KvCache.cpp \
		dev/tests/engine/kv_page_cache_test.cpp
$(TEST_DRAFT_CONTEXT_PLAN_TEST): runtime/model/DraftContextPlan.cpp \
		dev/benchmarks/PrefillWork.hpp \
		dev/tests/engine/draft_context_plan_test.cpp
$(TEST_METRICS_TEST): $(BACKEND_CONTROL_SOURCES) \
		runtime/engine/MemoryGovernor.cpp runtime/engine/MemoryLedger.cpp \
		dev/tests/engine/runtime_metrics_test.cpp
$(TEST_MEMORY_GOVERNOR_TEST): runtime/metal/DeviceCapabilities.cpp \
		runtime/engine/MemoryPlan.cpp runtime/engine/MemoryGovernor.cpp \
		runtime/engine/MemoryLedger.cpp \
		dev/tests/engine/memory_governor_test.cpp
$(TEST_MEMORY_LEDGER) $(TEST_MEMORY_LEDGER_ASAN): runtime/metal/DeviceCapabilities.cpp \
		runtime/engine/MemoryPlan.cpp runtime/engine/MemoryGovernor.cpp runtime/engine/MemoryLedger.cpp \
		dev/tests/engine/memory_ledger_test.cpp
$(TEST_Q8_CPU_TEST): dev/tests/engine/q8_paged_kv_test.cc
$(TEST_LEGACY_WEIGHT_CACHE): dev/tests/engine/legacy_weight_cache_test.cpp

$(TEST_WEIGHT_SOURCE) $(TEST_GGUF_FILE) $(TEST_MEMORY_TEST) $(TEST_KV_PAGE_CACHE_TEST) \
		$(TEST_DRAFT_CONTEXT_PLAN_TEST) $(TEST_RAGGED_SCHEDULER_TEST) $(TEST_MODEL_BOUNDARY_TEST) \
		$(TEST_WEIGHT_RESIDENCY) \
		$(TEST_ELASTIC_KV_TEST) $(TEST_NATIVE_LOOP_TEST) $(TEST_ENGINE_SIM) $(TEST_METRICS_TEST) \
		$(TEST_MEMORY_AUDIT_TEST) $(TEST_MEMORY_GOVERNOR_TEST) $(TEST_MEMORY_LEDGER) $(TEST_STATUS_TEST) \
		$(TEST_JSON_WRITER) \
		$(TEST_Q8_CPU_TEST) $(TEST_SLOT_FILE) $(TEST_SPARSE_ROW_STORE) $(TEST_SSD_READERS) $(TEST_SLOT_RECYCLER) \
		$(TEST_EXPERT_CHUNK_LAYOUT) $(TEST_EXPERT_ROUTING) $(TEST_VERIFY_BUDGET) $(TEST_LOOKUP_PROPOSALS) $(TEST_THINKING) \
		$(TEST_CACHE_DIRECTORY) $(TEST_DISK_SPACE) $(TEST_KV_SLOT_FORMAT) $(TEST_KV_PAGE_TIER_HOST) \
		$(TEST_MOE_FORMATS) $(TEST_MTP_DUMP) \
		$(TEST_LEGACY_WEIGHT_CACHE) $(TEST_PERSISTENT_CACHE) $(TEST_ENGINE_CACHE_TEST) $(TEST_CACHE_PROPERTY) \
		$(TEST_PROTOCOL_TEST) \
		$(TEST_FAKE_MEMORY) $(TEST_TIMING_PROFILE) \
		$(TEST_ENGINE_TEST) $(TEST_FD_TRANSPORT_TEST) $(TEST_ANE_FFN_CALIBRATION) $(TEST_ANE_FFN_BREAKER): | \
		$(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(TEST_INPUTS) -o $@

# C++ tests linked with the frameworks.
$(TEST_SAFETENSORS_CHECKPOINT): dev/tests/engine/safetensors_checkpoint_test.cpp $(ENGINE_LIBRARY)
$(TEST_FAMILY_VALUES): dev/tests/engine/family_values_test.cpp $(ENGINE_LIBRARY)
$(TEST_VISION_PREPARATION): dev/tests/engine/vision_preparation_test.cpp $(ENGINE_LIBRARY)
$(TEST_NATIVE_ARGUMENTS_TEST): dev/tests/engine/native_arguments_test.cpp \
		$(ENGINE_LIBRARY)
$(TEST_ANE_FFN_STARTUP): dev/tests/engine/ane_ffn_startup_test.cpp $(ENGINE_LIBRARY)
$(TEST_MODEL_LOADING_TEST): dev/tests/engine/model_loading_test.cpp \
		$(ENGINE_LIBRARY)
$(TEST_OPERATOR_WORKSPACE): dev/tests/engine/operator_workspace_test.cc \
		$(ENGINE_LIBRARY)
$(TEST_EXECUTION_PLANS): dev/tests/engine/execution_plans_test.cc \
		$(ENGINE_LIBRARY)
$(TEST_KERNEL_SELECTION): dev/tests/engine/kernel_selection_test.cc \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_LIBRARY)
$(TEST_MODEL_EXECUTION_PLANS): dev/tests/engine/model_execution_plan_test.cpp \
		$(ENGINE_LIBRARY)
$(TEST_DRAFT_VOCABULARY): dev/tests/engine/draft_vocabulary_test.cpp $(ENGINE_LIBRARY)
$(TEST_TRELLIS_MOE): dev/tests/engine/trellis_moe_test.cpp $(ENGINE_LIBRARY) $(LIB)
$(TEST_VISION_METAL_TEST): dev/tests/engine/vision_metal_test.cpp \
		$(ENGINE_LIBRARY) $(LIB)

$(TEST_SAFETENSORS_CHECKPOINT) $(TEST_FAMILY_VALUES) $(TEST_VISION_PREPARATION) \
		$(TEST_NATIVE_ARGUMENTS_TEST) $(TEST_ANE_FFN_STARTUP) $(TEST_MODEL_LOADING_TEST) $(TEST_OPERATOR_WORKSPACE) \
		$(TEST_EXECUTION_PLANS) $(TEST_KERNEL_SELECTION) $(TEST_MODEL_EXECUTION_PLANS) $(TEST_DRAFT_VOCABULARY) \
		$(TEST_TRELLIS_MOE) $(TEST_VISION_METAL_TEST): | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(TEST_INPUTS) \
		$(ENGINE_LINKFLAGS) -o $@
$(TEST_COMMAND_LIMITS): dev/tests/engine/command_limits_test.cpp $(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(TEST_INPUTS) $(ENGINE_LINKFLAGS) -o $@

# Objective-C++ tests, oracles and benchmarks linked with the frameworks.
$(TEST_MODEL_CONFIGURATION): dev/tests/engine/model_configuration_test.mm $(ENGINE_LIBRARY)
$(TEST_DRAFT_PREPARATION): dev/tests/engine/draft_preparation_test.mm $(ENGINE_LIBRARY)
$(TEST_GGUF_PROJECTION): dev/tests/engine/gguf_projection_test.mm $(ENGINE_LIBRARY) $(LIB)
$(TEST_TRELLIS): dev/tests/engine/trellis_test.mm $(ENGINE_LIBRARY) $(LIB)
$(TEST_TRELLIS_LINEAR): dev/tests/engine/trellis_linear_test.mm $(ENGINE_LIBRARY) $(LIB)
$(TEST_LORA_PROJECTION): dev/tests/engine/lora_projection_test.mm $(ENGINE_LIBRARY) $(LIB)
$(TEST_LORA_PEFT): dev/tests/engine/lora_peft_test.mm $(ENGINE_LIBRARY) $(LIB)
$(TEST_ANE_FFN): dev/tests/engine/ane_ffn_test.mm $(ENGINE_INSTRUMENTED_ANE_OBJECT) $(ENGINE_LIBRARY) $(LIB)
$(TEST_ANE_ATTENTION): dev/tests/engine/ane_attention_test.mm $(ENGINE_LIBRARY) $(LIB)
$(TEST_ANE_PROGRAM_FAULTS): dev/tests/engine/ane_program_faults_test.mm \
		$(ENGINE_INSTRUMENTED_ANE_OBJECT) $(ENGINE_LIBRARY) $(LIB)
$(TEST_GGUF_DEQUANT): dev/tests/engine/gguf_dequant_test.mm $(ENGINE_LIBRARY)
$(TEST_GGUF_ROTATION): dev/tests/engine/gguf_rotation_test.mm $(ENGINE_LIBRARY)
$(TEST_GGUF_REFERENCE): dev/tests/engine/gguf_reference_test.mm $(ENGINE_LIBRARY)
$(TEST_GGUF_PLANNER): dev/tests/engine/gguf_planner_test.mm $(ENGINE_LIBRARY)
$(TEST_GEMMA4_LOADER): dev/tests/engine/gemma4_loader_test.mm $(ENGINE_LIBRARY)
$(TEST_GEMMA4_ATTENTION): dev/tests/engine/gemma4_attention_test.mm $(ENGINE_LIBRARY)
$(TEST_GEMMA4_FFN): dev/tests/engine/gemma4_ffn_test.mm dev/tests/engine/Gemma4FfnReference.hpp $(ENGINE_LIBRARY)
$(TEST_GEMMA4_FFN_METAL): dev/tests/engine/gemma4_ffn_metal_test.mm dev/tests/engine/Gemma4FfnReference.hpp \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_GGUF_PREPARATION): dev/tests/engine/gguf_preparation_test.mm $(ENGINE_LIBRARY)
$(TEST_BOOTSTRAP_TEST): dev/tests/engine/runtime_bootstrap_test.mm \
		dev/tests/engine/ProtocolPeer.cpp $(ENGINE_LIBRARY)
$(TEST_RESOURCES_TEST): dev/tests/engine/runtime_resources_test.mm dev/tools/LoadOptions.hpp \
		dev/tests/engine/ProtocolPeer.cpp $(ENGINE_LIBRARY) $(LIB)
$(TEST_KV_PAGE_TIER_TEST): dev/tests/engine/kv_page_tier_test.mm \
		$(ENGINE_LIBRARY)
$(TEST_QWEN_STATE_TEST): dev/tests/engine/qwen_state_storage_test.mm \
		$(ENGINE_LIBRARY)
$(TEST_Q8_ATTENTION_TEST): dev/tests/engine/q8_flash_attention_metal_test.mm \
		$(ENGINE_LIBRARY) $(TEST_Q8_ATTENTION_LIB)
$(TEST_Q8_PREFILL_TEST): dev/tests/engine/q8_chunked_prefill_metal_test.mm \
		$(ENGINE_LIBRARY) $(TEST_Q8_ATTENTION_LIB)
$(TEST_GGUF_MOE): dev/tests/engine/gguf_moe_test.mm \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_LIBRARY) $(TEST_PRODUCTION_LIB)
# The same test at Qwen3.8-Flash-Next's 512 experts, 10 per token and expert
# width 640.
$(TEST_GGUF_MOE_E512): dev/tests/engine/gguf_moe_test.mm \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_LIBRARY) $(TEST_PRODUCTION_LIB)
$(TEST_GGUF_MOE_E512): ENGINE_TEST_CXXFLAGS += -DGGUF_MOE_HIDDEN=256 -DGGUF_MOE_INTERMEDIATE=640 \
		-DGGUF_MOE_EXPERTS=512 -DGGUF_MOE_TOP_K=10
# The same test at Flint's routing: 256 experts, 6 per token by a sigmoid
# router, expert width 512, and a shared expert of two ungated slices.
$(TEST_GGUF_MOE_SIGMOID): dev/tests/engine/gguf_moe_test.mm \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_LIBRARY) $(TEST_PRODUCTION_LIB)
$(TEST_GGUF_MOE_SIGMOID): ENGINE_TEST_CXXFLAGS += -DGGUF_MOE_HIDDEN=256 -DGGUF_MOE_INTERMEDIATE=512 \
		-DGGUF_MOE_EXPERTS=256 -DGGUF_MOE_TOP_K=6 -DGGUF_MOE_ROUTER=SigmoidNormalized \
		-DGGUF_MOE_SHARED_SLICES=2 -DGGUF_MOE_SHARED_GATE=false
# The same test at a biased sigmoid router: 16 experts, the top 8 by
# sigmoid(score) plus a per-expert bias, weights scaled by 8, no shared expert
# and the SwiGLU softcapped at 4 (gate) and 25 (up), expert width 320 (down
# rows that are not whole 256-element NVFP4 blocks) on a hidden size of 256,
# in the formats of the model it serves.
$(TEST_GGUF_MOE_BIASED): dev/tests/engine/gguf_moe_test.mm \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_LIBRARY) $(TEST_PRODUCTION_LIB)
$(TEST_GGUF_MOE_BIASED): ENGINE_TEST_CXXFLAGS += -DGGUF_MOE_HIDDEN=256 -DGGUF_MOE_INTERMEDIATE=320 \
		-DGGUF_MOE_EXPERTS=16 -DGGUF_MOE_TOP_K=8 -DGGUF_MOE_ROUTER=SigmoidNormalized \
		-DGGUF_MOE_SHARED_SLICES=0 -DGGUF_MOE_SHARED_GATE=false -DGGUF_MOE_SELECTION_BIAS=true \
		-DGGUF_MOE_ROUTED_SCALE=8.0f -DGGUF_MOE_GATE_SOFTCAP=4 -DGGUF_MOE_UP_SOFTCAP=25
# The same test at Gemma 4's routing: 128 experts, the top 8 by a
# softmax router, no shared expert, GELU-tanh experts of width 704 (down rows
# of 22 32-value blocks: Q4_0, the QAT GGUF's, and every format whose blocks
# fit), every format.
$(TEST_GGUF_MOE_GEMMA): dev/tests/engine/gguf_moe_test.mm \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_LIBRARY) $(TEST_PRODUCTION_LIB)
$(TEST_GGUF_MOE_GEMMA): ENGINE_TEST_CXXFLAGS += -DGGUF_MOE_HIDDEN=256 -DGGUF_MOE_INTERMEDIATE=704 \
		-DGGUF_MOE_EXPERTS=128 -DGGUF_MOE_TOP_K=8 -DGGUF_MOE_ROUTER=Softmax \
		-DGGUF_MOE_SHARED_SLICES=0 -DGGUF_MOE_SHARED_GATE=false \
		-DGGUF_MOE_GELU_TANH=true
# Gemma 4's routing served with 4 and 16 experts a token
# (--experts-per-token), weighted by their share of the top 8's softmax mass
# (--expert-weight-scale mass, ops::MoeShape::massRanks).
$(TEST_GGUF_MOE_GEMMA_N4_MASS) $(TEST_GGUF_MOE_GEMMA_N16_MASS): dev/tests/engine/gguf_moe_test.mm \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_LIBRARY) $(TEST_PRODUCTION_LIB)
$(TEST_GGUF_MOE_GEMMA_N4_MASS): ENGINE_TEST_CXXFLAGS += -DGGUF_MOE_HIDDEN=256 -DGGUF_MOE_INTERMEDIATE=704 \
		-DGGUF_MOE_EXPERTS=128 -DGGUF_MOE_TOP_K=4 -DGGUF_MOE_ROUTER=Softmax \
		-DGGUF_MOE_SHARED_SLICES=0 -DGGUF_MOE_SHARED_GATE=false \
		-DGGUF_MOE_GELU_TANH=true -DGGUF_MOE_MASS_RANKS=8
$(TEST_GGUF_MOE_GEMMA_N16_MASS): ENGINE_TEST_CXXFLAGS += -DGGUF_MOE_HIDDEN=256 -DGGUF_MOE_INTERMEDIATE=704 \
		-DGGUF_MOE_EXPERTS=128 -DGGUF_MOE_TOP_K=16 -DGGUF_MOE_ROUTER=Softmax \
		-DGGUF_MOE_SHARED_SLICES=0 -DGGUF_MOE_SHARED_GATE=false \
		-DGGUF_MOE_GELU_TANH=true -DGGUF_MOE_MASS_RANKS=8
$(TEST_EXPERT_STORE): dev/tests/engine/expert_store_test.mm \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_KV_BLOCK_CACHE): dev/tests/engine/kv_block_cache_test.mm \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_KV_HISTORY_STREAM): dev/tests/engine/kv_history_stream_test.mm \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_QWEN4_KERNELS): dev/tests/engine/qwen4_kernels_test.mm \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_CONVOLUTION_MIX_KERNELS): dev/tests/engine/convolution_mix_kernels_test.mm \
		dev/tests/engine/message_gate_reference.h $(ENGINE_LIBRARY) $(TEST_PRODUCTION_LIB)
$(TEST_GDN_METAL_TEST): dev/tests/engine/gdn_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_STATE_CODEC_TEST): dev/tests/engine/state_codec_metal_test.mm \
		$(ENGINE_LIBRARY) $(TEST_PRODUCTION_LIB)
$(TEST_ATTENTION_PLAN): dev/tests/engine/paged_attention_plan_test.mm \
		$(ENGINE_LIBRARY) $(TEST_PRODUCTION_LIB)
$(TEST_ATTENTION_VARIANTS): dev/tests/engine/attention_variants_metal_test.mm \
		$(ENGINE_LIBRARY) $(TEST_PRODUCTION_LIB)
$(TEST_GEMMA4_ATTENTION_METAL): dev/tests/engine/gemma4_attention_metal_test.mm $(ENGINE_LIBRARY) $(LIB)
# The same test at Muse Glimmer's geometry: two KV heads with an output gate
# and no sinks, a window of 2047 keys, RoPE of theta 5e5 and q/k norms of
# epsilon 1e-5.
$(TEST_ATTENTION_VARIANTS_KV2): dev/tests/engine/attention_variants_metal_test.mm \
		$(ENGINE_LIBRARY) $(TEST_PRODUCTION_LIB)
$(TEST_ATTENTION_VARIANTS_KV2): ENGINE_TEST_CXXFLAGS += -DATTENTION_VARIANTS_FAMILY=1
$(TEST_RELATIVE_ATTENTION): dev/tests/engine/relative_attention_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_ROPE_TABLES): dev/tests/engine/rope_tables_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_NORMALIZATION): dev/tests/engine/normalization_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_LINEAR_PLAN): dev/tests/engine/linear_plan_test.mm \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_DFLASH_BATCH_CONTROL_TEST): dev/tests/engine/dflash_batch_control_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_DRAFT_ATTENTION_TEST): dev/tests/engine/draft_attention_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_GDN_DECODE_TEST): dev/tests/engine/gdn_decode_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_DRAFT_SELECTOR_TEST): dev/tests/engine/draft_selector_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_DRAFT_HEAD_TEST): dev/tests/engine/draft_head_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_TARGET_SAMPLING_TEST): dev/tests/engine/target_sampling_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB)
# The same test over lanes of a verify block's 16 rows.
$(TEST_TARGET_SAMPLING_WIDE_TEST): dev/tests/engine/target_sampling_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_TARGET_SAMPLING_WIDE_TEST): ENGINE_TEST_CXXFLAGS += -DTARGET_SAMPLING_LANE_ROWS=16
$(TEST_DENSE_ATTENTION_TEST): dev/tests/engine/dense_attention_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_DENSE_LINEAR_TEST): dev/tests/engine/dense_linear_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_INKLING_VISION_METAL_TEST): dev/tests/engine/inkling_vision_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_GEMMA4_VISION_METAL_TEST): dev/tests/engine/gemma4_vision_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_MUSE_GLIMMER_VISION_METAL_TEST): dev/tests/engine/muse_glimmer_vision_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_Q8_METAL_TEST): dev/tests/engine/q8_paged_kv_metal_test.mm
$(TEST_Q8_STORAGE_TEST): dev/tests/engine/q8_page_storage_test.mm \
		$(ENGINE_LIBRARY)
$(TEST_METAL_BACKEND_TEST): dev/tests/engine/metal_backend_test.mm \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_LIBRARY)
$(TEST_HANDOFF_TEST): dev/tests/engine/handoff_test.mm $(ENGINE_LIBRARY)
$(TEST_PRESSURE_SERVING): dev/tests/engine/pressure_serving_test.mm \
		dev/tests/engine/ProtocolPeer.cpp $(ENGINE_LIBRARY) $(LIB)
$(TEST_VISION_ENCODER_TEST): dev/tests/engine/vision_encoder_test.mm \
		$(ENGINE_LIBRARY)
$(TEST_MODEL_RUNTIME_ORACLE): dev/tests/engine/model_runtime_oracle_test.mm \
		dev/tools/LoadOptions.hpp \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_INSTRUMENTED_ANE_OBJECT) \
		$(ENGINE_INSTRUMENTED_RUNTIME_OBJECT) $(ENGINE_LIBRARY) $(LIB) $(BUILD_ID_HEADER)
# The oracle remembers the split's calibration under the build, as the engine does.
$(TEST_MODEL_RUNTIME_ORACLE): ENGINE_TEST_CXXFLAGS += -include $(BUILD_ID_HEADER)
$(TEST_DECODE_PROFILE): dev/benchmarks/decode_profile.mm dev/benchmarks/ExpertRouting.hpp \
		dev/tools/LoadOptions.hpp \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_INSTRUMENTED_RUNTIME_OBJECT) $(ENGINE_LIBRARY) $(LIB)
$(TEST_INKLING2_TARGET): dev/tests/engine/inkling2_target_test.mm \
		$(ENGINE_INSTRUMENTED_RUNTIME_OBJECT) $(ENGINE_LIBRARY) $(LIB)
$(TEST_GEMMA4_DECODE): dev/tests/engine/gemma4_decode_test.mm \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_INSTRUMENTED_RUNTIME_OBJECT) $(ENGINE_LIBRARY) $(LIB)
$(TEST_MUSE_GLIMMER_IMAGE_ROWS): dev/tests/engine/muse_glimmer_image_rows_test.mm \
		$(ENGINE_INSTRUMENTED_RUNTIME_OBJECT) $(ENGINE_LIBRARY) $(LIB)
$(TEST_MUSE_GLIMMER_TARGET): dev/tests/engine/muse_glimmer_target_test.mm \
		$(ENGINE_INSTRUMENTED_RUNTIME_OBJECT) $(ENGINE_LIBRARY) $(LIB)
$(TEST_TEACHER_LOGITS): dev/benchmarks/teacher_logits.mm \
		dev/tools/LoadOptions.hpp \
		$(ENGINE_INSTRUMENTED_RUNTIME_OBJECT) $(ENGINE_LIBRARY) $(LIB)
$(TEST_ATTENTION_SWEEP): dev/benchmarks/attention_sweep.mm \
		dev/benchmarks/DispatchReplay.hpp \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_DRAFT_ATTENTION_SWEEP): dev/benchmarks/draft_attention_sweep.mm \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_DRAFT_SELECTOR_SWEEP): dev/benchmarks/draft_selector_sweep.mm \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_GRAPH_ENCODE_BENCHMARK): dev/benchmarks/graph_encode_benchmark.mm \
		$(ENGINE_LIBRARY) $(TEST_METAL_BACKEND_LIB)
$(TEST_GGUF_PROJECTION_BENCHMARK): dev/benchmarks/gguf_projection_benchmark.mm \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_GGUF_MOE_BENCHMARK): dev/benchmarks/gguf_moe_benchmark.mm \
		dev/benchmarks/DispatchReplay.hpp \
		$(ENGINE_LIBRARY) $(LIB)
$(TEST_MESSAGE_GATE_BENCHMARK): dev/benchmarks/message_gate_benchmark.mm $(ENGINE_LIBRARY) $(LIB)
$(TEST_VISION_TOWER_BENCHMARK): dev/benchmarks/vision_tower_benchmark.mm $(ENGINE_LIBRARY) $(LIB)
$(TEST_DENSE_LINEAR_BENCHMARK): dev/benchmarks/dense_linear_benchmark.mm $(ENGINE_LIBRARY) $(LIB)

$(TEST_MODEL_CONFIGURATION) $(TEST_DRAFT_PREPARATION) $(TEST_GGUF_PROJECTION) $(TEST_TRELLIS) $(TEST_TRELLIS_LINEAR) $(TEST_LORA_PROJECTION) $(TEST_LORA_PEFT) \
		$(TEST_ANE_FFN) $(TEST_ANE_ATTENTION) \
		$(TEST_ANE_PROGRAM_FAULTS) $(TEST_GGUF_DEQUANT) $(TEST_GGUF_ROTATION) \
		$(TEST_GGUF_REFERENCE) $(TEST_GGUF_PLANNER) $(TEST_GEMMA4_LOADER) $(TEST_GEMMA4_ATTENTION) $(TEST_GEMMA4_FFN) $(TEST_GGUF_PREPARATION) \
		$(TEST_BOOTSTRAP_TEST) $(TEST_RESOURCES_TEST) \
		$(TEST_KV_PAGE_TIER_TEST) $(TEST_QWEN_STATE_TEST) $(TEST_Q8_ATTENTION_TEST) \
		$(TEST_Q8_PREFILL_TEST) $(TEST_GGUF_MOE) $(TEST_GGUF_MOE_E512) $(TEST_GGUF_MOE_SIGMOID) \
		$(TEST_GGUF_MOE_BIASED) $(TEST_GGUF_MOE_GEMMA) $(TEST_GGUF_MOE_GEMMA_N4_MASS) \
		$(TEST_GGUF_MOE_GEMMA_N16_MASS) $(TEST_GEMMA4_FFN_METAL) \
		$(TEST_EXPERT_STORE) $(TEST_KV_BLOCK_CACHE) $(TEST_KV_HISTORY_STREAM) $(TEST_QWEN4_KERNELS) \
		$(TEST_INKLING2_TARGET) $(TEST_GEMMA4_DECODE) \
		$(TEST_MUSE_GLIMMER_TARGET) \
		$(TEST_CONVOLUTION_MIX_KERNELS) \
		$(TEST_GDN_METAL_TEST) $(TEST_STATE_CODEC_TEST) $(TEST_ATTENTION_PLAN) $(TEST_LINEAR_PLAN) \
		$(TEST_DFLASH_BATCH_CONTROL_TEST) $(TEST_DRAFT_ATTENTION_TEST) \
		$(TEST_GDN_DECODE_TEST) $(TEST_DRAFT_SELECTOR_TEST) $(TEST_DRAFT_HEAD_TEST) \
		$(TEST_TARGET_SAMPLING_TEST) $(TEST_TARGET_SAMPLING_WIDE_TEST) $(TEST_DENSE_ATTENTION_TEST) $(TEST_INKLING_VISION_METAL_TEST) \
		$(TEST_GEMMA4_VISION_METAL_TEST) $(TEST_MUSE_GLIMMER_VISION_METAL_TEST) $(TEST_MUSE_GLIMMER_IMAGE_ROWS) \
		$(TEST_DENSE_LINEAR_TEST) $(TEST_Q8_METAL_TEST) $(TEST_Q8_STORAGE_TEST) $(TEST_ATTENTION_VARIANTS) \
		$(TEST_ATTENTION_VARIANTS_KV2) $(TEST_GEMMA4_ATTENTION_METAL) \
		$(TEST_RELATIVE_ATTENTION) $(TEST_ROPE_TABLES) $(TEST_NORMALIZATION) \
		$(TEST_METAL_BACKEND_TEST) $(TEST_HANDOFF_TEST) $(TEST_PRESSURE_SERVING) $(TEST_VISION_ENCODER_TEST) \
		$(TEST_MODEL_RUNTIME_ORACLE) \
		$(TEST_DECODE_PROFILE) $(TEST_TEACHER_LOGITS) $(TEST_ATTENTION_SWEEP) $(TEST_DRAFT_ATTENTION_SWEEP) \
		$(TEST_DRAFT_SELECTOR_SWEEP) $(TEST_GRAPH_ENCODE_BENCHMARK) \
		$(TEST_GGUF_PROJECTION_BENCHMARK) $(TEST_GGUF_MOE_BENCHMARK) $(TEST_VISION_TOWER_BENCHMARK) $(TEST_DENSE_LINEAR_BENCHMARK) \
		$(TEST_MESSAGE_GATE_BENCHMARK): | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $(TEST_INPUTS) \
		$(ENGINE_LINKFLAGS) -o $@

# The video decoder's test and the clip writer: the decoder's source and
# the frameworks it decodes with, and those the clips are drawn with.
VIDEO_LINKFLAGS := -framework Foundation -framework AVFoundation -framework CoreMedia \
	-framework CoreVideo -framework CoreGraphics -framework CoreText
$(TEST_VIDEO_FRAMES): dev/tests/engine/video_frames_test.mm runtime/VideoFrames.mm \
		dev/tools/TestClip.hpp | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $(TEST_INPUTS) \
		$(VIDEO_LINKFLAGS) -o $@

# Tools built with the production flags.
$(WEIGHT_DIGESTS): dev/tools/weight_digests.mm \
		dev/tools/LoadOptions.hpp $(ENGINE_LIBRARY)

$(WEIGHT_DIGESTS): | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) -Idev $(TEST_INPUTS) \
		$(ENGINE_LINKFLAGS) -o $@

$(WRITE_TEST_CLIP): dev/tools/write_test_clip.mm dev/tools/TestClip.hpp | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) -Idev $(TEST_INPUTS) \
		$(VIDEO_LINKFLAGS) -o $@

$(TEST_BACKEND_BENCHMARK): dev/benchmarks/backend_benchmark.mm \
		dev/benchmarks/PrefillWork.hpp dev/benchmarks/TranscriptPrompts.hpp \
		$(ENGINE_LIBRARY) $(LIB) $(BUILD_ID_HEADER) \
		| $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) -include $(BUILD_ID_HEADER) $< \
		$(ENGINE_LIBRARY) \
		$(ENGINE_LINKFLAGS) -o $@


# Test kernels, each compiled from its Metal source with the test flags.
$(TEST_Q8_AIR): dev/tests/engine/q8_page_format_oracle.metal runtime/metal/abi/ExecutionGeometry.h
$(TEST_METAL_BACKEND_AIR): dev/tests/engine/metal_backend_test.metal
$(TEST_ATTENTION_STORE_AIR): dev/tests/engine/attention_store_test.metal $(KERNEL_HEADERS)
$(TEST_RMS_NORM_EPILOGUE_AIR): dev/tests/engine/rms_norm_epilogue_test.metal $(KERNEL_HEADERS)

$(TEST_Q8_AIR) $(TEST_METAL_BACKEND_AIR) $(TEST_ATTENTION_STORE_AIR) $(TEST_RMS_NORM_EPILOGUE_AIR): | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(METAL) $(TEST_METALFLAGS) -c $(filter %.metal,$^) -o $@

$(ENGINE_TEST_BUILD)/kernels/%.air: runtime/metal/kernels/%.metal \
		$(KERNEL_HEADERS) \
		| $(ENGINE_TEST_BUILD)
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(METAL) $(TEST_METALFLAGS) -c $< -o $@

# Production flags, not TEST_METALFLAGS: gguf-dequant checks the shipped
# dequantizer bitwise, and gguf-moe the production gate/up pass against the
# production down pass's expert tile, so they compile as production does
# (gguf-dequant's AIR does not depend on -O3 with metal 32023, but that of
# some kernels, moe_gguf's among them, does). The state codec's test kernel
# stores codes as the decode kernels do, under the fast math that may drop a
# NaN, and the NVFP4 codec's steps as the KV store and reads run them. The
# message gate's reference kernels compile as the engine compiled them while
# it ran them.
$(TEST_GGUF_DEQUANT_AIR): dev/tests/engine/gguf_dequant_test.metal
$(TEST_GGUF_MOE_AIR): dev/tests/engine/gguf_moe_test.metal
$(TEST_STATE_CODEC_AIR): dev/tests/engine/state_codec_test.metal
$(TEST_MESSAGE_GATE_AIR): dev/tests/engine/message_gate_test.metal dev/tests/engine/message_gate_reference.h
$(TEST_MIX_CONV_PRECISION_AIR): dev/tests/engine/mix_conv_precision_test.metal
$(TEST_KV_NVFP4_AIR): dev/tests/engine/kv_nvfp4_test.metal
$(TEST_GGUF_DEQUANT_AIR) $(TEST_GGUF_MOE_AIR) $(TEST_STATE_CODEC_AIR) $(TEST_MESSAGE_GATE_AIR) \
		$(TEST_MIX_CONV_PRECISION_AIR) $(TEST_KV_NVFP4_AIR): $(KERNEL_HEADERS) \
		| $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(METAL) $(PROD_METALFLAGS) -c $(filter %.metal,$^) -o $@

# Test libraries, each linked from the AIRs it lists.
$(TEST_GGUF_DEQUANT_LIB): $(TEST_GGUF_DEQUANT_AIR) $(TEST_RESIDENCY_AIR)
$(TEST_Q8_LIB): $(TEST_Q8_AIR) $(TEST_RESIDENCY_AIR)
$(TEST_Q8_ATTENTION_LIB): $(TEST_Q8_KERNEL_AIRS) $(TEST_ATTENTION_STORE_AIR)
$(TEST_METAL_BACKEND_LIB): $(TEST_METAL_BACKEND_AIR) $(TEST_RESIDENCY_AIR)
$(TEST_HOST_STEP_LIB): $(TEST_HOST_STEP_AIR)
# The production kernels and test kernels in one library, for the kernel
# tests that run test kernels between production dispatches:
# metal_backend_test.metal's copies, gguf_moe_test.metal's gate and up
# passes apart, state_codec_test.metal's decode fold codes,
# message_gate_test.metal's reference path and kv_nvfp4_test.metal's codec
# steps. It relinks whenever the production library does.
$(TEST_PRODUCTION_LIB): $(PRODUCTION_AIRS) $(TEST_METAL_BACKEND_AIR) $(TEST_GGUF_MOE_AIR) $(TEST_ATTENTION_STORE_AIR) \
		$(TEST_STATE_CODEC_AIR) $(TEST_MESSAGE_GATE_AIR) $(TEST_RMS_NORM_EPILOGUE_AIR) $(TEST_MIX_CONV_PRECISION_AIR) \
		$(TEST_KV_NVFP4_AIR) \
		$(LIB)

$(TEST_GGUF_DEQUANT_LIB) $(TEST_Q8_LIB) $(TEST_Q8_ATTENTION_LIB) $(TEST_METAL_BACKEND_LIB) \
		$(TEST_PRODUCTION_LIB) $(TEST_HOST_STEP_LIB):
	$(RUN_CONFIGURED) $(METALLIB) $(filter %.air,$^) -o $@

.PHONY: verify-build-identity
verify-build-identity: $(TARGET) $(BUILD_ID_HEADER) $(BUILD_ID_STAMP)
	$(BUILD_ID_PYTHON) $(BUILD_ID_SCRIPT) check --root . \
		--header $(BUILD_ID_HEADER) --stamp $(BUILD_ID_STAMP) \
		$(BUILD_ID_CONSTANT_ARGS) --binary $(TARGET)

# Metal kernel tests run with GPU-side bounds checking so a kernel that writes
# past host-sized scratch fails here instead of corrupting memory under the
# real model. (The API debug layer is not enabled: it misestimates the 32-row
# prefill kernels' threadgroup memory, which Metal itself reports as 32768.)
# The kernels that validation compiles to other values than they give without
# it run again without it: gguf-projection's af8g32 prefill, which only
# Apple9's compiles otherwise but every GPU runs again, as make tells no
# family apart, and the bitwise sections of the tests that have them.
# relative-attention runs again whole: its splits hand their partials and sums
# to the last of them through coherent memory and fences, which validation's
# instrumented code may order otherwise; without it they run as production
# runs them. runtime-resources and pressure-serving run without it alone: a
# start's memory audit holds Metal's own count of the process's memory to the
# backend's buffers and what it measured outside them, and validation adds
# memory of its own there (226 MB on a 10-core M4, 10% of the peak), which the
# audit has no account of.
METAL_TEST_ENV := MTL_SHADER_VALIDATION=1
test-engine: test-engine-cpu test-engine-metal

# test-engine-cpu runs every suite and fails at its end, naming each that
# failed, so that one run shows every failure instead of the first of 50.
# engine-sim, the slowest, runs last.
ENGINE_CPU_FAILED := $(ENGINE_TEST_BUILD)/test-engine-cpu.failed
ENGINE_CPU_STEP = @step() { echo "$$*"; "$$@" || echo "$$*" >> $(ENGINE_CPU_FAILED); }; step
test-engine-cpu: $(TEST_CPU_TARGETS) $(TEST_ATTENTION_SWEEP) $(TEST_BACKEND_BENCHMARK) $(TEST_DECODE_PROFILE) \
		$(TEST_TEACHER_LOGITS)
	@: > $(ENGINE_CPU_FAILED)
	$(ENGINE_CPU_STEP) $(TEST_SLOT_FILE)
	$(ENGINE_CPU_STEP) $(TEST_KV_SLOT_FORMAT)
	$(ENGINE_CPU_STEP) $(TEST_MOE_FORMATS)
	$(ENGINE_CPU_STEP) $(TEST_KV_PAGE_TIER_HOST)
	$(ENGINE_CPU_STEP) $(BUILD_ID_PYTHON) dev/tests/engine/run_mtp_dump.py $(TEST_MTP_DUMP)
	$(ENGINE_CPU_STEP) $(TEST_SPARSE_ROW_STORE)
	$(ENGINE_CPU_STEP) $(TEST_SSD_READERS)
	$(ENGINE_CPU_STEP) $(TEST_SLOT_RECYCLER)
	$(ENGINE_CPU_STEP) $(TEST_EXPERT_CHUNK_LAYOUT)
	$(ENGINE_CPU_STEP) $(TEST_VERIFY_BUDGET)
	$(ENGINE_CPU_STEP) $(TEST_LOOKUP_PROPOSALS) dev/tests/engine/lookup_replay_fixture.txt
	$(ENGINE_CPU_STEP) $(TEST_THINKING)
	$(ENGINE_CPU_STEP) $(TEST_CACHE_DIRECTORY)
	$(ENGINE_CPU_STEP) $(TEST_DISK_SPACE)
	$(ENGINE_CPU_STEP) $(TEST_LEGACY_WEIGHT_CACHE)
	$(ENGINE_CPU_STEP) $(TEST_VIDEO_FRAMES)
	$(ENGINE_CPU_STEP) $(BUILD_ID_PYTHON) dev/tests/engine/run_vision_preparation.py $(TEST_VISION_PREPARATION) $(WEIGHT_GOLDENS)
	$(ENGINE_CPU_STEP) $(TEST_SAFETENSORS_CHECKPOINT)
	$(ENGINE_CPU_STEP) $(TEST_MODEL_CONFIGURATION) $(MODEL_CONFIGS)
	$(ENGINE_CPU_STEP) $(TEST_FAMILY_VALUES) dev/tests/engine/family_values_golden.txt
	$(ENGINE_CPU_STEP) $(TEST_WEIGHT_SOURCE)
	$(ENGINE_CPU_STEP) $(TEST_GGUF_FILE)
	$(ENGINE_CPU_STEP) $(TEST_GGUF_REFERENCE) $(WEIGHT_GOLDENS) $(MLX_QUANTIZATION_FIXTURE)
	$(ENGINE_CPU_STEP) $(TEST_GGUF_PLANNER)
	$(ENGINE_CPU_STEP) $(TEST_GEMMA4_LOADER)
	$(ENGINE_CPU_STEP) $(TEST_GEMMA4_ATTENTION)
	$(ENGINE_CPU_STEP) $(TEST_GEMMA4_FFN)
	$(ENGINE_CPU_STEP) $(TEST_LINEAR_PLAN) --cpu
	$(ENGINE_CPU_STEP) /bin/sh dev/tests/attention_sweep_cli.sh $(TEST_ATTENTION_SWEEP)
	$(ENGINE_CPU_STEP) /bin/sh dev/tests/backend_benchmark_cli.sh $(TEST_BACKEND_BENCHMARK) $(MODEL_CONFIGS)
	$(ENGINE_CPU_STEP) $(TEST_EXPERT_ROUTING)
	$(ENGINE_CPU_STEP) /bin/sh dev/tests/decode_profile_cli.sh $(TEST_DECODE_PROFILE) $(MODEL_CONFIGS)
	$(ENGINE_CPU_STEP) /bin/sh dev/tests/teacher_logits_cli.sh $(TEST_TEACHER_LOGITS)
	$(ENGINE_CPU_STEP) $(TEST_OPERATOR_WORKSPACE)
	$(ENGINE_CPU_STEP) $(TEST_ANE_FFN_CALIBRATION)
	$(ENGINE_CPU_STEP) $(TEST_ANE_FFN_BREAKER)
	$(ENGINE_CPU_STEP) $(TEST_ANE_FFN_STARTUP)
	$(ENGINE_CPU_STEP) $(TEST_EXECUTION_PLANS)
	$(ENGINE_CPU_STEP) $(TEST_KERNEL_SELECTION) dev/tests/engine/kernel_selection_golden.txt
	$(ENGINE_CPU_STEP) $(TEST_MODEL_EXECUTION_PLANS)
	$(ENGINE_CPU_STEP) $(TEST_DRAFT_VOCABULARY)
	$(ENGINE_CPU_STEP) $(TEST_COMMAND_LIMITS)
	$(ENGINE_CPU_STEP) $(TEST_MEMORY_TEST)
	$(ENGINE_CPU_STEP) $(TEST_KV_PAGE_CACHE_TEST)
	$(ENGINE_CPU_STEP) $(TEST_ENGINE_CACHE_TEST)
	$(ENGINE_CPU_STEP) $(TEST_CACHE_PROPERTY)
	$(ENGINE_CPU_STEP) $(TEST_PERSISTENT_CACHE)
	$(ENGINE_CPU_STEP) $(TEST_DRAFT_CONTEXT_PLAN_TEST)
	$(ENGINE_CPU_STEP) $(TEST_RAGGED_SCHEDULER_TEST)
	$(ENGINE_CPU_STEP) $(TEST_MODEL_BOUNDARY_TEST)
	$(ENGINE_CPU_STEP) $(TEST_WEIGHT_RESIDENCY)
	$(ENGINE_CPU_STEP) $(TEST_FAKE_MEMORY)
	$(ENGINE_CPU_STEP) $(TEST_TIMING_PROFILE)
	$(ENGINE_CPU_STEP) $(TEST_ENGINE_TEST)
	$(ENGINE_CPU_STEP) $(TEST_ELASTIC_KV_TEST)
	$(ENGINE_CPU_STEP) $(TEST_PROTOCOL_TEST) dev/tests/engine/protocol_golden.txt
	$(ENGINE_CPU_STEP) $(TEST_NATIVE_LOOP_TEST)
	$(ENGINE_CPU_STEP) $(TEST_FD_TRANSPORT_TEST)
	$(ENGINE_CPU_STEP) $(TEST_BOOTSTRAP_TEST)
	$(ENGINE_CPU_STEP) $(TEST_NATIVE_ARGUMENTS_TEST) dev/tests/engine/native_command_golden.txt $(MODEL_CONFIGS)
	$(ENGINE_CPU_STEP) $(TEST_METRICS_TEST)
	$(ENGINE_CPU_STEP) $(TEST_MEMORY_AUDIT_TEST)
	$(ENGINE_CPU_STEP) $(TEST_MEMORY_GOVERNOR_TEST)
	$(ENGINE_CPU_STEP) $(TEST_MEMORY_LEDGER)
	$(ENGINE_CPU_STEP) $(TEST_STATUS_TEST) dev/tests/engine/status_golden.json dev/tests/engine/status_variants_golden.jsonl
	$(ENGINE_CPU_STEP) $(TEST_JSON_WRITER)
	$(ENGINE_CPU_STEP) $(TEST_Q8_CPU_TEST)
	$(ENGINE_CPU_STEP) $(TEST_ENGINE_SIM)
	@if [ -s $(ENGINE_CPU_FAILED) ]; then echo "test-engine-cpu failed:"; sed "s/^/  /" $(ENGINE_CPU_FAILED); exit 1; fi

test-engine-metal: $(TEST_METAL_TARGETS) $(TEST_GEMMA4_FFN)
	$(METAL_TEST_ENV) $(BUILD_ID_PYTHON) dev/tests/engine/run_draft_preparation.py $(TEST_DRAFT_PREPARATION) $(LIB) \
		$(WEIGHT_GOLDENS)
	$(METAL_TEST_ENV) $(TEST_GGUF_PREPARATION) $(LIB) $(WEIGHT_GOLDENS) $(MLX_QUANTIZATION_FIXTURE)
	$(METAL_TEST_ENV) $(TEST_GGUF_DEQUANT) $(TEST_GGUF_DEQUANT_LIB)
	$(METAL_TEST_ENV) $(TEST_GGUF_ROTATION) $(LIB)
	$(METAL_TEST_ENV) $(TEST_GGUF_PROJECTION) $(TEST_PRODUCTION_LIB)
	GGUF_PROJECTION_ONLY=prefill SPLASH_TEST_FORMATS=af8g32 $(TEST_GGUF_PROJECTION) $(TEST_PRODUCTION_LIB)
	$(METAL_TEST_ENV) $(TEST_TRELLIS) $(LIB)
	$(METAL_TEST_ENV) $(TEST_TRELLIS_LINEAR) $(LIB)
	$(METAL_TEST_ENV) $(TEST_TRELLIS_MOE) $(LIB)
	$(METAL_TEST_ENV) $(TEST_LORA_PROJECTION) $(LIB)
	$(METAL_TEST_ENV) $(TEST_LORA_PEFT) $(LIB)
	$(METAL_TEST_ENV) $(TEST_ANE_FFN) $(LIB) kernels
	$(TEST_ANE_FFN) $(LIB) split
	$(TEST_ANE_FFN) $(LIB) faults
	$(TEST_ANE_FFN) $(LIB) program
	$(METAL_TEST_ENV) $(TEST_ANE_ATTENTION) $(LIB)
	$(TEST_ANE_PROGRAM_FAULTS) $(LIB)
	$(METAL_TEST_ENV) $(TEST_GGUF_MOE) $(TEST_PRODUCTION_LIB)
	$(METAL_TEST_ENV) $(TEST_GGUF_MOE_E512) $(TEST_PRODUCTION_LIB)
	$(METAL_TEST_ENV) $(TEST_GGUF_MOE) $(TEST_PRODUCTION_LIB) chained-stress 1
	$(METAL_TEST_ENV) $(TEST_GGUF_MOE_E512) $(TEST_PRODUCTION_LIB) chained-stress 1
	$(METAL_TEST_ENV) $(TEST_GGUF_MOE_SIGMOID) $(TEST_PRODUCTION_LIB)
	$(METAL_TEST_ENV) $(TEST_GGUF_MOE_BIASED) $(TEST_PRODUCTION_LIB)
	$(METAL_TEST_ENV) $(TEST_GGUF_MOE_GEMMA) $(TEST_PRODUCTION_LIB)
	$(METAL_TEST_ENV) $(TEST_GGUF_MOE_GEMMA_N4_MASS) $(TEST_PRODUCTION_LIB)
	$(METAL_TEST_ENV) $(TEST_GGUF_MOE_GEMMA_N16_MASS) $(TEST_PRODUCTION_LIB)
	$(METAL_TEST_ENV) $(TEST_GEMMA4_FFN_METAL) $(LIB)
	$(TEST_GEMMA4_FFN) $(LIB)
	$(METAL_TEST_ENV) $(TEST_EXPERT_STORE) $(LIB)
	$(METAL_TEST_ENV) $(TEST_KV_BLOCK_CACHE) $(LIB)
	$(METAL_TEST_ENV) $(TEST_KV_HISTORY_STREAM) $(LIB)
	$(METAL_TEST_ENV) $(TEST_QWEN4_KERNELS) $(LIB)
	$(TEST_QWEN4_KERNELS) $(LIB) bitwise
	$(METAL_TEST_ENV) $(TEST_INKLING2_TARGET) $(LIB) dev/tests/fixtures/inkling2-target
	$(TEST_INKLING2_TARGET) $(LIB) dev/tests/fixtures/inkling2-target bitwise
	$(METAL_TEST_ENV) $(TEST_GEMMA4_DECODE) $(LIB)
	$(METAL_TEST_ENV) $(TEST_MUSE_GLIMMER_TARGET) $(LIB) dev/tests/fixtures/muse-glimmer-target
	$(TEST_MUSE_GLIMMER_TARGET) $(LIB) dev/tests/fixtures/muse-glimmer-target bitwise
	$(METAL_TEST_ENV) $(TEST_CONVOLUTION_MIX_KERNELS) $(TEST_PRODUCTION_LIB)
	$(TEST_CONVOLUTION_MIX_KERNELS) $(TEST_PRODUCTION_LIB) bitwise
	$(METAL_TEST_ENV) $(TEST_ATTENTION_PLAN) $(TEST_PRODUCTION_LIB)
	$(METAL_TEST_ENV) $(TEST_ATTENTION_VARIANTS) $(TEST_PRODUCTION_LIB)
	$(METAL_TEST_ENV) $(TEST_GEMMA4_ATTENTION_METAL) $(LIB)
	$(METAL_TEST_ENV) $(TEST_ATTENTION_VARIANTS_KV2) $(TEST_PRODUCTION_LIB)
	$(METAL_TEST_ENV) $(TEST_RELATIVE_ATTENTION) $(LIB)
	$(TEST_RELATIVE_ATTENTION) $(LIB)
	$(METAL_TEST_ENV) $(TEST_KERNEL_SELECTION) --library $(LIB) dev/tests/engine/kernel_selection_golden.txt
	$(METAL_TEST_ENV) $(TEST_ROPE_TABLES) $(LIB)
	$(METAL_TEST_ENV) $(TEST_NORMALIZATION) $(LIB)
	$(METAL_TEST_ENV) $(TEST_LINEAR_PLAN) $(LIB)
	$(TEST_RESOURCES_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_KV_PAGE_TIER_TEST) $(TEST_METAL_BACKEND_LIB)
	$(METAL_TEST_ENV) $(TEST_MODEL_LOADING_TEST) $(TEST_METAL_BACKEND_LIB) $(LIB)
	$(METAL_TEST_ENV) $(TEST_QWEN_STATE_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_Q8_METAL_TEST) $(TEST_Q8_LIB)
	$(METAL_TEST_ENV) $(TEST_Q8_STORAGE_TEST) $(TEST_METAL_BACKEND_LIB)
	$(METAL_TEST_ENV) $(TEST_Q8_ATTENTION_TEST) $(TEST_Q8_ATTENTION_LIB)
	$(METAL_TEST_ENV) $(TEST_Q8_PREFILL_TEST) $(TEST_Q8_ATTENTION_LIB)
	$(METAL_TEST_ENV) $(TEST_GDN_METAL_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_STATE_CODEC_TEST) $(TEST_PRODUCTION_LIB)
	$(METAL_TEST_ENV) $(TEST_DFLASH_BATCH_CONTROL_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_DRAFT_ATTENTION_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_GDN_DECODE_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_DRAFT_SELECTOR_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_DRAFT_HEAD_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_TARGET_SAMPLING_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_TARGET_SAMPLING_WIDE_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_VISION_METAL_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_DENSE_ATTENTION_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_DENSE_LINEAR_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_INKLING_VISION_METAL_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_MUSE_GLIMMER_VISION_METAL_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_MUSE_GLIMMER_IMAGE_ROWS) $(LIB)
	$(METAL_TEST_ENV) $(TEST_METAL_BACKEND_TEST) $(TEST_METAL_BACKEND_LIB)
	$(METAL_TEST_ENV) $(TEST_HANDOFF_TEST) $(TEST_METAL_BACKEND_LIB)
	$(TEST_PRESSURE_SERVING) $(LIB)

.PHONY: test-real test-vision-real
# Select by the installed family's vision weights. Muse has separate
# references for the INT4 and BF16 towers, each with a -video companion.
# Nothing is printed when the installation serves no vision (vision_format
# none: --language-only, or a GGUF without an mmproj). vision-encoder runs
# twice on each: under shader validation, where it holds the fp32 parity on
# real shapes and compares no embedding digests (validation compiles the
# shaders to other bits), and without it, where it compares the fixture's
# pinned digests too.
# ORACLE_ARGS: options every run of the runtime oracle takes besides its own,
# as the oracle takes them (model_runtime_oracle_test.mm), an option given
# twice taking its later value. A block-sparse target's spill check runs in
# each but the last: by default, with two staging buffers, and at 32K tokens
# with the cache's default window, so a --spill-tokens here replaces the
# size of each. The last checks a branched lane's path against the
# same step with its tree's other rows replaced, and on a target whose expert
# tiles follow their routes the states captured inside commands, on a backend
# that runs every expert tile on the staged tile (--siblings-only). Each stops
# before its prompts, naming what fits, where the memory
# plan's limit leaves less than it holds beside the weights: up to 4.3 GB
# for Qwen3.8-Flash-Next's default checks, and 5.9 GB for its 32K check (on
# the 24 GB M6, 11-02: the spill runtime's arenas 2.27 GB, four FP32 lane
# states 1.11 GB, 17 Full extents 1.84 GB, the hot block cache's floor for
# two lanes 0.61 GB, Index extents and staging). On a 24 GB Mac every run
# takes ORACLE_ARGS="--expert-memory 6656M --ple-memory 237M", or
# "--expert-memory 5632M --ple-memory 237M" where the installation serves
# vision, whose default checks alone fit only up to about 7700M of experts
# (docs/validate.md). Without --ple-memory the oracle loads
# Qwen3.8-Flash-Next's PLE table whole (the weights then need 37555 MiB, M6
# 11-03) where splash serve streams it; 237M is the row cache splash serve
# gives it on the M6. Qwen4-35B-A3B's runs take --ple-memory 198M, about the
# row cache splash serve gives its 10986 MiB table (199 MiB, docs/validate.md).
ORACLE_ARGS ?=
# The lanes of the oracle's batched and sibling runs: by default eight, the
# most a step holds on the decode tiles; up to the runtime's 64 where the
# Mac's memory holds them, the checks of branched and sibling paths running
# the widths up to 32, where a step holds a verify block a lane.
ORACLE_LANES ?= 8
VISION_FIXTURE_FAMILY := from dev.tools.vision_reference import fixture_family; \
	from pathlib import Path; import sys; print(fixture_family(Path(sys.argv[1])))
test-vision-real: preflight $(TARGET) $(TEST_VISION_ENCODER_TEST) $(LIB)
	family=$$($(PYTHON) -c '$(VISION_FIXTURE_FAMILY)' "$(MODEL_ROOT)") && \
		if test -n "$$family"; then \
			own=dev/tests/fixtures/vision-parity/$$family; \
			for fixture in $$own $$(test -d $$own-video && echo $$own-video); do \
				$(METAL_TEST_ENV) $(TEST_VISION_ENCODER_TEST) $(LIB) "$(MODEL_ROOT)" "$$fixture" && \
				$(TEST_VISION_ENCODER_TEST) $(LIB) "$(MODEL_ROOT)" "$$fixture" || exit 1; \
			done; \
		else echo "vision parity: skipped, the installation serves text only"; fi

test-real: test-vision-real $(TEST_MODEL_RUNTIME_ORACLE)
	$(TEST_MODEL_RUNTIME_ORACLE) $(LIB) "$(MODEL_ROOT)" --ane-ffn-share 0 $(ORACLE_ARGS)
	$(TEST_MODEL_RUNTIME_ORACLE) $(LIB) "$(MODEL_ROOT)" --ane-ffn-share 0 --state-format bf16 \
		--spill-buffers 2 $(ORACLE_ARGS)
	$(TEST_MODEL_RUNTIME_ORACLE) $(LIB) "$(MODEL_ROOT)" --spill-tokens 32768 --spill-window 64 $(ORACLE_ARGS)
	$(TEST_MODEL_RUNTIME_ORACLE) $(LIB) "$(MODEL_ROOT)" --ane-ffn-share 0 --lanes $(ORACLE_LANES) $(ORACLE_ARGS)
	$(TEST_MODEL_RUNTIME_ORACLE) $(LIB) "$(MODEL_ROOT)" --ane-ffn-share 0 --lanes $(ORACLE_LANES) --siblings-only \
		$(ORACLE_ARGS)

.PHONY: benchmark-backend \
	benchmark-decode-profile benchmark-attention-sweep benchmark-graph-encode \
	benchmark-gguf-projection benchmark-gguf-moe teacher-logits
# decode-profile replays the installed model's prefill and decode commands as
# separate dispatches; DECODE_PROFILE_ARGS passes --prompt-tokens/--cycles,
# or --images HxW[,HxW...] for the vision encoder on synthetic images. A text
# profile's chat requests go in the model's own tokens: chat_prompts renders
# them with its tokenizer and chat template and gives --chat-tokens, the file
# DECODE_PROFILE_CHAT_TOKENS, where they are not the built-in ones (another
# family's than Qwen's or Flint's).
DECODE_PROFILE_CHAT_TOKENS := $(ENGINE_TEST_BUILD)/decode-profile-chat-tokens.txt
benchmark-decode-profile: preflight $(TARGET) $(TEST_DECODE_PROFILE) $(LIB)
	chat_tokens=$$($(if $(filter --images,$(DECODE_PROFILE_ARGS)),true,$(PYTHON) -m dev.benchmarks.chat_prompts \
		decode-profile "$(MODEL_ROOT)" $(DECODE_PROFILE_CHAT_TOKENS))) && \
		$(TEST_DECODE_PROFILE) $(LIB) "$(MODEL_ROOT)" $$chat_tokens $(DECODE_PROFILE_ARGS)

# The installed model's teacher-forced logits over windows of a token-id file,
# for parity checks against another engine; TEACHER_LOGITS_ARGS passes
# TOKENS OUTPUT --window END:ROWS [...] and the runtime options
# (dev/benchmarks/teacher_logits.mm).
teacher-logits: preflight $(TARGET) $(TEST_TEACHER_LOGITS) $(LIB)
	$(TEST_TEACHER_LOGITS) $(LIB) "$(MODEL_ROOT)" $(TEACHER_LOGITS_ARGS)

# Attention kernels alone on one layer of synthetic Q8 history across cache
# lengths; ATTENTION_SWEEP_ARGS passes --histories/--shapes/--lanes/--repeat.
benchmark-attention-sweep: $(TEST_ATTENTION_SWEEP) $(LIB)
	$(TEST_ATTENTION_SWEEP) $(LIB) $(ATTENTION_SWEEP_ARGS)

# The host side of a command, weight-free: building a CommandGraph by the
# dispatch's binding count, submitting it and freeing it, and a decode
# arena's batch views; GRAPH_ENCODE_ARGS passes --dispatches/--repeat.
benchmark-graph-encode: $(TEST_GRAPH_ENCODE_BENCHMARK) $(TEST_METAL_BACKEND_LIB)
	$(TEST_GRAPH_ENCODE_BENCHMARK) $(TEST_METAL_BACKEND_LIB) $(GRAPH_ENCODE_ARGS)

# One GGUF projection on both decode tiles at every lane count and K split
# (the split tiers of runtime/ops/LinearGguf.cpp), or with prefill=R[,R...]
# on the bf16 prefill tile at each chunk of R rows; the float formats
# float-bf16 and float-f32 time the float projection on both float tiles.
# GGUF_PROJECTION_ARGS passes <fmt[+fmt+fmt]> <N[+N+N]> <K>
# [none|residual|gateup] [rounds] [prefill=R[,R...]|rows=R[,R...]].
GGUF_PROJECTION_ARGS ?= q4k 5120 8192
benchmark-gguf-projection: $(TEST_GGUF_PROJECTION_BENCHMARK) $(LIB)
	$(TEST_GGUF_PROJECTION_BENCHMARK) $(LIB) $(GGUF_PROJECTION_ARGS)

# One MoE layer in GGUF formats, on the device's plans (ops/MoE.cpp);
# GGUF_MOE_ARGS passes [35b|flash-next|flint|HxIxExK] [rounds] [gate/up format]
# [down format] [shared format] (35b, q4k q5k q80 by default), or repack
# [rounds] for the expert repack.
benchmark-gguf-moe: $(TEST_GGUF_MOE_BENCHMARK) $(LIB)
	$(TEST_GGUF_MOE_BENCHMARK) $(LIB) $(GGUF_MOE_ARGS)

benchmark-backend: preflight $(TARGET) $(TEST_BACKEND_BENCHMARK) $(LIB)
	$(TEST_BACKEND_BENCHMARK) $(LIB) "$(MODEL_ROOT)"

# CPU tests that also run under the sanitizers: each is built three times
# from the same sources, once as the CPU tests above are and once under each
# sanitizer, or twice for a test that starts no thread, which runs under ASan
# alone.
$(TEST_SLOT_FILE) $(TEST_SLOT_FILE_ASAN) $(TEST_SLOT_FILE_TSAN): \
		runtime/model/SlotFile.cpp runtime/model/SsdReaders.cpp dev/tests/engine/slot_file_test.cpp
$(TEST_KV_SLOT_FORMAT) $(TEST_KV_SLOT_FORMAT_ASAN): \
		runtime/ops/KvSlotFormat.cpp dev/tests/engine/kv_slot_format_test.cpp
$(TEST_MOE_FORMATS) $(TEST_MOE_FORMATS_ASAN): \
		runtime/ops/KernelSelection.cpp dev/tests/engine/moe_formats_test.cpp
$(TEST_KV_PAGE_TIER_HOST) $(TEST_KV_PAGE_TIER_HOST_ASAN) $(TEST_KV_PAGE_TIER_HOST_TSAN): \
		runtime/ops/KvSlotFormat.cpp runtime/model/SlotFile.cpp runtime/model/SsdReaders.cpp \
		runtime/model/KvCopyRead.cpp dev/tests/engine/kv_page_tier_host_test.cpp
$(TEST_MTP_DUMP): runtime/model/MtpDump.cpp dev/tests/engine/mtp_dump_test.cpp
$(TEST_DISK_SPACE) $(TEST_DISK_SPACE_ASAN) $(TEST_DISK_SPACE_TSAN): \
		runtime/engine/DiskSpace.cpp runtime/engine/CacheDirectory.cpp \
		runtime/model/SlotFile.cpp runtime/model/SsdReaders.cpp dev/tests/engine/disk_space_test.cpp
$(TEST_CACHE_DIRECTORY) $(TEST_CACHE_DIRECTORY_ASAN) $(TEST_CACHE_DIRECTORY_TSAN): \
		runtime/engine/CacheDirectory.cpp dev/tests/engine/cache_directory_test.cpp
$(TEST_SPARSE_ROW_STORE) $(TEST_SPARSE_ROW_STORE_ASAN) $(TEST_SPARSE_ROW_STORE_TSAN): \
		runtime/model/SparseRowStore.cpp runtime/model/SsdReaders.cpp runtime/model/WeightSource.cpp \
		dev/tests/engine/sparse_row_store_test.cpp
$(TEST_SSD_READERS) $(TEST_SSD_READERS_ASAN) $(TEST_SSD_READERS_TSAN): \
		runtime/model/SsdReaders.cpp dev/tests/engine/ssd_readers_test.cpp
$(TEST_ELASTIC_KV_TEST) $(TEST_ELASTIC_KV_ASAN) $(TEST_ELASTIC_KV_TSAN): \
		runtime/engine/KvPool.cpp dev/tests/engine/elastic_kv_pool_test.cpp
$(TEST_SLOT_RECYCLER) $(TEST_SLOT_RECYCLER_ASAN) $(TEST_SLOT_RECYCLER_TSAN): \
		runtime/model/SlotRecycler.cpp dev/tests/engine/slot_recycler_test.cpp
$(TEST_PERSISTENT_CACHE) $(TEST_PERSISTENT_CACHE_ASAN) $(TEST_PERSISTENT_CACHE_TSAN): \
		$(CACHE_SOURCES) runtime/engine/MemoryLedger.cpp runtime/model/SlotFile.cpp \
		dev/tests/engine/persistent_cache_test.cpp
$(TEST_ENGINE_CACHE_TEST) $(TEST_ENGINE_CACHE_ASAN) $(TEST_ENGINE_CACHE_TSAN): \
		$(CACHE_SOURCES) runtime/engine/MemoryLedger.cpp runtime/model/SlotFile.cpp \
		dev/tests/engine/engine_cache_test.cpp
$(TEST_CACHE_PROPERTY) $(TEST_CACHE_PROPERTY_ASAN) $(TEST_CACHE_PROPERTY_TSAN): \
		$(CACHE_SOURCES) runtime/engine/MemoryLedger.cpp runtime/model/SlotFile.cpp \
		dev/tests/engine/cache_property_test.cpp
$(TEST_PROTOCOL_TEST) $(TEST_PROTOCOL_ASAN) $(TEST_PROTOCOL_TSAN): \
		runtime/engine/Protocol.cpp dev/tests/engine/ProtocolPeer.cpp \
		dev/tests/engine/protocol_test.cpp
$(TEST_ENGINE_TEST) $(TEST_ENGINE_ASAN) $(TEST_ENGINE_TSAN): \
		$(BACKEND_CONTROL_SOURCES) \
		runtime/engine/MemoryGovernor.cpp \
		runtime/engine/MemoryLedger.cpp runtime/model/SlotFile.cpp \
		dev/benchmarks/PrefillWork.hpp \
		dev/tests/engine/engine_requests_test.cpp dev/tests/engine/engine_checkpoints_test.cpp \
		dev/tests/engine/engine_commands_test.cpp dev/tests/engine/engine_memory_test.cpp \
		dev/tests/engine/engine_spill_test.cpp dev/tests/engine/engine_disk_test.cpp \
		dev/tests/engine/engine_memory_rules_test.cpp dev/tests/engine/engine_release_property_test.cpp \
		dev/tests/engine/TimingProfile.cpp dev/tests/engine/engine_test_main.cpp
$(TEST_RAGGED_SCHEDULER_TEST) $(TEST_RAGGED_SCHEDULER_ASAN) $(TEST_RAGGED_SCHEDULER_TSAN): \
		runtime/engine/Scheduler.cpp \
		dev/tests/engine/TimingProfile.cpp dev/tests/engine/ragged_scheduler_test.cpp
$(TEST_MODEL_BOUNDARY_TEST) $(TEST_MODEL_BOUNDARY_ASAN) $(TEST_MODEL_BOUNDARY_TSAN): \
		dev/tests/engine/model_boundary_test.cpp
$(TEST_WEIGHT_RESIDENCY): runtime/engine/WeightResidency.cpp dev/tests/engine/weight_residency_test.cpp
$(TEST_FAKE_MEMORY) $(TEST_FAKE_MEMORY_ASAN) $(TEST_FAKE_MEMORY_TSAN): \
		$(NATIVE_RUNTIME_SOURCES) \
		runtime/engine/MemoryGovernor.cpp runtime/engine/MemoryControl.cpp runtime/engine/MemoryLedger.cpp \
		dev/tests/engine/ProtocolPeer.cpp dev/tests/engine/fake_memory_test.cpp
$(TEST_TIMING_PROFILE) $(TEST_TIMING_PROFILE_ASAN) $(TEST_TIMING_PROFILE_TSAN): \
		$(BACKEND_CONTROL_SOURCES) \
		runtime/engine/MemoryGovernor.cpp runtime/engine/MemoryLedger.cpp \
		dev/tests/engine/TimingProfile.cpp dev/tests/engine/timing_profile_test.cpp
$(TEST_FD_TRANSPORT_TEST) $(TEST_FD_TRANSPORT_ASAN) $(TEST_FD_TRANSPORT_TSAN): \
		$(NATIVE_RUNTIME_SOURCES) \
		runtime/engine/MemoryGovernor.cpp runtime/engine/MemoryLedger.cpp \
		runtime/engine/FdTransport.cpp dev/tests/engine/metal_stand_in.cpp \
		dev/tests/engine/ProtocolPeer.cpp \
		dev/tests/engine/native_fd_transport_test.cpp
$(TEST_NATIVE_LOOP_TEST) $(TEST_NATIVE_LOOP_ASAN) $(TEST_NATIVE_LOOP_TSAN): \
		$(NATIVE_RUNTIME_SOURCES) \
		runtime/engine/MemoryGovernor.cpp runtime/engine/MemoryControl.cpp \
		runtime/engine/MemoryLedger.cpp \
		dev/tests/engine/ProtocolPeer.cpp \
		dev/tests/engine/native_loop_wire_test.cpp dev/tests/engine/native_loop_weights_test.cpp \
		dev/tests/engine/native_loop_memory_test.cpp dev/tests/engine/native_loop_test_main.cpp
$(TEST_ENGINE_SIM) $(TEST_ENGINE_SIM_ASAN) $(TEST_ENGINE_SIM_TSAN): \
		$(NATIVE_RUNTIME_SOURCES) \
		runtime/engine/MemoryGovernor.cpp runtime/engine/MemoryControl.cpp \
		runtime/engine/MemoryLedger.cpp \
		dev/tests/engine/ProtocolPeer.cpp dev/tests/engine/TimingProfile.cpp \
		dev/tests/engine/engine_sim_test.cpp
$(TEST_ANE_FFN_CALIBRATION) $(TEST_ANE_FFN_CALIBRATION_ASAN) $(TEST_ANE_FFN_CALIBRATION_TSAN): \
		runtime/ops/AneFfnCalibration.cpp dev/tests/engine/ane_ffn_calibration_test.cpp
$(TEST_ANE_FFN_BREAKER) $(TEST_ANE_FFN_BREAKER_ASAN): \
		runtime/ops/AneFfnCalibration.cpp dev/tests/engine/ane_ffn_breaker_test.cpp
$(TEST_MEMORY_TEST) $(TEST_MEMORY_PLAN_ASAN): runtime/metal/DeviceCapabilities.cpp \
		runtime/engine/MemoryPlan.cpp runtime/engine/StreamedMemoryPlan.cpp \
		dev/tests/engine/engine_memory_plan_test.cpp
$(TEST_MEMORY_AUDIT_TEST) $(TEST_MEMORY_AUDIT_ASAN): runtime/metal/DeviceCapabilities.cpp \
		runtime/engine/MemoryPlan.cpp runtime/engine/MemoryAudit.cpp \
		dev/tests/engine/memory_audit_test.cpp
$(TEST_STATUS_TEST) $(TEST_STATUS_ASAN): runtime/metal/DeviceCapabilities.cpp \
		runtime/engine/MemoryPlan.cpp runtime/engine/MemoryAudit.cpp \
		runtime/engine/Status.cpp \
		dev/tests/engine/runtime_status_test.cpp
$(TEST_JSON_WRITER) $(TEST_JSON_WRITER_ASAN): dev/tests/engine/json_writer_test.cpp

$(filter %-asan-ubsan,$(SANITIZER_CONFIG_TARGETS)): SANITIZERS := address,undefined
$(filter %-tsan,$(SANITIZER_CONFIG_TARGETS)): SANITIZERS := thread
$(SANITIZER_CONFIG_TARGETS): | $(ENGINE_SANITIZER_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_SANITIZER_CXXFLAGS) -fsanitize=$(SANITIZERS) \
		$(TEST_INPUTS) -o $@

.PHONY: test-sanitizers test-sanitizers-asan test-sanitizers-tsan test-sanitizers-engine-sim-tsan \
	test-sanitizers-engine-sim-tsan-apart test-sanitizers-engine-sim-tsan-rest \
	test-sanitizers-cache-property-tsan $(addprefix test-sanitizers-cache-property-,\
	$(foreach test,runs take take-used,asan-$(test) tsan-$(test)))
ASAN_TEST_ENV := ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 \
	UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
TSAN_TEST_ENV := TSAN_OPTIONS=halt_on_error=1
# engine-sim under the sanitizers runs every scenario but those too long for
# them: testRegrowthAfterABurstTakesOnlyCacheThatFreesNow runs past 5 minutes
# under ThreadSanitizer, and testChurnKeepsItsBoundsWhereLanesConvert's 12
# churns take about 2 each there, where each of the others takes at most 2.
# test-engine-cpu runs every scenario.
ENGINE_SIM_SANITIZER_SKIPPED := sim/testRegrowthAfterABurstTakesOnlyCacheThatFreesNow \
	sim/testChurnKeepsItsBoundsWhereLanesConvert
# The names of sim binary $(1)'s scenarios but the skipped ones and those
# $(2) names, for --filter.
engine_sim_sanitizer_scenarios = "$$($(1) --list | grep -v -x -F $(foreach name,$(ENGINE_SIM_SANITIZER_SKIPPED) $(2),-e $(name)) | paste -s -d , -)"
# test-sanitizers runs the CPU tests that start threads under AddressSanitizer
# with UndefinedBehavior (test-sanitizers-asan) and under ThreadSanitizer
# (test-sanitizers-tsan), the two longest runs under ThreadSanitizer in parts
# of their own (test-sanitizers-engine-sim-tsan and
# test-sanitizers-cache-property-tsan). Each part builds only what it runs, so
# hosted CI runs the four on runners of their own beside one another; and the
# longest runs split, to run beside one another under make -j: cache-property's
# three tests (a third of its time each) and, under ThreadSanitizer,
# engine-sim's longest scenario (more than half its time) and the rest. Each
# part takes at most 10 minutes there, where the 54 minutes of tests ran one
# after another (12-02).
SANITIZER_TSAN_ALONE := $(TEST_ENGINE_SIM_TSAN) $(TEST_CACHE_PROPERTY_TSAN)
CACHE_PROPERTY_ASAN_TESTS := $(addprefix test-sanitizers-cache-property-asan-,runs take take-used)
test-sanitizers: test-sanitizers-asan test-sanitizers-tsan test-sanitizers-engine-sim-tsan \
	test-sanitizers-cache-property-tsan

test-sanitizers-asan: $(filter %-asan-ubsan,$(SANITIZER_CONFIG_TARGETS)) \
	$(CACHE_PROPERTY_ASAN_TESTS)
	$(ASAN_TEST_ENV) $(TEST_SLOT_FILE_ASAN)
	$(ASAN_TEST_ENV) $(TEST_KV_SLOT_FORMAT_ASAN)
	$(ASAN_TEST_ENV) $(TEST_MOE_FORMATS_ASAN)
	$(ASAN_TEST_ENV) $(TEST_KV_PAGE_TIER_HOST_ASAN)
	$(ASAN_TEST_ENV) $(TEST_DISK_SPACE_ASAN)
	$(ASAN_TEST_ENV) $(TEST_CACHE_DIRECTORY_ASAN)
	$(ASAN_TEST_ENV) $(TEST_PERSISTENT_CACHE_ASAN)
	$(ASAN_TEST_ENV) $(TEST_ENGINE_CACHE_ASAN)
	$(ASAN_TEST_ENV) $(TEST_PROTOCOL_ASAN) dev/tests/engine/protocol_golden.txt
	$(ASAN_TEST_ENV) $(TEST_ENGINE_ASAN)
	$(ASAN_TEST_ENV) $(TEST_RAGGED_SCHEDULER_ASAN)
	$(ASAN_TEST_ENV) $(TEST_MODEL_BOUNDARY_ASAN)
	$(ASAN_TEST_ENV) $(TEST_FAKE_MEMORY_ASAN)
	$(ASAN_TEST_ENV) $(TEST_TIMING_PROFILE_ASAN)
	$(ASAN_TEST_ENV) $(TEST_FD_TRANSPORT_ASAN)
	$(ASAN_TEST_ENV) $(TEST_NATIVE_LOOP_ASAN)
	$(ASAN_TEST_ENV) $(TEST_ENGINE_SIM_ASAN) --filter $(call engine_sim_sanitizer_scenarios,$(TEST_ENGINE_SIM_ASAN))
	$(ASAN_TEST_ENV) $(TEST_ANE_FFN_CALIBRATION_ASAN)
	$(ASAN_TEST_ENV) $(TEST_ANE_FFN_BREAKER_ASAN)
	$(ASAN_TEST_ENV) $(TEST_SPARSE_ROW_STORE_ASAN)
	$(ASAN_TEST_ENV) $(TEST_SSD_READERS_ASAN)
	$(ASAN_TEST_ENV) $(TEST_ELASTIC_KV_ASAN)
	$(ASAN_TEST_ENV) $(TEST_SLOT_RECYCLER_ASAN)
	$(ASAN_TEST_ENV) $(TEST_MEMORY_PLAN_ASAN)
	$(ASAN_TEST_ENV) $(TEST_MEMORY_AUDIT_ASAN)
	$(ASAN_TEST_ENV) $(TEST_STATUS_ASAN) dev/tests/engine/status_golden.json dev/tests/engine/status_variants_golden.jsonl
	$(ASAN_TEST_ENV) $(TEST_JSON_WRITER_ASAN)
	$(ASAN_TEST_ENV) $(TEST_MEMORY_LEDGER_ASAN)

test-sanitizers-tsan: $(filter-out $(SANITIZER_TSAN_ALONE),$(filter %-tsan,$(SANITIZER_CONFIG_TARGETS)))
	$(TSAN_TEST_ENV) $(TEST_SLOT_FILE_TSAN)
	$(TSAN_TEST_ENV) $(TEST_KV_PAGE_TIER_HOST_TSAN)
	$(TSAN_TEST_ENV) $(TEST_DISK_SPACE_TSAN)
	$(TSAN_TEST_ENV) $(TEST_CACHE_DIRECTORY_TSAN)
	$(TSAN_TEST_ENV) $(TEST_PERSISTENT_CACHE_TSAN)
	$(TSAN_TEST_ENV) $(TEST_ENGINE_CACHE_TSAN)
	$(TSAN_TEST_ENV) $(TEST_PROTOCOL_TSAN) dev/tests/engine/protocol_golden.txt
	$(TSAN_TEST_ENV) $(TEST_ENGINE_TSAN)
	$(TSAN_TEST_ENV) $(TEST_RAGGED_SCHEDULER_TSAN)
	$(TSAN_TEST_ENV) $(TEST_MODEL_BOUNDARY_TSAN)
	$(TSAN_TEST_ENV) $(TEST_FAKE_MEMORY_TSAN)
	$(TSAN_TEST_ENV) $(TEST_TIMING_PROFILE_TSAN)
	$(TSAN_TEST_ENV) $(TEST_FD_TRANSPORT_TSAN)
	$(TSAN_TEST_ENV) $(TEST_NATIVE_LOOP_TSAN)
	$(TSAN_TEST_ENV) $(TEST_ANE_FFN_CALIBRATION_TSAN)
	$(TSAN_TEST_ENV) $(TEST_SPARSE_ROW_STORE_TSAN)
	$(TSAN_TEST_ENV) $(TEST_SSD_READERS_TSAN)
	$(TSAN_TEST_ENV) $(TEST_ELASTIC_KV_TSAN)
	$(TSAN_TEST_ENV) $(TEST_SLOT_RECYCLER_TSAN)

# A renamed scenario fails the run of the old name, which then runs none.
ENGINE_SIM_TSAN_APART := sim/testRandomSchedulesWithReleasesEndAsWithoutThem
test-sanitizers-engine-sim-tsan: test-sanitizers-engine-sim-tsan-apart \
	test-sanitizers-engine-sim-tsan-rest
test-sanitizers-engine-sim-tsan-apart: $(TEST_ENGINE_SIM_TSAN)
	$(TSAN_TEST_ENV) $(TEST_ENGINE_SIM_TSAN) --filter $(ENGINE_SIM_TSAN_APART)
test-sanitizers-engine-sim-tsan-rest: $(TEST_ENGINE_SIM_TSAN)
	$(TSAN_TEST_ENV) $(TEST_ENGINE_SIM_TSAN) \
		--filter $(call engine_sim_sanitizer_scenarios,$(TEST_ENGINE_SIM_TSAN),$(ENGINE_SIM_TSAN_APART))

$(CACHE_PROPERTY_ASAN_TESTS): test-sanitizers-cache-property-asan-%: $(TEST_CACHE_PROPERTY_ASAN)
	$(ASAN_TEST_ENV) $(TEST_CACHE_PROPERTY_ASAN) $*
CACHE_PROPERTY_TSAN_TESTS := $(addprefix test-sanitizers-cache-property-tsan-,runs take take-used)
test-sanitizers-cache-property-tsan: $(CACHE_PROPERTY_TSAN_TESTS)
$(CACHE_PROPERTY_TSAN_TESTS): test-sanitizers-cache-property-tsan-%: $(TEST_CACHE_PROPERTY_TSAN)
	$(TSAN_TEST_ENV) $(TEST_CACHE_PROPERTY_TSAN) $*

# The Metal tests of the backend, whose host-step runner shares each command's
# steps with the thread that encodes it (its behaviour tests: its latency
# tests bound the runner's times on the wall clock, which ThreadSanitizer
# lengthens), of the components whose host steps share their state with the
# engine thread and the SSD readers, the hot block cache, the history stream
# and the expert store, and of the KV tier, whose SSD readers find a block's
# extents beside the engine thread's allocations and releases, under
# ThreadSanitizer on a Mac with a GPU: the engine library and the tests built
# with it, and their metallibs, in a build of their own (the builds above link
# no framework), and what it cannot see inside Metal suppressed
# (metal_tsan_suppressions.txt). check-native-metal runs it.
METAL_TSAN_BUILD := $(BUILD)/metal-tsan
METAL_TSAN_CXXFLAGS := $(ENGINE_SANITIZER_CXXFLAGS) -fsanitize=thread
METAL_TSAN_TEST_ENV := $(TSAN_TEST_ENV):suppressions=dev/tests/engine/metal_tsan_suppressions.txt
.PHONY: test-sanitizers-metal
test-sanitizers-metal:
	$(MAKE) --no-print-directory -f "$(SPLASH_MAKEFILE)" BUILD=$(METAL_TSAN_BUILD) \
		ENGINE_CXXFLAGS='$(METAL_TSAN_CXXFLAGS)' ENGINE_TEST_CXXFLAGS='$(METAL_TSAN_CXXFLAGS)' \
		$(METAL_TSAN_BUILD)/splash.metallib $(METAL_TSAN_BUILD)/host-step.metallib \
		$(METAL_TSAN_BUILD)/engine-tests/kv-block-cache $(METAL_TSAN_BUILD)/engine-tests/kv-history-stream \
		$(METAL_TSAN_BUILD)/engine-tests/expert-store $(METAL_TSAN_BUILD)/engine-tests/metal-backend \
		$(METAL_TSAN_BUILD)/engine-tests/kv-page-tier \
		$(METAL_TSAN_BUILD)/engine-tests/metal-backend.metallib $(METAL_TSAN_BUILD)/engine-tests/host-step.metallib
	$(METAL_TSAN_TEST_ENV) $(METAL_TSAN_BUILD)/engine-tests/kv-block-cache $(METAL_TSAN_BUILD)/splash.metallib
	$(METAL_TSAN_TEST_ENV) $(METAL_TSAN_BUILD)/engine-tests/kv-history-stream $(METAL_TSAN_BUILD)/splash.metallib
	$(METAL_TSAN_TEST_ENV) $(METAL_TSAN_BUILD)/engine-tests/expert-store $(METAL_TSAN_BUILD)/splash.metallib
	$(METAL_TSAN_TEST_ENV) $(METAL_TSAN_BUILD)/engine-tests/kv-page-tier \
		$(METAL_TSAN_BUILD)/engine-tests/metal-backend.metallib
	$(METAL_TSAN_TEST_ENV) $(METAL_TSAN_BUILD)/engine-tests/metal-backend \
		$(METAL_TSAN_BUILD)/engine-tests/metal-backend.metallib --filter behaviour/
