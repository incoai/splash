# The native tests, benchmarks and tools, built in $T. Each is named once in a list and once with its inputs; how it
# compiles, and that a test runs, follows from the list.
T := $(BUILD)/engine-tests
ENGINE_TEST_CXXFLAGS := $(ENGINE_OBJCXXFLAGS) -Idev
# What this file's rules build records its digest beside production's C++ configuration.
TEST_CONFIG_DIGEST := $(call digest,$(CONFIG_DIGEST)|$(ENGINE_TEST_CXXFLAGS)|$(shell shasum -a 256 dev/native.mk))

# The control plane's tests, which run under the sanitizers too.
CONTROL_PLANE_TESTS := kv-slot-format moe-formats ane-ffn-breaker engine-memory-plan memory-audit memory-ledger \
	runtime-status json-writer slot-file kv-page-tier-host sparse-row-store ssd-readers slot-recycler cache-directory \
	disk-space engine-cache persistent-cache ragged-scheduler model-boundary fake-memory timing-profile engine \
	elastic-kv-pool protocol native-engine-loop native-fd-transport ane-ffn-calibration
# The CPU tests, in the order they run: engine-sim, the slowest, last.
CPU_TESTS := vision-preparation attention-sweep backend-benchmark decode-profile teacher-logits \
	expert-chunk-layout expert-routing verify-budget engram-image-rows lookup-proposals thinking legacy-weight-cache \
	video-frames safetensors-checkpoint model-configuration family-values weight-source gguf-file gguf-reference \
	gguf-planner linear-plan operator-workspace ane-ffn-startup execution-plans kernel-selection \
	model-execution-plans draft-vocabulary command-limits kv-page-cache draft-context-plan weight-residency \
	runtime-bootstrap native-arguments runtime-metrics memory-governor q8-paged-kv $(CONTROL_PLANE_TESTS) \
	cache-property engine-sim
# Every hash the weight tests compare against, and how to update them.
WEIGHT_GOLDENS := dev/tests/fixtures/weight-goldens/goldens.json
MLX_QUANTIZATION_FIXTURE := dev/tests/fixtures/mlx-quantization/fixture.json
# An MLX config.json and a DFlash2 draft config built like each family's.
MODEL_CONFIGS := dev/tests/fixtures/model-configs
# What runs a CPU test that does not check itself, and the arguments of those that take any.
RUN_vision-preparation := $(BUILD_ID_PYTHON) dev/tests/engine/run_vision_preparation.py
RUN_attention-sweep := /bin/sh dev/tests/attention_sweep_cli.sh
RUN_backend-benchmark := /bin/sh dev/tests/backend_benchmark_cli.sh
RUN_decode-profile := /bin/sh dev/tests/decode_profile_cli.sh
RUN_teacher-logits := /bin/sh dev/tests/teacher_logits_cli.sh
ARGS_vision-preparation := $(WEIGHT_GOLDENS)
ARGS_backend-benchmark := $(MODEL_CONFIGS)
ARGS_decode-profile := $(MODEL_CONFIGS)
ARGS_lookup-proposals := dev/tests/engine/lookup_replay_fixture.txt
ARGS_model-configuration := $(MODEL_CONFIGS)
ARGS_family-values := dev/tests/engine/family_values_golden.txt
ARGS_gguf-reference := $(WEIGHT_GOLDENS) $(MLX_QUANTIZATION_FIXTURE)
ARGS_linear-plan := --cpu
ARGS_kernel-selection := dev/tests/engine/kernel_selection_golden.txt
ARGS_native-arguments := dev/tests/engine/native_command_golden.txt $(MODEL_CONFIGS)
ARGS_protocol := dev/tests/engine/protocol_golden.txt
ARGS_runtime-status := dev/tests/engine/status_golden.json dev/tests/engine/status_variants_golden.jsonl

# GPU-side bounds checking; docs/validate.md names the tests that run again, or only, without it. The API debug layer
# stays off, as it misestimates the threadgroup memory of the 32-row prefill kernels.
METAL_TEST_ENV := MTL_SHADER_VALIDATION=1
# The Metal tests' command lines, in the order they run: test-engine-metal builds what they name.
define METAL_TEST_RUNS
$(METAL_TEST_ENV) $(BUILD_ID_PYTHON) dev/tests/engine/run_draft_preparation.py $T/draft-preparation $(LIB) $(WEIGHT_GOLDENS)
$(METAL_TEST_ENV) $T/gguf-preparation $(LIB) $(WEIGHT_GOLDENS) $(MLX_QUANTIZATION_FIXTURE)
$(METAL_TEST_ENV) $T/gguf-dequant $T/production-and-test.metallib
$(METAL_TEST_ENV) $T/gguf-rotation $(LIB)
$(METAL_TEST_ENV) $T/gguf-projection $T/production-and-test.metallib
GGUF_PROJECTION_ONLY=unjudged $T/gguf-projection $T/production-and-test.metallib
$(METAL_TEST_ENV) $T/trellis $(LIB)
$(METAL_TEST_ENV) $T/trellis-linear $(LIB)
$(METAL_TEST_ENV) $T/trellis-moe $(LIB)
$(METAL_TEST_ENV) $T/lora-projection $(LIB)
$(METAL_TEST_ENV) $T/lora-peft $(LIB)
$T/lora-peft $(LIB) muse
$T/lora-peft $(LIB) formats
$(METAL_TEST_ENV) $T/ane-ffn $(LIB) kernels
$T/ane-ffn $(LIB) split
$T/ane-ffn $(LIB) faults
$T/ane-ffn $(LIB) program
$T/ane-program-faults $(LIB)
$(METAL_TEST_ENV) $T/gguf-moe $T/production-and-test.metallib
$(METAL_TEST_ENV) $T/gguf-moe-e512 $T/production-and-test.metallib
$(METAL_TEST_ENV) $T/gguf-moe $T/production-and-test.metallib chained-stress 1
$(METAL_TEST_ENV) $T/gguf-moe-e512 $T/production-and-test.metallib chained-stress 1
$(METAL_TEST_ENV) $T/gguf-moe-sigmoid $T/production-and-test.metallib
$(METAL_TEST_ENV) $T/gguf-moe-biased $T/production-and-test.metallib
$(METAL_TEST_ENV) $T/gguf-moe-ungated $T/production-and-test.metallib
$(METAL_TEST_ENV) $T/expert-store $(LIB)
$(METAL_TEST_ENV) $T/kv-block-cache $(LIB)
$(METAL_TEST_ENV) $T/kv-history-stream $(LIB)
$(METAL_TEST_ENV) $T/qwen4-kernels $(LIB)
$T/qwen4-kernels $(LIB) bitwise
$(METAL_TEST_ENV) $T/inkling2-target $(LIB) dev/tests/fixtures/inkling2-target
$T/inkling2-target $(LIB) dev/tests/fixtures/inkling2-target bitwise
$(METAL_TEST_ENV) $T/muse-glimmer-target $(LIB) dev/tests/fixtures/muse-glimmer-target
$T/muse-glimmer-target $(LIB) dev/tests/fixtures/muse-glimmer-target bitwise
$(METAL_TEST_ENV) $T/nemochonk-target $(LIB) dev/tests/fixtures/nemochonk-target
$T/nemochonk-target $(LIB) dev/tests/fixtures/nemochonk-target bitwise
$(METAL_TEST_ENV) $T/stream-mix $(LIB)
$(METAL_TEST_ENV) $T/convolution-mix-kernels $T/production-and-test.metallib
$T/convolution-mix-kernels $T/production-and-test.metallib bitwise
$(METAL_TEST_ENV) $T/latent-kernels $(LIB)
$(METAL_TEST_ENV) $T/hy4-hyper-connection $(LIB)
$(METAL_TEST_ENV) $T/hy4-runtime-rms $(LIB)
$(METAL_TEST_ENV) $T/hy4-latent-attention $(LIB)
$(METAL_TEST_ENV) $T/hy4-kv-latent $(LIB)
$(METAL_TEST_ENV) $T/hy4-per-head $(LIB)
$(METAL_TEST_ENV) $T/hy4-dfly $(LIB)
$(METAL_TEST_ENV) $T/hy4-moe $(LIB)
$(METAL_TEST_ENV) $T/hy4-indexer $(LIB)
$(METAL_TEST_ENV) $T/paged-attention-plan $T/production-and-test.metallib
$T/paged-attention-plan $T/production-and-test.metallib 16x2-sparse-int8
$(METAL_TEST_ENV) $T/attention-variants $T/production-and-test.metallib
$(METAL_TEST_ENV) $T/attention-variants-kv2 $T/production-and-test.metallib
$(METAL_TEST_ENV) $T/relative-attention $(LIB)
$T/relative-attention $(LIB)
$(METAL_TEST_ENV) $T/token-attention $(LIB)
$(METAL_TEST_ENV) $T/kernel-selection --library $(LIB) dev/tests/engine/kernel_selection_golden.txt
$(METAL_TEST_ENV) $T/rope-tables $(LIB)
$(METAL_TEST_ENV) $T/normalization $(LIB)
$(METAL_TEST_ENV) $T/linear-plan $(LIB)
$T/runtime-resources $(LIB)
$(METAL_TEST_ENV) $T/kv-page-tier $T/metal-backend.metallib
$(METAL_TEST_ENV) $T/model-loading $T/metal-backend.metallib $(LIB)
$(METAL_TEST_ENV) $T/qwen-state-storage $(LIB)
$(METAL_TEST_ENV) $T/q8-paged-kv-metal $T/production-and-test.metallib
$(METAL_TEST_ENV) $T/q8-page-storage $T/metal-backend.metallib
$(METAL_TEST_ENV) $T/q8-flash-attention $T/production-and-test.metallib
$(METAL_TEST_ENV) $T/q8-chunked-prefill $T/production-and-test.metallib
$(METAL_TEST_ENV) $T/gdn-metal $(LIB)
$(METAL_TEST_ENV) $T/delta-product $(LIB)
$(METAL_TEST_ENV) $T/state-codec-metal $T/production-and-test.metallib
$(METAL_TEST_ENV) $T/dflash-batch-control $(LIB)
$(METAL_TEST_ENV) $T/draft-attention $(LIB)
$(METAL_TEST_ENV) $T/gdn-decode $(LIB)
$(METAL_TEST_ENV) $T/draft-selector $(LIB)
$(METAL_TEST_ENV) $T/draft-selector-15 $(LIB)
$(METAL_TEST_ENV) $T/draft-head $(LIB)
$(METAL_TEST_ENV) $T/target-sampling $(LIB)
$(METAL_TEST_ENV) $T/target-sampling-16 $(LIB)
$(METAL_TEST_ENV) $T/vision-metal $(LIB)
$(METAL_TEST_ENV) $T/dense-attention $(LIB)
$(METAL_TEST_ENV) $T/dense-linear $(LIB)
$T/dense-linear $(LIB) unjudged
$(METAL_TEST_ENV) $T/inkling-vision-metal $(LIB)
$(METAL_TEST_ENV) $T/hy4-vision-kernels $(LIB)
$(METAL_TEST_ENV) $T/muse-glimmer-vision-metal $(LIB)
$(METAL_TEST_ENV) $T/pixtral-vision-metal $(LIB)
$(METAL_TEST_ENV) $T/muse-glimmer-image-rows $(LIB)
$(METAL_TEST_ENV) $T/metal-backend $T/metal-backend.metallib
$(METAL_TEST_ENV) $T/handoff $T/metal-backend.metallib
$T/pressure-serving $(LIB)
endef
# make 3.81 splits words at blanks alone, not at newlines.
define newline


endef
METAL_TEST_INPUTS := $(sort $(filter $(BUILD)/%,$(subst $(newline), ,$(METAL_TEST_RUNS)))) \
	$(HOST_STEP_LIB) $T/host-step.metallib
# Benchmarks, tools and the tests of a real model, which no suite runs.
TOOLS := model-runtime-oracle vision-encoder draft-attention-sweep draft-selector-sweep graph-encode-benchmark \
	gguf-projection-benchmark gguf-moe-benchmark vision-tower-benchmark dense-linear-benchmark \
	message-gate-benchmark weight-digests write-test-clip

# What the lists build, by the configuration it records.
TEST_CONFIG_TARGETS := $(sort $(addprefix $T/,$(CPU_TESTS) $(TOOLS)) $(filter-out %.metallib,$(METAL_TEST_INPUTS)))
TEST_AIRS := $(patsubst dev/tests/engine/%.metal,$T/%.air,$(wildcard dev/tests/engine/*.metal))
TEST_LIBS := $T/metal-backend.metallib $T/production-and-test.metallib
TEST_KERNEL_CONFIG_TARGETS := $(TEST_AIRS) $(TEST_LIBS) $T/host-step.metallib

# Each compiles its inputs as production's code and links them ahead of the engine library. Headers and the Metal library
# it loads only have it built again; the build's identity is included first.
NATIVE_HEADERS := $(shell find runtime dev -name '*.h' -o -name '*.hpp')
$(TEST_CONFIG_TARGETS): $(ENGINE_LIBRARY) $(NATIVE_HEADERS)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(addprefix -include ,$(filter $(BUILD_ID_HEADER),$^)) \
		$(filter-out %.h %.hpp %.a %.metallib,$(BUILD_INPUTS)) $(ENGINE_LIBRARY) $(ENGINE_LINKFLAGS) -o $@

# CPU tests.
$T/kv-slot-format: dev/tests/engine/kv_slot_format_test.cpp
$T/moe-formats: dev/tests/engine/moe_formats_test.cpp
$T/ane-ffn-breaker: dev/tests/engine/ane_ffn_breaker_test.cpp
$T/engine-memory-plan: dev/tests/engine/engine_memory_plan_test.cpp
$T/memory-audit: dev/tests/engine/memory_audit_test.cpp
$T/memory-ledger: dev/tests/engine/memory_ledger_test.cpp
$T/runtime-status: dev/tests/engine/runtime_status_test.cpp
$T/json-writer: dev/tests/engine/json_writer_test.cpp
$T/slot-file: dev/tests/engine/slot_file_test.cpp
$T/kv-page-tier-host: dev/tests/engine/kv_page_tier_host_test.cpp
$T/sparse-row-store: dev/tests/engine/sparse_row_store_test.cpp
$T/ssd-readers: dev/tests/engine/ssd_readers_test.cpp
$T/slot-recycler: dev/tests/engine/slot_recycler_test.cpp
$T/cache-directory: dev/tests/engine/cache_directory_test.cpp
$T/disk-space: dev/tests/engine/disk_space_test.cpp
$T/engine-cache: dev/tests/engine/engine_cache_test.cpp
$T/persistent-cache: dev/tests/engine/persistent_cache_test.cpp
$T/ragged-scheduler: dev/tests/engine/TimingProfile.cpp dev/tests/engine/ragged_scheduler_test.cpp
$T/model-boundary: dev/tests/engine/model_boundary_test.cpp
$T/fake-memory: dev/tests/engine/ProtocolPeer.cpp dev/tests/engine/fake_memory_test.cpp
$T/timing-profile: dev/tests/engine/TimingProfile.cpp dev/tests/engine/timing_profile_test.cpp
$T/engine: dev/tests/engine/engine_requests_test.cpp dev/tests/engine/engine_checkpoints_test.cpp \
	dev/tests/engine/engine_commands_test.cpp dev/tests/engine/engine_memory_test.cpp \
	dev/tests/engine/engine_spill_test.cpp dev/tests/engine/engine_disk_test.cpp \
	dev/tests/engine/engine_memory_rules_test.cpp dev/tests/engine/engine_release_property_test.cpp \
	dev/tests/engine/TimingProfile.cpp dev/tests/engine/engine_test_main.cpp
$T/elastic-kv-pool: dev/tests/engine/elastic_kv_pool_test.cpp
$T/protocol: dev/tests/engine/ProtocolPeer.cpp dev/tests/engine/protocol_test.cpp
$T/native-engine-loop: dev/tests/engine/ProtocolPeer.cpp dev/tests/engine/native_loop_wire_test.cpp \
	dev/tests/engine/native_loop_weights_test.cpp dev/tests/engine/native_loop_memory_test.cpp \
	dev/tests/engine/native_loop_test_main.cpp
$T/native-fd-transport: dev/tests/engine/metal_stand_in.cpp dev/tests/engine/ProtocolPeer.cpp \
	dev/tests/engine/native_fd_transport_test.cpp
$T/ane-ffn-calibration: dev/tests/engine/ane_ffn_calibration_test.cpp
$T/cache-property: dev/tests/engine/cache_property_test.cpp
$T/engine-sim: dev/tests/engine/ProtocolPeer.cpp dev/tests/engine/TimingProfile.cpp \
	dev/tests/engine/engine_sim_test.cpp
$T/weight-source: dev/tests/engine/weight_source_test.cpp
$T/verify-budget: dev/tests/engine/verify_budget_test.cpp
$T/engram-image-rows: dev/tests/engine/engram_image_rows_test.cpp
$T/lookup-proposals: dev/tests/engine/lookup_proposals_test.cpp
$T/thinking: dev/tests/engine/thinking_test.cpp
$T/expert-chunk-layout: dev/tests/engine/expert_chunk_layout_test.cpp
$T/expert-routing: dev/tests/engine/expert_routing_test.cpp
$T/gguf-file: dev/tests/engine/gguf_file_test.cpp
$T/kv-page-cache: dev/tests/engine/kv_page_cache_test.cpp
$T/draft-context-plan: dev/tests/engine/draft_context_plan_test.cpp
$T/weight-residency: dev/tests/engine/weight_residency_test.cpp
$T/runtime-metrics: dev/tests/engine/runtime_metrics_test.cpp
$T/memory-governor: dev/tests/engine/memory_governor_test.cpp
$T/q8-paged-kv: dev/tests/engine/q8_paged_kv_test.cc
$T/legacy-weight-cache: dev/tests/engine/legacy_weight_cache_test.cpp
$T/video-frames: dev/tests/engine/video_frames_test.mm
# What the test and the clip writer draw their clips with.
$T/video-frames $T/write-test-clip: ENGINE_LINKFLAGS += -framework CoreGraphics -framework CoreText
$T/safetensors-checkpoint: dev/tests/engine/safetensors_checkpoint_test.cpp
$T/family-values: dev/tests/engine/family_values_test.cpp
$T/vision-preparation: dev/tests/engine/vision_preparation_test.cpp
$T/native-arguments: dev/tests/engine/native_arguments_test.cpp
$T/ane-ffn-startup: dev/tests/engine/ane_ffn_startup_test.cpp
$T/operator-workspace: dev/tests/engine/operator_workspace_test.cc
$T/execution-plans: dev/tests/engine/execution_plans_test.cc
$T/kernel-selection: dev/tests/engine/kernel_selection_test.cc $(ENGINE_INSTRUMENTED_METAL_OBJECT)
$T/model-execution-plans: dev/tests/engine/model_execution_plan_test.cpp
$T/draft-vocabulary: dev/tests/engine/draft_vocabulary_test.cpp
$T/command-limits: dev/tests/engine/command_limits_test.cpp
$T/model-configuration: dev/tests/engine/model_configuration_test.mm
$T/gguf-reference: dev/tests/engine/gguf_reference_test.mm
$T/gguf-planner: dev/tests/engine/gguf_planner_test.mm
$T/linear-plan: dev/tests/engine/linear_plan_test.mm $(LIB)
$T/runtime-bootstrap: dev/tests/engine/runtime_bootstrap_test.mm dev/tests/engine/ProtocolPeer.cpp

# Metal tests.
$T/draft-preparation: dev/tests/engine/draft_preparation_test.mm
$T/gguf-preparation: dev/tests/engine/gguf_preparation_test.mm
$T/gguf-dequant: dev/tests/engine/gguf_dequant_test.mm $T/production-and-test.metallib
$T/gguf-rotation: dev/tests/engine/gguf_rotation_test.mm
$T/gguf-projection: dev/tests/engine/gguf_projection_test.mm $(LIB)
$T/trellis: dev/tests/engine/trellis_test.mm $(LIB)
$T/trellis-linear: dev/tests/engine/trellis_linear_test.mm $(LIB)
$T/trellis-moe: dev/tests/engine/trellis_moe_test.cpp $(LIB)
$T/lora-projection: dev/tests/engine/lora_projection_test.mm $(LIB)
$T/lora-peft: dev/tests/engine/lora_peft_test.mm $(LIB)
$T/ane-ffn: dev/tests/engine/ane_ffn_test.mm $(ENGINE_INSTRUMENTED_ANE_OBJECT) $(LIB)
$T/ane-program-faults: dev/tests/engine/ane_program_faults_test.mm $(ENGINE_INSTRUMENTED_ANE_OBJECT) $(LIB)
$T/gguf-moe $T/gguf-moe-e512 $T/gguf-moe-sigmoid $T/gguf-moe-biased $T/gguf-moe-ungated: \
	dev/tests/engine/gguf_moe_test.mm $(ENGINE_INSTRUMENTED_METAL_OBJECT) $T/production-and-test.metallib
# Qwen3.8-Flash-Next's 512 experts, 10 per token, of width 640.
$T/gguf-moe-e512: ENGINE_TEST_CXXFLAGS += -DGGUF_MOE_HIDDEN=256 -DGGUF_MOE_INTERMEDIATE=640 -DGGUF_MOE_EXPERTS=512 \
	-DGGUF_MOE_TOP_K=10
# Flint's routing: 256 experts of width 512, 6 per token by a sigmoid router, and a shared expert of two ungated
# slices.
$T/gguf-moe-sigmoid: ENGINE_TEST_CXXFLAGS += -DGGUF_MOE_HIDDEN=256 -DGGUF_MOE_INTERMEDIATE=512 -DGGUF_MOE_EXPERTS=256 \
	-DGGUF_MOE_TOP_K=6 -DGGUF_MOE_ROUTER=SigmoidNormalized -DGGUF_MOE_SHARED_SLICES=2 -DGGUF_MOE_SHARED_GATE=false
# A biased sigmoid router: 16 experts, the top 8 by sigmoid(score) plus a per-expert bias, weights scaled by 8, no shared
# expert and the SwiGLU softcapped at 4 (gate) and 25 (up), expert width 320 (down rows that are not whole 256-element
# NVFP4 blocks), in the formats of the model it serves.
$T/gguf-moe-biased: ENGINE_TEST_CXXFLAGS += -DGGUF_MOE_HIDDEN=256 -DGGUF_MOE_INTERMEDIATE=320 -DGGUF_MOE_EXPERTS=16 \
	-DGGUF_MOE_TOP_K=8 -DGGUF_MOE_ROUTER=SigmoidNormalized -DGGUF_MOE_SHARED_SLICES=0 -DGGUF_MOE_SHARED_GATE=false \
	-DGGUF_MOE_SELECTION_BIAS=true -DGGUF_MOE_ROUTED_SCALE=8.0f -DGGUF_MOE_GATE_SOFTCAP=4 -DGGUF_MOE_UP_SOFTCAP=25
# The same routing of 512 experts of two matrices, their activation a clamped square and their router's input apart.
$T/gguf-moe-ungated: ENGINE_TEST_CXXFLAGS += -DGGUF_MOE_HIDDEN=256 -DGGUF_MOE_INTERMEDIATE=1024 -DGGUF_MOE_EXPERTS=512 \
	-DGGUF_MOE_TOP_K=8 -DGGUF_MOE_ROUTER=SigmoidNormalized -DGGUF_MOE_SHARED_SLICES=0 -DGGUF_MOE_SHARED_GATE=false \
	-DGGUF_MOE_SELECTION_BIAS=true -DGGUF_MOE_ROUTED_SCALE=3.16f -DGGUF_MOE_ACTIVATION=ClampedSquare
$T/expert-store: dev/tests/engine/expert_store_test.mm $(LIB)
$T/kv-block-cache: dev/tests/engine/kv_block_cache_test.mm $(LIB)
$T/kv-history-stream: dev/tests/engine/kv_history_stream_test.mm $(LIB)
$T/qwen4-kernels: dev/tests/engine/qwen4_kernels_test.mm $(LIB)
$T/inkling2-target: dev/tests/engine/inkling2_target_test.mm $(ENGINE_INSTRUMENTED_RUNTIME_OBJECT) $(LIB)
$T/muse-glimmer-target: dev/tests/engine/muse_glimmer_target_test.mm $(ENGINE_INSTRUMENTED_METAL_OBJECT) \
	$(ENGINE_INSTRUMENTED_ANE_OBJECT) $(ENGINE_INSTRUMENTED_RUNTIME_OBJECT) $(LIB)
$T/nemochonk-target: dev/tests/engine/nemochonk_target_test.mm $(ENGINE_INSTRUMENTED_RUNTIME_OBJECT) $(LIB)
$T/stream-mix: dev/tests/engine/stream_mix_metal_test.mm $(LIB)
$T/muse-glimmer-image-rows: dev/tests/engine/muse_glimmer_image_rows_test.mm $(ENGINE_INSTRUMENTED_RUNTIME_OBJECT) \
	$(LIB)
$T/convolution-mix-kernels: dev/tests/engine/convolution_mix_kernels_test.mm $T/production-and-test.metallib
$T/latent-kernels: dev/tests/engine/latent_kernels_test.mm $(LIB)
# One test a case of Hy4's forward kernels.
$T/hy4-hyper-connection $T/hy4-runtime-rms $T/hy4-latent-attention $T/hy4-kv-latent $T/hy4-per-head $T/hy4-dfly: \
	dev/tests/engine/hy4_forward_kernels_test.mm $(LIB)
$T/hy4-hyper-connection: ENGINE_TEST_CXXFLAGS += -DHY4_CASE=checkHyper -DHY4_CHECK_FUSED
$T/hy4-runtime-rms: ENGINE_TEST_CXXFLAGS += -DHY4_CASE=checkNorm -DHY4_CHECK_MTP
$T/hy4-latent-attention: ENGINE_TEST_CXXFLAGS += -DHY4_CASE=checkCachedAttention
$T/hy4-kv-latent: ENGINE_TEST_CXXFLAGS += -DHY4_CASE=checkKv -DHY4_CHECK_QUERY_KV
$T/hy4-per-head: ENGINE_TEST_CXXFLAGS += -DHY4_CASE=checkHead -DHY4_CHECK_HEAD_ROPE
$T/hy4-dfly: ENGINE_TEST_CXXFLAGS += -DHY4_CASE=checkDfly
$T/hy4-moe: dev/tests/engine/hy4_moe_test.mm $(LIB)
$T/hy4-indexer: dev/tests/engine/hy4_indexer_test.mm $(LIB)
$T/paged-attention-plan: dev/tests/engine/paged_attention_plan_test.mm $T/production-and-test.metallib
$T/attention-variants $T/attention-variants-kv2: dev/tests/engine/attention_variants_metal_test.mm \
	$T/production-and-test.metallib
# Muse Glimmer's geometry: two KV heads with an output gate and no sinks, a window of 2047 keys, RoPE of theta 5e5 and
# q/k norms of epsilon 1e-5.
$T/attention-variants-kv2: ENGINE_TEST_CXXFLAGS += -DATTENTION_VARIANTS_FAMILY=1
$T/relative-attention: dev/tests/engine/relative_attention_metal_test.mm $(LIB)
$T/token-attention: dev/tests/engine/token_attention_metal_test.mm $(LIB)
$T/rope-tables: dev/tests/engine/rope_tables_metal_test.mm $(LIB)
$T/normalization: dev/tests/engine/normalization_metal_test.mm $(LIB)
$T/runtime-resources: dev/tests/engine/runtime_resources_test.mm dev/tests/engine/ProtocolPeer.cpp $(LIB)
$T/kv-page-tier: dev/tests/engine/kv_page_tier_test.mm
$T/model-loading: dev/tests/engine/model_loading_test.cpp
$T/qwen-state-storage: dev/tests/engine/qwen_state_storage_test.mm
$T/q8-paged-kv-metal: dev/tests/engine/q8_paged_kv_metal_test.mm $T/production-and-test.metallib
$T/q8-page-storage: dev/tests/engine/q8_page_storage_test.mm
$T/q8-flash-attention: dev/tests/engine/q8_flash_attention_metal_test.mm $T/production-and-test.metallib
$T/q8-chunked-prefill: dev/tests/engine/q8_chunked_prefill_metal_test.mm $T/production-and-test.metallib
$T/gdn-metal: dev/tests/engine/gdn_metal_test.mm $(LIB)
$T/delta-product: dev/tests/engine/delta_product_metal_test.mm $(LIB)
$T/state-codec-metal: dev/tests/engine/state_codec_metal_test.mm $T/production-and-test.metallib
$T/dflash-batch-control: dev/tests/engine/dflash_batch_control_metal_test.mm $(LIB)
$T/draft-attention: dev/tests/engine/draft_attention_metal_test.mm $(LIB)
$T/gdn-decode: dev/tests/engine/gdn_decode_metal_test.mm $(LIB)
$T/draft-selector $T/draft-selector-15: dev/tests/engine/draft_selector_metal_test.mm $(LIB)
$T/draft-selector-15: ENGINE_TEST_CXXFLAGS += -DDRAFT_SELECTOR_POSITIONS=15
$T/draft-head: dev/tests/engine/draft_head_metal_test.mm $(LIB)
# The second over lanes of a verify block's 16 rows.
$T/target-sampling $T/target-sampling-16: dev/tests/engine/target_sampling_metal_test.mm $(LIB)
$T/target-sampling-16: ENGINE_TEST_CXXFLAGS += -DTARGET_SAMPLING_LANE_ROWS=16
$T/vision-metal: dev/tests/engine/vision_metal_test.cpp $(LIB)
$T/dense-attention: dev/tests/engine/dense_attention_metal_test.mm $(LIB)
$T/dense-linear: dev/tests/engine/dense_linear_metal_test.mm $(LIB)
$T/inkling-vision-metal: dev/tests/engine/inkling_vision_metal_test.mm $(LIB)
$T/hy4-vision-kernels: dev/tests/engine/hy4_vision_kernels_test.mm $(LIB)
$T/muse-glimmer-vision-metal: dev/tests/engine/muse_glimmer_vision_metal_test.mm $(LIB)
$T/pixtral-vision-metal: dev/tests/engine/pixtral_vision_metal_test.mm $(LIB)
$T/metal-backend: dev/tests/engine/metal_backend_test.mm $(ENGINE_INSTRUMENTED_METAL_OBJECT)
$T/handoff: dev/tests/engine/handoff_test.mm
$T/pressure-serving: dev/tests/engine/pressure_serving_test.mm dev/tests/engine/ProtocolPeer.cpp $(LIB)

# Benchmarks, profiles, the tests of a real model and tools.
$T/model-runtime-oracle: dev/tests/engine/model_runtime_oracle_test.mm $(ENGINE_INSTRUMENTED_METAL_OBJECT) \
	$(ENGINE_INSTRUMENTED_ANE_OBJECT) $(ENGINE_INSTRUMENTED_RUNTIME_OBJECT) $(LIB) $(BUILD_ID_HEADER)
$T/vision-encoder: dev/tests/engine/vision_encoder_test.mm
$T/decode-profile: dev/benchmarks/decode_profile.mm $(ENGINE_INSTRUMENTED_METAL_OBJECT) \
	$(ENGINE_INSTRUMENTED_RUNTIME_OBJECT) $(LIB)
$T/teacher-logits: dev/benchmarks/teacher_logits.mm $(ENGINE_INSTRUMENTED_RUNTIME_OBJECT) $(LIB)
$T/attention-sweep: dev/benchmarks/attention_sweep.mm $(LIB)
$T/draft-attention-sweep: dev/benchmarks/draft_attention_sweep.mm $(LIB)
$T/draft-selector-sweep: dev/benchmarks/draft_selector_sweep.mm $(LIB)
$T/graph-encode-benchmark: dev/benchmarks/graph_encode_benchmark.mm $T/metal-backend.metallib
$T/gguf-projection-benchmark: dev/benchmarks/gguf_projection_benchmark.mm $(LIB)
$T/gguf-moe-benchmark: dev/benchmarks/gguf_moe_benchmark.mm $(LIB)
$T/message-gate-benchmark: dev/benchmarks/message_gate_benchmark.mm $(LIB)
$T/vision-tower-benchmark: dev/benchmarks/vision_tower_benchmark.mm $(LIB)
$T/dense-linear-benchmark: dev/benchmarks/dense_linear_benchmark.mm $(LIB)
$T/backend-benchmark: dev/benchmarks/backend_benchmark.mm $(LIB) $(BUILD_ID_HEADER)
$T/weight-digests: dev/tools/weight_digests.mm
$T/write-test-clip: dev/tools/write_test_clip.mm

# Test kernels, every .metal file beside the tests, compiled as production's are, so that a test checks what ships.
$(TEST_AIRS): $T/%.air: dev/tests/engine/%.metal $(wildcard dev/tests/engine/*.h) $(KERNEL_HEADERS)
	$(RUN_CONFIGURED) $(METAL) $(PROD_METALFLAGS) -c $< -o $@

# The backend tests' library, with the kernel that ends a backend's residency, and the other tests', production's
# kernels beside theirs.
$T/metal-backend.metallib: $T/metal_backend_test.air $(METAL_BUILD)/shared/residency.air
$T/production-and-test.metallib: $(PRODUCTION_AIRS) $(TEST_AIRS)
$(TEST_LIBS):
	$(RUN_CONFIGURED) $(METALLIB) $(filter %.air,$^) -o $@
# Beside them the host-step library, which unlike the engine's must build: the Metal suite checks its spin.
$T/host-step.metallib: $(HOST_STEP_LIB)
	$(RUN_CONFIGURED) cp $< $@

.PHONY: verify-build-identity
verify-build-identity: $(TARGET) $(BUILD_ID_HEADER)
	$(BUILD_ID_PYTHON) $(BUILD_ID_SCRIPT) check $(BUILD_ID_ARGS) --binary $(TARGET)

test-engine: test-engine-cpu test-engine-metal

# Runs the commands of $(1), each written "run COMMAND;", and fails at the end naming those that failed, so that one run
# shows every failure.
run-each = @failed=; run() { echo "$$*"; env "$$@" || failed="$$failed  $$*\n"; }; $(1) \
	test -z "$$failed" || { printf 'failed:\n%b' "$$failed"; exit 1; }
test-engine-cpu: $(CPU_TESTS:%=$T/%)
	$(call run-each,$(foreach test,$(CPU_TESTS),run $(RUN_$(test)) $T/$(test) $(ARGS_$(test));))

test-engine-metal: $(METAL_TEST_INPUTS)
	$(call run-each,run $(subst $(newline),; run ,$(METAL_TEST_RUNS));)

.PHONY: test-real test-vision-real
# Muse's INT4 and BF16 towers have references of their own, each with a -video companion. vision-encoder compares their
# digests only without shader validation, which compiles the kernels to other bits.
# ORACLE_ARGS: options of every run of the runtime oracle besides its own, which they replace. docs/validate.md says what
# each run checks and what a 24 GB Mac takes.
ORACLE_ARGS ?=
# The lanes of the oracle's batched and sibling runs.
ORACLE_LANES ?= 8
VISION_FIXTURE_FAMILY := from dev.tools.vision_reference import fixture_family; \
	from pathlib import Path; import sys; print(fixture_family(Path(sys.argv[1])))
test-vision-real: preflight $(TARGET) $T/vision-encoder $(LIB)
	family=$$($(PYTHON) -c '$(VISION_FIXTURE_FAMILY)' "$(MODEL_ROOT)") && \
		if test -n "$$family"; then \
			own=dev/tests/fixtures/vision-parity/$$family; \
			for fixture in $$own $$(test -d $$own-video && echo $$own-video); do \
				$(METAL_TEST_ENV) $T/vision-encoder $(LIB) "$(MODEL_ROOT)" "$$fixture" && \
				$T/vision-encoder $(LIB) "$(MODEL_ROOT)" "$$fixture" || exit 1; \
			done; \
		else echo "vision parity: skipped, no reference for a text-only installation, an MLX affine tower or a quantized Qwen projector"; fi

test-real: test-vision-real $T/model-runtime-oracle
	$T/model-runtime-oracle $(LIB) "$(MODEL_ROOT)" --ane-ffn-share 0 $(ORACLE_ARGS)
	$T/model-runtime-oracle $(LIB) "$(MODEL_ROOT)" --ane-ffn-share 0 --state-format bf16 \
		--spill-buffers 2 $(ORACLE_ARGS)
	$T/model-runtime-oracle $(LIB) "$(MODEL_ROOT)" --spill-tokens 32768 --spill-window 64 $(ORACLE_ARGS)
	$T/model-runtime-oracle $(LIB) "$(MODEL_ROOT)" --ane-ffn-share 0 --lanes $(ORACLE_LANES) $(ORACLE_ARGS)
	$T/model-runtime-oracle $(LIB) "$(MODEL_ROOT)" --ane-ffn-share 0 --lanes $(ORACLE_LANES) --siblings-only \
		$(ORACLE_ARGS)

.PHONY: benchmark-backend \
	benchmark-decode-profile benchmark-attention-sweep benchmark-graph-encode \
	benchmark-gguf-projection benchmark-gguf-moe teacher-logits
# decode-profile replays the installed model's prefill and decode commands as
# separate dispatches; DECODE_PROFILE_ARGS passes --prompt-tokens/--cycles,
# or --images HxW[,HxW...] for the vision encoder on synthetic images. A text
# profile's chat requests go in the model's own tokens: chat_prompts renders
# them with its tokenizer and chat template and gives --chat-tokens, the file
# it wrote, where they are not the built-in ones (another family's than
# Qwen's or Flint's).
benchmark-decode-profile: preflight $(TARGET) $T/decode-profile $(LIB)
	chat_tokens=$$($(if $(filter --images,$(DECODE_PROFILE_ARGS)),true,$(PYTHON) -m dev.benchmarks.chat_prompts \
		decode-profile "$(MODEL_ROOT)" $T/decode-profile-chat-tokens.txt)) && \
		$T/decode-profile $(LIB) "$(MODEL_ROOT)" $$chat_tokens $(DECODE_PROFILE_ARGS)

# The installed model's teacher-forced logits over windows of a token-id file,
# for parity checks against another engine; TEACHER_LOGITS_ARGS passes
# TOKENS OUTPUT --window END:ROWS [...] and the runtime options
# (dev/benchmarks/teacher_logits.mm).
teacher-logits: preflight $(TARGET) $T/teacher-logits $(LIB)
	$T/teacher-logits $(LIB) "$(MODEL_ROOT)" $(TEACHER_LOGITS_ARGS)

# Attention kernels alone on one layer of synthetic Q8 history across cache
# lengths; ATTENTION_SWEEP_ARGS passes --histories/--shapes/--lanes/--repeat.
benchmark-attention-sweep: $T/attention-sweep $(LIB)
	$T/attention-sweep $(LIB) $(ATTENTION_SWEEP_ARGS)

# The host side of a command, weight-free: building a CommandGraph by the
# dispatch's binding count, submitting it and freeing it, and a decode
# arena's batch views; GRAPH_ENCODE_ARGS passes --dispatches/--repeat.
benchmark-graph-encode: $T/graph-encode-benchmark $T/metal-backend.metallib
	$T/graph-encode-benchmark $T/metal-backend.metallib $(GRAPH_ENCODE_ARGS)

# One GGUF projection on the tiles and K splits its plans choose from. GGUF_PROJECTION_ARGS passes what the header of
# dev/benchmarks/gguf_projection_benchmark.mm names after the metallib.
GGUF_PROJECTION_ARGS ?= q4k 5120 8192
benchmark-gguf-projection: $T/gguf-projection-benchmark $(LIB)
	$T/gguf-projection-benchmark $(LIB) $(GGUF_PROJECTION_ARGS)

# One MoE layer in GGUF formats, on the device's plans (ops/MoE.cpp);
# GGUF_MOE_ARGS passes [35b|flash-next|flint|hy4|HxIxExK] [rounds] [gate/up format]
# [down format] [shared format] (35b, q4k q5k q80 by default), or repack
# [rounds] for the expert repack.
benchmark-gguf-moe: $T/gguf-moe-benchmark $(LIB)
	$T/gguf-moe-benchmark $(LIB) $(GGUF_MOE_ARGS)

benchmark-backend: preflight $(TARGET) $T/backend-benchmark $(LIB)
	$T/backend-benchmark $(LIB) "$(MODEL_ROOT)"

# The control plane's tests under the sanitizers, and the Metal tests whose host steps share state with the thread that
# encodes a command, the engine's or the SSD readers, under ThreadSanitizer. The engine library is built with a sanitizer
# too, so each has a build folder of its own.
sanitized = --no-print-directory -f "$(SPLASH_MAKEFILE)" BUILD=$(BUILD)/$(1) \
	ENGINE_CXXFLAGS='$(ENGINE_CXXFLAGS) -O1 -g -fno-omit-frame-pointer $(2)'
CONTROL_PLANE_RUNS := control-plane-tests cache-property-parts engine-sim-parts
.PHONY: test-sanitizers-asan test-sanitizers-tsan test-sanitizers-cache-property-tsan test-sanitizers-engine-sim-tsan \
	test-sanitizers-metal
test-sanitizers: test-sanitizers-asan
	$(MAKE) $(call sanitized,tsan,-fsanitize=thread) $(CONTROL_PLANE_RUNS)
test-sanitizers-asan:
	$(MAKE) $(call sanitized,asan,-fsanitize=address -fsanitize=undefined) $(CONTROL_PLANE_RUNS)
# ThreadSanitizer's parts, which hosted CI runs beside one another, each on a Mac of its own.
test-sanitizers-tsan:
	$(MAKE) $(call sanitized,tsan,-fsanitize=thread) control-plane-tests
test-sanitizers-cache-property-tsan:
	$(MAKE) $(call sanitized,tsan,-fsanitize=thread) cache-property-parts
test-sanitizers-engine-sim-tsan:
	$(MAKE) $(call sanitized,tsan,-fsanitize=thread) engine-sim-parts
test-sanitizers-metal:
	$(MAKE) $(call sanitized,metal-tsan,-fsanitize=thread) host-step-tests

# What they call, each in its sanitizer's build. The two longest tests run in parts, beside one another under make -j.
# What ThreadSanitizer cannot see inside Metal is suppressed.
SANITIZER_ENV := ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
	TSAN_OPTIONS=halt_on_error=1:suppressions=dev/tests/engine/metal_tsan_suppressions.txt
CACHE_PROPERTY_PARTS := $(addprefix cache-property-,runs take take-used)
.PHONY: control-plane-tests cache-property-parts $(CACHE_PROPERTY_PARTS) engine-sim-parts engine-sim-apart \
	engine-sim-rest host-step-tests
control-plane-tests: $(CONTROL_PLANE_TESTS:%=$T/%)
	$(call run-each,$(foreach test,$(CONTROL_PLANE_TESTS),run $(SANITIZER_ENV) $T/$(test) $(ARGS_$(test));))

cache-property-parts: $(CACHE_PROPERTY_PARTS)
$(CACHE_PROPERTY_PARTS): cache-property-%: $T/cache-property
	$(SANITIZER_ENV) $< $*

# engine-sim's longest scenario, and the rest but those that take minutes under ThreadSanitizer, which test-engine-cpu
# alone runs. A renamed scenario fails the run of the old name, which then runs none.
ENGINE_SIM_APART := sim/RandomSchedulesWithReleasesEndAsWithoutThem
ENGINE_SIM_SKIPPED := sim/RegrowthAfterABurstTakesOnlyCacheThatFreesNow \
	sim/ChurnKeepsItsBoundsWhereLanesConvert
engine-sim-parts: engine-sim-apart engine-sim-rest
engine-sim-apart: $T/engine-sim
	$(SANITIZER_ENV) $< --filter $(ENGINE_SIM_APART)
engine-sim-rest: $T/engine-sim
	$(SANITIZER_ENV) $< --filter "$$($< --list | grep -v -x -F $(foreach name,$(ENGINE_SIM_APART) $(ENGINE_SIM_SKIPPED), \
		-e $(name)) | paste -s -d , -)"

# metal-backend's latency tests bound times that ThreadSanitizer lengthens, so its behaviour tests run alone.
host-step-tests: $T/kv-block-cache $T/kv-history-stream $T/expert-store $T/kv-page-tier $T/metal-backend \
		$(LIB) $(HOST_STEP_LIB) $T/metal-backend.metallib $T/host-step.metallib
	$(SANITIZER_ENV) $T/kv-block-cache $(LIB)
	$(SANITIZER_ENV) $T/kv-history-stream $(LIB)
	$(SANITIZER_ENV) $T/expert-store $(LIB)
	$(SANITIZER_ENV) $T/kv-page-tier $T/metal-backend.metallib
	$(SANITIZER_ENV) $T/metal-backend $T/metal-backend.metallib --filter behaviour/
