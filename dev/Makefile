# Holds the hash of the development requirements last installed.
DEV_STAMP = $(VENV)/.dev-requirements-installed
RELEASE_VERSION ?= $(shell git describe --tags --always)
# The release archive's name holds both (package.archive_name).
PACKAGE_ARGS = --version "$(RELEASE_VERSION)" --macos-min "$(MACOS_MIN_VERSION)"

.PHONY: package package-bottle package-check
package: install-environment all
	$(PYTHON) dev/tools/package.py $(PACKAGE_ARGS)

package-bottle:
	$(PYTHON) dev/tools/package_brew.py build $(PACKAGE_ARGS)

# Both Homebrew targets use a temporary tap and remove their installation.
package-check:
	$(PYTHON) dev/tools/package_brew.py check --version "$(RELEASE_VERSION)"

# dist/Splash.app, app/ around the runtime make package ships, signed ad hoc
# or, with SIGN_IDENTITY, a Developer ID Application identity, for the
# hardened runtime. dmg also wraps it in dist/Splash-RELEASE_VERSION.dmg, for
# testing: only release-app notarizes.
SIGN_IDENTITY ?=
APP_ARGS = $(PACKAGE_ARGS) \
	$(if $(SIGN_IDENTITY),--sign "$(SIGN_IDENTITY)")
.PHONY: app dmg check-app
app: install-environment all
	$(PYTHON) dev/tools/package_app.py app $(APP_ARGS)

dmg: install-environment all
	$(PYTHON) dev/tools/package_app.py dmg $(APP_ARGS)

# dist/release/RELEASE_VERSION, release RELEASE_VERSION of Splash, made from
# its annotated tag and ready to publish by hand (docs/package.md, Releases):
# the app and its disk image signed with SIGN_IDENTITY, notarized with
# NOTARY_PROFILE, a notarytool keychain profile, or NOTARY_KEY, an App Store
# Connect API key's file, with NOTARY_KEY_ID and NOTARY_ISSUER, and stapled;
# the command line's files package and package-bottle leave in dist/; the
# appcast, with RELEASE_NOTES, a Markdown file, signed with the release key
# from the login keychain or SPARKLE_KEY_FILE; and the tap's formula and cask.
# DRY_RUN=1 signs ad hoc, prints what needs the Developer ID or the notary
# service instead of running it, and writes
# dist/release/RELEASE_VERSION-dry-run.
NOTARY_PROFILE ?=
NOTARY_KEY ?=
NOTARY_KEY_ID ?=
NOTARY_ISSUER ?=
RELEASE_NOTES ?=
SPARKLE_KEY_FILE ?=
DRY_RUN ?=
RELEASE_ARGS = $(APP_ARGS) --notes "$(RELEASE_NOTES)" \
	$(if $(NOTARY_PROFILE),--notary-profile "$(NOTARY_PROFILE)") \
	$(if $(NOTARY_KEY),--notary-key "$(NOTARY_KEY)") \
	$(if $(NOTARY_KEY_ID),--notary-key-id "$(NOTARY_KEY_ID)") \
	$(if $(NOTARY_ISSUER),--notary-issuer "$(NOTARY_ISSUER)") \
	$(if $(SPARKLE_KEY_FILE),--sparkle-key-file "$(SPARKLE_KEY_FILE)") \
	$(if $(filter 1,$(DRY_RUN)),--dry-run)
.PHONY: release-app
release-app: install-environment all
	@test -n "$(RELEASE_NOTES)" || { echo "set RELEASE_NOTES to the release notes, a Markdown file"; exit 1; }
	@test -z "$(filter-out 0 1,$(DRY_RUN))" || { echo "set DRY_RUN to 1 for a dry run, or leave it out"; exit 1; }
	$(PYTHON) dev/tools/release_app.py $(RELEASE_ARGS)

# The app's own tests, one at a time; the Python ones cover what packages it.
# A test that pumps the main thread holds every other main-actor test, and the
# app's own tasks such as following a server's start, until it returns, so beside
# it they miss their clocks: run in parallel, a different test failed from run
# to run (M6, 2 of 4 runs).
check-app:
	swift test --package-path app --no-parallel

# Uploads the built RELEASE_VERSION archive, its checksum, the tester installer
# and the `latest` pointer to the private Hugging Face repo testers install
# from. Uses the developer's own `hf auth login`.
TEST_RELEASE_REPO ?=
.PHONY: publish-test
publish-test:
	@test -n "$(TEST_RELEASE_REPO)" || { echo "set TEST_RELEASE_REPO=owner/repo"; exit 1; }
	$(PYTHON) dev/tools/publish_test.py $(PACKAGE_ARGS) --repo "$(TEST_RELEASE_REPO)"

PYTHON_TEST_PATTERN ?= test_*.py
PYTHON_TEST_JOBS ?= 1
# Comma-separated subset of claude,opencode,codex,hermes,pi for the real client
# gates on a machine that lacks one of them; empty runs all five.
AGENT_CLIENTS ?=
AGENT_CLIENT_ARGS = $(if $(AGENT_CLIENTS),--clients $(AGENT_CLIENTS),)
# smoke: implement and resume; complete adds compaction and cancellation.
AGENT_SCENARIO ?= complete
AGENT_ARGS = $(MODEL_ARGS) --model-root "$(MODEL_ROOT)" --scenario $(AGENT_SCENARIO) \
	$(AGENT_CLIENT_ARGS)
HTTP_SMOKE_ARGS ?=

# Define native targets before aggregate prerequisites expand.
-include dev/native.mk

.PHONY: agent-preflight architecture-check check check-source \
	check-native-engine check-native-cpu check-native-metal check-native-build \
	check-python kernel-memory-check \
	install-development _install-development release-check test \
	test-agent-real test-comfyui-real test-generate-real test-http-real test-performance-real test-pressure-real test-release-real \
	test-python test-real verify-models \
	test-engine test-engine-cpu test-engine-metal test-sanitizers

# Decided by the stamp's content, as the environment is: a rebuilt
# environment has no stamp, and under -j make may read the stamp's time
# before install-environment rebuilds it.
install-development: install-environment
	@$(ANNOUNCE_INSTALL_WAIT)
	@/usr/bin/lockf -k "$(INSTALL_LOCK)" $(MAKE) --no-print-directory \
		-f "$(SPLASH_MAKEFILE)" _install-development

_install-development:
	@set -eu; \
	$(call install-requirements,,dev/requirements.txt,$(DEV_STAMP))

# Build production and every native test and tool, and run the native tests
# that do not require model weights.
check-native-engine: check-native-cpu check-native-metal check-native-build

check-native-cpu: platform-check $(TARGET) test-engine-cpu

check-native-metal: platform-check $(TARGET) test-engine-metal test-sanitizers-metal

# Build every native test, benchmark and tool, the outputs TEST_CONFIG_TARGETS,
# TEST_KERNEL_CONFIG_TARGETS and PRODUCTION_FLAG_TOOLS name, and run none but
# kernel-memory-check, which reads the compiled kernels and needs no GPU:
# hosted CI has no GPU the Metal tests support and no model for the real-model
# tests and profiles, and builds them so that none breaks unnoticed.
check-native-build: platform-check $(TARGET) $(TEST_CONFIG_TARGETS) \
	$(TEST_KERNEL_CONFIG_TARGETS) $(PRODUCTION_FLAG_TOOLS) kernel-memory-check

# Reads the compiled kernels: memory that one threadgroup of a dispatch writes
# and another reads takes coherent(device) on both sides, which no test can tell
# on a GPU of one die.
kernel-memory-check: platform-check install-environment $(PRODUCTION_AIRS)
	$(PYTHON) dev/tools/check_kernel_memory.py $(PRODUCTION_AIRS)

# Every Python test, each in the directory of what it tests (dev/tests/server,
# install or tools). Discovering dev/tests keeps this gate complete as tests
# are added; discovered from the checkout root (-t .), a module has the package
# name it is imported by, so none loads twice. The installer tests check
# configurations with the engine. With PYTHON_TEST_JOBS above 1 the same modules
# run that many at a time, a process each (dev/tools/python_tests.py), as hosted
# CI runs them: 4 on its 6 cores, in 3 minutes where they took 11 one after
# another (12-02).
test-python: install-development $(TARGET)
	$(if $(filter-out 1,$(PYTHON_TEST_JOBS)),$(PYTHON) dev/tools/python_tests.py \
		--jobs $(PYTHON_TEST_JOBS) --start dev/tests --pattern '$(PYTHON_TEST_PATTERN)', \
		$(PYTHON) -m unittest discover -s dev/tests -t . -p '$(PYTHON_TEST_PATTERN)')

check-python: install-development test-python
	$(PYTHON) -m compileall -q server install/*.py comfyui \
		dev/tools dev/tests dev/benchmarks
	$(PYTHON) -m ruff check --config dev/ruff.toml server comfyui \
		install/*.py dev/tools dev/tests dev/benchmarks
	$(PYTHON) -m ruff format --check --config dev/ruff.toml server comfyui \
		install/*.py dev/tools dev/tests dev/benchmarks

# It parses the server's sources, which need the environment's Python
# (3.12-3.14); BUILD_ID_PYTHON, the build tools' python3, may be Xcode's 3.9.
architecture-check: install-environment
	$(PYTHON) dev/tools/check_architecture.py

check: check-source check-native-engine check-python check-app

check-source: architecture-check
	@git diff --check
	@empty_tree=$$(git hash-object -t tree /dev/null); \
		git diff --check $$empty_tree HEAD

test: test-engine test-python

test-http-real: preflight $(TARGET) verify-build-identity
	TRANSFORMERS_VERBOSITY=error $(PYTHON) dev/tests/smoke_real.py \
		--model "$(MODEL)" --model-root "$(MODEL_ROOT)" $(HTTP_SMOKE_ARGS)

test-generate-real: install-environment verify-build-identity
	$(PYTHON) -m unittest dev.tests.generate_real

# In an installed ComfyUI, COMFYUI its folder, with small random models and a
# reference in place of the engine: ComfyUI's nodes by Splash's loaders against
# its own (docs/comfyui.md). It needs no model, and the GPU for four of its tests.
COMFYUI_PYTHON = "$(COMFYUI)/.venv/bin/python" -B
test-comfyui-real:
	@test -n "$(COMFYUI)" || { echo "set COMFYUI=FOLDER of an installed ComfyUI"; exit 1; }
	$(COMFYUI_PYTHON) dev/tests/comfyui/in_comfyui.py "$(COMFYUI)"
	$(COMFYUI_PYTHON) dev/tests/comfyui/downloads.py "$(COMFYUI)"
	$(COMFYUI_PYTHON) dev/tests/comfyui/survey.py "$(COMFYUI)"

# Finds the selected clients and runs test_clients.py's tests of the installed
# OpenCode, Codex and Pi among them, which need no model.
agent-preflight: model-selection install-development
	$(PYTHON) dev/tests/agent_real.py $(AGENT_ARGS) --preflight-only

test-agent-real: preflight $(TARGET) agent-preflight verify-build-identity
	TRANSFORMERS_VERBOSITY=error $(PYTHON) dev/tests/agent_real.py $(AGENT_ARGS)

# The release path loads the model once for generic HTTP and all five official
# clients. The individual targets remain useful while diagnosing one surface.
test-release-real: preflight $(TARGET) agent-preflight verify-build-identity
	TRANSFORMERS_VERBOSITY=error $(PYTHON) dev/tests/agent_real.py $(AGENT_ARGS) \
		--http-smoke

# The model whose release-check also runs the persistent cache's smoke with
# --cached-states exact. One recurrent-state family is enough: the option
# changes the cached state's format, its cache namespace and its restore
# path, and no family specialises those.
EXACT_STATES_MODEL ?= mlx-community/Qwen3.8-27B-4bit

# BASELINE is a checkout whose build/ holds another build's splash.metallib,
# engine-tests/backend-benchmark and engine-tests/weight-digests: this build
# is compared with it on this machine in ABBA order, and so are their weight
# images (dev/benchmarks/backend_regression.py). Without it, the release
# scenarios characterize this build alone. ANE_FFN_SHARE, in [0, 1), is the
# prefill FFN's Neural Engine share every benchmark runs, rounded to whole
# channel units, instead of the one this build's start calibrates before the
# rounds (0: the GPU alone).
BASELINE ?=
ANE_FFN_SHARE ?=
ANE_FFN_SHARE_ARGS = $(if $(ANE_FFN_SHARE),--ane-ffn-share "$(ANE_FFN_SHARE)",)
test-performance-real: preflight $(TARGET) $(TEST_BACKEND_BENCHMARK) $(LIB) \
		$(if $(BASELINE),$(WEIGHT_DIGESTS))
	@mkdir -p "$(MODEL_RESULTS)"
	@$(BUILD_ID_PYTHON) $(BUILD_ID_SCRIPT) check --root . \
		--header $(BUILD_ID_HEADER) --stamp $(BUILD_ID_STAMP) \
		$(BUILD_ID_CONSTANT_ARGS) --binary $(TEST_BACKEND_BENCHMARK)
ifneq ($(BASELINE),)
	$(PYTHON) -m dev.benchmarks.backend_regression --baseline "$(BASELINE)" \
		--model-root "$(MODEL_ROOT)" --output-dir "$(MODEL_RESULTS)" \
		$(ANE_FFN_SHARE_ARGS) $(WEIGHT_DIGESTS_ARGS)
else
	@$(TEST_BACKEND_BENCHMARK) $(LIB) "$(MODEL_ROOT)" \
		--scenario decode,partial,short --samples 3 $(ANE_FFN_SHARE_ARGS) \
		--progress "$(MODEL_RESULTS)/backend-benchmark-progress.jsonl" \
		> "$(MODEL_RESULTS)/backend-benchmark.json" \
		&& $(PYTHON) -m json.tool "$(MODEL_RESULTS)/backend-benchmark.json" >/dev/null
	@echo "native backend characterization: PASS ($(MODEL_RESULTS)/backend-benchmark.json)"
endif

# The installed model served by this checkout's own server under
# PRESSURE_ARGS, the memory cap that makes it stream its routed experts, to
# the serving benchmark's three churn clients for PRESSURE_MINUTES
# (dev/benchmarks/serving/run.py), then the run checked on its own
# (check.py run): the experts streamed from the start, and the gates of
# docs/validate.md's Serving benchmark, G4, G8, G9, Store (no oscillation),
# Churn (its load window, every client served) and First token (no
# starvation). 5 minutes: on the M5 Pro at 18G the 35B's churn runs
# complete at least 78 requests in 15.
PRESSURE_ARGS ?= --max-memory 18G
PRESSURE_MINUTES ?= 5
PRESSURE_RESULTS = $(MODEL_RESULTS)/pressure
test-pressure-real: preflight $(TARGET) verify-build-identity
	@rm -rf "$(PRESSURE_RESULTS)"
	$(PYTHON) -m dev.benchmarks.serving.run --tree . --machine other --model "$(MODEL)" \
		--model-root "$(MODEL_ROOT)" --scenario churn --minutes $(PRESSURE_MINUTES) \
		--server-args="$(PRESSURE_ARGS)" --label pressure --out "$(PRESSURE_RESULTS)"
	$(PYTHON) -m dev.benchmarks.serving.check run "$(PRESSURE_RESULTS)" pressure \
		--minutes $(PRESSURE_MINUTES) --streamed

# The installer's restarts without the Hub, a full source hash and the
# digests of the weight images a load of the installation holds
# (docs/validate.md, Release check). WEIGHT_DIGESTS_ARGS, weight-digests'
# --expert-memory SIZE and --ple-memory SIZE as the runtime oracle takes them,
# streams the routed experts and the PLE table from their files, here and in
# both builds of the comparison with BASELINE, and leaves their bytes out of
# the images (dev/tools/weight_digests.mm).
WEIGHT_DIGESTS_ARGS ?=
verify-models: preflight $(TARGET) $(WEIGHT_DIGESTS) $(LIB)
	@$(PYTHON) dev/tools/installer_restarts.py $(MODEL_ARGS)
	@mkdir -p "$(MODEL_RESULTS)"
	@$(WEIGHT_DIGESTS) $(LIB) "$(MODEL_ROOT)" $(WEIGHT_DIGESTS_ARGS) \
		> "$(MODEL_RESULTS)/weights.json"
	@echo "weight images: $(MODEL_RESULTS)/weights.json"

# One model on this machine against BASELINE, a retained build that loads it
# (docs/validate.md, Release check); make check and test-sanitizers run once per
# source identity, check-native-metal and the agent clients once per machine.
release-check: preflight
	@test -n "$(BASELINE)" || { \
		echo "error: release-check compares with BASELINE, a retained build that loads the model" >&2; \
		exit 1; \
	}
	@test -z "$$(git status --porcelain)" || { \
		echo "error: release checkout is not clean" >&2; \
		git status --short >&2; \
		exit 1; \
	}
	$(MAKE) --no-print-directory verify-build-identity
	$(MAKE) --no-print-directory test-real
	$(MAKE) --no-print-directory verify-models
	$(MAKE) --no-print-directory test-http-real
	$(MAKE) --no-print-directory test-http-real \
		HTTP_SMOKE_ARGS="--persistent-cache --max-cache-disk 8G"
	$(if $(filter $(EXACT_STATES_MODEL),$(MODEL)),$(MAKE) --no-print-directory test-http-real \
		HTTP_SMOKE_ARGS="--persistent-cache --max-cache-disk 8G --cached-states exact")
	$(MAKE) --no-print-directory test-performance-real
	@test -z "$$(git status --porcelain)" || { \
		echo "error: release checkout is not clean" >&2; \
		git status --short >&2; \
		exit 1; \
	}
