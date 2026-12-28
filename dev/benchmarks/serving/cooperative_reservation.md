# Cooperative idle reservation reference contract

Proposed optional serving benchmark helper for discussion in Splash issue #1239. This Python reference serializes cooperating callers of an exclusively owned runtime. It is an executable reference for the idle-only admission/ownership contract, not engine-native admission or an operating-system memory reservation. The raw endpoint of a shared server remains outside the reference controller's authority.

## Behavior

An owner attempts a bounded hold while no cooperative inference is in-flight. The existing native release/status callbacks verify released weights and an observed model process-group footprint preference. A new cooperating request is refused during acquisition, hold, expiry and fault. Repeated hold acquisition on an already-released instance checks readiness without redundant release or claiming additional reclaimed bytes. A native restore in progress is refused. The owner explicitly finishes the current hold after independent work ends; the finish operation itself does not restore weights. The next admitted request uses the existing runtime behavior. Expiry alone cannot wake weights while declared foreground work may still be active. A stale/fabricated handle cannot finish the current reservation. The runtime owner maintains process cleanup and existing native resource guards.

For upstream integration, use the existing serving harness and status observations. Keep ordinary release endpoint semantics and scheduler defaults. A later engine-side hold, if maintainers agree, should protect admission and restoration across all authenticated clients at the existing lifecycle boundary. Active-stream parking and runtime budget changes are separate, larger work. The reference deliberately does not suspend active requests, introduce a native protocol or change memory governor behavior.

Model-free checks are in `dev/tests/tools/test_cooperative_reservation.py`. The tested MLX reference application is provided separately with fixed ordinary text and numerical workloads. It compares immediate native restore on a legitimate arriving request, manual client waiting, and a cooperative hold. All three execute the same useful work. The control demonstrates a real memory/latency trade-off, while manual waiting demonstrates the best-case result if all callers already respect the schedule. The benchmark implementation uses a local installed Splash adapter and needs maintainer input before adapting it to upstream's launcher conventions. No engine build or native test claim is made for this reference patch.

## Existing MLX reference measurements

On an Apple M5 Mac with 32 GiB unified memory, macOS 27.2.1, installed Splash 1.9.2, Qwen4 35B-A3B 4-bit MLX and the already installed compatible DFlash2 draft, the text and numerical reference harness used a 10 GiB cap and 8192 context tokens. The departing request was completed and a fixed text request became eligible one second after independently verified numerical foreground work started. The release arm waits for verified readiness. These are native installed-runtime measurements with a Python cooperative admission contract.

The three counterbalanced scheduled rounds compared Splash's 600-second default, manual idle release followed by waiting, and the cooperating reference. All 18 text responses and nine numerical tasks were correct. Eight trials qualified with normal sampled memory pressure and zero added swap. The third default trial completed correctly but added 2.06 MiB swap and was excluded from qualified aggregates.

| Qualified marginal median | Default (2) | Manual (3) | Cooperative reference (3) |
| --- | ---: | ---: | ---: |
| Time-weighted foreground inference footprint (GiB) | 9.46 | 1.18 | 1.20 |
| Complete episode including release (s) | 5.77 | 8.32 | 8.27 |
| Arrival-to-answer (s) | 1.14 | 6.76 | 6.70 |

In the two fully qualifying matched rounds the reference reduced foreground inference footprint by a paired median 86.85% with a 43.11% greater total episode time. The predeclared three-arm qualification goal remained unmet. All three manual/reference pairs qualified independently; their secondary median paired end-to-end difference was −0.25% and footprint reduction 0.31%, consistent with equivalent behavior. Native request admission across independent clients is the feature question.

A separate ordinary installed-runtime release/next-request lifecycle at the same profile observed 9.57 GiB warm footprint, 1.39 GiB after 0.457 s verified release, and 9.60 GiB after the next correct text response, with one native restore and no incremental swap. The installed runtime reported no reservation capability.

The reproducible model-specific harness and sanitized measurement data are supplied separately for discussion alongside this optional reference helper. The helper is deliberately limited to cooperating clients and needs no new native engine behavior. This benchmark-only contribution adds no production engine lines or native protocol changes.
