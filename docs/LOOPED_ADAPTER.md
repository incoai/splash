# Looped Qwen3.8 Adapters (`--loop-adapter`)

Opt-in recurrent-depth ("looped transformer") adapter support for Splash on Apple Silicon (Metal + DFlash2 speculative decoding), covering both:

- **Looped `Qwen3.8-27B`** (`qwen3_5`, 64-layer dense, single residual stream `H=5120`) — e.g. [`sliderforthewin/Looped-Qwen3.8-27B`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) (`v3.1/ckpt_200.safetensors`)
- **Looped `Qwen3.8-Flash-Next`** (`qwen4_exp`, 48-layer `125B-A6B` Sparse MoE + `51.2B` PLE + 4-stream Hyper-Connections `4 × 2560 = 10240`) — e.g. [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) (`ckpt_final.safetensors`)

When `--loop-adapter` is omitted (and no `loop_adapter.safetensors` is present beside the model), Splash runs the unmodified stock forward path with zero overhead.

## CLI Options & Auto-Detection

| Option | Description |
| --- | --- |
| `--loop-adapter FILE` | Path to a looped adapter `.safetensors` checkpoint. |
| `--loop-passes N` | Number of recurrent passes `T` over the core layers (`1..8`; `1` = stock). |
| `--loop-cd-omega F` | Optional LoopCD-Hidden contrastive exit weight `ω` (default `0.0` for `Qwen3.8-Flash-Next`, `0.25` when auto-detected on `Qwen3.8-27B`). |

### Auto-Detection (LM Studio / Drop-In)

If `--loop-adapter` is omitted on a `Qwen3.8-27B` or `Qwen3.8-Flash-Next` model and a file named `loop_adapter.safetensors` is placed in the model directory (or beside the GGUF target / symlink destination), Splash automatically loads it with:

- `Qwen3.8-27B`: `T = 2, ω = 0.25`
- `Qwen3.8-Flash-Next`: `T = 2, ω = 0.0`

## Quick Start

### 1. Looped `Qwen3.8-Flash-Next` (`125B-A6B` MoE + `51.2B` PLE)

```bash
# Download the 268 MB MIT-licensed adapter
hf download alesha-pro/Looped-Qwen3.8-Flash-Next ckpt_final.safetensors --local-dir ./loop_adapter_flash

# Launch Splash with DFlash2 + Looped T=2 (64 effective layers)
python -m server.server /path/to/prepared-flash-next \
  --model unsloth/Qwen3.8-Flash-Next-GGUF \
  --binary ./build/splash \
  --loop-adapter ./loop_adapter_flash/ckpt_final.safetensors \
  --loop-passes 2 \
  --loop-cd-omega 0.0
```

### 2. Looped `Qwen3.8-27B` (Dense)

```bash
# Download the v3.1 adapter
hf download sliderforthewin/Looped-Qwen3.8-27B v3.1/ckpt_200.safetensors --local-dir ./loop_adapter_27b

# Launch Splash with DFlash2 + Looped T=2, omega=0.25 (80 effective layers)
python -m server.server /path/to/prepared-27b \
  --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M \
  --binary ./build/splash \
  --loop-adapter ./loop_adapter_27b/v3.1/ckpt_200.safetensors \
  --loop-passes 2 \
  --loop-cd-omega 0.25
```

## Architecture & Implementation Highlights

- **Zero base-weight duplication**: Extra core passes reuse the frozen quantized weights (and streamed/resident MoE experts) of pass `0`.
- **Per-pass isolated caches**: KV pages, GDN recurrent/conv states, and QSA block-indexer pending keys expand from `48 -> 64` (`T=2`) on `Qwen3.8-Flash-Next` and `64 -> 80` (`T=2`) / `96` (`T=3`) on `Qwen3.8-27B`, so recurrent passes never alias pass `0` state.
- **DFlash2 speculative decoding preserved**: Physical draft capture layers automatically map to their final recurrent application layers (e.g. `[5, 15, 25, 35, 45] -> [5, 15, 41, 51, 61]` for Flash-Next `T=2`).
- **4-stream Hyper-Connection Metal kernels** (`runtime/metal/kernels/shared/looped_qwen.metal`):
  - FP32 `HCWorkspaceEntry` (per-stream `GroupedRMSNorm` with `eps=1e-6`, per-stream anchor RMS scaling, pre-folded `tanh(g_s)` / `g_m` gates)
  - FP32 `HCCrossPassMixer` (per-stream `GroupedRMSNorm` + pre-folded `delta_kappa` / `gamma`)
  - FP32 ratio-preserving global `LoopCD-Hidden`
  - Fused LoRA B + slice addition for BF16 projections (`GDN qkv/z/b/a/out`, `QSA q/k/v/o`, `shared_expert gate/up/down`) and FP32 MoE router scores (`mlp.gate`)
- **GDN Tiled head-order compatibility**: Automatically reorders `linear_attn.out_proj.lora_a` columns from Grouped to Tiled head order (`GDN_TILED_HEADS`) when loading GGUF models.

## Apple M5 Max (128 GB) Benchmarks

Measured on **Apple M5 Max (128 GB Unified Memory)** with DFlash2 enabled (`temperature=0.7, top_p=0.95, seed=42, max_tokens=4096`):

### `Qwen3.8-Flash-Next` (`UD-Q3_K_XL` + `DFlash2`)

| Prompt | Stock `T=1` (48 layers) | **Looped `T=2` (64 eff. layers, `ω=0.0`)** | Delta |
| --- | --- | --- | --- |
| `math_square` | 1,874 tok / 12.62s (148.5 tok/s, 4,267 think chars, correct) | **1,330 tok / 11.97s (111.2 tok/s, 2,455 think chars, correct)** | **-29.0% tok, -42.5% think, -5.2% wall time** |
| `coding_bucket` | 4,096 tok **cap hit** / 34.01s (120.4 tok/s, 0 content chars) | **2,363 tok / 24.58s (96.1 tok/s, 1,487 content chars, clean stop)** | **-42.3% tok, -27.7% wall time, solved** |

### `Qwen3.8-27B` (`UD-Q4_K_M` + `DFlash2`)

| Prompt | Stock `T=1` (64 layers) | **Looped `T=2` (80 eff. layers, `ω=0.25`)** | Delta |
| --- | --- | --- | --- |
| `math_square` | 1,847 tok / 15.30s (120.7 tok/s, correct) | **989 tok / 7.93s (124.7 tok/s, -62.4% think, correct)** | **-46.5% tok, ~1.93x faster wall time** |
| `coding_bucket` | 4,096 tok **cap hit** / 48.98s (83.6 tok/s, 0 content chars) | **2,500 tok / 32.21s (77.6 tok/s, 1,408 content chars, clean stop)** | **-39.0% tok, -34.2% wall time, solved** |

## Testing

```bash
# Unit + Metal GPU parity test (pass optional 27B and Flash-Next adapter paths)
./build/looped_qwen38_test /path/to/27b_adapter.safetensors ./build/splash.metallib /path/to/flash_adapter.safetensors
```

## Credits

- Recurrent-depth architecture: [`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen) (MIT)
- `Looped-Qwen3.8-27B` checkpoint: [`sliderforthewin/Looped-Qwen3.8-27B`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B)
- `Looped-Qwen3.8-Flash-Next` checkpoint & CUDA/vLLM reference: [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) & [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata/tree/feat/looped-qwen4exp) (MIT)
- Apple Silicon inference engine: [`incoai/splash`](https://github.com/incoai/splash) (Apache-2.0)
