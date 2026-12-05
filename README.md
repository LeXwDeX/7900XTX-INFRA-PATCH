# 7900XTX-INFRA-PATCH

Custom AMD RX 7900 XTX (`gfx1100` / RDNA3) ROCm/HIP kernel, HIP Graph fusion, and DPM tuning patches for `ggml-org/llama.cpp` — engineered for high-throughput, 200K-context inference of `Qwen4-35B-A3B` (`UD-Q8_K_XL` + MTP speculative decoding + DDR5-resident Engram).

On a dual RX 7900 XTX (`gfx1100`, ROCm 7.2.1, serial layer split `-sm layer`, `n_ctx=204800`, `q8_0` KV cache, MTP `n_max=1`), this stack pushes throughput from **`54.5 tok/s` → `94.34 tok/s`** (+73%) on short decode and **`38.67 tok/s` → `69.74 tok/s`** (+80.3%) at **196K context** with exact needle recall and `75°C / 77°C` peak junction temperatures.

---

## Upstream Base

- Repository: `ggml-org/llama.cpp` (`1.1.1-dev`, `LLM_ARCH_QWEN4EXP`)
- Base commit: `a4e5552dbbb8128d5a3335b7dafba40a45a24eac`
- Tested toolchain: ROCm `7.2.1`, Linux `6.8.0-151-generic`, target `gfx1100` (Wave32, 96 CUs, 32 KB 8-way L0 vector cache, 960 GB/s GDDR6)

---

## Performance Summary (Dual RX 7900 XTX, `n_ctx=204800`, `q8_0` KV, MTP `n_max=1`)

| Benchmark Tier | Stock Upstream (Default DPM) | Stock Upstream (`OD_SCLK_min=2600`) | + Patch 01 (DeltaNet / QSA) | **+ Patch 01 + 02 (Full Stack)** | Gain vs Stock (`OD_SCLK_min=2600`) |
|---|---:|---:|---:|---:|---:|
| **Short 512-tok Decode** | `~54.5 tok/s` | `71.23` (`b=1`) / `~75` | `76.74 tok/s` | **`91.49 – 94.34 tok/s`** | **`+22% – +32%`** |
| **67K Context Prefill / Decode** | — | — | `3,069.7` / `62.75 tok/s` | **`3,234.9` / `74.84 tok/s`** | Decode **`+19.3%`** vs P01 |
| **196K Context Prefill** | `1,674.3 tok/s` (`117s`) | `1,699.8 tok/s` (`115.5s`) | `2,949.6 tok/s` (`66.5s`) | **`2,906.8 tok/s` (`66.9s`)** | **`+71.0%`** |
| **196K Context Decode** | `33.42 tok/s` | `38.67 tok/s` | `61.80 tok/s` | **`69.74 tok/s`** | **`+80.3%`** |

- **196K Needle Recall**: `PASS` (exact token + exact adjacent log line numbers at `194,386` tokens)
- **HIP Graphs**: 100% capture & replay (`graph reallocs = 0 / 0`)
- **452s Full-Stress Telemetry (incl. 196K)**: Peak VRAM `24,231 / 23,845 MiB`, peak junction temp `75°C / 77°C`, `VmSwap = 0 kB`, zero `dmesg` GPU/OOM errors

---

## What's Inside

### 1. `patches/01-deltanet-qsa-sparse-rdna3.patch` (DeltaNet + QSA Long-Context Acceleration)
- **`ggml/src/ggml-cuda/gated-delta-net-mma.cu`**: Enables `GGML_CUDA_CC_IS_RDNA3_0(info.cc)` to dispatch `gdn_single<16, 64>` WMMA across all 30 Gated DeltaNet layers.
- **`ggml/src/ggml-cuda/fattn.cu`**: Enables `amd_wmma_available(cc)` sparse compaction for QSA Prefill with a `ncols1 * ncols2 >= 16` guard (prevents `NO_DEVICE_CODE` on `ncols1=1, ncols2=8`).
- **`ggml/src/ggml-cuda/fattn-vec.cuh`**: Adds warp-level 32-row `-inf` mask skip (`ggml_cuda_any`) and V-stage zero-weight skip gated on `k_VKQ_max >= 4096` for QSA long-context Decode (zero short-context regression).

### 2. `patches/02-bf16-mmvf-mmvq-mhc-fusion.patch` (RDNA3 Bandwidth & HIP Graph Micro-Op Fusion)
Driven by per-op `hipEvent` profiling under live MTP (`b=2`) execution and standalone RDNA3 microbenchmarking (`tools/bench_bf16_mmvf.hip`):
- **RDNA3 Two-Regime 128-bit (`uint4`) BF16 `mmvf` + `b<=4` Shared-Expert Fusion (`mmvf.cu`, `fusion.cu`)**:
  - Upstream HIP `mmvf` used 32-bit scalar loads and 2× `__syncthreads()` per output column (4 barriers at `b=2`), capping `2048×12288` at ~`602 GB/s` and `256×8192` at ~`202 GB/s`, while disabling `Gate+Up+GLU` fusion for `b > 1`.
  - Independent microbenchmarking exposed RDNA3's **4 KB L0 cache-set aliasing** (`32 KB / 8 ways = 4096 B`) when striding across `2048`-element (`4096 B`) BF16 rows.
  - **Regime A (`K >= 1024`)**: 4-wave collaborative single-row kernel with 128-bit `uint4` loads, dual FMA accumulators (`v_dual_fmac_f32`), and **one single `__syncthreads()`** across all `ncols_dst` → **`810.9 GB/s`** on `2048×12288` (`83.59 → 62.07 μs`).
  - **Regime B (`K < 1024`)**: 1-wave/row, 4 waves/block, **zero LDS / zero barriers** → **`2.51×` faster** on `256×8192` (`20.72 → 8.26 μs`).
  - Enables `b <= 4` bias-free BF16 `Gate+Up+GLU` fusion on RDNA3 (collapses 40 shared experts from 120 launches to 40 at `b=2`).
- **RDNA3 `mmvq` `Q8_0` Multi-Token Concurrency Fix (`mmvq.cu`)**:
  - `MMVQ_PARAMETERS_RDNA3_0` fell through to `nwarps = 1` for `ncols_dst >= 2`, starving 96 CUs on `q8_0_8192x260` (260 rows, only `119 GB/s`) and `q8_0_2048x64` (64 rows).
  - Sets `GGML_TYPE_Q8_0` to `nwarps = 8` for `ncols_dst == 2` and `nwarps = 4` for `ncols_dst == 3..4`.
- **mHC 4-Stream & Shared-Expert HIP Graph Fusions (`dsv4-hc.cu`, `dsv4-hc.cuh`, `fusion.cu`)**:
  - **3A**: `{UNARY(SIGMOID), SCALE, DSV4_HC_POST}` 3-op fusion (upstream only matched the 4-op chain before `w_down_inject` merging; eliminates **164 launches/step**).
  - **3B**: `{SCALE, VIEW, UNARY(SILU)}` dual-output fusion (eliminates **82 launches/step**).
  - **3C**: `{MUL_MAT(BF16), RESHAPE, DSV4_HC_PRE}` zero-barrier RDNA3 fusion (eliminates **82 launches/step** and `10.2 MB/step` of intermediate `gate` VRAM traffic while reusing `lo` across all 4 streams).
  - **3D**: `{MUL_MAT(F32, M=1), UNARY(SIGMOID), MUL, ADD}` single-workgroup `float4` shared-expert gate fusion (eliminates **123 launches/step**).
  - Combined with `b<=4` shared-expert GLU fusion, cuts **~580 GPU kernel launches per MTP step**.

### 3. Combined Patch & Tooling
- `patches/rdna3-gfx1100-full.patch` — All 8 modified files in standard `git apply` / `patch -p1` format.
- `scripts/apply-and-build.sh` — One-command apply + ROCm `gfx1100` build (supports `TASKSET_CPUS` for E-core thermal-safe builds).
- `scripts/rdna3-dpm-tune.sh` — RX 7900 XTX `dpm=auto` + `OD_SCLK_min=2600 MHz` tuning script.
- `scripts/bench-qwen4-tiers.py` — Reproducible Short + 67K + 196K needle & throughput benchmark.
- `tools/bench_bf16_mmvf.hip` — Standalone 11-kernel BF16 GEMV microbenchmark used to validate RDNA3 L0 cache behavior (`hipcc -O3 --offload-arch=gfx1100 tools/bench_bf16_mmvf.hip -o bench_bf16_mmvf`).

---

## Quick Start

```bash
# 1. Clone llama.cpp at the tested base commit (or latest master)
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout a4e5552dbbb8128d5a3335b7dafba40a45a24eac

# 2. Apply all RX 7900 XTX patches and build for gfx1100
cd /path/to/7900XTX-INFRA-PATCH
./scripts/apply-and-build.sh /path/to/llama.cpp /path/to/llama.cpp/build-rdna3

# 3. (Optional, recommended) Tune RX 7900 XTX DPM SCLK floor (requires amdgpu.ppfeaturemask=0xffffffff)
sudo SCLK_MIN_MHZ=2600 VO_OFFSET_MV=-50 ./scripts/rdna3-dpm-tune.sh

# 4. Run 3-tier verification benchmark against llama-server
python3 scripts/bench-qwen4-tiers.py --url http://127.0.0.1:8080 --model Qwen4-35B-A3B
```

### Reference `llama-server` Launch Flags (Dual 7900 XTX, 200K Context, 64 GiB DDR5)

```bash
llama-server \
  -m Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
  -md mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --spec-draft-n-ubatch 128 --spec-draft-n-max 1 \
  -sm layer -ts 53,47 \
  -c 204800 -np 1 -b 4096 -ub 1024 \
  -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 \
  -ot per_layer_token_embd=CPU \
  --no-mmproj-offload --cache-ram 16384 --ctx-checkpoints 64
```

---

## License

MIT (matching `llama.cpp`).
