# 7900XTX-INFRA-PATCH

Custom AMD RX 7900 XTX (`gfx1100` / RDNA3) ROCm/HIP kernel, HIP Graph fusion, and DPM tuning patches for `ggml-org/llama.cpp` — engineered for high-throughput, 200K-context inference of `Qwen4-35B-A3B` (`UD-Q8_K_XL` + MTP speculative decoding + DDR5-resident Engram).

On a dual RX 7900 XTX (`gfx1100`, ROCm 7.2.1, serial layer split `-sm layer`, `n_ctx=204800`, `q8_0` KV cache, MTP `n_max=1`, `-bs`), this stack pushes throughput from **`54.5 tok/s` → `100.9 tok/s`** (+85%) on short decode, **`94.03 tok/s`** at 50K context, and **`38.67 tok/s` → `84.58 tok/s`** (+118.7%, **2.19×**) at **196K context** with exact needle recall and `81°C / 78°C` peak junction temperatures.

---

## Upstream Base

- Repository: `ggml-org/llama.cpp` (`1.1.1-dev`, `LLM_ARCH_QWEN4EXP`)
- Base commit: `a4e5552dbbb8128d5a3335b7dafba40a45a24eac`
- Tested toolchain: ROCm `7.2.1`, Linux `6.8.0-151-generic`, target `gfx1100` (Wave32, 96 CUs, 32 KB 8-way L0 vector cache, 960 GB/s GDDR6)

---

## Performance Summary (Dual RX 7900 XTX, `n_ctx=204800`, `q8_0` KV, MTP `n_max=1`)

| Benchmark Tier | Stock Upstream (`OD_SCLK_min=2600`) | + Patch 01 + 02 | + Patch 03 + `-bs` | **+ Patch 04 (Full Stack)** | Gain vs Stock (`OD_SCLK_min=2600`) |
|---|---:|---:|---:|---:|---:|
| **Short 512-tok Code Decode** | `71.23` (`b=1`) / `~75` | `89.62 – 94.34 tok/s` | `100.31 tok/s` | **`100.91 tok/s`** | **`+35% – +42%`** (`+85%` vs default DPM) |
| **Short 512-tok Prose Decode** | — | `80.76 tok/s` | `91.34 tok/s` | **`91.89 tok/s`** | **`+13.8%`** vs P01+P02 |
| **50K Context Prefill / Decode** | — | `~3,200` / `82.29 tok/s` | `3,212.2` / `92.17 tok/s` | **`3,219.9` / `94.03 tok/s`** | Decode **`+14.3%`** vs P01+P02 |
| **196K Context Prefill** | `1,699.8 tok/s` (`115.5s`) | `2,906.8 tok/s` (`66.9s`) | `2,829.1 tok/s` (`69.1s`) | **`2,827.3 tok/s` (`69.1s`)** | **`+66.3%`** |
| **196K Context Decode** | `38.67 tok/s` | `69.74 tok/s` | `79.33 tok/s` | **`84.58 tok/s`** | **`+118.7%` (2.19×)** |

- **196K Needle Recall**: `PASS` (exact token + exact adjacent log line numbers at `195,494` tokens)
- **HIP Graphs**: 100% capture & replay across both target backbone AND MTP draft `process()`/`draft()` (`graph reallocs = 0 / 0`)
- **Full-Stress Telemetry (incl. 196K)**: Peak VRAM `24,137 / 24,079 MiB`, peak junction temp `81°C / 78°C`, `VmSwap = 0 kB`, zero `dmesg` GPU/OOM errors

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

### 3. `patches/03-mtp-dual-sched-multishape-graph.patch` (MTP Dual-Scheduler Graph Reuse + Multi-Shape HIP Graph Key)
Driven by split-level HIP Graph timeline profiling (`ctx_tgt` + `ctx_dft` end-to-end):
- **MTP Dual-Scheduler Graph Reuse (`src/llama-context.h`, `src/llama-context.cpp`)**:
  - Upstream `llama_context` maintained two `gf_res_prev[2]` arenas (`n_outputs == 0` vs `n_outputs > 0`) backed by a single `ggml_backend_sched`. Alternating MTP `process()` (`n_outputs == 0`) and `draft()` (`n_outputs == 1`) failed `gf_res_prev_active == res` on every single call, triggering full `sched_reset` + `build_graph` + `sched_alloc_graph` twice per step (`~1.45 ms/step` CPU stall).
  - Worse, standalone MTP models carry `n_layer_all = 41` metadata despite having only `n_layer_nextn = 1` active layer, mistakenly enabling `pipeline_parallel` (`n_copies = 4`) on a 1-layer model and rotating `sched->next_copy` (`copy 0↔2` / `copy 1↔3`) on every rebuild — permanently preventing HIP Graph warmup (`g0` forever).
  - Fix: gate `pipeline_parallel` on active layers (`n_layer_nextn` for `LLAMA_CONTEXT_TYPE_MTP`), and lazily attach a lightweight secondary `sched_no_out` **exclusively for decode-size (`n_tokens <= 8`) `n_outputs == 0` ubatches** on MTP / small-compute (`<= 128 MiB`) contexts (prefill continues using the primary `sched` buffer so long-context 196K prefill adds zero duplicate compute buffer in VRAM!). Both MTP `process()` and `draft()` lock into `g1` HIP Graph replay and cut CPU gap from `0.99+1.46 ms` → `0.22+0.19 ms` (`~1.5 ms/step` saved on top of `-bs`).
- **Multi-Shape HIP Graph Cache Key (`ggml/src/ggml-cuda/ggml-cuda.cu`)**:
  - Mixes `n_nodes` and first/mid/last tensor op+dimensions into `ggml_cuda_graph_get_key()` so batch-shape transitions within the same arena keep distinct cached HIP Graphs instead of resetting warmup.
- **Recommended Runtime Flag (`-bs` / `--backend-sampling`)**:
  - Offloads `top-k` onto GPU instead of copying `2 × 248,320 × 4 B` (`~2 MB`) FP32 logits over PCIe and sorting on CPU each step, saving **`~2.30 ms/step`** with identical sampled tokens (automatically falls back to CPU if a request uses grammar or reasoning budget).

### 4. `patches/04-qsa-zero-copy-indexer-fusion.patch` (QSA Zero-Copy `GET_ROWS` + `LIGHTNING_INDEXER` Fusion)
Driven by 196K per-op profiling and standalone `gfx1100` cold-L3 microbenchmarking:
- **Zero-Copy `{GET_ROWS, RESHAPE, (optional FILL), LIGHTNING_INDEXER}` Fusion (`lightning-indexer.cu`, `lightning-indexer.cuh`, `fusion.cu`)**:
  - Upstream QSA `build_qsa_sel()` gathered all `48,896` `Q8_0` pooled indexer keys (`6.61 MB`), dequantized and wrote them as `24.90 MB` of `F32` via `GET_ROWS`, and then `lightning_indexer_kernel_vec` read that `24.90 MB` **twice** (`49.80 MB`) under MTP `b=2` (`81.31 MB × 11 layers = 894 MB/step`).
  - Fuses `GET_ROWS + RESHAPE (+ FILL) + LIGHTNING_INDEXER` directly in `ggml-cuda` (100% `libggml-hip.so` only, zero `libllama` ABI change):
    - **Decode (`n_embd=128, n_head=4, n_batch<=4`)**: `lightning_indexer_kernel_vec_smallb_128x4` (`WARPS=4, K_VECS_PER_WARP=2`, compile-time unrolled `N_BATCH=1..4`) keeps `Q` and `W` in registers with **zero LDS and zero `__syncthreads()`**, preloads 2 `Q8_0` keys per warp via `pool_cells` with deferred scale multiplication, and shares each loaded key across all `N_BATCH` tokens (cutting per-layer traffic **11×** from `81.31 MB → 7.38 MB`, cold-L3 microbenchmark **`33.4 μs`** vs `~180 μs` upstream, and eliminating 22 launches/step).
    - **Prefill (`n_batch >= 16`) & Medium Batch (`5..15`)**: extends `lightning_indexer_kernel_tile` and `lightning_indexer_kernel_vec` with optional `row_idxs` & `w_const` so prefill skips `GET_ROWS` and `FILL` as well.
  - Lifts 196K Decode **`79.33 → 84.58 tok/s`** (`+6.6%`, **`2.19×` upstream**) and 50K Decode **`92.17 → 94.03 tok/s`** while lowering peak VRAM by `12–14 MiB`.

### 5. Combined Patch & Tooling
- `patches/rdna3-gfx1100-full.patch` — All 13 modified files in standard `git apply` / `patch -p1` format.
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
  -ot per_layer_token_embd=CPU -bs \
  --no-mmproj-offload --cache-ram 16384 --ctx-checkpoints 64
```

---

## License

MIT (matching `llama.cpp`).
