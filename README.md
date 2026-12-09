# 7900XTX-INFRA-PATCH

Custom AMD RX 7900 XTX (`gfx1100` / RDNA3) ROCm/HIP kernel, HIP Graph fusion, and DPM tuning patches for `ggml-org/llama.cpp` — engineered for high-throughput, 200K-context inference of `Qwen4-35B-A3B` (`UD-Q8_K_XL` + MTP speculative decoding + DDR5-resident Engram).

On a dual RX 7900 XTX (`gfx1100`, ROCm 7.2.1, serial layer split `-sm layer -ts 53,47`, `n_ctx=204800`, `-np 2 --kv-unified`, `q8_0` KV cache, stacked `draft-mtp,ngram-mod 12/2/7`, `--spec-draft-n-ubatch 4096`, `-bs`), this 11-patch stack + selective `BF16 → Q8_0` repacking + verified RDNA3 OverDrive tuning (`OD_MCLK=1350 MHz`, `OD_SCLK_min=2750 MHz`, `-50 mV`, `dpm=auto`) pushes live throughput from **`54.5 tok/s` → `276.3 tok/s`** on code editing (`93.2%` acceptance), **`129–132 tok/s`** (`13.30–13.64 ms/step`) on prose decode, **`4,530 tok/s` (`14.85s`)** on 67K prefill (`96.8%` of the zero-MTP hardware ceiling), **`4,109–4,229 tok/s` (`46.0–47.7s`, `2.48×` upstream)** prefill & **`15.20 ms/step` (`113.3 tok/s`, `2.93×` upstream)** prose decode / **`263.7 tok/s` (`23.36 ms/step`, `+44.3%` over Patch 10!)** code-edit decode at **196K context**, and **`381.9 tok/s` mixed 67K+short / `411.3 tok/s` 2-way code steady aggregate** under `-np 2 --kv-unified` — all with `23.45 / 22.99 GiB` steady VRAM (`>1.1 GiB` free headroom per card), `81°C / 75°C` peak junction & `72°C / 67°C` peak memory temps, `VmSwap = 0 kB`, 0 GPU/VRAM errors across 480 GiB full-VRAM stress, and `+0.42%` (`+0.0129`) PPL delta over 8K tokens.

---

## Upstream Base

- Repository: `ggml-org/llama.cpp` (`1.1.1-dev`, `LLM_ARCH_QWEN4EXP`)
- Base commit: `a4e5552dbbb8128d5a3335b7dafba40a45a24eac`
- Tested toolchain: ROCm `7.2.1`, Linux `6.8.0-151-generic`, target `gfx1100` (Wave32, 96 CUs, 32 KB 8-way L0 vector cache, 960 GB/s GDDR6)

---

## Performance Summary (Dual RX 7900 XTX, `n_ctx=204800`, `-np 2 --kv-unified`, `q8_0` KV, `draft-mtp,ngram-mod`)

| Benchmark Tier | Stock Upstream (`OD_SCLK_min=2600`) | + Patch 01–07 + Repack | + Patch 10 (`MTP KV-Only` + Async + `M1350/S2750`) | **+ Patch 11 (`QSA Sparse kv_rows`, `B=1..16`)** | Gain |
|---|---:|---:|---:|---:|---:|
| **Short Prose Decode** | — | `110.48 tok/s` (`15.7 ms/step`) | `131.62 tok/s` (`13.30 ms/step`) | **`129.4–131.6 tok/s`** (`13.30–13.64 ms/step`, `<8K` bit-exact) | **`+63%`** vs P01+P02 |
| **Short Code Edit Decode** | `71.23` (`54.5` default DPM) | `121.05 tok/s` (`15.40 ms/step`) | `139.3–265.0 tok/s` | **`139.3–276.3 tok/s`** (`93.2%` acc, `<8K` bit-exact) | **`2.56×–5.07×`** vs default DPM |
| **67K Prefill (`67K` tok)** | — | `3,196.9 tok/s` (`50K`) | `4,530.4 tok/s` (`14.85s`) | **`4,433–4,530 tok/s` (`14.85–15.08s`, `96.8%` of zero-MTP ceiling)** | **`+41.7%`** vs P07 |
| **67K Code Edit (`B=8` `ngram-mod`)** | — | — | `252.18 tok/s` (`24.80 ms/step`) | **`293.75 tok/s` (`21.29 ms/step`, `-3.51 ms/step`!)** | **`+16.5%`** vs P10 |
| **2-Way 67K + Short Mixed** | — (`-np 1` serial) | — | `273.02 tok/s` (`wall 4.12s`) | **`318.7–381.9 tok/s` steady (`S0_67K=187.2 + S1_short=194.7`)** | **`+16.7%`** vs P10 (A/B) |
| **196K Prefill (`195.9K` tok)** | `1,699.8 tok/s` (`115.5s`) | `2,834.7 tok/s` (`69.0s`) | `4,223–4,229 tok/s` (`46.0s`) | **`4,109–4,229 tok/s` (`46.0–47.7s`)** | **`2.48×` (`-69.5s`)** |
| **196K Prose Decode (`B=2` MTP)** | `38.67 tok/s` | `106.05 tok/s` (`18.39 ms/step`) | `107.52 tok/s` (`16.02 ms/step`) | **`113.31–114.15 tok/s` (`15.20–15.28 ms/step`, `needle=True`)** | **`2.93×–2.95×`** vs Stock (`+6.2%` vs P10) |
| **196K Code Edit (`B=8` `ngram-mod`)** | — | — | `182.75 tok/s` (`33.72 ms/step`) | **`263.74–264.22 tok/s` (`23.32–23.36 ms/step`, `-10.40 ms/step`!)** | **`+44.6%`** vs P10! |
| **2-Way Concurrent Code (Short)** | — (`-np 1` serial) | — | `205.11 tok/s` (512-tok) | **`411.30 tok/s` steady (`315.1` wall on code edit)** | **`3.6×–7.5×`** aggregate |

- **196K Needle Recall & Exactness**: `PASS` (`needle=True` across all `67K` & `196K` prose, code-edit, and 2-way mixed tiers); Patch 11 passes **13/13** isolated unit & end-to-end QSA tests (`8/8` `ggml_top_k_rows` + `ggml_top_k_rows_mask` GPU-vs-CPU bit-exact `0` mismatches; `5/5` E2E `Q8_0` `fattn_ext_rows` vs dense `max_abs <= 1.30e-4`, `0` NaNs) and preserves **100% bit-exact SHA** on `< 8192` contexts
- **Objective Quality Gate**: All Patch 06–11 unit tests pass with **zero VGPR spills**; selective repack 8-chunk PPL `3.0729 → 3.0858` (`+0.420%`)
- **Steady-State Telemetry (incl. 196K + 2-Way)**: Steady VRAM **`23,450 / 22,993 MiB`** (`>1.11 / 1.56 GiB` free headroom per card), peak junction temp **`81°C / 75°C`**, peak memory temp **`72°C / 67°C`**, `VmSwap = 0 kB`, zero `dmesg` GPU/OOM errors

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

### 5. `patches/05-fast11-topk-hip.patch` (HIP 11-Bit Histogram-Filter Top-K)
Driven by 196K QSA + backend-sampling (`-bs` / `ctx_dft`) profiling and standalone `gfx1100` microbenchmarking:
- **Replaces 10-launch 4-pass 8-bit Radix (`top-k.cu`) on ROCm/HIP (`ncols >= 2048`)**:
  - Upstream `top_k_radix_cuda` launched 10 separate kernels per call (5 full memory passes over `src` + serial `tid==0` scan in `top_k_radix_select`), hitting both QSA (`48,896×2 → 512`, ×11 layers/step) and backend sampling (`248,320×2 → 20`, `248,320×1 → 10` on every step including short context).
  - Our `top_k_fast11_cuda` runs only **2 `float4`-vectorized passes** over `src`:
    1. `top_k_fast11_hist` builds a 2048-bin (11-bit top prefix, 8 KB LDS) histogram per block and reduces to L2.
    2. `top_k_fast11_select` executes a parallel warp-scan across all 2048 bins to locate the threshold bucket.
    3. `top_k_fast11_filter` writes `(key >> 21) > bin_t` directly to `dst` and compacts `(key >> 21) == bin_t` candidates.
    4. `top_k_fast11_finish` resolves the exact remaining 21 bits (`11+10` bit LDS radix) in a single block per row, with a seamless **in-place GPU overflow fallback** over `src` if `cand_count > max_cand` (100% HIP Graph safe, verified 7/7 on adversarial all-zeros / all-`-inf` / low-10-bit tie / odd-width corner cases).
  - Standalone `gfx1100` microbenchmark: **`3.27×`** on `48896×2→512` (`87.8 → 26.9 μs`), **`3.31×`** on `12544×2→512`, **`4.92×–4.97×`** on `248320→20/10` (`117 → 23.8 μs`), **`2.59×`** on `48896×128→512` prefill.
  - End-to-end: lifts Short Code **`100.91 → 101.92 tok/s`**, Short Prose **`91.89 → 92.82 tok/s`**, 50K **`94.03 → 95.83 tok/s`**, 196K Prefill **`2,827 → 2,885.5 tok/s`** & Decode **`84.58 → 86.12 tok/s` (`2.23×` upstream)**, while freeing **`~304 MiB`** scratch/graph VRAM on GPU 1.

### 6. `patches/06-rdna3-q8-f32-direct-mmvq.patch` (RDNA3 Direct `Q8_0 × F32` 128-Bit `uint4` MMVQ + MoE, Zero `quantize_row_q8_1`)
Driven by cold-L3 HIP Graph microbenchmarking (`tools/bench_q8_kernels.hip`) on `gfx1100`:
- **Root Cause Identified**: Upstream `ggml_cuda_mul_mat_vec_q` launched a separate `quantize_row_q8_1_cuda` kernel + inter-kernel drain barrier (`~7–11 μs` tax) before every single `Q8_0` `MUL_MAT` and `MUL_MAT_ID` (~285 extra launches & barriers per MTP step), read `34-byte` `block_q8_0` weights via 16-bit `get_int_b2` scalar loads, and used an 8-warp LDS reduction even for 1–2 K-loop iterations (`4096×2048` stalled at `364 GB/s`, `8192×260` at `270 GB/s`).
- **RDNA3 Direct `Q8_0 × F32` Fast Path (`ggml/src/ggml-cuda/mmvq.cu`, 0 `libllama` ABI change)**:
  - **Dense `MUL_MAT` (`B = 1..4`)**: `mul_mat_vec_q8_0_f32_rdna3<B, 4>` reads `F32` activations directly from L2/L0 (zero `quantize_row_q8_1` launch, zero activation quantization error!), loads `block_q8_0->qs` via hardware unaligned 128-bit `uint4` (`2 lanes/block`), reuses each weight load across all `B` tokens, and finishes with 4-wave warp-reduce + single `__syncthreads()`.
  - **MoE `MUL_MAT_ID` (`B = 1..8`, incl. 6-op Routed+Shared Fusion)**: `mul_mat_vec_q8_0_f32_moe_rdna3<R, has_fusion>` eliminates `quantize_row_q8_1` on all MoE layers (`R=1` for dual up+gate+shared fused experts, `R=2` for unfused `ffn_down_exps`, zero LDS/barriers).
- **Standalone Cold-L3 Microbenchmark (`B=2`, `gfx1100`)**: `4096×2048` **`1.82×`** (`24.45 → 13.42 μs`, `364 → 664 GB/s`), `8192×260` **`1.55×`** (`8.39 → 5.42 μs`), `2048×8192` **`1.28×`** (`31.48 → 24.57 μs`), `MoE ffn_down` **`1.26×`** (`28.11 → 22.34 μs`), `2048×12288` **`1.20×`** (`41.87 → 35.04 μs`, `763 GB/s`), `MoE 6-op routed+shared` **`1.18×`** (`49.67 → 42.05 μs`, `742 GB/s`), `2048×248320` **`860 GB/s`**.
- **End-to-End**: Lifts Short Code **`105.07 → 112.91 tok/s`** (`+7.5%`, **`2.07×` upstream**, with MTP acceptance rising `81.9% → 86.5%` thanks to exact `Q8_0 × F32` precision!), Short Prose **`96.10 → 99.53 tok/s`**, 50K **`101.72 → 106.75 tok/s`**, 196K **`93.60 → 97.06 tok/s` (`2.51×` upstream)**, while dropping 196K peak junction temps to **`75°C / 72°C`**.

### 7. `patches/07-rdna3-fusion3d-deltanet-f32-mmvf.patch` (Fusion 3D Alias Fix + DeltaNet/QSA Small-Op Graph Fusions + RDNA3 `float4` F32 MMVF)
Driven by live decode graph dumping (`2,089` executed nodes/step) and cold-L3 HIP Graph microbenchmarking (`tools/bench_wave53_kernels.hip`), which revealed a **`~3.20 μs` per-launch floor** inside HIP Graphs on `gfx1100`:
- **Fix Patch 02 Fusion 3D (`shexp_gate_mul_add`, `fusion.cu`, 40/40 trunk + MTP hits, `-120` launches/step, `-405 μs/step`)**:
  - `ggml_gallocr` allocates `ffn_out` (`ADD`) in-place over `ffn_moe_out` (`add->src[0]`), causing generic `ggml_cuda_check_fusion_memory_ranges` to reject Fusion 3D on every layer.
  - Because `dsv4_shexp_gate_mul_add_f32` finishes reading `w_sg`/`cur` before `__syncthreads()` and performs exact element-wise `shexp * g + moe → dst` afterward, exact base-pointer aliasing (`dst->data == moe->data` or `shexp->data`) is race-free while overlap with `w_sg`/`cur` remains forbidden (`13.21 → 3.33 μs`, **`3.97×`**).
- **Fusion 3E — DeltaNet `beta_alpha` 4-Op Gating (`dsv4-hc.cu`, `fusion.cu`, 30/30 hits, `-90` launches/step, `-275 μs/step`)**:
  - Collapses `{ADD(alpha, dt), UNARY(SOFTPLUS), MUL(*, ssm_a), RESHAPE, VIEW(beta), UNARY(SIGMOID)}` into one 64-thread kernel (`dsv4_gdn_beta_alpha_gate_f32`) writing both `gate` and `beta_sigmoid` (`12.35 → 3.20 μs`, **`3.86×`**), cleanly handling read-only external `VIEW` outputs in `ggml_can_fuse_subgraph`.
- **Fusion 3F — DeltaNet `build_norm_gated` (`dsv4-hc.cu`, `fusion.cu`, 30/30 hits, `-60` launches/step, `-184 μs/step`)**:
  - Collapses `{RMS_NORM(D=128), MUL(w), VIEW(z), VIEW(z_2d), UNARY(SIGMOID), MUL}` into one zero-LDS, zero-barrier 1-warp/head `float4` kernel (`dsv4_rms_norm_mul_sigmoid_mul_128_f32`, `9.32 → 3.20 μs`, **`2.91×`**), reading strided `z_2d` directly without materializing `norm` or `sigmoid(z)` (`-1.92 MB/step`).
- **Fusion 3G — DeltaNet Coalesced `CONT(transpose) + SSM_CONV(d=4) + SILU` (`dsv4-hc.cu`, `fusion.cu`, 30/30 hits, `-30` launches/step, `-91 μs/step`)**:
  - Eliminates the `[8192, 5] → [5, 8192]` transpose `CONT` kernel (`-9.6 MB/step`) and reads `[8192, 5]` channel-major with 100% coalesced loads + `float4` filter weights (`6.24 → 3.20 μs`, **`1.95×`**).
- **Fusion 3H — QSA Strided `CONT(gate_view) + SIGMOID + MUL` (`dsv4-hc.cu`, `fusion.cu`, 10/10 trunk + MTP hits, `-10` launches/step, `-34 μs/step`)**:
  - Eliminates QSA `gate_reshaped` `CONT` by reading the strided `[256, 16, T]` gate slice of `Qcur_full` directly with `float4` (`6.26 → 3.21 μs`, **`1.95×`**).
- **RDNA3 128-Bit `float4` F32 MMVF (`mmvf.cu`, 41×/step MoE router `2048×256`, `-15 μs/step`)**:
  - Adds `mul_mat_vec_f32_rdna3_coop<ncols_dst, 4>` (128-bit `float4`, dual FMA accumulators, 0 startup barrier, 1 single `__syncthreads()`, `5.60 → 5.25 μs`, **`1.07×`**).
- **End-to-End**: Cuts trunk executed nodes **`2,089 → 1,779` (`-310` launches/step)** and shaves **`-1.12 ms/step`** across BOTH short and 196K decode (**`112.91 → 121.05 tok/s`** Code / **`99.53 → 110.48 tok/s`** Prose / **`106.75 → 107.54 tok/s`** 50K / **`19.46 → 18.34–18.50 ms/step`** at 196K = **`106.05 tok/s`** greedy `T=0`, **`2.74×` upstream**), with 16/16 isolated FP64-reference exactness tests passing and **100% bit-for-bit greedy parity vs Patch 06**.

### 8. `patches/08-rdna3-b8-spec-ngram-rs-replay.patch` (GPU-Resident `rs_replay` Fix for Hybrid Recurrent `ngram-*` + Microbench-Tuned `B <= 8` RDNA3 Fast Paths)
Driven by multi-strategy speculative decoding stacking (`--spec-type draft-mtp,ngram-mod`) and per-batch (`B = 2..8`) RDNA3 kernel microbenchmarking:
- **Upstream Hybrid Recurrent `need_n_rs_seq()` Bug Fix (`common/common.h`)**:
  - Upstream `common_params_speculative::need_n_rs_seq()` only checked neural draft types (`draft-mtp`, `eagle3`, etc.) and returned `draft.n_max` (`1`), ignoring `ngram-mod` / `ngram-simple` / `ngram-map-k*` / `ngram-cache`.
  - On hybrid DeltaNet+Attention models (`Qwen4-35B-A3B`), any `ngram` draft longer than `1` fell back to `use_ckpt_tgt = true` in `server-context.cpp`, copying **60 MiB** of DeltaNet recurrent state GPU↔CPU over PCIe before every ngram verify step and replaying on partial rejection (severely regressing `LOG_EXTRACT` `118.2 → 112.7 tok/s` and `196K` `106.1 → 85.0 tok/s`).
  - Fix: compute `std::max` across all enabled `draft-*` and `ngram-*` max draft lengths, enabling zero-copy GPU-resident `rs_replay` rollback for stacked `draft-mtp,ngram-mod` at negligible VRAM cost (`+11.8 / +3.3 MiB` at `n_max=7`).
- **Microbench-Guided `B <= 8` RDNA3 Kernel Extensions (`dsv4-hc.cu`, `fusion.cu`, `mmvf.cu`, `lightning-indexer.cu`)**:
  - **Fusion 3C `dsv4_mm_bf16_hc_pre`** (`B = 1..8`, `dsv4-hc.cu` + `fusion.cu`): streams `y0/y1` per batch token to cap `B=8` at `120` VGPRs (`0` spill), cutting `B=8` from `60.2 → 50.4 μs` (`-0.78 ms/step` across 80 ops).
  - **Fusion 3D `dsv4_shexp_gate_mul_add`** (`B = 1..8`, `dsv4-hc.cu` + `fusion.cu`): `92` VGPRs (`0` spill), cutting `B=5..8` from `52.2 → 44.1 μs` (`-0.33 ms/step` across 40 ops).
  - **RDNA3 `mmvf` Unfused BF16 & F32** (`B = 1..8`, `mmvf.cu`): extends `mul_mat_vec_f32_rdna3_coop` (`55` VGPRs, `0` spill) and unfused BF16 `coop`/`wave` (`<= 95` VGPRs, `0` spill) to `ncols_dst <= 8` (keeping `gate_only_fusion <= 4`).
  - **QSA Zero-Copy `lightning_indexer_kernel_vec_smallb_128x4`** (`B = 1..7`, `lightning-indexer.cu`): fills the exact `B = 5..7` gap (`104.9–130.2 → 91.0–114.3 μs` at `48,896` keys, `0` spill) while deliberately leaving **`B >= 8`** on upstream's faster `LIGHTNING_INDEXER_TILE_TOKENS=8` tiled kernel (`86.9 μs` vs `128.1 μs` for `smallb<8>`).
  - **Deliberate `mmvq.cu` Guard (`ne1 <= 4` kept)**: `gfx1100` microbenchmarking proved that at `B >= 5`, scalar FP32 `Q8_0 × F32` loses to DP4A `v_dot4_i32_i8` `Q8_0 × Q8_1` (`1,314 μs` vs `721 μs` on `2048×248320`, `1.82×`), so dense `mmvq` stays at `B <= 4` while MoE `MUL_MAT_ID` remains `B <= 8`.
- **Recommended Stacking Preset (`--spec-type draft-mtp,ngram-mod --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-min 2 --spec-ngram-mod-n-max 7`)**:
  - `n_max=7` (`B <= 8`) aligns with `MMVQ_MAX_BATCH_SIZE = 8`, `MMVF_MAX_BATCH_SIZE = 8`, and Patch 03 `sched_no_out` (`n_tokens <= 8`).
  - Delivers live **`145.89 tok/s`** on `CODE_512` (`+20.4%`, `2.68×` upstream), **`158.28 tok/s`** on `CODE_EDIT` (`+26.8%`, `92.5%` acceptance), **`151.58 tok/s`** on `LOG_EXTRACT` (`+28.3%`), **`112.57 tok/s`** on `PROSE_512` (`+2.4%`, bit-for-bit identical), **`107.36 tok/s`** at `50K`, and **`103.97 tok/s`** at `196K` (`2.69×` upstream, `needle+adj=True`, `graph reallocs = 0/0`).

### 9. `patches/09-rdna3-longtail-fusions-3i-3n.patch` (Long-Tail Lossless Graph Fusions 3I–3N, `-270` Launches/Step + `-np 2 --kv-unified`)
Driven by ground-truth non-empty executed-op dumping of the live `B=2..8` decode graph (`651` non-empty launches on Dev 1 alone):
- **3I — Cross-Half-Layer mHC Post + Next RMSNorm Dual-Output Fusion (`dsv4-hc.cu`, `fusion.cu`, 79/79 hits, `-79` launches/step, `~-300 μs/step`)**:
  - Collapses `{UNARY(SIGMOID), SCALE(2), DSV4_HC_POST(comb==NULL), RMS_NORM, MUL(w_norm)}` into a single 256-thread `float4` kernel (`dsv4_hc_post_rms_norm_mul_f32<D2048>`, `27` VGPRs, `0` spill) that writes `x_next` while keeping all elements in registers to compute `xn` without re-reading `x_next` from HBM (works for both decode and prefill!).
- **3J — DeltaNet 3-Way Pending-State Gather (`dsv4_gdn_gather3_f32`, 30/30 hits, `-60` launches/step, `16` VGPRs, bit-exact)**:
  - Collapses `GET_ROWS(spk) + GET_ROWS(spv) + GET_ROWS(spgb)` (separated only by views/reshapes/empty-`FILL`s in `build_rs()`) into a single coalesced `float4` gather kernel, with strict structural guards (`gidx[1] > gidx[0]+1`, `ne[0] >= 512`, `ne[0]_1 == 2*ne[0]_0`) so it never collides with Layer 39's `crop_before_nextn(out_ids)` `GET_ROWS` triple (`graph reallocs = 0/0`).
- **3K — DeltaNet Paired `q_conv` + `k_conv` L2-Norm (`dsv4_gdn_dual_l2_norm_128_f32`, 30/30 hits, `-30` launches/step, `17` VGPRs, zero LDS)**:
  - Collapses both `{RMS_NORM(D=128), SCALE(1/sqrt(128))}` pairs into one 4-warp/block `float4` zero-LDS kernel.
- **3L — DeltaNet Conv-State `CONCAT + CPY` (`dsv4_gdn_concat_cpy_f32`, 30/30 hits, `-30` launches/step, `15` VGPRs, bit-exact)**:
  - Single-pass coalesced `float4` kernel writes `cols` and `hist_dst` simultaneously without re-reading `cols`.
- **3M — QSA Key-Pool Mean4 + RMSNorm (`dsv4_qsa_pool_mean4_rms_norm_128_f32`, 10/10 hits, `-50` launches/step, `21` VGPRs, zero LDS)**:
  - Collapses `CONT + 3×(VIEW+ADD) + SCALE(0.25) + RMS_NORM + MUL(w)` (`kpool=4, D=128`) into a single 1-warp/row `float4` zero-LDS kernel (listing single-use read-only `VIEW`s in `ggml_can_fuse_subgraph` outputs).
- **3N — QSA Raw-Key Pad + Cache Write (`dsv4_qsa_kraw_pad_set_rows_q8_0`, 10/10 hits, `-20` launches/step, `92` VGPRs, bit-exact)**:
  - Collapses `FILL(0) + CONCAT(k_raw, pzero, 0) + SET_ROWS(q8_0)` directly using `quantize_f32_q8_0_block` + zero-block writes.
- **2-Way Dynamic Unified KV Concurrency (`-np 2 --kv-unified`)**:
  - Exposes full `204,800` context on both slots over a shared KV pool with **zero single-stream regression** and near-perfect cross-card balance (`23,436 / 23,354 MiB` at 196K under `-ts 53,47`, `81.6 MiB` gap), unlocking **`206.00 tok/s` steady aggregate decode (`102.2 + 103.8 tok/s` concurrently)**.
- **End-to-End**: Cuts Dev 1 executed launches **`651 → 535`** (`~-270` launches/step across 40L), shaves **`-1.03 ms/step`** (`15.40 → 14.37 ms/step`), and lifts live `PROSE_512` to **`118.33 tok/s`**, `CODE_EDIT` to **`165.74 tok/s`** (**`3.04×`** upstream), `LOG_EXTRACT` to **`158.84 tok/s`**, `LONG_50K` to **`147.67 tok/s`**, and `LONG_196K` to **`2,875.4` prefill / `109.96 tok/s` decode (`2.84×` upstream)** with `graph reallocs = 0 / 0`.

### 10. `patches/10-rdna3-mtp-kv-only-async-handoff.patch` (1-Layer MTP `KV-Only` Fast Path + Deferred `wait_event` Zero-Host-Sync GPU Handoff)
Driven by 200ms dual-GPU Prefill telemetry and controlled `NO_MTP` vs `MTP` bottleneck isolation (`67K` `NO_MTP` ran at `4,677.9 tok/s (14.38s)` vs `MTP` `3,407.8 tok/s (19.75s)`, revealing that `ctx_dft` prefill + batch-boundary host sync drains alone cost **`27.6%` (`5.4s` on 67K / `~18s` on 196K)**):
- **Why `pipeline_parallel` (`n_copies=2`) on `ctx_tgt` was rejected first**: Even with `PP=0`, `GPU0` and `GPU1` already pipeline across `-ub 1024` ubatches inside each `-b 4096` batch; forcing `n_copies=2` gave `0%` prefill gain (`3,377 vs 3,390 tok/s`), wasted `+839 MiB` VRAM, and regressed decode `+0.50 ms/step` by disabling `fast_async_host_input` (`events != NULL`).
- **Part A — 1-Layer MTP `KV-Only` Fast Path & `KV-Only` Reserve (`src/models/qwen4exp.cpp`, `src/models/models.h`, `src/llama-memory-hybrid-idx.cpp`, `src/llama-context.cpp`)**:
  - During `draft_mtp::process()` (`n_outputs == 0` for both prefill and decode KV catch-up), the only persistent state ever read by future `draft()` calls is the layer-40 K/V cache and QSA indexer raw-K + pooled-K cache.
  - `build_layer_attn_kv_only()` computes **only** `h_norm`/`e_norm`/`eh_proj`/`attn_mix` → QSA `index_k_proj` + `pooled_new` scatter + `wk`/`wv` K/V norm/RoPE/cache writes — skipping dead `index_q_proj`, `LIGHTNING_INDEXER`, `TOP_K`, `TOP_K_MASK`, `wq`, `FLASH_ATTN_EXT`, `wo`, all 256-expert MoE FFN, `head_mix`, and `output` (cuts `ctx_dft` `process()` from **`185 → 65` nodes**, `~95%` less prefill compute & `~85%` less decode catch-up compute).
  - `build_inp_kpool(..., kv_only=true)` and `set_input_kpool()` skip allocating and CPU-filling `pool_cells`, `pool_idxs`, `pool_mask` (`F16[51200, n_tokens]`), and `tail_idxs` (fixing an unreferenced-leaf `ggml_gallocr_needs_realloc` overflow while eliminating up to `100–400 MiB` of dead host/device mask traffic).
  - `llama_context::sched_reserve()` reserves 1-layer masked MTP `pp` graphs with `n_outputs_pp = 0` (`KV-Only`) and `tg` graphs with `n_seqs` outputs (`full MTP`), allowing `--spec-draft-n-ubatch 4096` (single-ubatch `ctx_dft` matching `-b 4096`) to run with **lower peak Card 2 VRAM (`-244` to `-811 MiB`)** than stock `dub=128`!
- **Part B — Deferred `wait_event` Zero-Host-Sync GPU Handoff (`ggml/include/ggml-backend.h`, `ggml/src/ggml-backend.cpp`, `include/llama.h`, `src/llama-context.{h,cpp}`, `common/speculative.cpp`)**:
  - Eliminates the `GPU1 → Host → GPU1` `pending_h` round-trip on pure prefill batches (`!output`) via async device-to-device copy `llama_copy_embeddings_nextn_row_dev()` on `ROCm1` (with `ensure_pending_h_host()` lazy materialization in `begin()`, `draft()`, `get_state()`, and reset in `accept()`/`set_state()`).
  - Adds one-shot `ggml_backend_sched_set_wait_event()` executed **after** `ggml_backend_sched` uploads host inputs and completes its `host_read_pending` sync on the idle draft stream, right before `ggml_backend_graph_compute_async()`. Without deferring the event wait past `host_read_pending`, `ggml_backend_synchronize(split_backend)` blocked the host CPU for `~150 ms` waiting on `ctx_tgt`'s trailing `GPU1` ubatch before `GPU0` could launch Batch `K+1`.
  - Both parts include independent kill-switches (`QWEN4_MTP_KV_ONLY=0`, `LLAMA_MTP_ASYNC_HANDOFF=0`).
- **End-to-End (with `--spec-draft-n-ubatch 4096`)**:
  - **67K Prefill**: `3,407.8 → 4,530.4 tok/s` (**`19.75s → 14.85s`, `+32.9%`**, reaching **`96.8%`** of the zero-MTP physical ceiling!)
  - **196K Prefill**: `3,038.6 → 4,223.1–4,229.3 tok/s` (**`63.97s → 45.96–46.03s`, `+39.0%` / `-18.0s`**, **`2.48×`** stock upstream!)
  - **Decode & Exactness**: `PROSE_512` `128.57 → 131.62 tok/s` (`13.61 → 13.30 ms/step`), `CODE_512` `136.55 → 139.27 tok/s` (`13.61 → 13.34 ms/step`), both **100% bit-exact SHA & MTP acceptance parity**; `196K` decode `16.68 → 16.18–16.26 ms/step` (`needle=True`); dual-GPU active overlap `BOTH >= 50%` jumps to **`75.1%`**, `graph reallocs = 0 / 0`, `VmSwap = 0 kB`, `0` new `dmesg` GPU errors.

### 11. `patches/11-rdna3-qsa-sparse-kv-rows.patch` (QSA Sparse `kv_rows` Attention for RDNA3 Native `Q8_0` `fattn-vec`, `B = 1..16`)
Driven by long-context (`67K–196K`) `fattn` dispatch profiling under stacked `draft-mtp,ngram-mod` (`B = 3..8`) and `-np 2 --kv-unified` concurrency (`B = 2..16`):
- **Root Cause Identified**:
  - Upstream QSA (`qwen4exp.cpp`) materialized a dense `[n_kv, B]` `F16` `-inf` mask (`3.14 MB/layer` at `196K, B=8`) via `ggml_top_k_mask` and called `ggml_flash_attn_ext`.
  - On RDNA3 (`gfx1100`), `fattn.cu:868` switches from native `Q8_0` `fattn-vec` (`Q->ne[1] <= 2`) to `fattn-mma-f16` as soon as `B >= 3` (`Q->ne[1] * ncols2 > 16`), forcing `fattn-common.cuh` to **dequantize the entire `196,608`-row `Q8_0` KV cache (`214 MB/layer × 11 = 2.35 GB/step`) to `F16`** on every `ngram-mod` or 2-way decode step (`1,721 μs/layer` at `196K B=4`, `1,235 μs/layer` at `196K B=8`).
  - Meanwhile, upstream `fattn-vec` already compiled a native `Q8_0` `use_kv_rows=true` kernel (`Q->ne[1] == 1, Q->ne[3] == B`) with `KV_max` per-sequence padding trim, but `fattn.cu:774` gated `kv_rows` exclusively to NVIDIA Turing+.
- **8-File Implementation (`ggml.h`, `ggml.c`, `ggml-cpu/ops.cpp`, `ggml-cuda/{ggml-cuda.cu,top-k-mask.cu,fattn.cu}`, `src/llama-context.cpp`, `src/models/qwen4exp.cpp`, zero new `ggml_op` enum, zero `models.h` / `fusion.cu` edits)**:
  - **`ggml_top_k_rows` + `ggml_top_k_rows_mask` (`GGML_OP_TOP_K_MASK` `I32` & `I32→F16`)**: One-block-per-row warp+block prefix-scan kernel (`top_k_rows_kernel`) deterministically compacts the `<= 2,051` live selected pool+tail cells to the front of `[2304, B] I32` and pads with `-1` (`42×` less traffic than dense `top_k_mask` and lets `flash_attn_mask_to_KV_max` skip trailing padding on shorter concurrent sequences), followed by 1-op vectorized `kv_rows_to_f16_mask_cuda` (`>= 0 → 0.0h`, `< 0 → -inf`). Matching deterministic CPU implementations in `ggml-cpu/ops.cpp`.
  - **RDNA3 `fattn-vec` `vec_rows` Unlock (`fattn.cu`, `llama-context.cpp`)**: Unlocks `BEST_FATTN_KERNEL_VEC` for `kv_rows` (`Q->ne[1] == 1`) on non-NVIDIA GPUs (both quantized and `F16` KV), while probing `llm_fused_op_flash_attn_kv_rows_probe` at `n_tokens_per_seq = 2` so non-QSA models on RDNA3 never regress prefill (`Q->ne[1] > 1`).
  - **QSA Routing (`src/models/qwen4exp.cpp`)**: When `n_tokens <= 16 && n_kv >= 8192 && n_sel_pad < n_kv` on single-stream KV (`kv_unified || n_seq_max == 1`) and `ggml_backend_dev_supports_op` confirms GPU support on `model.dev_layer(il)`, switches to `ggml_top_k_rows → ggml_top_k_rows_mask → ggml_flash_attn_ext_rows` (runtime kill-switch `QWEN4_QSA_KV_ROWS=0`; `< 8192` short contexts remain 100% bit-exact untouched).
- **Verified Benchmarks (Standalone + Live Controlled A/B on Dual RX 7900 XTX)**:
  - **Unit & E2E Exactness**: **13/13 PASS** (`8/8` GPU-vs-CPU bit-exact `0` mismatches; `5/5` E2E QSA `Q8_0` `65K`: `B=2` **`1.67×`**, `B=4` **`7.13×`**, `B=8` **`4.74×`**, `B=16` **`3.34×`**, `max_abs <= 1.30e-4`; `196K` microbench: `B=4` **`20.28×`**, `B=8` **`9.89×`**).
  - **Live Controlled A/B (`P10` vs `P11`, identical unique-line prompts & `needle=True`)**:
    - `LONG_196K_CODE` (`B=8` `ngram-mod`): `182.75 → 264.22 tok/s` (**`33.72 → 23.32 ms/step`, `-10.40 ms/step` / `+44.6%`**!)
    - `LONG_196K_PROSE` (`B=2` MTP): `107.52 → 114.15 tok/s` (**`16.02 → 15.28 ms/step`, `+6.2%`**, **`2.93×–2.95×`** stock upstream!)
    - `LONG_67K_CODE` (`B=8` `ngram-mod`): `252.18 → 290.92 tok/s` (**`24.80 → 21.50 ms/step`, `+15.4%`**, live prod **`293.75 tok/s`**)
    - `2WAY_67K_MIXED` (67K + short): `273.02 → 318.70 tok/s` (**`+16.7%`** A/B; live prod **`381.94 tok/s` steady**, `wall 3.34s`)
  - **Rejected Note (GPU `ARGSORT` for `top_k=0, top_p<1`)**: A native 4-pass 8-bit HIP radix `ARGSORT` passed 13/13 unit tests (`43×–122×` faster than CPU `std::sort`), but live A/B proved it regresses `top_k=0, top_p=0.95` e2e by `-11%` (`101.3 → 89.9 tok/s`) because enabling GPU `ARGSORT` triggers `llama-context.cpp` to copy `3 MB × B` (`logits+probs+candidates`) over PCIe 4.0 x4 alongside unoptimized `GET_ROWS`/`CUMSUM` (`1.25 ms/row`) — cleanly excluded.

### 12. `patches/12-rdna3-dflash2-qwen4.patch` (Qwen4 `DFlash2` Speculative Decoding Acceleration, Anchor-Row Skip, GPU Async Handoff & Pure-SWA Prefill Skip)
Driven by end-to-end A/B evaluation of `RadixArk/Qwen4-35B-A3B-Dflash2` (`Q8_0`, 5 GQA layers, `sliding_window=2048`, `block_size=8`, `target_layers=[20,24,28,32,36]`) vs 1-layer MTP on dual RX 7900 XTX (`UD-Q8_K_XL-OPT`, `200K` unified KV):
- **Qwen4 Target Feature Tap Fix (`src/models/qwen4exp.cpp`)**:
  - `RadixArk/Qwen4-35B-A3B-Dflash2` was trained on `attn_mix.cur` (`post_next_hc_mix`) rather than `hc_stream_mean(res_hc)`. Tapping `attn_mix.cur` (default-on with `QWEN4_DFLASH_ATTN_MIX=0` kill-switch) raises draft acceptance length from `~1.93 → 2.79–3.94` (code/edit).
- **`LLM_ARCH_DFLASH` Dual-Scheduler Graph Reuse (`src/llama-context.cpp`)**:
  - Extends Patch 03 `dual_sched_enabled` to `LLM_ARCH_DFLASH` and routes small `inject` (`embd_row || embd`, `n_tokens <= 16`) batches to `slot 0` (`sched_no_out`) and `draft` batches to `slot 1` (`sched`), locking both into `0/0` HIP Graph reuse.
- **Bit-Exact Anchor-Row & Reserve-Tail Skip (`src/models/dflash2.cpp`)**:
  - `build_dflash2_selector()` never scores position `0` (the known anchor token) or positions `>= block_size`. Slicing `cur` to `[1..block_size-1]` before `build_logits` (`lm_head`), `ggml_top_k`, `ggml_get_rows`, and `dflash_selector_hidden` (kill-switch `QWEN4_DFLASH2_SKIP_ANCHOR=0`) cuts vocab-head/top-k work by `25%–33%` (`n_max=3/2`), trims worst-case `sched_reserve` logits scratch from `1,024 → 14` rows (**freeing `~884 MiB` on GPU 1**), and preserves 100% bit-identical draft acceptance.
- **GPU-Side Deferred `ev_layer_inp_written` Async Handoff (`src/llama-context.{h,cpp}`)**:
  - Mirrors Patch 10's `LLAMA_MTP_ASYNC_HANDOFF` for `layer_inp_dev` (non-Metal, kill-switch `LLAMA_DFLASH_ASYNC_HANDOFF=0`), replacing the host-blocking `ggml_backend_event_synchronize` with a deferred device-side `ggml_backend_sched_set_wait_event`.
- **Full-Chain Pure-SWA Prefill Tail-Skip (`include/llama.h`, `src/llama-context.{h,cpp}`, `src/models/qwen4exp.cpp`, `common/speculative.{h,cpp}`, `tools/server/server-context.cpp`)**:
  - For pure-SWA draft models (`n_swa=2048`, non-hybrid, non-recurrent) on text-only prompts (`find_next_media_chunk(0).first == nullptr`, safely handling `--mmproj` servers where `has_mtmd` is always true), skips both `ctx_dft` injection and `ctx_tgt` `build_layer_inp_dev()` writes for prefix positions `< pos_next() - (n_swa + 256)` (`QWEN4_DFLASH_SWA_SKIP=0` kill-switch), preserving the full `2,304`-token SWA tail without `sched_reserve` churn.
- **Recommended Dual-7900-XTX Sweet Spot (`-devd ROCm1 --spec-draft-n-max 3 --spec-draft-n-ubatch 1024 --spec-draft-sampling probabilistic --spec-type draft-dflash2,ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 7`)**:
  - `-devd ROCm1` co-locates all 5 DFlash2 layers on the same GPU as `layer_inp_dev` & shared `output.weight` (`copies=1`, eliminating cross-GPU splits); `n_max=3` (`B=4`) stays cleanly on Patch 06's `ne1 <= 4` direct `Q8_0 × F32` `mmvq` fast path (avoiding the `-21%` `B=5` cliff); `ngram-mod 24/4` avoids preempting DFlash2 on short boilerplate while accelerating repetitive edits; `probabilistic` enables exact lossless rejection sampling at `T > 0`.
  - **End-to-End vs Patch 11 MTP (Dual RX 7900 XTX, `200K` `-np 2 --kv-unified`)**:
    - `CODE_512 (T=0)`: `134.06 → 158.40 tok/s` (**`+18.2%`**); `CODE_EDIT`: `151.89 → 214.71 tok/s` (**`+41.4%`**, `93.1%` acc, `mean len 3.94`)
    - `2WAY_CODE` (`-np 2`): `200.87 / 182.06 → 226.14 / 199.08 tok/s` (**`+12.6%` steady / `+9.4%` wall**)
    - `196K Prefill`: `3,690 (pre-skip) → 4,289.9 tok/s` (`43.14s`, **new record**, beats Patch 11 MTP `4,109–4,229 tok/s`); `67K Prefill`: `4,460.6 tok/s` (`needle=True` at both 67K & 196K)
    - `POST-196K VRAM`: `23,417 / 19,749 MiB` (**frees `3.52 GiB` VRAM** and lowers GPU 1 junction temp **`-9°C`** vs MTP, `VmSwap = 0 kB`, `0` `dmesg` GPU errors).

### 13. Microbench-Guided Selective `BF16 → Q8_0` Repacking (`tools/repack_bf16_to_q8_0.cpp`, `tools/bench_bf16_vs_q8.cpp`)
Driven by cold-L3 per-shape `libggml-hip.so` microbenchmarking (`tools/bench_bf16_vs_q8.cpp`) and cross-module fusion inspection:
- **Why selective repacking beats a blind full `Q8_0` quant on RDNA3**:
  - `Qwen4-35B-A3B` `UD-Q8_K_XL` is already 92% `Q8_0` (Shard 2 Engram table has `0 MiB` BF16 and can be hardlinked directly), with `4,701.6 MiB` of raw `BF16` in Shard 1 (`3,065 MiB` active in `blk.0..39`, `1,637 MiB` unused embedded `blk.40` MTP).
  - Cold-L3 microbenchmarking on RX 7900 XTX (`b=2` MTP decode) proves that blindly quantizing all `BF16` tensors to `Q8_0` **regresses by `+1.37 ms/step`** on small / `K=256` projections (`hc_{attn,ffn}_up` `256×8192`: `8.95 → 24.47 μs` (`0.37×`) + breaks Patch 02 Fusion 3C; `ffn_down_shexp` `512×2048`: `6.60 → 9.20 μs` (`0.72×`); `attn_{k,v}` `2048×512`: `5.81 → 7.12 μs` (`0.82×`)), wiping out the large-projection gains!
  - Conversely, converting **only the 160 winning `blk.0..39` tensors** (`attn_qkv_gate` `1.55×`, `attn_q` `1.47×`, `ssm_out`/`attn_output` `1.13×`, and `ffn_{gate,up}_shexp`) delivers **`-1.252 ms/step` pure decode gain** + **`-3.42 ms` prefill gain** (`Q8_0` INT8 WMMA MMQ beats BF16 rocBLAS `1.13×–1.30×` on `2048×12288` & `2048×8192`) + **`-1,200 MiB` VRAM freed** — and critically, matching `ffn_{gate,up}_shexp` (`Q8_0`) to `ffn_{gate,up}_exps` (`Q8_0`) **unlocks upstream's 6-op routed+shared `mul_mat_vec_q_moe` fusion (`fusion.cu:2096`, `gridDim.y: 8→9`)**, cutting 40 shared-expert launches/step (`-0.262 ms/step`) with zero extra `quantize_row_q8_1`.
  - Accuracy-sensitive `indexer.{q,k}_proj` (`25 MiB`), `blk.1.ple_{key,value}` (`40 MiB`), `hc_{attn,ffn}_up` (`320 MiB`), `ffn_down_shexp` (`80 MiB`), and `attn_{k,v}` (`40 MiB`) remain in raw `BF16`.
- **`tools/repack_bf16_to_q8_0.cpp`**: Streams GGUF v3 shards directly via `libggml-base.so` (`ggml_quantize_chunk(GGML_TYPE_Q8_0)`), preserving every KV metadata entry and every untouched tensor bit-for-bit identically while auditing per-tensor SQNR, cosine similarity, and max abs error (~18s on 4 CPU threads).
- **KL-Divergence note on 256-expert MoE**: On `Qwen4-35B-A3B`, simply changing `-b 1024 → -b 512` on the *unmodified* `UD-Q8_K_XL` produces `Mean KLD = 0.0329` / `Same top-1 = 94.62%` due to discrete Top-8 MoE router tie-flips; the selective 160-tensor repack adds only `+0.0061` net KLD above that same-model floor (`0.0390`, `Max KLD = 3.12 < 3.47`), while a single last-layer tensor measures `KLD = 0.000029` (`99.80%` Same top-1) and 8-chunk PPL changes by only `+0.0129` (`3.0729 → 3.0858`, `+0.42%`).

### 14. Hardware DPM / OverDrive Tuning & ROCm Runtime Isolation (`scripts/rdna3-dpm-tune.sh`)
Driven by GPU-vs-Host `hipEvent` timeline X-ray of Patch 09 (`91.3%` pure GPU time on `B=1`: `GPU0 5.27 ms + GPU1 4.86 ms = 10.13 ms` out of `11.10 ms` wall) and controlled clock/bandwidth ladder benchmarking on dual RX 7900 XTX:
- **Verified 24/7 Sweet Spot (`OD_MCLK=1350 MHz`, `OD_SCLK_min=2750 MHz`, `OD_VDDGFX_OFFSET=-50 mV`, `dpm=auto`)**:
  - **256 MiB Cold-L3 Bandwidth Ladder** (with XOR checksum): `1250 MHz` (`889.0 / 874.4 GB/s`) → `1300` (`923.7 / 909.0`) → `1325` (`941.2 / 939.3`) → **`1350` (`950.7 / 942.7`)** → `1375` (`963.4 / 952.4`) → `1400` (`986.1 / 975.7 GB/s`, auto-bumps `FCLK → 2201 MHz`). `1350 MHz` retains a **`50 MHz` GDDR6 timing safety margin** below `1400 MHz`.
  - **480 GiB Full-VRAM Integrity & Bandwidth Stress** (`20 GiB × 12` reads per card at `M1350/S2750/-50mV`): **`969.20 GB/s` (GPU 0, `57°C junc / 58°C mem`)** & **`969.42 GB/s` (GPU 1, `61°C junc / 64°C mem`)**, **`bit_errors = 0 / 0`**, **0 `dmesg` errors**.
  - **Zero-Noise Pure `B=1` Decode (`--spec-type none`, 8/8 bit-identical greedy)**: `87.85 tok/s` (`11.38 ms/step`, `M1250/S2600`) → `94.23` (`M1350/S2600`, `+7.3%`) → **`95.78 tok/s` (`10.44 ms/step`, `M1350/S2750`, `+9.03%`)**.
  - **Live Production Acceptance (`Patch 09` + `-np 2 --kv-unified` + `M1350/S2750`)**:
    - `PROSE_512`: **`122.82 tok/s`** (**`13.87 ms/step`** vs `118.33 / 14.37 ms/step`, `-0.50 ms/step`)
    - `62K–67K Prefill`: **`3,338.8–3,509.4 tok/s`** (`+8.1%` over `3,247` at `M1250/S2600`), `15.26–15.29 ms/step` decode, `needle=True`
    - `196K Context`: **`3,013–3,118 tok/s` prefill (`62.8–64.5s` vs `68.0s`, `+4.8%–8.4%`)**, **`16.29 ms/step` decode** (`-1.90 ms/step` vs `18.19 ms/step`; `135.68 tok/s` warm), `needle=True`, peak **`81°C / 76°C` junc**, **`74°C / 72°C` mem**, `graph reallocs = 0 / 0`, 0 new `dmesg` GPU errors
    - `2-Way Concurrent Code`: **`205.11 tok/s`** steady aggregate, **`186.60 tok/s` wall-clock** (`5.49s` vs `5.78s`, `+5.3%`)
- **RDNA3 SMU Safety & Rejected Hardware/ROCm Knobs (Do Not Enable)**:
  - **Cold-Apply Rule**: Never write `pp_od_clk_voltage` while active ROCm/KFD contexts hold VRAM (repeated hot-switching can hang RDNA3 SMU with `SMU: response:0xFFFFFFFF`). `scripts/rdna3-dpm-tune.sh` enforces an idle-VRAM check (`> 2 GiB` aborts unless `ALLOW_HOT_APPLY=1`) and should be run at boot or after stopping `llama-server`.
  - **`power_dpm_force_performance_level=high`**: Negligible `+0.3%` bandwidth (`890.2 vs 889.0 GB/s`) at ~90W idle penalty → **rejected** (keep `auto`).
  - **`OD_VDDGFX_OFFSET=-60 mV`**: Slightly slower (`95.54 vs 95.78 tok/s`) and unstable under elevated clocks → **rejected** (keep `-50 mV`).
  - **`HSA_ENABLE_SDMA=0`**: Regresses `-1.1%` decode & `-2.5%` prefill → **rejected**.
  - **`GPU_MAX_HW_QUEUES=1`** & **`GGML_CUDA_GRAPH_CHUNK_SIZE=0`**: Crash ROCm `7.2.1` HIP Graph execution (`SDMA0 UTCL2` / `hipMemcpyAsync illegal memory access`) → **rejected** (keep defaults).

### 15. Combined Patch & Tooling
- `patches/rdna3-gfx1100-full.patch` — All 28 modified files (Patches 01–12 combined) in standard `git apply` / `patch -p1` format.
- `scripts/apply-and-build.sh` — One-command apply + ROCm `gfx1100` build (supports `TASKSET_CPUS` for E-core thermal-safe builds).
- `scripts/rdna3-dpm-tune.sh` — RX 7900 XTX `dpm=auto` + `OD_SCLK_min=2750 MHz` + `OD_MCLK_max=1350 MHz` (`-50 mV`) tuning script with idle-VRAM safety guard.
- `scripts/bench-qwen4-tiers.py` — Reproducible Short + 67K + 196K needle & throughput benchmark.
- `tools/bench_bf16_mmvf.hip` — Standalone 11-kernel BF16 GEMV microbenchmark used to validate RDNA3 L0 cache behavior (`hipcc -O3 --offload-arch=gfx1100 tools/bench_bf16_mmvf.hip -o bench_bf16_mmvf`).
- `tools/bench_q8_kernels.hip` — Cold-L3 HIP Graph microbenchmark comparing upstream `q8_1` + `get_int_b2` vs RDNA3 direct `Q8_0 × F32` `uint4` MMVQ & MoE kernels (`hipcc -O3 --offload-arch=gfx1100 tools/bench_q8_kernels.hip -o bench_q8_kernels && ./bench_q8_kernels [dev_id]`).
- `tools/bench_wave53_kernels.hip` — Cold-L3 HIP Graph microbenchmark comparing Fusion 3D/3E/3F/3G/3H & RDNA3 `float4` F32 MMVF against upstream multi-kernel launch floors (`hipcc -O3 --offload-arch=gfx1100 tools/bench_wave53_kernels.hip -o bench_wave53_kernels && ./bench_wave53_kernels`).
- `tools/bench_bf16_vs_q8.cpp` — Cold-L3 per-shape `BF16` vs `Q8_0` + 6-op MoE+shared-expert fusion microbenchmark linking `libggml-hip.so` (`g++ -O2 -std=c++17 tools/bench_bf16_vs_q8.cpp -I/path/to/llama.cpp/ggml/include -L/path/to/build/bin -Wl,-rpath,/path/to/build/bin -lggml -lggml-base -lggml-hip -o bench_bf16_vs_q8 && ./bench_bf16_vs_q8 [dev_id]`).
- `tools/repack_bf16_to_q8_0.cpp` — Bit-exact GGUF v3 selective `BF16 → Q8_0` repacker with per-tensor SQNR/cosine audit (`g++ -O2 -std=c++17 -pthread tools/repack_bf16_to_q8_0.cpp -I/path/to/llama.cpp/ggml/include -L/path/to/build/bin -Wl,-rpath,/path/to/build/bin -lggml-base -o repack_bf16_to_q8_0`).
- `tools/bench_vram_stress.hip` — Standalone full-VRAM GDDR6 sustained bandwidth & bit-exact integrity verifier for qualifying `OD_MCLK`/`OD_SCLK`/`VDDGFX` tuning (`hipcc -O3 --offload-arch=gfx1100 tools/bench_vram_stress.hip -o bench_vram_stress && ./bench_vram_stress 20 3`).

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

# 3. (Optional, recommended) Tune RX 7900 XTX DPM + OverDrive while GPUs are idle
#    (requires amdgpu.ppfeaturemask=0xffffffff; stop llama-server before applying)
sudo SCLK_MIN_MHZ=2750 MCLK_MAX_MHZ=1350 VO_OFFSET_MV=-50 ./scripts/rdna3-dpm-tune.sh

# 4. (Optional, recommended for Qwen4-35B-A3B UD-Q8_K_XL) Selectively repack 160 winning BF16 tensors -> Q8_0
#    Hardlink shard 2 (0 MiB BF16) to the same output directory, keeping original files untouched:
g++ -O2 -std=c++17 -pthread tools/repack_bf16_to_q8_0.cpp \
  -I/path/to/llama.cpp/ggml/include -L/path/to/llama.cpp/build-rdna3/bin \
  -Wl,-rpath,/path/to/llama.cpp/build-rdna3/bin -lggml-base -o repack_bf16_to_q8_0
./repack_bf16_to_q8_0 \
  -i Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
  -o Qwen4-35B-A3B-UD-Q8_K_XL-OPT-00001-of-00002.gguf -t 4 \
  --include '^blk\.([0-9]|[1-3][0-9])\.(attn_qkv_gate|ssm_out|attn_q|attn_output|ffn_gate_shexp|ffn_up_shexp)\.weight$'
ln Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf Qwen4-35B-A3B-UD-Q8_K_XL-OPT-00002-of-00002.gguf

# 5. Run 3-tier verification benchmark against llama-server
python3 scripts/bench-qwen4-tiers.py --url http://127.0.0.1:8080 --model Qwen4-35B-A3B
```

### Reference `llama-server` Launch Flags (Dual 7900 XTX, 200K Context, 64 GiB DDR5)

**Option A — `DFlash2` Draft (Patch 12, recommended for coding, editing, 2-way concurrency, 196K prefill, and `-3.5 GiB` GPU 1 VRAM):**

```bash
llama-server \
  -m Qwen4-35B-A3B-UD-Q8_K_XL-OPT-00001-of-00002.gguf \
  -md Qwen4-35B-A3B-DFlash2-Q8_0.gguf -devd ROCm1 \
  -ngld 99 -ctkd f16 -ctvd f16 --spec-draft-n-ubatch 1024 --spec-draft-n-max 3 \
  --spec-draft-sampling probabilistic \
  --spec-type draft-dflash2,ngram-mod \
  --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 7 \
  -sm layer -ts 53,47 \
  -c 204800 -np 2 --kv-unified -b 4096 -ub 1024 \
  -ctk q8_0 -ctv q8_0 \
  -ot per_layer_token_embd=CPU -bs \
  --no-mmproj-offload --cache-ram 16384 --ctx-checkpoints 64
```

**Option B — 1-Layer `MTP` Draft (Patch 10–11):**

```bash
llama-server \
  -m Qwen4-35B-A3B-UD-Q8_K_XL-OPT-00001-of-00002.gguf \
  -md mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --spec-draft-n-ubatch 4096 --spec-draft-n-max 1 \
  --spec-type draft-mtp,ngram-mod \
  --spec-ngram-mod-n-match 12 --spec-ngram-mod-n-min 2 --spec-ngram-mod-n-max 7 \
  -sm layer -ts 53,47 \
  -c 204800 -np 2 --kv-unified -b 4096 -ub 1024 \
  -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 \
  -ot per_layer_token_embd=CPU -bs \
  --no-mmproj-offload --cache-ram 16384 --ctx-checkpoints 64
```

---

## License

MIT (matching `llama.cpp`).
