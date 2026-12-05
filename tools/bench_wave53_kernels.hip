#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>

#define HIP_CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { fprintf(stderr, "HIP err %d: %s at %d\n", e, hipGetErrorString(e), __LINE__); exit(1); } } while(0)

static __device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

static __device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }
static __device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
static __device__ __forceinline__ float softplus_f(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

// ================= BENCH 1: FUSION 3D (shexp_gate_mul_add) =================
// Baseline: upstream mmvf(2048x1, B=2, bs=256) + sigmoid(2) + mul_bcast(2048x2) + add(2048x2)
template <int B>
static __global__ void b1_mmvf_base(const float * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst, int ncols2) {
    const int tid = threadIdx.x;
    __shared__ float buf[32];
    if (tid < 32) buf[tid] = 0.0f;
    __syncthreads();
    const float2 * x2 = (const float2 *)x;
    const float2 * y2 = (const float2 *)y;
    float sumf[B] = {0.0f};
    for (int c = tid; c < ncols2; c += 256) {
        float2 tx = x2[c];
#pragma unroll
        for (int j = 0; j < B; ++j) {
            float2 ty = y2[j * ncols2 + c];
            sumf[j] = fmaf(tx.x, ty.x, sumf[j]);
            sumf[j] = fmaf(tx.y, ty.y, sumf[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < B; ++j) {
        float s = warp_sum32(sumf[j]);
        if ((tid & 31) == 0) buf[tid >> 5] = s;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? buf[tid] : 0.0f;
            v = warp_sum32(v);
            if (tid == 0) dst[j] = v;
        }
        __syncthreads();
    }
}
static __global__ void b1_sig_base(const float * __restrict__ src, float * __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = sigmoid_f(src[i]);
}
static __global__ void b1_mul_bcast_base(const float * __restrict__ a, const float * __restrict__ b, float * __restrict__ dst, int N, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N * B) { int j = i / N; dst[i] = a[i] * b[j]; }
}
static __global__ void b1_add_base(const float * __restrict__ a, const float * __restrict__ b, float * __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = a[i] + b[i];
}

template <int B, int BS>
__launch_bounds__(BS)
static __global__ void b1_fused_shexp(const float * __restrict__ w_sg, const float * __restrict__ cur,
                                      const float * __restrict__ shexp, const float * __restrict__ moe,
                                      float * __restrict__ dst, int K4, int N4) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    constexpr int NW = BS / 32;
    const float4 * w4 = (const float4 *)w_sg;
    const float4 * c4p = (const float4 *)cur;
    float acc[B];
#pragma unroll
    for (int j = 0; j < B; ++j) acc[j] = 0.0f;
    for (int c = tid; c < K4; c += BS) {
        float4 wv = w4[c];
#pragma unroll
        for (int j = 0; j < B; ++j) {
            float4 cv = c4p[j * K4 + c];
            acc[j] = fmaf(wv.x, cv.x, acc[j]);
            acc[j] = fmaf(wv.y, cv.y, acc[j]);
            acc[j] = fmaf(wv.z, cv.z, acc[j]);
            acc[j] = fmaf(wv.w, cv.w, acc[j]);
        }
    }
    __shared__ float sbuf[B][NW];
    __shared__ float s_sig[B];
#pragma unroll
    for (int j = 0; j < B; ++j) {
        float s = warp_sum32(acc[j]);
        if (lane == 0) sbuf[j][wid] = s;
    }
    __syncthreads();
    if (wid == 0 && lane < B) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) tot += sbuf[lane][w];
        s_sig[lane] = sigmoid_f(tot);
    }
    __syncthreads();
    const float4 * s4 = (const float4 *)shexp;
    const float4 * m4 = (const float4 *)moe;
    float4 * d4 = (float4 *)dst;
    for (int c = tid; c < N4; c += BS) {
#pragma unroll
        for (int j = 0; j < B; ++j) {
            float g = s_sig[j];
            float4 sv = s4[j * N4 + c];
            float4 mv = m4[j * N4 + c];
            d4[j * N4 + c] = make_float4(fmaf(sv.x, g, mv.x), fmaf(sv.y, g, mv.y), fmaf(sv.z, g, mv.z), fmaf(sv.w, g, mv.w));
        }
    }
}

// ================= BENCH 2: MoE Router F32 MMVF (2048x256, B=2) =================
template <int B>
static __global__ void b2_mmvf_upstream(const float * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst, int ncols2, int nrows) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float buf[32];
    if (tid < 32) buf[tid] = 0.0f;
    __syncthreads();
    const float2 * x2 = (const float2 *)(x + (int64_t)row * ncols2 * 2);
    const float2 * y2 = (const float2 *)y;
    float sumf[B] = {0.0f};
    for (int c = tid; c < ncols2; c += 256) {
        float2 tx = x2[c];
#pragma unroll
        for (int j = 0; j < B; ++j) {
            float2 ty = y2[j * ncols2 + c];
            sumf[j] = fmaf(tx.x, ty.x, sumf[j]);
            sumf[j] = fmaf(tx.y, ty.y, sumf[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < B; ++j) {
        float s = warp_sum32(sumf[j]);
        if ((tid & 31) == 0) buf[tid >> 5] = s;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? buf[tid] : 0.0f;
            v = warp_sum32(v);
            if (tid == 0) dst[j * nrows + row] = v;
        }
        __syncthreads();
    }
}

template <int B, int NW>
__launch_bounds__(32 * NW)
static __global__ void b2_mmvf_f32_coop(const float * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst, int ncols4, int nrows) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float4 * x4 = (const float4 *)(x + (int64_t)row * ncols4 * 4);
    const float4 * y4 = (const float4 *)y;
    float s0[B], s1[B];
#pragma unroll
    for (int j = 0; j < B; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
    for (int c = tid; c < ncols4; c += 32 * NW) {
        float4 xv = x4[c];
#pragma unroll
        for (int j = 0; j < B; ++j) {
            float4 yv = y4[j * ncols4 + c];
            s0[j] = fmaf(xv.x, yv.x, s0[j]);
            s1[j] = fmaf(xv.y, yv.y, s1[j]);
            s0[j] = fmaf(xv.z, yv.z, s0[j]);
            s1[j] = fmaf(xv.w, yv.w, s1[j]);
        }
    }
    __shared__ float sbuf[B][NW];
#pragma unroll
    for (int j = 0; j < B; ++j) {
        float s = warp_sum32(s0[j] + s1[j]);
        if (lane == 0) sbuf[j][wid] = s;
    }
    __syncthreads();
    if (wid == 0 && lane < B) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) tot += sbuf[lane][w];
        dst[lane * nrows + row] = tot;
    }
}

template <int B, int NW>
__launch_bounds__(32 * NW)
static __global__ void b2_mmvf_f32_wave(const float * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst, int ncols4, int nrows) {
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int row = blockIdx.x * NW + wid;
    if (row >= nrows) return;
    const float4 * x4 = (const float4 *)(x + (int64_t)row * ncols4 * 4);
    const float4 * y4 = (const float4 *)y;
    float s0[B], s1[B];
#pragma unroll
    for (int j = 0; j < B; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
    for (int c = lane; c < ncols4; c += 32) {
        float4 xv = x4[c];
#pragma unroll
        for (int j = 0; j < B; ++j) {
            float4 yv = y4[j * ncols4 + c];
            s0[j] = fmaf(xv.x, yv.x, s0[j]);
            s1[j] = fmaf(xv.y, yv.y, s1[j]);
            s0[j] = fmaf(xv.z, yv.z, s0[j]);
            s1[j] = fmaf(xv.w, yv.w, s1[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < B; ++j) {
        float v = warp_sum32(s0[j] + s1[j]);
        if (lane == 0) dst[j * nrows + row] = v;
    }
}

// ================= BENCH 3: DeltaNet beta_alpha gating (32x2) =================
static __global__ void b3_add(const float * __restrict__ ba, const float * __restrict__ dt, float * __restrict__ out, int H, int B) {
    int i = threadIdx.x;
    if (i < H * B) { int t = i / H, h = i % H; out[i] = ba[t * 2 * H + H + h] + dt[h]; }
}
static __global__ void b3_softplus(const float * __restrict__ in, float * __restrict__ out, int n) {
    int i = threadIdx.x; if (i < n) out[i] = softplus_f(in[i]);
}
static __global__ void b3_mul(const float * __restrict__ in, const float * __restrict__ a, float * __restrict__ out, int H, int B) {
    int i = threadIdx.x; if (i < H * B) out[i] = in[i] * a[i % H];
}
static __global__ void b3_sig(const float * __restrict__ ba, float * __restrict__ out, int H, int B) {
    int i = threadIdx.x; if (i < H * B) { int t = i / H, h = i % H; out[i] = sigmoid_f(ba[t * 2 * H + h]); }
}
static __global__ void b3_fused_4op(const float * __restrict__ ba, const float * __restrict__ dt, const float * __restrict__ ssm_a,
                                    float * __restrict__ gate, float * __restrict__ beta_sig, int H, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H * B) {
        int t = i / H, h = i % H;
        float b = ba[t * 2 * H + h];
        float a = ba[t * 2 * H + H + h];
        beta_sig[i] = sigmoid_f(b);
        gate[i] = softplus_f(a + dt[h]) * ssm_a[h];
    }
}

// ================= BENCH 4: DeltaNet build_norm_gated (128x32x2) =================
static __global__ void b4_rmsnorm_mul(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ dst, int D, float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float * xr = x + (int64_t)row * D;
    float * dr = dst + (int64_t)row * D;
    float v = xr[tid];
    float ss = v * v;
    __shared__ float sm[4];
    ss = warp_sum32(ss);
    if ((tid & 31) == 0) sm[tid >> 5] = ss;
    __syncthreads();
    float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / (float)D + eps);
    dr[tid] = v * inv * w[tid];
}
static __global__ void b4_sig_strided(const float * __restrict__ z, float * __restrict__ out, int D, int H, int B, int stride_t) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = D * H * B;
    if (idx < total) {
        int t = idx / (D * H);
        int rem = idx % (D * H);
        out[idx] = sigmoid_f(z[t * stride_t + rem]);
    }
}
static __global__ void b4_mul(const float * __restrict__ a, const float * __restrict__ b, float * __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = a[i] * b[i];
}
// Fused: 1 warp per head (D=128 = 32 * float4), 4 warps/block, 0 LDS, 0 barriers!
__launch_bounds__(128)
static __global__ void b4_fused_norm_gated(const float * __restrict__ x, const float * __restrict__ w,
                                           const float * __restrict__ z, float * __restrict__ dst,
                                           int H, int B, int stride_z_t4, float eps) {
    const int lane = threadIdx.x;
    const int wid = threadIdx.y;
    const int row = blockIdx.x * 4 + wid;
    if (row >= H * B) return;
    const int t = row / H;
    const int h = row % H;
    const float4 xv = reinterpret_cast<const float4 *>(x + (int64_t)row * 128)[lane];
    const float4 wv = reinterpret_cast<const float4 *>(w)[lane];
    const float4 zv = reinterpret_cast<const float4 *>(z)[(int64_t)t * stride_z_t4 + (int64_t)h * 32 + lane];
    float ss = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    ss = warp_sum32(ss);
    float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
    float4 out;
    out.x = xv.x * inv * wv.x * sigmoid_f(zv.x);
    out.y = xv.y * inv * wv.y * sigmoid_f(zv.y);
    out.z = xv.z * inv * wv.z * sigmoid_f(zv.z);
    out.w = xv.w * inv * wv.w * sigmoid_f(zv.w);
    reinterpret_cast<float4 *>(dst + (int64_t)row * 128)[lane] = out;
}

// ================= BENCH 5: DeltaNet CONT([8192,5]->[5,8192]) + SSM_CONV + SILU =================
static __global__ void b5_cont_transpose(const float * __restrict__ src, float * __restrict__ dst, int C, int L) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C * L;
    if (idx < total) {
        int c = idx / L;
        int t = idx % L;
        dst[idx] = src[t * C + c];
    }
}
static __global__ void b5_ssm_conv_upstream(const float * __restrict__ src, const float * __restrict__ w, float * __restrict__ dst, int C, int L, int nt) {
    int c = blockIdx.y * 128 + threadIdx.x;
    if (c >= C) return;
    const float * xb = src + (int64_t)c * L;
    const float * wb = w + (int64_t)c * 4;
    float x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
    float w0 = wb[0], w1 = wb[1], w2 = wb[2], w3 = wb[3];
    dst[0 * C + c] = silu_f(x0*w0 + x1*w1 + x2*w2 + x3*w3);
    if (nt > 1) {
        float x4 = xb[4];
        dst[1 * C + c] = silu_f(x1*w0 + x2*w1 + x3*w2 + x4*w3);
    }
}
static __global__ void b5_ssm_conv_coalesced(const float * __restrict__ src_cl, const float * __restrict__ w, float * __restrict__ dst, int C, int nt) {
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    float4 wv = reinterpret_cast<const float4 *>(w)[c];
    float x0 = src_cl[0 * C + c];
    float x1 = src_cl[1 * C + c];
    float x2 = src_cl[2 * C + c];
    float x3 = src_cl[3 * C + c];
    dst[0 * C + c] = silu_f(fmaf(x3, wv.w, fmaf(x2, wv.z, fmaf(x1, wv.y, x0 * wv.x))));
    for (int t = 1; t < nt; ++t) {
        x0 = x1; x1 = x2; x2 = x3;
        x3 = src_cl[(t + 3) * C + c];
        dst[t * C + c] = silu_f(fmaf(x3, wv.w, fmaf(x2, wv.z, fmaf(x1, wv.y, x0 * wv.x))));
    }
}

// ================= BENCH 6: QSA CONT(gate_view) + SIGMOID + MUL (4096x2) =================
static __global__ void b6_cont(const float * __restrict__ qfull, float * __restrict__ gate, int D, int H, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = D * H * B;
    if (idx < total) {
        int d = idx % D;
        int h = (idx / D) % H;
        int t = idx / (D * H);
        gate[idx] = qfull[(t * H + h) * 2 * D + D + d];
    }
}
static __global__ void b6_sig_mul(const float * __restrict__ x, const float * __restrict__ g, float * __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = x[i] * sigmoid_f(g[i]);
}
static __global__ void b6_fused_strided_sig_mul(const float * __restrict__ x, const float * __restrict__ qfull, float * __restrict__ dst, int D4, int H, int B) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total4 = D4 * H * B;
    if (idx < total4) {
        int d4 = idx % D4;
        int h = (idx / D4) % H;
        int t = idx / (D4 * H);
        float4 xv = reinterpret_cast<const float4 *>(x)[idx];
        float4 gv = reinterpret_cast<const float4 *>(qfull)[(t * H + h) * 2 * D4 + D4 + d4];
        reinterpret_cast<float4 *>(dst)[idx] = make_float4(
            xv.x * sigmoid_f(gv.x), xv.y * sigmoid_f(gv.y), xv.z * sigmoid_f(gv.z), xv.w * sigmoid_f(gv.w));
    }
}

template <typename Fn>
double bench_graph(hipStream_t stream, int slots, int reps, Fn && fn) {
    // Capture a graph that executes `slots` back-to-back rotating slots (cold L3!)
    hipGraph_t g;
    hipGraphExec_t ge;
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    for (int s = 0; s < slots; ++s) fn(s);
    HIP_CHECK(hipStreamEndCapture(stream, &g));
    HIP_CHECK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    for (int w = 0; w < 5; ++w) HIP_CHECK(hipGraphLaunch(ge, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    hipEvent_t e0, e1;
    HIP_CHECK(hipEventCreate(&e0));
    HIP_CHECK(hipEventCreate(&e1));
    HIP_CHECK(hipEventRecord(e0, stream));
    for (int r = 0; r < reps; ++r) HIP_CHECK(hipGraphLaunch(ge, stream));
    HIP_CHECK(hipEventRecord(e1, stream));
    HIP_CHECK(hipEventSynchronize(e1));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
    HIP_CHECK(hipEventDestroy(e0));
    HIP_CHECK(hipEventDestroy(e1));
    HIP_CHECK(hipGraphExecDestroy(ge));
    HIP_CHECK(hipGraphDestroy(g));
    return (double)ms * 1000.0 / (double)(slots * reps);
}

int main() {
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));

    // Allocate 256 MB rotating pool (>2.6x RX 7900 XTX 96MB L3!)
    const size_t POOL_BYTES = 256ULL * 1024 * 1024;
    float * pool = nullptr;
    HIP_CHECK(hipMalloc(&pool, POOL_BYTES));
    HIP_CHECK(hipMemset(pool, 0x3d, POOL_BYTES)); // valid small float ~0.046

    // Extra scratch buffers
    float * scratch = nullptr;
    HIP_CHECK(hipMalloc(&scratch, 32ULL * 1024 * 1024));
    HIP_CHECK(hipMemset(scratch, 0x3d, 32ULL * 1024 * 1024));

    printf("=== COLD-L3 HIP GRAPH MICROBENCHMARKS (B=2, gfx1100) ===\n\n");

    // BENCH 1: Fusion 3D (41x/step)
    {
        const int slots = 64;
        const size_t stride = 65536; // floats per slot (256 KB * 64 = 16 MB; use bigger stride to cycle 256MB!)
        const size_t slot_f = (POOL_BYTES / sizeof(float)) / slots;
        double t_base = bench_graph(stream, slots, 30, [&](int s) {
            float * base = pool + s * slot_f;
            float * w = base;
            float * cur = base + 4096;
            float * shexp = base + 12288;
            float * moe = base + 20480;
            float * dst = base + 28672;
            float * tmp_g = scratch + s * 64;
            float * tmp_s = scratch + s * 64 + 16;
            float * tmp_m = scratch + 4096 + s * 4096;
            hipLaunchKernelGGL(HIP_KERNEL_NAME(b1_mmvf_base<2>), dim3(1), dim3(256), 0, stream, w, cur, tmp_g, 1024);
            hipLaunchKernelGGL(b1_sig_base, dim3(1), dim3(32), 0, stream, tmp_g, tmp_s, 2);
            hipLaunchKernelGGL(b1_mul_bcast_base, dim3(16), dim3(256), 0, stream, shexp, tmp_s, tmp_m, 2048, 2);
            hipLaunchKernelGGL(b1_add_base, dim3(16), dim3(256), 0, stream, moe, tmp_m, dst, 4096);
        });
        double t_256 = bench_graph(stream, slots, 30, [&](int s) {
            float * base = pool + s * slot_f;
            hipLaunchKernelGGL(HIP_KERNEL_NAME(b1_fused_shexp<2, 256>), dim3(1), dim3(256), 0, stream,
                base, base + 4096, base + 12288, base + 20480, base + 20480, 512, 512);
        });
        double t_512 = bench_graph(stream, slots, 30, [&](int s) {
            float * base = pool + s * slot_f;
            hipLaunchKernelGGL(HIP_KERNEL_NAME(b1_fused_shexp<2, 512>), dim3(1), dim3(512), 0, stream,
                base, base + 4096, base + 12288, base + 20480, base + 20480, 512, 512);
        });
        printf("[1] Fusion 3D shexp_gate_mul_add (41x/step):\n");
        printf("    upstream 4-op : %6.2f us/call\n", t_base);
        printf("    fused bs=256  : %6.2f us/call  (%.2fx, save %6.1f us/step)\n", t_256, t_base/t_256, (t_base-t_256)*41);
        printf("    fused bs=512  : %6.2f us/call  (%.2fx, save %6.1f us/step)\n\n", t_512, t_base/t_512, (t_base-t_512)*41);
    }

    // BENCH 2: MoE Router F32 MMVF (2048x256, B=2, 2.0 MB/call, 41x/step)
    {
        const int slots = 96; // 96 * 2.0 MB = 192 MB (>2x 96MB L3!)
        const size_t w_f = 2048 * 256;
        double t_base = bench_graph(stream, slots, 20, [&](int s) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(b2_mmvf_upstream<2>), dim3(256), dim3(256), 0, stream,
                pool + s * w_f, scratch + s * 4096, scratch + 1024*1024 + s * 512, 1024, 256);
        });
        double t_c2 = bench_graph(stream, slots, 20, [&](int s) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(b2_mmvf_f32_coop<2, 2>), dim3(256), dim3(64), 0, stream,
                pool + s * w_f, scratch + s * 4096, scratch + 1024*1024 + s * 512, 512, 256);
        });
        double t_c4 = bench_graph(stream, slots, 20, [&](int s) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(b2_mmvf_f32_coop<2, 4>), dim3(256), dim3(128), 0, stream,
                pool + s * w_f, scratch + s * 4096, scratch + 1024*1024 + s * 512, 512, 256);
        });
        double t_c8 = bench_graph(stream, slots, 20, [&](int s) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(b2_mmvf_f32_coop<2, 8>), dim3(256), dim3(256), 0, stream,
                pool + s * w_f, scratch + s * 4096, scratch + 1024*1024 + s * 512, 512, 256);
        });
        double t_w4 = bench_graph(stream, slots, 20, [&](int s) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(b2_mmvf_f32_wave<2, 4>), dim3(64), dim3(32, 4), 0, stream,
                pool + s * w_f, scratch + s * 4096, scratch + 1024*1024 + s * 512, 512, 256);
        });
        double bytes = 2048.0 * 256.0 * 4.0;
        printf("[2] MoE Router F32 MMVF 2048x256 B=2 (41x/step, 2.0 MB/call):\n");
        printf("    upstream f2   : %6.2f us/call (%5.1f GB/s)\n", t_base, bytes/(t_base*1e3));
        printf("    coop nw=2 f4  : %6.2f us/call (%5.1f GB/s, %.2fx, save %6.1f us/step)\n", t_c2, bytes/(t_c2*1e3), t_base/t_c2, (t_base-t_c2)*41);
        printf("    coop nw=4 f4  : %6.2f us/call (%5.1f GB/s, %.2fx, save %6.1f us/step)\n", t_c4, bytes/(t_c4*1e3), t_base/t_c4, (t_base-t_c4)*41);
        printf("    coop nw=8 f4  : %6.2f us/call (%5.1f GB/s, %.2fx, save %6.1f us/step)\n", t_c8, bytes/(t_c8*1e3), t_base/t_c8, (t_base-t_c8)*41);
        printf("    wave nw=4 f4  : %6.2f us/call (%5.1f GB/s, %.2fx, save %6.1f us/step)\n\n", t_w4, bytes/(t_w4*1e3), t_base/t_w4, (t_base-t_w4)*41);
    }

    // BENCH 3: DeltaNet beta_alpha gating (32x2, 30x/step)
    {
        const int slots = 64;
        const size_t slot_f = (POOL_BYTES / sizeof(float)) / slots;
        double t_base = bench_graph(stream, slots, 30, [&](int s) {
            float * b = pool + s * slot_f;
            float * tmp1 = scratch + s * 256;
            float * tmp2 = scratch + s * 256 + 64;
            float * gate = scratch + s * 256 + 128;
            float * bsig = scratch + s * 256 + 192;
            hipLaunchKernelGGL(b3_add, dim3(1), dim3(64), 0, stream, b, b+256, tmp1, 32, 2);
            hipLaunchKernelGGL(b3_softplus, dim3(1), dim3(64), 0, stream, tmp1, tmp2, 64);
            hipLaunchKernelGGL(b3_mul, dim3(1), dim3(64), 0, stream, tmp2, b+512, gate, 32, 2);
            hipLaunchKernelGGL(b3_sig, dim3(1), dim3(64), 0, stream, b, bsig, 32, 2);
        });
        double t_fused = bench_graph(stream, slots, 30, [&](int s) {
            float * b = pool + s * slot_f;
            float * gate = scratch + s * 256 + 128;
            float * bsig = scratch + s * 256 + 192;
            hipLaunchKernelGGL(b3_fused_4op, dim3(1), dim3(64), 0, stream, b, b+256, b+512, gate, bsig, 32, 2);
        });
        printf("[3] DeltaNet beta_alpha 4-op gating (30x/step):\n");
        printf("    upstream 4-op : %6.2f us/call\n", t_base);
        printf("    fused 1-op    : %6.2f us/call  (%.2fx, save %6.1f us/step)\n\n", t_fused, t_base/t_fused, (t_base-t_fused)*30);
    }

    // BENCH 4: DeltaNet build_norm_gated (128x32x2, 30x/step)
    {
        const int slots = 64;
        const size_t slot_f = (POOL_BYTES / sizeof(float)) / slots;
        double t_base = bench_graph(stream, slots, 30, [&](int s) {
            float * b = pool + s * slot_f;
            float * x = b;
            float * w = b + 16384;
            float * z = b + 32768; // stride 12288 per tok
            float * norm = scratch + s * 32768;
            float * zsig = scratch + s * 32768 + 8192;
            float * dst  = scratch + s * 32768 + 16384;
            hipLaunchKernelGGL(b4_rmsnorm_mul, dim3(64), dim3(128), 0, stream, x, w, norm, 128, 1e-6f);
            hipLaunchKernelGGL(b4_sig_strided, dim3(32), dim3(256), 0, stream, z, zsig, 128, 32, 2, 12288);
            hipLaunchKernelGGL(b4_mul, dim3(32), dim3(256), 0, stream, norm, zsig, dst, 8192);
        });
        double t_fused = bench_graph(stream, slots, 30, [&](int s) {
            float * b = pool + s * slot_f;
            float * x = b;
            float * w = b + 16384;
            float * z = b + 32768;
            float * dst = scratch + s * 32768 + 16384;
            hipLaunchKernelGGL(b4_fused_norm_gated, dim3(16), dim3(32, 4), 0, stream, x, w, z, dst, 32, 2, 12288/4, 1e-6f);
        });
        printf("[4] DeltaNet build_norm_gated 128x32x2 (30x/step):\n");
        printf("    upstream 3-op : %6.2f us/call\n", t_base);
        printf("    fused 1-op    : %6.2f us/call  (%.2fx, save %6.1f us/step)\n\n", t_fused, t_base/t_fused, (t_base-t_fused)*30);
    }

    // BENCH 5: DeltaNet CONT([8192,5]->[5,8192]) + SSM_CONV + SILU (30x/step)
    {
        const int slots = 64;
        const size_t slot_f = (POOL_BYTES / sizeof(float)) / slots;
        double t_base = bench_graph(stream, slots, 30, [&](int s) {
            float * b = pool + s * slot_f;
            float * src_cl = b;           // [8192, 5]
            float * w = b + 65536;        // [4, 8192]
            float * tmp_lc = scratch + s * 65536;
            float * dst = scratch + s * 65536 + 45056;
            hipLaunchKernelGGL(b5_cont_transpose, dim3((8192*5+255)/256), dim3(256), 0, stream, src_cl, tmp_lc, 8192, 5);
            hipLaunchKernelGGL(b5_ssm_conv_upstream, dim3(1, 8192/128), dim3(128), 0, stream, tmp_lc, w, dst, 8192, 5, 2);
        });
        double t_fused = bench_graph(stream, slots, 30, [&](int s) {
            float * b = pool + s * slot_f;
            float * src_cl = b;
            float * w = b + 65536;
            float * dst = scratch + s * 65536 + 45056;
            hipLaunchKernelGGL(b5_ssm_conv_coalesced, dim3(8192/256), dim3(256), 0, stream, src_cl, w, dst, 8192, 2);
        });
        printf("[5] DeltaNet CONT+SSM_CONV+SILU 8192x5 B=2 (30x/step):\n");
        printf("    upstream 2-op : %6.2f us/call\n", t_base);
        printf("    fused coalesc : %6.2f us/call  (%.2fx, save %6.1f us/step)\n\n", t_fused, t_base/t_fused, (t_base-t_fused)*30);
    }

    // BENCH 6: QSA CONT(gate_view) + SIGMOID + MUL (4096x2, 11x/step)
    {
        const int slots = 64;
        const size_t slot_f = (POOL_BYTES / sizeof(float)) / slots;
        double t_base = bench_graph(stream, slots, 30, [&](int s) {
            float * b = pool + s * slot_f;
            float * x = b;
            float * qfull = b + 16384;
            float * gate = scratch + s * 16384;
            float * dst = scratch + s * 16384 + 8192;
            hipLaunchKernelGGL(b6_cont, dim3(32), dim3(256), 0, stream, qfull, gate, 256, 16, 2);
            hipLaunchKernelGGL(b6_sig_mul, dim3(32), dim3(256), 0, stream, x, gate, dst, 8192);
        });
        double t_fused = bench_graph(stream, slots, 30, [&](int s) {
            float * b = pool + s * slot_f;
            float * x = b;
            float * qfull = b + 16384;
            float * dst = scratch + s * 16384 + 8192;
            hipLaunchKernelGGL(b6_fused_strided_sig_mul, dim3(8), dim3(256), 0, stream, x, qfull, dst, 64, 16, 2);
        });
        printf("[6] QSA CONT+SIGMOID+MUL 4096x2 (11x/step):\n");
        printf("    upstream 2-op : %6.2f us/call\n", t_base);
        printf("    fused strided : %6.2f us/call  (%.2fx, save %6.1f us/step)\n\n", t_fused, t_base/t_fused, (t_base-t_fused)*11);
    }

    HIP_CHECK(hipFree(pool));
    HIP_CHECK(hipFree(scratch));
    HIP_CHECK(hipStreamDestroy(stream));
    return 0;
}
