#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>

#define QK8_0 32
struct __attribute__((packed)) block_q8_0 {
    __half d;
    int8_t qs[32];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 bytes");

struct block_q8_1 {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(block_q8_1) == 36, "block_q8_1 must be 36 bytes");

// Unaligned load helpers on gfx1100
struct __attribute__((packed, aligned(2))) u32x2_u { uint32_t x, y; };
struct __attribute__((packed, aligned(2))) u32x4_u { uint32_t x, y, z, w; };

static __device__ __forceinline__ int get_int_b2(const void * x, int i32) {
    const uint16_t * x16 = (const uint16_t *)x;
    return (int)x16[2*i32] | ((int)x16[2*i32 + 1] << 16);
}

static __device__ __forceinline__ int sdot4(int a, int b, int c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}

static __device__ __forceinline__ float warp_sum32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// Fast int8x4 * float4 dot using hardware byte unpack + FMA
static __device__ __forceinline__ float dot_i8x4_f4(uint32_t q4, float4 x) {
    float q0 = (float)(int8_t)(q4 & 0xFF);
    float q1 = (float)(int8_t)((q4 >> 8) & 0xFF);
    float q2 = (float)(int8_t)((q4 >> 16) & 0xFF);
    float q3 = (float)(int8_t)((q4 >> 24) & 0xFF);
    float s = fmaf(q0, x.x, q1 * x.y);
    s = fmaf(q2, x.z, s);
    s = fmaf(q3, x.w, s);
    return s;
}

// Reference quantize_q8_1 (upstream style)
__global__ void quantize_q8_1_ref(const float * __restrict__ x, block_q8_1 * __restrict__ vy, int K) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y;
    if (tid >= K) return;
    const float * row = x + col * K;
    float xi = row[tid];
    float amax = fabsf(xi);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    float d = amax / 127.0f;
    int8_t q = (d != 0.0f) ? (int8_t)__float2int_rn(xi / d) : 0;
    int ib = tid / 32;
    int iqs = tid % 32;
    block_q8_1 * out = vy + col * (K / 32) + ib;
    out->qs[iqs] = q;
    if (iqs == 0) out->ds = __halves2half2(__float2half(d), __float2half(0.0f));
}

// V0: Exact upstream RDNA3 Q8_0 mmvq (nwarps=8, rows=1, get_int_b2, vdr=2, j-outer)
template <int B>
__launch_bounds__(256, 1)
__global__ void k_v0_upstream(const block_q8_0 * __restrict__ vx, const block_q8_1 * __restrict__ vy,
                              float * __restrict__ dst, int K, int N) {
    constexpr int nwarps = 8;
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int row = blockIdx.x;
    if (row >= N) return;
    const int nb = K / 32;
    const block_q8_0 * wrow = vx + (size_t)row * nb;

    float tmp[B] = {0.0f};
    // qi=8, vdr=2 => 4 lanes/block => blocks_per_iter = 2*256/8 = 64
    for (int kbx = tid / 4; kbx < nb; kbx += 64) {
        int iqs = 2 * (tid % 4);
        #pragma unroll
        for (int j = 0; j < B; ++j) {
            const block_q8_0 * b0 = wrow + kbx;
            const block_q8_1 * b1 = vy + j * nb + kbx;
            int v0 = get_int_b2(b0->qs, iqs + 0);
            int v1 = get_int_b2(b0->qs, iqs + 1);
            int u0 = ((const int *)b1->qs)[iqs + 0];
            int u1 = ((const int *)b1->qs)[iqs + 1];
            int sumi = sdot4(v0, u0, 0);
            sumi = sdot4(v1, u1, sumi);
            tmp[j] += __half2float(b0->d) * __low2float(b1->ds) * (float)sumi;
        }
    }
    __shared__ float smem[nwarps - 1][B][32];
    if (threadIdx.y > 0) {
        #pragma unroll
        for (int j = 0; j < B; ++j) smem[threadIdx.y - 1][j][threadIdx.x] = tmp[j];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    #pragma unroll
    for (int j = 0; j < B; ++j) {
        #pragma unroll
        for (int l = 0; l < nwarps - 1; ++l) tmp[j] += smem[l][j][threadIdx.x];
        float s = warp_sum32(tmp[j]);
        if (threadIdx.x == 0) dst[j * N + row] = s;
    }
}

// V1: F32 direct (NO quantize_q8_1!), 1 wave/row, 4 rows/WG, ZERO LDS, ZERO barriers, uint4 (2 lanes/block!)
template <int B, int W_ROWS>
__launch_bounds__(W_ROWS * 32, 2)
__global__ void k_v1_f32_1w_u4(const block_q8_0 * __restrict__ vx, const float * __restrict__ x,
                               float * __restrict__ dst, int K, int N) {
    const int row = blockIdx.x * W_ROWS + threadIdx.y;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const int nb = K / 32;
    const block_q8_0 * wrow = vx + (size_t)row * nb;

    // 2 lanes per block_q8_0: 16 blocks per iteration across 32 lanes!
    const int half_blk = lane & 1; // 0 = bytes [0..15], 1 = bytes [16..31]
    float acc[B] = {0.0f};
    for (int kbx = lane >> 1; kbx < nb; kbx += 16) {
        const block_q8_0 * b0 = wrow + kbx;
        const float d = __half2float(b0->d);
        u32x4_u q = *(const u32x4_u *)(b0->qs + half_blk * 16);
        int xbase = kbx * 32 + half_blk * 16;
        #pragma unroll
        for (int j = 0; j < B; ++j) {
            const float4 * xp = (const float4 *)(x + j * K + xbase);
            float s = dot_i8x4_f4(q.x, xp[0]) + dot_i8x4_f4(q.y, xp[1])
                    + dot_i8x4_f4(q.z, xp[2]) + dot_i8x4_f4(q.w, xp[3]);
            acc[j] = fmaf(d, s, acc[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < B; ++j) {
        float s = warp_sum32(acc[j]);
        if (lane == 0) dst[j * N + row] = s;
    }
}

// V2: F32 direct (NO quantize_q8_1!), 1 wave handles R_PER_W rows (shares x loads!), 4 waves/WG, ZERO LDS, ZERO barriers, uint4!
template <int B, int W_PER_WG, int R_PER_W>
__launch_bounds__(W_PER_WG * 32, 2)
__global__ void k_v2_f32_1w_multi_row_u4(const block_q8_0 * __restrict__ vx, const float * __restrict__ x,
                                         float * __restrict__ dst, int K, int N) {
    const int row0 = (blockIdx.x * W_PER_WG + threadIdx.y) * R_PER_W;
    if (row0 >= N) return;
    const int lane = threadIdx.x;
    const int nb = K / 32;
    const int half_blk = lane & 1;

    float acc[R_PER_W][B];
    #pragma unroll
    for (int r = 0; r < R_PER_W; ++r)
        #pragma unroll
        for (int j = 0; j < B; ++j) acc[r][j] = 0.0f;

    for (int kbx = lane >> 1; kbx < nb; kbx += 16) {
        int xbase = kbx * 32 + half_blk * 16;
        float4 xv[B][4];
        #pragma unroll
        for (int j = 0; j < B; ++j) {
            const float4 * xp = (const float4 *)(x + j * K + xbase);
            xv[j][0] = xp[0]; xv[j][1] = xp[1]; xv[j][2] = xp[2]; xv[j][3] = xp[3];
        }
        #pragma unroll
        for (int r = 0; r < R_PER_W; ++r) {
            int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
            const block_q8_0 * b0 = vx + (size_t)rr * nb + kbx;
            const float d = __half2float(b0->d);
            u32x4_u q = *(const u32x4_u *)(b0->qs + half_blk * 16);
            #pragma unroll
            for (int j = 0; j < B; ++j) {
                float s = dot_i8x4_f4(q.x, xv[j][0]) + dot_i8x4_f4(q.y, xv[j][1])
                        + dot_i8x4_f4(q.z, xv[j][2]) + dot_i8x4_f4(q.w, xv[j][3]);
                acc[r][j] = fmaf(d, s, acc[r][j]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R_PER_W; ++r) {
        if (row0 + r < N) {
            #pragma unroll
            for (int j = 0; j < B; ++j) {
                float s = warp_sum32(acc[r][j]);
                if (lane == 0) dst[j * N + row0 + r] = s;
            }
        }
    }
}

// V3: On-the-fly 2-lane register q8_1 + sdot4 (NO quantize_q8_1 launch, ZERO LDS, ZERO barriers!), uint4 weights, R_PER_W rows/wave!
static __device__ __forceinline__ uint32_t pack_i8x4(float4 v, float inv_d) {
    uint32_t b0 = (uint8_t)(int8_t)__float2int_rn(v.x * inv_d);
    uint32_t b1 = (uint8_t)(int8_t)__float2int_rn(v.y * inv_d);
    uint32_t b2 = (uint8_t)(int8_t)__float2int_rn(v.z * inv_d);
    uint32_t b3 = (uint8_t)(int8_t)__float2int_rn(v.w * inv_d);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

template <int B, int W_PER_WG, int R_PER_W>
__launch_bounds__(W_PER_WG * 32, 2)
__global__ void k_v3_inreg_sdot4_u4(const block_q8_0 * __restrict__ vx, const float * __restrict__ x,
                                    float * __restrict__ dst, int K, int N) {
    const int row0 = (blockIdx.x * W_PER_WG + threadIdx.y) * R_PER_W;
    if (row0 >= N) return;
    const int lane = threadIdx.x;
    const int nb = K / 32;
    const int half_blk = lane & 1;

    float acc[R_PER_W][B];
    #pragma unroll
    for (int r = 0; r < R_PER_W; ++r)
        #pragma unroll
        for (int j = 0; j < B; ++j) acc[r][j] = 0.0f;

    for (int kbx = lane >> 1; kbx < nb; kbx += 16) {
        int xbase = kbx * 32 + half_blk * 16;
        uint32_t xq[B][4];
        float xd[B];
        #pragma unroll
        for (int j = 0; j < B; ++j) {
            const float4 * xp = (const float4 *)(x + j * K + xbase);
            float4 f0 = xp[0], f1 = xp[1], f2 = xp[2], f3 = xp[3];
            float am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w))));
            am = fmaxf(am, fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w))));
            am = fmaxf(am, __shfl_xor(am, 1, 32));
            float d = am / 127.0f;
            float inv_d = (d != 0.0f) ? (127.0f / am) : 0.0f;
            xd[j] = d;
            xq[j][0] = pack_i8x4(f0, inv_d);
            xq[j][1] = pack_i8x4(f1, inv_d);
            xq[j][2] = pack_i8x4(f2, inv_d);
            xq[j][3] = pack_i8x4(f3, inv_d);
        }
        #pragma unroll
        for (int r = 0; r < R_PER_W; ++r) {
            int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
            const block_q8_0 * b0 = vx + (size_t)rr * nb + kbx;
            const float dw = __half2float(b0->d);
            u32x4_u q = *(const u32x4_u *)(b0->qs + half_blk * 16);
            #pragma unroll
            for (int j = 0; j < B; ++j) {
                int sumi = sdot4((int)q.x, (int)xq[j][0], 0);
                sumi = sdot4((int)q.y, (int)xq[j][1], sumi);
                sumi = sdot4((int)q.z, (int)xq[j][2], sumi);
                sumi = sdot4((int)q.w, (int)xq[j][3], sumi);
                acc[r][j] = fmaf(dw * xd[j], (float)sumi, acc[r][j]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R_PER_W; ++r) {
        if (row0 + r < N) {
            #pragma unroll
            for (int j = 0; j < B; ++j) {
                float s = warp_sum32(acc[r][j]);
                if (lane == 0) dst[j * N + row0 + r] = s;
            }
        }
    }
}

// V4: Collaborative 4-wave/row (128 threads/WG, 1 single __syncthreads, NO quantize_q8_1, uint4!) — ideal for small N like 8192x260 & 4096x2048!
template <int B, int NWARPS>
__launch_bounds__(NWARPS * 32, 2)
__global__ void k_v4_f32_collab_u4(const block_q8_0 * __restrict__ vx, const float * __restrict__ x,
                                   float * __restrict__ dst, int K, int N) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int nb = K / 32;
    const block_q8_0 * wrow = vx + (size_t)row * nb;
    const int half_blk = tid & 1;
    const int stride_blk = NWARPS * 16;

    float acc[B] = {0.0f};
    for (int kbx = tid >> 1; kbx < nb; kbx += stride_blk) {
        const block_q8_0 * b0 = wrow + kbx;
        const float d = __half2float(b0->d);
        u32x4_u q = *(const u32x4_u *)(b0->qs + half_blk * 16);
        int xbase = kbx * 32 + half_blk * 16;
        #pragma unroll
        for (int j = 0; j < B; ++j) {
            const float4 * xp = (const float4 *)(x + j * K + xbase);
            float s = dot_i8x4_f4(q.x, xp[0]) + dot_i8x4_f4(q.y, xp[1])
                    + dot_i8x4_f4(q.z, xp[2]) + dot_i8x4_f4(q.w, xp[3]);
            acc[j] = fmaf(d, s, acc[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < B; ++j) acc[j] = warp_sum32(acc[j]);
    __shared__ float smem[NWARPS][B];
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int j = 0; j < B; ++j) smem[threadIdx.y][j] = acc[j];
    }
    __syncthreads();
    if (threadIdx.y == 0 && threadIdx.x < B) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) s += smem[w][threadIdx.x];
        dst[threadIdx.x * N + row] = s;
    }
}

// V5: Pre-quantized q8_1 (upstream quantize) + 1w/row, 2 rows/wave, 4 waves/WG, ZERO LDS, uint4 + sdot4 (tests pure kernel speed vs V0!)
template <int B, int W_PER_WG, int R_PER_W>
__launch_bounds__(W_PER_WG * 32, 2)
__global__ void k_v5_q81_1w_u4(const block_q8_0 * __restrict__ vx, const block_q8_1 * __restrict__ vy,
                               float * __restrict__ dst, int K, int N) {
    const int row0 = (blockIdx.x * W_PER_WG + threadIdx.y) * R_PER_W;
    if (row0 >= N) return;
    const int lane = threadIdx.x;
    const int nb = K / 32;
    const int half_blk = lane & 1;

    float acc[R_PER_W][B];
    #pragma unroll
    for (int r = 0; r < R_PER_W; ++r)
        #pragma unroll
        for (int j = 0; j < B; ++j) acc[r][j] = 0.0f;

    for (int kbx = lane >> 1; kbx < nb; kbx += 16) {
        u32x4_u uv[B];
        float xd[B];
        #pragma unroll
        for (int j = 0; j < B; ++j) {
            const block_q8_1 * b1 = vy + j * nb + kbx;
            xd[j] = __low2float(b1->ds);
            uv[j] = *(const u32x4_u *)(b1->qs + half_blk * 16);
        }
        #pragma unroll
        for (int r = 0; r < R_PER_W; ++r) {
            int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
            const block_q8_0 * b0 = vx + (size_t)rr * nb + kbx;
            const float dw = __half2float(b0->d);
            u32x4_u q = *(const u32x4_u *)(b0->qs + half_blk * 16);
            #pragma unroll
            for (int j = 0; j < B; ++j) {
                int sumi = sdot4((int)q.x, (int)uv[j].x, 0);
                sumi = sdot4((int)q.y, (int)uv[j].y, sumi);
                sumi = sdot4((int)q.z, (int)uv[j].z, sumi);
                sumi = sdot4((int)q.w, (int)uv[j].w, sumi);
                acc[r][j] = fmaf(dw * xd[j], (float)sumi, acc[r][j]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R_PER_W; ++r) {
        if (row0 + r < N) {
            #pragma unroll
            for (int j = 0; j < B; ++j) {
                float s = warp_sum32(acc[r][j]);
                if (lane == 0) dst[j * N + row0 + r] = s;
            }
        }
    }
}

// V6: MoE ffn_down_exps (512x2048x256, 8 experts, B=2) upstream vs uint4+F32 direct (NO quantize_q8_1!)
__launch_bounds__(64, 4)
__global__ void k_moe_down_upstream(const block_q8_0 * __restrict__ vx, const block_q8_1 * __restrict__ vy,
                                    const int32_t * __restrict__ ids, float * __restrict__ dst, int K, int N) {
    constexpr int R = 2;
    const int tok = threadIdx.y; // 0..1
    const int ch = blockIdx.y;   // 0..7
    const int row0 = blockIdx.x * R;
    const int nb = K / 32;
    const int exp_id = ids[tok * 8 + ch];
    const block_q8_0 * we = vx + (size_t)exp_id * N * nb + (size_t)row0 * nb;
    const block_q8_1 * y = vy + (tok * 8 + ch) * nb;
    float acc[R] = {0.0f};
    for (int kbx = threadIdx.x / 4; kbx < nb; kbx += 8) {
        int iqs = 2 * (threadIdx.x % 4);
        int u0 = ((const int *)y[kbx].qs)[iqs + 0];
        int u1 = ((const int *)y[kbx].qs)[iqs + 1];
        float dy = __low2float(y[kbx].ds);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const block_q8_0 * b0 = we + r * nb + kbx;
            int v0 = get_int_b2(b0->qs, iqs + 0);
            int v1 = get_int_b2(b0->qs, iqs + 1);
            int s = sdot4(v0, u0, 0);
            s = sdot4(v1, u1, s);
            acc[r] += __half2float(b0->d) * dy * (float)s;
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float s = warp_sum32(acc[r]);
        if (threadIdx.x == 0) dst[(tok * 8 + ch) * N + row0 + r] = s;
    }
}

template <int R>
__launch_bounds__(64, 4)
__global__ void k_moe_down_f32_u4(const block_q8_0 * __restrict__ vx, const float * __restrict__ x,
                                  const int32_t * __restrict__ ids, float * __restrict__ dst, int K, int N) {
    const int tok = threadIdx.y; // 0..1
    const int ch = blockIdx.y;   // 0..7
    const int row0 = blockIdx.x * R;
    const int nb = K / 32;
    const int exp_id = ids[tok * 8 + ch];
    const block_q8_0 * we = vx + (size_t)exp_id * N * nb + (size_t)row0 * nb;
    const float * xp_base = x + (tok * 8 + ch) * K;
    const int lane = threadIdx.x;
    const int half_blk = lane & 1;

    float acc[R] = {0.0f};
    for (int kbx = lane >> 1; kbx < nb; kbx += 16) {
        const float4 * xp = (const float4 *)(xp_base + kbx * 32 + half_blk * 16);
        float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const block_q8_0 * b0 = we + r * nb + kbx;
            float dw = __half2float(b0->d);
            u32x4_u q = *(const u32x4_u *)(b0->qs + half_blk * 16);
            float s = dot_i8x4_f4(q.x, x0) + dot_i8x4_f4(q.y, x1) + dot_i8x4_f4(q.z, x2) + dot_i8x4_f4(q.w, x3);
            acc[r] = fmaf(dw, s, acc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float s = warp_sum32(acc[r]);
        if (lane == 0) dst[(tok * 8 + ch) * N + row0 + r] = s;
    }
}

static void check_hip(hipError_t e, const char * msg) {
    if (e != hipSuccess) { fprintf(stderr, "HIP ERR %s: %s\n", msg, hipGetErrorString(e)); exit(1); }
}

template <typename Fn>
static double time_graph(Fn launch_all, int n_copies, int n_iters) {
    hipStream_t st;
    check_hip(hipStreamCreate(&st), "stream");
    // Capture HIP graph to match production replay!
    hipGraph_t g; hipGraphExec_t ge;
    check_hip(hipStreamBeginCapture(st, hipStreamCaptureModeGlobal), "begin");
    launch_all(st);
    check_hip(hipStreamEndCapture(st, &g), "end");
    check_hip(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0), "inst");

    for (int i = 0; i < 6; ++i) check_hip(hipGraphLaunch(ge, st), "warm");
    check_hip(hipStreamSynchronize(st), "sync0");

    hipEvent_t e0, e1;
    check_hip(hipEventCreate(&e0), "e0"); check_hip(hipEventCreate(&e1), "e1");
    check_hip(hipEventRecord(e0, st), "r0");
    for (int i = 0; i < n_iters; ++i) check_hip(hipGraphLaunch(ge, st), "run");
    check_hip(hipEventRecord(e1, st), "r1");
    check_hip(hipEventSynchronize(e1), "s1");
    float ms = 0.0f;
    check_hip(hipEventElapsedTime(&ms, e0, e1), "el");

    hipEventDestroy(e0); hipEventDestroy(e1);
    hipGraphExecDestroy(ge); hipGraphDestroy(g); hipStreamDestroy(st);
    return (double)ms * 1000.0 / (double)(n_iters * n_copies);
}

int main(int argc, char ** argv) {
    int dev = (argc > 1) ? atoi(argv[1]) : 0;
    check_hip(hipSetDevice(dev), "setdev");

    struct Case { const char * name; int K; int N; int copies; int count_per_step; };
    Case cases[] = {
        { "attn_qkv_gate",  2048, 12288,  8, 30 }, // 8*26.7MB = 214MB
        { "ssm_out+a_out",  4096,  2048, 24, 41 }, // 24*8.9MB = 214MB
        { "attn_q",         2048,  8192, 12, 10 }, // 12*17.8MB = 214MB
        { "hc_down_inject", 8192,   260, 80, 82 }, // 80*2.26MB = 181MB
        { "output.weight",  2048, 248320, 1,  2 }, // 540MB (>96MB L3!)
    };

    printf("=== COLD-L3 RDNA3 Q8_0 MMVQ BENCHMARK (HIP GRAPH REPLAY, B=2, ROCm%d) ===\n", dev);
    for (auto & c : cases) {
        size_t nb_mat = (size_t)c.N * (c.K / 32);
        size_t bytes_mat = nb_mat * sizeof(block_q8_0);
        block_q8_0 * d_w = nullptr;
        float * d_x = nullptr, * d_y0 = nullptr, * d_y1 = nullptr;
        block_q8_1 * d_xq = nullptr;
        check_hip(hipMalloc(&d_w, bytes_mat * c.copies), "mw");
        check_hip(hipMalloc(&d_x, 2 * c.K * sizeof(float)), "mx");
        check_hip(hipMalloc(&d_xq, 2 * (c.K / 32) * sizeof(block_q8_1)), "mxq");
        check_hip(hipMalloc(&d_y0, 2 * c.N * sizeof(float)), "my0");
        check_hip(hipMalloc(&d_y1, 2 * c.N * sizeof(float)), "my1");

        // Init non-trivial random weights & x
        std::vector<block_q8_0> hw(nb_mat);
        for (size_t b = 0; b < nb_mat; ++b) {
            hw[b].d = __float2half(0.01f * ((b % 13) + 1));
            for (int i = 0; i < 32; ++i) hw[b].qs[i] = (int8_t)(((b * 7 + i * 11) % 127) - 63);
        }
        for (int cp = 0; cp < c.copies; ++cp) {
            check_hip(hipMemcpy(d_w + cp * nb_mat, hw.data(), bytes_mat, hipMemcpyHostToDevice), "cpw");
        }
        std::vector<float> hx(2 * c.K);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = ((int)((i * 2654435761u) % 2000) - 1000) * 0.001f;
        check_hip(hipMemcpy(d_x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice), "cpx");

        int iters = (c.N > 100000) ? 20 : 40;
        double us_v0 = time_graph([&](hipStream_t st) {
            for (int cp = 0; cp < c.copies; ++cp) {
                quantize_q8_1_ref<<<dim3((c.K + 255)/256, 2), 256, 0, st>>>(d_x, d_xq, c.K);
                k_v0_upstream<2><<<dim3(c.N), dim3(32, 8), 0, st>>>(d_w + cp * nb_mat, d_xq, d_y0, c.K, c.N);
            }
        }, c.copies, iters);

        double us_v1 = time_graph([&](hipStream_t st) {
            for (int cp = 0; cp < c.copies; ++cp)
                k_v1_f32_1w_u4<2, 4><<<dim3((c.N + 3)/4), dim3(32, 4), 0, st>>>(d_w + cp * nb_mat, d_x, d_y1, c.K, c.N);
        }, c.copies, iters);

        // Verify numerical match V1 vs V0
        std::vector<float> hy0(2 * c.N), hy1(2 * c.N);
        hipMemcpy(hy0.data(), d_y0, hy0.size()*4, hipMemcpyDeviceToHost);
        hipMemcpy(hy1.data(), d_y1, hy1.size()*4, hipMemcpyDeviceToHost);
        double max_rel = 0, rms_y = 0, rms_d = 0;
        for (size_t i = 0; i < hy0.size(); ++i) {
            double d = hy0[i] - hy1[i];
            rms_y += hy0[i]*hy0[i]; rms_d += d*d;
        }
        max_rel = sqrt(rms_d / (rms_y + 1e-30));

        double us_v2_2r = time_graph([&](hipStream_t st) {
            for (int cp = 0; cp < c.copies; ++cp)
                k_v2_f32_1w_multi_row_u4<2, 4, 2><<<dim3((c.N + 7)/8), dim3(32, 4), 0, st>>>(d_w + cp * nb_mat, d_x, d_y1, c.K, c.N);
        }, c.copies, iters);

        double us_v2_4r = time_graph([&](hipStream_t st) {
            for (int cp = 0; cp < c.copies; ++cp)
                k_v2_f32_1w_multi_row_u4<2, 4, 4><<<dim3((c.N + 15)/16), dim3(32, 4), 0, st>>>(d_w + cp * nb_mat, d_x, d_y1, c.K, c.N);
        }, c.copies, iters);

        double us_v3_2r = time_graph([&](hipStream_t st) {
            for (int cp = 0; cp < c.copies; ++cp)
                k_v3_inreg_sdot4_u4<2, 4, 2><<<dim3((c.N + 7)/8), dim3(32, 4), 0, st>>>(d_w + cp * nb_mat, d_x, d_y1, c.K, c.N);
        }, c.copies, iters);

        double us_v3_4r = time_graph([&](hipStream_t st) {
            for (int cp = 0; cp < c.copies; ++cp)
                k_v3_inreg_sdot4_u4<2, 4, 4><<<dim3((c.N + 15)/16), dim3(32, 4), 0, st>>>(d_w + cp * nb_mat, d_x, d_y1, c.K, c.N);
        }, c.copies, iters);

        double us_v4_4w = time_graph([&](hipStream_t st) {
            for (int cp = 0; cp < c.copies; ++cp)
                k_v4_f32_collab_u4<2, 4><<<dim3(c.N), dim3(32, 4), 0, st>>>(d_w + cp * nb_mat, d_x, d_y1, c.K, c.N);
        }, c.copies, iters);

        double us_v5_q81 = time_graph([&](hipStream_t st) {
            for (int cp = 0; cp < c.copies; ++cp) {
                quantize_q8_1_ref<<<dim3((c.K + 255)/256, 2), 256, 0, st>>>(d_x, d_xq, c.K);
                k_v5_q81_1w_u4<2, 4, 2><<<dim3((c.N + 7)/8), dim3(32, 4), 0, st>>>(d_w + cp * nb_mat, d_xq, d_y1, c.K, c.N);
            }
        }, c.copies, iters);

        double mb = (double)bytes_mat / 1e6;
        double best = us_v0;
        const char * bname = "V0";
        auto upd = [&](double u, const char * n) { if (u < best) { best = u; bname = n; } };
        upd(us_v1, "V1_f32_1w1r"); upd(us_v2_2r, "V2_f32_1w2r"); upd(us_v2_4r, "V2_f32_1w4r");
        upd(us_v3_2r, "V3_sdot4_2r"); upd(us_v3_4r, "V3_sdot4_4r"); upd(us_v4_4w, "V4_f32_4w1r"); upd(us_v5_q81, "V5_q81_2r");

        printf("\n[%s %dx%d | %.2f MB | x%d/step | V1 rel_diff_vs_q81=%.4f]\n", c.name, c.K, c.N, mb, c.count_per_step, max_rel);
        printf("  V0_upstream(q81+8w): %6.2f us (%5.0f GB/s)\n", us_v0, mb / us_v0 * 1e3);
        printf("  V1_f32_1w1r_u4:      %6.2f us (%5.0f GB/s)  %.2fx\n", us_v1, mb / us_v1 * 1e3, us_v0 / us_v1);
        printf("  V2_f32_1w2r_u4:      %6.2f us (%5.0f GB/s)  %.2fx\n", us_v2_2r, mb / us_v2_2r * 1e3, us_v0 / us_v2_2r);
        printf("  V2_f32_1w4r_u4:      %6.2f us (%5.0f GB/s)  %.2fx\n", us_v2_4r, mb / us_v2_4r * 1e3, us_v0 / us_v2_4r);
        printf("  V3_inreg_sdot4_2r:   %6.2f us (%5.0f GB/s)  %.2fx\n", us_v3_2r, mb / us_v3_2r * 1e3, us_v0 / us_v3_2r);
        printf("  V3_inreg_sdot4_4r:   %6.2f us (%5.0f GB/s)  %.2fx\n", us_v3_4r, mb / us_v3_4r * 1e3, us_v0 / us_v3_4r);
        printf("  V4_f32_4w1r_collab:  %6.2f us (%5.0f GB/s)  %.2fx\n", us_v4_4w, mb / us_v4_4w * 1e3, us_v0 / us_v4_4w);
        printf("  V5_q81_1w2r_u4:      %6.2f us (%5.0f GB/s)  %.2fx\n", us_v5_q81, mb / us_v5_q81 * 1e3, us_v0 / us_v5_q81);
        printf("  >>> WINNER: %-14s saves %+.2f us/op -> %+.3f ms/step!\n", bname, us_v0 - best, (us_v0 - best) * c.count_per_step / 1000.0);
        fflush(stdout);

        hipFree(d_w); hipFree(d_x); hipFree(d_xq); hipFree(d_y0); hipFree(d_y1);
    }

    // MoE ffn_down_exps (K=512, N=2048, 32 experts pool, 8 experts x B=2 = 14 unique experts ~15.6MB, 12 layers = 187MB > L3!)
    {
        int K = 512, N = 2048, n_exp = 32, n_layers = 12;
        size_t nb_layer = (size_t)n_exp * N * (K / 32);
        block_q8_0 * d_w; float * d_x, * d_y; block_q8_1 * d_xq; int32_t * d_ids;
        check_hip(hipMalloc(&d_w, nb_layer * sizeof(block_q8_0) * n_layers), "mw");
        check_hip(hipMalloc(&d_x, 16 * K * 4), "mx");
        check_hip(hipMalloc(&d_xq, 16 * (K/32) * sizeof(block_q8_1)), "mxq");
        check_hip(hipMalloc(&d_y, 16 * N * 4), "my");
        check_hip(hipMalloc(&d_ids, 16 * 4), "mids");
        int32_t hids[16] = {0,1,2,3,4,5,6,7, 5,6,7,8,9,10,11,12}; // 13 unique experts (realistic MTP b=2!)
        hipMemcpy(d_ids, hids, 64, hipMemcpyHostToDevice);
        hipMemset(d_w, 1, nb_layer * sizeof(block_q8_0) * n_layers);
        hipMemset(d_x, 0, 16 * K * 4);

        double us_m0 = time_graph([&](hipStream_t st) {
            for (int l = 0; l < n_layers; ++l) {
                quantize_q8_1_ref<<<dim3(K/256, 16), 256, 0, st>>>(d_x, d_xq, K);
                k_moe_down_upstream<<<dim3(N/2, 8), dim3(32, 2), 0, st>>>(d_w + l * nb_layer, d_xq, d_ids, d_y, K, N);
            }
        }, n_layers, 40);
        double us_m1 = time_graph([&](hipStream_t st) {
            for (int l = 0; l < n_layers; ++l)
                k_moe_down_f32_u4<2><<<dim3(N/2, 8), dim3(32, 2), 0, st>>>(d_w + l * nb_layer, d_x, d_ids, d_y, K, N);
        }, n_layers, 40);
        double us_m2 = time_graph([&](hipStream_t st) {
            for (int l = 0; l < n_layers; ++l)
                k_moe_down_f32_u4<4><<<dim3(N/4, 8), dim3(32, 2), 0, st>>>(d_w + l * nb_layer, d_x, d_ids, d_y, K, N);
        }, n_layers, 40);
        double mb = 13.0 * N * (K / 32) * 34.0 / 1e6;
        printf("\n[MoE ffn_down_exps 512x2048x256 (13 uniq exp = %.2f MB) | x41/step]\n", mb);
        printf("  M0_upstream(q81+get_int_b2+R2): %6.2f us (%5.0f GB/s)\n", us_m0, mb / us_m0 * 1e3);
        printf("  M1_f32_u4_R2 (no quantize):     %6.2f us (%5.0f GB/s)  %.2fx  (41L: %+.3f ms)\n", us_m1, mb / us_m1 * 1e3, us_m0 / us_m1, (us_m0 - us_m1)*41/1000.0);
        printf("  M2_f32_u4_R4 (no quantize):     %6.2f us (%5.0f GB/s)  %.2fx  (41L: %+.3f ms)\n", us_m2, mb / us_m2 * 1e3, us_m0 / us_m2, (us_m0 - us_m2)*41/1000.0);
        hipFree(d_w); hipFree(d_x); hipFree(d_xq); hipFree(d_y); hipFree(d_ids);
    }
    return 0;
}
