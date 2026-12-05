#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

static __device__ __forceinline__ float warp_reduce_sum_32(float x) {
    x += __shfl_xor(x, 16, 32);
    x += __shfl_xor(x, 8, 32);
    x += __shfl_xor(x, 4, 32);
    x += __shfl_xor(x, 2, 32);
    x += __shfl_xor(x, 1, 32);
    return x;
}

static __device__ __forceinline__ void bf16x8_fma(const uint4 xv, const float4 y0, const float4 y1, float & a0, float & a1) {
    a0 = fmaf(__uint_as_float(xv.x << 16),         y0.x, a0);
    a1 = fmaf(__uint_as_float(xv.x & 0xffff0000u), y0.y, a1);
    a0 = fmaf(__uint_as_float(xv.y << 16),         y0.z, a0);
    a1 = fmaf(__uint_as_float(xv.y & 0xffff0000u), y0.w, a1);
    a0 = fmaf(__uint_as_float(xv.z << 16),         y1.x, a0);
    a1 = fmaf(__uint_as_float(xv.z & 0xffff0000u), y1.y, a1);
    a0 = fmaf(__uint_as_float(xv.w << 16),         y1.z, a0);
    a1 = fmaf(__uint_as_float(xv.w & 0xffff0000u), y1.w, a1);
}

// V0: Current upstream mmvf (32-bit loads, block_size=256/128, 2 barriers per j)
template<int ncols_dst, int BS>
__global__ void k_orig(const uint32_t * __restrict__ x, const float2 * __restrict__ y, float * __restrict__ dst, int K, int M) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int K2 = K / 2;
    const uint32_t * xr = x + (int64_t)row * K2;
    float sum[ncols_dst];
    #pragma unroll
    for (int j = 0; j < ncols_dst; ++j) sum[j] = 0.0f;
    for (int c = tid; c < K2; c += BS) {
        uint32_t w = xr[c];
        float x0 = __uint_as_float(w << 16);
        float x1 = __uint_as_float(w & 0xffff0000u);
        #pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            float2 yv = y[j * K2 + c];
            sum[j] = fmaf(x0, yv.x, sum[j]);
            sum[j] = fmaf(x1, yv.y, sum[j]);
        }
    }
    __shared__ float sbuf[32];
    #pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sum[j] = warp_reduce_sum_32(sum[j]);
        if constexpr (BS > 32) {
            if ((tid & 31) == 0) sbuf[tid >> 5] = sum[j];
            __syncthreads();
            if (tid < 32) {
                sum[j] = (tid < BS/32) ? sbuf[tid] : 0.0f;
                sum[j] = warp_reduce_sum_32(sum[j]);
            }
            __syncthreads();
        }
    }
    if (tid < ncols_dst) dst[tid * M + row] = sum[tid];
}

// V1: Collaborative 1-row/block with uint4 (16B) loads + SINGLE __syncthreads() across all j!
template<int ncols_dst, int NWARPS>
__launch_bounds__(32 * NWARPS)
__global__ void k_coop_u4(const uint4 * __restrict__ x, const float4 * __restrict__ y, float * __restrict__ dst, int K, int M) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int K8 = K / 8;
    int K4 = K / 4;
    const uint4 * xr = x + (int64_t)row * K8;
    float a0[ncols_dst], a1[ncols_dst];
    #pragma unroll
    for (int j = 0; j < ncols_dst; ++j) { a0[j] = 0.0f; a1[j] = 0.0f; }
    for (int c = tid; c < K8; c += 32 * NWARPS) {
        uint4 xv = xr[c];
        #pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            float4 y0 = y[j * K4 + 2 * c + 0];
            float4 y1 = y[j * K4 + 2 * c + 1];
            bf16x8_fma(xv, y0, y1, a0[j], a1[j]);
        }
    }
    __shared__ float sbuf[ncols_dst][NWARPS];
    int wid = tid >> 5;
    int lane = tid & 31;
    #pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        float s = warp_reduce_sum_32(a0[j] + a1[j]);
        if constexpr (NWARPS > 1) {
            if (lane == 0) sbuf[j][wid] = s;
        } else {
            if (lane == 0) dst[j * M + row] = s;
        }
    }
    if constexpr (NWARPS > 1) {
        __syncthreads();
        if (wid == 0 && lane < ncols_dst) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) tot += sbuf[lane][w];
            dst[lane * M + row] = tot;
        }
    }
}

// V2: Collaborative 2-rows/block with uint4 loads + SINGLE __syncthreads() (shares y across 2 rows, 100% contiguous within each row!)
template<int ncols_dst, int NWARPS, int RPW>
__launch_bounds__(32 * NWARPS)
__global__ void k_coop_u4_mr(const uint4 * __restrict__ x, const float4 * __restrict__ y, float * __restrict__ dst, int K, int M) {
    int row0 = blockIdx.x * RPW;
    if (row0 >= M) return;
    int tid = threadIdx.x;
    int K8 = K / 8;
    int K4 = K / 4;
    float a0[RPW][ncols_dst], a1[RPW][ncols_dst];
    #pragma unroll
    for (int r = 0; r < RPW; ++r)
        #pragma unroll
        for (int j = 0; j < ncols_dst; ++j) { a0[r][j] = 0.0f; a1[r][j] = 0.0f; }

    for (int c = tid; c < K8; c += 32 * NWARPS) {
        float4 y0[ncols_dst], y1[ncols_dst];
        #pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            y0[j] = y[j * K4 + 2 * c + 0];
            y1[j] = y[j * K4 + 2 * c + 1];
        }
        uint4 xv[RPW];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) xv[r] = x[(int64_t)(row0 + r) * K8 + c];
        #pragma unroll
        for (int r = 0; r < RPW; ++r)
            #pragma unroll
            for (int j = 0; j < ncols_dst; ++j)
                bf16x8_fma(xv[r], y0[j], y1[j], a0[r][j], a1[r][j]);
    }
    __shared__ float sbuf[RPW][ncols_dst][NWARPS];
    int wid = tid >> 5;
    int lane = tid & 31;
    #pragma unroll
    for (int r = 0; r < RPW; ++r)
        #pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            float s = warp_reduce_sum_32(a0[r][j] + a1[r][j]);
            if constexpr (NWARPS > 1) {
                if (lane == 0) sbuf[r][j][wid] = s;
            } else {
                if (lane == 0) dst[j * M + row0 + r] = s;
            }
        }
    if constexpr (NWARPS > 1) {
        __syncthreads();
        if (wid == 0 && lane < RPW * ncols_dst) {
            int r = lane / ncols_dst;
            int j = lane % ncols_dst;
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) tot += sbuf[r][j][w];
            dst[j * M + row0 + r] = tot;
        }
    }
}

// V3: 1-wave-per-row (ZERO LDS, ZERO barriers) with uint4 + K-stagger per warp (avoid 4KB L0 set aliasing!)
template<int ncols_dst, int NWARPS, int RPW, bool STAGGER>
__launch_bounds__(32 * NWARPS)
__global__ void k_wave_u4(const uint4 * __restrict__ x, const float4 * __restrict__ y, float * __restrict__ dst, int K, int M) {
    int lane = threadIdx.x;
    int wid  = threadIdx.y;
    int row0 = (blockIdx.x * NWARPS + wid) * RPW;
    if (row0 >= M) return;
    int K8 = K / 8;
    int K4 = K / 4;
    int niter = K8 / 32;
    float a0[RPW][ncols_dst], a1[RPW][ncols_dst];
    #pragma unroll
    for (int r = 0; r < RPW; ++r)
        #pragma unroll
        for (int j = 0; j < ncols_dst; ++j) { a0[r][j] = 0.0f; a1[r][j] = 0.0f; }

    for (int it = 0; it < niter; ++it) {
        int sit = STAGGER ? ((it + wid) & (niter - 1)) : it;
        int c = sit * 32 + lane;
        float4 y0[ncols_dst], y1[ncols_dst];
        #pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            y0[j] = y[j * K4 + 2 * c + 0];
            y1[j] = y[j * K4 + 2 * c + 1];
        }
        uint4 xv[RPW];
        #pragma unroll
        for (int r = 0; r < RPW; ++r) xv[r] = x[(int64_t)(row0 + r) * K8 + c];
        #pragma unroll
        for (int r = 0; r < RPW; ++r)
            #pragma unroll
            for (int j = 0; j < ncols_dst; ++j)
                bf16x8_fma(xv[r], y0[j], y1[j], a0[r][j], a1[r][j]);
    }
    #pragma unroll
    for (int r = 0; r < RPW; ++r)
        #pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            float s = warp_reduce_sum_32(a0[r][j] + a1[r][j]);
            if (lane == 0) dst[j * M + row0 + r] = s;
        }
}

// V4: Collaborative 1-row/block with 64-bit uint2 loads (4 BF16s/lane) + 1 barrier
template<int ncols_dst, int NWARPS>
__launch_bounds__(32 * NWARPS)
__global__ void k_coop_u2(const uint2 * __restrict__ x, const float4 * __restrict__ y, float * __restrict__ dst, int K, int M) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int K4 = K / 4;
    const uint2 * xr = x + (int64_t)row * K4;
    float a0[ncols_dst], a1[ncols_dst];
    #pragma unroll
    for (int j = 0; j < ncols_dst; ++j) { a0[j] = 0.0f; a1[j] = 0.0f; }
    for (int c = tid; c < K4; c += 32 * NWARPS) {
        uint2 xv = xr[c];
        #pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            float4 y0 = y[j * K4 + c];
            a0[j] = fmaf(__uint_as_float(xv.x << 16),         y0.x, a0[j]);
            a1[j] = fmaf(__uint_as_float(xv.x & 0xffff0000u), y0.y, a1[j]);
            a0[j] = fmaf(__uint_as_float(xv.y << 16),         y0.z, a0[j]);
            a1[j] = fmaf(__uint_as_float(xv.y & 0xffff0000u), y0.w, a1[j]);
        }
    }
    __shared__ float sbuf[ncols_dst][NWARPS];
    int wid = tid >> 5;
    int lane = tid & 31;
    #pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        float s = warp_reduce_sum_32(a0[j] + a1[j]);
        if (lane == 0) sbuf[j][wid] = s;
    }
    __syncthreads();
    if (wid == 0 && lane < ncols_dst) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) tot += sbuf[lane][w];
        dst[lane * M + row] = tot;
    }
}

template<typename F>
float bench(const char * name, int K, int M, int B, F fn) {
    // flush L2 with a 128MB touch? We have 50MB tensor + multiple slots, run 200 iters on rotating weight ptr?
    // Even better: allocate 128MB weight buffer so every iter misses Infinity Cache (96MB)!
    hipEvent_t s, e;
    hipEventCreate(&s); hipEventCreate(&e);
    for (int i = 0; i < 10; ++i) fn(i);
    hipDeviceSynchronize();
    hipEventRecord(s);
    const int ITERS = 100;
    for (int i = 0; i < ITERS; ++i) fn(i);
    hipEventRecord(e);
    hipEventSynchronize(e);
    float ms = 0;
    hipEventElapsedTime(&ms, s, e);
    float us = ms * 1000.0f / ITERS;
    double bytes = (double)K * M * 2.0;
    double gbps = bytes / (us * 1e3);
    printf("  %-26s : %7.2f us  (%6.1f GB/s)\n", name, us, gbps);
    hipEventDestroy(s); hipEventDestroy(e);
    return us;
}

int main() {
    // Pick GPU with most free memory
    int best_dev = 0; size_t best_free = 0;
    int ndev = 0; hipGetDeviceCount(&ndev);
    for (int d = 0; d < ndev; ++d) {
        hipSetDevice(d);
        size_t fr = 0, tot = 0; hipMemGetInfo(&fr, &tot);
        printf("GPU%d free=%.1f MiB / %.1f MiB\n", d, fr/1048576.0, tot/1048576.0);
        if (fr > best_free) { best_free = fr; best_dev = d; }
    }
    hipSetDevice(best_dev);
    // Allocate 256MB ring buffer to bypass 96MB Infinity Cache (true GDDR6 DRAM BW!)
    size_t pool_bytes = 256ULL * 1024 * 1024;
    if (best_free < 350ULL * 1024 * 1024) pool_bytes = 128ULL * 1024 * 1024;
    char * d_x = nullptr; float * d_y = nullptr; float * d_dst = nullptr;
    hipMalloc(&d_x, pool_bytes);
    hipMalloc(&d_y, 8192 * 4 * sizeof(float));
    hipMalloc(&d_dst, 16384 * 4 * sizeof(float));
    hipMemset(d_x, 0x3c, pool_bytes);
    hipMemset(d_y, 0x3c, 8192 * 4 * sizeof(float));

    struct Shape { const char * label; int K; int M; };
    Shape shapes[] = {
        {"DeltaNet QKVZ (2048x12288)", 2048, 12288},
        {"HC up         (256x8192)  ", 256,  8192},
        {"Attn/DN out   (4096x2048) ", 4096, 2048},
        {"QSA Q+gate    (2048x8192) ", 2048, 8192},
        {"Shared/proj   (2048x512)  ", 2048, 512},
        {"Shared down   (512x2048)  ", 512,  2048},
    };
    for (auto & sh : shapes) {
        int K = sh.K, M = sh.M;
        size_t mat_bytes = (size_t)K * M * 2;
        int nslots = std::max(1, (int)(pool_bytes / mat_bytes));
        printf("\n=== %s  [b=2, %.2f MB, %d ring slots] ===\n", sh.label, mat_bytes/1048576.0, nslots);
        auto xp = [&](int it) { return d_x + (size_t)(it % nslots) * mat_bytes; };

        if (K >= 512) {
            bench("orig_bs256 (32b,4bar)", K, M, 2, [&](int i){ k_orig<2,256><<<M,256>>>((uint32_t*)xp(i), (float2*)d_y, d_dst, K, M); });
        } else {
            bench("orig_bs128 (32b,4bar)", K, M, 2, [&](int i){ k_orig<2,128><<<M,128>>>((uint32_t*)xp(i), (float2*)d_y, d_dst, K, M); });
        }
        if (K >= 2048) {
            bench("coop_u4_nw8 (1bar)",    K, M, 2, [&](int i){ k_coop_u4<2,8><<<M,256>>>((uint4*)xp(i), (float4*)d_y, d_dst, K, M); });
            bench("coop_u4_nw8_mr2",       K, M, 2, [&](int i){ k_coop_u4_mr<2,8,2><<<M/2,256>>>((uint4*)xp(i), (float4*)d_y, d_dst, K, M); });
            bench("coop_u4_nw4 (1bar)",    K, M, 2, [&](int i){ k_coop_u4<2,4><<<M,128>>>((uint4*)xp(i), (float4*)d_y, d_dst, K, M); });
            bench("coop_u4_nw4_mr2",       K, M, 2, [&](int i){ k_coop_u4_mr<2,4,2><<<M/2,128>>>((uint4*)xp(i), (float4*)d_y, d_dst, K, M); });
            bench("coop_u2_nw8 (1bar)",    K, M, 2, [&](int i){ k_coop_u2<2,8><<<M,256>>>((uint2*)xp(i), (float4*)d_y, d_dst, K, M); });
        }
        bench("coop_u4_nw2_mr2",           K, M, 2, [&](int i){ k_coop_u4_mr<2,2,2><<<M/2,64>>>((uint4*)xp(i), (float4*)d_y, d_dst, K, M); });
        bench("wave_u4_nw4_rpw1_nostag",   K, M, 2, [&](int i){ k_wave_u4<2,4,1,false><<<M/4,dim3(32,4)>>>((uint4*)xp(i), (float4*)d_y, d_dst, K, M); });
        bench("wave_u4_nw4_rpw1_stagger",  K, M, 2, [&](int i){ k_wave_u4<2,4,1,true><<<M/4,dim3(32,4)>>>((uint4*)xp(i), (float4*)d_y, d_dst, K, M); });
        bench("wave_u4_nw4_rpw2_stagger",  K, M, 2, [&](int i){ k_wave_u4<2,4,2,true><<<M/8,dim3(32,4)>>>((uint4*)xp(i), (float4*)d_y, d_dst, K, M); });
        bench("wave_u4_nw4_rpw4_nostag",   K, M, 2, [&](int i){ k_wave_u4<2,4,4,false><<<M/16,dim3(32,4)>>>((uint4*)xp(i), (float4*)d_y, d_dst, K, M); });
        bench("wave_u4_nw8_rpw1_stagger",  K, M, 2, [&](int i){ k_wave_u4<2,8,1,true><<<M/8,dim3(32,8)>>>((uint4*)xp(i), (float4*)d_y, d_dst, K, M); });
    }
    hipFree(d_x); hipFree(d_y); hipFree(d_dst);
    return 0;
}
