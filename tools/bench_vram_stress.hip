// Standalone ROCm/HIP Full-VRAM GDDR6 Bandwidth & Bit-Exact Integrity Stress Tool.
//
// Designed to qualify AMD RX 7900 XTX (gfx1100) OD_MCLK / OD_SCLK / VDDGFX tuning
// before production LLM deployment (e.g. verifying 1350 MHz GDDR6 with 0 bit errors
// across 20 GiB x 12 verify passes = 240 GiB read per GPU).
//
// Build:
//   hipcc -O3 --offload-arch=gfx1100 tools/bench_vram_stress.hip -o bench_vram_stress
// Run (stop LLM servers first so full VRAM is free):
//   ./bench_vram_stress [gib_per_gpu=20] [passes_per_seed=3]

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define HIP_CHECK(expr)                                                                 \
    do {                                                                                \
        hipError_t _err = (expr);                                                       \
        if (_err != hipSuccess) {                                                       \
            fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int)_err,                  \
                    hipGetErrorString(_err), __FILE__, __LINE__);                       \
            return 1;                                                                   \
        }                                                                               \
    } while (0)

__global__ void fill_pattern(uint4 * dst, size_t n_vec, uint32_t seed) {
    size_t idx    = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_vec; i += stride) {
        uint32_t x = (uint32_t)(i * 2654435761u) ^ seed;
        dst[i] = make_uint4(x, ~x, x ^ 0x55AA55AAu, (x << 13) ^ (x >> 7));
    }
}

__global__ void verify_pattern(const uint4 * src, size_t n_vec, uint32_t seed, unsigned long long * err_cnt) {
    size_t idx    = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long local_err = 0;
    for (size_t i = idx; i < n_vec; i += stride) {
        uint4 v = src[i];
        uint32_t x = (uint32_t)(i * 2654435761u) ^ seed;
        if (v.x != x || v.y != ~x || v.z != (x ^ 0x55AA55AAu) || v.w != ((x << 13) ^ (x >> 7))) {
            ++local_err;
        }
    }
    if (local_err) {
        atomicAdd(err_cnt, local_err);
    }
}

int main(int argc, char ** argv) {
    const size_t gib_per_gpu     = (argc > 1) ? (size_t)strtoull(argv[1], nullptr, 10) : 20ull;
    const int    passes_per_seed = (argc > 2) ? atoi(argv[2]) : 3;
    if (gib_per_gpu == 0 || passes_per_seed <= 0) {
        fprintf(stderr, "Usage: %s [gib_per_gpu=20] [passes_per_seed=3]\n", argv[0]);
        return 1;
    }

    int n_dev = 0;
    HIP_CHECK(hipGetDeviceCount(&n_dev));
    if (n_dev <= 0) {
        fprintf(stderr, "No ROCm/HIP devices found.\n");
        return 1;
    }

    const size_t BYTES  = gib_per_gpu * 1024ull * 1024ull * 1024ull;
    const size_t NVEC   = BYTES / sizeof(uint4);
    const int    BLOCKS = 768;
    const int    THREADS = 256;
    const uint32_t seeds[4] = { 0x12345678u, 0xA5A5A5A5u, 0xDEADBEEFu, 0x0F0F0F0Fu };
    const int    total_reads = 4 * passes_per_seed;

    int exit_code = 0;
    for (int dev = 0; dev < n_dev; ++dev) {
        HIP_CHECK(hipSetDevice(dev));
        hipDeviceProp_t prop{};
        HIP_CHECK(hipGetDeviceProperties(&prop, dev));

        uint4 * buf = nullptr;
        unsigned long long * d_err = nullptr;
        HIP_CHECK(hipMalloc(&buf, BYTES));
        HIP_CHECK(hipMalloc(&d_err, sizeof(unsigned long long)));

        unsigned long long zero = 0;
        HIP_CHECK(hipMemcpy(d_err, &zero, sizeof(zero), hipMemcpyHostToDevice));

        hipEvent_t t0{}, t1{};
        HIP_CHECK(hipEventCreate(&t0));
        HIP_CHECK(hipEventCreate(&t1));

        double total_read_ms = 0.0;
        for (int s = 0; s < 4; ++s) {
            fill_pattern<<<BLOCKS, THREADS>>>(buf, NVEC, seeds[s]);
            HIP_CHECK(hipGetLastError());
            HIP_CHECK(hipDeviceSynchronize());

            HIP_CHECK(hipEventRecord(t0));
            for (int r = 0; r < passes_per_seed; ++r) {
                verify_pattern<<<BLOCKS, THREADS>>>(buf, NVEC, seeds[s], d_err);
            }
            HIP_CHECK(hipGetLastError());
            HIP_CHECK(hipEventRecord(t1));
            HIP_CHECK(hipEventSynchronize(t1));

            float ms = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));
            total_read_ms += ms;
        }

        unsigned long long errs = 999;
        HIP_CHECK(hipMemcpy(&errs, d_err, sizeof(errs), hipMemcpyDeviceToHost));

        const double total_gib = (double)total_reads * (double)gib_per_gpu;
        const double gbs = ((double)total_reads * (double)BYTES / 1e9) / (total_read_ms / 1e3);
        printf("MEMTEST GPU%d (%s, %zu GiB x %d reads = %.0f GiB): %7.2f GB/s | bit_errors=%llu %s\n",
               dev, prop.name, gib_per_gpu, total_reads, total_gib, gbs, errs, errs == 0 ? "PASS" : "FAIL");

        HIP_CHECK(hipEventDestroy(t0));
        HIP_CHECK(hipEventDestroy(t1));
        HIP_CHECK(hipFree(buf));
        HIP_CHECK(hipFree(d_err));

        if (errs != 0) {
            exit_code = 2;
        }
    }
    return exit_code;
}
