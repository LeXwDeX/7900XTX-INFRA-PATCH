#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>

static void fill_rand(ggml_tensor * t) {
    size_t nb = ggml_nbytes(t);
    std::vector<uint8_t> buf(nb);
    if (t->type == GGML_TYPE_F32) {
        float * p = (float *)buf.data();
        size_t n = nb / 4;
        for (size_t i = 0; i < n; ++i) p[i] = ((int)(i * 1103515245u + 12345u) % 2000 - 1000) * 0.001f;
    } else if (t->type == GGML_TYPE_I32) {
        int32_t * p = (int32_t *)buf.data();
        size_t n = nb / 4;
        for (size_t i = 0; i < n; ++i) p[i] = (i * 17) % 32;
    } else if (t->type == GGML_TYPE_BF16) {
        std::vector<float> tmp(ggml_nelements(t));
        for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = ((int)(i * 2654435761u) % 2000 - 1000) * 0.0005f;
        ggml_fp32_to_bf16_row(tmp.data(), (ggml_bf16_t *)buf.data(), tmp.size());
    } else if (t->type == GGML_TYPE_Q8_0) {
        std::vector<float> tmp(ggml_nelements(t));
        for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = ((int)(i * 2654435761u) % 2000 - 1000) * 0.0005f;
        ggml_quantize_chunk(GGML_TYPE_Q8_0, tmp.data(), buf.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
    }
    ggml_backend_tensor_set(t, buf.data(), 0, nb);
}

static double bench_matmul(ggml_backend_t backend, int64_t K, int64_t N, int64_t B, ggml_type wtype, int n_copies, int n_iters) {
    ggml_init_params wparams = { ggml_tensor_overhead() * (size_t)(n_copies + 4), nullptr, true };
    ggml_context * wctx = ggml_init(wparams);
    std::vector<ggml_tensor *> ws(n_copies);
    for (int c = 0; c < n_copies; ++c) ws[c] = ggml_new_tensor_2d(wctx, wtype, K, N);
    ggml_tensor * x = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, K, B);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    for (int c = 0; c < n_copies; ++c) fill_rand(ws[c]);
    fill_rand(x);

    ggml_init_params gparams = { ggml_tensor_overhead() * (size_t)(n_copies * 4 + 32) + ggml_graph_overhead_custom(n_copies * 4 + 32, false), nullptr, true };
    ggml_context * gctx = ggml_init(gparams);
    ggml_cgraph * gf = ggml_new_graph_custom(gctx, n_copies * 4 + 32, false);
    for (int c = 0; c < n_copies; ++c) {
        ggml_tensor * y = ggml_mul_mat(gctx, ws[c], x);
        ggml_build_forward_expand(gf, y);
    }
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_alloc_graph(allocr, gf);

    for (int i = 0; i < 8; ++i) ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_iters; ++i) ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);
    auto t1 = std::chrono::steady_clock::now();
    double us = std::chrono::duration<double, std::micro>(t1 - t0).count();

    ggml_gallocr_free(allocr);
    ggml_free(gctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return us / (double)(n_iters * n_copies);
}

static double bench_moe_shexp(ggml_backend_t backend, int64_t B, ggml_type shexp_type, int n_layers, int n_iters) {
    ggml_init_params wparams = { ggml_tensor_overhead() * (size_t)(n_layers * 8 + 16), nullptr, true };
    ggml_context * wctx = ggml_init(wparams);
    const int64_t n_exp = 32;
    std::vector<ggml_tensor *> up_e(n_layers), gate_e(n_layers), up_s(n_layers), gate_s(n_layers);
    for (int l = 0; l < n_layers; ++l) {
        up_e[l]   = ggml_new_tensor_3d(wctx, GGML_TYPE_Q8_0, 2048, 512, n_exp);
        gate_e[l] = ggml_new_tensor_3d(wctx, GGML_TYPE_Q8_0, 2048, 512, n_exp);
        up_s[l]   = ggml_new_tensor_2d(wctx, shexp_type,     2048, 512);
        gate_s[l] = ggml_new_tensor_2d(wctx, shexp_type,     2048, 512);
    }
    ggml_tensor * cur = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, 2048, B);
    ggml_tensor * ids = ggml_new_tensor_2d(wctx, GGML_TYPE_I32, 8, B);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, backend);
    for (int l = 0; l < n_layers; ++l) {
        fill_rand(up_e[l]); fill_rand(gate_e[l]);
        fill_rand(up_s[l]); fill_rand(gate_s[l]);
    }
    fill_rand(cur);
    std::vector<int32_t> idv(8 * B);
    for (int b = 0; b < B; ++b) for (int e = 0; e < 8; ++e) idv[b * 8 + e] = (b * 11 + e * 3) % n_exp;
    ggml_backend_tensor_set(ids, idv.data(), 0, idv.size() * 4);

    ggml_init_params gparams = { ggml_tensor_overhead() * (size_t)(n_layers * 16 + 64) + ggml_graph_overhead_custom(n_layers * 16 + 64, false), nullptr, true };
    ggml_context * gctx = ggml_init(gparams);
    ggml_cgraph * gf = ggml_new_graph_custom(gctx, n_layers * 16 + 64, false);
    for (int l = 0; l < n_layers; ++l) {
        ggml_tensor * cur3 = ggml_reshape_3d(gctx, cur, 2048, 1, B);
        ggml_tensor * r_up   = ggml_mul_mat_id(gctx, up_e[l], cur3, ids);
        ggml_tensor * r_gate = ggml_mul_mat_id(gctx, gate_e[l], cur3, ids);
        ggml_tensor * r_glu  = ggml_swiglu_split(gctx, r_gate, r_up);
        ggml_tensor * s_up   = ggml_mul_mat(gctx, up_s[l], cur);
        ggml_tensor * s_gate = ggml_mul_mat(gctx, gate_s[l], cur);
        ggml_tensor * s_glu  = ggml_swiglu_split(gctx, s_gate, s_up);
        ggml_build_forward_expand(gf, r_glu);
        ggml_build_forward_expand(gf, s_glu);
    }
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_alloc_graph(allocr, gf);

    for (int i = 0; i < 8; ++i) ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_iters; ++i) ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);
    auto t1 = std::chrono::steady_clock::now();
    double us = std::chrono::duration<double, std::micro>(t1 - t0).count();

    ggml_gallocr_free(allocr);
    ggml_free(gctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return us / (double)(n_iters * n_layers);
}

int main(int argc, char ** argv) {
    int dev = (argc > 1) ? atoi(argv[1]) : 0;
    ggml_backend_t backend = ggml_backend_cuda_init(dev);
    if (!backend) { fprintf(stderr, "Failed to init ROCm%d\n", dev); return 1; }

    struct Shape { const char * name; int64_t K; int64_t N; int cnt; int copies; };
    Shape shapes[] = {
        { "attn_qkv_gate",  2048, 12288, 30, 8  },
        { "ssm_out+a_out",  4096,  2048, 40, 16 },
        { "attn_q",         2048,  8192, 10, 10 },
        { "ffn_down_shexp",  512,  2048, 40, 80 },
        { "attn_k_or_v",    2048,   512, 20, 80 },
        { "hc_up_unfused",   256,  8192, 80, 48 },
    };

    printf("=== COLD-L3 MATMUL MICROBENCHMARK ON ROCm%d (libggml-hip.so) ===\n", dev);
    printf("%-16s | %-10s | %3s | %9s | %9s | %7s | %8s | %8s\n",
           "Tensor", "Shape", "B", "BF16 (us)", "Q8_0 (us)", "Speedup", "Delta/op", "Step d_ms");
    printf("-------------------------------------------------------------------------------------------\n");
    int batches[] = { 1, 2, 4, 1024 };
    for (auto & s : shapes) {
        for (int B : batches) {
            int iters = (B >= 1024) ? 5 : 40;
            int copies = (B >= 1024) ? 4 : s.copies;
            double us_bf16 = bench_matmul(backend, s.K, s.N, B, GGML_TYPE_BF16, copies, iters);
            double us_q8   = bench_matmul(backend, s.K, s.N, B, GGML_TYPE_Q8_0, copies, iters);
            double sp = us_bf16 / us_q8;
            double d_us = us_bf16 - us_q8;
            printf("%-16s | %4ldx%-5ld | %3d | %9.2f | %9.2f | %6.2fx | %+7.2fus | %+7.3fms\n",
                   s.name, (long)s.K, (long)s.N, B, us_bf16, us_q8, sp, d_us, d_us * s.cnt / 1000.0);
            fflush(stdout);
        }
    }

    printf("\n=== ROUTED(Q8_0) + SHARED EXPERT FUSION MICROBENCHMARK (40 layers) ===\n");
    for (int B : std::vector<int>{1, 2, 4}) {
        double us_bf16 = bench_moe_shexp(backend, B, GGML_TYPE_BF16, 4, 40);
        double us_q8   = bench_moe_shexp(backend, B, GGML_TYPE_Q8_0, 4, 40);
        double d_us = us_bf16 - us_q8;
        printf("MoE+shexp B=%d | shexp=BF16(fused mmvf): %7.2f us | shexp=Q8_0(6-op fused moe): %7.2f us | speedup %.2fx | 40-layer delta %+.3f ms\n",
               B, us_bf16, us_q8, us_bf16 / us_q8, d_us * 40.0 / 1000.0);
        fflush(stdout);
    }

    ggml_backend_free(backend);
    return 0;
}
