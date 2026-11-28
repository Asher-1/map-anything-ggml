// Microbench: patch 0011 im2col F16-src CUDA kernel — BIT-EXACTNESS vs
// the legacy cast(F16->F32)+im2col path + steady-state speed.
//
// Layout contract (iron rule #4, written BEFORE any numeric comparison):
//   ggml im2col 2D: src1 {IW, IH, IC, N} ne0 fastest <=> numpy (N, IC,
//   IH, IW); kernel (weight) {KW, KH, IC, OC}; dst {IC*KH*KW, OW, OH, N}
//   <=> numpy (N, OH, OW, IC*KH*KW), the kh/kw/ic index i = ic*KH*KW +
//   kh*KW + kw fastest. Both comparison paths read the SAME dst layout,
//   and the anchor is the legacy f32-src path itself (value identity,
//   not a self-consistent re-read — pitfall #12).
//
// Identity claim: f16 src -> f16 dst is a pure half gather; the legacy
// path casts f16->f32 (lossless) then gathers with float->half store
// (lossless round trip) => outputs must be BIT-IDENTICAL. f16 src ->
// f32 dst must equal cast(f16src) gathered to f32, also bit-identical.
//
// Build:
//   /usr/local/cuda/bin/nvcc -O3 -arch=sm_89 -std=c++17 \
//     -I../third_party/ggml/include -I../third_party/ggml/src \
//     im2col_f16_bench.cu -o /tmp/im2col_f16_bench \
//     -L../build-cuda/lib -lggml -lggml-base -lggml-cuda -lcublas \
//     -Xlinker -rpath -Xlinker $PWD/../build-cuda/lib
#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA %s @%d: %s\n", #x, __LINE__, \
            cudaGetErrorString(e)); exit(1); } } while (0)

struct Case {
    const char* name;
    int64_t IW, IH, IC, N;   // src1 (padded activation)
    int KW, KH, OC;          // kernel
};

int main() {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) { fprintf(stderr, "cuda backend init failed\n"); return 1; }

    // pi4 phead-representative: rep-padded 3x3 (s1 p0) at the two finest
    // pyramid levels + a 1x1, plus a strided/padded generic case.
    const Case cases[] = {
        {"3x3 {514,514,32,1} OC=32",  514, 514, 32, 1, 3, 3, 32},
        {"3x3 {258,258,64,1} OC=64",  258, 258, 64, 1, 3, 3, 64},
        {"3x3 {130,130,128,1} OC=512",130, 130, 128, 1, 3, 3, 512},
        {"1x1 {512,512,32,1} OC=3",   512, 512, 32, 1, 1, 1, 3},
        {"3x3 s2 p1 {64,64,8,2}",     64,  64,  8, 2, 3, 3, 16},
    };

    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    int nfail = 0;

    for (const Case& c : cases) {
        const int s = c.KW == 3 && c.IW == 64 ? 2 : 1;
        const int p = s == 2 ? 1 : 0;
        const int64_t OW = (c.IW + 2*p - c.KW)/s + 1;
        const int64_t OH = (c.IH + 2*p - c.KH)/s + 1;
        const int64_t nsrc = c.IW*c.IH*c.IC*c.N;
        const int64_t ndst = (int64_t)c.IC*c.KH*c.KW*OW*OH*c.N;
        std::vector<float> hx(nsrc);
        std::vector<__half> hhalf(nsrc);
        for (int64_t i = 0; i < nsrc; i++) {
            hx[i] = nd(rng);
            hhalf[i] = __float2half(hx[i]);
        }

        ggml_init_params ip = { /*mem_size*/ 1024*1024*1024,
                                /*mem_buffer*/ nullptr, /*no_alloc*/ true };
        ggml_context* ctx = ggml_init(ip);
        ggml_tensor* x16 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.IW, c.IH, c.IC, c.N);
        ggml_tensor* kw  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.KW, c.KH, c.IC, c.OC);
        ggml_set_input(x16); ggml_set_input(kw);
        // test: f16 src direct; ref: legacy cast-to-f32 then im2col
        ggml_tensor* t16 = ggml_im2col(ctx, kw, x16, s, s, p, p, 1, 1, true, GGML_TYPE_F16);
        ggml_tensor* xc  = ggml_cast(ctx, x16, GGML_TYPE_F32);
        ggml_tensor* r16 = ggml_im2col(ctx, kw, xc, s, s, p, p, 1, 1, true, GGML_TYPE_F16);
        // f32-dst variants
        ggml_tensor* t32 = ggml_im2col(ctx, kw, x16, s, s, p, p, 1, 1, true, GGML_TYPE_F32);
        ggml_tensor* r32 = ggml_im2col(ctx, kw, xc, s, s, p, p, 1, 1, true, GGML_TYPE_F32);
        ggml_set_output(t16); ggml_set_output(r16);
        ggml_set_output(t32); ggml_set_output(r32);

        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, t16);
        ggml_build_forward_expand(gf, r16);
        ggml_build_forward_expand(gf, t32);
        ggml_build_forward_expand(gf, r32);
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        if (!ggml_gallocr_alloc_graph(ga, gf)) { fprintf(stderr, "alloc failed\n"); return 1; }
        ggml_backend_tensor_set(x16, hhalf.data(), 0, nsrc*2);
        // kw values are irrelevant to im2col — only shapes matter
        std::vector<__half> kwh((size_t)c.KW*c.KH*c.IC*c.OC, __float2half(0.5f));
        ggml_backend_tensor_set(kw, kwh.data(), 0, kwh.size()*2);
        if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "compute failed\n"); return 1;
        }
        std::vector<__half> ht16(ndst), hr16(ndst);
        std::vector<float> ht32(ndst), hr32(ndst);
        ggml_backend_tensor_get(t16, ht16.data(), 0, ndst*2);
        ggml_backend_tensor_get(r16, hr16.data(), 0, ndst*2);
        ggml_backend_tensor_get(t32, ht32.data(), 0, ndst*4);
        ggml_backend_tensor_get(r32, hr32.data(), 0, ndst*4);
        const bool ok16 = memcmp(ht16.data(), hr16.data(), ndst*2) == 0;
        const bool ok32 = memcmp(ht32.data(), hr32.data(), ndst*4) == 0;
        if (!ok16 || !ok32) nfail++;
        printf("%-32s f16dst %s  f32dst %s\n", c.name,
               ok16 ? "BIT-EXACT" : "DIFF", ok32 ? "BIT-EXACT" : "DIFF");

        // steady-state speed: f16-src vs legacy cast+f32-src, f16 dst
        for (int pass = 0; pass < 2; pass++) {
            ggml_context* c2 = ggml_init(ip);
            ggml_tensor* xi = pass
                ? ggml_new_tensor_4d(c2, GGML_TYPE_F32, c.IW, c.IH, c.IC, c.N)
                : ggml_new_tensor_4d(c2, GGML_TYPE_F16, c.IW, c.IH, c.IC, c.N);
            ggml_tensor* k2 = ggml_new_tensor_4d(c2, GGML_TYPE_F16, c.KW, c.KH, c.IC, c.OC);
            ggml_set_input(xi); ggml_set_input(k2);
            ggml_tensor* o = ggml_im2col(c2, k2, xi, s, s, p, p, 1, 1, true, GGML_TYPE_F16);
            ggml_set_output(o);
            ggml_cgraph* g2 = ggml_new_graph(c2);
            ggml_build_forward_expand(g2, o);
            ggml_gallocr_t ga2 = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
            ggml_gallocr_alloc_graph(ga2, g2);
            ggml_backend_tensor_set(xi, pass ? (const void*)hx.data() : (const void*)hhalf.data(),
                                    0, nsrc*(pass?4:2));
            ggml_backend_tensor_set(k2, kwh.data(), 0, kwh.size()*2);
            for (int i = 0; i < 10; i++) ggml_backend_graph_compute(be, g2);
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            CK(cudaEventRecord(e0));
            for (int i = 0; i < 100; i++) ggml_backend_graph_compute(be, g2);
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
            printf("  speed %s: %.3f us/iter\n", pass ? "f32src" : "f16src", ms*1000.0f/100);
            CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
            ggml_gallocr_free(ga2); ggml_free(c2);
        }
        ggml_gallocr_free(ga); ggml_free(ctx);
    }
    // BENCH_CONV=1: time the FULL im2col-f16 + cuBLAS mul_mat conv (the
    // current phead path, lev10 i2c16) per shape — the ceiling a fused
    // implicit-gemm 3x3 conv (lev12 candidate C) must beat. f16 src,
    // f16 im2col dst, f16 weight, f32 GEMM out (ggml_mul_mat always f32).
    if (getenv("BENCH_CONV")) {
        printf("\n=== full im2col-f16 + cuBLAS conv (current phead path) ===\n");
        ggml_init_params ip = { /*mem_size*/ 1024*1024*1024,
                                /*mem_buffer*/ nullptr, /*no_alloc*/ true };
        for (const Case& c : cases) {
            const int s = c.KW == 3 && c.IW == 64 ? 2 : 1;
            const int p = s == 2 ? 1 : 0;
            const int64_t OW = (c.IW + 2*p - c.KW)/s + 1;
            const int64_t OH = (c.IH + 2*p - c.KH)/s + 1;
            const int64_t nsrc = c.IW*c.IH*c.IC*c.N;
            std::vector<__half> hhalf(nsrc);
            std::mt19937 rng2(99);
            std::normal_distribution<float> nd2(0.0f, 3.0f);
            for (auto& v : hhalf) v = __float2half(nd2(rng2));
            std::vector<__half> kwh((size_t)c.KW*c.KH*c.IC*c.OC);
            for (auto& v : kwh) v = __float2half(nd2(rng2) * 0.1f);
            ggml_context* c2 = ggml_init(ip);
            ggml_tensor* xi = ggml_new_tensor_4d(c2, GGML_TYPE_F16, c.IW, c.IH, c.IC, c.N);
            ggml_tensor* k2 = ggml_new_tensor_4d(c2, GGML_TYPE_F16, c.KW, c.KH, c.IC, c.OC);
            ggml_set_input(xi); ggml_set_input(k2);
            ggml_tensor* im = ggml_im2col(c2, k2, xi, s, s, p, p, 1, 1, true, GGML_TYPE_F16);
            ggml_tensor* mm = ggml_mul_mat(c2,
                ggml_reshape_2d(c2, k2, (int64_t)c.KW*c.KH*c.IC, c.OC),
                ggml_reshape_2d(c2, im, im->ne[0], im->ne[3]*im->ne[2]*im->ne[1]));
            ggml_set_output(mm);
            ggml_cgraph* g2 = ggml_new_graph(c2);
            ggml_build_forward_expand(g2, mm);
            ggml_gallocr_t ga2 = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
            ggml_gallocr_alloc_graph(ga2, g2);
            ggml_backend_tensor_set(xi, hhalf.data(), 0, nsrc*2);
            ggml_backend_tensor_set(k2, kwh.data(), 0, kwh.size()*2);
            for (int i = 0; i < 10; i++) ggml_backend_graph_compute(be, g2);
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            CK(cudaEventRecord(e0));
            for (int i = 0; i < 100; i++) ggml_backend_graph_compute(be, g2);
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
            const double imbytes = (double)c.IC*c.KH*c.KW*OW*OH*c.N*2;
            printf("  %-32s conv %.3f us/iter  (im2col-16 %.1f MB, %.2f ms @1TB/s)\n",
                   c.name, ms*1000.0f/100, imbytes/1e6, imbytes/1e12*1e3);
            CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
            ggml_gallocr_free(ga2); ggml_free(c2);
        }
    }
    ggml_backend_free(be);
    printf(nfail ? "RESULT: FAIL (%d cases)\n" : "RESULT: ALL BIT-EXACT\n", nfail);
    return nfail ? 1 : 0;
}