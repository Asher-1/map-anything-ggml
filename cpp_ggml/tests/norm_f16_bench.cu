// Microbench: patch 0005 f16 norm/group_norm CUDA kernels — numeric
// correctness vs an f32 reference + steady-state speed vs the f32 path.
//
// Layout contract (iron rule #4, written BEFORE any numeric comparison):
//   ggml x {ncols, nrows, nch, ns} ne0 fastest <=> numpy (ns, nch, nrows,
//   ncols) row-major. norm reduces ne0 (last numpy axis). group_norm
//   reduces ne0*ne1*(ne2/groups) contiguous elements per group, groups
//   split ne2 (channels); flat element order is identical on both sides.
//
// Reference semantics: the f16 kernel reads HALF-rounded inputs, so the
// reference is norm_f32(round_f16(x)) with the output rounded to half and
// back. Any kernel bug (wrong stride units, missing cast, bad reduction)
// shows up far above the 1-2 ulp half-rounding tolerance. GN's 3-pass
// structure rounds centered values to half between passes -> allow 3 ulp.
//
// Build:
//   /usr/local/cuda/bin/nvcc -O3 -arch=sm_89 -std=c++17 \
//     -I../third_party/ggml/include -I../third_party/ggml/src \
//     norm_f16_bench.cu -o /tmp/norm_f16_bench \
//     -L../build-cuda/lib -lggml -lggml-base -lggml-cuda -lcublas \
//     -Xlinker -rpath -Xlinker $PWD/../build-cuda/lib
#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA %s @%d: %s\n", #x, __LINE__, \
            cudaGetErrorString(e)); exit(1); } } while (0)

static float ulp_half(float v) {
    // spacing of the half grid at |v| (subnormal floor 2^-24)
    if (v == 0.0f) return 6e-8f;
    int e; std::frexp(std::fabs(v), &e);
    return std::ldexp(1.0f, e - 1 - 10);
}

struct Case {
    const char* name;
    bool is_gn;
    int64_t ne[4];
    int groups;
};

int main() {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) { fprintf(stderr, "cuda backend init failed\n"); return 1; }

    // pi4-representative shapes: C=1024 LN (both kernel branches),
    // phead GN groups=1 (huge group) and groups=C/32 (32-ch slices),
    // plus a small-ncols warp-path norm.
    const Case cases[] = {
        {"norm C=1024 tokens (1024-thread)", false, {1024, 1369, 1, 2}, 0},
        {"norm C=768 warp-path",             false, {768, 1369, 1, 2}, 0},
        {"norm C=64 warp-path",              false, {64, 4096, 1, 2}, 0},
        {"gn groups=1 {32,32,128,2}",        true,  {32, 32, 128, 2}, 1},
        {"gn groups=4 {32,32,128,2}",        true,  {32, 32, 128, 2}, 4},
        {"gn groups=1 {512,512,32,1}",       true,  {512, 512, 32, 1}, 1},
        {"gn groups=32 {16,16,1024,2}",      true,  {16, 16, 1024, 2}, 32},
        // lev10: exact pi4 phead GN shapes (points+conf share the two
        // finest levels): groups=1 single-block giants + Cc/32 slices.
        {"gn groups=1 {256,256,64,1}",       true,  {256, 256, 64, 1}, 1},
        {"gn groups=2 {512,512,32,1}",       true,  {512, 512, 32, 1}, 2},
        {"gn groups=4 {256,256,64,1}",       true,  {256, 256, 64, 1}, 4},
        {"gn groups=1 {128,128,128,1}",      true,  {128, 128, 128, 1}, 1},
    };

    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int nfail = 0;

    for (const Case& c : cases) {
        const int64_t n = c.ne[0] * c.ne[1] * c.ne[2] * c.ne[3];
        std::vector<float> hx(n), hround(n);
        std::vector<__half> hhalf(n);
        for (int64_t i = 0; i < n; i++) {
            hx[i] = nd(rng) * 3.0f + 0.5f;   // spread + offset: nonzero mean
            hhalf[i] = __float2half(hx[i]);
            hround[i] = __half2float(hhalf[i]);
        }

        ggml_init_params ip = { /*mem_size*/ 256 * 1024 * 1024,
                                /*mem_buffer*/ nullptr, /*no_alloc*/ true };
        ggml_context* ctx = ggml_init(ip);
        ggml_tensor* x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,
                                            c.ne[0], c.ne[1], c.ne[2], c.ne[3]);
        ggml_tensor* xr = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,
                                             c.ne[0], c.ne[1], c.ne[2], c.ne[3]);
        ggml_set_name(x, "x"); ggml_set_name(xr, "xr");
        ggml_set_input(x); ggml_set_input(xr);

        const float eps = c.is_gn ? 1e-5f : 1e-6f;
        // test path: f16 in -> f16 kernel -> f32 readback
        ggml_tensor* x16 = ggml_cast(ctx, x, GGML_TYPE_F16);
        ggml_tensor* t16 = c.is_gn ? ggml_group_norm(ctx, x16, c.groups, eps)
                                   : ggml_norm(ctx, x16, eps);
        ggml_tensor* test = ggml_cast(ctx, t16, GGML_TYPE_F32);
        // reference path: half-rounded input, f32 kernel
        ggml_tensor* ref = c.is_gn ? ggml_group_norm(ctx, xr, c.groups, eps)
                                   : ggml_norm(ctx, xr, eps);
        ggml_set_name(test, "test"); ggml_set_name(ref, "ref");
        ggml_set_output(test); ggml_set_output(ref);

        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, test);
        ggml_build_forward_expand(gf, ref);
        ggml_gallocr_t ga = ggml_gallocr_new(
            ggml_backend_get_default_buffer_type(be));
        if (!ggml_gallocr_alloc_graph(ga, gf)) {
            fprintf(stderr, "alloc failed\n"); return 1;
        }
        ggml_backend_tensor_set(x, hx.data(), 0, n * 4);
        ggml_backend_tensor_set(xr, hround.data(), 0, n * 4);
        if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "compute failed\n"); return 1;
        }
        std::vector<float> ht(n), hr(n);
        ggml_backend_tensor_get(test, ht.data(), 0, n * 4);
        ggml_backend_tensor_get(ref, hr.data(), 0, n * 4);

        // tolerance: k ulp of the half grid at the reference value
        const float k = c.is_gn ? 3.0f : 2.0f;
        double max_abs = 0.0, max_ulp = 0.0; int64_t nbad = 0;
        for (int64_t i = 0; i < n; i++) {
            const float d = std::fabs(ht[i] - hr[i]);
            const float tol = k * ulp_half(hr[i]) + 1e-7f;
            if (d > max_abs) max_abs = d;
            const float du = d / ulp_half(hr[i]);
            if (du > max_ulp) max_ulp = du;
            if (d > tol) nbad++;
        }
        const bool ok = nbad == 0;
        if (!ok) nfail++;
        printf("%-36s %s  max|d|=%.3e max=%.2f ulp  bad=%lld/%lld\n",
               c.name, ok ? "PASS" : "FAIL", max_abs, max_ulp,
               (long long)nbad, (long long)n);

        // steady-state speed: same shape, f16 graph vs f32 graph alone
        if (c.is_gn || (c.ne[0] == 1024 && !c.is_gn)) {
            for (int pass = 0; pass < 2; pass++) {
                ggml_context* ctx2 = ggml_init(ip);
                ggml_tensor* xi = ggml_new_tensor_4d(ctx2,
                    pass ? GGML_TYPE_F16 : GGML_TYPE_F32,
                    c.ne[0], c.ne[1], c.ne[2], c.ne[3]);
                ggml_set_input(xi);
                ggml_tensor* o = c.is_gn ? ggml_group_norm(ctx2, xi, c.groups, eps)
                                         : ggml_norm(ctx2, xi, eps);
                ggml_set_output(o);
                ggml_cgraph* g2 = ggml_new_graph(ctx2);
                ggml_build_forward_expand(g2, o);
                ggml_gallocr_t ga2 = ggml_gallocr_new(
                    ggml_backend_get_default_buffer_type(be));
                ggml_gallocr_alloc_graph(ga2, g2);
                ggml_backend_tensor_set(xi, pass ? (const void*)hhalf.data()
                                                : (const void*)hx.data(),
                                        0, n * (pass ? 2 : 4));
                for (int i = 0; i < 20; i++) ggml_backend_graph_compute(be, g2);
                cudaEvent_t e0, e1;
                CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
                CK(cudaEventRecord(e0));
                for (int i = 0; i < 200; i++) ggml_backend_graph_compute(be, g2);
                CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
                printf("  speed %s: %.3f us/iter\n", pass ? "f16" : "f32",
                       ms * 1000.0f / 200);
                CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
                ggml_gallocr_free(ga2); ggml_free(ctx2);
            }
        }
        ggml_gallocr_free(ga); ggml_free(ctx);
    }
    ggml_backend_free(be);
    printf(nfail ? "RESULT: FAIL (%d cases)\n" : "RESULT: ALL PASS\n", nfail);
    return nfail ? 1 : 0;
}