// lev15: coopmat2 fused gather+GEMM microbench for ggml_vk_submconv_tc
// (mapggml patch 0020). Not part of CMake; compile by hand:
//   g++ -O2 -std=c++17 -I third_party/ggml/include tests/submconv_vk_probe.cpp \
//       -o /tmp/submconv_vk_probe -L build-vulkan/lib -lggml -lggml-base \
//       -lggml-vulkan -Wl,-rpath,$PWD/build-vulkan/lib
//
// LAYOUT (iron rule #4, both sides verbatim):
//   x    ggml {C, N}  F16, ne0=C fastest  <=> host x16[n*C + c]
//   idx  ggml {27*N}  I32 flat            <=> host idx[n*27 + kk], valid in [0,N),
//                                             anything else = sentinel (zero row)
//   w    ggml {27*C, Co} F16              <=> host w16[(co*27 + kk)*C + c]
//   dst  ggml {Co, N} F32, ne0=Co fastest <=> host ref[n*Co + co]
//   ref[n*Co+co] = sum_{kk,c} w16[(co*27+kk)*C+c] * x16[idx[n*27+kk]*C+c]
//                  (f32 accumulate over the f16 inputs on the host)
// Two graph paths share the same leaf tensors:
//   A (im2col)  concat(x16, zero row) -> get_rows_typed(F16) -> reshape{27C,N}
//               -> mul_mat(w16, im2col)                     (the production path
//               minus its cast nodes: inputs are already F16)
//   B (fused)   ggml_custom_4d(F32, Co, N, tags ggml_vk_submconv_tc_fun)
//
// Shapes = pi4 kart 512x512 S=2 refiner levels; ~30% of the idx entries are
// sentinels (level-0-like active set). Tuning knobs (read by the backend):
//   MAPGGML_VKSUBM_WT="BM,BN,BK,BS;..."   tile table override (device init)
//   MAPGGML_VKSUBM_TILE=<i>                force tile i
//   MAPGGML_PROBE_RAW=1                    print the per-round A/B timings
// Warm-up is 60 iterations: a few-ms burst on an idle desktop GPU runs at
// idle clocks (lvl2 im2col measured 8.2 ms cold vs 0.29 ms warm), which once
// faked a 11x speedup. Timings are min over two interleaved A/B rounds.
// Usage: submconv_vk_probe [lvl ...]   (default all five)
#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-vulkan.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct Shape { int N, C; const char* name; };

static std::vector<uint16_t> to_f16(const std::vector<float>& v) {
    std::vector<uint16_t> o(v.size());
    for (size_t i = 0; i < v.size(); i++) o[i] = ggml_fp32_to_fp16(v[i]);
    return o;
}

int main(int argc, char** argv) {
    const std::vector<Shape> all = {
        {262144, 32, "lvl0"}, {65536, 64, "lvl1"}, {16384, 128, "lvl2"},
        {4096, 256, "lvl3"}, {1024, 512, "lvl4"}};
    std::vector<Shape> shapes;
    for (int a = 1; a < argc; a++) {
        int l = atoi(argv[a]);
        if (l >= 0 && l < (int) all.size()) shapes.push_back(all[l]);
    }
    if (shapes.empty()) shapes = all;

    ggml_backend_t be = ggml_backend_vk_init(0);
    if (!be) { fprintf(stderr, "vulkan backend init failed\n"); return 1; }
    const char* wt = getenv("MAPGGML_VKSUBM_WT");
    const char* tile = getenv("MAPGGML_VKSUBM_TILE");
    printf("backend: %s  WT=%s TILE=%s\n", ggml_backend_name(be),
           wt ? wt : "default", tile ? tile : "auto");
    printf("%-5s %7s %4s %10s %9s %9s %7s  %-11s %-11s %9s %9s\n",
           "lvl", "N", "C", "GFLOP", "im2col_ms", "fused_ms", "speedup",
           "A_maxrel", "B_maxrel", "A_GB/s", "B_GB/s");

    for (auto sh : shapes) {
        const int N = sh.N, C = sh.C, Co = C, K = 27 * C;
        std::mt19937 rng(2020);
        std::uniform_real_distribution<float> ud(-1.f, 1.f);
        std::vector<float> hx((size_t) N * C);
        for (auto& v : hx) v = ud(rng);
        std::vector<float> hw((size_t) Co * K);
        for (auto& v : hw) v = ud(rng) * 0.1f;
        std::vector<int> hidx((size_t) N * 27);
        for (auto& i : hidx) {
            float u = ud(rng) * 0.5f + 0.5f;  // ~30% sentinel
            i = u < 0.3f ? N : (int) (u * N) % N;
        }
        const std::vector<uint16_t> x16 = to_f16(hx);
        const std::vector<uint16_t> w16 = to_f16(hw);

        // host reference (f32 accumulate over the f16 inputs)
        std::vector<double> hwd((size_t) Co * K);
        for (size_t i = 0; i < hwd.size(); i++) hwd[i] = ggml_fp16_to_fp32(w16[i]);
        std::vector<float> ref((size_t) N * Co, 0.f);
        std::vector<double> acc(Co);
        for (int n = 0; n < N; n++) {
            for (int co = 0; co < Co; co++) acc[co] = 0.0;
            for (int kk = 0; kk < 27; kk++) {
                const int nb = hidx[(size_t) n * 27 + kk];
                if (nb < 0 || nb >= N) continue;
                const uint16_t* xr = &x16[(size_t) nb * C];
                for (int co = 0; co < Co; co++) {
                    const uint16_t* wr = &w16[((size_t) co * 27 + kk) * C];
                    for (int c = 0; c < C; c++) acc[co] += hwd[((size_t) co * 27 + kk) * C + c] * ggml_fp16_to_fp32(xr[c]);
                }
            }
            for (int co = 0; co < Co; co++) ref[(size_t) n * Co + co] = (float) acc[co];
        }

        ggml_init_params ip = {
            /*.mem_size   =*/ 256u * 1024 * 1024,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context* ctx = ggml_init(ip);
        ggml_tensor* x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, C, N);
        ggml_tensor* idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) N * 27);
        ggml_tensor* w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, K, Co);
        ggml_set_name(x, "x"); ggml_set_name(idx, "idx"); ggml_set_name(w, "w");

        // A: im2col
        ggml_tensor* zr = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, C, 1);
        ggml_tensor* aug = ggml_concat(ctx, x, zr, 1);                              // {C, N+1}
        ggml_tensor* g = ggml_get_rows_typed(ctx, aug, idx, GGML_TYPE_F16);         // {C, 27N}
        ggml_tensor* im2col = ggml_reshape_2d(ctx, g, K, N);                         // {27C, N}
        ggml_tensor* outA = ggml_mul_mat(ctx, w, im2col);                           // {Co, N} F32
        ggml_tensor* args[3] = { x, idx, w };
        ggml_tensor* outB = ggml_custom_4d(ctx, GGML_TYPE_F32, Co, N, 1, 1,
                                           args, 3, ggml_vk_submconv_tc_fun, 1, nullptr);
        ggml_set_name(outA, "outA"); ggml_set_name(outB, "outB");
        // levels the backend does not route to the fused kernel (Co above the
        // largest tile) are timed on the im2col path only
        const bool hasB = ggml_backend_supports_op(be, outB);

        ggml_cgraph* gA = ggml_new_graph_custom(ctx, 64, false);
        ggml_build_forward_expand(gA, outA);
        ggml_cgraph* gB = ggml_new_graph_custom(ctx, 64, false);
        ggml_build_forward_expand(gB, outB);
        ggml_gallocr_t gaA = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        ggml_gallocr_t gaB = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));

        // leaves + both outputs in a dedicated external buffer (pitfall #16)
        size_t need = 0;
        const size_t nx = ggml_nbytes(x), ni = ggml_nbytes(idx), nw = ggml_nbytes(w), nz = ggml_nbytes(zr);
        size_t no = (size_t) N * Co * 4;
        auto rnd = [](size_t n) { return (n + 255) & ~(size_t) 255; };
        need = rnd(nx) + rnd(ni) + rnd(nw) + rnd(nz) + 2 * rnd(no);
        ggml_backend_buffer_t ibuf = ggml_backend_alloc_buffer(be, need);
        char* base = (char*) ggml_backend_buffer_get_base(ibuf);
        size_t off = 0;
        auto place = [&](ggml_tensor* t, size_t nb) {
            ggml_backend_tensor_alloc(ibuf, t, base + off); off += rnd(nb);
        };
        place(x, nx); place(idx, ni); place(w, nw); place(zr, nz);
        place(outA, no); place(outB, no);
        ggml_gallocr_alloc_graph(gaA, gA);
        ggml_gallocr_alloc_graph(gaB, gB);

        ggml_backend_tensor_set(x, x16.data(), 0, nx);
        ggml_backend_tensor_set(idx, hidx.data(), 0, ni);
        ggml_backend_tensor_set(w, w16.data(), 0, nw);
        ggml_backend_tensor_set(zr, std::vector<uint16_t>(C, 0).data(), 0, nz);

        auto run = [&](ggml_cgraph* g, int iters) {
            // a few-ms burst on an idle desktop GPU runs at idle clocks (measured
            // lvl2 im2col 8.2 ms cold vs 0.3 ms warm): warm up long enough for
            // the clock governor to ramp before timing
            for (int i = 0; i < 60; i++) ggml_backend_graph_compute(be, g);
            ggml_backend_synchronize(be);
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; i++) ggml_backend_graph_compute(be, g);
            ggml_backend_synchronize(be);
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        };
        // interleave A/B so a load drift hits both arms (iron rule #6)
        const int iters = 50;
        double msA = run(gA, iters), msB = hasB ? run(gB, iters) : NAN;
        double msA2 = run(gA, iters), msB2 = hasB ? run(gB, iters) : NAN;
        // raw per-round timings
        if (getenv("MAPGGML_PROBE_RAW")) {
            fprintf(stderr, "raw %-5s A=%.3f/%.3f B=%.3f/%.3f\n", sh.name, msA, msA2, msB, msB2);
        }
        msA = std::min(msA, msA2); msB = std::min(msB, msB2);

        auto maxrel = [&](ggml_tensor* t) {
            std::vector<float> got((size_t) N * Co);
            ggml_backend_tensor_get(t, got.data(), 0, no);
            double worst = 0;
            double scale = 0;
            for (size_t i = 0; i < got.size(); i++) scale = std::max(scale, (double) std::fabs(ref[i]));
            for (size_t i = 0; i < got.size(); i++) {
                const double e = std::fabs(got[i] - ref[i]) / (std::fabs(ref[i]) + 0.05 * scale);
                worst = std::max(worst, e);
            }
            return worst;
        };
        const double relA = maxrel(outA), relB = hasB ? maxrel(outB) : NAN;
        const double gflop = 2.0 * Co * N * K / 1e9;
        // gathered bytes read by the B operand (im2col additionally writes it)
        const double gb = (double) N * K * 2 / 1e9;
        printf("%-5s %7d %4d %10.2f %9.3f %9.3f %7.2f  %-11.2e %-11.2e %9.0f %9.0f\n",
               sh.name, N, C, gflop, msA, msB, msA / msB, relA, relB,
               gb / (msA * 1e-3), gb / (msB * 1e-3));

        ggml_gallocr_free(gaA); ggml_gallocr_free(gaB);
        ggml_backend_buffer_free(ibuf);
        ggml_free(ctx);
    }
    ggml_backend_free(be);
    return 0;
}
