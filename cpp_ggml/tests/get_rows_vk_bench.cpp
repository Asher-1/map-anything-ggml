// lev12 lever B: Vulkan GET_ROWS narrow-row gather microbench.
//
// LAYOUT (iron rule #4, both sides verbatim):
//   src0 aug  ggml {C, N+1}  ne0=C fastest  <=> host x[row*C + c] (F16/F32)
//   src1 idx  ggml {R}       I32            <=> host idx[r] in [0, N]
//   dst       ggml {C, R}    ne0=C fastest  <=> host out[r*C + c]
//   get_rows is an EXACT copy: out[r*C+c] == x[idx[r]*C+c] (bit-exact).
//
// Hypothesis under test: get_rows.comp maps local_size_x=512 threads onto
// ne00=C columns; for the pi4 refiner's narrow rows (C=32..128) only C of
// 512 lanes are active (94% idle at lvl0) and each active lane moves 2B.
// If achieved GB/s rises strongly with C at constant total bytes, the
// narrow-row lane mapping (not DRAM bandwidth) is the bottleneck.
//
// Shapes = pi4 kart 512x512 S=2 refiner levels, R = 27*N gather rows.
// Usage: get_rows_vk_bench [f32|f16] [N C]   (default f16, all 5 levels)
#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-vulkan.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    bool f32 = argc > 1 && strcmp(argv[1], "f32") == 0;
    struct Shape { int N, C; const char* name; };
    std::vector<Shape> shapes = {
        {262144, 32, "lvl0"}, {65536, 64, "lvl1"}, {16384, 128, "lvl2"},
        {4096, 256, "lvl3"}, {1024, 512, "lvl4"},
        // wide-row control: same total elements as lvl0, C=512
        {16384, 512, "lvl0-wide-ctrl"}};
    if (argc > 2) shapes = {{atoi(argv[2]), atoi(argv[3]), "custom"}};
    const int V = 27;
    const ggml_type t = f32 ? GGML_TYPE_F32 : GGML_TYPE_F16;
    const int es = f32 ? 4 : 2;

    ggml_backend_t be = ggml_backend_vk_init(0);
    if (!be) { fprintf(stderr, "vulkan backend init failed\n"); return 1; }
    printf("backend: %s  type=%s\n", ggml_backend_name(be),
           f32 ? "f32" : "f16");
    printf("%-16s %8s %6s %10s %10s %10s %8s\n",
           "shape", "N", "C", "rows", "dstMB", "ms", "GB/s");

    for (auto sh : shapes) {
        const int N = sh.N, C = sh.C;
        const int R = V * N;
        std::mt19937 rng(777);
        std::uniform_real_distribution<float> ud(-1.f, 1.f);
        std::vector<float> hx((size_t)(N + 1) * C);
        for (auto& v : hx) v = ud(rng);
        hx[(size_t)N * C] = 0.f;  // sentinel row prefix (rest filled below)
        for (int c = 0; c < C; c++) hx[(size_t)N * C + c] = 0.f;
        std::vector<int> hidx(R);
        // ~70% valid random rows, ~30% sentinel (level0-like)
        for (auto& i : hidx) {
            float u = ud(rng) * 0.5f + 0.5f;
            i = u < 0.3f ? N : (int)(u * N) % N;
        }

        ggml_init_params ip = {
            /*.mem_size   =*/ 64u * 1024 * 1024,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context* ctx = ggml_init(ip);
        ggml_tensor* x   = ggml_new_tensor_2d(ctx, t, C, N + 1);
        ggml_tensor* idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, R);
        ggml_tensor* dst = ggml_get_rows_typed(ctx, x, idx, t);
        ggml_set_name(x, "x"); ggml_set_name(idx, "idx");
        ggml_set_name(dst, "gather");
        ggml_set_output(dst);

        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dst);
        ggml_gallocr_t ga = ggml_gallocr_new(
            ggml_backend_get_default_buffer_type(be));

        // leaf inputs in a dedicated external buffer (pitfall #16: gallocr
        // reuses INPUT-flagged leaves after their last consumer; one upload
        // + N computes would read round-1 outputs as round-2 indices)
        {
            auto rnd = [](size_t n) { return (n + 255) & ~(size_t)255; };
            size_t need = rnd(ggml_nbytes(x)) + rnd(ggml_nbytes(idx));
            ggml_backend_buffer_t ibuf =
                ggml_backend_alloc_buffer(be, need);
            size_t off = 0;
            char* base = (char*)ggml_backend_buffer_get_base(ibuf);
            ggml_backend_tensor_alloc(ibuf, x, base + off); off += rnd(ggml_nbytes(x));
            ggml_backend_tensor_alloc(ibuf, idx, base + off);
            // ibuf intentionally leaked for the process lifetime (bench)
        }
        ggml_gallocr_alloc_graph(ga, gf);

        // upload (F16 conversion on host for the f16 arm)
        if (f32) {
            ggml_backend_tensor_set(x, hx.data(), 0, hx.size() * 4);
        } else {
            std::vector<uint16_t> h16(hx.size());
            for (size_t i = 0; i < hx.size(); i++)
                h16[i] = ggml_fp32_to_fp16(hx[i]);
            ggml_backend_tensor_set(x, h16.data(), 0, h16.size() * 2);
        }
        ggml_backend_tensor_set(idx, hidx.data(), 0, hidx.size() * 4);

        const int warmup = 3, iters = 20;
        for (int i = 0; i < warmup; i++)
            ggml_backend_graph_compute(be, gf);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; i++)
            ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count()
                    / iters;

        // correctness: bit-exact gather vs host expectation
        std::vector<char> got(ggml_nbytes(dst));
        ggml_backend_tensor_get(dst, got.data(), 0, got.size());
        bool exact = true;
        for (int r = 0; r < R && exact; r++) {
            if (f32) {
                exact = memcmp(got.data() + (size_t)r * C * 4,
                               hx.data() + (size_t)hidx[r] * C, C * 4) == 0;
            } else {
                // compare against re-converted host halves
                for (int c = 0; c < C; c++) {
                    uint16_t want = ggml_fp32_to_fp16(
                        hx[(size_t)hidx[r] * C + c]);
                    uint16_t have;
                    memcpy(&have, got.data() + ((size_t)r * C + c) * 2, 2);
                    if (want != have) { exact = false; break; }
                }
            }
        }

        double dstMB = (double)R * C * es / 1e6;
        double gbs = 2.0 * dstMB / ms;  // read + write
        printf("%-16s %8d %6d %10d %10.1f %10.3f %8.1f  %s\n",
               sh.name, N, C, R, dstMB, ms, gbs,
               exact ? "EXACT" : "MISMATCH!");
        if (!exact) return 2;

        ggml_gallocr_free(ga);
        ggml_free(ctx);
    }
    ggml_backend_free(be);
    return 0;
}