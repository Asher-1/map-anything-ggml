// lev14 vk-5: Vulkan ggml_norm small-row pathology microbench (tests-only).
//
// LAYOUT (iron rule #4): x is {ne0=C, ne1=rows} F32, C contiguous (ggml
// flat: element (c, r) at r*C + c). ggml_norm normalizes along ne0 (C) —
// the pi4 refiner LN (vggt_graph.cpp: "with C on ne0, so ggml_norm
// normalises exactly that axis"). norm.comp dispatches ONE workgroup
// (512 threads) PER ROW: at C=32 that is 262144 workgroups each reducing
// 32 elements with 480/512 lanes idle + 9 barrier stages.
//
// Hypothesis: refiner LNs are dispatch/barrier-bound, not bandwidth-bound
// (production NORM aggregate 25.4 ms / 240 calls). Arms = the five refiner
// shapes + the backbone shape as a wide-row control (same pathology check
// as lev12-B's wide-row discriminator).
#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    // argv[1] == "f16" -> F16 in/out norm (norm_f16 / norm_subgroup_f16)
    const bool f16 = argc > 1 && strcmp(argv[1], "f16") == 0;
    const ggml_type t = f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    ggml_backend_t be = ggml_backend_vk_init(0);
    if (!be) { fprintf(stderr, "vulkan backend init failed\n"); return 1; }
    printf("backend: %s\n", ggml_backend_name(be));

    struct Shape { int C; int rows; const char* tag; int d3; int d4; };
    const Shape shapes[] = {
        {32, 262144, "refiner lvl0", 1, 1},
        {64,  86692, "refiner lvl1", 1, 1},
        {128, 24629, "refiner lvl2", 1, 1},
        {256,  6568, "refiner lvl3", 1, 1},
        {512,  1694, "refiner lvl4", 1, 1},
        {1024, 2058, "backbone ctrl", 1, 1},
        // pi4 qk_norm: {head_dim=64, heads=16, tokens, S} 4D (probe-captured)
        {64, 16 * 1029, "qk_norm dec", 1029, 2},
        {64, 16 * 2058, "qk_norm enc", 2058, 1},
    };

    const int warmup = 2, iters = 10;
    for (const auto& s : shapes) {
        const size_t n = (size_t)s.C * s.rows;
        ggml_init_params ip = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true};
        ggml_context* ctx = ggml_init(ip);
        ggml_tensor* x = ggml_new_tensor_4d(ctx, t, s.C, s.rows / (s.d3 * s.d4), s.d3, s.d4);
        // magic eps triggers the in-shader stats probe (row 4 -> mean/inv/s/s2)
        const float eps = getenv("MAPGGML_NORM_PROBE") ? 12345.0f : 1e-5f;
        ggml_tensor* y = ggml_norm(ctx, x, eps);
        ggml_set_input(x);
        ggml_set_output(y);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);

        // x in a DEDICATED external buffer: gallocr skips tensors that
        // already have data, so repeated computes never alias x (pitfall #16)
        ggml_backend_buffer_t xbuf = ggml_backend_alloc_buffer(be, ggml_nbytes(x));
        ggml_backend_tensor_alloc(xbuf, x, ggml_backend_buffer_get_base(xbuf));
        ggml_backend_buffer_t ybuf = ggml_backend_alloc_buffer(be, ggml_nbytes(y));
        ggml_backend_tensor_alloc(ybuf, y, ggml_backend_buffer_get_base(ybuf));

        std::vector<float> host(n);
        for (size_t i = 0; i < n; i++) host[i] = (float)((i * 2654435761u) % 1000) / 500.0f - 1.0f;
        if (f16) {
            std::vector<uint16_t> h16(n);
            for (size_t i = 0; i < n; i++) h16[i] = ggml_fp32_to_fp16(host[i]);
            ggml_backend_tensor_set(x, h16.data(), 0, ggml_nbytes(x));
        } else {
            ggml_backend_tensor_set(x, host.data(), 0, ggml_nbytes(x));
        }

        auto run = [&] { ggml_backend_graph_compute(be, gf); };
        for (int i = 0; i < warmup; i++) run();
        std::vector<double> ms;
        for (int i = 0; i < iters; i++) {
            auto t0 = std::chrono::steady_clock::now();
            run();
            auto t1 = std::chrono::steady_clock::now();
            ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(ms.begin(), ms.end());
        double med = ms[ms.size() / 2];
        // norm.comp reads x twice + writes y once = 3 passes
        double gb = 3.0 * n * 4 / 1e9;
        printf("%-14s C=%4d rows=%7d  p50 %8.3f ms  %7.1f GB/s(3-pass)\n",
               s.tag, s.C, s.rows, med, gb / (med / 1e3));

        // value dump for on/off bit-exact cmp (MAPGGML_NORM_DUMP=<path>)
        if (const char* dp = getenv("MAPGGML_NORM_DUMP")) {
            std::vector<char> out(ggml_nbytes(y));
            ggml_backend_tensor_get(y, out.data(), 0, out.size());
            char path[512];
            snprintf(path, sizeof(path), "%s_%s_%s.bin", dp, f16 ? "f16" : "f32", s.tag);
            FILE* f = fopen(path, "wb");
            fwrite(out.data(), 1, out.size(), f);
            fclose(f);
        }

        ggml_backend_buffer_free(xbuf);
        ggml_backend_buffer_free(ybuf);
        ggml_free(ctx);
    }
    ggml_backend_free(be);
    return 0;
}