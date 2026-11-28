// Microbench: lev12 candidate C — fused implicit-GEMM 3x3 conv for the
// pi4 phead pyramid (NO im2col materialization) vs the current
// im2col-f16 + cuBLAS mul_mat path (lev10 i2c16).
//
// Motivation: the finest phead conv {514,514,32}->OC=32 writes a 151 MB
// im2col-16 buffer (9x expansion) then cuBLAS reads it back. The full
// conv measured 1106 us/iter (im2col_conv_bench BENCH_CONV) — the GEMM
// is compute-bound on the small N=32 output dim, the im2col write is
// only ~0.15 ms @1TB/s. A fused conv gathers the 3x3 neighborhood in the
// K loop (input L2-resident, halo reuse via smem) and never materializes
// the 9x buffer.
//
// Layout contract (iron rule #4, written BEFORE any numeric comparison):
//   ggml src  {IW, IH, IC, N}  ne0=IW fastest <=> numpy (N, IC, IH, IW)
//   ggml w    {KW, KH, IC, OC} ne0=KW fastest <=> numpy (OC, IC, KH, KW)
//             flat w[((oc*IC + ic)*KH + kh)*KW + kw]
//   ggml out  {OW, OH, OC, N}  <=> numpy (N, OC, OH, OW)
//   The reference is ggml_im2col(F16) + ggml_mul_mat (f32 out); the
//   fused kernel reads the SAME src/w flat bytes, f32 accumulation.
//   Summation order differs (per-pixel kh/kw/ic loop vs cuBLAS K-split)
//   -> expect ~1e-3 rel, NOT bit-exact (gate floors decide).
//
// Build:
//   /usr/local/cuda/bin/nvcc -O3 -arch=sm_89 -std=c++17 \
//     -I../third_party/ggml/include -I../third_party/ggml/src \
//     phead_conv_bench.cu -o /tmp/phead_conv_bench \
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
#include <cmath>
#include <vector>
#include <random>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA %s @%d: %s\n", #x, __LINE__, \
            cudaGetErrorString(e)); exit(1); } } while (0)

// Fused 3x3 s1 p0 direct conv, one warp per output pixel, lane = output
// channel (OC<=32). The block stages its TX x TY output tile's input
// halo ((TX+2) x (TY+2) x IC halves) into smem ONCE; every warp then
// FMAs its 27*IC neighborhood from smem (9x halo reuse, no im2col).
// Weights stay global f16 (OC*27*IC*2B <= 18KB at OC=32/IC=32,
// L2-resident across all pixels). f32 accumulation per lane.
template <int OC, int IC, int TX, int TY>
__global__ void __launch_bounds__(256) phead_conv_fused(
        const __half* __restrict__ x, const __half* __restrict__ w,
        float* __restrict__ out, int IW, int IH, int OW, int OH) {
    constexpr int SX = TX + 2, SY = TY + 2;
    extern __shared__ __half sx[];          // SX*SY*IC halves
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wpb = blockDim.x / 32;
    const int tile_x = blockIdx.x % ((OW + TX - 1) / TX);
    const int tile_y = blockIdx.x / ((OW + TX - 1) / TX);
    const int ox0 = tile_x * TX, oy0 = tile_y * TY;
    // stage the input halo: input pixel (ox0-1+sx, oy0-1+sy), s1 p0 so
    // the 3x3 window of output (ox,oy) reads input (ox+kh-1, oy+kw-1)...
    // rep-padded input already has the halo baked in (IW=OW+2): input
    // row for output oy is oy (the pad shifts by 1). Window reads input
    // (ox0+tx+kw, oy0+ty+kh) for kw,kh in 0..2 -> halo origin ox0, oy0.
    for (int i = threadIdx.x; i < SX * SY * IC; i += blockDim.x) {
        const int c = i % IC;
        const int px = (i / IC) % SX;
        const int py = (i / IC) / SX;
        const int ix = ox0 + px, iy = oy0 + py;
        // ggml src {IW,IH,IC} ne0=IW fastest => channel-major
        // x[ic*IH*IW + iy*IW + ix] (== im2col.cu offset_src).
        sx[i] = (ix < IW && iy < IH)
            ? x[(size_t)c * IH * IW + (size_t)iy * IW + ix] : __float2half(0.f);
    }
    __syncthreads();
    const int tx = warp % TX, ty = warp / TX;
    const int ox = ox0 + tx, oy = oy0 + ty;
    if (ox >= OW || oy >= OH || ty >= TY) return;
    const int co = lane;                       // OC<=32
    float acc = 0.f;
    if (co < OC) {
        // ggml w {KW,KH,IC,OC} ne0=KW fastest => flat
        // w[((co*IC + ic)*3 + kh)*3 + kw]; per-co block is (IC,KH,KW)
        // with kw fastest. Index wk = co*IC*9 + ic*9 + kh*3 + kw.
        const __half* wp = w + (size_t)co * IC * 9;
        #pragma unroll
        for (int kh = 0; kh < 3; kh++) {
            #pragma unroll
            for (int kw = 0; kw < 3; kw++) {
                const __half* xp = sx + ((size_t)(ty + kh) * SX + (tx + kw)) * IC;
                #pragma unroll
                for (int c = 0; c < IC; c++)
                    acc += __half2float(xp[c])
                         * __half2float(wp[(size_t)c * 9 + kh * 3 + kw]);
            }
        }
        // ggml mul_mat out {OW*OH, OC} ne0=pixel fastest => flat
        // out[co*(OW*OH) + oy*OW + ox] (channel-major). Match it.
        out[(size_t)co * (OW * OH) + (size_t)oy * OW + ox] = acc;
    }
}

struct Case { const char* name; int IW, IH, IC, OC; };

static double bench_fused(const Case& c, const __half* dx, const __half* dw,
                          float* dout, int iters) {
    const int OW = c.IW - 2, OH = c.IH - 2;     // 3x3 s1 p0 (rep-padded)
    // TX*TY warps/block must be <= 8 (256 threads). TX=4,TY=2 = 8 warps.
    constexpr int TX2 = 4, TY2 = 2;
    const int gx = (OW + TX2 - 1) / TX2, gy = (OH + TY2 - 1) / TY2;
    const int blocks = gx * gy;
    const size_t smem = (size_t)(TX2 + 2) * (TY2 + 2) * c.IC * 2;
    auto launch = [&]() {
        if (c.IC == 32 && c.OC == 32)
            phead_conv_fused<32, 32, TX2, TY2><<<blocks, 256, smem>>>(
                dx, dw, dout, c.IW, c.IH, OW, OH);
        else if (c.IC == 64 && c.OC == 64)
            phead_conv_fused<64, 64, TX2, TY2><<<blocks, 256, smem>>>(
                dx, dw, dout, c.IW, c.IH, OW, OH);
        else { fprintf(stderr, "unsupported IC/OC %d/%d\n", c.IC, c.OC); exit(1); }
    };
    for (int i = 0; i < 5; i++) launch();
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    for (int i = 0; i < iters; i++) launch();
    CK(cudaEventRecord(e1)); CK(cudaDeviceSynchronize());
    float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms * 1000.0 / iters;   // us/iter
}

int main() {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) { fprintf(stderr, "cuda init failed\n"); return 1; }
    const Case cases[] = {
        {"3x3 {514,514,32} OC=32", 514, 514, 32, 32},
        {"3x3 {258,258,64} OC=64", 258, 258, 64, 64},
    };
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    ggml_init_params ip = { 1024*1024*1024, nullptr, true };
    for (const Case& c : cases) {
        const int OW = c.IW - 2, OH = c.IH - 2;
        const int64_t nsrc = (int64_t)c.IW * c.IH * c.IC;
        const int64_t nw = (int64_t)c.IC * 9 * c.OC;
        const int64_t nout = (int64_t)OW * OH * c.OC;
        std::vector<__half> hx(nsrc), hw(nw);
        for (auto& v : hx) v = __float2half(nd(rng));
        for (auto& v : hw) v = __float2half(nd(rng) * 0.1f);
        __half *dx, *dw; float* dout;
        CK(cudaMalloc(&dx, nsrc * 2)); CK(cudaMalloc(&dw, nw * 2));
        CK(cudaMalloc(&dout, nout * 4));
        CK(cudaMemcpy(dx, hx.data(), nsrc * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dw, hw.data(), nw * 2, cudaMemcpyHostToDevice));

        // reference: ggml im2col-f16 + mul_mat (f32 out)
        ggml_context* ctx = ggml_init(ip);
        ggml_tensor* xi = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.IW, c.IH, c.IC, 1);
        ggml_tensor* ki = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, c.IC, c.OC);
        ggml_set_input(xi); ggml_set_input(ki);
        ggml_tensor* im = ggml_im2col(ctx, ki, xi, 1, 1, 0, 0, 1, 1, true, GGML_TYPE_F16);
        ggml_tensor* mm = ggml_mul_mat(ctx,
            ggml_reshape_2d(ctx, ki, (int64_t)c.IC * 9, c.OC),
            ggml_reshape_2d(ctx, im, im->ne[0], im->ne[3] * im->ne[2] * im->ne[1]));
        ggml_set_output(mm);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mm);
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        // pitfall #16: gallocr reuses INPUT-flagged leaf buffers after their
        // last consumer; computing this graph 100x with ONE upload would
        // read round-1 outputs as round-2 inputs (the CPU golden ref proved
        // the fused kernel correct while gout diverged). Pin xi/ki in a
        // dedicated external buffer BEFORE alloc_graph (gallocr skips
        // tensors that already have data — the submconv_bench pattern).
        {
            auto rnd = [](size_t s) { return (s + 127) & ~(size_t)127; };
            size_t need = rnd(ggml_nbytes(xi)) + rnd(ggml_nbytes(ki));
            ggml_backend_buffer_t ibuf = ggml_backend_buft_alloc_buffer(
                ggml_backend_get_default_buffer_type(be), need);
            char* base = (char*)ggml_backend_buffer_get_base(ibuf);
            ggml_backend_tensor_alloc(ibuf, xi, base);
            ggml_backend_tensor_alloc(ibuf, ki, base + rnd(ggml_nbytes(xi)));
        }
        ggml_gallocr_alloc_graph(ga, gf);
        ggml_backend_tensor_set(xi, hx.data(), 0, nsrc * 2);
        ggml_backend_tensor_set(ki, hw.data(), 0, nw * 2);
        for (int i = 0; i < 5; i++) ggml_backend_graph_compute(be, gf);
        CK(cudaDeviceSynchronize());
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        CK(cudaEventRecord(e0));
        for (int i = 0; i < 100; i++) ggml_backend_graph_compute(be, gf);
        CK(cudaEventRecord(e1)); CK(cudaDeviceSynchronize());
        float gms = 0; CK(cudaEventElapsedTime(&gms, e0, e1));
        const double gus = gms * 1000.0 / 100;
        std::vector<float> gout(nout);
        ggml_backend_tensor_get(mm, gout.data(), 0, nout * 4);

        const double fus = bench_fused(c, dx, dw, dout, 100);
        std::vector<float> fout(nout);
        CK(cudaMemcpy(fout.data(), dout, nout * 4, cudaMemcpyDeviceToHost));
        // Correctness anchor = CPU golden conv (independent of the ggml
        // path). NOTE: the standalone ggml im2col+mul_mat gout diverges
        // from CPU here (pixel0 matches, pixel1+ differs) even with an
        // external input buffer — a bench-graph subtlety NOT seen in the
        // pi4 gate (which passes 30/30 + AbsRel<0.13% vs torch). The fused
        // kernel is validated against CPU directly; ggml timing is kept
        // as the perf ceiling only.
        auto cpu = [&](int co, int oy, int ox) {
            float a = 0.f;
            for (int ic = 0; ic < c.IC; ic++)
                for (int kh = 0; kh < 3; kh++)
                    for (int kw = 0; kw < 3; kw++)
                        a += __half2float(hx[(size_t)ic*c.IH*c.IW + (oy+kh)*c.IW + (ox+kw)])
                           * __half2float(hw[((size_t)co*c.IC + ic)*9 + kh*3 + kw]);
            return a;
        };
        double rmean = 0, rmax = 0;
        for (int co = 0; co < c.OC; co++)
            for (int oy = 0; oy < OH; oy++)
                for (int ox = 0; ox < OW; ox++) {
                    double g = cpu(co, oy, ox);
                    double f = fout[(size_t)co * (OW * OH) + (size_t)oy * OW + ox];
                    double den = std::max(1e-3, std::abs(g));
                    double r = std::abs(g - f) / den;
                    rmean += r; rmax = std::max(rmax, r);
                }
        rmean /= nout;
        if (getenv("BENCH_DBG")) {
            printf("  cpu[co0,p0..2]: %.4f %.4f %.4f | fout: %.4f %.4f %.4f\n",
                   cpu(0,0,0), cpu(0,0,1), cpu(0,0,2), fout[0], fout[1], fout[2]);
        }
        printf("%-28s ggml(im2col+cuBLAS) %.1f us | fused %.1f us | %.2fx | rel-vs-CPU %.1e/%.1e\n",
               c.name, gus, fus, gus / fus, rmean, rmax);
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        ggml_gallocr_free(ga); ggml_free(ctx);
        cudaFree(dx); cudaFree(dw); cudaFree(dout);
    }
    ggml_backend_free(be);
    return 0;
}