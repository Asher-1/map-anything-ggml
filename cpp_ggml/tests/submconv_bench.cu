// Microbenchmark: fused gather+GEMM submanifold conv vs the current ggml
// im2col path (cast -> concat zero row -> get_rows -> reshape -> mul_mat).
//
// Layout contract (iron rule #4, written BEFORE any numeric comparison):
//   ggml x      {C, N}      ne0=C fastest  <=> numpy (N, C) row-major
//   ggml idx    {27, N}     (view of flat [t*27+k]) <=> numpy (N, 27)
//   ggml weight {27*C, Co}  flat [(k*C+c)*Co + co] <=> numpy (Co, 27, C)
//                           i.e. official FlexGEMM (Co, V, Ci) channel-last
//   ggml out    {Co, N}     <=> numpy (N, Co)
//   fused kernel reads x as (N, C) row-major, idx as (N, 27), w as
//   (Co, 27, C) — the SAME flat bytes, no reinterpretation needed.
//
// Build:
//   /usr/local/cuda/bin/nvcc -O3 -arch=sm_89 -std=c++17 \
//     -I../third_party/ggml/include -I../third_party/ggml/src \
//     submconv_bench.cu -o /tmp/submconv_bench \
//     -L../build-cuda/lib -lggml -lggml-base -lggml-cuda -lcublas \
//     -Wl,-rpath,$PWD/../build-cuda/lib
#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <cmath>
#include <vector>
#include <random>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA %s @%d: %s\n", #x, __LINE__, \
            cudaGetErrorString(e)); exit(1); } } while (0)

// ---------------------------------------------------------------------------
// Fused kernel v1: one warp per output row, lane = output channel.
// Weights (Co<=64: whole 27*Co*Ci tile) staged in shared memory once per
// block; each lane accumulates sum_{k,c} x[idx[t][k], c] * w[co, k, c].
// The sentinel index N addresses the zero row of the augmented input, so
// missing neighbors contribute exactly 0 with no branch in the inner loop.
// Why warp-per-row: Co=32/64 (level 0/1, 24 of 40 convs) makes the weight
// tile fit smem and gives 27x weight reuse per gathered row; the gather
// itself is 64/128-byte contiguous row reads (coalesced across the warp via
// the c-loop broadcast pattern below).
// ---------------------------------------------------------------------------
template <int CO>
__global__ void submconv_fused_v1(const __half* __restrict__ x,
                                  const int* __restrict__ idx,
                                  const float* __restrict__ w,
                                  float* __restrict__ out,
                                  int N, int Ci, int V) {
    extern __shared__ __half sw[];   // 27 * CO * Ci halves (f16 weights =
                                     // same precision as the current f16path)
    const int K = V * Ci;
    for (int i = threadIdx.x; i < K * CO; i += blockDim.x)
        sw[i] = __float2half(w[i]);
    __syncthreads();
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int warps_per_block = blockDim.x / 32;
    const int co = lane;            // CO <= 32 assumed for v1
    for (int t = blockIdx.x * warps_per_block + warp; t < N;
         t += gridDim.x * warps_per_block) {
        const int* nb = idx + (size_t)t * V;
        float acc = 0.f;
        for (int k = 0; k < V; k++) {
            const __half* xr = x + (size_t)nb[k] * Ci;
            const __half* wk = sw + ((size_t)co * V + k) * Ci;
            for (int c = 0; c < Ci; c++)
                acc += __half2float(xr[c]) * __half2float(wk[c]);
        }
        out[(size_t)t * CO + co] = acc;
    }
}

// v2: vectorized inner loop — half2 loads (Ci even), 2 channels per FMA pair.
template <int CO>
__global__ void submconv_fused_v2(const __half* __restrict__ x,
                                  const int* __restrict__ idx,
                                  const float* __restrict__ w,
                                  float* __restrict__ out,
                                  int N, int Ci, int V) {
    extern __shared__ __half sw[];
    const int K = V * Ci;
    for (int i = threadIdx.x; i < K * CO; i += blockDim.x)
        sw[i] = __float2half(w[i]);
    __syncthreads();
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int warps_per_block = blockDim.x / 32;
    const int co = lane;
    const int Ci2 = Ci / 2;
    for (int t = blockIdx.x * warps_per_block + warp; t < N;
         t += gridDim.x * warps_per_block) {
        const int* nb = idx + (size_t)t * V;
        float acc = 0.f;
        for (int k = 0; k < V; k++) {
            const __half2* xr = (const __half2*)(x + (size_t)nb[k] * Ci);
            const __half* wk = sw + ((size_t)co * V + k) * Ci;
            for (int c = 0; c < Ci2; c++) {
                float2 xv = __half22float2(xr[c]);
                acc += xv.x * __half2float(wk[2 * c])
                     + xv.y * __half2float(wk[2 * c + 1]);
            }
        }
        out[(size_t)t * CO + co] = acc;
    }
}

// v3: cooperative smem staging — the warp gathers each neighbor row ONCE
// (coalesced Ci-half read) into smem, then every lane FMAs its own output
// channel. v1/v2 had every lane re-read the same global row (32x redundant
// L2 traffic). Weights stay in GLOBAL f16 (Co,V,Ci): they are tiny vs the
// activations and L2-resident across all N rows, so staging them per warp
// would only waste smem (at Ci=512 a 32-wide tile is 884KB). Co>32 tiles
// the output channels in 32-wide passes reusing the staged activations.
// smem = warps_per_block * 27 * Ci halves; wpb chosen to fit 99KB.
__global__ void submconv_fused_v3(const __half* __restrict__ x,
                                  const int* __restrict__ idx,
                                  const __half* __restrict__ w16,
                                  float* __restrict__ out,
                                  int N, int Ci, int V, int Co) {
    extern __shared__ __half sx[];   // wpb * V * Ci halves
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int wpb = blockDim.x / 32;
    __half* myx = sx + (size_t)warp * V * Ci;
    const int Ci2 = Ci / 2;
    for (int t = blockIdx.x * wpb + warp; t < N;
         t += gridDim.x * wpb) {
        const int* nb = idx + (size_t)t * V;
        // gather: lanes cooperatively load each neighbor row (Ci may
        // exceed 64 halves = 32 half2, so loop with a 32-lane stride)
        for (int k = 0; k < V; k++) {
            const __half2* xr = (const __half2*)(x + (size_t)nb[k] * Ci);
            for (int j = lane; j < Ci2; j += 32)
                ((__half2*)myx)[(size_t)k * Ci2 + j] = xr[j];
        }
        __syncwarp();
        for (int co0 = 0; co0 < Co; co0 += 32) {
            const int tile = Co - co0 < 32 ? Co - co0 : 32;
            float acc = 0.f;
            if (lane < tile) {
                const __half* wk = w16 + (size_t)(co0 + lane) * V * Ci;
                for (int k = 0; k < V; k++) {
                    const __half2* xr = (const __half2*)(myx + (size_t)k * Ci);
                    const __half2* wr = (const __half2*)(wk + (size_t)k * Ci);
                    for (int c = 0; c < Ci2; c++) {
                        float2 xv = __half22float2(xr[c]);
                        float2 wv = __half22float2(wr[c]);
                        acc += xv.x * wv.x + xv.y * wv.y;
                    }
                }
                out[(size_t)t * Co + co0 + lane] = acc;
            }
            __syncwarp();
        }
    }
}

// v4: block-resident weight tile + warp-per-row gather. v3 read weights
// from global per lane per row (27*Ci*32 halves x N rows = hundreds of GB
// of L2 traffic). Here a (V, 32, 32) f16 weight CHUNK is staged in smem
// and reused by every row the block processes; each warp gathers its
// row's 27 neighbors cooperatively into its own smem slice, then lane=co
// FMAs from smem (x broadcast, w conflict-free). Both the input-channel
// dim (CI>32) and the output-channel dim (Co>32) are tiled in 32-wide
// chunks so the smem footprint is CI-independent: 27*32*32 (weights) +
// wpb*27*32 (activations) halves = 69KB at 8 warps. Accumulators persist
// across input chunks in registers; activations re-gathered per chunk
// (the x tensor is L2-resident, weights are not re-read from global).
template <int CI>
__global__ void submconv_fused_v4(const __half* __restrict__ x,
                                  const int* __restrict__ idx,
                                  const float* __restrict__ w,
                                  float* __restrict__ out,
                                  int N, int V, int Co) {
    extern __shared__ __half smem[];
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int wpb = blockDim.x / 32;
    __half* sw = smem;                          // [k][cc][co] f16 chunk
    __half* sx = smem + (size_t)V * 32 * 32     // per-warp gathered chunk
               + (size_t)warp * V * 32;
    for (int t = blockIdx.x * wpb + warp; t < N;
         t += gridDim.x * wpb) {
        const int* nb = idx + (size_t)t * V;
        for (int co0 = 0; co0 < Co; co0 += 32) {
            float acc = 0.f;                    // fresh per output tile
            for (int ci0 = 0; ci0 < CI; ci0 += 32) {
                // stage weight chunk: global (Co,V,Ci) f32 -> [k][cc][co]
                for (int i = threadIdx.x; i < V * 32 * 32; i += blockDim.x) {
                    const int co = i % 32, cc = (i / 32) % 32,
                              k = i / (32 * 32);
                    sw[i] = __float2half(
                        w[((size_t)(co0 + co) * V + k) * CI + ci0 + cc]);
                }
                __syncthreads();
                // gather the chunk's 32 channels of each neighbor row
                // (16 half2 per row; ALL lanes participate uniformly)
                for (int k = 0; k < V; k++) {
                    const __half2* xr =
                        (const __half2*)(x + (size_t)nb[k] * CI + ci0);
                    if (lane < 16)
                        ((__half2*)sx)[(size_t)k * 16 + lane] = xr[lane];
                }
                __syncwarp();
                if (lane < Co - co0) {
                    for (int k = 0; k < V; k++) {
                        const __half2* xr =
                            (const __half2*)(sx + (size_t)k * 32);
                        const __half* wk = sw + (size_t)k * 32 * 32 + lane;
                        for (int c = 0; c < 16; c++) {
                            float2 xv = __half22float2(xr[c]);
                            acc += xv.x * __half2float(wk[(size_t)(2 * c) * 32])
                                 + xv.y * __half2float(wk[(size_t)(2 * c + 1) * 32]);
                        }
                    }
                }
                __syncthreads();
            }
            if (lane < Co - co0) out[(size_t)t * Co + co0 + lane] = acc;
        }
    }
}

// v5: v4 with the two serializations removed:
//  (1) weight chunks staged ONCE per (co-tile, ci-chunk) OUTSIDE the row
//      loop (v4 restaged 27KB from global + 2 __syncthreads PER ROW);
//  (2) all 27 neighbor gathers issued before the FMA phase (v4 alternated
//      gather/FMA per k, serializing on global-load latency).
// Accumulators for the wpb in-flight rows live in registers across
// ci-chunks. Grid capped so each block processes many rows (amortizes
// the one-time weight staging). smem same as v4 (69KB at 8 warps).
template <int CI>
__global__ void submconv_fused_v5(const __half* __restrict__ x,
                                  const int* __restrict__ idx,
                                  const float* __restrict__ w,
                                  float* __restrict__ out,
                                  int N, int V, int Co) {
    extern __shared__ __half smem[];
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int wpb = blockDim.x / 32;
    __half* sw = smem;                          // [k][cc][co] f16 chunk
    __half* sx = smem + (size_t)V * 32 * 32     // per-warp gathered chunk
               + (size_t)warp * V * 32;
    const int t0 = blockIdx.x * wpb + warp;
    const int tstride = gridDim.x * wpb;
    // single co-tile fast path (Co<=32: level 0, the dominant cost): the
    // weight chunk is staged once per ci-chunk for ALL rows; multi-tile
    // Co restages per row (deeper levels have few rows, staging is cheap).
    if (Co <= 32) {
        for (int ci0 = 0; ci0 < CI; ci0 += 32) {
            for (int i = threadIdx.x; i < V * 32 * 32; i += blockDim.x) {
                const int co = i % 32, cc = (i / 32) % 32, k = i / (32 * 32);
                sw[i] = __float2half(
                    w[((size_t)co * V + k) * CI + ci0 + cc]);
            }
            __syncthreads();
            for (int t = t0; t < N; t += tstride) {
                const int* nb = idx + (size_t)t * V;
                for (int k = 0; k < V; k++) {
                    const __half2* xr =
                        (const __half2*)(x + (size_t)nb[k] * CI + ci0);
                    if (lane < 16)
                        ((__half2*)sx)[(size_t)k * 16 + lane] = xr[lane];
                }
                __syncwarp();
                float a = 0.f;
                if (lane < Co) {
                    for (int k = 0; k < V; k++) {
                        const __half2* xr =
                            (const __half2*)(sx + (size_t)k * 32);
                        const __half* wk = sw + (size_t)k * 32 * 32 + lane;
                        for (int c = 0; c < 16; c++) {
                            float2 xv = __half22float2(xr[c]);
                            a += xv.x * __half2float(wk[(size_t)(2 * c) * 32])
                               + xv.y * __half2float(wk[(size_t)(2 * c + 1) * 32]);
                        }
                    }
                }
                // ci-chunks accumulate via global read-modify-write is NOT
                // used: instead keep partial sums in smem per warp lane
                if (lane < Co) {
                    if (ci0 == 0) out[(size_t)t * Co + lane] = a;
                    else out[(size_t)t * Co + lane] += a;
                }
                __syncwarp();
            }
            __syncthreads();
        }
        return;
    }
    for (int t = t0; t < N; t += tstride) {
        const int* nb = idx + (size_t)t * V;
        for (int co0 = 0; co0 < Co; co0 += 32) {
            float acc = 0.f;
            for (int ci0 = 0; ci0 < CI; ci0 += 32) {
                for (int i = threadIdx.x; i < V * 32 * 32; i += blockDim.x) {
                    const int co = i % 32, cc = (i / 32) % 32,
                              k = i / (32 * 32);
                    sw[i] = __float2half(
                        w[((size_t)(co0 + co) * V + k) * CI + ci0 + cc]);
                }
                __syncthreads();
                for (int k = 0; k < V; k++) {
                    const __half2* xr =
                        (const __half2*)(x + (size_t)nb[k] * CI + ci0);
                    if (lane < 16)
                        ((__half2*)sx)[(size_t)k * 16 + lane] = xr[lane];
                }
                __syncwarp();
                if (lane < Co - co0) {
                    for (int k = 0; k < V; k++) {
                        const __half2* xr =
                            (const __half2*)(sx + (size_t)k * 32);
                        const __half* wk = sw + (size_t)k * 32 * 32 + lane;
                        for (int c = 0; c < 16; c++) {
                            float2 xv = __half22float2(xr[c]);
                            acc += xv.x * __half2float(wk[(size_t)(2 * c) * 32])
                                 + xv.y * __half2float(wk[(size_t)(2 * c + 1) * 32]);
                        }
                    }
                }
                __syncthreads();
            }
            if (lane < Co - co0) out[(size_t)t * Co + co0 + lane] = acc;
        }
    }
}

// v6: v5's fast path generalized to ALL Co (the Co<=32 branch was an
// artificial restriction) + three staging fixes:
//  (1) co-tile outer / ci-chunk / stage ONCE / row loop inner — v5's
//      generic path restaged every chunk PER ROW (lvl4: 256 chunks x
//      54KB = 14MB global traffic per row);
//  (2) coalesced staging: cc fastest matches the global (Co,V,Ci)
//      contiguity (v5 had co fastest -> stride V*CI*4B, 8x sector
//      amplification); smem write stride 32 halves = 2-way bank conflict;
//  (3) weights pre-converted to f16 once (static across the refiner's
//      iterations in production) — halves staging traffic, no per-chunk
//      __float2half. Empty blocks exit before staging.
// Cross-ci-chunk accumulation via out RMW is race-free: warps own
// disjoint rows and iterate chunks sequentially. smem same 69KB.
template <int CI>
__global__ void submconv_fused_v6(const __half* __restrict__ x,
                                  const int* __restrict__ idx,
                                  const __half* __restrict__ w16,
                                  float* __restrict__ out,
                                  int N, int V, int Co) {
    extern __shared__ __half smem[];
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int wpb = blockDim.x / 32;
    __half* sw = smem;                          // [k][cc][co] f16 chunk
    __half* sx = smem + (size_t)V * 32 * 32     // per-warp gathered chunk
               + (size_t)warp * V * 32;
    const int t0 = blockIdx.x * wpb + warp;
    const int tstride = gridDim.x * wpb;
    if (blockIdx.x * wpb >= N) return;          // no rows -> no staging
    for (int co0 = 0; co0 < Co; co0 += 32) {
        const int tile = Co - co0 < 32 ? Co - co0 : 32;
        for (int ci0 = 0; ci0 < CI; ci0 += 32) {
            // stage once per (co-tile, ci-chunk), coalesced global read
            for (int i = threadIdx.x; i < V * 32 * 32; i += blockDim.x) {
                const int cc = i % 32, co = (i / 32) % 32,
                          k = i / (32 * 32);
                sw[(size_t)k * 1024 + cc * 32 + co] =
                    w16[((size_t)(co0 + co) * V + k) * CI + ci0 + cc];
            }
            __syncthreads();
            for (int t = t0; t < N; t += tstride) {
                const int* nb = idx + (size_t)t * V;
                for (int k = 0; k < V; k++) {
                    const __half2* xr =
                        (const __half2*)(x + (size_t)nb[k] * CI + ci0);
                    if (lane < 16)
                        ((__half2*)sx)[(size_t)k * 16 + lane] = xr[lane];
                }
                __syncwarp();
                float a = 0.f;
                if (lane < tile) {
                    for (int k = 0; k < V; k++) {
                        const __half2* xr =
                            (const __half2*)(sx + (size_t)k * 32);
                        const __half* wk = sw + (size_t)k * 32 * 32 + lane;
                        for (int c = 0; c < 16; c++) {
                            float2 xv = __half22float2(xr[c]);
                            a += xv.x * __half2float(wk[(size_t)(2 * c) * 32])
                               + xv.y * __half2float(wk[(size_t)(2 * c + 1) * 32]);
                        }
                    }
                    if (ci0 == 0) out[(size_t)t * Co + co0 + lane] = a;
                    else out[(size_t)t * Co + co0 + lane] += a;
                }
                __syncwarp();
            }
            __syncthreads();
        }
    }
}

// v7: k-outer / row-batch-inner. v6 converts every smem weight half to
// float PER ROW (864 CVT per lane per row); weights are static, so hoist
// the k loop outside a batch of R rows: convert 32 weights into REGISTERS
// once per (chunk, k, batch), then FMA R rows against them (x broadcast
// from smem, no weight LDS in the FMA loop). Warp owns a CONTIGUOUS row
// span (level-0 neighbors overlap across adjacent rows -> L2 locality).
// smem: sw 27*32*32 f16 + per-warp sx R*32 f16 (one k at a time) = 58KB.
// Registers: wr[32] + acc[R] ~ 60/thread. Deep levels stay on ggml cuBLAS
// (compute-bound there: identical 14.5 GFLOP/conv at every level, tensor
// cores win once im2col traffic shrinks) — hybrid dispatch is the design.
template <int CI, int R>
__global__ void submconv_fused_v7(const __half* __restrict__ x,
                                  const int* __restrict__ idx,
                                  const __half* __restrict__ w16,
                                  float* __restrict__ out,
                                  int N, int V, int Co) {
    extern __shared__ __half smem[];
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int wpb = blockDim.x / 32;
    __half* sw = smem;                          // [k][cc][co] f16 chunk
    __half* sx = smem + (size_t)V * 32 * 32     // per-warp [R][32] acts
               + (size_t)warp * R * 32;
    const int nwarps = gridDim.x * wpb;
    const int wid = blockIdx.x * wpb + warp;
    const int rpw = (N + nwarps - 1) / nwarps;  // rows per warp
    const int tbeg = wid * rpw;
    if (tbeg >= N) return;
    const int tend = min(tbeg + rpw, N);
    for (int co0 = 0; co0 < Co; co0 += 32) {
        const int tile = Co - co0 < 32 ? Co - co0 : 32;
        for (int ci0 = 0; ci0 < CI; ci0 += 32) {
            for (int i = threadIdx.x; i < V * 32 * 32; i += blockDim.x) {
                const int cc = i % 32, co = (i / 32) % 32,
                          k = i / (32 * 32);
                sw[(size_t)k * 1024 + cc * 32 + co] =
                    w16[((size_t)(co0 + co) * V + k) * CI + ci0 + cc];
            }
            __syncthreads();
            for (int tb = tbeg; tb < tend; tb += R) {
                const int rows = min(R, tend - tb);
                float acc[R];
                #pragma unroll
                for (int r = 0; r < R; r++) acc[r] = 0.f;
                for (int k = 0; k < V; k++) {
                    // gather R rows' k-th neighbor chunk (R*16 half2)
                    for (int j = lane; j < R * 16; j += 32) {
                        const int r = j >> 4, c2 = j & 15;
                        if (r < rows) {
                            const int nb = idx[(size_t)(tb + r) * V + k];
                            const __half2* xr = (const __half2*)(
                                x + (size_t)nb * CI + ci0);
                            ((__half2*)sx)[(size_t)r * 16 + c2] = xr[c2];
                        }
                    }
                    __syncwarp();
                    // convert this k's 32 weights ONCE into registers
                    float wr[32];
                    #pragma unroll
                    for (int c = 0; c < 32; c++)
                        wr[c] = __half2float(
                            sw[(size_t)k * 1024 + c * 32 + lane]);
                    if (lane < tile) {
                        #pragma unroll
                        for (int r = 0; r < R; r++) {
                            if (r >= rows) break;
                            const __half2* xr = (const __half2*)(sx + r * 32);
                            #pragma unroll
                            for (int c = 0; c < 16; c++) {
                                float2 xv = __half22float2(xr[c]);
                                acc[r] += xv.x * wr[2 * c]
                                        + xv.y * wr[2 * c + 1];
                            }
                        }
                    }
                    __syncwarp();
                }
                if (lane < tile) {
                    for (int r = 0; r < rows; r++) {
                        float* o = out + (size_t)(tb + r) * Co + co0 + lane;
                        if (ci0 == 0) *o = acc[r];
                        else *o += acc[r];
                    }
                }
            }
            __syncthreads();
        }
    }
}

// v8: v7 with the weight chunk staged in TWO k-halves (KH=14 + 13).
// v7's 27*32*32 f16 weight tile (54KB) + 4KB acts = 58KB smem fits only
// ONE block per sm_89 SM (100KB) -> 8 warps/SM, poor gather-latency
// hiding. Halving the staged k range drops smem to 14*32*32*2 + 4KB =
// 32KB -> 3 blocks/SM (24 warps). The k sequence per output element is
// UNCHANGED (0..13 then 14..26, same c order inside each k): the half-1
// partial is stored to out (f32, exact) and loaded back as the acc seed
// for half 2, so every fp add happens in the identical order -> v8 is
// BIT-EXACT vs v7 (verified below). Costs one extra out write+read per
// ci-chunk (lvl0: ~134MB/conv, ~0.1ms at 1TB/s) — traded for 3x occupancy.
// Row spans stay contiguous and the dead-row suffix logic is untouched.
template <int CI, int R>
__global__ void submconv_fused_v8(const __half* __restrict__ x,
                                  const int* __restrict__ idx,
                                  const __half* __restrict__ w16,
                                  float* __restrict__ out,
                                  int N, int V, int Co) {
    extern __shared__ __half smem[];
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int wpb = blockDim.x / 32;
    const int KH = (V + 1) / 2;                 // 14 of 27
    __half* sw = smem;                          // [k<KH][cc][co] f16 half
    __half* sx = smem + (size_t)KH * 32 * 32    // per-warp [R][32] acts
               + (size_t)warp * R * 32;
    const int nwarps = gridDim.x * wpb;
    const int wid = blockIdx.x * wpb + warp;
    const int rpw = (N + nwarps - 1) / nwarps;
    const int tbeg = wid * rpw;
    if (tbeg >= N) return;
    const int tend = min(tbeg + rpw, N);
    for (int co0 = 0; co0 < Co; co0 += 32) {
        const int tile = Co - co0 < 32 ? Co - co0 : 32;
        for (int ci0 = 0; ci0 < CI; ci0 += 32) {
            for (int half = 0; half < 2; half++) {
                const int kb = half * KH;
                const int ke = min(kb + KH, V);
                const int kn = ke - kb;
                for (int i = threadIdx.x; i < kn * 32 * 32; i += blockDim.x) {
                    const int cc = i % 32, co = (i / 32) % 32,
                              k = i / (32 * 32);
                    sw[(size_t)k * 1024 + cc * 32 + co] =
                        w16[((size_t)(co0 + co) * V + (kb + k)) * CI + ci0 + cc];
                }
                __syncthreads();
                for (int tb = tbeg; tb < tend; tb += R) {
                    const int rows = min(R, tend - tb);
                    float acc[R];
                    if (half == 0) {
                        #pragma unroll
                        for (int r = 0; r < R; r++) acc[r] = 0.f;
                    } else if (lane < tile) {
                        // seed with the exact f32 partial from half 1
                        #pragma unroll
                        for (int r = 0; r < R; r++)
                            acc[r] = out[(size_t)(tb + r) * Co + co0 + lane];
                    }
                    for (int k = 0; k < kn; k++) {
                        for (int j = lane; j < R * 16; j += 32) {
                            const int r = j >> 4, c2 = j & 15;
                            if (r < rows) {
                                const int nb = idx[(size_t)(tb + r) * V + kb + k];
                                if (nb == N) {
                                    ((__half2*)sx)[(size_t)r * 16 + c2] =
                                        __float2half2_rn(0.f);
                                } else {
                                    const __half2* xr = (const __half2*)(
                                        x + (size_t)nb * CI + ci0);
                                    ((__half2*)sx)[(size_t)r * 16 + c2] = xr[c2];
                                }
                            }
                        }
                        __syncwarp();
                        float wr[32];
                        #pragma unroll
                        for (int c = 0; c < 32; c++)
                            wr[c] = __half2float(
                                sw[(size_t)k * 1024 + c * 32 + lane]);
                        if (lane < tile) {
                            #pragma unroll
                            for (int r = 0; r < R; r++) {
                                if (r >= rows) break;
                                const __half2* xr = (const __half2*)(sx + r * 32);
                                #pragma unroll
                                for (int c = 0; c < 16; c++) {
                                    float2 xv = __half22float2(xr[c]);
                                    acc[r] += xv.x * wr[2 * c]
                                            + xv.y * wr[2 * c + 1];
                                }
                            }
                        }
                        __syncwarp();
                    }
                    if (lane < tile) {
                        for (int r = 0; r < rows; r++) {
                            float* o = out + (size_t)(tb + r) * Co + co0 + lane;
                            // half 1's acc already contains the seeded
                            // partial -> ASSIGN (+= would double-count)
                            if (half == 1 || ci0 == 0) *o = acc[r];
                            else *o += acc[r];
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// v9 (lev7): tensor-core fused gather+GEMM. mma.sync.m16n8k16 f16xf16->f32,
// BM=64 BN=64 BK=32, 8 warps (4x2), warp tile 16x32. The 27-neighbor gather
// happens INSIDE the K loop straight into smem — no materialized im2col
// (the deep-level bottleneck: get_rows writes 27*C*N f16 then cuBLAS
// re-reads it). K = 27*Ci with Ci%32==0, so every BK=32 step stays inside
// ONE neighbor k: row t gathers x[idx[t*27+k], ci0..ci0+32). B smem is
// [co][kk] (n-major, BN rows) so ldmatrix.x2 NON-trans yields the mma B
// fragment directly (probe-verified: tests/tc_probe.cu one-hot sweep 0 bad;
// the [kk][co]+ldmatrix.trans variant silently scrambled the k halves).
// Sentinel idx==N reads the zero row of the augmented input (x has N+1
// rows, row N zeroed — same contract as the ggml concat path).
// Double-buffered smem staging; ALL smem addressing in half2 units.
// Layout contract (iron rule #4): x (N,Ci) row-major f16; idx flat
// [t*27+k] i32; w16 flat [(co*27+k)*Ci+c] f16 == (Co,V,Ci); out (N,Co)
// row-major f32 == ggml {Co,N} ne0-fastest.
// ---------------------------------------------------------------------------
#define MMA_M16N8K16(acc, a, b) \
    asm volatile( \
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 " \
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" \
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) \
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), \
          "r"(b[0]), "r"(b[1]))

__device__ __forceinline__ unsigned smem_u32(const void* p) {
    return (unsigned)__cvta_generic_to_shared(p);
}

template <int CI>
__global__ void __launch_bounds__(256) submconv_fused_v9(
        const __half* __restrict__ x, const int* __restrict__ idx,
        const __half* __restrict__ w16, float* __restrict__ out,
        int N, int Co) {
    constexpr int BM = 64, BN = 64, BK = 32, PAD = 8;
    constexpr int AS2 = (BK + PAD) / 2;   // A smem row stride (half2)
    constexpr int BS2 = (BN + PAD) / 2;   // B smem row stride (half2)
    extern __shared__ __half2 smem9[];   // distinct name: extern shared is
    __half2* sA[2] = { smem9, smem9 + BM * AS2 };   // one symbol per type
    __half2* sB[2] = { smem9 + 2 * BM * AS2,
                       smem9 + 2 * BM * AS2 + BN * BS2 };
    const int tid = threadIdx.x;
    const int warp = tid / 32, lane = tid % 32;
    const int wm = warp / 2, wn = warp % 2;   // warp tile: 16 rows x 32 co
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int K = 27 * CI;
    const int nsteps = K / BK;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;

    // stage one BK step: A = gathered activations, B = weights [co][kk]
    auto stage = [&](int step, int buf) {
        const int k = step / (CI / BK);       // neighbor index 0..26
        const int ci0 = (step % (CI / BK)) * BK;
        __half2* A = sA[buf];
        __half2* B = sB[buf];
        #pragma unroll
        for (int i = tid; i < BM * BK / 2; i += 256) {
            const int r = i / (BK / 2), c2 = i % (BK / 2);
            const int t = m0 + r;
            __half2 v = __float2half2_rn(0.f);
            if (t < N) {
                const int nb = idx[(size_t)t * 27 + k];
                v = ((const __half2*)(x + (size_t)nb * CI + ci0))[c2];
            }
            A[r * AS2 + c2] = v;
        }
        #pragma unroll
        for (int i = tid; i < BN * BK / 2; i += 256) {
            const int co = i / (BK / 2), c2 = i % (BK / 2);
            const int cc = n0 + co;
            __half2 v = __float2half2_rn(0.f);
            if (cc < Co)
                v = ((const __half2*)(w16 + ((size_t)cc * 27 + k) * CI
                                      + ci0))[c2];
            B[co * BS2 + c2] = v;
        }
    };

    stage(0, 0);
    __syncthreads();
    for (int s = 0; s < nsteps; s++) {
        const int buf = s & 1;
        if (s + 1 < nsteps) stage(s + 1, buf ^ 1);
        const __half2* A = sA[buf];
        const __half2* B = sB[buf];
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            unsigned a[4];
            const unsigned ar = smem_u32(A + (wm * 16 + lane % 16) * AS2
                                         + kk / 2 + (lane / 16) * 4);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                         "{%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                         : "r"(ar));
            #pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                // B smem [n][k]: ldmatrix.x2 NON-trans. lanes 0-7 address
                // rows n0..n0+7 at col kk (-> b0 = k0-7), lanes 8-15 the
                // same rows at col kk+8 (-> b1 = k8-15).
                unsigned b[2];
                const unsigned br = smem_u32(
                    B + (wn * 32 + nt * 8 + lane % 8) * BS2
                    + kk / 2 + (lane / 8) * 4);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 "
                             "{%0,%1}, [%2];\n"
                             : "=r"(b[0]), "=r"(b[1]) : "r"(br));
                MMA_M16N8K16(acc[nt], a, b);
            }
        }
        __syncthreads();
    }
    // epilogue: mma m16n8 c-fragment -> out (N,Co) row-major f32
    const int r0 = m0 + wm * 16 + lane / 4;
    const int c0 = n0 + wn * 32 + (lane % 4) * 2;
    #pragma unroll
    for (int nt = 0; nt < 4; nt++) {
        if (r0 < N && c0 + nt * 8 + 1 < Co) {
            float* o = out + (size_t)r0 * Co + c0 + nt * 8;
            o[0] = acc[nt][0]; o[1] = acc[nt][1];
            o[(size_t)8 * Co + 0] = acc[nt][2];
            o[(size_t)8 * Co + 1] = acc[nt][3];
        }
    }
}

// v10: v9 with BM=128 (8 warps 4x2, warp tile 32x32 = 2x2 mma tiles).
// v9's BM=64 gives only 8 warps/SM at the deep levels (1 block/SM, 23.5KB
// smem) — the synchronous gather's global latency is poorly hidden and
// cuBLAS (cp.async pipeline, high occupancy) wins 2-5x. BM=128 doubles
// the rows per weight load and the in-flight gathers per block; smem
// 32.5KB -> 3 blocks/SM (24 warps). Same probe-verified fragment layout.
template <int CI>
__global__ void __launch_bounds__(256) submconv_fused_v10(
        const __half* __restrict__ x, const int* __restrict__ idx,
        const __half* __restrict__ w16, float* __restrict__ out,
        int N, int Co) {
    constexpr int BM = 128, BN = 64, BK = 32, PAD = 8;
    constexpr int AS2 = (BK + PAD) / 2;
    constexpr int BS2 = (BN + PAD) / 2;
    extern __shared__ __half2 smem10[];
    __half2* sA[2] = { smem10, smem10 + BM * AS2 };
    __half2* sB[2] = { smem10 + 2 * BM * AS2,
                       smem10 + 2 * BM * AS2 + BN * BS2 };
    const int tid = threadIdx.x;
    const int warp = tid / 32, lane = tid % 32;
    const int wm = warp / 2, wn = warp % 2;   // warp tile: 32 rows x 32 co
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int K = 27 * CI;
    const int nsteps = K / BK;
    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; mi++)
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) acc[mi][i][j] = 0.f;
    auto stage = [&](int step, int buf) {
        const int k = step / (CI / BK);
        const int ci0 = (step % (CI / BK)) * BK;
        __half2* A = sA[buf];
        __half2* B = sB[buf];
        #pragma unroll
        for (int i = tid; i < BM * BK / 2; i += 256) {
            const int r = i / (BK / 2), c2 = i % (BK / 2);
            const int t = m0 + r;
            __half2 v = __float2half2_rn(0.f);
            if (t < N) {
                const int nb = idx[(size_t)t * 27 + k];
                v = ((const __half2*)(x + (size_t)nb * CI + ci0))[c2];
            }
            A[r * AS2 + c2] = v;
        }
        #pragma unroll
        for (int i = tid; i < BN * BK / 2; i += 256) {
            const int co = i / (BK / 2), c2 = i % (BK / 2);
            const int cc = n0 + co;
            __half2 v = __float2half2_rn(0.f);
            if (cc < Co)
                v = ((const __half2*)(w16 + ((size_t)cc * 27 + k) * CI
                                      + ci0))[c2];
            B[co * BS2 + c2] = v;
        }
    };
    stage(0, 0);
    __syncthreads();
    for (int s = 0; s < nsteps; s++) {
        const int buf = s & 1;
        if (s + 1 < nsteps) stage(s + 1, buf ^ 1);
        const __half2* A = sA[buf];
        const __half2* B = sB[buf];
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            unsigned a[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                const unsigned ar = smem_u32(
                    A + (wm * 32 + mi * 16 + lane % 16) * AS2
                    + kk / 2 + (lane / 16) * 4);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                             "{%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a[mi][0]), "=r"(a[mi][1]),
                               "=r"(a[mi][2]), "=r"(a[mi][3])
                             : "r"(ar));
            }
            #pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                unsigned b[2];
                const unsigned br = smem_u32(
                    B + (wn * 32 + nt * 8 + lane % 8) * BS2
                    + kk / 2 + (lane / 8) * 4);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 "
                             "{%0,%1}, [%2];\n"
                             : "=r"(b[0]), "=r"(b[1]) : "r"(br));
                MMA_M16N8K16(acc[0][nt], a[0], b);
                MMA_M16N8K16(acc[1][nt], a[1], b);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        const int r0 = m0 + wm * 32 + mi * 16 + lane / 4;
        const int c0 = n0 + wn * 32 + (lane % 4) * 2;
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            if (r0 < N && c0 + nt * 8 + 1 < Co) {
                float* o = out + (size_t)r0 * Co + c0 + nt * 8;
                o[0] = acc[mi][nt][0]; o[1] = acc[mi][nt][1];
                o[(size_t)8 * Co + 0] = acc[mi][nt][2];
                o[(size_t)8 * Co + 1] = acc[mi][nt][3];
            }
        }
    }
}

// v11: warp-autonomous fused gather+GEMM. Each warp owns 16 output rows
// for ALL Co (no block tiling, NO __syncthreads): the v9/v10 block-wide
// staging serializes all 8 warps on the slowest gather every BK step
// (BENCH_NOGATHER probe: even all-L2 idx loses 2-5x to cuBLAS -> the
// barrier structure, not DRAM randomness, is the bottleneck). Here every
// warp pipelines its OWN gather with cp.async 16B (one row per lane,
// double-buffered, 20KB smem/block -> 4 blocks/SM) against its mma stream.
// B fragments load DIRECTLY from global w16 (weights are L2-resident:
// 27*Ci*Co*2B <= 14MB < 72MB L2; per-lane 4B loads at even offsets) —
// staging them per warp would cost 9KB/warp of smem and kill occupancy.
// Same probe-verified mma fragment layouts as v9.
template <int CI>
__global__ void __launch_bounds__(256) submconv_fused_v11(
        const __half* __restrict__ x, const int* __restrict__ idx,
        const __half* __restrict__ w16, float* __restrict__ out,
        int N, int Co) {
    constexpr int BK = 32, PAD = 8;
    constexpr int AS2 = (BK + PAD) / 2;      // 20 half2 per A row
    extern __shared__ __half2 smem11[];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __half2* wA = smem11 + (size_t)warp * 2 * 16 * AS2;
    const int t0 = (blockIdx.x * 8 + warp) * 16;
    if (t0 >= N) return;
    const int K = 27 * CI;
    const int nsteps = K / BK;
    // ROOT CAUSE of the co>=32 half-zero saga: mma m16n8k16 yields EIGHT
    // columns; 4 ntt tiles = 32 cols per nt, NOT 64. (Co+63)/64 with a
    // 64-stride left the upper half of every Co>=64 output unwritten
    // (lvl0 Co=32 "worked", CI>=64 all half-zero; 6 false hypotheses).
    const int ntiles = (Co + 31) / 32;
    float acc[4][4];

    // cp.async one BK step of A rows for this warp. Row width BK=32
    // halves = 64B = FOUR 16B cp.async chunks (the first version copied
    // only one chunk/row -> 3/4 of every row uninitialized, rel 2-5).
    // 16 rows x 4 chunks = 64 chunks = 2 per lane; j = r*4 + h.
    auto issue = [&](int step, int buf) {
        const int k = step / (CI / BK);
        const int ci0 = (step % (CI / BK)) * BK;
        __half2* A = wA + buf * 16 * AS2;
        #pragma unroll
        for (int j = lane; j < 64; j += 32) {
            const int r = j / 4, h = j % 4;
            const int t = t0 + r;
            unsigned dst = smem_u32(A + r * AS2 + h * 4);
            if (t < N) {
                const int nb = idx[(size_t)t * 27 + k];
                const void* src = x + (size_t)nb * CI + ci0 + h * 8;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16, 16;\n"
                             :: "r"(dst), "l"(src));
            } else {
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16, 0;\n"
                             :: "r"(dst), "l"(x));
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    for (int nt = 0; nt < ntiles; nt++) {
        const int n0 = nt * 32;
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
        issue(0, 0);
        for (int s = 0; s < nsteps; s++) {
            const int buf = s & 1;
            if (s + 1 < nsteps) {
                issue(s + 1, buf ^ 1);
                asm volatile("cp.async.wait_group 1;\n");
            } else {
                // last step: nothing else in flight — wait_group 1 would
                // allow THIS step's group to stay pending (race: ldmatrix
                // reads A before the copy lands)
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncwarp();
            const int k = s / (CI / BK);
            const int ci0 = (s % (CI / BK)) * BK;
            const __half2* A = wA + buf * 16 * AS2;
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                unsigned a[4];
                const unsigned ar = smem_u32(A + (lane % 16) * AS2
                                             + kk / 2 + (lane / 16) * 4);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                             "{%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                             : "r"(ar));
                #pragma unroll
                for (int ntt = 0; ntt < 4; ntt++) {
                    // B fragment straight from L2: lane holds
                    // w[co=n0+ntt*8+lane/4][k][ci0+kk+(lane%4)*2 +{0,1}]
                    // in b0 and +8 in b1 (4B-aligned: every offset even)
                    unsigned b[2] = {0u, 0u};
                    const int co = n0 + ntt * 8 + lane / 4;
                    if (co < Co) {
                        const __half* wp = w16 + ((size_t)co * 27 + k) * CI
                                           + ci0 + kk + (lane % 4) * 2;
                        b[0] = *(const unsigned*)wp;
                        b[1] = *(const unsigned*)(wp + 8);
                    }
                    MMA_M16N8K16(acc[ntt], a, b);
                }
            }
            __syncwarp();
        }
        asm volatile("cp.async.wait_group 0;\n");
        const int r0 = t0 + lane / 4;
        const int c0 = n0 + (lane % 4) * 2;
        #pragma unroll
        for (int ntt = 0; ntt < 4; ntt++) {
            if (r0 < N && c0 + ntt * 8 + 1 < Co) {
                float* o = out + (size_t)r0 * Co + c0 + ntt * 8;
                o[0] = acc[ntt][0]; o[1] = acc[ntt][1];
                o[(size_t)8 * Co + 0] = acc[ntt][2];
                o[(size_t)8 * Co + 1] = acc[ntt][3];
            }
        }
    }
}

// v12: v11 with K-OUTER / co-INNER. v11's ntiles-outer loop re-gathers
// the SAME A rows once per 64-co tile (x8 at lvl4) — the deep-level
// killer. Here A is gathered ONCE per BK step and every co tile consumes
// it from smem; B stays direct-from-L2. acc[NT][4][4] registers persist
// across the whole K loop (NT=8 -> 128 acc regs/thread, the deep-level
// trade: fewer in-flight warps but zero redundant gather). Same
// probe-verified fragment layouts and cp.async row-chunk scheme as v11.
template <int CI, int NT>
__global__ void __launch_bounds__(256) submconv_fused_v12(
        const __half* __restrict__ x, const int* __restrict__ idx,
        const __half* __restrict__ w16, float* __restrict__ out,
        int N, int Co) {
    constexpr int BK = 32, PAD = 8;
    constexpr int AS2 = (BK + PAD) / 2;
    extern __shared__ __half2 smem12[];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __half2* wA = smem12 + (size_t)warp * 2 * 16 * AS2;
    const int t0 = (blockIdx.x * 8 + warp) * 16;
    if (t0 >= N) return;
    const int K = 27 * CI;
    const int nsteps = K / BK;
    float acc[NT][4][4];
    #pragma unroll
    for (int nt = 0; nt < NT; nt++)
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) acc[nt][i][j] = 0.f;
    auto issue = [&](int step, int buf) {
        const int k = step / (CI / BK);
        const int ci0 = (step % (CI / BK)) * BK;
        __half2* A = wA + buf * 16 * AS2;
        #pragma unroll
        for (int j = lane; j < 64; j += 32) {
            const int r = j / 4, h = j % 4;
            const int t = t0 + r;
            unsigned dst = smem_u32(A + r * AS2 + h * 4);
            if (t < N) {
                const int nb = idx[(size_t)t * 27 + k];
                const void* src = x + (size_t)nb * CI + ci0 + h * 8;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16, 16;\n"
                             :: "r"(dst), "l"(src));
            } else {
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16, 0;\n"
                             :: "r"(dst), "l"(x));
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };
    issue(0, 0);
    for (int s = 0; s < nsteps; s++) {
        const int buf = s & 1;
        if (s + 1 < nsteps) {
            issue(s + 1, buf ^ 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncwarp();
        const int k = s / (CI / BK);
        const int ci0 = (s % (CI / BK)) * BK;
        const __half2* A = wA + buf * 16 * AS2;
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            unsigned a[4];
            const unsigned ar = smem_u32(A + (lane % 16) * AS2
                                         + kk / 2 + (lane / 16) * 4);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                         "{%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                         : "r"(ar));
            #pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                #pragma unroll
                for (int ntt = 0; ntt < 4; ntt++) {
                    unsigned b[2] = {0u, 0u};
                    const int co = nt * 32 + ntt * 8 + lane / 4;
                    if (co < Co) {
                        const __half* wp = w16 + ((size_t)co * 27 + k) * CI
                                           + ci0 + kk + (lane % 4) * 2;
                        b[0] = *(const unsigned*)wp;
                        b[1] = *(const unsigned*)(wp + 8);
                    }
                    MMA_M16N8K16(acc[nt][ntt], a, b);
                }
            }
        }
        __syncwarp();
    }
    asm volatile("cp.async.wait_group 0;\n");
    const int r0 = t0 + lane / 4;
    const int c0 = (lane % 4) * 2;
    #pragma unroll
    for (int nt = 0; nt < NT; nt++) {
        #pragma unroll
        for (int ntt = 0; ntt < 4; ntt++) {
            const int cc = nt * 32 + ntt * 8 + c0;
            if (r0 < N && cc + 1 < Co) {
                float* o = out + (size_t)r0 * Co + cc;
                o[0] = acc[nt][ntt][0]; o[1] = acc[nt][ntt][1];
                o[(size_t)8 * Co + 0] = acc[nt][ntt][2];
                o[(size_t)8 * Co + 1] = acc[nt][ntt][3];
            }
        }
    }
}

// v13: v12 + SPLIT-K. The NOGATHER probe proved the deep-level loss is
// PARALLELISM, not gather latency: lvl4 has only N/16=64 warps for 128
// SMs, each serially chewing 432 BK steps. Split the K range across
// KSPLIT warps per row tile (grid.y); each computes a partial sum over
// its slice and atomicAdd's it into out (f32; out must be zeroed before
// launch). KSPLIT picked host-side so rowblocks*KSPLIT*8 ~ 1024 warps.
// Summation order differs from v12 (partials added in arbitrary order)
// -> still ~1e-3 rel vs ggml, NOT bit-exact vs v12.
template <int CI, int NT>
__global__ void __launch_bounds__(256, 1) submconv_fused_v13(
        const __half* __restrict__ x, const int* __restrict__ idx,
        const __half* __restrict__ w16, float* __restrict__ out,
        int N, int Co, int ksplit) {
    constexpr int BK = 32, PAD = 8;
    constexpr int AS2 = (BK + PAD) / 2;
    extern __shared__ __half2 smem13[];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __half2* wA = smem13 + (size_t)warp * 2 * 16 * AS2;
    const int t0 = (blockIdx.x * 8 + warp) * 16;
    if (t0 >= N) return;
    const int K = 27 * CI;
    const int nsteps = K / BK;
    const int sper = nsteps / ksplit;          // host guarantees divisible
    const int sbeg = blockIdx.y * sper, send = sbeg + sper;
    float acc[NT * 16];   // FLAT (NT = ceil(Co/32): 4 ntt x 8 cols = 32/nt)
    float (*accT)[4] = (float (*)[4])acc;   // lvalue view for the MMA macro
    #pragma unroll
    for (int nt = 0; nt < NT; nt++)
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++) acc[nt * 16 + i * 4 + j] = 0.f;
    auto issue = [&](int step, int buf) {
        const int k = step / (CI / BK);
        const int ci0 = (step % (CI / BK)) * BK;
        __half2* A = wA + buf * 16 * AS2;
        #pragma unroll
        for (int j = lane; j < 64; j += 32) {
            const int r = j / 4, h = j % 4;
            const int t = t0 + r;
            unsigned dst = smem_u32(A + r * AS2 + h * 4);
            if (t < N) {
                const int nb = idx[(size_t)t * 27 + k];
                const void* src = x + (size_t)nb * CI + ci0 + h * 8;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16, 16;\n"
                             :: "r"(dst), "l"(src));
            } else {
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16, 0;\n"
                             :: "r"(dst), "l"(x));
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };
    issue(sbeg, 0);
    for (int s = sbeg; s < send; s++) {
        const int buf = (s - sbeg) & 1;
        if (s + 1 < send) {
            issue(s + 1, buf ^ 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncwarp();
        const int k = s / (CI / BK);
        const int ci0 = (s % (CI / BK)) * BK;
        const __half2* A = wA + buf * 16 * AS2;
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            unsigned a[4];
            const unsigned ar = smem_u32(A + (lane % 16) * AS2
                                         + kk / 2 + (lane / 16) * 4);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                         "{%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                         : "r"(ar));
            #pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                #pragma unroll
                for (int ntt = 0; ntt < 4; ntt++) {
                    unsigned b[2] = {0u, 0u};
                    const int co = nt * 32 + ntt * 8 + lane / 4;
                    if (co < Co) {
                        const __half* wp = w16 + ((size_t)co * 27 + k) * CI
                                           + ci0 + kk + (lane % 4) * 2;
                        b[0] = *(const unsigned*)wp;
                        b[1] = *(const unsigned*)(wp + 8);
                    }
                    MMA_M16N8K16(accT[nt * 4 + ntt], a, b);
                }
            }
        }
        __syncwarp();
    }
    asm volatile("cp.async.wait_group 0;\n");
    // when sper is ODD the last consumed buf has the SAME parity as buf0:
    // the next grid.y slice's issue(sbeg,0) would overwrite it while this
    // warp's final ldmatrix reads are still in flight (rel mean 0.5 =
    // exactly half the outputs zero). Order the reads before any reuse.
    __syncwarp();
    const int r0 = t0 + lane / 4;
    const int c0 = (lane % 4) * 2;
    #pragma unroll
    for (int nt = 0; nt < NT; nt++) {
        #pragma unroll
        for (int ntt = 0; ntt < 4; ntt++) {
            const int cc = nt * 32 + ntt * 8 + c0;
            if (r0 < N && cc + 1 < Co) {
                float* o = out + (size_t)r0 * Co + cc;
                if (ksplit == 1) {   // DISCRIMINATOR: plain store vs atomic
                    o[0] = acc[nt * 16 + ntt * 4 + 0];
                    o[1] = acc[nt * 16 + ntt * 4 + 1];
                    o[(size_t)8 * Co + 0] = acc[nt * 16 + ntt * 4 + 2];
                    o[(size_t)8 * Co + 1] = acc[nt * 16 + ntt * 4 + 3];
                } else {
                atomicAdd(o + 0, acc[nt * 16 + ntt * 4 + 0]);
                atomicAdd(o + 1, acc[nt * 16 + ntt * 4 + 1]);
                atomicAdd(o + (size_t)8 * Co + 0, acc[nt * 16 + ntt * 4 + 2]);
                atomicAdd(o + (size_t)8 * Co + 1, acc[nt * 16 + ntt * 4 + 3]);
                }
            }
        }
    }
}

// v14 (lev12 candidate): v13 + CO-SPLIT across grid.z. v13 holds
// acc[NT*16] registers (NT=8/16 at lvl3/4 -> 128/256 regs/thread ->
// __launch_bounds__(256,1) occupancy = 1 block/SM). Here each block owns
// ONE 32-co tile (blockIdx.z), so acc[16] (NT=1) restores occupancy;
// grid.z = ceil(Co/32) multiplies the block count to fill the SMs at the
// deep levels where the row grid alone is tiny (lvl4: 8 rowblocks).
// Trade-off: A is re-gathered once per co-tile (NT x gather traffic) but
// the deep levels are compute/parallelism-bound, not gather-bound (the
// NOGATHER probe). split-K (grid.y) still applies; co-tiles write
// DISJOINT columns so no atomic is needed across grid.z.
template <int CI>
__global__ void __launch_bounds__(256) submconv_fused_v14(
        const __half* __restrict__ x, const int* __restrict__ idx,
        const __half* __restrict__ w16, float* __restrict__ out,
        int N, int Co, int ksplit) {
    constexpr int BK = 32, PAD = 8;
    constexpr int AS2 = (BK + PAD) / 2;
    extern __shared__ __half2 smem14[];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __half2* wA = smem14 + (size_t)warp * 2 * 16 * AS2;
    const int t0 = (blockIdx.x * 8 + warp) * 16;
    if (t0 >= N) return;
    const int n0 = blockIdx.z * 32;          // this block's 32-co tile
    const int K = 27 * CI;
    const int nsteps = K / BK;
    const int sper = nsteps / ksplit;
    const int sbeg = blockIdx.y * sper, send = sbeg + sper;
    float acc[16];                           // NT=1: one co-tile, 4 ntt x 4
    float (*accT)[4] = (float (*)[4])acc;
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i * 4 + j] = 0.f;
    auto issue = [&](int step, int buf) {
        const int k = step / (CI / BK);
        const int ci0 = (step % (CI / BK)) * BK;
        __half2* A = wA + buf * 16 * AS2;
        #pragma unroll
        for (int j = lane; j < 64; j += 32) {
            const int r = j / 4, h = j % 4;
            const int t = t0 + r;
            unsigned dst = smem_u32(A + r * AS2 + h * 4);
            if (t < N) {
                const int nb = idx[(size_t)t * 27 + k];
                const void* src = x + (size_t)nb * CI + ci0 + h * 8;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16, 16;\n"
                             :: "r"(dst), "l"(src));
            } else {
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16, 0;\n"
                             :: "r"(dst), "l"(x));
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };
    issue(sbeg, 0);
    for (int s = sbeg; s < send; s++) {
        const int buf = (s - sbeg) & 1;
        if (s + 1 < send) {
            issue(s + 1, buf ^ 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncwarp();
        const int k = s / (CI / BK);
        const int ci0 = (s % (CI / BK)) * BK;
        const __half2* A = wA + buf * 16 * AS2;
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            unsigned a[4];
            const unsigned ar = smem_u32(A + (lane % 16) * AS2
                                         + kk / 2 + (lane / 16) * 4);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                         "{%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                         : "r"(ar));
            #pragma unroll
            for (int ntt = 0; ntt < 4; ntt++) {
                unsigned b[2] = {0u, 0u};
                const int co = n0 + ntt * 8 + lane / 4;
                if (co < Co) {
                    const __half* wp = w16 + ((size_t)co * 27 + k) * CI
                                       + ci0 + kk + (lane % 4) * 2;
                    b[0] = *(const unsigned*)wp;
                    b[1] = *(const unsigned*)(wp + 8);
                }
                MMA_M16N8K16(accT[ntt], a, b);
            }
        }
        __syncwarp();
    }
    asm volatile("cp.async.wait_group 0;\n");
    __syncwarp();
    const int r0 = t0 + lane / 4;
    const int c0 = (lane % 4) * 2;
    #pragma unroll
    for (int ntt = 0; ntt < 4; ntt++) {
        const int cc = n0 + ntt * 8 + c0;
        if (r0 < N && cc + 1 < Co) {
            float* o = out + (size_t)r0 * Co + cc;
            if (ksplit == 1) {
                o[0] = acc[ntt * 4 + 0];
                o[1] = acc[ntt * 4 + 1];
                o[(size_t)8 * Co + 0] = acc[ntt * 4 + 2];
                o[(size_t)8 * Co + 1] = acc[ntt * 4 + 3];
            } else {
                atomicAdd(o + 0, acc[ntt * 4 + 0]);
                atomicAdd(o + 1, acc[ntt * 4 + 1]);
                atomicAdd(o + (size_t)8 * Co + 0, acc[ntt * 4 + 2]);
                atomicAdd(o + (size_t)8 * Co + 1, acc[ntt * 4 + 3]);
            }
        }
    }
}

static double bench_fused(int variant, const __half* dx, const int* didx,
                          const float* dw, const __half* dw16, float* dout,
                          int N, int Ci, int Co, int V, int iters) {
    const int threads = 256;
    const int wpb = threads / 32;
    int blocks = (N + wpb - 1) / wpb;
    if (blocks > 65535) blocks = 65535;
    const size_t smem = (size_t)V * Ci * Co * sizeof(__half);
    // v3: activation-only smem; shrink warps/block until it fits 99KB
    int wpb3 = wpb;
    while ((size_t)wpb3 * V * Ci * 2 > 99 * 1024 && wpb3 > 1) wpb3--;
    const int threads3 = wpb3 * 32;
    int blocks3 = (N + wpb3 - 1) / wpb3;
    if (blocks3 > 65535) blocks3 = 65535;
    const size_t smem3 = (size_t)wpb3 * V * Ci * sizeof(__half);
    // v4: CI-independent chunk smem: 27*32*32 weights + wpb*27*32 acts
    const int wpb4 = wpb;
    const int threads4 = wpb4 * 32;
    int blocks4 = (N + wpb4 - 1) / wpb4;
    if (blocks4 > 65535) blocks4 = 65535;
    const size_t smem4 = ((size_t)V * 32 * 32 + (size_t)wpb4 * V * 32) * 2;
    // v5: same smem; cap the grid at 1024 blocks so weight staging is
    // amortized over >= N/(1024*wpb) rows per block
    int blocks5 = blocks4;
    if (blocks5 > 1024) blocks5 = 1024;
    // v6: same smem/grid; never launch blocks without rows (they would
    // still pay the full weight staging before the early-exit check)
    int blocks6 = blocks5;
    // v7: contiguous row spans; grid sized so each warp gets >= R rows
    // when possible (amortizes the per-k weight conversion), capped 1024
    const int R7 = 8;
    int blocks7 = (N + wpb * R7 - 1) / (wpb * R7);
    if (blocks7 > 1024) blocks7 = 1024;
    if (blocks7 < 1) blocks7 = 1;
    const size_t smem7 = ((size_t)V * 32 * 32 + (size_t)wpb * R7 * 32) * 2;
    // v8: k-half staging -> KH*32*32 weights + same acts = 32KB (3 blocks/SM)
    const int KH8 = (V + 1) / 2;
    const size_t smem8 = ((size_t)KH8 * 32 * 32 + (size_t)wpb * R7 * 32) * 2;
    // >48KB dynamic smem needs an explicit opt-in on sm_89 (max 100KB)
    static bool attr_set = false;
    if (!attr_set) {
        CK(cudaFuncSetAttribute(submconv_fused_v1<32>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v2<32>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v3,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v4<32>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v4<64>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v4<128>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v4<256>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v4<512>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v5<32>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v5<64>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v5<128>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v5<256>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v5<512>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v6<32>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v6<64>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v6<128>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v6<256>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v6<512>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v7<32, 8>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v7<64, 8>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v7<128, 8>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v7<256, 8>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v7<512, 8>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v8<32, 8>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v8<64, 8>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v8<128, 8>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v8<256, 8>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        CK(cudaFuncSetAttribute(submconv_fused_v8<512, 8>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
        // v9: dynamic smem (2*BM*40 + 2*BN*72 halves = 23.5KB < 48KB)
        attr_set = true;
    }
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto launch = [&]() {
        if (variant == 1)
            submconv_fused_v1<32><<<blocks, threads, smem>>>(
                dx, didx, dw, dout, N, Ci, V);
        else if (variant == 2)
            submconv_fused_v2<32><<<blocks, threads, smem>>>(
                dx, didx, dw, dout, N, Ci, V);
        else if (variant == 3)
            submconv_fused_v3<<<blocks3, threads3, smem3>>>(
                dx, didx, dw16, dout, N, Ci, V, Co);
        else if (variant == 4) {
            switch (Ci) {
            case 32:  submconv_fused_v4<32><<<blocks4, threads4, smem4>>>(
                          dx, didx, dw, dout, N, V, Co); break;
            case 64:  submconv_fused_v4<64><<<blocks4, threads4, smem4>>>(
                          dx, didx, dw, dout, N, V, Co); break;
            case 128: submconv_fused_v4<128><<<blocks4, threads4, smem4>>>(
                          dx, didx, dw, dout, N, V, Co); break;
            case 256: submconv_fused_v4<256><<<blocks4, threads4, smem4>>>(
                          dx, didx, dw, dout, N, V, Co); break;
            case 512: submconv_fused_v4<512><<<blocks4, threads4, smem4>>>(
                          dx, didx, dw, dout, N, V, Co); break;
            default: fprintf(stderr, "v4: Ci=%d unsupported\n", Ci); exit(1);
            }
        } else if (variant == 5) {
            switch (Ci) {
            case 32:  submconv_fused_v5<32><<<blocks5, threads4, smem4>>>(
                          dx, didx, dw, dout, N, V, Co); break;
            case 64:  submconv_fused_v5<64><<<blocks5, threads4, smem4>>>(
                          dx, didx, dw, dout, N, V, Co); break;
            case 128: submconv_fused_v5<128><<<blocks5, threads4, smem4>>>(
                          dx, didx, dw, dout, N, V, Co); break;
            case 256: submconv_fused_v5<256><<<blocks5, threads4, smem4>>>(
                          dx, didx, dw, dout, N, V, Co); break;
            case 512: submconv_fused_v5<512><<<blocks5, threads4, smem4>>>(
                          dx, didx, dw, dout, N, V, Co); break;
            default: fprintf(stderr, "v5: Ci=%d unsupported\n", Ci); exit(1);
            }
        } else if (variant == 6) {
            switch (Ci) {
            case 32:  submconv_fused_v6<32><<<blocks6, threads4, smem4>>>(
                          dx, didx, dw16, dout, N, V, Co); break;
            case 64:  submconv_fused_v6<64><<<blocks6, threads4, smem4>>>(
                          dx, didx, dw16, dout, N, V, Co); break;
            case 128: submconv_fused_v6<128><<<blocks6, threads4, smem4>>>(
                          dx, didx, dw16, dout, N, V, Co); break;
            case 256: submconv_fused_v6<256><<<blocks6, threads4, smem4>>>(
                          dx, didx, dw16, dout, N, V, Co); break;
            case 512: submconv_fused_v6<512><<<blocks6, threads4, smem4>>>(
                          dx, didx, dw16, dout, N, V, Co); break;
            default: fprintf(stderr, "v6: Ci=%d unsupported\n", Ci); exit(1);
            }
        } else if (variant == 7) {
            switch (Ci) {
            case 32:  submconv_fused_v7<32, 8><<<blocks7, threads4, smem7>>>(
                          dx, didx, dw16, dout, N, V, Co); break;
            case 64:  submconv_fused_v7<64, 8><<<blocks7, threads4, smem7>>>(
                          dx, didx, dw16, dout, N, V, Co); break;
            case 128: submconv_fused_v7<128, 8><<<blocks7, threads4, smem7>>>(
                          dx, didx, dw16, dout, N, V, Co); break;
            case 256: submconv_fused_v7<256, 8><<<blocks7, threads4, smem7>>>(
                          dx, didx, dw16, dout, N, V, Co); break;
            case 512: submconv_fused_v7<512, 8><<<blocks7, threads4, smem7>>>(
                          dx, didx, dw16, dout, N, V, Co); break;
            default: fprintf(stderr, "v7: Ci=%d unsupported\n", Ci); exit(1);
            }
        } else if (variant == 9) {
            const dim3 grid((Co + 63) / 64, (N + 63) / 64);
            const size_t smem9 = (2 * 64 * 40 + 2 * 64 * 72) * 2;
            switch (Ci) {
            case 32:  submconv_fused_v9<32><<<grid, 256, smem9>>>(
                          dx, didx, dw16, dout, N, Co); break;
            case 64:  submconv_fused_v9<64><<<grid, 256, smem9>>>(
                          dx, didx, dw16, dout, N, Co); break;
            case 128: submconv_fused_v9<128><<<grid, 256, smem9>>>(
                          dx, didx, dw16, dout, N, Co); break;
            case 256: submconv_fused_v9<256><<<grid, 256, smem9>>>(
                          dx, didx, dw16, dout, N, Co); break;
            case 512: submconv_fused_v9<512><<<grid, 256, smem9>>>(
                          dx, didx, dw16, dout, N, Co); break;
            default: fprintf(stderr, "v9: Ci=%d unsupported\n", Ci); exit(1);
            }
        } else if (variant == 10) {
            const dim3 grid((Co + 63) / 64, (N + 127) / 128);
            const size_t smem10 = (2 * 128 * 40 + 2 * 64 * 72) * 2;
            switch (Ci) {
            case 32:  submconv_fused_v10<32><<<grid, 256, smem10>>>(
                          dx, didx, dw16, dout, N, Co); break;
            case 64:  submconv_fused_v10<64><<<grid, 256, smem10>>>(
                          dx, didx, dw16, dout, N, Co); break;
            case 128: submconv_fused_v10<128><<<grid, 256, smem10>>>(
                          dx, didx, dw16, dout, N, Co); break;
            case 256: submconv_fused_v10<256><<<grid, 256, smem10>>>(
                          dx, didx, dw16, dout, N, Co); break;
            case 512: submconv_fused_v10<512><<<grid, 256, smem10>>>(
                          dx, didx, dw16, dout, N, Co); break;
            default: fprintf(stderr, "v10: Ci=%d unsupported\n", Ci); exit(1);
            }
        } else if (variant == 11) {
            const int blocks11 = (N + 127) / 128;
            const size_t smem11 = (size_t)8 * 2 * 16 * 20 * 4;   // 20KB
            switch (Ci) {
            case 32:  submconv_fused_v11<32><<<blocks11, 256, smem11>>>(
                          dx, didx, dw16, dout, N, Co); break;
            case 64:  submconv_fused_v11<64><<<blocks11, 256, smem11>>>(
                          dx, didx, dw16, dout, N, Co); break;
            case 128: submconv_fused_v11<128><<<blocks11, 256, smem11>>>(
                          dx, didx, dw16, dout, N, Co); break;
            case 256: submconv_fused_v11<256><<<blocks11, 256, smem11>>>(
                          dx, didx, dw16, dout, N, Co); break;
            case 512: submconv_fused_v11<512><<<blocks11, 256, smem11>>>(
                          dx, didx, dw16, dout, N, Co); break;
            default: fprintf(stderr, "v11: Ci=%d unsupported\n", Ci); exit(1);
            }
        } else if (variant == 12) {
            const int blocks12 = (N + 127) / 128;
            const size_t smem12 = (size_t)8 * 2 * 16 * 20 * 4;   // 20KB
            const int nt12 = (Co + 31) / 32;
#define LAUNCH_V12(CI, NT) submconv_fused_v12<CI, NT><<<blocks12, 256, smem12>>>( \
                dx, didx, dw16, dout, N, Co)
#define DISPATCH_NT12(CI) do { switch (nt12) { \
            case 1: LAUNCH_V12(CI, 1); break; \
            case 2: LAUNCH_V12(CI, 2); break; \
            case 4: LAUNCH_V12(CI, 4); break; \
            case 8: LAUNCH_V12(CI, 8); break; \
            case 16: LAUNCH_V12(CI, 16); break; \
            default: fprintf(stderr, "v12: Co=%d unsupported\n", Co); exit(1); \
            } } while (0)
            switch (Ci) {
            case 32:  DISPATCH_NT12(32); break;
            case 64:  DISPATCH_NT12(64); break;
            case 128: DISPATCH_NT12(128); break;
            case 256: DISPATCH_NT12(256); break;
            case 512: DISPATCH_NT12(512); break;
            default: fprintf(stderr, "v12: Ci=%d unsupported\n", Ci); exit(1);
            }
#undef LAUNCH_V12
#undef DISPATCH_NT12
        } else if (variant == 13) {
            const int rowblocks = (N + 127) / 128;
            const int nsteps13 = 27 * Ci / 32;
            int ksplit = 1;
            while (ksplit < 16 && rowblocks * ksplit < 128
                   && nsteps13 % (ksplit * 2) == 0) ksplit *= 2;
            const dim3 grid13(rowblocks, ksplit);
            const size_t smem13 = (size_t)8 * 2 * 16 * 20 * 4;   // 20KB
            const int nt13 = (Co + 31) / 32;
            CK(cudaMemsetAsync(dout, 0, (size_t)N * Co * 4));
#define LAUNCH_V13(CI, NT) submconv_fused_v13<CI, NT><<<grid13, 256, smem13>>>( \
                dx, didx, dw16, dout, N, Co, ksplit)
#define DISPATCH_NT13(CI) do { switch (nt13) { \
            case 1: LAUNCH_V13(CI, 1); break; \
            case 2: LAUNCH_V13(CI, 2); break; \
            case 4: LAUNCH_V13(CI, 4); break; \
            case 8: LAUNCH_V13(CI, 8); break; \
            case 16: LAUNCH_V13(CI, 16); break; \
            default: fprintf(stderr, "v13: Co=%d unsupported\n", Co); exit(1); \
            } } while (0)
            switch (Ci) {
            case 32:  DISPATCH_NT13(32); break;
            case 64:  DISPATCH_NT13(64); break;
            case 128: DISPATCH_NT13(128); break;
            case 256: DISPATCH_NT13(256); break;
            case 512: DISPATCH_NT13(512); break;
            default: fprintf(stderr, "v13: Ci=%d unsupported\n", Ci); exit(1);
            }
#undef LAUNCH_V13
#undef DISPATCH_NT13
        } else if (variant == 14) {
            const int rowblocks = (N + 127) / 128;
            const int nsteps14 = 27 * Ci / 32;
            int ksplit = 1;
            while (ksplit < 16 && rowblocks * ksplit < 128
                   && nsteps14 % (ksplit * 2) == 0) ksplit *= 2;
            const int cotiles = (Co + 31) / 32;
            const dim3 grid14(rowblocks, ksplit, cotiles);
            const size_t smem14 = (size_t)8 * 2 * 16 * 20 * 4;   // 20KB
            CK(cudaMemsetAsync(dout, 0, (size_t)N * Co * 4));
#define LAUNCH_V14(CI) submconv_fused_v14<CI><<<grid14, 256, smem14>>>( \
                dx, didx, dw16, dout, N, Co, ksplit)
            switch (Ci) {
            case 32:  LAUNCH_V14(32); break;
            case 64:  LAUNCH_V14(64); break;
            case 128: LAUNCH_V14(128); break;
            case 256: LAUNCH_V14(256); break;
            case 512: LAUNCH_V14(512); break;
            default: fprintf(stderr, "v14: Ci=%d unsupported\n", Ci); exit(1);
            }
#undef LAUNCH_V14
        } else {
            switch (Ci) {
            case 32:  submconv_fused_v8<32, 8><<<blocks7, threads4, smem8>>>(
                          dx, didx, dw16, dout, N, V, Co); break;
            case 64:  submconv_fused_v8<64, 8><<<blocks7, threads4, smem8>>>(
                          dx, didx, dw16, dout, N, V, Co); break;
            case 128: submconv_fused_v8<128, 8><<<blocks7, threads4, smem8>>>(
                          dx, didx, dw16, dout, N, V, Co); break;
            case 256: submconv_fused_v8<256, 8><<<blocks7, threads4, smem8>>>(
                          dx, didx, dw16, dout, N, V, Co); break;
            case 512: submconv_fused_v8<512, 8><<<blocks7, threads4, smem8>>>(
                          dx, didx, dw16, dout, N, V, Co); break;
            default: fprintf(stderr, "v8: Ci=%d unsupported\n", Ci); exit(1);
            }
        }
    };
    for (int i = 0; i < 3; i++) launch();
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(e0));
    for (int i = 0; i < iters; i++) launch();
    CK(cudaEventRecord(e1));
    CK(cudaDeviceSynchronize());
    float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms / iters;
}

int main(int argc, char** argv) {
    // real pi4 refiner shapes (kart 512x512 S=2, per-frame graph B):
    // level0 cap=N0=262144; deeper caps measured from the runtime log
    struct Shape { int N, C; const char* name; };
    std::vector<Shape> shapes = {
        {262144, 32, "lvl0"}, {65536, 64, "lvl1"}, {16384, 128, "lvl2"},
        {4096, 256, "lvl3"}, {1024, 512, "lvl4"}};
    if (argc > 1) {  // optional: N C override for a single shape
        shapes = {{atoi(argv[1]), atoi(argv[2]), "custom"}};
    }
    const int V = 27;
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) { fprintf(stderr, "cuda backend init failed\n"); return 1; }

    for (auto sh : shapes) {
        const int N = sh.N, C = sh.C, Co = C;
        const int K = V * C;
        // host data: random activations, ~70% valid neighbors (level0-like)
        std::mt19937 rng(777);
        std::uniform_real_distribution<float> ud(-1.f, 1.f);
        std::vector<__half> hx((size_t)(N + 1) * C);
        for (auto& v : hx) v = __float2half(ud(rng));
        for (int c = 0; c < C; c++) hx[(size_t)N * C + c] = __float2half(0.f);
        std::vector<int> hidx((size_t)N * V);
        // BENCH_NOGATHER=1: all idx=0 -> sequential L2-resident reads,
        // isolates the GEMM/staging throughput from the random-gather latency
        const bool nogather = getenv("BENCH_NOGATHER") != nullptr;
        for (auto& v : hidx) v = nogather ? 0
            : ((ud(rng) < 0.4f) ? (int)(ud(rng) * 0.5f * N + N * 0.5f) % N : N);
        std::vector<float> hw((size_t)K * Co);
        // official FlexGEMM layout (Co, V, Ci): flat [(co*V + k)*Ci + c].
        // The SAME flat bytes are a valid ggml {K, Co} weight (ne0=K
        // fastest): ggml row co = w[k,c] = official w[co,k,c] — no
        // transpose needed on either side (iron rule #4 contract above).
        for (auto& v : hw) v = ud(rng) * 0.1f;

        // ---- device buffers for the fused kernel ----
        __half* dx; int* didx; float* dw; __half* dw16; float* dout;
        CK(cudaMalloc(&dx, hx.size() * 2));
        CK(cudaMalloc(&didx, hidx.size() * 4));
        CK(cudaMalloc(&dw, hw.size() * 4));
        CK(cudaMalloc(&dw16, hw.size() * 2));
        CK(cudaMalloc(&dout, (size_t)N * Co * 4));
        CK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(didx, hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dw, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
        {   // v3 weights: f16, same (Co,V,Ci) flat layout, converted once
            std::vector<__half> hw16(hw.size());
            for (size_t i = 0; i < hw.size(); i++) hw16[i] = __float2half(hw[i]);
            CK(cudaMemcpy(dw16, hw16.data(), hw16.size() * 2,
                          cudaMemcpyHostToDevice));
        }

        // ---- ggml im2col path (mirrors submconv() f16path exactly) ----
        ggml_init_params ip = { /*mem_size*/ (size_t)256 * 1024 * 1024,
                              /*mem_buffer*/ nullptr, /*no_alloc*/ true };
        ggml_context* ctx = ggml_init(ip);
        ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, C, N);
        ggml_tensor* zr = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, C, 1);
        ggml_tensor* idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t)N * V);
        ggml_set_input(x); ggml_set_input(zr); ggml_set_input(idx);
        ggml_tensor* wgt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, Co);
        // ROOT CAUSE of the illegal-access saga: gallocr frees EVERY tensor
        // (INPUT flag included) after its last in-graph consumer and reuses
        // the bytes for later outputs (span probe: mm covered wgt+x+zr+idx).
        // Safe for a single compute, but this bench runs the SAME graph 23
        // times with one upload — compute1's get_rows then read compute0's
        // mm output as indices (idx head = f32 activation bits, tail intact).
        // Production never hits this: the refiner re-uploads b_idx every
        // iteration and weights live in the GGUF model buffer. Reproduce
        // that contract here: leaf inputs in a dedicated external buffer
        // (tensors with data are skipped by gallocr).
        ggml_set_input(wgt);
        ggml_tensor* aug = ggml_concat(ctx, x, zr, 1);
        // production parity: CUDA gathers straight into F16 (patch 0004
        // ggml_get_rows_typed); the F32 default forces a lossless round trip
        ggml_tensor* g = ggml_get_rows_typed(ctx, aug, idx, GGML_TYPE_F16);
        ggml_tensor* im2col = ggml_reshape_2d(ctx, g, K, N);
        ggml_tensor* w16 = ggml_cast(ctx, wgt, GGML_TYPE_F16);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        // BENCH_STAGE=getrows isolates the gather from the GEMM (crash bisect);
        // BENCH_STAGE=nocast drops the f32->f16 weight cast (mul_mat on a
        // pre-halved weight) to bisect cast-vs-mul_mat.
        const char* stage = getenv("BENCH_STAGE");
        const bool nocast = stage && strcmp(stage, "nocast") == 0;
        ggml_tensor* mm_src = w16;
        if (nocast) { ggml_set_input(w16); mm_src = w16; }
        ggml_tensor* mm2 = ggml_mul_mat(ctx, mm_src, im2col);
        ggml_build_forward_expand(gf, stage ? (strcmp(stage, "getrows") == 0 ? g : mm2) : mm2);
        ggml_gallocr_t ga = ggml_gallocr_new(
            ggml_backend_get_default_buffer_type(be));
        {   // external input buffer: x | zr | idx | wgt (| w16 when nocast)
            auto rnd = [](size_t s) { return (s + 127) & ~(size_t)127; };
            size_t off = 0;
            size_t need = rnd(ggml_nbytes(x)) + rnd(ggml_nbytes(zr)) +
                          rnd(ggml_nbytes(idx)) + rnd(ggml_nbytes(wgt)) +
                          (nocast ? rnd(ggml_nbytes(w16)) : 0);
            ggml_backend_buffer_t ibuf = ggml_backend_buft_alloc_buffer(
                ggml_backend_get_default_buffer_type(be), need);
            if (!ibuf) { fprintf(stderr, "input buffer alloc failed\n"); return 1; }
            char* base = (char*)ggml_backend_buffer_get_base(ibuf);
            auto put = [&](ggml_tensor* t) {
                ggml_backend_tensor_alloc(ibuf, t, base + off);
                off += rnd(ggml_nbytes(t));
            };
            put(x); put(zr); put(idx); put(wgt);
            if (nocast) put(w16);
            // ibuf intentionally leaked for the process lifetime (bench)
        }
        ggml_gallocr_alloc_graph(ga, gf);
        ggml_backend_tensor_set(x, hx.data(), 0, (size_t)N * C * 2);
        std::vector<__half> zero(C, __float2half(0.f));
        ggml_backend_tensor_set(zr, zero.data(), 0, C * 2);
        ggml_backend_tensor_set(idx, hidx.data(), 0, hidx.size() * 4);
        if (!stage)
            ggml_backend_tensor_set(wgt, hw.data(), 0, hw.size() * 4);
        if (nocast) {
            std::vector<__half> hw16(hw.size());
            for (size_t i = 0; i < hw.size(); i++) hw16[i] = __float2half(hw[i]);
            ggml_backend_tensor_set(w16, hw16.data(), 0, hw16.size() * 2);
        }
        {   // upload readback probe: idx must survive verbatim
            int rb[8];
            ggml_backend_tensor_get(idx, rb, 0, sizeof(rb));
            printf("idx readback:");
            for (int i = 0; i < 8; i++) printf(" %d", rb[i]);
            printf(" (host:");
            for (int i = 0; i < 8; i++) printf(" %d", hidx[i]);
            printf(")\n");
        }

        const int iters = 20;
        fprintf(stderr, "aug ne=%lld,%lld nb=%zu,%zu data=%p | idx ne=%lld "
                "nb=%zu data=%p | g ne=%lld,%lld\n",
                (long long)aug->ne[0], (long long)aug->ne[1], aug->nb[0],
                aug->nb[1], aug->data, (long long)idx->ne[0], idx->nb[0],
                idx->data, (long long)g->ne[0], (long long)g->ne[1]);
        {   // allocation-overlap probe: every node's [data, data+nbytes)
            auto span = [](ggml_tensor* t, const char* nm) {
                if (!t->data) { fprintf(stderr, "  %-8s data=NULL\n", nm); return; }
                fprintf(stderr, "  %-8s [%p, +%zu)\n", nm, t->data,
                        ggml_nbytes(t));
            };
            span(x, "x"); span(zr, "zr"); span(idx, "idx"); span(wgt, "wgt");
            span(aug, "aug"); span(g, "g"); span(im2col, "im2col");
            if (!stage) { span(w16, "w16"); span(mm2, "mm"); }
            if (nocast) { span(w16, "w16in"); span(mm2, "mm"); }
        }
        // warmup + time ggml path
        auto idx_probe = [&](const char* when) {
            int rb[8], rt[8];
            ggml_backend_tensor_get(idx, rb, 0, sizeof(rb));
            ggml_backend_tensor_get(idx, rt,
                hidx.size() * 4 - sizeof(rt), sizeof(rt));
            fprintf(stderr, "idx %s head:", when);
            for (int v : rb) fprintf(stderr, " %d", v);
            fprintf(stderr, " tail:");
            for (int v : rt) fprintf(stderr, " %d", v);
            fprintf(stderr, " (host tail:");
            for (int i = 0; i < 8; i++)
                fprintf(stderr, " %d", hidx[hidx.size() - 8 + i]);
            fprintf(stderr, ")\n");
        };
        for (int i = 0; i < 3; i++) {
            idx_probe(("pre-compute" + std::to_string(i)).c_str());
            ggml_backend_graph_compute(be, gf);
            cudaError_t e = cudaDeviceSynchronize();
            if (e != cudaSuccess) {
                fprintf(stderr, "compute %d failed: %s\n", i,
                        cudaGetErrorString(e));
                idx_probe("AFTER-crash");
                return 1;
            }
        }
        CK(cudaDeviceSynchronize());
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        CK(cudaEventRecord(e0));
        for (int i = 0; i < iters; i++) ggml_backend_graph_compute(be, gf);
        CK(cudaEventRecord(e1));
        CK(cudaDeviceSynchronize());
        float gms = 0; CK(cudaEventElapsedTime(&gms, e0, e1));
        gms /= iters;

        // correctness: fused vs ggml output (same f16 inputs, f32 accum;
        // only summation order differs -> expect ~1e-3 rel, not bit-exact)
        std::vector<float> gout((size_t)N * Co), fout((size_t)N * Co);
        if (!stage || nocast)
            ggml_backend_tensor_get(mm2, gout.data(), 0, gout.size() * 4);
        double t1 = 0, t2 = 0;
        if (Co <= 512) {
            // v1/v2 are lane=co designs (Co<=32, whole-tile smem); v3 tiles
            if (Co <= 32) {
                t1 = bench_fused(1, dx, didx, dw, dw16, dout, N, C, Co, V, iters);
                t2 = bench_fused(2, dx, didx, dw, dw16, dout, N, C, Co, V, iters);
            }
            double t3 = bench_fused(3, dx, didx, dw, dw16, dout, N, C, Co, V, iters);
            double t4 = bench_fused(4, dx, didx, dw, dw16, dout, N, C, Co, V, iters);
            double t5 = bench_fused(5, dx, didx, dw, dw16, dout, N, C, Co, V, iters);
            double t6 = bench_fused(6, dx, didx, dw, dw16, dout, N, C, Co, V, iters);
            double t7 = bench_fused(7, dx, didx, dw, dw16, dout, N, C, Co, V, iters);
            // v7 output snapshot for the v8 BIT-EXACT check (same f16
            // weights, same k/c accumulation order — only the staging
            // split differs, so every fp add must match bit-for-bit)
            std::vector<float> f7out((size_t)N * Co);
            CK(cudaMemcpy(f7out.data(), dout, f7out.size() * 4,
                          cudaMemcpyDeviceToHost));
            double t8 = bench_fused(8, dx, didx, dw, dw16, dout, N, C, Co, V, iters);
            CK(cudaMemcpy(fout.data(), dout, fout.size() * 4, cudaMemcpyDeviceToHost));
            // v9: tensor-core fused gather+GEMM (lev7). Different summation
            // order vs both ggml and v8 -> rel ~1e-3 expected, NOT bit-exact.
            double t9 = bench_fused(9, dx, didx, dw, dw16, dout, N, C, Co, V, iters);
            std::vector<float> f9out((size_t)N * Co);
            CK(cudaMemcpy(f9out.data(), dout, f9out.size() * 4,
                          cudaMemcpyDeviceToHost));
            double t10 = bench_fused(10, dx, didx, dw, dw16, dout, N, C, Co, V, iters);
            std::vector<float> f10out((size_t)N * Co);
            CK(cudaMemcpy(f10out.data(), dout, f10out.size() * 4,
                          cudaMemcpyDeviceToHost));
            double t11 = bench_fused(11, dx, didx, dw, dw16, dout, N, C, Co, V, iters);
            std::vector<float> f11out((size_t)N * Co);
            CK(cudaMemcpy(f11out.data(), dout, f11out.size() * 4,
                          cudaMemcpyDeviceToHost));
            double t12 = bench_fused(12, dx, didx, dw, dw16, dout, N, C, Co, V, iters);
            std::vector<float> f12out((size_t)N * Co);
            CK(cudaMemcpy(f12out.data(), dout, f12out.size() * 4,
                          cudaMemcpyDeviceToHost));
            double t13 = bench_fused(13, dx, didx, dw, dw16, dout, N, C, Co, V, iters);
            std::vector<float> f13out((size_t)N * Co);
            CK(cudaMemcpy(f13out.data(), dout, f13out.size() * 4,
                          cudaMemcpyDeviceToHost));
            double t14 = bench_fused(14, dx, didx, dw, dw16, dout, N, C, Co, V, iters);
            std::vector<float> f14out((size_t)N * Co);
            CK(cudaMemcpy(f14out.data(), dout, f14out.size() * 4,
                          cudaMemcpyDeviceToHost));
            double r9mean = 0, r9max = 0, r10mean = 0, r10max = 0;
            double r11mean = 0, r11max = 0, r12mean = 0, r12max = 0;
            double r13mean = 0, r13max = 0;
            double r14mean = 0, r14max = 0;
            for (size_t i = 0; i < gout.size(); i++) {
                double den = std::max(1e-3, (double)std::abs(gout[i]));
                double r = std::abs(gout[i] - f9out[i]) / den;
                r9mean += r; r9max = std::max(r9max, r);
                double r10 = std::abs(gout[i] - f10out[i]) / den;
                r10mean += r10; r10max = std::max(r10max, r10);
                double r11 = std::abs(gout[i] - f11out[i]) / den;
                r11mean += r11; r11max = std::max(r11max, r11);
                double r12 = std::abs(gout[i] - f12out[i]) / den;
                r12mean += r12; r12max = std::max(r12max, r12);
                double r13 = std::abs(gout[i] - f13out[i]) / den;
                r13mean += r13; r13max = std::max(r13max, r13);
                double r14 = std::abs(gout[i] - f14out[i]) / den;
                r14mean += r14; r14max = std::max(r14max, r14);
            }
            r9mean /= gout.size(); r10mean /= gout.size(); r11mean /= gout.size();
            r12mean /= gout.size(); r13mean /= gout.size();
            r14mean /= gout.size();
            size_t mismatch = 0;
            double maxabs = 0; size_t ulp1 = 0;
            for (size_t i = 0; i < fout.size(); i++) {
                if (memcmp(&fout[i], &f7out[i], 4) != 0) {
                    mismatch++;
                    double d = std::abs((double)fout[i] - (double)f7out[i]);
                    maxabs = std::max(maxabs, d);
                    int32_t ia, ib;
                    memcpy(&ia, &fout[i], 4); memcpy(&ib, &f7out[i], 4);
                    if (std::abs((int64_t)ia - ib) == 1) ulp1++;
                }
            }
            double maxrel = 0, sumrel = 0; int cnt = 0;
            for (size_t i = 0; i < gout.size(); i++) {
                double den = std::max(1e-3, (double)std::abs(gout[i]));
                double r = std::abs(gout[i] - fout[i]) / den;
                maxrel = std::max(maxrel, r); sumrel += r; cnt++;
            }
            printf("%s N=%d C=%d: ggml %.3f | v11 %.3f | v12 %.3f | v13 %.3f | v14 %.3f ms "
                   "(v11 %.2fx v12 %.2fx v13 %.2fx v14 %.2fx) | rel v11 %.1e v12 %.1e "
                   "v13 %.1e/%.1e v14 %.1e/%.1e\n",
                   sh.name, N, C, gms, t11, t12, t13, t14,
                   gms / t11, gms / t12, gms / t13, gms / t14, r11mean, r12mean,
                   r13mean, r13max, r14mean, r14max);
            if (getenv("BENCH_DIAG")) {
                size_t nbad = 0;
                for (size_t i = 0; i < gout.size(); i++) {
                    double den = std::max(1e-3, (double)std::abs(gout[i]));
                    double r = std::abs(gout[i] - f11out[i]) / den;
                    if (r > 0.05) {
                        if (nbad < 8)
                            printf("  BAD t=%zu co=%zu gout=%.5f v11=%.5f "
                                   "v9=%.5f\n", i / Co, i % Co, gout[i],
                                   f11out[i], f9out[i]);
                        nbad++;
                    }
                }
                printf("  v11 bad(rel>0.05): %zu/%zu\n", nbad, gout.size());
                size_t nz = 0, nz_lo = 0, nz_hi = 0, nbad13 = 0;
                for (size_t i = 0; i < gout.size(); i++) {
                    if (f13out[i] == 0.f) {
                        nz++;
                        if ((i / Co) % 16 < 8) nz_lo++; else nz_hi++;
                    }
                    double den = std::max(1e-3, (double)std::abs(gout[i]));
                    double r = std::abs(gout[i] - f13out[i]) / den;
                    if (r > 0.05) {
                        if (nbad13 < 6)
                            printf("  BAD13 t=%zu co=%zu gout=%.5f "
                                   "v13=%.5f v12=%.5f\n", i / Co, i % Co,
                                   gout[i], f13out[i], f12out[i]);
                        nbad13++;
                    }
                }
                printf("  v13 zeros: %zu (row%%16<8: %zu, >=8: %zu) "
                       "bad13=%zu\n", nz, nz_lo, nz_hi, nbad13);
            }
        } else {
            printf("%s N=%d C=%d: ggml %.3f ms (Co>512 unsupported)\n",
                   sh.name, N, C, gms);
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        ggml_gallocr_free(ga);
        ggml_free(ctx);
        cudaFree(dx); cudaFree(didx); cudaFree(dw); cudaFree(dw16);
        cudaFree(dout);
    }
    ggml_backend_free(be);
    return 0;
}