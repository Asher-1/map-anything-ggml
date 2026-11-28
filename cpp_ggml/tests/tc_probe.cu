// Minimal v9 fragment-layout probe: single block N=64 Co=64 Ci=128,
// idx ALL = 0 (every output row = same gathered row 0), CPU reference.
// Prints the 16x16 abs-error map of out[0:16, 0:16] to localize which
// mma fragment (A rows / B cols / k halves) is scrambled.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA %s @%d: %s\n", #x, __LINE__, \
            cudaGetErrorString(e)); exit(1); } } while (0)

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
__global__ void __launch_bounds__(256) probe_v9(
        const __half* __restrict__ x, const int* __restrict__ idx,
        const __half* __restrict__ w16, float* __restrict__ out,
        int N, int Co) {
    constexpr int BM = 64, BN = 64, BK = 32, PAD = 8;
    constexpr int AS = BK + PAD;
    constexpr int BS = BN + PAD;
    // dynamic smem with explicit offsets (static arrays + lambda capture
    // produced a phantom OOB write; dynamic is the production pattern).
    // ALL addressing in half2 units: nvcc mis-scaled __half* arithmetic
    // inside the unrolled staging lambda (SASS stride 36 vs 72 halves).
    extern __shared__ __half2 smem[];
    constexpr int AS2 = AS / 2, BS2 = BS / 2;   // half2 strides (20, 36)
    __half2* sA[2] = { smem, smem + BM * AS2 };
    __half2* sB[2] = { smem + 2 * BM * AS2,
                       smem + 2 * BM * AS2 + BN * BS2 };
    const int tid = threadIdx.x;
    const int warp = tid / 32, lane = tid % 32;
    const int wm = warp / 2, wn = warp % 2;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int K = 27 * CI;
    const int nsteps = K / BK;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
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
        for (int i = tid; i < BN * BK / 2; i += 256) {   // B smem: BN rows x BK cols
            const int co = i / (BK / 2), c2 = i % (BK / 2);
            const int cc = n0 + co;
            __half2 v = __float2half2_rn(0.f);
            if (cc < Co)
                v = ((const __half2*)(w16 + ((size_t)cc * 27 + k) * CI
                                      + ci0))[c2];
            // B smem [co][kk] (n-major): direct half2 store, and the mma B
            // fragment is exactly the ldmatrix NON-trans distribution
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
                // same rows at col kk+8 (-> b1 = k8-15). Each thread gets
                // row lane/4, k=(lane%4)*2 — the mma.m16n8k16 B layout.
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

int main(int argc, char** argv) {
    // mode 0: full check; mode 1: one-hot weight probe — w[co0][k0][c3]=1,
    // x[0][c]=c+1 -> out[t][0] must be 4.0, all else 0. Any other nonzero
    // reveals the actual (co,k,c) the mma B fragment read.
    const int mode = argc > 1 ? atoi(argv[1]) : 0;
    const int N = 64, CI = 128, Co = 64, V = 27, K = V * CI;
    std::vector<__half> hx((size_t)(N + 1) * CI);
    // deterministic distinct values: x[t][c] = (t*7 + c*3) % 101 / 101 - .5
    for (int t = 0; t <= N; t++)
        for (int c = 0; c < CI; c++)
            hx[(size_t)t * CI + c] = __float2half(
                t == N ? 0.f : (mode == 1 ? (float)(c + 1)
                               : ((t * 7 + c * 3) % 101) / 101.f - 0.5f));
    std::vector<int> hidx((size_t)N * V, 0);   // ALL neighbors = row 0
    std::vector<__half> hw((size_t)K * Co, __float2half(0.f));
    if (mode == 1) {
        hw[((size_t)0 * V + 0) * CI + 3] = __float2half(1.f);
    } else {        for (int co = 0; co < Co; co++)
            for (int k = 0; k < V; k++)
                for (int c = 0; c < CI; c++)
                    hw[((size_t)co * V + k) * CI + c] = __float2half(
                        ((co * 13 + k * 5 + c) % 97) / 97.f - 0.5f);
    }
    __half *dx, *dw; int* didx; float* dout;
    CK(cudaMalloc(&dx, hx.size() * 2)); CK(cudaMalloc(&dw, hw.size() * 2));
    CK(cudaMalloc(&didx, hidx.size() * 4));
    CK(cudaMalloc(&dout, (size_t)N * Co * 4));
    CK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(didx, hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice));
    probe_v9<128><<<dim3(1, 1), 256,
        (2 * 64 * 40 + 2 * 64 * 72) * 2>>>(dx, didx, dw, dout, N, Co);
    CK(cudaDeviceSynchronize());
    std::vector<float> out((size_t)N * Co);
    CK(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost));
    if (mode == 1) {
        // one-hot sweep: w[co][k][c]=1 for a grid of positions; x[0][c]=c+1
        // -> out[t][co] must be c+1. Report every mismatch as
        // (co,k,c): expected -> got (got reveals which x channel was read).
        int nbad = 0;
        for (int co = 0; co < Co; co += 7)
            for (int k = 0; k < V; k += 5)
                for (int c = 0; c < CI; c += 11) {
                    std::fill(hw.begin(), hw.end(), __float2half(0.f));
                    hw[((size_t)co * V + k) * CI + c] = __float2half(1.f);
                    CK(cudaMemcpy(dw, hw.data(), hw.size() * 2,
                                  cudaMemcpyHostToDevice));
                    probe_v9<128><<<dim3(1, 1), 256,
        (2 * 64 * 40 + 2 * 64 * 72) * 2>>>(dx, didx, dw, dout, N, Co);
                    CK(cudaDeviceSynchronize());
                    CK(cudaMemcpy(out.data(), dout, out.size() * 4,
                                  cudaMemcpyDeviceToHost));
                    const float got = out[co];   // row 0
                    if (std::abs(got - (float)(c + 1)) > 1e-3f) {
                        if (nbad < 30)
                            printf("  (co%d,k%d,c%d): want %d got %.0f\n",
                                   co, k, c, c + 1, got);
                        nbad++;
                    }
                    // also check no leak into other columns (row 0)
                    for (int c2 = 0; c2 < Co; c2++)
                        if (c2 != co && out[c2] != 0.f) {
                            if (nbad < 30)
                                printf("  LEAK (co%d,k%d,c%d) -> col%d=%.0f\n",
                                       co, k, c, c2, out[c2]);
                            nbad++;
                        }
                }
        printf("one-hot sweep: %d bad\n", nbad);
        return 0;
    }
    // CPU reference: out[t][co] = sum_k sum_c x[0][c] * w[co][k][c]
    // (all idx=0 -> identical for every t)
    std::vector<double> ref(Co, 0.0);
    for (int co = 0; co < Co; co++)
        for (int k = 0; k < V; k++)
            for (int c = 0; c < CI; c++)
                ref[co] += (double)__half2float(hx[c]) *
                           (double)__half2float(hw[((size_t)co * V + k) * CI + c]);
    double maxrel = 0; int bad = 0;
    for (int t = 0; t < N; t++)
        for (int co = 0; co < Co; co++) {
            double den = std::max(1e-3, std::abs(ref[co]));
            double r = std::abs(out[(size_t)t * Co + co] - ref[co]) / den;
            if (r > 1e-2) bad++;
            maxrel = std::max(maxrel, r);
        }
    printf("bad=%d/%zu maxrel=%.3e\n", bad, out.size(), maxrel);
    printf("err map rows 0-15 x cols 0-15 (rel, x=ok):\n");
    for (int t = 0; t < 16; t++) {
        for (int co = 0; co < 16; co++) {
            double den = std::max(1e-3, std::abs(ref[co]));
            double r = std::abs(out[(size_t)t * Co + co] - ref[co]) / den;
            printf("%c", r < 1e-2 ? '.' : 'X');
        }
        printf("  row%02d ref=%.4f got=%.4f\n", t, ref[t < Co ? t : 0],
               out[(size_t)t * Co + 0]);
    }
    // column profile: which co columns are wrong (row 0)
    printf("col err row0:");
    for (int co = 0; co < Co; co++) {
        double den = std::max(1e-3, std::abs(ref[co]));
        double r = std::abs(out[co] - ref[co]) / den;
        if (r > 1e-2) printf(" %d(%.2f)", co, r);
    }
    printf("\nrow err col0:");
    for (int t = 0; t < N; t++) {
        double den = std::max(1e-3, std::abs(ref[0]));
        double r = std::abs(out[(size_t)t * Co] - ref[0]) / den;
        if (r > 1e-2) printf(" %d(%.2f)", t, r);
    }
    printf("\n");
    return 0;
}