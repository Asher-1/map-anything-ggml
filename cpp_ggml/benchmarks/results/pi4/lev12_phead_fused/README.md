# lev12 candidate C: phead fused implicit-GEMM 3x3 conv — HONEST NEGATIVE (microbench-only)

Date: 2026-11-25. Lever C from the post-lev11 gap analysis ("phead
im2col write traffic, 9.22 ms/frame, 9x expansion inherent write-bound").
Validated at the MICROBENCH level (tests/phead_conv_bench.cu), NOT
integrated.

## Hypothesis

The finest phead conv {514,514,32}->OC=32 (rep-padded 3x3 s1 p0) writes
a 151 MB im2col-16 buffer (9x expansion) then cuBLAS reads it back for
the GEMM. A fused implicit-GEMM conv gathers the 3x3 neighborhood in
the K loop (input L2-resident, halo reuse via smem) and never
materializes the 9x buffer -> should save the write+read traffic.

## Measurement 1: the current path is COMPUTE-bound, not write-bound

im2col_conv_bench BENCH_CONV (full im2col-f16 + cuBLAS mul_mat, the
lev10 i2c16 phead path), per shape:

| shape | full conv | im2col-16 buffer | write @1TB/s |
|---|---|---|---|
| 3x3 {514,514,32} OC=32 | **1106 us** | 151 MB | 0.15 ms |
| 3x3 {258,258,64} OC=64 | 472 us | 75.5 MB | 0.08 ms |
| 3x3 {130,130,128} OC=512 | 314 us | 37.7 MB | 0.04 ms |
| 1x1 {512,512,32} OC=3 | 198 us | 16.8 MB | 0.02 ms |

The finest conv's im2col WRITE is only ~0.15 ms of the ~1.1 ms total —
the cuBLAS GEMM (M=32, N=262144, K=288, small-N compute-bound) dominates
(~0.95 ms). So "im2col write traffic" is NOT the main cost; eliminating
it cannot save more than ~0.15 ms, and a fused kernel must beat the
WHOLE 1.1 ms conv.

## Measurement 2: a fused scalar-FMA conv is 3x SLOWER

phead_conv_bench.cu `phead_conv_fused<OC,IC,4,2>`: one warp per output
pixel, lane=output channel (OC<=32), block stages its 4x2 tile's input
halo (6x4xIC halves) in smem once, each warp FMAs its 27*IC neighborhood
from smem (9x halo reuse, no im2col). f32 accumulation.

| shape | ggml(im2col+cuBLAS) | fused | speedup | rel-vs-CPU |
|---|---|---|---|---|
| {514,514,32} OC=32 | 1308 us | 3697 us | **0.35x** | 1.5e-6 (CORRECT) |
| {258,258,64} OC=64 | 566 us | 3611 us | 0.16x | 0.5 (lane=co covers only 32/64 ch) |

The finest conv (the actual hotspot) fused kernel is CORRECT (rel-vs-CPU
1.5e-6, validated against an independent CPU golden conv) but 3x slower
than cuBLAS. Scalar FMA cannot match cuBLAS's tensor-core GEMM even with
the im2col traffic eliminated — the SAME lesson as lev7's deep levels
(§5.13: scalar FMA at a fraction of tensor-core throughput). The OC=64
case is additionally incomplete (lane=co design covers 32 channels).

## Caveat: standalone ggml im2col+mul_mat reference anomaly

In this standalone bench the ggml im2col+mul_mat output (gout) diverges
from the CPU golden conv at pixel1+ (pixel0 matches) EVEN with a
dedicated external input buffer (pitfall #16 ruled out). This is a
bench-graph subtlety NOT seen in production: the pi4 gate passes 30/30
and the official ETH3D bench AbsRel delta < 0.13% vs torch. The fused
kernel is therefore validated against the CPU golden ref directly; the
ggml timing is used only as the perf ceiling. (The anomaly does not
affect the NEGATIVE verdict — the fused kernel is slower regardless.)

## Decision: NEGATIVE, no production change

A fused scalar-FMA phead conv loses 3x to cuBLAS; the im2col write is a
minor (~0.15 ms) part of a compute-bound conv. To beat cuBLAS would
need a tensor-core implicit-gemm conv (mma + smem-staged 3x3 windows,
im2col-free) — substantial kernel work with uncertain payoff given
cuBLAS is already efficient and lev7 showed custom tc kernels struggle
to beat cuBLAS except on the gather-bound shallow refiner levels. The
phead im2col write traffic is NOT a productive lever. No ggml patch, no
builder change. phead_conv_bench.cu kept as a documented negative.