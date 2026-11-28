# lev12 candidate A: deep-level tc co-split grid.z — HONEST NEGATIVE (microbench-only, no production change)

Date: 2026-11-25. Lever A from the post-lev11 gap analysis ("deep tc
co-split grid.z to relieve acc register pressure"). Validated at the
MICROBENCH level (tests/submconv_bench.cu `v14`), NOT integrated — the
microbench is the cheap decisive validator (memory f4ad2f7d: microbench
the shape BEFORE integrating).

## Hypothesis

lev7 (§5.13) left Co>=256 (lvl3/4) on im2col-f16 cuBLAS because tc_v13
holds `acc[NT*16]` registers (NT=ceil(Co/32)=8/16 -> 128/256 f32
regs/thread -> `__launch_bounds__(256,1)` occupancy = 1 block/SM) and
the deep row grid is tiny (lvl4: N/128 = 8 rowblocks for 128 SMs).
Co-split across grid.z gives each block ONE 32-co tile (`acc[16]`,
NT=1) -> high occupancy, and grid.z=NT multiplies the block count to
fill the SMs. Trade-off: A is re-gathered once per co-tile (NT x gather
traffic + NT x ldmatrix/smem reads).

## Implementation (bench only)

`submconv_fused_v14<CI>` in tests/submconv_bench.cu: v13 with the nt
loop replaced by `n0 = blockIdx.z*32`, `acc[16]`, grid
`(rowblocks, ksplit, cotiles)`. split-K (grid.y) retained; co-tiles
write DISJOINT columns (no atomic across grid.z). rel v14 == rel v13
to 3 sig figs at every level -> CORRECT (same summation order).

## Result (RTX 4090, kart 512x512 S=2 shapes, loaded desktop day)

Two runs (microbench_gather.log, microbench_nogather.log). v14 is
consistently SLOWER than v13 at lvl2/3 and never beats cuBLAS at the
deep levels:

| level | N | Co | ggml/cuBLAS | v13 | v14 (co-split) | v14 vs v13 |
|---|---|---|---|---|---|---|
| lvl2 | 16384 | 128 | 0.40 | 0.22-0.24 (1.7-1.8x) | 0.50 (0.78-0.83x) | ~2.1x slower |
| lvl3 | 4096 | 256 | 0.22-0.24 | 0.20-0.25 | 0.44-0.48 (0.49-0.50x) | ~1.9x slower |
| lvl4 | 1024 | 512 | 0.16-0.36 | 0.34 | 0.42-0.45 (0.37-0.86x) | ~1.3x slower |

(Loaded-day cuBLAS variance is large — lvl4 swings 0.164..0.360 between
runs, §6 compositor load. The v14<v13 ordering at lvl2/3 is stable
across BOTH runs and the NOGATHER probe, so the verdict is
load-independent.)

## Mechanism (NOGATHER probe = the discriminator)

BENCH_NOGATHER=1 (all idx=0, L2-resident sequential reads) isolates
GEMM/occupancy from random-gather latency:

- lvl3 NOGATHER: v13 0.200, v14 0.422 — v14 STILL 2.1x slower. So the
  loss is NOT only DRAM gather: each co-split block re-reads A from smem
  (ldmatrix) and re-issues the K-loop for just 1/NT of v13's MMA work.
  v13 amortizes ONE A-load across NT mma tiles; v14 pays NT x the
  ldmatrix + smem + cp.async + mma-issue overhead for the same FLOPs.
- lvl4 NOGATHER: v13 0.341, v14 0.309 — v14 slightly WINS (occupancy
  helps when the row grid is tiniest, 8 rowblocks), but both stay far
  below cuBLAS (0.156). With real gather v14 falls back to 0.418.

The deep K-loop is long (27*Ci/32 = 216 steps at lvl3, 432 at lvl4), so
the per-A-load overhead × NT dominates the occupancy gain. cuBLAS's
deep GEMM tiling already balances occupancy and reuse optimally.

## Decision: NEGATIVE, no production change

Co-split grid.z does not relieve the deep-level bottleneck — it trades
register pressure for NT x A-side reuse loss, which is worse. The
existing hybrid dispatch (v11 lvl0 / v13 lvl1-2 / cuBLAS lvl3-4) stays.
v14 is kept in tests/submconv_bench.cu as a documented negative
exploration (like v9/v10/v12). No ggml patch, no builder change, no
gate/A/B needed (nothing shipped). This CONFIRMS lev7's honest-negative
boundary from the opposite direction: not only does tc lose to cuBLAS
at Co>=256, the obvious occupancy fix (co-split) loses to tc itself.