# Latency A/B — current binary vs the 2026-10-06 tree (2026-11-27)

Purpose: split the latency movement between the 2026-10-06 tables and the
2026-11-27 re-measure into "binary" vs "environment". Two builds of the same
source lineage ran alternating in one session on the shared desktop RTX 4090
(not exclusive): `new` = the current binary (ggml patch stack 0001-0003),
`old` = a worktree build of d76732e (2026-10-06, before the 2026-10-17 F32
staging and the Vulkan levers lev12-17). Same frames (`/tmp/frames512.bin`,
`/tmp/frames518.bin`), same GGUFs, `benchmarks/bench_latency.py --repeats 10
--warmup 3`, two rounds with the order swapped (r1 new-first, r2 old-first).
Only the **paired** deltas are meaningful: the CUDA values match the
same-day latency table within +-5% (pi3, measured in the later round, +12%),
but both binaries ran ~16-22% slower on Vulkan than in that table (desktop
load; the dispatch-bound Vulkan path is the most load-sensitive backend), so
the absolute P50 values here are not the published numbers.

## CUDA (paired P50 ms; delta = new vs old in the same round)

| model | quant | old r1 / r2 | new r1 / r2 | delta r1 / r2 |
|---|---|---|---|---|
| vggt-omega | f16 | 78.3 / 77.8 | 109.4 / 114.2 | **+39.7% / +46.8%** |
| vggt-omega | q8_0 | 72.9 / 72.6 | 71.9 / 75.5 | -1.4% / +4.0% |
| vggt-omega | q6_K | 77.6 / 80.0 | 76.8 / 80.3 | -1.0% / +0.4% |
| dust3r | f16 | 75.8 / 77.7 | 86.5 / 90.9 | **+14.0% / +17.0%** |
| dust3r | q8_0 | 74.7 / 74.8 | 74.8 / 81.2 | +0.0% / +8.5% |
| dust3r | q6_K | 78.3 / 76.6 | 76.3 / 80.7 | -2.6% / +5.4% |
| mapanything | f16 | 143.9 / 141.6 | 177.2 / 186.3 | **+23.2% / +31.6%** |
| mapanything | q8_0 | 116.1 / 113.9 | 110.8 / 119.7 | -4.6% / +5.1% |
| mapanything | q6_K | 122.1 / 122.3 | 122.8 / 128.8 | +0.5% / +5.3% |
| pi3x | f16 | 204.2 / 202.4 | 266.4 / 273.3 | **+30.5% / +35.0%** |
| pi3x | q8_0 | 205.8 / 205.3 | 209.3 / 216.2 | +1.7% / +5.3% |
| pi3x | q6_K | 211.7 / 212.8 | 216.7 / 224.1 | +2.4% / +5.3% |
| pi3 | f16 | 137.4 / 137.8 | 196.2 / 197.6 | **+42.8% / +43.3%** |
| pi3 | q8_0 | 129.8 / 130.0 | 128.8 / 129.2 | -0.7% / -0.6% |
| pi3 | q5_K | 133.6 / 132.9 | 132.4 / 133.5 | -0.8% / +0.4% |
| vggt-1b | f16 | 179.2 / 179.2 | 234.9 / 239.5 | **+31.1% / +33.6%** |
| vggt-1b | q8_0 | 171.3 / 172.1 | 180.3 / 184.0 | +5.2% / +6.9% |
| vggt-1b | q5_K | 173.8 / 172.3 | 184.9 / 185.9 | +6.4% / +7.9% |

Reading:

- **The f16 tier is the one that moved: +14% (dust3r) to +40-47% (omega,
  pi3) on CUDA.** This is the 2026-10-17 change that stages F16-stored
  weights as F32 (the f16 GGUF is the accuracy tier, no longer the speed
  tier) — not a kernel regression. In the 10-06 tree f16 was as fast as
  q8_0 (omega 78 vs 73 ms); today q8_0 is the fastest tier everywhere.
- **The q8_0 / K tiers are unchanged**: r1 is within +-5% for every model
  (mapanything q8_0 -4.6%); the +5% seen in r2 hits all three tiers of every
  model alike (the new binary ran second in r2, load drift). The exception
  is **vggt-1b q8_0/q5_K at +5-8% in both orders** — a small real regression
  that was not pinned to a single lever.

## Vulkan (paired P50 ms)

| model | quant | old r1 / r2 | new r1 / r2 | delta r1 / r2 |
|---|---|---|---|---|
| vggt-omega | f16 | 112.3 / 123.6 | 117.4 / 114.7 | +4.6% / -7.2% |
| vggt-omega | q8_0 | 117.4 / 126.4 | 111.9 / 112.2 | -4.7% / -11.2% |
| vggt-omega | q6_K | 121.0 / 132.8 | 117.8 / 116.4 | -2.6% / -12.4% |
| pi3 | f16 | 147.2 / 165.8 | 146.7 / 150.1 | -0.3% / -9.5% |
| pi3 | q8_0 | 151.8 / 169.1 | 143.8 / 144.8 | -5.2% / -14.4% |
| pi3 | q5_K | 159.7 / 174.8 | 149.3 / 150.1 | -6.5% / -14.1% |
| pi3x | f16 | 272.1 / 291.7 | 302.8 / 294.3 | +11.3% / +0.9% |
| pi3x | q8_0 | 276.8 / 296.1 | 296.6 / 295.5 | +7.2% / -0.2% |
| pi3x | q6_K | 281.4 / 306.8 | 298.9 / 301.0 | +6.2% / -1.9% |
| mapanything | f16 | 167.9 / 179.9 | 192.1 / 187.7 | +14.4% / +4.3% |
| mapanything | q8_0 | 162.5 / 185.6 | 189.0 / 180.6 | +16.3% / -2.7% |
| mapanything | q6_K | 177.0 / 192.3 | 195.4 / 190.8 | +10.4% / -0.8% |
| dust3r | f16 | 77.5 / 81.6 | 90.9 / 88.9 | +17.3% / +8.9% |
| dust3r | q8_0 | 79.9 / 85.1 | 89.3 / 88.8 | +11.8% / +4.4% |
| dust3r | q6_K | 83.5 / 89.0 | 96.2 / 97.0 | +15.2% / +9.0% |
| vggt-1b | f16 | 211.0 / 236.0 | 242.0 / 252.1 | +14.7% / +6.8% |
| vggt-1b | q8_0 | 222.2 / 238.2 | 239.7 / 235.9 | +7.8% / -0.9% |
| vggt-1b | q5_K | 224.8 / 227.8 | 241.6 / 245.3 | +7.5% / +7.7% |

Reading: the Vulkan backend always upcast F16 weights to F32, so the f16 tier
shows no staging step here. The old binary's own round-to-round spread is
5-13% (dispatch-bound backend under desktop load), so only the sign
consistency across the two orders is informative: omega and pi3 are -1 to
-10% (faster; the Vulkan levers lev12-17 landed after 10-06), pi3x +2-6%,
dust3r +8-13%, mapanything +5-9%, vggt-1b +4-11%. The latter are small and
were not attributed to a single lever; the Vulkan latency column in the
model cards is anyway the same-session 11-27 measurement.

Reproduce: build the two trees, then per round
`python3 benchmarks/bench_latency.py --cli <build-cuda/bin/vggt-cli> --model <stem> --quants "f16 q8_0 <K>" --frames /tmp/frames<512|518>.bin --H <n> --W <n> --S 2 --repeats 10 --warmup 3 --out <dir>`
with `--cli build-vulkan/bin/vggt-cli` for the Vulkan rows.
