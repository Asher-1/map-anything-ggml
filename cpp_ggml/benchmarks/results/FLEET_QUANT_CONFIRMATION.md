# Fleet-wide q6_K confirmation — official ETH3D 130 sets, cpp-only, 2026-10-01

Same protocol as the two-sided benches (seed 777, 10 random walks per scene); gates 15/15 (gate_matrix_q6k_fleet.log).

Note (later 2026-10-01): each model now ships exactly ONE measured K
tier. q6_K kept for omega/pi3x/mapanything/dust3r; q5_K kept for pi3
(best depth/rot/ATE/pointmaps) and vggt-1b (best AUC5); the pi3/vggt-1b
q6_K columns above record why their q6_K was removed (no best metric /
weakest tier on 5 of 7 metrics).


===== pi3 =====
| metric | q6_K | q8_0 | q5_K |
|---|---|---|---|
| pointmaps_abs_rel | 0.069685 | 0.069590 | 0.065244 |
| z_depth_abs_rel | 0.048355 | 0.050457 | 0.046483 |
| pose_ate_rmse | 0.018509 | 0.018389 | 0.018289 |
| pose_auc_5 | 51.692308 | 52.923077 | 50.461538 |
| rot_err_deg | 1.577774 | 1.341748 | 1.086058 |
| metric_scale_abs_rel | 0.733665 | 0.733509 | 0.733816 |
verdict: depth q6_K < q8_0, > q5_K | ATE q6_K > q8_0, > q5_K | AUC5 q6_K < q8_0, > q5_K

===== pi3x =====
| metric | q6_K | q8_0 | q5_K |
|---|---|---|---|
| pointmaps_abs_rel | 0.053740 | 0.053749 | 0.054870 |
| z_depth_abs_rel | 0.036885 | 0.037098 | 0.036450 |
| pose_ate_rmse | 0.016311 | 0.016243 | 0.016303 |
| pose_auc_5 | 66.153846 | 67.384615 | 62.461538 |
| rot_err_deg | 2.120841 | 2.121493 | 2.294897 |
| metric_scale_abs_rel | 0.251801 | 0.252437 | 0.243974 |
verdict: depth q6_K < q8_0, > q5_K | ATE q6_K > q8_0, > q5_K | AUC5 q6_K < q8_0, > q5_K

===== mapanything =====
| metric | q6_K | q8_0 | q5_K |
|---|---|---|---|
| pointmaps_abs_rel | 0.055542 | 0.055484 | 0.056155 |
| z_depth_abs_rel | 0.047034 | 0.047245 | 0.047824 |
| pose_ate_rmse | 0.012504 | 0.012431 | 0.012566 |
| pose_auc_5 | 56.307692 | 57.692308 | 56.000000 |
| rot_err_deg | 0.891136 | 0.899451 | 0.895226 |
| metric_scale_abs_rel | 0.164076 | 0.162189 | 0.162483 |
verdict: depth q6_K < q8_0, < q5_K | ATE q6_K > q8_0, < q5_K | AUC5 q6_K < q8_0, > q5_K

===== vggt =====
| metric | q6_K | q8_0 | q5_K |
|---|---|---|---|
| pointmaps_abs_rel | 0.074796 | 0.071394 | 0.074521 |
| z_depth_abs_rel | 0.052635 | 0.051085 | 0.052132 |
| pose_ate_rmse | 0.024855 | 0.022965 | 0.024029 |
| pose_auc_5 | 62.923077 | 63.076923 | 63.692308 |
| rot_err_deg | 2.459645 | 2.192246 | 2.523399 |
| metric_scale_abs_rel | 0.787963 | 0.788386 | 0.788555 |
verdict: depth q6_K > q8_0, > q5_K | ATE q6_K > q8_0, > q5_K | AUC5 q6_K < q8_0, < q5_K

===== dust3r =====
| metric | q6_K | q8_0 | q5_K |
|---|---|---|---|
| pointmaps_abs_rel | 0.101118 | 0.100995 | 0.101499 |
| z_depth_abs_rel | 0.102975 | 0.103174 | 0.103523 |
| pose_ate_rmse | 0.050718 | 0.050953 | 0.051103 |
| pose_auc_5 | 8.000000 | 7.384615 | 7.538462 |
| rot_err_deg | 2.806158 | 2.837423 | 2.844861 |
| metric_scale_abs_rel | 0.897447 | 0.897440 | 0.897507 |
verdict: depth q6_K < q8_0, < q5_K | ATE q6_K < q8_0, < q5_K | AUC5 q6_K > q8_0, > q5_K

===== 2026-11-27 re-check on the re-measured tables (official ETH3D 130 sets, cpp-only columns; f16 from the two-sided table) =====

Graph numerics changed on 2026-10-17 (F16 weights staged as F32, every conv through the F32-im2col path),
so every tier above was re-measured on the current binary (tables: `results/<model>/bench_official_eth3d*.md`;
vggt-1b at 518x336, pi3 at 518x336 since this date). Lower is better except pose_auc_5. Best cpp tier in bold.

===== vggt-omega =====
| metric | f16 | q8_0 | q6_K |
|---|---|---|---|
| pointmaps_abs_rel | **0.030136** | 0.030545 | 0.030312 |
| z_depth_abs_rel | 0.020877 | 0.021093 | **0.020839** |
| pose_ate_rmse | 0.006606 | 0.006610 | **0.006554** |
| pose_auc_5 | **78.31** | 77.54 | 77.38 |
| rot_err_deg | **0.660** | 0.693 | 0.766 |
| metric_scale_abs_rel | 0.761733 | 0.761771 | **0.761323** |
verdict (q6_K is the best cpp tier on): z_depth_abs_rel, pose_ate_rmse, metric_scale_abs_rel

===== pi3 =====
| metric | f16 | q8_0 | q5_K |
|---|---|---|---|
| pointmaps_abs_rel | 0.069515 | 0.069682 | **0.066001** |
| z_depth_abs_rel | **0.050674** | 0.051778 | 0.051694 |
| pose_ate_rmse | 0.018415 | 0.018086 | **0.015576** |
| pose_auc_5 | 52.46 | **52.77** | 50.46 |
| rot_err_deg | 1.340 | 1.273 | **1.118** |
| metric_scale_abs_rel | **0.733272** | 0.733457 | 0.733777 |
verdict (q5_K is the best cpp tier on): pointmaps_abs_rel, pose_ate_rmse, rot_err_deg

===== pi3x =====
| metric | f16 | q8_0 | q6_K |
|---|---|---|---|
| pointmaps_abs_rel | **0.053457** | 0.053729 | 0.053627 |
| z_depth_abs_rel | 0.036944 | 0.037177 | **0.036876** |
| pose_ate_rmse | 0.016259 | 0.016390 | **0.016198** |
| pose_auc_5 | 66.46 | **67.23** | 65.85 |
| rot_err_deg | 2.165 | 2.151 | **2.086** |
| metric_scale_abs_rel | **0.250695** | 0.252073 | 0.251745 |
verdict (q6_K is the best cpp tier on): z_depth_abs_rel, pose_ate_rmse, rot_err_deg

===== mapanything =====
| metric | f16 | q8_0 | q6_K |
|---|---|---|---|
| pointmaps_abs_rel | **0.055238** | 0.055478 | 0.055577 |
| z_depth_abs_rel | **0.046931** | 0.047178 | 0.047057 |
| pose_ate_rmse | **0.012407** | 0.012420 | 0.012565 |
| pose_auc_5 | 57.54 | **57.85** | 56.15 |
| rot_err_deg | 0.915 | **0.890** | 0.931 |
| metric_scale_abs_rel | **0.161426** | 0.161538 | 0.163732 |
verdict (q6_K is the best cpp tier on): none of the six

===== vggt-1b =====
| metric | f16 | q8_0 | q5_K |
|---|---|---|---|
| pointmaps_abs_rel | 0.071604 | 0.072853 | **0.071591** |
| z_depth_abs_rel | **0.050924** | 0.051238 | 0.052714 |
| pose_ate_rmse | 0.023351 | 0.024033 | **0.021950** |
| pose_auc_5 | **63.69** | 63.08 | 62.31 |
| rot_err_deg | **2.237** | 2.320 | 2.409 |
| metric_scale_abs_rel | 0.788409 | **0.788388** | 0.788575 |
verdict (q5_K is the best cpp tier on): pointmaps_abs_rel, pose_ate_rmse

===== dust3r =====
| metric | f16 | q8_0 | q6_K |
|---|---|---|---|
| pointmaps_abs_rel | **0.100882** | 0.101011 | 0.101135 |
| z_depth_abs_rel | 0.103323 | 0.103191 | **0.102992** |
| pose_ate_rmse | 0.050951 | 0.050954 | **0.050720** |
| pose_auc_5 | 7.38 | 7.38 | **8.00** |
| rot_err_deg | **2.746** | 2.810 | 2.787 |
| metric_scale_abs_rel | 0.897580 | **0.897517** | 0.897525 |
verdict (q6_K is the best cpp tier on): z_depth_abs_rel, pose_ate_rmse, pose_auc_5

Decisions left open on 2026-11-27 (closed below): vggt-1b kept q5_K although it was the weakest
tier on depth / AUC@5 / rotation; mapanything kept q6_K although no headline metric
was best at that tier on the re-measured table.

===== 2026-11-28 decisions (shipped tiers; every model ships f16 + q8_0, at most ONE K tier) =====

| model | shipped tiers | K tier is best on (11-27 table) | decision |
|---|---|---|---|
| vggt-omega | f16 / q8_0 / q6_K | depth (0.020839), ATE (0.006554), metric scale | keep — best of the three tiers on both headline depth metrics, 1.05 GB |
| pi3 | f16 / q8_0 / q5_K | pointmaps (0.066001 vs f16 0.069515), ATE, rotation | keep (f16 keeps depth, q8_0 keeps AUC@5) |
| pi3x | f16 / q8_0 / q6_K | depth, ATE, rotation | keep (q8_0 keeps AUC@5, f16 pointmaps / scale) |
| dust3r | f16 / q8_0 / q6_K | depth, ATE, AUC@5 | keep — mildest quantization response in the fleet |
| mapanything | f16 / q8_0 / q5_K | q6_K: none of the six (f16 depth / ATE / pointmaps / scale, q8_0 AUC@5 / rotation) | **q6_K retired** — a tier that is never best is not a Pareto point; q8_0 is the default K tier (best AUC@5 / rotation at 45% of the f16 size). **q5_K shipped later that day as the size tier** (block below) |
| vggt-1b | f16 / q8_0 | q5_K: pointmaps (0.071591 vs f16 0.071604), ATE (0.021950); worst of the three on depth (0.052714), AUC@5 (62.31), rotation (2.409) | **q5_K retired** — its two wins are by 0.02% / 6% over f16 while its three losses are the tier's worst; q8_0 is the default K tier |
| pi4 | f16 / q8_0 | q6_K and q5_K are measured negatives (gate 0/3 each on the 2026-11-28 kart-frame re-run; the worst two tiers on the 130-set table) | ships f16/q8_0 only (f32 retired later that day; q8_0: best cpp pointmaps 0.047853 / depth 0.036651 / ATE 0.011751; neither K file is more than 5% smaller than q8_0) |

Same day, every f32 GGUF was retired too (omega x3, vggt-1b, pi3, pi3x,
mapanything, dust3r, and pi4's later that day): since 2026-10-17 the runtime stages
F16 weights as F32 at load, so the f16 GGUF is numerically the f32 model on
every backend and the f32 files were a 2x-size duplicate. All removals are local
(`cpp_ggml/models/gguf/`) and on HuggingFace `Asher-1/map_anything_vggt` (41 ->
27 -> 26 -> 27 files: README, .gitattributes, 25 GGUFs = 9 stems; omega x3 x3,
pi4 x2, vggt-1b x2, the other four stems x3). The measured tables of the retired tiers stay in
`results/<model>/bench_official_eth3d_*_{q5_K,q6_K}.md` as the evidence for
these decisions; the CUDA/Vulkan latency JSONs of 2026-11-27 keep their rows
(filtered out by the chart scripts — `RETIRED` in `scripts/plot_fleet_comparison.py`).

===== 2026-11-28, later: mapanything q5_K shipped as the size tier =====

q5_K had been removed from mapanything on 2026-10-01 (q6_K was better on all
six metrics, table above). With q6_K retired it was re-converted and
re-measured on the current binary (official ETH3D 130 sets, cpp-only, CUDA,
518x336; torch / f16 from the two-sided table, q6_K = the retired tier's kept
table):

| metric | torch | f16 | q8_0 | q5_K | q6_K (retired) |
|---|---|---|---|---|---|
| pointmaps_abs_rel | 0.055262 | 0.055238 | 0.055478 | 0.055900 | 0.055577 |
| z_depth_abs_rel | 0.046921 | 0.046931 | 0.047178 | 0.047707 | 0.047057 |
| pose_ate_rmse | 0.012431 | 0.012407 | 0.012420 | 0.012575 | 0.012565 |
| pose_auc_5 | 57.384615 | 57.538462 | 57.846154 | 55.692308 | 56.153846 |
| rot_err_deg | 0.921459 | 0.915415 | 0.889797 | 0.894434 | 0.931204 |
| metric_scale_abs_rel | 0.161961 | 0.161426 | 0.161538 | 0.162103 | 0.163732 |
verdict (q5_K is the best shipped cpp tier on): none of the six — weakest of the
three shipped tiers on pointmaps / depth / ATE / AUC@5 / metric scale (+1.65% depth vs f16,
-3.7% AUC@5 vs q8_0), between q8_0 and f16 on rotation.
decision: **shipped as a size tier** — 0.90 GB = 68% of q8_0 / 31% of f16, 2%-4% slower than q8_0
on all three backends, gate 3/3 (CPU depth 0.05029 vs 0.06, margin 16%).
Not a headline tier: pick q8_0 unless the download size matters (the same
positioning as pi3's q5_K). Tables: `mapanything/bench_official_eth3d_mapanything_q5_K.md`,
`mapanything/gate_matrix_log_mapanything_q5_K_2026-11-28.txt`.
