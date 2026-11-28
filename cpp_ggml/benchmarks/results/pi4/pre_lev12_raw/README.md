# pre_lev12_raw — pi4 phase-2 raw A/B artifacts (2026-11-22/23)

Raw per-lever measurements from the phase-2 optimization sprint, moved here
from `results/pi4/` root so the root only carries the canonical current
files. From lev12 on, every lever keeps its raw files inside its own
`results/pi4/lev*/` directory instead; these earlier ones predate that
convention. Nothing here is referenced by a current table — the verdicts and
numbers are recorded in
[`charts/pi4/pi4_report.md`](../../charts/pi4/pi4_report.md) §5.4-§5.10
and in the per-lever READMEs (`lev4_upload_ab/`, `lev5_conv16_ab/`,
`lev7_tc/`, `lev8_dec16/`, `lev9_ph16_ab/`, `lev10_gnmb_i2c16_ab/`,
`lev11_enc16_ab/`, `p0007_negative/`, `p0008_ab/`).

| Group | Files | What they were |
|---|---|---|
| v8 / hostup2 / zserial / zpar | `loaded_day_*_{v8true,hostup2,hostup2_ab6,zserial,zpar_negresult,predead}_r*.json` | loaded-day A/B rounds for the submconv occupancy split (v8), host/upload compression, z-serial tables; zpar = a measured negative |
| deadrow | `loaded_day_*_CUDA0_deadrow.json`, `loaded_day_*_act_r*.json`, `*_def_r*.json` | dead-row skip + encoder F16-activation island default A/B (act = island on, def = off) |
| vk16 | `loaded_day_*_{CUDA0,Vulkan0}_vk16_r*_*.json`, `gate_matrix_pi4_vk16act*.log` | Vulkan refiner im2col-f16 (+ `act` variants), 3 ctrl/new rounds |
| f16act ab | `loaded_day_*_f16act_ab_r*_*.json`, `gate_matrix_pi4_f16act_default.log` | encoder island opt-in A/B |
| tracking A/B | `loaded_day_*_tracking_*_{ctrl,new,def,act}.json` | tracking latency before/after rounds |
| lev4-lev11 gates | `gate_matrix_pi4_lev{4..11}_*.log`, `gate_matrix_pi4_p0007*.log`, `gate_matrix_pi4_p0008*.log`, `gate_matrix_pi4_teaser.log` | per-lever gate runs on the kart/teaser frame sets with/without the island (old patch ids p0007/p0008 = now consolidated into `third_party/ggml-patches/0001`/`0002`) |
| lev6 A/B | `lev6_ab_*_r*.json` | GPU-side refiner index build (lev6), gpu/host split |

The gate logs that `pi4_report.md` still cites by name
(`gate_matrix_pi4_{fused,hostup2,v8,vk16,vk16_teaser,vk16_f16act,zserial,
deadrow,f16act,lev8*,p0005}.log`, `norm_f16_microbench_p0005.log`,
`loaded_day_*_CUDA0_v8.json`, `zdom_shrink.patch`) stay at the root next to
the canonical `gate_matrix_pi4.log` (2026-11-21 gate) and
`lev24_pool_fuse/gate_lev24.log` (current binary, f32/f16/q8_0 x 3 backends,
9/9 PASS).
