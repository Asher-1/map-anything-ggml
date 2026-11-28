# Official MapAnything ETH3D protocol (random-walk sampling, seed 777, 2 views, 512x336, arch=pi4, torch f32 vs cpp f16 gguf)

<!-- lev20 (2026-11-27): cpp side = build-cuda + models/gguf/pi4-f16.gguf (the f16 tier's first
     official-protocol run; the protocol file bench_official_eth3d_pi4.md uses pi4-f32.gguf, see
     bench_official_eth3d_pi4_lev20.md for the like-for-like comparison). torch = python3.13 env
     (2.7.1+cu126), data-root = ~/cloudViewer_data/extract/map_anything_test_data (same zips). -->

sets evaluated: 130 (10 per scene x 13 scenes)

| metric | torch | cpp |
|--------|--------|--------|
| metric_scale_abs_rel | 0.197143 | 0.207679 |
| pointmaps_abs_rel | 0.048321 | 0.048071 |
| pointmaps_inlier_thres_103 | 0.690730 | 0.691041 |
| z_depth_abs_rel | 0.037087 | 0.036774 |
| z_depth_inlier_thres_103 | 0.582951 | 0.585228 |
| ray_dirs_err_deg | 1.171342 | 1.153740 |
| pose_ate_rmse | 0.011891 | 0.011814 |
| pose_auc_5 | 63.846154 | 63.692308 |
| rot_err_deg | 1.347133 | 1.349867 |
| center_err | 3.402689 | 3.288432 |
| rot_auc_30 | 90.025641 | 90.179487 |
