# Official MapAnything ETH3D protocol (random-walk sampling, seed 777, 2 views, 518x336, arch=mapanything, torch f32 vs cpp gguf)

sets evaluated: 130 (10 per scene x 13 scenes)

| metric | torch | cpp |
|--------|--------|--------|
| metric_scale_abs_rel | 0.161961 | 0.161426 |
| pointmaps_abs_rel | 0.055262 | 0.055238 |
| pointmaps_inlier_thres_103 | 0.617688 | 0.617889 |
| z_depth_abs_rel | 0.046921 | 0.046931 |
| z_depth_inlier_thres_103 | 0.532932 | 0.533211 |
| ray_dirs_err_deg | 1.108497 | 1.106594 |
| pose_ate_rmse | 0.012431 | 0.012407 |
| pose_auc_5 | 57.384615 | 57.538462 |
| rot_err_deg | 0.921459 | 0.915415 |
| center_err | 4.704471 | 4.705695 |
| rot_auc_30 | 86.846154 | 86.871795 |
