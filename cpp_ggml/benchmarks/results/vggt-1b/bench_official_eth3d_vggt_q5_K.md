# Official MapAnything ETH3D protocol (random-walk sampling, seed 777, 2 views, 518x336, arch=vggt, torch f32 vs cpp gguf)

sets evaluated: 130 (10 per scene x 13 scenes)

| metric | cpp |
|--------|--------|
| metric_scale_abs_rel | 0.788575 |
| pointmaps_abs_rel | 0.071591 |
| pointmaps_inlier_thres_103 | 0.623860 |
| z_depth_abs_rel | 0.052714 |
| z_depth_inlier_thres_103 | 0.529477 |
| ray_dirs_err_deg | 0.911228 |
| pose_ate_rmse | 0.021950 |
| pose_auc_5 | 62.307692 |
| rot_err_deg | 2.408971 |
| center_err | 4.764471 |
| rot_auc_30 | 87.846154 |
