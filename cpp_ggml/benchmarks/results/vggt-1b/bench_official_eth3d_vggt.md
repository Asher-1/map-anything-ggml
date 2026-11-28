# Official MapAnything ETH3D protocol (random-walk sampling, seed 777, 2 views, 518x336, arch=vggt, torch f32 vs cpp gguf)

sets evaluated: 130 (10 per scene x 13 scenes)

| metric | torch | cpp |
|--------|--------|--------|
| metric_scale_abs_rel | 0.788397 | 0.788409 |
| pointmaps_abs_rel | 0.071762 | 0.071604 |
| pointmaps_inlier_thres_103 | 0.620732 | 0.621883 |
| z_depth_abs_rel | 0.050970 | 0.050924 |
| z_depth_inlier_thres_103 | 0.537935 | 0.539078 |
| ray_dirs_err_deg | 0.829637 | 0.830891 |
| pose_ate_rmse | 0.023508 | 0.023351 |
| pose_auc_5 | 62.923077 | 63.692308 |
| rot_err_deg | 2.300440 | 2.236520 |
| center_err | 4.408365 | 4.404078 |
| rot_auc_30 | 88.641026 | 88.820513 |
