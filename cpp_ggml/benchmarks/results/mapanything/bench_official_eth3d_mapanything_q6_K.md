# Official MapAnything ETH3D protocol (random-walk sampling, seed 777, 2 views, 518x336, arch=mapanything, torch f32 vs cpp gguf)

sets evaluated: 130 (10 per scene x 13 scenes)

| metric | cpp |
|--------|--------|
| metric_scale_abs_rel | 0.163732 |
| pointmaps_abs_rel | 0.055577 |
| pointmaps_inlier_thres_103 | 0.617743 |
| z_depth_abs_rel | 0.047057 |
| z_depth_inlier_thres_103 | 0.528878 |
| ray_dirs_err_deg | 1.120492 |
| pose_ate_rmse | 0.012565 |
| pose_auc_5 | 56.153846 |
| rot_err_deg | 0.931204 |
| center_err | 4.764087 |
| rot_auc_30 | 86.666667 |
