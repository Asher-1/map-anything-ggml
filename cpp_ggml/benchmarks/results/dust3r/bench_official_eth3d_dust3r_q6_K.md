# Official MapAnything ETH3D protocol (random-walk sampling, seed 777, 2 views, 512x336, arch=dust3r, torch f32 vs cpp gguf)

sets evaluated: 130 (10 per scene x 13 scenes)

| metric | cpp |
|--------|--------|
| metric_scale_abs_rel | 0.897525 |
| pointmaps_abs_rel | 0.101135 |
| pointmaps_inlier_thres_103 | 0.516781 |
| z_depth_abs_rel | 0.102992 |
| z_depth_inlier_thres_103 | 0.302408 |
| ray_dirs_err_deg | 2.421105 |
| pose_ate_rmse | 0.050720 |
| pose_auc_5 | 8.000000 |
| rot_err_deg | 2.787018 |
| center_err | 16.641532 |
| rot_auc_30 | 56.461538 |
