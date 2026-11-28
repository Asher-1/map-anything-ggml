# Official MapAnything ETH3D protocol (random-walk sampling, seed 777, 2 views, 518x336, arch=pi3, torch f32 vs cpp gguf)

sets evaluated: 130 (10 per scene x 13 scenes)

| metric | cpp |
|--------|--------|
| metric_scale_abs_rel | 0.733457 |
| pointmaps_abs_rel | 0.069682 |
| pointmaps_inlier_thres_103 | 0.658975 |
| z_depth_abs_rel | 0.051778 |
| z_depth_inlier_thres_103 | 0.510601 |
| ray_dirs_err_deg | 1.947445 |
| pose_ate_rmse | 0.018086 |
| pose_auc_5 | 52.769231 |
| rot_err_deg | 1.273048 |
| center_err | 5.778470 |
| rot_auc_30 | 84.230769 |
