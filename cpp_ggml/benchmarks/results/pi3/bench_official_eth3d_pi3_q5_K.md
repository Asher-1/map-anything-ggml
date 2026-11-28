# Official MapAnything ETH3D protocol (random-walk sampling, seed 777, 2 views, 518x336, arch=pi3, torch f32 vs cpp gguf)

sets evaluated: 130 (10 per scene x 13 scenes)

| metric | cpp |
|--------|--------|
| metric_scale_abs_rel | 0.733777 |
| pointmaps_abs_rel | 0.066001 |
| pointmaps_inlier_thres_103 | 0.658192 |
| z_depth_abs_rel | 0.051694 |
| z_depth_inlier_thres_103 | 0.523510 |
| ray_dirs_err_deg | 1.734087 |
| pose_ate_rmse | 0.015576 |
| pose_auc_5 | 50.461538 |
| rot_err_deg | 1.118054 |
| center_err | 5.498535 |
| rot_auc_30 | 84.692308 |
