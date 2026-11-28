# Official MapAnything ETH3D protocol (random-walk sampling, seed 777, 2 views, 518x336, arch=vggt, torch f32 vs cpp gguf)

sets evaluated: 130 (10 per scene x 13 scenes)

| metric | cpp |
|--------|--------|
| metric_scale_abs_rel | 0.788388 |
| pointmaps_abs_rel | 0.072853 |
| pointmaps_inlier_thres_103 | 0.619693 |
| z_depth_abs_rel | 0.051238 |
| z_depth_inlier_thres_103 | 0.536174 |
| ray_dirs_err_deg | 0.832875 |
| pose_ate_rmse | 0.024033 |
| pose_auc_5 | 63.076923 |
| rot_err_deg | 2.320343 |
| center_err | 4.283040 |
| rot_auc_30 | 88.743590 |
