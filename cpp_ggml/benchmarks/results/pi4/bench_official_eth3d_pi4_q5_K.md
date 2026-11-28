# Official MapAnything ETH3D protocol (random-walk sampling, seed 777, 2 views, 512x336, arch=pi4, torch f32 vs cpp gguf)

sets evaluated: 130 (10 per scene x 13 scenes)

| metric | cpp |
|--------|--------|
| metric_scale_abs_rel | 0.169854 |
| pointmaps_abs_rel | 0.052849 |
| pointmaps_inlier_thres_103 | 0.675242 |
| z_depth_abs_rel | 0.039752 |
| z_depth_inlier_thres_103 | 0.550195 |
| ray_dirs_err_deg | 1.348728 |
| pose_ate_rmse | 0.013025 |
| pose_auc_5 | 57.230769 |
| rot_err_deg | 1.538630 |
| center_err | 3.583040 |
| rot_auc_30 | 89.000000 |
