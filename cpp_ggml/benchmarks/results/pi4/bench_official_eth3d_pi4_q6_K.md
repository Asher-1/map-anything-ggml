# Official MapAnything ETH3D protocol (random-walk sampling, seed 777, 2 views, 512x336, arch=pi4, torch f32 vs cpp gguf)

sets evaluated: 130 (10 per scene x 13 scenes)

| metric | cpp |
|--------|--------|
| metric_scale_abs_rel | 0.207448 |
| pointmaps_abs_rel | 0.049953 |
| pointmaps_inlier_thres_103 | 0.677795 |
| z_depth_abs_rel | 0.037540 |
| z_depth_inlier_thres_103 | 0.575910 |
| ray_dirs_err_deg | 1.189513 |
| pose_ate_rmse | 0.012421 |
| pose_auc_5 | 61.384615 |
| rot_err_deg | 1.409470 |
| center_err | 3.430968 |
| rot_auc_30 | 89.512821 |
