# Official MapAnything ETH3D protocol (random-walk sampling, seed 777, 2 views, 518x336, arch=mapanything, torch f32 vs cpp gguf)

sets evaluated: 130 (10 per scene x 13 scenes)

| metric | cpp |
|--------|--------|
| metric_scale_abs_rel | 0.162103 |
| pointmaps_abs_rel | 0.055900 |
| pointmaps_inlier_thres_103 | 0.616129 |
| z_depth_abs_rel | 0.047707 |
| z_depth_inlier_thres_103 | 0.522620 |
| ray_dirs_err_deg | 1.123176 |
| pose_ate_rmse | 0.012575 |
| pose_auc_5 | 55.692308 |
| rot_err_deg | 0.894434 |
| center_err | 4.889368 |
| rot_auc_30 | 86.461538 |
