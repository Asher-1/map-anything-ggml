# Official MapAnything ETH3D protocol (random-walk sampling, seed 777, 2 views, 518x336, arch=mapanything, torch f32 vs cpp gguf)

sets evaluated: 130 (10 per scene x 13 scenes)

| metric | cpp |
|--------|--------|
| metric_scale_abs_rel | 0.161538 |
| pointmaps_abs_rel | 0.055478 |
| pointmaps_inlier_thres_103 | 0.616830 |
| z_depth_abs_rel | 0.047178 |
| z_depth_inlier_thres_103 | 0.528669 |
| ray_dirs_err_deg | 1.118773 |
| pose_ate_rmse | 0.012420 |
| pose_auc_5 | 57.846154 |
| rot_err_deg | 0.889797 |
| center_err | 4.687285 |
| rot_auc_30 | 86.948718 |
