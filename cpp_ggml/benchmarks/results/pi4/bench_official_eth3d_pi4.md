# Official MapAnything ETH3D protocol (random-walk sampling, seed 777, 2 views, 512x336, arch=pi4, torch f32 vs cpp gguf)

sets evaluated: 130 (10 per scene x 13 scenes)

| metric | torch | cpp |
|--------|--------|--------|
| metric_scale_abs_rel | 0.197143 | 0.207679 |
| pointmaps_abs_rel | 0.048321 | 0.048071 |
| pointmaps_inlier_thres_103 | 0.690756 | 0.691041 |
| z_depth_abs_rel | 0.037086 | 0.036774 |
| z_depth_inlier_thres_103 | 0.582950 | 0.585228 |
| ray_dirs_err_deg | 1.171342 | 1.153740 |
| pose_ate_rmse | 0.011890 | 0.011814 |
| pose_auc_5 | 63.846154 | 63.692308 |
| rot_err_deg | 1.347133 | 1.349867 |
| center_err | 3.402820 | 3.288432 |
| rot_auc_30 | 90.025641 | 90.179487 |
