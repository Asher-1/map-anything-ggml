# Official MapAnything ETH3D protocol (random-walk sampling, seed 777, 2 views, 518x336, arch=pi3, torch f32 vs cpp gguf)

sets evaluated: 130 (10 per scene x 13 scenes)

| metric | torch | cpp |
|--------|--------|--------|
| metric_scale_abs_rel | 0.733245 | 0.733272 |
| pointmaps_abs_rel | 0.072148 | 0.069515 |
| pointmaps_inlier_thres_103 | 0.656779 | 0.657762 |
| z_depth_abs_rel | 0.051099 | 0.050674 |
| z_depth_inlier_thres_103 | 0.508400 | 0.508358 |
| ray_dirs_err_deg | 1.955429 | 1.964691 |
| pose_ate_rmse | 0.019161 | 0.018415 |
| pose_auc_5 | 52.461538 | 52.461538 |
| rot_err_deg | 2.019926 | 1.340276 |
| center_err | 5.735766 | 5.721013 |
| rot_auc_30 | 84.615385 | 84.410256 |
