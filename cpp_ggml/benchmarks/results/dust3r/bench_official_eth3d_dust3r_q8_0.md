# Official MapAnything ETH3D protocol (random-walk sampling, seed 777, 2 views, 512x336, arch=dust3r, torch f32 vs cpp gguf)

sets evaluated: 130 (10 per scene x 13 scenes)

| metric | cpp |
|--------|--------|
| metric_scale_abs_rel | 0.897517 |
| pointmaps_abs_rel | 0.101011 |
| pointmaps_inlier_thres_103 | 0.517166 |
| z_depth_abs_rel | 0.103191 |
| z_depth_inlier_thres_103 | 0.302190 |
| ray_dirs_err_deg | 2.423967 |
| pose_ate_rmse | 0.050954 |
| pose_auc_5 | 7.384615 |
| rot_err_deg | 2.810471 |
| center_err | 16.642243 |
| rot_auc_30 | 56.307692 |
