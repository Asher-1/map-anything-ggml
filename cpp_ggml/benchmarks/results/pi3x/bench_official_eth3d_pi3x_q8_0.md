# Official MapAnything ETH3D protocol (random-walk sampling, seed 777, 2 views, 518x336, arch=pi3x, torch f32 vs cpp gguf)

sets evaluated: 130 (10 per scene x 13 scenes)

| metric | cpp |
|--------|--------|
| metric_scale_abs_rel | 0.252073 |
| pointmaps_abs_rel | 0.053729 |
| pointmaps_inlier_thres_103 | 0.714451 |
| z_depth_abs_rel | 0.037177 |
| z_depth_inlier_thres_103 | 0.627567 |
| ray_dirs_err_deg | 0.849377 |
| pose_ate_rmse | 0.016390 |
| pose_auc_5 | 67.230769 |
| rot_err_deg | 2.151083 |
| center_err | 3.651163 |
| rot_auc_30 | 90.461538 |
