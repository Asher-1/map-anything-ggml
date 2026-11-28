# Official MapAnything ETH3D protocol (random-walk sampling, seed 777, 2 views, 518x336, arch=pi3x, torch f32 vs cpp gguf)

sets evaluated: 130 (10 per scene x 13 scenes)

| metric | cpp |
|--------|--------|
| metric_scale_abs_rel | 0.251745 |
| pointmaps_abs_rel | 0.053627 |
| pointmaps_inlier_thres_103 | 0.717496 |
| z_depth_abs_rel | 0.036876 |
| z_depth_inlier_thres_103 | 0.629822 |
| ray_dirs_err_deg | 0.844240 |
| pose_ate_rmse | 0.016198 |
| pose_auc_5 | 65.846154 |
| rot_err_deg | 2.085931 |
| center_err | 3.813709 |
| rot_auc_30 | 89.794872 |
