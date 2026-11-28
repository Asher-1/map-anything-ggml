# Official MapAnything ETH3D protocol (random-walk sampling, seed 777, 2 views, 512x336, arch=dust3r, torch f32 vs cpp gguf)

sets evaluated: 130 (10 per scene x 13 scenes)

| metric | torch | cpp |
|--------|--------|--------|
| metric_scale_abs_rel | 0.897498 | 0.897580 |
| pointmaps_abs_rel | 0.100813 | 0.100882 |
| pointmaps_inlier_thres_103 | 0.517450 | 0.517492 |
| z_depth_abs_rel | 0.103280 | 0.103323 |
| z_depth_inlier_thres_103 | 0.302865 | 0.302606 |
| ray_dirs_err_deg | 2.421607 | 2.422440 |
| pose_ate_rmse | 0.050941 | 0.050951 |
| pose_auc_5 | 7.692308 | 7.384615 |
| rot_err_deg | 2.774616 | 2.745679 |
| center_err | 16.626233 | 16.646534 |
| rot_auc_30 | 56.435897 | 56.333333 |
