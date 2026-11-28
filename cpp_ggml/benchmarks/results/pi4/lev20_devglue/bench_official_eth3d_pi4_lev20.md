# Official MapAnything ETH3D protocol (random-walk sampling, seed 777, 2 views, 512x336, arch=pi4, torch f32 vs cpp gguf)

sets evaluated: 130 (10 per scene x 13 scenes)

| metric | torch | cpp |
|--------|--------|--------|
| metric_scale_abs_rel | 0.197142 | 0.202741 |
| pointmaps_abs_rel | 0.048322 | 0.048481 |
| pointmaps_inlier_thres_103 | 0.690746 | 0.689986 |
| z_depth_abs_rel | 0.037088 | 0.037015 |
| z_depth_inlier_thres_103 | 0.582927 | 0.581222 |
| ray_dirs_err_deg | 1.171342 | 1.170921 |
| pose_ate_rmse | 0.011890 | 0.011859 |
| pose_auc_5 | 63.846154 | 63.846154 |
| rot_err_deg | 1.347133 | 1.298825 |
| center_err | 3.402689 | 3.389134 |
| rot_auc_30 | 90.025641 | 89.948718 |
