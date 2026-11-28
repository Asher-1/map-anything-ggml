# Official MapAnything ETH3D protocol (random-walk sampling, seed 777, 2 views, 512x336, arch=vggt_omega, torch f32 vs cpp gguf)

sets evaluated: 130 (10 per scene x 13 scenes)

Official reference (reproduction.md, retrained ckpt, 2-100 views average): AUC 79.53 / ATE 0.009985 / Point Abs 0.026265 / Depth Abs 0.020429

| metric | torch | cpp |
|--------|--------|--------|
| metric_scale_abs_rel | 0.761639 | 0.761733 |
| pointmaps_abs_rel | 0.030182 | 0.030136 |
| pointmaps_inlier_thres_103 | 0.852904 | 0.853595 |
| z_depth_abs_rel | 0.020869 | 0.020877 |
| z_depth_inlier_thres_103 | 0.794813 | 0.795230 |
| ray_dirs_err_deg | 0.996717 | 0.994752 |
| pose_ate_rmse | 0.006574 | 0.006606 |
| pose_auc_5 | 78.153846 | 78.307692 |
| rot_err_deg | 0.681594 | 0.659579 |
| center_err | 1.639859 | 1.648932 |
| rot_auc_30 | 95.564103 | 95.538462 |
