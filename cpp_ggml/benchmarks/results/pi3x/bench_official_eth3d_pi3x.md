# Official MapAnything ETH3D protocol (random-walk sampling, seed 777, 2 views, 518x336, arch=pi3x, torch f32 vs cpp gguf)

sets evaluated: 130 (10 per scene x 13 scenes)

| metric | torch | cpp |
|--------|--------|--------|
| metric_scale_abs_rel | 0.250749 | 0.250695 |
| pointmaps_abs_rel | 0.053339 | 0.053457 |
| pointmaps_inlier_thres_103 | 0.718662 | 0.717720 |
| z_depth_abs_rel | 0.036922 | 0.036944 |
| z_depth_inlier_thres_103 | 0.631932 | 0.630637 |
| ray_dirs_err_deg | 0.839608 | 0.848331 |
| pose_ate_rmse | 0.016232 | 0.016259 |
| pose_auc_5 | 66.923077 | 66.461538 |
| rot_err_deg | 2.108082 | 2.164970 |
| center_err | 3.665656 | 3.634045 |
| rot_auc_30 | 90.282051 | 90.358974 |
