# pi4 reconstruction comparison — scene `courtyard`, window [5, np.int64(0)], 512x336

depth = local_points[..., 2] (camera z, metric), scale-aligned
to the GT avg_dis factor (repo protocol); pose diff = cpp vs
torch (mean over views, metric frames).

| metric | torch | f16 | q8_0 |
|--------|--------|--------|--------|
| AbsRel | 0.020717 | 0.021404 | 0.021457 |
| SqRel | 0.000610 | 0.000627 | 0.000625 |
| RMSE | 0.020211 | 0.021022 | 0.021059 |
| RMSE-log | 0.031218 | 0.030851 | 0.030670 |
| d1 | 0.999492 | 0.999484 | 0.999476 |
| accuracy | 0.009768 | 0.010765 | 0.010886 |
| completeness | 0.017025 | 0.017638 | 0.017806 |
| chamfer | 0.013396 | 0.014202 | 0.014346 |
| fscore | 0.982510 | 0.982944 | 0.982723 |
| rot_deg | nan | 0.000000 | 0.114620 |
| trans_m | nan | 0.114171 | 0.198144 |
