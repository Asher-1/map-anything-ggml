# pi3 reconstruction comparison — scene `courtyard`, window [5, np.int64(0)], 518x336

depth = local_points[..., 2] (camera z, metric), scale-aligned
to the GT avg_dis factor (repo protocol); pose diff = cpp vs
torch (mean over views, metric frames).

| metric | torch | f16 | q8_0 | q5_K |
|--------|--------|--------|--------|--------|
| AbsRel | 0.013733 | 0.013639 | 0.013930 | 0.014454 |
| SqRel | 0.000485 | 0.000485 | 0.000491 | 0.000523 |
| RMSE | 0.018421 | 0.018425 | 0.018614 | 0.019172 |
| RMSE-log | 0.023601 | 0.023629 | 0.023719 | 0.024750 |
| d1 | 0.999174 | 0.999159 | 0.999151 | 0.999047 |
| accuracy | 0.007359 | 0.007269 | 0.007322 | 0.006453 |
| completeness | 0.014432 | 0.014343 | 0.014541 | 0.014072 |
| chamfer | 0.010896 | 0.010806 | 0.010931 | 0.010263 |
| fscore | 0.979507 | 0.979542 | 0.979168 | 0.979332 |
| rot_deg | nan | 0.034264 | 0.203816 | 1.300092 |
| trans_m | nan | 0.001656 | 0.004973 | 0.016164 |
