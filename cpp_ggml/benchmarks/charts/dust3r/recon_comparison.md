# dust3r reconstruction comparison — scene `courtyard`, window [5, np.int64(0)], 512x336

depth = local_points[..., 2] (camera z, metric), scale-aligned
to the GT avg_dis factor (repo protocol); pose diff = cpp vs
torch (mean over views, metric frames).

| metric | torch | f16 | q8_0 | q6_K |
|--------|--------|--------|--------|--------|
| AbsRel | 0.132069 | 0.132130 | 0.132205 | 0.131909 |
| SqRel | 0.014188 | 0.014200 | 0.014188 | 0.014125 |
| RMSE | 0.112874 | 0.112912 | 0.112756 | 0.112507 |
| RMSE-log | 0.131258 | 0.131323 | 0.131444 | 0.131168 |
| d1 | 0.976821 | 0.976623 | 0.974886 | 0.975525 |
| accuracy | 0.077815 | 0.077851 | 0.077694 | 0.077534 |
| completeness | 0.085391 | 0.085415 | 0.085196 | 0.085047 |
| chamfer | 0.081603 | 0.081633 | 0.081445 | 0.081290 |
| fscore | 0.373848 | 0.373856 | 0.373817 | 0.373657 |
| rot_deg | nan | 0.000000 | 0.019782 | 0.019782 |
| trans_m | nan | 0.000091 | 0.000239 | 0.000371 |
