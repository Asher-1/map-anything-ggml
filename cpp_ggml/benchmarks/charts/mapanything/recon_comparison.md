# mapanything reconstruction comparison — scene `courtyard`, window [5, np.int64(0)], 518x336

depth = local_points[..., 2] (camera z, metric), scale-aligned
to the GT avg_dis factor (repo protocol); pose diff = cpp vs
torch (mean over views, metric frames).

| metric | torch | f16 | q8_0 | q5_K |
|--------|--------|--------|--------|--------|
| AbsRel | 0.077096 | 0.077146 | 0.077233 | 0.077955 |
| SqRel | 0.006985 | 0.006993 | 0.007006 | 0.007112 |
| RMSE | 0.078520 | 0.078560 | 0.078627 | 0.079231 |
| RMSE-log | 0.091700 | 0.091755 | 0.091847 | 0.092669 |
| d1 | 0.990103 | 0.989999 | 0.990102 | 0.990035 |
| accuracy | 0.046351 | 0.046304 | 0.046358 | 0.046751 |
| completeness | 0.060061 | 0.060088 | 0.060155 | 0.060815 |
| chamfer | 0.053206 | 0.053196 | 0.053257 | 0.053783 |
| fscore | 0.587795 | 0.587891 | 0.587566 | 0.585815 |
| rot_deg | nan | 0.008652 | 0.017601 | 0.096725 |
| trans_m | nan | 0.001546 | 0.008054 | 0.035480 |
