# pi3x reconstruction comparison — scene `courtyard`, window [5, np.int64(0)], 518x336

depth = local_points[..., 2] (camera z, metric), scale-aligned
to the GT avg_dis factor (repo protocol); pose diff = cpp vs
torch (mean over views, metric frames).

| metric | torch | f16 | q8_0 | q6_K |
|--------|--------|--------|--------|--------|
| AbsRel | 0.015778 | 0.015819 | 0.016197 | 0.015835 |
| SqRel | 0.000546 | 0.000550 | 0.000563 | 0.000546 |
| RMSE | 0.020100 | 0.020142 | 0.020413 | 0.020133 |
| RMSE-log | 0.026026 | 0.026198 | 0.026560 | 0.025984 |
| d1 | 0.999368 | 0.999368 | 0.999368 | 0.999361 |
| accuracy | 0.007978 | 0.007912 | 0.008112 | 0.008073 |
| completeness | 0.015649 | 0.015595 | 0.015779 | 0.015778 |
| chamfer | 0.011814 | 0.011753 | 0.011946 | 0.011925 |
| fscore | 0.981636 | 0.981976 | 0.981739 | 0.981686 |
| rot_deg | nan | 0.059347 | 0.098912 | 0.211368 |
| trans_m | nan | 0.006860 | 0.037262 | 0.017413 |
