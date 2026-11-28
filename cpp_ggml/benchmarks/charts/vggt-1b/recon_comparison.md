# vggt-1b reconstruction comparison — scene `courtyard`, window [5, np.int64(0)], 518x336

depth = the model's dedicated depth head (z-depth), scale-aligned to the GT avg_dis factor (repo protocol);
pose diff = cpp vs torch (mean over views, quat->se3).

| metric | torch | f16 | q8_0 |
|--------|--------|--------|--------|
| AbsRel | 0.021174 | 0.021101 | 0.021614 |
| SqRel | 0.001089 | 0.001084 | 0.001134 |
| RMSE | 0.023148 | 0.023115 | 0.023571 |
| RMSE-log | 0.058837 | 0.058690 | 0.060364 |
| d1 | 0.982441 | 0.982673 | 0.981650 |
| accuracy | 0.008488 | 0.008456 | 0.008589 |
| completeness | 0.018467 | 0.018422 | 0.018628 |
| chamfer | 0.013477 | 0.013439 | 0.013609 |
| fscore | 0.974106 | 0.974197 | 0.974182 |
| rot_deg | nan | 0.001826 | 0.024416 |
| trans_m | nan | 0.000202 | 0.000468 |
