#!/usr/bin/env python3
"""per-kernel-class totals of one nsys sqlite (whole run after the first
kernels = 8 inferences x 2 frames); prints the top classes for ctl vs new."""
import sqlite3, collections, sys
c = sqlite3.connect(sys.argv[1])
names = dict(c.execute("select id,value from StringIds"))
agg = collections.Counter(); cnt = collections.Counter()
for s, e, n in c.execute("select start,end,shortName from CUPTI_ACTIVITY_KIND_KERNEL"):
    n = names[n].split('<')[0].split('(')[0]
    agg[n] += e - s; cnt[n] += 1
tot_t = sum(agg.values()); tot_n = sum(cnt.values())
print(f"total kernels {tot_n}  busy {tot_t/1e6:.1f} ms")
for n, t in agg.most_common(14):
    print(f"{t/1e6:8.2f} ms {cnt[n]:6d}  {n}")
