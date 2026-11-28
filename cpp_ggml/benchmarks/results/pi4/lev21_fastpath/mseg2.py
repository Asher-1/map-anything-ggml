#!/usr/bin/env python3
"""nsys attribution of EVERY back-to-back kernel segment (mseg.py prints only the
longest one = the CUDA main graph). The pi4 refiner runs graph B once per frame
(3 iterations each) under CUDA-graph replay, so each graph-B launch is its own
back-to-back segment (gaps <= 300 us).

usage: mseg2.py <sqlite>            list every segment: kernels / wall / top-3 classes
       mseg2.py <sqlite> <lo> <hi> class table summed over segments lo..hi (0-based)
"""
import sqlite3, collections, sys
c = sqlite3.connect(sys.argv[1])
names = dict(c.execute("select id,value from StringIds"))
k = [(s, e, n) for s, e, n in c.execute(
    "select start,end,shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
def short(n):
    n = names[n]
    return n.split('<')[0].split('(')[0]
segs = []
i = 0
while i < len(k):
    j = i + 1
    while j < len(k) and k[j][0] - k[j - 1][1] <= 300_000:
        j += 1
    segs.append((i, j))
    i = j
segs = [s for s in segs if s[1] - s[0] >= 20]
print('segments (>=20 kernels):', len(segs))
def agg(i, j):
    a = collections.Counter(); n = collections.Counter()
    for x in range(i, j):
        s, e, nm = k[x]; a[short(nm)] += e - s; n[short(nm)] += 1
    return a, n
for si, (i, j) in enumerate(segs):
    a, n = agg(i, j)
    top = ', '.join('%s %.1f' % (m, t / 1e6) for m, t in a.most_common(3))
    print('seg %2d  t=%8.1f ms  %5d kernels  wall %7.2f ms  %s' % (
        si, (k[i][0] - k[0][0]) / 1e6, j - i, (k[j - 1][1] - k[i][0]) / 1e6, top))
if len(sys.argv) > 3:
    lo, hi = int(sys.argv[2]), int(sys.argv[3])
    i, j = segs[lo][0], segs[hi - 1][1]
    print('--- classes over segments %d..%d (first seg start -> last seg end)' % (lo, hi - 1))
    a, n = agg(i, j)
    print('total kernel time %.2f ms, %d kernels' % (sum(a.values()) / 1e6, sum(n.values())))
    for m, t in a.most_common(40):
        print('%8.2f ms %5d  %s' % (t / 1e6, n[m], m))
