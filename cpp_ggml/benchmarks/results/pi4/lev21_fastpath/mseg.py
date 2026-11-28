#!/usr/bin/env python3
"""nsys attribution of the CUDA main graph (backbone) — the lev22 nsys table.

usage: mseg.py <sqlite> [lo hi]      sqlite = `nsys export --type sqlite` of a
                                     `nsys profile --trace=cuda` run of vggt-cli
Under CUDA-graph replay the kernels of one graph launch run back-to-back, so
the longest back-to-back run (gaps <= 300 us) is the main graph. Prints its
kernel count / wall time, the kernels following cpy_scalar_contiguous (what
each GEMM output cast fed), and the top kernel classes.
[lo hi] additionally lists kernels lo..hi of the segment.
"""
import sqlite3, collections, sys
c = sqlite3.connect(sys.argv[1])
names = dict(c.execute("select id,value from StringIds"))
k = [(s, e, n) for s, e, n in c.execute(
    "select start,end,shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start")]
i = 0; main = None
while i < len(k):
    j = i + 1
    while j < len(k) and k[j][0] - k[j - 1][1] <= 300_000: j += 1
    if main is None or j - i > main[1] - main[0]: main = (i, j)
    i = j
i, j = main
print('main seg kernels', j - i, 'wall %.1f ms' % ((k[j - 1][1] - k[i][0]) / 1e6))
def short(n):
    n = names[n]
    return n.split('<')[0].split('(')[0]
after = collections.Counter(); after_t = collections.Counter()
prev = None
for idx in range(i, j):
    s, e, n = k[idx]
    sn = short(n)
    if prev == 'cpy_scalar_contiguous':
        after[sn] += 1; after_t[sn] += e - s
    prev = sn
for n, t in after_t.most_common(8): print('%8.2f ms %5d  before %s' % (t / 1e6, after[n], n))
print('--- all kernel classes in main graph')
agg = collections.Counter(); cnt = collections.Counter()
for idx in range(i, j):
    s, e, n = k[idx]; agg[short(n)] += e - s; cnt[short(n)] += 1
for n, t in agg.most_common(30): print('%8.2f ms %5d %s' % (t / 1e6, cnt[n], n))
if len(sys.argv) > 3:
    lo = int(sys.argv[2]); hi = int(sys.argv[3])
    for idx in range(i + lo, i + hi):
        print(idx - i, '%6.1f us %8.1f' % (k[idx][1] - k[idx][0], (k[idx][0] - k[i][0]) / 1e3),
              names[k[idx][2]][:150])
