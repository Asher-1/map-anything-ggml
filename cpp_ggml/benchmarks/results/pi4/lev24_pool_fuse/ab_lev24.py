#!/usr/bin/env python3
"""Interleaved same-binary A/B for lev24 (pi4, teaser 512x512 S=2, CUDA only):
ctl  = MAPGGML_NO_POOLFUSE=1 MAPGGML_NO_TCBIAS=1   (get_rows chain + graph bias add)
pool = MAPGGML_NO_TCBIAS=1                         (fused pool kernel only)
new  = (both on)                                   (fused pool + in-kernel tc bias)
usage: ab_lev24.py <rounds> [tier]        default 6 f16
Behavioural identity: md5_lev24.txt (all arms == the pre-change baseline).
Timing: --warmup 3 --repeats 10, last repeat; desktop load present (pmon),
arms alternate in order every round, 4 s settle between runs (back-to-back
processes showed a stage1 carry-over artifact).
"""
import json, subprocess, statistics, os, sys, time
ROOT = '/home/asher/develop/code/dl/map-anything-ggml/cpp_ggml'
rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 6
tier = sys.argv[2] if len(sys.argv) > 2 else 'f16'
B = f'{ROOT}/build-cuda/bin/vggt-cli'
arms = {'ctl': {'MAPGGML_NO_POOLFUSE': '1', 'MAPGGML_NO_TCBIAS': '1'},
        'pool': {'MAPGGML_NO_TCBIAS': '1'},
        'new': {}}
keys = ['inference_total', 'stage1_backbone', 'stage2_point_head', 'stage3_refiner',
        'refiner_host_idx']
res = {a: {k: [] for k in keys} for a in arms}
nodes = {}
names = list(arms)
for r in range(rounds):
    order = names if r % 2 == 0 else names[::-1]
    for a in order:
        if r or a != names[0]:
            time.sleep(4)
        e = dict(os.environ); e.update(arms[a])
        p = f'/tmp/p5/lev24/ab24_{tier}_{a}'
        cp = subprocess.run([B, '--model', f'models/gguf/pi4-{tier}.gguf', '--bin',
                        '/tmp/vggt_smoke/frames_512.bin', '--H', '512', '--W', '512', '--S', '2',
                        '--out-prefix', p, '--warmup', '3', '--repeats', '10', '--timing'],
                       env=e, capture_output=True, text=True, cwd=ROOT)
        gbl = [l for l in cp.stderr.splitlines() if 'graph B built' in l]
        nodes[a] = gbl[0].split('built (')[1].split(' ')[0] if gbl else '?'
        t = json.load(open(p + '.meta.json'))['timing_ms']
        for k in keys:
            v = t.get(k)
            if v is None:
                continue
            res[a][k].append(v[-1] if isinstance(v, list) else v)
print(f"tier={tier} rounds={rounds} (desktop load present, interleaved, alternating order)")
print('graph B nodes: ' + '  '.join(f"{a}={nodes[a]}" for a in names))
base = names[0]
for k in keys:
    if not res[base][k]:
        continue
    m = {a: statistics.median(res[a][k]) for a in names}
    s = f"{k:20s} {base}={m[base]:8.2f}"
    for a in names[1:]:
        s += f"  {a}={m[a]:8.2f} ({m[a]-m[base]:+6.2f}, {100*(m[a]/m[base]-1):+.1f}%)"
    print(s)
json.dump(res, open(f'/tmp/p5/lev24/ab24_{tier}.json', 'w'))
