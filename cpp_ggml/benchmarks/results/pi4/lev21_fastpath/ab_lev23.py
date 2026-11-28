#!/usr/bin/env python3
"""Interleaved same-binary A/B for lev23 (pi4, teaser 512x512 S=2):
ctl = MAPGGML_NO_AUGCPY=1 (cast + ggml_concat into the sentinel-padded
source), new = cpy straight into a persistent {C, cap+1} buffer whose last
row is zero.  usage: ab_lev23.py <rounds> [tier] [backend]
CUDA only (augcpy is false on Vulkan/CPU -> an empty A/B there).
timing source: <out-prefix>.meta.json -> timing_ms (list with --repeats -> last)
Behavioural identity: md5run.sh (baseline protocol warmup 3 / repeats 10)
gives the same digest for both arms on f16/f32/q8_0, --f16-act and
--tracking. NOTE the digest depends on that protocol: graph B's capacity
grows with the iteration history and a different capacity lets cuBLAS pick
another kernel (md5all.sh's warmup 1 / repeats 2 gives ANOTHER digest for
both arms) -- compare like with like.
"""
import json, subprocess, statistics, os, sys
ROOT = '/home/asher/develop/code/dl/map-anything-ggml/cpp_ggml'
rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 5
tier = sys.argv[2] if len(sys.argv) > 2 else 'f16'
bend = sys.argv[3] if len(sys.argv) > 3 else 'cuda'
B = f'{ROOT}/build-{bend}/bin/vggt-cli'
arms = {'ctl': {'MAPGGML_NO_AUGCPY': '1'}, 'new': {}}
if bend != 'cuda':
    sys.exit('CUDA only: augcpy is a no-op on ' + bend + ' (empty A/B)')
keys = ['inference_total', 'stage1_backbone', 'stage2_point_head', 'stage3_refiner',
        'refiner_host_idx']
res = {a: {k: [] for k in keys} for a in arms}
nodes = {}
names = list(arms)
for r in range(rounds):
    order = names if r % 2 == 0 else names[::-1]
    for a in order:
        e = dict(os.environ); e.update(arms[a])
        p = f'/tmp/s10/ab23_{bend}_{tier}_{a}'
        cp = subprocess.run([B, '--model', f'models/gguf/pi4-{tier}.gguf', '--bin',
                        '/tmp/vggt_smoke/frames_512.bin', '--H', '512', '--W', '512', '--S', '2',
                        '--out-prefix', p, '--warmup', '3', '--repeats', '10', '--timing'],
                       env=e, capture_output=True, text=True, cwd=ROOT)
        # graph B node count: the one log line that differs between the arms
        gbl = [l for l in cp.stderr.splitlines() if 'graph B built' in l]
        nodes[a] = gbl[0].split('built (')[1].split(' ')[0] if gbl else '?'
        t = json.load(open(p + '.meta.json'))['timing_ms']
        for k in keys:
            v = t.get(k)
            if v is None:
                continue
            res[a][k].append(v[-1] if isinstance(v, list) else v)
print(f"backend={bend} tier={tier} rounds={rounds} (desktop load present, interleaved)")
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
json.dump(res, open(f'/tmp/s10/ab23_{bend}_{tier}.json', 'w'))
