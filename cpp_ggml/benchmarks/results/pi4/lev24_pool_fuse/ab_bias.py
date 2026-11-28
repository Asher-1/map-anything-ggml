#!/usr/bin/env python3
"""4-arm interleaved A/B to isolate the tc-bias lever from the pool lever
(pi4, teaser 512x512 S=2, CUDA only, same binary):
ctl  = MAPGGML_NO_POOLFUSE=1 MAPGGML_NO_TCBIAS=1
bias = MAPGGML_NO_POOLFUSE=1
pool = MAPGGML_NO_TCBIAS=1
new  = (both on)
usage: ab_bias.py <rounds> [tier]      paired per-round deltas vs ctl are printed too
"""
import json, subprocess, statistics, os, sys, time
ROOT = '/home/asher/develop/code/dl/map-anything-ggml/cpp_ggml'
rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 8
tier = sys.argv[2] if len(sys.argv) > 2 else 'f16'
B = f'{ROOT}/build-cuda/bin/vggt-cli'
arms = {'ctl': {'MAPGGML_NO_POOLFUSE': '1', 'MAPGGML_NO_TCBIAS': '1'},
        'bias': {'MAPGGML_NO_POOLFUSE': '1'},
        'pool': {'MAPGGML_NO_TCBIAS': '1'},
        'new': {}}
keys = ['inference_total', 'stage1_backbone', 'stage2_point_head', 'stage3_refiner',
        'refiner_host_idx']
res = {a: {k: [] for k in keys} for a in arms}
names = list(arms)
for r in range(rounds):
    order = names if r % 2 == 0 else names[::-1]
    for i, a in enumerate(order):
        if r or i:
            time.sleep(4)
        e = dict(os.environ); e.update(arms[a])
        p = f'/tmp/p5/lev24/abb_{tier}_{a}'
        subprocess.run([B, '--model', f'models/gguf/pi4-{tier}.gguf', '--bin',
                        '/tmp/vggt_smoke/frames_512.bin', '--H', '512', '--W', '512', '--S', '2',
                        '--out-prefix', p, '--warmup', '3', '--repeats', '10', '--timing'],
                       env=e, capture_output=True, text=True, cwd=ROOT)
        t = json.load(open(p + '.meta.json'))['timing_ms']
        for k in keys:
            v = t.get(k)
            if v is not None:
                res[a][k].append(v[-1] if isinstance(v, list) else v)
    print(f"round {r}: s3={res['ctl']['stage3_refiner'][-1]:.1f}/{res['bias']['stage3_refiner'][-1]:.1f}/"
          f"{res['pool']['stage3_refiner'][-1]:.1f}/{res['new']['stage3_refiner'][-1]:.1f}  e2e="
          f"{res['ctl']['inference_total'][-1]:.1f}/{res['bias']['inference_total'][-1]:.1f}/"
          f"{res['pool']['inference_total'][-1]:.1f}/{res['new']['inference_total'][-1]:.1f}", flush=True)
print(f"tier={tier} rounds={rounds} (desktop load present, interleaved, alternating order)")
for k in keys:
    if len(res['ctl'][k]) < 2:
        continue
    m = {a: statistics.median(res[a][k]) for a in names}
    s = f"{k:20s}"
    for a in names:
        s += f"  {a}={m[a]:7.2f}"
    s += '   paired(new-ctl)'
    for a in names[1:]:
        d = [res[a][k][i] - res['ctl'][k][i] for i in range(rounds)]
        s += f"  {a}:{statistics.mean(d):+6.2f}+-{statistics.stdev(d)/len(d)**0.5:4.2f}"
    print(s)
json.dump(res, open(f'/tmp/p5/lev24/abb_{tier}.json', 'w'))
