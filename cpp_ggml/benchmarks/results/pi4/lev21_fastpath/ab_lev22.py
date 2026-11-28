#!/usr/bin/env python3
"""Interleaved same-binary A/B: ctl / 2b / 2b2c on CUDA (pi4, teaser 512x512
S=2). usage: ab_lev22.py <rounds> [tier] [backend]
CUDA only: mm16 and the staged F16 weights are both CUDA-only, so on Vulkan
(or CPU) every arm runs the same code (an empty test); the Vulkan --f16-act
measurement made before staging was disabled is ab_lev22_vulkan_f16act.py.
timing source: <out-prefix>.meta.json -> timing_ms (list with --repeats -> last)
"""
import json, subprocess, statistics, os, sys
ROOT = '/home/asher/develop/code/dl/map-anything-ggml/cpp_ggml'
rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 5
tier = sys.argv[2] if len(sys.argv) > 2 else 'f16'
bend = sys.argv[3] if len(sys.argv) > 3 else 'cuda'
B = f'{ROOT}/build-{bend}/bin/vggt-cli'
arms = {'ctl': {'MAPGGML_NO_F16W': '1', 'MAPGGML_NO_MM16': '1'},
        '2b': {'MAPGGML_NO_MM16': '1'},
        '2b2c': {}}
if bend != 'cuda':
    sys.exit('CUDA only: both levers are no-ops on ' + bend + ' (empty A/B)')
keys = ['inference_total', 'stage1_backbone', 'stage2_point_head', 'stage3_refiner',
        'refiner_host_idx']
res = {a: {k: [] for k in keys} for a in arms}
names = list(arms)
for r in range(rounds):
    order = names if r % 2 == 0 else names[::-1]
    for a in order:
        e = dict(os.environ); e.update(arms[a])
        p = f'/tmp/s10/ab3_{bend}_{tier}_{a}'
        subprocess.run([B, '--model', f'models/gguf/pi4-{tier}.gguf', '--bin',
                        '/tmp/vggt_smoke/frames_512.bin', '--H', '512', '--W', '512', '--S', '2',
                        '--out-prefix', p, '--warmup', '3', '--repeats', '10', '--timing'],
                       env=e, capture_output=True, text=True, cwd=ROOT)
        t = json.load(open(p + '.meta.json'))['timing_ms']
        for k in keys:
            v = t.get(k)
            if v is None:
                continue
            res[a][k].append(v[-1] if isinstance(v, list) else v)
print(f"backend={bend} tier={tier} rounds={rounds} (desktop load present, interleaved)")
base = names[0]
for k in keys:
    if not res[base][k]:
        continue
    m = {a: statistics.median(res[a][k]) for a in names}
    s = f"{k:20s} {base}={m[base]:8.2f}"
    for a in names[1:]:
        s += f"  {a}={m[a]:8.2f} ({m[a]-m[base]:+6.2f}, {100*(m[a]/m[base]-1):+.1f}%)"
    print(s)
json.dump(res, open(f'/tmp/s10/ab3_{bend}_{tier}.json', 'w'))
