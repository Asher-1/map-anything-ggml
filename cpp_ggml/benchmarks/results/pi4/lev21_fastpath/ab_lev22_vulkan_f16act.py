#!/usr/bin/env python3
"""Vulkan --f16-act tier: is staged F16 worth its +81 ms load? (Measured
11-27 right before staging was disabled on Vulkan.) Binary on the command
line = a build whose stage16_ok() still allowed Vulkan, arms:
  stage  = default
  cast   = MAPGGML_NO_F16W=1 (in-graph weight casts)
Interleaved 6 rounds (alternating order). Behavioral identity check of the
binary: the stage arm's stderr must log 'island weights staged F16'."""
import json, subprocess, statistics, os, sys
ROOT = '/home/asher/develop/code/dl/map-anything-ggml/cpp_ggml'
B = sys.argv[1]
arms = {'stage': {}, 'cast': {'MAPGGML_NO_F16W': '1'}}
keys = ['inference_total', 'stage1_backbone', 'stage2_point_head', 'stage3_refiner']
res = {a: {k: [] for k in keys} for a in arms}
names = list(arms)
staged_log = {}
for r in range(6):
    for a in (names if r % 2 == 0 else names[::-1]):
        e = dict(os.environ); e.update(arms[a])
        p = f'/tmp/s10/abvk_{a}'
        with open(p + '.err', 'w') as err:
            subprocess.run([B, '--model', 'models/gguf/pi4-f16.gguf', '--bin',
                            '/tmp/vggt_smoke/frames_512.bin', '--H', '512', '--W', '512',
                            '--S', '2', '--out-prefix', p, '--warmup', '3', '--repeats', '10',
                            "--timing", "--f16-act"], env=e, stdout=subprocess.DEVNULL, text=True,
                           cwd=ROOT, stderr=err)
        staged_log[a] = sum('staged F16' in l for l in open(p + '.err'))
        t = json.load(open(p + '.meta.json'))['timing_ms']
        for k in keys:
            v = t.get(k)
            if v is not None:
                res[a][k].append(v[-1] if isinstance(v, list) else v)
print('identity (staged-F16 log lines):', staged_log)
print('backend=vulkan tier=f16 --f16-act rounds=6 (desktop load, interleaved)')
base = 'cast'
for k in keys:
    m = {a: statistics.median(res[a][k]) for a in names}
    print(f"{k:20s} cast={m['cast']:8.2f}  stage={m['stage']:8.2f} ({m['stage']-m['cast']:+6.2f}, {100*(m['stage']/m['cast']-1):+.1f}%)")
json.dump(res, open('/tmp/s10/ab_vk_f16act.json', 'w'))
