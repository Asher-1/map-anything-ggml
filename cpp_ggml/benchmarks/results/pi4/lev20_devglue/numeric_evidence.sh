#!/bin/bash
# Regenerates numeric_evidence.txt from the output dumps (teaser 512x512 S=2).
# Dumps: /tmp/s7/l20/dump3 (pre alias-leaf fix: <be>_on_r{1,5}) and
#        /tmp/s7/l20/dump4 (final build: <build>_<w>_{on,off}; CPU has no OFF).
# LAYOUT (iron rule #4): every file is a flat f32 C-order buffer;
#   depth/conf: (S, H, W) -> pixel n = w + W*h fastest; local/points: (S,H,W,3).
cd "$(dirname "$0")" || exit 1
D3=${1:-/tmp/s7/l20/dump3}; D4=${2:-/tmp/s7/l20/dump4}
m() { md5sum < "$1" | cut -c1-8; }
{
echo "== run-order independence, f16, dg ON/OFF, run 1 vs run 5 (md5)"
for b in cuda vulkan; do for d in on off; do for f in depth conf local_points points; do
  a=$(m $D3/${b}_${d}_r1.$f.bin); c=$(m $D3/${b}_${d}_r5.$f.bin)
  echo "$b $d $f r1=$a r5=$c $([ $a = $c ] && echo SAME || echo DIFF)"; done; done; done
echo "== alias-leaf fix: f16 dg ON before (dump3) vs after (dump4), CUDA+Vulkan, 6 files each"
for b in cuda vulkan; do for f in depth conf local_points points pose scale; do
  echo "$b $f pre=$(m $D3/${b}_on_r1.$f.bin) post=$(m $D4/${b}_f16_on.$f.bin)"; done; done
echo "== CPU f32 dg ON after the fix vs pre-fix CPU output"
for f in depth conf local_points points pose scale; do
  echo "cpu f32 $f $([ "$(m $D4/cpu_f32_on.$f.bin)" = "$(m $D3/f32_cpu.$f.bin)" ] && echo SAME || echo DIFF)"; done
python3 - $D3 $D4 <<'PY'
import sys, numpy as np
D3, D4 = sys.argv[1], sys.argv[2]
n = 512*512
def st(D, a, b):
    a = np.fromfile(f'{D}/{a}.depth.bin', dtype=np.float32); b = np.fromfile(f'{D}/{b}.depth.bin', dtype=np.float32)
    d = np.abs(b-a); rel = d/np.maximum(np.abs(a), 1e-6)
    return (f'med|d| {np.median(d):.2e}  med rel {np.median(rel):.1e}  p99 rel {np.percentile(rel,99):.1e}  '
            f'pixels rel>1e-2 {100*(rel>1e-2).mean():.2f}%  rel>5e-2 {(rel>5e-2).sum()}')
def conf(D, a, b):
    a = np.fromfile(f'{D}/{a}.conf.bin', dtype=np.float32); b = np.fromfile(f'{D}/{b}.conf.bin', dtype=np.float32)
    return f'maxabs {np.abs(b-a).max():.2e}  mean|d| {np.abs(b-a).mean():.2e}'
print('== dg ON vs OFF and the cross-backend noise floor (depth / conf), final build')
for w in ('f16', 'f32'):
    print(f'-- {w}')
    print('CUDA off vs VK off   (dg OFF, cross-backend) depth:', st(D4, f'cuda_{w}_off', f'vulkan_{w}_off'))
    print('CUDA on  vs VK on    (dg ON,  cross-backend) depth:', st(D4, f'cuda_{w}_on', f'vulkan_{w}_on'))
    for b in ('cuda', 'vulkan'):
        print(f'{b.upper():6s} off vs on       (same backend, dg)     depth:', st(D4, f'{b}_{w}_off', f'{b}_{w}_on'),
              '| conf:', conf(D4, f'{b}_{w}_off', f'{b}_{w}_on'))
PY
} | tee numeric_evidence.txt
