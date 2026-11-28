#!/usr/bin/env python3
"""Stage 2 (needs split_stack.py output /tmp/s12/G0-zeroctx-generic.patch and the
scratch clone /tmp/s12/ggml at the 21-patch final state): A = pristine + generic;
0001-generic = diff(base, A); 0002-pi4 = diff(A, final).  Then verify on a third clone:
  pristine -> 0001 -> 0002 == the live worktree (byte-identical), and
  reverse 0002, 0001 == pristine.  Also A alone must apply and reverse cleanly.
"""
import subprocess, os, sys, shutil
OUT = '/tmp/s12'
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, '..', '..', 'ggml'))   # the live pinned submodule
LIVE = SRC
BASE = '456172ec733a135778adcd32d00e576a58232e45'               # ggml v0.24.0 pin
A = OUT + '/gA'
V = OUT + '/gV'


def run(cwd, *a, check=True):
    r = subprocess.run(a, cwd=cwd, capture_output=True, text=True)
    if check and r.returncode != 0:
        sys.exit('FAILED %s in %s\n%s%s' % (' '.join(a), cwd, r.stdout[-3000:], r.stderr[-3000:]))
    return r.stdout + r.stderr


def fresh(d):
    shutil.rmtree(d, ignore_errors=True)
    run(OUT, 'git', 'clone', '-q', '--no-hardlinks', SRC, d)
    run(d, 'git', 'checkout', '-q', '--detach', BASE)
    return run(d, 'git', 'rev-parse', 'HEAD').strip()


def commit(d, msg, *paths):
    run(d, 'git', 'add', '-f', '-A', '--', '.')
    subprocess.run(['git', '-c', 'user.name=s', '-c', 'user.email=s@s', 'commit', '-q', '-m', msg],
                   cwd=d, capture_output=True, check=True)
    return run(d, 'git', 'rev-parse', 'HEAD').strip()


def files_of(p):
    out = []
    for l in open(p, encoding='utf-8', errors='replace'):
        if l.startswith('+++ '):
            s = l[4:].strip()
            if s != '/dev/null':
                out.append(s[2:] if s.startswith('b/') else s)
    return out


fresh(A)
print(run(A, 'git', 'apply', '--unidiff-zero', '--whitespace=nowarn', OUT + '/G0-zeroctx-generic.patch'))
TA = commit(A, 'A = HEAD + generic')
run(A, 'git', 'fetch', '-q', OUT + '/ggml', 'HEAD')
FINAL = run(A, 'git', 'rev-parse', 'FETCH_HEAD').strip()
print('final tree', FINAL, 'live worktree final ==',
      run(OUT + '/ggml', 'git', 'rev-parse', 'HEAD').strip())

g = run(A, 'git', 'diff', '--no-color', BASE, TA)
p = run(A, 'git', 'diff', '--no-color', TA, FINAL)
open(OUT + '/0001-ggml-generic-kernels.patch', 'w').write(g)
open(OUT + '/0002-ggml-pi4-refiner-and-submconv.patch', 'w').write(p)
for n in ('0001-ggml-generic-kernels.patch', '0002-ggml-pi4-refiner-and-submconv.patch'):
    print(n, '+%d -%d hunks=%d files=%d' % (
        sum(1 for l in open(OUT + '/' + n) if l.startswith('+') and not l.startswith('+++')),
        sum(1 for l in open(OUT + '/' + n) if l.startswith('-') and not l.startswith('---')),
        sum(1 for l in open(OUT + '/' + n) if l.startswith('@@')),
        sum(1 for l in open(OUT + '/' + n) if l.startswith('diff --git'))))
    print('   files:', ' '.join(os.path.basename(f) for f in files_of(OUT + '/' + n)))

# ---- verification on a third clone -------------------------------------
fresh(V)
run(V, 'git', 'apply', '--whitespace=nowarn', OUT + '/0001-ggml-generic-kernels.patch')
TV1 = commit(V, 'A')
run(V, 'git', 'apply', '--whitespace=nowarn', OUT + '/0002-ggml-pi4-refiner-and-submconv.patch')
TV2 = commit(V, 'B')
print('A reproduced (tree hash):', run(V, 'git', 'rev-parse', TV1 + '^{tree}').strip() == run(A, 'git', 'rev-parse', TA + '^{tree}').strip())
r = subprocess.run(['diff', '-rq', '-x', '.git', V, LIVE], capture_output=True, text=True)
print('replay (pristine + 0001 + 0002) vs live worktree:', 'BYTE-IDENTICAL' if r.returncode == 0 else 'DIFFERENT\n' + r.stdout[:3000])
# reverse: worktree must equal A after -R 0002, pristine after -R 0001
run(V, 'git', 'apply', '-R', '--whitespace=nowarn', OUT + '/0002-ggml-pi4-refiner-and-submconv.patch')
rr = subprocess.run(['git', 'diff', '--quiet', TV1, '--', '.'], cwd=V, capture_output=True, text=True)
print('after reverse 0002: worktree == A:', 'YES' if rr.returncode == 0 else 'NO\n' + rr.stdout + rr.stderr)
shutil.rmtree(OUT + '/pristine0', ignore_errors=True)
run(OUT, 'git', 'clone', '-q', '--no-hardlinks', SRC, OUT + '/pristine0')
run(OUT + '/pristine0', 'git', 'checkout', '-q', '--detach', BASE)
run(V, 'git', 'apply', '-R', '--whitespace=nowarn', OUT + '/0001-ggml-generic-kernels.patch')
r = subprocess.run(['diff', '-rq', '-x', '.git', V, OUT + '/pristine0'], capture_output=True, text=True)
print('after reverse 0001: back to pristine:', 'YES' if r.returncode == 0 else 'NO\n' + r.stdout[:3000])
