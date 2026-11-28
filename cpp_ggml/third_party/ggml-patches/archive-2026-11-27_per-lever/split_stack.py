#!/usr/bin/env python3
"""Split the 21-patch stack into generic + pi4 by line-level attribution.

Scratch clone /tmp/s12/ggml (clean HEAD). Apply the patches one by one, commit
each state, and label every line of every touched file with the patch that
introduced its CURRENT content (a later modification relabels the line). HEAD
lines that a patch modifies/deletes are recorded in modby.

Then diff(HEAD -> final) with -U3 and classify each hunk: all generic -> G,
any pi4 -> P (mixed hunks are reported and go to P, so P's preimage is the
HEAD state in that region and it applies cleanly on G).
"""
import subprocess, re, os, sys, json, collections
SCR = '/tmp/s12/ggml'                      # scratch clone (reset to pristine upstream at start)
HERE = os.path.dirname(os.path.abspath(__file__))
PD = HERE                                   # the 21 archived per-lever patches live next to this script
OUT = '/tmp/s12'
GEN = {1, 2, 4, 5, 6, 8, 11, 12, 13, 22}          # generic (all 7 models); rest = pi4
patches = sorted(f for f in os.listdir(PD) if f.endswith('.patch'))
nums = [int(p[:4]) for p in patches]


def run(*a, cwd=SCR, check=True):
    r = subprocess.run(a, cwd=cwd, capture_output=True, text=True)
    if check and r.returncode != 0:
        sys.exit('FAILED: %s\n%s%s' % (' '.join(a), r.stdout[-2000:], r.stderr[-3000:]))
    return r.stdout


BASE = open(os.path.join(os.path.dirname(HERE), '..', 'ggml', '.git', 'HEAD')).read().split()[1] \
    if os.path.exists(os.path.join(os.path.dirname(HERE), '..', 'ggml', '.git', 'HEAD')) \
    else subprocess.run(['git', '-C', os.path.join(os.path.dirname(HERE), '..', 'ggml'), 'rev-parse', 'HEAD'],
                        capture_output=True, text=True).stdout.strip()
OUT = '/tmp/s12'


def rd(f):
    with open(os.path.join(SCR, f), 'rb') as fh:
        data = fh.read().decode('utf-8', errors='surrogateescape')
    ls = [l + '\n' for l in data.split('\n')]        # git counts '\n' only (not \f, \x85 ...)
    if ls and ls[-1] == '\n':
        ls.pop()                                   # file ends with a newline
    return ls


labels = {}   # f -> [patch idx per line]
hpos = {}     # f -> [HEAD line idx or None]
modby = {}    # (f, head idx) -> patch idx
HUNK = re.compile(r'^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@', re.M)


def patch_files(p):
    out = []
    for l in open(p, encoding='utf-8', errors='replace'):
        if l.startswith('+++ '):
            s = l[4:].strip()
            if s != '/dev/null':
                out.append(s[2:] if s.startswith('b/') else s)
    return out


def init(f, tree):
    # label every line of the PRE-patch version (tree) with -1 = HEAD origin
    if f not in labels:
        r = subprocess.run(['git', 'show', tree + ':' + f], cwd=SCR, capture_output=True)
        ls = []
        if r.returncode == 0:
            data = r.stdout.decode('utf-8', errors='surrogateescape')
            ls = [l + '\n' for l in data.split('\n')]
            if ls and ls[-1] == '\n':
                ls.pop()
        labels[f] = [-1] * len(ls)
        hpos[f] = list(range(len(ls)))


# reset the scratch clone to pristine upstream (idempotent re-runs)
run('git', 'reset', '-q', '--hard')
run('git', 'clean', '-qfdx')
run('git', 'checkout', '-q', '--detach', BASE)   # the pinned upstream commit
trees = [run('git', 'rev-parse', 'HEAD').strip()]   # resolve HEAD BEFORE the first commit
report = []
for k, (num, name) in enumerate(zip(nums, patches)):
    p = os.path.join(PD, name)
    files = patch_files(p)
    run('git', 'apply', '--whitespace=nowarn', p)
    for f in files:
        init(f, trees[-1])
    run('git', 'add', '-f', '--', *files)
    subprocess.run(['git', '-c', 'user.name=s', '-c', 'user.email=s@s', 'commit', '-q', '-m',
                    'p%04d' % num], cwd=SCR, capture_output=True, check=True)
    trees.append(run('git', 'rev-parse', 'HEAD').strip())
    for f in files:
        d = run('git', 'diff', '-U0', '--no-color', trees[-2], trees[-1], '--', f)
        old_l, old_h = labels[f], hpos[f]
        new_l, new_h = [], []
        ptr = 0
        touched = 0
        for m in HUNK.finditer(d):
            a = int(m.group(1)); b = int(m.group(2)) if m.group(2) is not None else 1
            c = int(m.group(3)); dd = int(m.group(4)) if m.group(4) is not None else 1
            first = (a - 1) if b > 0 else a
            new_l += old_l[ptr:first]; new_h += old_h[ptr:first]
            ptr = first
            for i in range(b):
                hl = old_h[ptr + i]
                if hl is not None:
                    modby[(f, hl)] = k
            ptr += b
            new_l += [k] * dd; new_h += [None] * dd
            touched += dd
        new_l += old_l[ptr:]; new_h += old_h[ptr:]
        if len(new_l) != len(rd(f)):
            sys.exit('label length mismatch %s: %d vs %d' % (f, len(new_l), len(rd(f))))
        labels[f], hpos[f] = new_l, new_h
    report.append((num, name, files))
    print('applied', name, len(files), 'files')

final = trees[-1]
run('git', 'diff', '--quiet', final, '--')   # scratch worktree == final tree
json.dump({'trees': trees, 'patches': patches}, open(OUT + '/trees.json', 'w'))

# ---- classify MINIMAL hunks of diff(base, final) -----------------------
CTX = sys.argv[1] if len(sys.argv) > 1 else '0'
d = run('git', 'diff', '-U' + CTX, '--no-color', trees[0], final, '--')
lines = d.splitlines(keepends=True)
sections = []
cur = None
hunk = None
for l in lines:
    if l.startswith('diff --git'):
        cur = {'hdr': [l], 'hunks': []}
        sections.append(cur); hunk = None
        continue
    m = HUNK.match(l)
    if m:
        hunk = {'lines': [l], 'oldpos': int(m.group(1)), 'newpos': int(m.group(3)),
                'minus': [], 'plus': []}
        cur['hunks'].append(hunk)
        continue
    if hunk is None:
        cur['hdr'].append(l)
        if l.startswith('+++ '):
            s_ = l[4:].strip()
            if s_ != '/dev/null':
                cur['file'] = s_[2:] if s_.startswith('b/') else s_
        continue
    hunk['lines'].append(l)
    if l.startswith(' '):
        hunk['oldpos'] += 1; hunk['newpos'] += 1
    elif l.startswith('-'):
        hunk['minus'].append(hunk['oldpos']); hunk['oldpos'] += 1
    elif l.startswith('+'):
        hunk['plus'].append(hunk['newpos']); hunk['newpos'] += 1

mixed = []
stats = collections.Counter()
# hand-split of the 4 -U0 mixed insertion blocks (generic lines kept; the
# rest of each block stays in P). Reviewed by eye in the -U0 diff:
OVERRIDE = {
    ('src/ggml-vulkan/ggml-vulkan.cpp', 1036): [0],            # 0006 pipeline_norm_f16; 0015 lines follow
    ('src/ggml-vulkan/ggml-vulkan.cpp', 5801): [0],            # 0006 create_pipeline; 0015 block follows
    ('src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp', 841): [27, 28, 29],   # 0012 get_rows_vec x2
    ('src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp', 847): [0],            # 0006 norm_f16; 0015 lines follow
}
G = []
for s_ in sections:
    f = s_.get('file')
    keep = []
    for h in s_['hunks']:
        lab = set()
        for pos in h['plus']:
            lab.add(labels[f][pos - 1])
        for hl in h['minus']:
            if (f, hl - 1) in modby:
                lab.add(modby[(f, hl - 1)])
        if -1 in lab:
            stats['UNLABELLED +lines'] += 1
            print('UNLABELLED', f, h['lines'][0].strip())
        lab.discard(-1)
        g = all((nums[i] in GEN) for i in lab)
        p_ = all((nums[i] not in GEN) for i in lab)
        if g:
            keep.append(h); stats['G hunks'] += 1
        elif p_:
            stats['P hunks'] += 1
        elif (f, int(HUNK.match(h['lines'][0]).group(1))) in OVERRIDE:
            # pure-insertion block with generic and pi4 lines adjacent: keep the
            # generic + lines (one consecutive run, 0-based within the block)
            m0 = HUNK.match(h['lines'][0])
            body = h['lines'][1:]
            assert int(m0.group(2) or 1) == 0 and all(l.startswith('+') for l in body), 'not a pure insertion'
            keep_idx = OVERRIDE[(f, int(m0.group(1)))]
            assert keep_idx == list(range(keep_idx[0], keep_idx[0] + len(keep_idx))), 'override must be one run'
            sub = ['@@ -%s,0 +%d,%d @@\n' % (m0.group(1), int(m0.group(3)) + keep_idx[0], len(keep_idx))]
            sub += [body[i] for i in keep_idx]
            keep.append({'lines': sub})
            stats['G hunks (hand-split mixed)'] += 1
        else:
            stats['MIXED'] += 1
            mixed.append((f, h['lines'][0].strip(), sorted(nums[i] for i in lab)))
            stats['P hunks (mixed)'] += 1
    if keep:
        G += s_['hdr']
        for h in keep:
            G += h['lines']
open(OUT + '/G0-zeroctx-generic.patch', 'w').write(''.join(G))
print(dict(stats))
for m in mixed:
    print('MIXED', m)
json.dump(mixed, open(OUT + '/mixed.json', 'w'))
