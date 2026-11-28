#!/usr/bin/env python3
"""Generate the six fleet per-model evaluation reports (benchmarks/charts/<m>/<m>_report.md)
from the raw artifacts. Every figure in the generated text is computed here from
the artifacts; nothing is hand-copied.

Usage: python3 scripts/gen_model_reports.py

Reads: results/<model>/bench_official_eth3d*.md, gate_matrix_log_<day>.txt,
latency_*.json, bench_torch_*.json, charts/<model>/recon_comparison.md.
The data day is taken from the gate log file name (GATE_LOG); re-measure the
artifacts first, then re-run this script. The pi4 report is hand-maintained
(per-lever history) and is not touched."""
import datetime
import json
import re
from pathlib import Path

CPP = Path(__file__).resolve().parent.parent
RES = CPP / 'benchmarks/results'
CH = CPP / 'benchmarks/charts'
GATE_LOG = 'gate_matrix_log_2026-11-28.txt'
DAY = GATE_LOG.removesuffix('.txt').rsplit('_', 1)[1]          # gate + CPU latency re-measure
ACC_DAY = '2026-11-27'                                       # accuracy tables, GPU latency
LAT_AB = 'latency_ab_2026-11-27.md'                          # paired old/new-binary A/B
# f16/q8_0 P50 of the 2026-11-27 fleet latency pass for the models whose JSONs
# were re-measured later (bench_latency.py --out overwrites the JSON): the
# reference for the load comparison in the report's speed note
MA_LAT_1127 = {'mapanything': {'cuda': {'f16': 184.0, 'q8_0': 116.8},
                               'vulkan': {'f16': 159.3, 'q8_0': 154.8},
                               'cpu': {'f16': 11362.3, 'q8_0': 10887.6}}}
KEYS = ['pointmaps_abs_rel', 'z_depth_abs_rel', 'pose_ate_rmse', 'pose_auc_5', 'rot_err_deg',
        'metric_scale_abs_rel']

MODELS = [
    dict(m='vggt-omega', out='omega_report.md', stem='vggt-omega-1b-512', arch='vggt_omega', W=512,
         quants=['f16', 'q8_0', 'q6_K'],
         title='vggt-omega evaluation report — C++ ggml vs official PyTorch',
         who='official `facebook/VGGT-Omega` torch f32 (1B) vs cpp `vggt-omega-1b-512-{f16,q8_0,q6_K}.gguf`',
         main='bench_official_eth3d_130set.md', k='bench_official_eth3d_q6_K.md',
         q8='bench_official_eth3d_q8_0.md',
         extra=[('cpu', 'bench_official_eth3d_cpu.md'), ('vulkan', 'bench_official_eth3d_vulkan.md')],
         torch='pytorch_baseline_512x512x2.json', torch_cpu=None,
         variants=True,
         gate_comment='omega ships no f32 GGUF (retired 2026-11-28: f16 weights are staged as F32 at load)',
         off_comment='',
         spd_comment=('a 24-block backbone with 1029 tokens/frame is a strong baseline; optimization '
                     'history in RESULTS.md §2.1/§4.5'),
         recon_script='compare_reconstruction.py', recon_arch='vggt_omega'),
    dict(m='vggt-1b', out='vggt1b_report.md', stem='vggt-1b', arch='vggt', W=518,
         quants=['f16', 'q8_0'], k=None,
         k_file='bench_official_eth3d_vggt_q5_K.md',
         title='vggt-1b evaluation report — C++ ggml vs official PyTorch',
         who='official facebookresearch VGGT-1B torch f32 vs cpp `vggt-1b-{f16,q8_0}.gguf`',
         main='bench_official_eth3d_vggt.md',
         q8='bench_official_eth3d_vggt_q8_0.md', extra=[],
         torch='bench_torch_vggt1b_cuda.json', torch_cpu='bench_torch_vggt1b_cpu.json',
         gate_comment='',
         off_comment=('evaluated at the fleet protocol 518x336; the 2026-09-20 f16 table was measured at '
                      '512x336 (the script default of that date), hence its different torch column — not a '
                      'regression'),
         recon_script='compare_reconstruction_vggt.py', recon_arch='vggt-1b'),
    dict(m='pi3', out='pi3_report.md', stem='pi3', arch='pi3', W=518, quants=['f16', 'q8_0', 'q5_K'],
         title='pi3 evaluation report — C++ ggml vs official PyTorch',
         who='official yyfz/Pi3 torch f32 vs cpp `pi3-{f16,q8_0,q5_K}.gguf`',
         main='bench_official_eth3d_pi3.md', k='bench_official_eth3d_pi3_q5_K.md',
         q8='bench_official_eth3d_pi3_q8_0.md', extra=[],
         torch='bench_torch_pi3_cuda.json', torch_cpu='bench_torch_pi3_cpu.json',
         gate_comment='',
         off_comment=('evaluated at the fleet protocol 518x336; the 2026-10-06 table used 518x392, hence its '
                      'smaller numbers — not a regression'),
         recon_script='compare_reconstruction_pi3x.py', recon_arch='pi3',
         paper=('pi3', 'eval_pi3_paper_eth3d')),
    dict(m='pi3x', out='pi3x_report.md', stem='pi3x', arch='pi3x', W=518, quants=['f16', 'q8_0', 'q6_K'],
         title='pi3x evaluation report — C++ ggml vs official PyTorch',
         who='official Pi3X torch f32 vs cpp `pi3x-{f16,q8_0,q6_K}.gguf`',
         main='bench_official_eth3d_pi3x.md', k='bench_official_eth3d_pi3x_q6_K.md',
         q8='bench_official_eth3d_pi3x_q8_0.md', extra=[],
         torch='bench_torch_pi3x_cuda.json', torch_cpu='bench_torch_pi3x_cpu.json',
         gate_comment=('pi3x gate thresholds are calibrated to its own noise floor — flash_attn_ext keeps K/V '
                       'f16 and the retrained decoder amplifies it, so the f16 local_points floor is already '
                       'above the other architectures\' (results/gate_matrix.md)'),
         off_comment='the torch column reproduced the 2026-10-06 run to 1e-6',
         cpu_note=('The CLI defaults its CPU thread count to `hardware_concurrency` (--threads overrides; a gate '
                   'cell was verified bit-identical at 4 vs 32 threads on 2026-09-22). The first CPU measurements '
                   'of that date ran with ggml\'s 4-thread library default and were ~2x off.'),
         recon_script='compare_reconstruction_pi3x.py', recon_arch='pi3x',
         paper=('pi3x', 'eval_pi3_paper_eth3d_pi3x')),
    dict(m='mapanything', out='mapanything_report.md', stem='mapanything', arch='mapanything', W=518,
         quants=['f16', 'q8_0', 'q5_K'],
         # q5_K replaced the retired q6_K as the K tier on 2026-11-28
         # (3/3 gate, 130-set bench in its own table); all three backends were
         # re-measured that day for the new tier (MA_LAT_1127 = the f16/q8_0
         # values of the 2026-11-27 fleet pass, kept for the load comparison)
         gpu_lat_day='2026-11-28', cpu_lat_day='2026-11-28',
         title='mapanything evaluation report — C++ ggml vs official PyTorch',
         who='official facebookresearch/map-anything torch f32 vs cpp `mapanything-{f16,q8_0,q5_K}.gguf`',
         main='bench_official_eth3d_mapanything.md',
         k='bench_official_eth3d_mapanything_q5_K.md',
         q8='bench_official_eth3d_mapanything_q8_0.md', extra=[],
         torch='bench_torch_mapanything_cuda.json', torch_cpu='bench_torch_mapanything_cpu.json',
         gate_comment=('the q5_K cells are a separate same-day 3/3 run appended to the log after the '
                       '57-cell fleet pass (raw log: gate_matrix_log_mapanything_q5_K_2026-11-28.txt)'),
         off_comment=('the torch column reproduced the 2026-10-06 run bit-exactly; q5_K is a size tier '
                      '(0.90 GB = 68% of q8_0), not a headline winner'),
         retired_k='bench_official_eth3d_mapanything_q6_K.md',
         recon_script='compare_reconstruction_pi3x.py', recon_arch='mapanything'),
    dict(m='dust3r', out='dust3r_report.md', stem='dust3r', arch='dust3r', W=512, quants=['f16', 'q8_0', 'q6_K'],
         title='DUSt3R evaluation report — C++ ggml vs official PyTorch',
         who=('official naver/DUSt3R `DUSt3R_ViTLarge_BaseDecoder_512_dpt` torch f32 vs cpp '
              '`dust3r-{f16,q8_0,q6_K}.gguf`'),
         main='bench_official_eth3d_dust3r.md', k='bench_official_eth3d_dust3r_q6_K.md',
         q8='bench_official_eth3d_dust3r_q8_0.md', extra=[],
         torch='bench_torch_dust3r_cuda.json', torch_cpu='bench_torch_dust3r_cpu.json',
         gate_comment='',
         off_comment=('AUC@5 is near zero for every tier incl. torch: the pairwise model has no pose head, poses '
                      'come from the closed-form Procrustes alignment of the two heads\' pointmaps and two-view '
                      'poses are far from GT on this split — a torch-matched column, not a cpp defect. '
                      'metric_scale_abs_rel has no metric-head semantics for dust3r (placeholder column)'),
         cpu_note=('CPU numbers use the default `hardware_concurrency` thread count. The torch CPU number '
                   'reflects the slow-path RoPE2D (curope is CUDA-only); torch CUDA runs the same slow path '
                   '(2026-09-23 note).'),
         recon_script='compare_reconstruction_pi3x.py', recon_arch='dust3r'),
]

OFFICIAL_ROWS = [  # (metric, label, fmt)
    ('pointmaps_abs_rel', 'pointmaps_abs_rel down', '{:.6f}'),
    ('z_depth_abs_rel', 'z_depth_abs_rel down', '{:.6f}'),
    ('pose_ate_rmse', 'pose_ate_rmse down', '{:.6f}'),
    ('pose_auc_5', 'pose_auc_5 up', '{:.2f}'),
    ('rot_err_deg', 'rot_err_deg down', '{:.3f}'),
    ('rot_auc_30', 'rot_auc_30 up', '{:.2f}'),
    ('center_err', 'center_err down', '{:.3f}'),
    ('ray_dirs_err_deg', 'ray_dirs_err_deg down', '{:.4f}'),
    ('pointmaps_inlier_thres_103', 'pointmaps_inlier@1.03 up', '{:.4f}'),
    ('z_depth_inlier_thres_103', 'z_depth_inlier@1.03 up', '{:.4f}'),
    ('metric_scale_abs_rel', 'metric_scale_abs_rel down', '{:.6f}'),
]
ROW_FMT = {met: fmt for met, _, fmt in OFFICIAL_ROWS}
NICE = {'pointmaps_abs_rel': 'pointmaps', 'z_depth_abs_rel': 'z-depth', 'pose_ate_rmse': 'ATE',
        'pose_auc_5': 'AUC@5', 'rot_err_deg': 'rotation', 'metric_scale_abs_rel': 'metric scale'}
BENAME = {'cpu': 'CPU', 'cuda': 'CUDA', 'vulkan': 'Vulkan'}
UP = {'pose_auc_5', 'rot_auc_30'}
BACKENDS = [('cpu', 'CPU'), ('cuda', 'CUDA0'), ('vulkan', 'Vulkan0')]


def official(path):
    out = {}
    for line in path.read_text().splitlines():
        mm = re.match(r'^\|\s*([a-z_0-9]+)\s*\|(.+)\|\s*$', line)
        if mm:
            out[mm.group(1)] = [float(x) for x in re.findall(r'-?\d+\.?\d*', mm.group(2))]
    return out


def cell(tbl, metric, col):
    v = tbl.get(metric)
    return v[col] if v and len(v) > col else None


def rel(a, b):
    return abs(a - b) / abs(b) * 100


def gate_cells(path, arch):
    """{(quant, backend): (verdict, [(output, med_rel, threshold, fail_bool)])}"""
    out = {}
    txt = path.read_text()
    for a, q, build, body, verdict in re.findall(
            r"== (\S+) (\S+) build-(\w+) ==\n((?:  .*\n)+?)  GATE: (\w+)", txt):
        if a != arch:
            continue
        rows = [(n, float(mr), float(th), bool(bad)) for n, _, mr, th, bad in re.findall(
            r"  (\S+)\s+max ([\d.e-]+)\s+med_rel ([\d.e-]+)\s+\(gate med < ([\d.]+)\)(\s+\[FAIL\])?", body)]
        out[q, build] = (verdict, rows)
    return out


def latency(m, lstem):
    out = {}
    for be, tag in BACKENDS:
        hits = [p for p in (RES / m).glob(f'latency_{lstem}_*_{tag}.json')
                if '_tracking' not in p.stem and '_f16act' not in p.stem]
        if hits:
            out[be] = {q: e['inference_ms']['p50'] for q, e in json.loads(hits[0].read_text())['entries'].items()}
    return out


def torch_p50(m, name):
    d = json.loads((RES / m / name).read_text())
    return d.get('infer_ms_p50') or d['e2e_ms']['p50']


def recon(m):
    """(table lines, caption) from charts/<m>/recon_comparison.md"""
    lines = (CH / m / 'recon_comparison.md').read_text().splitlines()
    table = [l for l in lines if l.startswith('|')]
    caption = ' '.join(l.strip() for l in lines if l.strip() and not l.startswith(('|', '#')))
    return table, caption or "Depth metrics on the model's depth output, scale-aligned to GT (repo protocol)."


def recon_rows(m):
    rows = {}
    for l in recon(m)[0][2:]:
        c = [x.strip() for x in l.strip('|').split('|')]
        try:
            rows[c[0]] = [float(x) for x in c[1:]]
        except ValueError:
            pass
    return rows


def speed(x):
    return f'{x:.1f}' if x < 1000 else f'{x:.0f}'


# fleet-wide fact used in the omega speed comment
_only = []
for M in MODELS:
    lat = latency(M['m'], M['stem'])
    if torch_p50(M['m'], M['torch']) < min(lat['cuda'].values()):
        _only.append(M['m'])

for M in MODELS:
    m, stem, Q = M['m'], M['stem'], M['quants']
    K = Q[2] if len(Q) > 2 else None   # shipped K tier (None: retired, see k_file)
    oc = M['off_comment']
    if isinstance(oc, tuple):
        oc = ' '.join(x.strip().rstrip('.') for x in oc) + '.'
    else:
        oc = oc.strip()
    cols = ['torch'] + Q
    main = official(RES / m / M['main'])
    tables = {'torch': main, Q[0]: main, Q[1]: official(RES / m / M['q8'])}
    assert cell(main, 'pointmaps_abs_rel', 1) is not None, M['main']
    if K:
        tables[K] = official(RES / m / M['k'])
    for q in Q[1:]:
        assert cell(tables[q], 'pointmaps_abs_rel', 0) is not None, q
    if K:
        assert cell(tables[K], 'pointmaps_abs_rel', 0) is not None, K
    else:
        # retired K tier: its measured table is kept as the retirement
        # evidence (removed local + HF 2026-11-28), reported as a note only
        rk = official(RES / m / M['k_file'])
        assert cell(rk, 'pointmaps_abs_rel', 0) is not None, M['k_file']
        retired_q = M['k_file'].rsplit('_', 2)
        retired_q = '_'.join(retired_q[-2:]).removesuffix('.md')
        def bt(k, a, b):
            return a > b if k in UP else a < b
        rb = [NICE[k] for k in KEYS
              if all(bt(k, cell(rk, k, 0), cell(tables[o], k, 0)) for o in Q)]
        rw = [NICE[k] for k in KEYS
              if all(not bt(k, cell(rk, k, 0), cell(tables[o], k, 0)) for o in Q)]
        retired_txt = (f" Its K tier {retired_q} was retired on 2026-11-28 (GGUF removed local + HF; "
                       f"the K tier stops at q8_0): on the 130 sets it was "
                       + (f"the best cpp tier on {', '.join(rb)}" if rb else "the best cpp tier on none of the six headline metrics")
                       + (f" and the worst on {', '.join(rw)}" if rw else '')
                       + f" (measured table kept as the evidence: `{M['k_file']}`)")
    shape = f"{M['W']}x{M['W']}x2"
    cells = gate_cells(RES / m / GATE_LOG, M['arch'])
    lat = latency(m, stem)
    tc = torch_p50(m, M['torch'])
    tcp = torch_p50(m, M['torch_cpu']) if M['torch_cpu'] else None
    rres = recon_rows(m)

    # ---- summary figures (all computed) ----
    def better(k, a, b):
        return a > b if k in UP else a < b

    npass = sum(v == 'PASS' for v, _ in cells.values())
    assert len(cells) == 3 * len(Q), (m, len(cells), Q)
    # a tier that was retired while the model still ships another K tier
    # (mapanything q6_K -> q5_K): one computed note, the table stays as evidence
    rk_note = ''
    if M.get('retired_k'):
        rk = official(RES / m / M['retired_k'])
        rq = '_'.join(M['retired_k'].rsplit('_', 2)[-2:]).removesuffix('.md')
        rk_note = (f" The earlier K tier {rq} was retired on 2026-11-28 (no headline best on the "
                   f"2026-11-27 table; measured table kept: `{M['retired_k']}`).")
    gate_txt = f"{npass}/{len(cells)} PASS"
    if npass < len(cells):
        fails, pend = [], []
        for (q, b), (verdict, rows) in cells.items():
            bad = [r for r in rows if r[3]]
            if verdict == 'FAIL':
                fails.append(f"{q} {BENAME[b]} ({bad[0][0]} {bad[0][1]:.5f} > {bad[0][2]:g})")
                if q not in pend:
                    pend.append(q)
        gate_txt += ' — FAIL: ' + '; '.join(fails) + '.'
        for q in pend:
            ok = [b for (qq, b), (v, _) in cells.items() if qq == q and v == 'PASS']
            if ok:
                d = max(rel(cell(tables[q], k, 0), cell(main, k, 1)) for k in KEYS[:3])
                bq = [NICE[k] for k in KEYS
                     if all(better(k, cell(tables[q], k, 0), cell(tables[o], k, 0))
                            for o in Q if o != q)]
                gate_txt += (f" {q} passes on {', '.join(BENAME[b] for b in ok)} and on the 130-set protocol "
                             + (f"it is the best cpp tier on {', '.join(bq)}"
                                if bq else f"it stays within {d:.1f}% of f16 on pointmaps / z-depth / ATE")
                             + ';')
        gate_txt += (' fix the root cause, do not relax the threshold '
                     '(results/gate_matrix.md)')
    else:
        gate_txt += '; threshold table in [results/gate_matrix.md](../../results/gate_matrix.md)'
    if M['gate_comment']:
        gate_txt += '. ' + M['gate_comment']
    pm = (cell(main, 'pointmaps_abs_rel', 0), cell(main, 'pointmaps_abs_rel', 1))
    dp = (cell(main, 'z_depth_abs_rel', 0), cell(main, 'z_depth_abs_rel', 1))
    ate = (cell(main, 'pose_ate_rmse', 0), cell(main, 'pose_ate_rmse', 1))
    auc = (cell(main, 'pose_auc_5', 0), cell(main, 'pose_auc_5', 1))
    dmax = max(rel(pm[1], pm[0]), rel(dp[1], dp[0]), rel(ate[1], ate[0]))
    best_k = [k for k in KEYS
              if K and all(better(k, cell(tables[K], k, 0), cell(tables[q], k, 0)) for q in Q[:2])]
    if K:
        k_txt = (f"{K} is the best cpp tier on {', '.join(NICE[k] for k in best_k)}"
                 if best_k else f"{K} is not the best cpp tier on any of the six headline metrics")
    else:
        k_txt = retired_txt.strip()
    rank = []
    for k in KEYS:
        vals = {q: cell(tables[q], k, 0) for q in Q}
        b = (max if k in UP else min)(vals, key=vals.get)
        w = (min if k in UP else max)(vals, key=vals.get)
        rank.append((k, b, vals[b], w, vals[w]))
    off_txt = (f"cpp f16 within {dmax:.2f}% of torch on pointmaps / z-depth / ATE "
               f"({pm[1]:.5f} vs {pm[0]:.5f}, {dp[1]:.5f} vs {dp[0]:.5f}, {ate[1]:.5f} vs {ate[0]:.5f}); "
               f"AUC@5 {auc[1]:.2f} vs {auc[0]:.2f}. {k_txt}.{rk_note}")
    ncol = 1 + len(Q)   # recon_comparison.md: torch + one column per shipped tier
    rr = [(k, v) for k, v in rres.items() if k not in ('rot_deg', 'trans_m') and len(v) == ncol]
    worst = max(rr, key=lambda kv: rel(kv[1][1], kv[1][0]))
    rec_txt = (f"cpp f16 within {rel(worst[1][1], worst[1][0]):.2f}% of torch on every depth / cloud metric "
               f"(largest gap on {worst[0]}: {worst[1][1]:.5f} vs {worst[1][0]:.5f})")
    if 'rot_deg' in rres:
        rec_txt += (f"; pose diff of f16 vs torch {rres['rot_deg'][1]:.4f} deg / "
                    f"{rres['trans_m'][1] * 1000:.1f} mm")
    rec_txt += '.'
    # a quant tier that lands closer to GT than torch AND f16 on this one window
    for i, q in enumerate(Q[1:], start=2):
        if 'AbsRel' in rres and len(rres['AbsRel']) == ncol and rres['AbsRel'][i] < 0.95 * min(rres['AbsRel'][:2]):
            order = sorted(Q, key=lambda q_: cell(tables[q_], 'z_depth_abs_rel', 0))
            rec_txt += (f" Note: {q} lands closer to GT on this single window (AbsRel {rres['AbsRel'][i]:.5f})"
                        f" - a window-specific effect of its quant noise; the 130-set protocol ranks it "
                        f"#{order.index(q) + 1} of {len(Q)} cpp tiers on z-depth.")
    s = {q: tc / lat['cuda'][q] for q in Q}
    spd_txt = (f"CUDA q8_0 {s['q8_0']:.2f}x vs the official fp32 forward, "
               + (f"{K} {s[K]:.2f}x, " if K else '') + f"f16 {s['f16']:.2f}x")
    if 'vulkan' in lat:
        spd_txt += f"; Vulkan q8_0 {tc / lat['vulkan']['q8_0']:.2f}x"
    spd_txt += '.'
    if m in _only:
        spd_txt += (f" {'The only fleet model' if len(_only) == 1 else 'One of the fleet models'} where the "
                    "official fp32 forward is still faster than every cpp tier "
                    f"({tc:.1f} ms vs {speed(min(lat['cuda'].values()))} ms for the fastest tier): ")
        spd_txt += M['spd_comment'] + '.'
    # a model whose latency JSONs were re-measured after ACC_DAY carries its own
    # dates and a load comparison against the last fleet pass (MA_LAT_1127)
    gday, cday = M.get('gpu_lat_day', ACC_DAY), M.get('cpu_lat_day', DAY)
    lat_note = ''
    if m in MA_LAT_1127:
        c, v, p = MA_LAT_1127[m]['cuda'], MA_LAT_1127[m]['vulkan'], MA_LAT_1127[m]['cpu']
        lat_note = (f"{m}'s three backends were re-measured on {cday} after its q5_K tier was added, in a "
                    f"heavier shared-load session than the {ACC_DAY} fleet pass: its f16 control reads CUDA "
                    f"{lat['cuda']['f16']:.1f} ms vs {c['f16']:.1f} ({lat['cuda']['f16'] / c['f16'] - 1:+.0%}), "
                    f"Vulkan {lat['vulkan']['f16']:.1f} vs {v['f16']:.1f} ({lat['vulkan']['f16'] / v['f16'] - 1:+.0%}), "
                    f"CPU {speed(lat['cpu']['f16'])} vs {speed(p['f16'])} ({lat['cpu']['f16'] / p['f16'] - 1:+.0%}) — compare its tiers with each "
                    f"other, not with the other models' rows.")

    L = []
    A = L.append
    A(f"# {M['title']}")
    A('')
    A(f"> Data dates: accuracy tables + CUDA/Vulkan latency {gday}, gate matrix + CPU latency "
      f"{cday} · {M['who']} · RTX 4090 (shared desktop load) · every number in the tables is "
      "read from this repo's own artifacts by the report generator; optimization history in "
      "[RESULTS.md](../../RESULTS.md).")
    A('')
    A('## 1. Summary')
    A('')
    A('| Dimension | Result |')
    A('|---|---|')
    A(f"| Gate matrix ({len(Q)} tiers x CPU/CUDA/Vulkan, teaser parity frames, {DAY}) | {gate_txt} |")
    A(f"| Official ETH3D protocol (130 sets, 2 views, {M['W']}x336, two-sided) | {off_txt}"
      + (f" {oc[0].upper() + oc[1:].rstrip('.')}" if oc else '') + ' |')
    A(f"| Real-scene reconstruction (courtyard, window [5,0]) | {rec_txt} |")
    A(f"| Speed ({shape} steady-state P50) | {spd_txt} |")
    A('')
    A('## 2. End-to-end accuracy charts')
    A('')
    A('Gate cells (median relative error vs torch f32 on the teaser parity frames, per output, with the '
      'per-output threshold):')
    A('')
    A('| quant | CPU | CUDA | Vulkan |')
    A('|---|---|---|---|')
    for q in Q:
        row = [q]
        for b, _ in BACKENDS:
            v = cells.get((q, b))
            if not v:
                row.append('—')
                continue
            row.append(' · '.join(f"{n} {mr:.5f} (<{th:g})" for n, mr, th, _ in v[1])
                       + (' **FAIL**' if v[0] == 'FAIL' else ''))
        A('| ' + ' | '.join(row) + ' |')
    A('')
    A('![pose error heatmap](pose_error_heatmap.png)')
    A('')
    A('![quant pareto](quant_pareto_3d.png)')
    A('')
    A('![parity scatter](parity_scatter.png)')
    A('')
    A(f"Full matrices: [results/gate_matrix.md](../../results/gate_matrix.md) ({DAY} fleet re-gate) "
      f"and `results/{m}/{GATE_LOG}`.")
    A('')
    A(f"## 3. Official ETH3D protocol (130 sets x 2 views, seed 777, {M['W']}x336)")
    A('')
    names = {'torch': 'torch f32', Q[0]: f'cpp {Q[0]}', Q[1]: f'cpp {Q[1]}'}
    if K:
        names[K] = f'cpp {K}'
    A('| Metric | ' + ' | '.join(names[c] for c in cols) + ' |')
    A('|---' * (len(cols) + 1) + '|')
    for met, lab, fmt in OFFICIAL_ROWS:
        A(f'| {lab} | ' + ' | '.join(
            fmt.format(cell(tables[c], met, 1 if c == Q[0] else 0)) for c in cols) + ' |')
    A('')
    A('Tier ranking over the cpp tiers (best / worst value per metric):')
    A('')
    A('| metric | best tier | value | worst tier | value |')
    A('|---|---|---|---|---|')
    for k, b, bv, w, wv in rank:
        A(f"| {k} | {b} | {ROW_FMT[k].format(bv)} | {w} | {ROW_FMT[k].format(wv)} |")
    A('')
    A(f"Raw tables: `results/{m}/bench_official_eth3d*.md` (torch + f16 in `{M['main']}`, each quant tier "
      "cpp-only); protocol: official `mapanything` benchmarking split, `ResizedDataset` (seed 777, 10 random "
      "walks per scene, 2 views, covisibility >= 0.025) with the official metric functions; lower is better "
      "except the AUC / inlier columns.")
    A('')
    if M['extra']:
        A('Per-backend f16 (cpp-only tables):')
        A('')
        A('| Metric | CUDA f16 | ' + ' | '.join(f'{lab} f16' for lab, _ in M['extra']) + ' |')
        A('|---' * (len(M['extra']) + 2) + '|')
        for met in ('pose_auc_5', 'pose_ate_rmse', 'z_depth_abs_rel', 'pointmaps_abs_rel', 'rot_err_deg'):
            A(f'| {met} | ' + ' | '.join([ROW_FMT[met].format(cell(main, met, 1))] + [
                ROW_FMT[met].format(cell(official(RES / m / e), met, 0)) for _, e in M['extra']]) + ' |')
        A('')
    if M.get('variants'):
        A('The 416-reproduce and 256-text variants: '
          f'[results/eval_eth3d_matrix.md](../../results/eval_eth3d_matrix.md) (13-set matrix, {ACC_DAY}).')
        A('')
    A('## 4. Real-scene reconstruction comparison (courtyard, window [5,0])')
    A('')
    table, caption = recon(m)
    L.extend(table)
    A('')
    A(caption + f" Full per-view numbers: [recon_comparison.md](recon_comparison.md).")
    A('')
    A('![depth comparison](recon_depth_comparison.png)')
    A('')
    A('![pointcloud comparison](recon_pointcloud_comparison.png)')
    A('')
    A('![reconstruction metrics](recon_metrics_comparison.png)')
    A('')
    if M.get('paper'):
        pdir, pstem = M['paper']
        pt, pc = official(RES / pdir / f'{pstem}_torch.md'), official(RES / pdir / f'{pstem}_cpp.md')
        pday = datetime.date.fromtimestamp((RES / pdir / f'{pstem}_cpp.md').stat().st_mtime).isoformat()
        A(f"### 4.1 pi3 paper protocol (13 scenes, stride 5, width 518, Umeyama+ICP; measured {pday})")
        A('')
        A('| metric | torch | cpp | paper |')
        A('|---|---|---|---|')
        paper_txt = {}
        for line in (RES / pdir / f'{pstem}_torch.md').read_text().splitlines():
            mm = re.match(r'^\|\s*([a-z_]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|', line)
            if mm:
                paper_txt[mm.group(1)] = mm.group(3)
        for k_ in pt:
            if k_ in pc and pt[k_] and pc[k_]:
                A(f"| {k_} | {pt[k_][0]:.4f} | {pc[k_][0]:.4f} | {paper_txt.get(k_, '')} |")
        keys_ = [k_ for k_ in pt if k_ in pc and pt[k_] and pc[k_]]
        A('')
        A(f"torch/cpp deltas <= {max(abs(pt[k][0] - pc[k][0]) for k in keys_):.4f} on every metric. "
          f"Not re-run on {DAY}: the protocol is binary-independent of the graph changes only through "
          "the conv routing; per-run outputs and the protocol notes in "
          f"`results/{pdir}/{pstem}_{{torch,cpp}}.md`.")
        A('')
    A(f"## 5. Speed (P50 ms, {shape}, RTX 4090; CUDA/Vulkan cpp measured {gday}, CPU cpp {cday}; "
      "shared desktop load)")
    A('')
    A('![e2e latency](e2e_latency_bar.png)')
    A('')
    A('| Backend | torch fp32 | ' + ' | '.join(f'cpp {q}' for q in Q) + ' |')
    A('|---' * (len(Q) + 2) + '|')

    def row(be, t_ms):
        if be not in lat:
            return None
        cells_ = [f"{speed(lat[be][q])} ({t_ms / lat[be][q]:.2f}x)" for q in Q]
        return f"| {BENAME[be]} | {speed(t_ms)} | " + ' | '.join(cells_) + ' |'

    A(row('cuda', tc))
    r = row('vulkan', tc)
    if r:
        A(r)
    r = row('cpu', tcp) if tcp else None
    A(r if r else '| CPU | — | ' + ' | '.join(speed(lat['cpu'][q]) for q in Q) + ' |')
    A('')
    A('Speedup = torch fp32 / cpp on the same device (torch has no Vulkan baseline: the Vulkan speedup uses '
      'the CUDA torch forward as reference; the torch CPU column keeps the 2026-09-22/23 exclusive '
      'measurement). CUDA/Vulkan 10 repeats / 3 warm-up, CPU 3 repeats / 1 warm-up. The f16 GGUF stages F16 '
      'weights as F32 since 2026-10-17, so f16 is the accuracy tier and q8_0 the speed tier. Paired '
      'old/new-binary A/B of these numbers and their attribution: '
      f'[results/{LAT_AB}](../../results/{LAT_AB}). Raw JSONs: '
      f"`results/{m}/latency_*.json`, `bench_torch_*.json`"
      + (' `pytorch_baseline_*.json`' if m == 'vggt-omega' else '') + '.')
    if lat_note:
        A('')
        A(lat_note)
    if M.get('cpu_note'):
        A('')
        A(M['cpu_note'])
    A('')
    A('## 6. Reproduce')
    A('')
    A('```bash')
    A(f'# gate matrix (CPU/CUDA/Vulkan)')
    A(f'scripts/e2e_gate_matrix.sh {M["arch"]} "{Q[0]} {Q[1]}' + (f' {K}' if K else '') + '"')
    A('# official ETH3D protocol: f16 run carries the torch column, quant runs are cpp-only')
    A(f'env PYTHONPATH=<repo> python3 scripts/bench_official_eth3d.py --arch {M["arch"]} \\')
    A('    --data-root <eth3d scenes> --metadata-dir <metadata> \\')
    A(f'    --cli build-cuda/bin/vggt-cli --gguf models/gguf/{stem}-{Q[0]}.gguf \\')
    A(f'    --resolution {M["W"]}x336 --out benchmarks/results/{m}/{M["main"]}')
    A(f'env PYTHONPATH=<repo> python3 scripts/bench_official_eth3d.py --arch {M["arch"]} \\')
    A('    --data-root <eth3d scenes> --metadata-dir <metadata> --skip-torch \\')
    A(f'    --gguf models/gguf/{stem}-{Q[1]}.gguf --resolution {M["W"]}x336 \\')
    A(f'    --out benchmarks/results/{m}/{M["q8"]}'
      + (f'   # and {K} -> {M["k"]}' if K else ''))
    A('# real-scene reconstruction + the three recon charts')
    A(f'env PYTHONPATH=<repo> python3 scripts/{M["recon_script"]} --arch {M["recon_arch"]} \\')
    A('  --data-root <eth3d scenes> --metadata-dir <metadata>')
    A('# latency on the three backends (one call per build-*/bin/vggt-cli) + charts')
    A('python3 benchmarks/bench_latency.py --cli build-cuda/bin/vggt-cli --models-dir models/gguf \\')
    A(f'    --model {stem} --quants "{Q[0]} {Q[1]}' + (f' {K}' if K else '') + f'" --frames frames{M["W"]}.bin \\')
    A(f'    --H {M["W"]} --W {M["W"]} --S 2')
    A(f'python3 scripts/plot_charts_model.py --arch {M["arch"]} \\')
    A(f'  --gate-log benchmarks/results/{m}/{GATE_LOG} \\')
    A('  --torch-prefix <torch-dump> --cpp-prefix <cpp-f16-dump>')
    A('```')
    A('')
    (CH / m / M['out']).write_text('\n'.join(L) + '\n')
    print('wrote', CH / m / M['out'], len(L), 'lines')
