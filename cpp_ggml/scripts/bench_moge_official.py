#!/usr/bin/env python3
"""Run the OFFICIAL MoGe evaluation (moge/scripts/eval_baseline.py) for both
the torch baseline and the C++ (ggml) runtime, on the same protocol.

Usage:
  python3 scripts/bench_moge_official.py --side both --subset 20
  python3 scripts/bench_moge_official.py --side both            # full 10 sets

PROTOCOL (identical on both sides — see
cpp_ggml/benchmarks/baselines/mapggml_cpp_moge2.py for the details)
------------------------------------------------------------------------
* metric suite: `--mg moge2` (the pre-MoGe-3 suite: global + metric groups,
  per-segment `points_local_moge2`, boundary F1 at radii 1/2/3).
* benchmark set: `configs/eval/moge2.json` (10 sets, 7500 images) with the
  `data/eval/<name>` paths rewritten to this repo's `data/eval/`.
* resolution: the OFFICIAL `resolution_level` -> `num_tokens` mapping
  (`min_tokens + level/9 * (max_tokens - min_tokens)`, 1200..3600 for
  moge-2-vitl). `--num-tokens` overrides it; use the SAME value for both sides
  or the two runs are not comparable.
* checkpoint: the LOCAL `cpp_ggml/models/pytorch/moge2/model.pt` — the very file
  the converter consumed, so both sides provably read the same weights (the
  official baseline's default for v2 is `Ruicheng/moge-2-vitl-normal`, which
  this GGUF is not).
* `--subset N` keeps every N-th sample of every benchmark (the official
  `EvalDataLoaderPipeline` option); use it for the smoke run.

Outputs: `<out-dir>/<side>_<tag>.json` plus a merged `compare.json` with the
per-benchmark torch-vs-cpp deltas.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CPP = REPO / "cpp_ggml"
MOGE_SRC = CPP / "third_party" / "moge-src"
EVAL_SCRIPT = MOGE_SRC / "moge" / "scripts" / "eval_baseline.py"
TORCH_BASELINE = MOGE_SRC / "baselines" / "moge.py"
CPP_BASELINE = CPP / "benchmarks" / "baselines" / "mapggml_cpp_moge2.py"
DATA_ROOT = REPO / "data" / "eval"


def build_config(subset, benchmarks):
    cfg = json.loads((MOGE_SRC / "configs" / "eval" / "moge2.json").read_text())
    out = {}
    for name, b in cfg.items():
        if benchmarks and name not in benchmarks:
            continue
        b = dict(b)
        b["path"] = str((DATA_ROOT / name).resolve())
        if subset:
            b["subset"] = subset
        out[name] = b
    if not out:
        raise SystemExit(f"no benchmark matched {benchmarks}")
    return out


def run_side(side, args, cfg_path, out_path, log_path):
    # MAPGGML_PYTHON points at a CUDA-torch interpreter: the official harness
    # calls torch.cuda.synchronize() unconditionally, so a CPU-only torch cannot
    # run it at all (same convention as run_mapggml.sh's pi4 spy).
    py = os.environ.get("MAPGGML_PYTHON", sys.executable)
    cmd = [py, str(EVAL_SCRIPT),
           "--baseline", str(TORCH_BASELINE if side == "torch"
                             else CPP_BASELINE),
           "--config", str(cfg_path),
           "--output", str(out_path),
           "--mg", args.mg,
           "--ngpu", "1"]
    if side == "torch":
        cmd += ["--", "--version", "v2",
                "--pretrained", args.pretrained,
                "--resolution_level", str(args.resolution_level)]
        if args.num_tokens:
            cmd += ["--num_tokens", str(args.num_tokens)]
        if args.fp16:
            cmd += ["--fp16"]
    else:
        cmd += ["--", "--cli", args.cli, "--gguf", args.gguf,
                "--resolution_level", str(args.resolution_level),
                "--work_dir", str(Path(args.out_dir) / "work")]
        if args.num_tokens:
            cmd += ["--num_tokens", str(args.num_tokens)]
        if args.f32_accuracy:
            cmd += ["--f32-accuracy"]
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{MOGE_SRC}:{env.get('PYTHONPATH', '')}".rstrip(":")
    env.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    print(f"== {side} ==\n+ {' '.join(cmd)}", flush=True)
    if args.dry_run:
        return None
    t0 = time.time()
    with open(log_path, "w") as lf:
        rc = subprocess.call(cmd, cwd=str(MOGE_SRC), env=env,
                             stdout=lf, stderr=subprocess.STDOUT)
    print(f"   {side} rc={rc} in {time.time() - t0:.1f}s -> {out_path}",
          flush=True)
    if rc != 0:
        print(f"   see {log_path}")
    return rc


def flatten(d):
    """{bench: {group: {metric: value}}} -> {(bench, group, metric): value}."""
    out = {}
    for bench, groups in d.items():
        if not isinstance(groups, dict):
            continue
        for group, metrics in groups.items():
            if not isinstance(metrics, dict):
                continue
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    out[(bench, group, k)] = float(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", default="both",
                    choices=["torch", "cpp", "both"])
    ap.add_argument("--subset", type=int, default=0,
                    help="keep every N-th sample (0 = full)")
    ap.add_argument("--benchmarks", default="",
                    help="comma-separated subset of the config's names")
    ap.add_argument("--mg", default="moge2")
    ap.add_argument("--resolution-level", type=int, default=9)
    ap.add_argument("--num-tokens", type=int, default=0,
                    help="override the resolution_level mapping (0 = official)")
    ap.add_argument("--pretrained",
                    default=str(CPP / "models" / "pytorch" / "moge2" / "model.pt"),
                    help="local ckpt path or HF repo id. Defaults to the LOCAL "
                         "checkpoint the converter consumed, so both sides "
                         "provably read the same weights (the official "
                         "baseline's own default is the *-normal* repo, which "
                         "this GGUF is not).")
    ap.add_argument("--fp16", action="store_true",
                    help="torch side: use_fp16 (the official default is off "
                         "here so both sides run fp32 math)")
    ap.add_argument("--cli", default=str(CPP / "build-cuda" / "bin" / "vggt-cli"))
    ap.add_argument("--gguf", default=str(CPP / "models" / "gguf" / "moge2-f16.gguf"))
    ap.add_argument("--f32-accuracy", action="store_true")
    ap.add_argument("--out-dir", default=str(CPP / "benchmarks" / "results" / "moge2"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--merge-only", action="store_true",
                    help="rebuild compare_<tag>.json from the two existing "
                         "<side>_<tag>.json files without running anything. "
                         "Use after re-running ONE side (e.g. the cpp side "
                         "after a builder fix): the torch side is unchanged, "
                         "so re-running it would only burn GPU time.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or (f"subset{args.subset}" if args.subset else "full")
    cfg = build_config(args.subset,
                       [b for b in args.benchmarks.split(",") if b])
    cfg_path = out_dir / f"config_{tag}.json"
    cfg_path.write_text(json.dumps(cfg, indent=2))
    print(f"config -> {cfg_path} ({len(cfg)} benchmark(s), subset={args.subset})")

    results = {}
    if args.merge_only:
        for side in ("torch", "cpp"):
            p = out_dir / f"{side}_{tag}.json"
            if p.exists():
                results[side] = json.loads(p.read_text())
        print(f"merge-only: {sorted(results)} from {out_dir}")
    else:
        for side in (["torch", "cpp"] if args.side == "both" else [args.side]):
            out_path = out_dir / f"{side}_{tag}.json"
            rc = run_side(side, args, cfg_path, out_path,
                          out_dir / f"{side}_{tag}.log")
            if rc == 0 and out_path.exists():
                results[side] = json.loads(out_path.read_text())

    if len(results) == 2:
        t, c = flatten(results["torch"]), flatten(results["cpp"])
        rows = []
        for k in sorted(set(t) & set(c)):
            tv, cv = t[k], c[k]
            rows.append({"benchmark": k[0], "group": k[1], "metric": k[2],
                         "torch": tv, "cpp": cv, "delta": cv - tv,
                         "abs_delta": abs(cv - tv)})
        cmp_path = out_dir / f"compare_{tag}.json"
        cmp_path.write_text(json.dumps(rows, indent=2))
        worst = max(rows, key=lambda r: r["abs_delta"]) if rows else None
        print(f"\nwrote {cmp_path} ({len(rows)} metric rows)")
        if worst:
            print(f"worst |delta| = {worst['abs_delta']:.5f} "
                  f"({worst['benchmark']} / {worst['group']} / "
                  f"{worst['metric']}: torch {worst['torch']:.5f} vs "
                  f"cpp {worst['cpp']:.5f})")


if __name__ == "__main__":
    main()
