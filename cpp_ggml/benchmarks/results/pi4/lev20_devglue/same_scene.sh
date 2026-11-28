#!/bin/bash
# Same-scene latency: official torch fp32 vs cpp CUDA vs cpp Vulkan, interleaved
# x3 on the teaser frame 512x512 S=2 (geometry only). JSON per run + a pmon
# load snapshot BEFORE and AFTER every run (rule #6: only same-load runs compare).
# usage: cd cpp_ggml && bash benchmarks/results/pi4/lev20_devglue/same_scene.sh <outdir>
set -u
OUT=${1:?outdir}; mkdir -p "$OUT"
PY=${MAPGGML_PYTHON:-$HOME/anaconda3/envs/python3.13/bin/python}
FR=${FRAMES:-/tmp/vggt_smoke/frames_512.bin}
snap() { nvidia-smi pmon -c 1 | awk 'NR>2 && $4!="-" && $4+0>0 {printf "%s@%s%% ", $2, $4}' \
         > "$OUT/$1.pmon"; echo "$(date +%T) $1 load=[$(cat $OUT/$1.pmon)] util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)" >> "$OUT/trajectory.txt"; }
for r in 1 2 3; do
  for who in torch cuda vulkan; do
    snap ${who}_r${r}_start
    case $who in
      torch)   PYTHONPATH=.:.. $PY scripts/bench_torch_pi3x.py --arch pi4 --device cuda \
                 --frames "$FR" --H 512 --W 512 --S 2 --warmup 3 --repeats 10 \
                 --out "$OUT/torch_r$r.json" > "$OUT/torch_r$r.log" 2>&1 ;;
      cuda|vulkan) build-$who/bin/vggt-cli --model models/gguf/pi4-f16.gguf --bin "$FR" \
                 --H 512 --W 512 --S 2 --out-prefix "$OUT/o_${who}_r$r" \
                 --warmup 3 --repeats 10 --timing > "$OUT/${who}_r$r.log" 2>&1
               grep '^{' "$OUT/${who}_r$r.log" | tail -1 > "$OUT/${who}_r$r.json" ;;
    esac
    sleep 2; snap ${who}_r${r}_end
  done
done
python3 - "$OUT" <<'PY'
import json, sys, os
out = sys.argv[1]
for who in ("torch", "cuda", "vulkan"):
    row = []
    for r in (1, 2, 3):
        f = f"{out}/{who}_r{r}.json"
        if not os.path.exists(f) or os.path.getsize(f) == 0:
            row.append("n/a"); continue
        j = json.load(open(f))
        row.append("%.1f" % (j["infer_ms_p50"] if who == "torch" else j["timing_ms"]["inference_p50"]))
    print("%-7s %s" % (who, " / ".join(row)))
PY
