# usage: cd cpp_ggml && bash benchmarks/results/pi4/lev20_devglue/ab.sh > ab.jsonl  (interleaved dg OFF/ON x4 per backend)
# usage: ab20.sh ; interleaved ON/OFF x4 (VK off/on, CUDA off/on), JSON lines to stdout
cd /home/asher/develop/code/dl/map-anything-ggml/cpp_ggml
for r in 1 2 3 4; do
  for b in vulkan cuda; do
    for dg in off on; do
      if [ $dg = off ]; then sw="MAPGGML_NO_DEVGLUE=1"; else sw="MAPGGML_DUMMY=1"; fi
      env $sw build-$b/bin/vggt-cli --model models/gguf/pi4-f16.gguf --bin /tmp/vggt_smoke/frames_512.bin --H 512 --W 512 --S 2 --out-prefix /tmp/s7/t/ab20_$b --warmup 3 --repeats 10 --timing 2>&1 | grep '^{' | tail -1 | sed "s/^{/{\"be\":\"$b\",\"dg\":\"$dg\",\"run\":$r,/"
    done
  done
done
