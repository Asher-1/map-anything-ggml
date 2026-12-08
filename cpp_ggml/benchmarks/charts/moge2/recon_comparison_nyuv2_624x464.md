# MoGe-2 reconstruction comparison

- image: `../data/eval/NYUv2/00000/image.jpg`
- geometry: native 464x624, official grid 52x70 (num_tokens=3600) -> encoder 728x980, --out-size 464 624
- cli: `/home/asher/develop/code/dl/map-anything-ggml/cpp_ggml/build-cuda/bin/vggt-cli`
- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)
- all deltas are vs the torch reference

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.77238 | 0.00000 | 289536 |
| f16 | 0.00167 | 0.00474 | 0.000000 | 0.76958 | 0.00362 | 289536 |
| q8_0 | 0.00631 | 0.00283 | 0.000000 | 0.76574 | 0.00860 | 289536 |
