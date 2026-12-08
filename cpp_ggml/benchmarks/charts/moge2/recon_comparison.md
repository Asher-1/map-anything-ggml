# MoGe-2 reconstruction comparison

- image: `../data/eval/NYUv2/00000/image.jpg`
- geometry: square 518x518 (S=1)
- cli: `/home/asher/develop/code/dl/map-anything-ggml/cpp_ggml/build-cuda/bin/vggt-cli`
- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)
- all deltas are vs the torch reference

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.83797 | 0.00000 | 268324 |
| f16 | 0.00018 | 0.00011 | 0.000000 | 0.83817 | 0.00025 | 268324 |
| q8_0 | 0.00178 | 0.00137 | 0.000000 | 0.83556 | 0.00287 | 268324 |
