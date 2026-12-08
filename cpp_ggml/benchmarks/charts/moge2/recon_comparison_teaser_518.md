# MoGe-2 reconstruction comparison

- image: `../assets/teaser.png`
- geometry: square 518x518 (S=1)
- cli: `/home/asher/develop/code/dl/map-anything-ggml/cpp_ggml/build-cuda/bin/vggt-cli`
- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)
- all deltas are vs the torch reference

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 1.32641 | 0.00000 | 229428 |
| f16 | 0.00487 | 0.00306 | 0.000559 | 1.32893 | 0.00190 | 229286 |
| q8_0 | 0.07458 | 0.05957 | 0.003153 | 1.34584 | 0.01465 | 230160 |
