# MoGe-2 reconstruction comparison

- image: `../data/eval/KITTI/2011_09_26_drive_0002/image_02/0000000006/image.jpg`
- geometry: native 375x1242, official grid 33x109 (num_tokens=3600) -> encoder 462x1526, --out-size 375 1242
- cli: `/home/asher/develop/code/dl/map-anything-ggml/cpp_ggml/build-cuda/bin/vggt-cli`
- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)
- all deltas are vs the torch reference

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.51583 | 0.00000 | 413415 |
| f16 | 0.00071 | 0.00138 | 0.000021 | 0.51659 | 0.00149 | 413407 |
| q8_0 | 0.00096 | 0.00219 | 0.000041 | 0.51726 | 0.00278 | 413414 |
