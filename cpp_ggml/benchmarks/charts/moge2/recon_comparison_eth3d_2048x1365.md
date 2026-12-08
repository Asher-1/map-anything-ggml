# MoGe-2 reconstruction comparison

- image: `../data/eval/ETH3D/courtyard/DSC_0286/image.jpg`
- geometry: native 1365x2048, official grid 49x73 (num_tokens=3600) -> encoder 686x1022, --out-size 1365 2048
- cli: `/home/asher/develop/code/dl/map-anything-ggml/cpp_ggml/build-cuda/bin/vggt-cli`
- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)
- all deltas are vs the torch reference

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.55171 | 0.00000 | 2795520 |
| f16 | 0.00551 | 0.00432 | 0.000000 | 0.55078 | 0.00169 | 2795520 |
| q8_0 | 0.00580 | 0.00573 | 0.000000 | 0.55165 | 0.00010 | 2795520 |
