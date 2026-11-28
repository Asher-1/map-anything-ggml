# lev14 勘察：per-op profile + Gap 2（F16 coopmat）证伪 + GET_ROWS 审计

日期：2026-11-25（loaded day，compositor ~39% util；本文所有数字为
same-run 相对比较或绝对量级勘察，非独占 latency 结论）

## 1. 起点

lev13 完成后 Vulkan geometry P50 ≈ 320 ms（loaded day）vs 官方 torch
183.7 ms，~1.7x。用户给出的候选 gap：Gap1 host index floor ~70 ms、
Gap2 F16 coopmat GEMM、Gap3 phead finest conv compute-bound。
建议先勘察 Gap2（backbone 占总时间 60%+ 的假设）。

## 2. per-op profile（GGML_VK_PERF_LOGGER=1）

命令：`GGML_VK_PERF_LOGGER=1 build-vulkan/bin/vggt-cli --model
models/gguf/pi4-f16.gguf --bin /tmp/vggt_smoke/frames_512.bin --H 512
--W 512 --S 2`（原始日志：`per_op_profile_teaser512_f16.log`）。

GPU 总 248.1 ms，分解（跨 graph A/B/main 聚合）：

| op | ms | 备注 |
|---|---|---|
| MUL_MAT | 104.45 | refiner submconv im2col GEMM 62.8（22-60 TFLOPS）+ backbone ~31 + phead 2.83 |
| GET_ROWS | 33.32 | 27×N gather，见 §4 |
| NORM | 25.38 | graph A 180×50.7us=9.12；graph B 10×268us×6 computes=16.1（refiner LN） |
| ADD | 25.12 | 大量小 add，dispatch 开销为主 |
| IM2COL | 13.26 | |
| CONCAT | 9.64 | |
| CONT | 9.37 | |
| MUL | 9.09 | |
| GROUP_NORM | 6.59 | lev13 vk-1 已优化后的残余 |
| CPY | 5.37 | |

总账：248 GPU + 43 host index + 27 upload ≈ 318 ≈ wall 320 ✓。
**backbone 并非 60%+**——MUL_MAT 的大头是 refiner im2col GEMM。

## 3. Gap 2 证伪：上游 Vulkan 已有 F16 coopmat GEMM

设备报告 `matrix cores: NV_coopmat2`（RTX 4090）。上游 ggml-vulkan
代码证据（third_party/ggml/src/ggml-vulkan/ggml-vulkan.cpp）：

- `matmul_f16_f32` cm1/cm2 pipelines 存在且被创建；
- `ggml_vk_get_mul_mat_mat_f16acc` 选择 f16 累加路径；
- coopmat2 分支对 y_non_contig 强制 F32→F16 转换后走 f16 tensor core。

实测 backbone GEMM（m=1024/4096, n=2058）72-122 TFLOPS —— 这是
f16 tensor-core 的吞吐区间（F32 coopmat 不可能达到），backbone GEMM
合计仅 ~31 ms。**结论：F16 GEMM 路径已启用，无 patch 必要；Gap 2 关闭。**
这也解释了 lev13 vk-3 的 encoder F16 island 证伪（flat −0.3 ms）：
GEMM 本来就是 f16，激活字节削减不转化速度。

## 4. GET_ROWS 审计（lev14-vk6）：已近带宽，降级

Vulkan f16path=true（patch 0012 vk16 vec gather）：f16→f16 直拷。
`tests/get_rows_vk_bench.cpp` 微基准（kart 512 S=2 五 level 形状）：

- lvl0 {C=32, N=262144, R=27N}：0.841 ms @ **1077 GB/s**（vec off
  对照 1.364 ms @ 664 GB/s）——已近 4090 显存带宽；
- 生产 GET_ROWS 33.32 ms / 6 computes ≈ 5.5 ms/compute，其中 ~3.8 ms
  是**小 gather 的 dispatch 开销**（非带宽）。

候选优化 = 合并小 gather / 减少 dispatch 数，收益上限 ~3.8 ms×6 的
一部分，复杂度高于收益 → 降级为候选，不做。

## 5. 新 gap 排序（勘察结论）

1. **NORM 25.4 ms**（refiner LN 16.1 ms 病理最重）→ lev14-vk5
   （patch 0015，subgroup-per-row，见 `../lev14_vk5_norm_sg/`）；
2. **host index floor 43 + upload 27 ≈ 70 ms** → Gap1 GPU hashmap
   移植（长线，CUDA patch 0009 的 Vulkan 孪生）；
3. MUL_MAT refiner 62.8 ms：im2col GEMM 22-60 TFLOPS 低于峰值，
   但 lev12-C 已证伪 fused implicit-gemm（0.35x 输 coopmat），
   剩余空间需要更深的 kernel 工程；
4. ADD/CONT/CONCAT/CPY ~49 ms 小 op dispatch 税：图级融合候选。

## 6. 方法论

- 先 profile 再排序：用户假设的 backbone 60%+ 被 per-op 数据证伪，
  避免了在已饱和的 GEMM 路径上浪费一个会话；
- 微基准判别带宽 vs dispatch：GET_ROWS 1077 GB/s 直接关闭该 gap；
- loaded day 勘察数字只用于量级排序，A/B 结论一律 same-load 交替。