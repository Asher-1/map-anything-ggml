# patch 0007 阴性结果：Vulkan fused-submconv compute shader（2026-11-23）

## 结论

**回退。** Vulkan 上 fused gather+GEMM 标量 shader 数值正确（gate 全绿）
但比现有 im2col-f16 路径慢 ~3x。Vulkan 的 mul_mat（coopmat/张量核）已经
吃掉 GEMM 收益，标量 FMA 循环无法竞争。patch 文件存档于本目录
（`0007-vulkan-fused-submconv-custom-op.patch.archived`），未进入
`third_party/ggml-patches/`；builder 的 Vulkan 分支已删除，默认路径
逐位回到 vk16 基线。

## 动机

CUDA fused submconv（patch 0003）在 levels 0/1 上 5.67x/1.56x 于 im2col，
refiner CUDA 123ms vs Vulkan 158ms。假设：Vulkan 补一个同契约的 fused
shader 能拉平差距。

## 实施（全部完成且验证）

- `submconv.comp`：subgroup 行所有权（grid cap 1024）、lane=co、R=8 行批、
  权重 f16 舍入寄存器复用、无 smem/无 barrier、dst 单写（无 CUDA 式 RMW）、
  dead-row 后缀回扫写精确零。契约与 CUDA 完全一致（x {Ci,N} F16、
  idx {N*27} I32 sentinel=N、w {27*Ci,Co} F32、dst {Co,N} F32）。
- ggml-vulkan.cpp：GGML_OP_CUSTOM supports_op + compute 分发 +
  ggml_vk_submconv（4 subbuffer + dispatch_pipeline）+ tag 函数。
- builder：Vulkan levels 0/1（Cc<=64 && Cc%32==0）走 ggml_custom_4d。
- 铁律 #1：0001–0007 全集 `git apply --check --reverse` PASS。
  （生成教训：ggml 子模块 index 已 staged 到 HEAD+0006，`git diff` 基准
  是 index 不是 HEAD —— 必须用临时 index `GIT_INDEX_FILE + read-tree HEAD
  + apply --cached 0006` 构造基准；且 0007 插入点不能落在 0006 hunk 的
  3 行上下文窗口内，否则 0006 reverse 失败。）

## 数值证据（gate 全绿）

- kart 默认 9/9、f16act 6/6、teaser 默认 9/9、teaser f16act 6/6
  （gate_matrix_pi4_p0007*.log，回退后复验 *_reverted*.log）。
- fused 生效判别：graph B 343 节点（fused）vs 383（im2col），
  depth md5 DIFF；临时禁用分支 A/B 判别后精确恢复（md5 逐位一致）。

## 性能证据（same-load A/B，loaded-day，3 轮交替，repeats 7 warmup 2）

ctrl = git-staged vk16 builder 重建的二进制（nm -D 验证 0 个 submconv
符号；new = 1 个），链接同一 libggml-vulkan.so（0006/0007 纯增量）。

| 指标 | ctrl (im2col-f16) | new (fused) | delta |
|---|---|---|---|
| geometry p50 | 495.9 ms | 688.1 ms | **+38.8%（回退）** |
| tracking p50 | 1091.7 ms | 1293.5 ms | +18.5% |
| stage1 backbone | 75.0 ms | 74.7 ms | 持平（对照有效） |

per-op 剖析（GGML_VK_PERF_LOGGER=1，p7_perf_*.log）：

- CUSTOM：8 x ~5.7 ms = ~45.5 ms / graph B（levels 0/1 共 4 conv x 2 帧）
- ctrl 同位置：GET_ROWS 76 x 86us + MUL_MAT f16 m=32 n=262144 k=864
  4 x 678us ≈ 1.8 ms/conv —— im2col-f16 的 mul_mat 走 coopmat，
  21 TFLOPS 级；fused 标量循环 ~1.3 TFLOPS。
- 循环重排实验（row-batch outer / co-tile inner，v2）：无改善
  （5.6–6.3 ms/conv），排除权重重复读假设 —— 瓶颈是标量 FMA 吞吐
  本身，不是访存模式。

## 为什么 CUDA fused 赢而 Vulkan fused 输

CUDA 的 im2col 基线是 cuBLAS f16 GEMM + 7.2GB/conv 的 gather 写读流量，
fused 省掉流量即赢。Vulkan 的 vk16 im2col-f16 已把 gather 缩到 f16 且
mul_mat 走 coopmat，GEMM 侧没有可省的流量/算力空间；标量 shader 反而
丢掉了张量核。要在 Vulkan 赢需要 coopmat 版 fused kernel（大工程，
收益上限 ~35ms geometry），不值得。

## 遗留

- 0006（Vulkan norm f16）保留：f16a island 的 Vulkan 扩展依赖它，
  gate 全绿（性能中性，见 loaded_day_pi4_*_vk16act 归档）。
- 剩余杠杆按序：phead GN/pad 链 f16、host idx/upload 压缩
  （refiner_host_idx ~65ms + refiner_upload ~47ms 是 host 侧大头）。