# lev14 Gap 1 规划：pi4 Vulkan GPU-side hashmap（CUDA patch 0009 的 Vulkan 孪生）

状态：**已完成**（S1–S5 全部验收，S5 已切生产默认）。日期：2026-11-25，
进度更新 2026-11-26。

## 1. 现状与收益上限

- lev13 vk-4（patch 0014）已把 conv0（level-0 bins/slot_z）移到 GPU；
- pooled levels 1-4 的 bins/slots/indices 仍在 CPU 构建：
  **host ~43 ms + index upload ~27 ms ≈ 70 ms/frame**（teaser 512 S=2）；
- 参照 CUDA 侧（patch 0009）：host 53 ms + upload 20 ms → 全部 GPU 化
  后只剩 device readback 同步点。Vulkan 孪生的理论收益 ≈ 60-70 ms，
  是剩余 gap 中最大的单块。

## 2. CUDA 参考契约（third_party/ggml/include/ggml-cuda-refiner.h）

四阶段，全部已有 field-proven 实现（src/ggml-cuda/refiner_idx.cu）：

1. **bins_raw**：bins = nearbyint(ld*256)，device 归约 {bmin,bmax} →
   host readback 算 zdom[l] = min(1024, (span>>l)+1)；
2. **bins_sub**：bins -= bmin（device 读 bminmax[0]）；level-0 slot_z；
3. **pool_level ×4**（l=0..3，每级 4 子 pass）：
   - (A) claim：atomicMin(da_min[cell], t)，winner 把 cell 追加进 ft[l]；
   - (B) CUB radix-sort claimed cells by earliest-parent t；
   - (C) 按排序序号编号 slot=rank，写 coords + da_slot，reset pool_cnt；
   - (D) 每个 parent atomicAdd(pool_cnt[da_slot[cell]])；
   - **每级之间 host readback ft_count[l] = n_alive[l+1]**（下一级
     n_parents 依赖它）——4 个同步点不可消除；
4. **fill**：按最终 caps 写 out_conv[5]/out_pool[4][8]/out_pinv/
   out_up/out_cond/out_feat（graph-B 输入张量的 device 数据）。

**两个 load-bearing 契约（CUDA 侧已用 29k/90k slot 差异实测证明）**：
- **first-touch 顺序**：共享 pool_cnt 的"深级覆盖浅级计数"机制只在
  earliest-parent-t 编号下与 host 逐 slot 一致；atomicAdd 任意编号
  即使复制覆盖机制也会破坏 parity；
- **单一共享 pool_cnt**：每级 claim reset、members bump，不可 per-level
  独立计数。

## 3. Vulkan 孪生设计要点

| CUDA 构件 | Vulkan 对应 | 风险/探针 |
|---|---|---|
| atomicMin claim | GLSL atomicMin（buffer int）| identity probe：单 parent 场景 slot==host |
| CUB radix-sort | **无现成库**：自写 bitonic/radix 或 subgroup-sort；N0=262144 规模 | 先微基准排序吞吐；或改用"first-touch 直接编号"等价算法（见 §4） |
| device min/max | subgroup/buffer 归约 + readback | 与 host bins 逐字节 cmp |
| da_table memset 0xFF | vkCmdFillBuffer | pitfall #22：分配按硬上限一次，寻址用 runtime zdom 前缀；**每级 bounds 都要初始化** |
| sentinel 预填 | 只填 [n_alive, cap) 尾部（pitfall #21）| 全量 assign 曾吃掉 8 ms/iter |
| stream 顺序 | 同一 VkQueue 提交序 + barrier | readback 用 ggml_vk 现有 sync 路径 |
| cub_temp 增长 | 固定上限 scratch（N0 已知）| 无动态增长需求 |

**排序替代方案（优先勘察）**：CUDA 用 atomicMin+sort 是为了复现 host
first-touch 顺序。Vulkan 侧可评估"按 parent t 升序扫描 + atomicCAS
claim"的无排序等价式（t 升序天然 first-touch），代价是 O(N0) 串行度
——pitfall #23 警告过 order-preserving 并行化可能净亏损，**必须先
微基准再决定**，不可直接照搬 CUDA 的 atomicMin+sort。

## 4. 分会话实施计划（每步独立验收）

1. **S1 bins_raw/bins_sub + readback**：device bins 与 host 逐字节
   identical；bmin/bmax 一致。~1 kernel + 归约。
2. **S2 pool_level 单级原型（level 1）**：first-touch 编号 + 共享
   pool_cnt 与 host 逐 slot cmp（29k/90k 判据）；排序方案微基准定型。
3. **S3 四级链 + n_alive readback**：全 levels slot/coords/counts
   与 host identical；4 个同步点的 wall 开销测量。
4. **S4 fill kernels**：out_* 全缓冲区与 host upload 逐字节 identical
   （7/7 md5 判据，pitfall #22 的 zdom[0] 未初始化教训）。
5. **S5 集成 + gate + A/B**：gate 30/30；same-load A/B geo/trk 各 ≥3 轮
   全胜；patch replay-cmp 全文件 identical；四 build 重建（#9）。

**进度**：S1 已验收（2026-11-25，patch 0016，`../lev14_gap1_s1_bins/`：
24/24 真实迭代 + 对抗探针 12/12 bit-identical，gate 30/30 + fleet Vulkan
18/18，尚未接入生产，无延迟结论）。**S2 已验收**（2026-11-26，patch 0017，
`../lev14_gap1_s2_pool/`：真实数据 24/24 迭代逐 slot identical；对抗探针
12/12 case、29 个层级比较（含 518×518 四级链式）ALL PASS；gate 30/30 +
fleet Vulkan 18/18，尚未接入生产，无延迟结论）。**排序方案已定型：
不需要排序**——slot(t) = 下标小于 t 的首次出现者数，是一个前缀和
（atomicMin claim → block 计数 → 单 workgroup 根扫描 → emit），§3 表里
"CUB radix-sort 的 Vulkan 替代"一项就此关闭。**S3 已验收**（2026-11-26，
patch 0018，`../lev14_gap1_s3_chain/`：四级链单 submit、每迭代 2 个同步点、
每级单表；kart 512 + teaser 518 各 24/24 级逐 slot identical，对抗探针
110/110；热态链 + 读回 ≈ 0.9 ms/迭代；host 奇数网格 DA 表 pitch 已修。
尚未接入生产，gate/A-B 归 S5）。S2 README §7 的 host DA 表问题已随 S3 处理。
**S4 已验收**（2026-11-26，patch 0019，`../lev14_gap1_s4_fill/`：
`ggml_vk_refiner_fill` 一次 submit 16 dispatch 把全部 47 个 graph-B 索引输入
直接写进生产张量；kart 512 + teaser 518 各 6/6 迭代 47 数组逐字节
IDENTICAL、ON/OFF 7/7 md5 相同、对抗探针 126/126；热态 fill ≈ 0.12 ms/
迭代，替代 host fill ~30 + upload ~27 ms。gate/A-B 归 S5）。
**S5 已验收，Gap1 关闭**（2026-11-26，无新 patch，`../lev14_gap1_s5_prod/`：
生产切换为 bins → 链 → fill，host 只剩 2 个小读回；同二进制 ON/OFF 与 S4 基线
三者 7/7 md5 相同，gate 30/30 + fleet Vulkan 18/18，四 build rc=0；same-load
A/B geo 4/4（−65.6…−72.6 ms）、trk 4/4（−56.6…−69.6 ms）。Vulkan geometry
P50 337–349 → **272–277 ms**；同场官方 torch 195.1 ms（loaded day）⇒ 1.75x →
**1.40x**）。
**lev15 已验收**（2026-11-26，patch 0020，`../lev15_vk_fused_submconv/`：refiner
submanifold conv 改为 Vulkan coopmat2 fused gather+GEMM，Co ≤ 64 两档 tile；ON/OFF 两侧
gate 均 PASS 且 fused 逐项不劣，gate 30/30 + fleet Vulkan 21/21，四 build rc=0；same-load
A/B geo 4/4（−33.5…−45.8 ms）、trk 3/3（−38.5…−58.4 ms）；同场 torch 198.1 / CUDA 210.3 /
Vulkan **225.7 ms ⇒ 1.14x**）。

每步一个编号 patch（0016+），独立 layout docstring + identity probe；
任何一步 FAIL 先分类（契约破坏 vs 数值噪声 vs 参照侧问题，pitfall #15）。

## 5. 与其他 gap 的关系

- 本 gap 70 ms > vk5 NORM 的 ~16 ms，但工程量是后者 10x+；
- vk5（patch 0015）先行落地后，Vulkan P50 预计 ~305 ms；Gap1 完成
  后预计 ~240 ms，届时剩余差距主体 = refiner im2col GEMM（62.8 ms，
  22-60 TFLOPS）与小 op dispatch 税（~49 ms）；
  **实测（S5）**：host 索引+上传 78 → ~7 ms，Vulkan 272–277 ms；
- **lev15 之后（同场 torch 198.1 ms）**：CUDA 210.3（1.06x）；Vulkan 225.7（1.14x）
  = refiner graph 79.9（CUDA 71.9）+ backbone 79.4（74.0）+ point head 47.2（46.2）
  + host 胶水 ~3.3；refiner 剩余主体是 Co ≥ 128 的 im2col level 2–4（fused 实测不如
  im2col，未路由）与小 op dispatch 税；
  （注：198.1/210.3/225.7 是**带桌面负载**的当天数字，安静态 torch 为 161.6–162.5，
  比值 1.06x/1.14x 仅在同场内有效。）
- 官方 torch 的 FlexGEMM Triton refiner 仍是结构性优势（183.7 ms 那次为安静 GPU），
  Gap1 / lev15 把 Vulkan refiner 从 130 压到 ~80 ms，未追平 CUDA 的 71.9。
- **lev16–lev19 之后（2026-11-26，均只改 src，输出逐位恒等，gate 9/9 + fleet VK 21/21）**：
  每帧 9 个 graph 全部 GPU-bound，剩余差距在“非 GEMM 的尾巴”上，四个 lever 依次：

  | lever | 内容 | 收益（同负载同二进制 A/B） | 详见 |
  |---|---|---|---|
  | lev16 | Vulkan F32 attn 的 K/V cast F16（coopmat2 flash F32 K/V 慢 2.5–2.8x） | stage1 −13.7 | `../lev16_vk_flash_f16kv/` |
  | lev17 | pi4 专用精简 rope（28 → 7 节点；主图 6844 → 5888 / 7743 → 6681 节点） | stage1 VK −2.6 / CUDA −10.2 | `../lev17_lean_rope/` |
  | lev18 | b_cond 设备侧转置 + a_tok 零拷贝 + host 循环 OMP + chain 读回合一 | VK −8.1 / CUDA −7.0 | `../lev18_host_glue/` |
  | lev19 | CUDA refiner 索引的 rx/ry 每视图一次上传 | idx_slots −1.2（CUDA） | 同上 |

  安静态现状（teaser 512×512 S=2 geo，p50）：**CUDA 164.2**（torch 161.6–162.5，差 ~2 ms）；
  **Vulkan 174–181**（仍差 ~12 ms：主图 +6、refiner graph +3、胶水 +4.5）。
  剩余 lever：Vulkan refiner 索引三次提交合一、胶水循环进一步缩小、CUDA 索引 5 个同步点
  （需 patch 0021）。
- **lev20 之后（2026-11-27，只改 src，无 patch；输出不再逐位恒等——gate 验收 9/9 +
  fleet VK 21/21，`../lev20_devglue/`）**：
  (a) 设备侧几何胶水：log-depth 全程留在设备上（graph A 尾部 C0、graph B 尾部 C1、
  graph D 每视图一次读回）；(b) graph-B 容量对齐到 128（Vulkan stage3 76 → 58 ms，
  lev15 以来的“对齐彩票”）；(c)(d) 两个潜伏的分配器 bug：zbuf 哨兵行被 gallocr 复用
  （输出依赖 run 序号）、跨图 `ggml_view_2d` 把 feature_projector 链拖进 graph B 每帧
  重算 6 次并覆盖 graph A 的输出（三后端都有，CPU 也在白算；AGENTS pitfall #41/#42）。

  | | Vulkan p50 | CUDA p50 |
  |---|---|---|
  | 同二进制 dg OFF（安静，A/B 干净轮） | 155.9–158.7 | 162.1–164.3 |
  | 同二进制 dg ON（安静，A/B 干净轮） | **152.2–152.8** | **158.7–159.1** |
  | 同场（持续桌面负载，交错 3 轮） | 171.2 / 171.5 / 171.4 | 183.2 / 183.1 / 183.8 |
  | 同场官方 torch fp32 | 187.1 / 188.6 / 188.4 | （同左） |

  **同场内 CUDA 比官方快 ~2.5%、Vulkan 快 ~9%**；Vulkan 现在比 CUDA 快 12 ms
  （CUDA stage1 54 vs 50 ms，stage3 60 vs 57）。**速度与精度已对齐**：官方协议
  bench（130 sets，f32 gguf）depth / pointmaps / ATE 到 torch 的距离 ≤0.4%，主图
  各量与 11-21 逐位相同。遗留的 `metric_scale_abs_rel`（cpp 的尺度误差比 torch 高
  2.8%，相对）已定位（`../lev20_devglue/README.md` §6.1）：是**官方模型自己 bf16
  autocast 的偏置**——同一官方模型 fp32 / f16 autocast 的原始 msf 比 bf16 高 0.84%
  （25/26 个 set），cpp 与官方 fp32 路径一致到 0.09%；逐 set 对 GT 四种 cpp 配置
  （CUDA dg ON/OFF、Vulkan、CPU）到 torch ≤1%。不是缺陷，不改。`rot_err_deg`
  cpp 低 3.6%（更接近 GT），11-21 起存在、与 lev16–20 无关。
  仍可选的 lever（都属于“再快一点”，不是对齐所需）：graph D 直接写
  local_points / conf 布局（VK glue_d+get ≈2.5 ms + glue_pts 散写）、CUDA 主图
  +4 ms、VK host_idx 残余 ~2.5 ms。
- **lev21 / lev22 之后（2026-11-27，上面三个可选 lever 全部落地；输出逐位恒等——
  9 个 md5 + CUDA `--tracking` 13 个文件全同；gate 9/9 + `--f16-act` tier 6/6 + fleet
  VK 21/21；`../lev21_fastpath/`）**：
  (a) lev21：graph D 的收尾数学并入 graph B 尾部，直接按 `local_points` / `conf` 的
  最终布局写出（只改 src）；
  (b) lev22a：岛内权重加载时一次 staged F16，删掉每帧 ~370 个权重 cast 核（只改
  src；CUDA stage1 −2.9 ms；Vulkan 上仅在 `--f16-act` tier 触发，−0.6% 对 +81 ms
  加载，11-27 已关，仅 CUDA）；
  (c) lev22b：patch 0022，cuBLAS 直接写 F16 dst（省掉 F16 temp→F32→F16）；
  (d) patch 0021：Vulkan refiner bins 前后两个同步点合一（host_idx 3.98→2.04 ms）。

  | 同二进制交错 A/B（桌面负载） | Vulkan p50 | CUDA p50 |
  |---|---|---|
  | lev21（glue 并入 graph B） | 161.29 → 158.75（单次） | 185.3 → 179.5（单次） |
  | lev22a + 0022（CUDA），`../lev21_fastpath/ab_lev22.py`，6 轮 | — | 165.56 → 150.68（−9.0%） |
  | lev22a（Vulkan `--f16-act`，关之前的有效测量），`../lev21_fastpath/ab_lev22_vulkan_f16act.py`，6 轮 | 202.31 → 201.00（−0.6%，对 +81 ms 加载）→ 关 | — |
  | lev23（refiner 哨兵补齐源 cast+concat → cpy，CUDA），`../lev21_fastpath/ab_lev23.py`，6 轮 | — | 149.53 → 146.69（−1.9%；stage3 64.61 → 61.94） |

  注：最初在 Vulkan **默认路径**上测的 “157.22 → 156.74（−0.3%，中性）” 是空测（默认路径
  无岛、零 staged 权重，两臂同码），作废。

  CUDA 的收益在 stage1 55.71 → 43.30（−22%）、stage2 38.97 → 36.61，stage3 不变
  （64.3 ms）。三个可选 lever 到此收口；按阶段计时，下一个最大的一块是 stage3
  （refiner，64 ms）。