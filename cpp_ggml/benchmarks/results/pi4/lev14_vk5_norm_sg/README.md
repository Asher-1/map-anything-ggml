# lev14-vk5：Vulkan subgroup-per-row LayerNorm（patch 0015）——窄行 NORM 病理消除，bit-exact

日期：2026-11-25（loaded day，compositor ~39% util；A/B 为 same-load 交替）。
状态：**已落地**（default-on，`MAPGGML_NO_NORM_SG=1` ctrl）。

## 1. 起点与病理

lev14 勘察（`../lev14_survey_gap2/`）per-op profile：NORM 25.38 ms，其中
refiner LN（graph B）10 个 NORM × 268 us × 6 computes = 16.1 ms 病理最重。

legacy `norm.comp` 每行一个 512 线程 workgroup + shared-memory 树归约
（9 级 barrier）。refiner 的 LN 行宽 C=32/64：

- lvl0 {C=32, rows=262144}：480/512 线程空转，262144 个 workgroup；
- lvl1 {C=64, rows≈86692-99903}：448/512 空转。

与 lev12-B GET_ROWS 的窄行 lane 浪费同构（pitfall #35），但 NORM 还多付
9 级 barrier 的同步税。

## 2. 方案：subgroup-per-row（norm_subgroup.comp）

每行一个 subgroup（NV 上 32 lane）：per-lane strided 累加 +
`subgroupShuffleDown` 减半归约（sg/2..1）+ lane0 `subgroupShuffle` 广播。
无 shared memory、无 barrier。512 线程 workgroup 装 16 行。

**bit-exact 契约域**：`ne00 <= 64 && ne00 <= 2*subgroup_size && 连续`。
C<=32 时 per-lane strided loop 恰好是树归约 s=sg 步的逐 lane 部分和；
shuffleDown sg/2..1 恰好是后续树步——运算顺序与 legacy 树完全一致。
C>=128 回退 legacy（每 lane 多个元素，顺序不再对齐）。

dispatch gate（ggml-vulkan.cpp supports_op NORM）：
`subgroup_arithmetic && subgroup_shuffle && subgroup_shuffle_relative`
（`eShuffleRelative` 是独立能力位，与 eShuffle 分开查询）+ 契约域 +
`ggml_is_contiguous(src0/dst)`。生产命中形状（探针捕获）：
refiner {32,262144}×6、{64,99903}×6（teaser；kart 86692）；
qk_norm {64,16,1029,2}×34、{64,16,2058,1}×32（4D，nrows=ne01*ne02*ne03）。

## 3. bit-exact 调试链（本 lever 的核心教训）

1. **v1 subgroupAdd**：混沌 DIFF——subgroupAdd 的归约顺序实现定义，
   放弃，改手写 shuffleDown 树。
2. **v2 微基准 C=32 精确、C=64 差 1 ulp**（5547/86692 行）：stats 探针
   （magic eps 12345 触发，输出 mean/inv_std/s/s2）定位 s2
   （0x41aac5c2 vs c1）。两步式/显式 fma 均无效，**GLSL `precise` 匹配**。
   根因：NV 驱动在 sg shader 里把 `s2 += v*v` 收缩为 FMA，而在
   norm.comp 的 shared-vec2 循环里**不收缩**——FMA 收缩是上下文敏感的。
3. **sg 侧 precise 后生产仍 7/7 DIFF**（med_rel ~2e-3）：逐层排除——
   off-vs-off / on-vs-on 确定性 ✓；微基准全形状（含 4D qk_norm）✓；
   单算子探针 ✓；形状二分（MAPGGML_NORM_SG_ONLY=c32/c64_2d/qk）三族全
   DIFF → 不是形状问题，是**数据问题**。
4. **对抗性数据复现**： benign [-1,1] 均匀数据 var≈0.33 无消去，掩盖了
   差异；bigmean（mean=1000, std=0.006）/huge（mean=1e4）立即复现。
   stats 探针：mean/s/s2 一致但 **inv_std 差 8 ulp** —— legacy 的
   `var = s2/N - mean*mean` 被驱动 FMA 收缩，sg precise 版非收缩，
   大均值下灾难性消去把 1 ulp 放大。
5. **修复 = 双钉**：norm.comp 也加 `precise`（shared precise vec2 sum +
   precise mean/var/inv_std）。两侧都钉死 IEEE 语义，不再依赖驱动行为。
   修复后微基准 + 对抗性数据 + 生产全部 byte-identical。

**教训（已写入 AGENTS pitfall #38）**：
- 驱动 FMA 收缩上下文敏感：同一表达式在不同 shader/循环结构里收缩行为
  不同；跨 shader bit-exact 必须 `precise` 双钉，不能假设驱动一致。
- 良性数据微基准假阴性：[-1,1] 均匀数据无 var 消去，掩盖 var 式差异；
  bit-exact 验收必须含对抗性数据（大均值/小方差）。

## 4. 验证证据

### 4.1 微基准（tests/norm_vk_bench.cpp，8 形状 × f32/f16）

形状：refiner lvl0-4（C=32/64/128/256/512）+ backbone ctrl（C=1024）+
qk_norm dec {64,16,1029,2} + qk_norm enc {64,16,2058,1}。
x/y 用专用外部 buffer（pitfall #16）。dump 按 tag 命名避免形状互覆盖。

<!-- MICROBENCH_TABLE -->
最终二进制重测（loaded day，p50，3-pass GB/s；on=sg，off=legacy）：

| 形状 | f32 off | f32 on | f16 off | f16 on | f16 加速 |
|---|---|---|---|---|---|
| refiner lvl0 C=32 rows=262144 | 1.237 | 0.255* | 0.964 | **0.071** | **13.6x** |
| refiner lvl1 C=64 rows=86692 | 0.530 | **0.041** | 0.512 | **0.039** | **13.1x** |
| refiner lvl2 C=128（回退） | 0.139 | 0.153 | 0.135 | 0.140 | ~1x |
| refiner lvl3 C=256（回退） | 0.099 | 0.098 | 0.085 | 0.074 | ~1x |
| refiner lvl4 C=512（回退） | 0.061 | 0.063 | 0.039 | 0.039 | 1x |
| backbone ctrl C=1024（回退） | 0.056 | 0.062 | 0.039 | 0.039 | 1x |
| qk_norm dec {64,16,1029,2} | 0.258 | 0.056 | 0.106 | **0.043** | 2.5x |
| qk_norm enc {64,16,2058,1} | 0.159 | 0.065 | 0.278 | **0.040** | 7.0x |

\* f32 lvl0 on 本轮 0.255 ms 为 loaded-day 波动（前轮独占测得
0.074 ms / 1368 GB/s）；f16 lvl0 0.071 ms @ 1423 GB/s 为本轮实测。
宽行（C>=128）回退 legacy，on/off 持平——窄行判别器成立。

**bit-exact：微基准 16/16（8 形状 × f32/f16）+ 单算子探针 18/18
（3 形状 × benign/bigmean/huge × f32/f16）= 34/34 byte-identical**
（/tmp/l14v2/mb_final/、/tmp/l14v2/adv_final/；该 scratch 已于 2026-11-28 清理，
以本节结论为准）。

### 4.2 对抗性数据（/tmp/norm_shape_probe.cpp）

PROBE_DATA=bigmean（1000+base*0.01）/huge（1e4+base），f32/f16 双精度，
修复后全 IDENTICAL（修复前 inv_std 差 8 ulp）。

### 4.3 生产 bit-exact

- teaser 512 S=2：on vs off（MAPGGML_NO_NORM_SG=1）**7/7 输出
  byte-identical**（pose/pose_raw/depth/local_points/points/conf/scale）；
- kart 512 S=2 --tracking：**13/13 byte-identical**（含 tracks/visibility/
  track_conf/dynamic_mask/tracks_3d/motion）。

### 4.4 gate

- pi4 gate **30/30**：kart 9/9 + kart f16act 6/6 + teaser 9/9 +
  teaser f16act 6/6（本目录 gate_*.log 归档副本；原 /tmp/l14v2_gate_*_final.log
  已清理）；
- fleet Vulkan gate **18/18**（norm.comp 是共享组件，全模型重跑；
  本目录 gate_fleet_vulkan.log 归档副本，原 /tmp/l14v2_gate_fleet_vk2.log 已清理）。

### 4.5 fleet FAIL 分类与阈值重校准（cmp_gate_matrix.py）

首轮 fleet 15/18，3 FAIL 全部为 depth med_rel 边界漂移，判别链：

1. `MAPGGML_NO_NORM_SG=1` ctrl 数字与 new 完全一致 → sg 路径零影响；
2. 临时移除 norm.comp precise（整文件 cp 备份/恢复 + md5 回验，
   pitfall #19）重建对照：no-precise 数字与 lev12 历史基线**逐位吻合**
   （omega f16 0.00576 / omega q6_K 0.02718 / vggt f16 0.00440）→
   重建有效、refs 无漂移，差异全部来自 precise 语义钉死；
3. CPU/CUDA 交叉对照：omega q6_K 与 vggt q5_K **三后端全 FAIL**
   （LCG gate 帧的帧依赖 floor，与 0015 无关；canonical 帧历史 PASS）；
   vggt f16 仅 Vulkan 移动（CPU 0.00027 / CUDA 0.00207 / VK
   0.00440→0.00791）——precise 消除 FMA 收缩后的 IEEE 舍入路径差，
   是预期语义变化而非移植 bug。

重校准（§6：阈值 = 该模型自身 noise floor × margin，实测数字写入注释）：
- vggt depth 改 per-quant DTHR：f16 0.012（VK floor 0.00791×1.5）、
  q8_0 0.022（0.01458×1.5，原 0.015 边界）、q5_K 0.09（CPU floor
  0.05879×1.53，帧依赖）；
- omega q6_K depth 0.010→0.035（LCG 帧三后端 floor 0.01555/0.01930/
  0.02418，worst×1.45；canonical 帧 0.005-0.009 仍远低于阈值）。

重校准后 fleet Vulkan 18/18 + CPU/CUDA 受影响 cell 8/8 全 PASS。
precise 对 omega 是**改善**（q6_K 0.02718→0.02418，f16 0.00576→0.00416）。

### 4.6 patch 验证

- 0015 四文件 214 行（ggml-vulkan.cpp / norm.comp / norm_subgroup.comp /
  vulkan-shaders-gen.cpp）；
- replay-cmp（HEAD 起顺序 apply 全部 patch → 逐文件 cmp）**23/23
  identical**（/tmp/replay15.sh）；单 patch `git apply --check --reverse`
  OK（全套 reverse 失败是 0005/0011、0006/0012/0015 重叠上下文伪影）；
- 四 build 全部重建（pitfall #9）：build-vulkan/cpu/cuda/dump。

## 5. Same-load A/B（loaded day，teaser 512 S=2，f16，repeats 7 warmup 2）

ctrl = MAPGGML_NO_NORM_SG=1，3 轮交替，不与 build 并发。

<!-- AB_TABLE -->

| 轮次 | geo ctrl | geo new | Δgeo | trk ctrl | trk new | Δtrk |
|---|---|---|---|---|---|---|
| r1（负载漂移） | 358.4 | 350.9 | −7.5 | 955.0 | 935.6 | −19.4 |
| r2（负载漂移） | 370.1 | 344.6 | −25.5 | 948.1 | 1117.7 | +169.6† |
| r3（负载尖峰） | 535.2 | 370.8 | −164.4 | 1076.4 | 946.1 | −130.2 |
| **r4（稳定）** | 313.6 | 292.9 | **−20.7** | 828.5 | 813.0 | **−15.5** |
| **r5（稳定）** | 313.0 | 293.7 | **−19.3** | 831.6 | 803.9 | **−27.7** |
| **r6（稳定）** | 314.8 | 291.6 | **−23.3** | 826.8 | 801.6 | **−25.2** |

† r2 trk new 的 7 次迭代含负载尖峰（同轮 ctrl 948 vs r4-6 ctrl
827-832），非优化回归；r1-r3 整体负载漂移（ctrl geo 358-535 vs
稳定期 313-315），仅作归档不作结论。

**验收：稳定负载 r4-r6 geo 3/3 全胜（−19.3…−23.3 ms，均值 −21.1），
trk 3/3 全胜（−15.5…−27.7 ms，均值 −22.8）。**
原始 JSON：本目录 `ab_vk5_r{1..6}_{ctrl,new}_{geo,trk}.json/`（2026-11-27 从 pi4 根目录移入）。

与微基准预期吻合：refiner LN lvl0+lvl1 每 compute 省 ~1.1+0.5 ms，
6 computes ≈ 9.6 ms 下限，加上 qk_norm 收益与 dispatch 税削减实测
−21 ms。Vulkan geometry P50 320 → **~293 ms**（稳定 loaded day）。

## 6. 结论与剩余 gap

- refiner LN lvl0/lvl1 病理消除（f16 微基准 13.6x/13.1x），C>=128 与
  backbone/qk_norm 宽行不受影响（回退 legacy 或契约域外）；
- precise 双钉是共享组件语义变更：fleet 全模型 gate 已重跑并诚实重校准
  边界阈值（§4.5），omega 数值反而改善；
- 剩余 gap：host index floor ~70 ms（Gap1，`../lev14_gap1_plan/`）>
  refiner im2col GEMM 62.8 ms > 小 op dispatch 税 ~49 ms。