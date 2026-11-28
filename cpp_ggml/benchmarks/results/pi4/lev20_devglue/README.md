# lev20：pi4 设备侧几何胶水（dg）+ 容量对齐 + 两个潜伏的分配器 bug

> 只改 `src/vggt_graph.cpp`，无 ggml patch。CUDA / Vulkan 生产路径默认开启；
> **输出不再与 host 路径逐位相同**（exp/log 挪到 GPU 数学库，见 §3），
> 验收标准是 gate 而不是 md5。同二进制对照：`MAPGGML_NO_DEVGLUE=1`（host 循环）。
> CPU 后端没有 GPU 索引路径，始终走 host 循环（不受本 lever 影响）。

## 1. 做了什么

**(a) 设备侧几何胶水。** 之前 host 坐在 refiner 循环中间：每视图读回 point-head
平面、拆分、算粗 log-depth（exp→clamp→log）、上传 ld 给索引内核、每次迭代读回
residual、host 相加再上传、最后 exp 成 local_points（两个 GPU 后端各 ~7 ms/帧；
官方 forward 全程留在设备上）。现在活跃的 log-depth 张量 `g_ld` 不再离开设备：

| 环节 | 位置 | 内容 |
|---|---|---|
| C0 | graph A 尾部 | `g_ld = log(clamp_min(exp(plane2), 1e-6))` |
| 索引 | CUDA / Vulkan 索引内核 | 直接读 `g_ld` 与 `a_rays_ld` 的 x/y 平面，零上传 |
| C1 | graph B 尾部 | `g_ld += residual`（官方 `log_depth + res`，同算子序） |
| graph D | 每视图 3 次迭代之后 | `{4,N0} = [rx·d·s, ry·d·s, d·s, sigmoid(conf)]`，**一次**读回 |

graph D 10 节点；graph B 节点数 CUDA/dump 363、Vulkan 355、CPU 323。

**(b) graph-B 容量对齐到 128**（`MAPGGML_GB_ALIGN`，默认 128）。gather 层的槽位
容量 `n_alive*1.1+1` 约一半概率是奇数，f16 MUL_MAT 在 Vulkan 上单个 GEMM 最多慢
+68%（m=128 n=28881 k=3456：1.76 ms vs n=28928：1.04 ms）。哨兵填充免费，所以
直接向上取整。**实测（teaser 512×512 S=2 f16，安静，各 2 次）**：Vulkan 原始容量
171.6 ms（stage3 76.1）→ 64: 160.9 → **128: 153.5（stage3 57.8）**→ 256: 153.6；
CUDA 159.6 / 159.6 / 160.0 / 160.0（中性）。这是 lev15 以来一直存在的“对齐彩票”。

**(c) zbuf 哨兵零行挪到 bctx。** 原先建在 graph 上下文里，由 gallocr 分配并在
最后一个图内消费者之后**释放**（pitfall #16：INPUT 标志只决定分配顺序，不钉住
字节）。dg 的 C1 改变了 graph-B 的分配计划，一个小张量落到同一块上，“零行”变成
下一次 compute 的残渣。**证据**（teaser f16 CUDA，dg A/B）：build 之后的第一次
compute 干净，之后每次都读到旧行，输出依赖 run 序号（run 2 vs run 1 mean|d| 0.20）。
把五个 `h[]` 张量 `set_output` 钉住后两种模式都正常——那个计划恰好没有复用
zbuf 块。现在建在 bctx（外部 buffer），gallocr 在所有后端都跳过它。

**(d) 跨图 `ggml_view_2d` 拖入上游节点（lev18a 遗留，三后端都中）。** graph B 用
`ggml_view_2d(gc, a_cond_t, …)` 读 graph A 的 `a_cond_t`。view 的 `src[0]` 是
`a_cond_t`，graph visitor 顺着 src 回溯它的历史，把整条 DepthRefiner
feature_projector 链拖进了 graph B（GET_ROWS l0、concat uv、im2col、MUL_MAT、
GELU、im2col、MUL_MAT、permute/cont：f32 24 节点、f16 37 节点，含 w16 权重的
CPY），**每帧 6 次 refiner 迭代每次都重算**，并且通过 stale 的 `->data` 指针写进
graph A 的 gallocr buffer。修复：**别名叶子**（graph D 同款）——`ggml_new_tensor_2d`
且 `data/buffer` 指向 `a_cond_t` 的存储；graph B 在 run() 里懒构建，此时 graph A
已分配，地址即最终地址。CPU 之前也在每帧 6× 重算这条链。

## 2. Layout（iron rule #4）

- `g_ld` `{1, N0}`，flat `n = w + W·h`（像素下标最快）。
- `a_rays_ld` `{W, H, 3, 1}`：平面序 `x | y | log_depth`，每平面内 n 最快；
  graph D 的 `rx = alias(a_rays_ld, 0)`、`ry = alias(a_rays_ld, N0*4)`。
- graph D 的 `d_out = concat(x, y, z, cf, dim0) = {4, N0}`：沿 ne0 拼接四个
  `{1,N0}` 行，所以 flat 读回是**像素交错** `[x_n, y_n, z_n, c_n] @ 4n+c`。
  第一次按“平面序”去读，conf 读出 ~21 的垃圾值。`local_points` 原样取前三个
  （与 torch `(H,W,3)` C-order 同交错），`conf` 像素主序。
- `b_cond` 槽位主序 `{512, Hp·Wp}`，flat `ch + 512·t`（lev18a）。

## 3. 数值（gate 验收，不是 md5）

**dg ON vs OFF 的差，对照一直存在的后端间噪声**（teaser 512×512 S=2，depth，
`numeric_evidence.txt`）：

| 对比 | 中位相对差 | p99 相对差 | 像素 rel>1e-2 |
|---|---|---|---|
| CUDA off vs Vulkan off（dg 关，跨后端）f16 / f32 | 3.6e-3 / 1.3e-2 | 2.8e-2 / 2.8e-2 | 10.1% / 88.8% |
| CUDA on vs Vulkan on（dg 开，跨后端） f16 / f32 | 3.6e-3 / 1.3e-2 | 2.1e-2 / 3.0e-2 | 8.9% / 88.9% |
| **同后端 dg off vs on** CUDA f16 / f32 | 7.7e-4 / 2.8e-4 | 1.8e-2 / 1.3e-2 | 4.4% / 1.9% |
| **同后端 dg off vs on** Vulkan f16 / f32 | 7.0e-4 / 2.6e-4 | 1.6e-2 / 1.0e-2 | 3.1% / 1.1% |

- dg 引入的 depth 扰动比既有的 CUDA-vs-Vulkan 后端差**小约 5–40 倍**（中位），且
  dg 开启后跨后端差异没有变大；conf 最大差 5.96e-08；**pose / scale 逐位相同**。
- 来源：exp/log 从 libm 挪到 GPU 数学库（CUDA `expf/logf`，Vulkan 基于
  `exp2/log2` 的 shader），ld 有 ~1 ulp 抖动 → 少数像素落到另一个 z-bin →
  refiner 对此敏感（refiner 自身输出本就处在 1e-2 量级的扰动带里，见上表第一行）。
- 如实记录：f32 跨后端 depth 相对差 >5e-2 的像素数，dg 关 44 个、开 435 个
  （共 524288 个）；同后端 dg 开关之间为 0。
- **run 序号无关**：CUDA / Vulkan、dg ON / OFF，run 1 与 run 5 的输出 md5 全部相同
  （16/16 文件，zbuf 修复前不成立）。
- **修复 (d) 不改变任何数值**：f16 dg ON 修复前后 CUDA / Vulkan 各 6 个文件逐位
  相同（f16 只是分配计划上运气好没撞到）；CPU f32 修复后与修复前逐位相同。

**gate**（`gate_matrix_pi4_lev20.txt`，f16/f32/q8_0 × CPU/CUDA/Vulkan，含
--tracking，kart ref）：**9/9 PASS**。local_points max 0.597–0.817、med_rel
0.005–0.023；conf med_rel 0.002–0.006；pose16 med_rel 0.002–0.015；tracks_3d
mean 0.050–0.115。与 lev19 gate（`../lev18_host_glue/`）同格对比，dg 没有拉大
与 torch 的距离（CUDA f16 local_points med_rel 0.01226 → 0.01055，Vulkan f16
0.00861 → 0.00749，q8_0 Vulkan 0.02292 → 0.02317）。

**修复 (d) 之前**（`gate_matrix_pi4_lev20_prefix_7of9.txt`）：7/9，f32 在 CUDA /
Vulkan FAIL——local_points med_rel 0.997、max 18.2、conf med_rel 0.41。

**fleet Vulkan 21/21**（`gate_fleet_vk_lev20.txt`）。

## 4. (d) 的定位链

f32 dg ON 时 conf / points 是垃圾、depth 正常。CUDA 上加探针读 `a_rays_ld`：
graph A 之后有效 → slots / fill 之后仍有效 → **第一次 graph B compute 之后被
覆盖**。枚举 graph B 节点里 buffer 对象等于 `a_conf` 的：24 个（f32）/ 37 个
（f16），名字是 `node_NNNN` / `ref.feature_projector.X.weight (copy)`。排除
free/pool 假设：RTX 4090 上 CUDA 用 VMM pool（bump allocator，只允许 LIFO
free），gallocr 只在析构释放——所以别名只能来自“拖入节点用 stale 指针写”。
直接读 `ggml-alloc.c`：`ggml_gallocr_is_allocated` = `data != NULL || buffer ||
own`，gallocr 只按**本图**节点数 n_children/n_views，被重算的早期节点持有 graph A
里早已被输出复用的块地址；4 MB 的 im2col CONT 恰好压在 `a_rays_ld` 上。
dg OFF 从未暴露，因为它在 graph B 之前就读回了平面。

## 5. Same-load A/B（`ab.sh` → `ab_lev20_on_off.jsonl`）

teaser 512×512 S=2 f16，`--warmup 3 --repeats 10`，同二进制交错 4 轮
（VK off/on、CUDA off/on）。**中途有 GPU 负载窗口**（测前 util=0，测后 97%），
离群轮次按单次轨迹剔除并列出，不参与结论：

| 配置 | 逐轮 p50 (ms) | 干净轮 |
|---|---|---|
| Vulkan dg OFF | 157.8 / 156.9 / 158.7 / 155.9 | 155.9–158.7 |
| Vulkan dg ON | **160.4*** / 152.8 / 152.2 / **178.5*** | 152.2–152.8 |
| CUDA dg OFF | 163.5 / 162.6 / 162.1 / 164.3 | 162.1–164.3 |
| CUDA dg ON | 159.1 / **185.3*** / 158.8 / 158.7 | 158.7–159.1 |

（* = 负载窗口内的轮次。）

**dg = Vulkan ≈ −5 ms、CUDA ≈ −4 ms**；stage1 / stage2 / stage3 不变（±1 ms 内），
即收益全部来自胶水：(a) 的读回+上传。

胶水分解（干净轮中位，ms）：

| | VK off | VK on | CUDA off | CUDA on |
|---|---|---|---|---|
| refiner_get（每次迭代读回 residual） | 0.9 | 0 | 0.8 | 0 |
| glue_a_get + split + math | 2.9 | 0 | 2.5 | 0 |
| glue_pts（local/points 写出） | 0.5 | 2.95 | 0.65 | 1.45 |
| glue_d + glue_d_get（graph D + 一次读回） | 0 | 2.55 | 0 | 0.78 |
| refiner_host_idx | 2.8 | 2.5 | 4.8 | 3.85 |

注：dg 开启后 `glue_pts` 反而变大——读回的是像素交错的 `{4,N0}`，host 再按
输出布局散写；把它并进 graph D（直接写 local_points / conf 布局）是下一个 lever。
alias-leaf 修复 (d) 对延迟基本无影响（≤1 ms，纯正确性修复）。

## 6. 官方协议 bench（130 sets，双侧）与同场速度

**命令**（协议同 `benchmarks/charts/pi4/pi4_report.md` §7）：CUDA torch 环境
`~/anaconda3/envs/python3.13/bin/python`（2.7.1+cu126；python3.12 缺 flex_gemm），
`--arch pi4 --gguf models/gguf/pi4-f32.gguf`，数据
`~/cloudViewer_data/extract/map_anything_test_data`（仓库里只有 zip，13 个场景的
文件清单已逐个与 zip 核对）。`--gguf` 的脚本默认值是 vggt-omega 的，按 pi4 读会报
`cannot reshape array of size 18`。

| metric | torch | cpp 11-21 | cpp lev20 f32 | f32 vs torch | cpp lev20 f16 |
|---|---|---|---|---|---|
| metric_scale_abs_rel | 0.197142 | 0.202772 | 0.202741 | +2.84% | 0.207679 |
| pointmaps_abs_rel | 0.048322 | 0.048379 | 0.048481 | +0.33% | 0.048071 |
| pointmaps_inlier_thres_103 | 0.690746 | 0.692266 | 0.689986 | −0.11% | 0.691041 |
| z_depth_abs_rel | 0.037088 | 0.036885 | 0.037015 | −0.20% | 0.036774 |
| z_depth_inlier_thres_103 | 0.582927 | 0.583546 | 0.581222 | −0.29% | 0.585228 |
| ray_dirs_err_deg | 1.171342 | 1.170921 | 1.170921 | −0.04% | 1.153740 |
| pose_ate_rmse | 0.011890 | 0.011861 | 0.011859 | −0.26% | 0.011814 |
| pose_auc_5 | 63.846 | 63.846 | 63.846 | 0 | 63.692 |
| rot_err_deg | 1.347133 | 1.298825 | 1.298825 | −3.59% | 1.349867 |
| center_err | 3.402689 | 3.388646 | 3.389134 | −0.40% | 3.288432 |
| rot_auc_30 | 90.026 | 89.949 | 89.949 | −0.08% | 90.179 |

（完整精度见 `bench_official_compare.csv`；报告
`bench_official_eth3d_pi4_lev20.md`（f32）与 `bench_official_eth3d_pi4_f16_lev20.md`，2026-11-27 从 pi4 根目录移入；两者的每个数字与当前二进制 + patch 0001-0003 重跑出的根目录 `bench_official_eth3d_pi4_f32.md` / `bench_official_eth3d_pi4.md`（f16）逐位相同 —— lev21-lev24 没有改动官方协议数值。）

- torch 侧逐项复现 11-21（种子固定），对照有效。
- **dg 影响的量**（depth / pointmaps / ATE）：到 torch 的距离 ≤0.4%，双向。
- **主图的量**（scale / ray_dirs / rot / center / AUC）：与 11-21 **逐位相同**，
  lev16–lev20 没有改动主图数值。其中 `metric_scale_abs_rel`（cpp 的尺度误差比
  torch 高 2.8%，相对）与 `rot_err_deg`（cpp 低 3.6%，即更接近 GT）是 11-21 起
  就存在的偏差，不属于本 lever。`metric_scale` 一项的归属见 §6.1：是官方模型
  自己 bf16 autocast 的偏置，不是 cpp 缺陷。
- f16 档是第一次跑官方协议；f16 的 rot_err 反而与 torch 持平（+0.2%）。

**同场速度**（`same_scene.sh`，teaser 512×512 S=2 geo，交错 3 轮，pmon 轨迹
`same_scene/trajectory.txt`；**带持续桌面负载**：Xorg / gnome-shell / chrome
各 1–17%，三轮全程一致）：

| | r1 | r2 | r3 |
|---|---|---|---|
| 官方 torch fp32 | 187.1 | 188.6 | 188.4 |
| CUDA（dg） | 183.2 | 183.1 | 183.8 |
| Vulkan（dg） | 171.2 | 171.5 | 171.4 |

同场内 CUDA 比官方快 ~2.5%、Vulkan 快 ~9%。安静态参考（同一天 util=0 时测的
A/B 干净轮）：CUDA 158.7–159.1、Vulkan 152.2–152.8；安静态 torch 的历史数字是
161.6–162.5（lev18 当天），比值只能在同场内引用。

### 6.1 `metric_scale` 偏置的归属（官方 bf16 autocast 自身的偏置）

bench 里的 `metric_scale` **不是**尺度头的原始输出：`get_all_info_for_metric_computation`
返回的是 `pr_metric_norm_factor` = 预测的**度量域**点云在 view0 下的 avg-dis 归一化
因子 = msf × 原生 avg-dis（msf = `MetricHead` 的原始输出）。第一版探针拿原始 msf
去和这个因子比，得到 35% 的“不一致”，纯粹是口径不同。把两者拆开再比
（`autocast_probe.py` → `autocast_probe_f32.csv`，`summarize_autocast_probe.py` →
`autocast_probe_f32_summary.txt`）：同一官方模型分别跑 autocast **bf16（官方）/
f16 / 关闭（fp32）**，cpp 用 `build-cuda` + `pi4-f32.gguf`，官方协议 stride 5 的 26 个 set。

**Layout**：torch 侧直接读 `model()` 的原生输出；cpp 的 `.scale.bin`(1,) 是原始 msf，
`.local_points.bin`(S,H,W,3) / `.pose.bin`(S,4,4) **全部是度量域**（原生 × scale，
逐像素证据见 `lp_layout_probe_f32.txt`：set 0 的 |local_points| 比值分位数
[5.72, 5.77, 5.79, 5.81, 5.85]，scale 5.813），除回原生时只除平移，R 是正交阵。

| 比值（26 sets） | raw msf | 原生 median-dis | 原生 \|t_view1\| |
|---|---|---|---|
| **cpp / torch fp32** | **1.00094**（std 0.00082） | 0.9994（std 0.0016） | 1.00017（std 0.0004） |
| torch fp32 / torch **bf16（官方）** | **1.00844**（25/26 个 set 为正，sem 0.09%） | 0.9984 | 0.9988 |
| torch f16 autocast / torch bf16 | 1.00896 | 0.9983 | 0.9991 |
| cpp / torch bf16 | 1.00940 | 0.9978 | 0.9989 |

→ 官方 forward 的 encoder + geometry decoder 跑在 bf16 autocast 下，把尺度头的输出
系统性地压低 0.84%（f16 与 fp32 都落在同一侧）；cpp 与官方 **fp32 路径**一致到
0.09%（sem 0.016%）。bench 里 cpp 的 `metric_scale_abs_rel` 高出的 2.8% 就是这 0.8%
的官方 bf16 偏置（尺度本身相对 GT 的误差约 20%，偏置落在哪一边更接近 GT 取决于
场景）。要让 cpp 贴 bf16 只能主动降精度，不是保真度问题，**不做修改**。
原生 mean-dis 对少数远点敏感（cpp/fp32 mean\|d\| 0.57%），以 median-dis 为准。

**逐 set 对 GT**（`perset_metrics_probe.py` → `perset/`，bench 自己的指标代码路径，
同样 26 个 set，四种 cpp 配置）：

| 均值 | torch bf16 | CUDA dg ON | CUDA dg OFF | Vulkan | CPU |
|---|---|---|---|---|---|
| z_depth_abs_rel | 0.035417 | 0.035580 | 0.035587 | 0.035470 | 0.035651 |
| pointmaps_abs_rel | 0.050790 | 0.051247 | 0.051252 | 0.051130 | 0.051362 |
| metric_scale_abs_rel | 0.185791 | 0.191518 | 0.191512 | 0.192141 | 0.190874 |
| pose_ate_rmse | 0.012920 | 0.013011 | 0.013008 | 0.012998 | 0.013054 |

四种配置到 torch 的距离 ≤1%（尺度项 +3%，即上面的 bf16 偏置；130-set 全量是
−0.2% / +0.33% / +2.84% / −0.26%）。dg ON/OFF 在任一 set 上 ≤0.44% → lev20 的
设备侧胶水不是因素。set 70 上四个后端彼此一致（z_depth 0.0413–0.0415）且同样偏离
torch（0.0407），set 15 的原生 median-dis 差 4% 在归一化 GT 指标上不体现
（0.03495 vs 0.03490）——这些是 cpp(≈fp32) 与官方 bf16 之间的帧级敏感差异，量级与
torch 自身 bf16-vs-fp32 的敏感度（median-dis mean\|d\| 0.25%）相同。

**结论：精度已对齐**——cpp 与官方 fp32 路径的原始 msf / 位姿 / 深度一致到 0.1% 量级，
与官方 bf16 输出的差等于官方自身的 autocast 敏感度。

## 7. 复现

```bash
cd cpp_ggml
bash scripts/e2e_gate_matrix.sh pi4 "f16 f32 q8_0"
bash benchmarks/results/pi4/lev15_vk_fused_submconv/gate_fleet_vk.sh "" "f16 f32 q8_0 q6_K q5_K"
bash benchmarks/results/pi4/lev20_devglue/ab.sh > ab.jsonl      # 先 nvidia-smi pmon 确认独占
python3 benchmarks/results/pi4/lev20_devglue/numeric_evidence.sh  # 需要 /tmp 下的输出 dump
env MAPGGML_NO_DEVGLUE=1 build-cuda/bin/vggt-cli ...             # host 循环对照
env MAPGGML_GB_ALIGN=0 build-vulkan/bin/vggt-cli ...             # 容量对齐对照
# 官方协议 bench（双侧，130 sets；--gguf 默认值是 vggt-omega 的，必须显式传）
~/anaconda3/envs/python3.13/bin/python scripts/bench_official_eth3d.py --arch pi4 \
    --data-root ~/cloudViewer_data/extract/map_anything_test_data \
    --metadata-dir ../data/map-anything-benchmarking/metadata \
    --cli build-cuda/bin/vggt-cli --gguf models/gguf/pi4-f32.gguf --out <md>
# 同场速度（torch fp32 / CUDA / Vulkan 交错 3 轮）
bash benchmarks/results/pi4/lev20_devglue/same_scene.sh /tmp/same_scene
# 尺度偏置归属：官方模型 bf16 / f16 / fp32 autocast 的原始 msf vs cpp（~4.5 min）
D=benchmarks/results/pi4/lev20_devglue
~/anaconda3/envs/python3.13/bin/python $D/autocast_probe.py /tmp/autocast_probe_f32.csv 5
python3 $D/summarize_autocast_probe.py /tmp/autocast_probe_f32.csv
~/anaconda3/envs/python3.13/bin/python $D/lp_layout_probe.py 0 50        # 逐像素尺度/布局证据
# 逐 set 对 GT，四种 cpp 配置（后三种不需要 torch）
SETS=$(cut -d, -f1 $D/autocast_probe_f32.csv | tail -n +2 | paste -sd,)
~/anaconda3/envs/python3.13/bin/python $D/perset_metrics_probe.py /tmp/perset/cuda_dg.csv "$SETS"
env MAPGGML_NO_DEVGLUE=1 ~/anaconda3/envs/python3.13/bin/python $D/perset_metrics_probe.py /tmp/perset/cuda_nodg.csv "$SETS" --no-torch
env PROBE_CLI=build-vulkan/bin/vggt-cli ~/anaconda3/envs/python3.13/bin/python $D/perset_metrics_probe.py /tmp/perset/vulkan.csv "$SETS" --no-torch
env PROBE_CLI=build-cpu/bin/vggt-cli ~/anaconda3/envs/python3.13/bin/python $D/perset_metrics_probe.py /tmp/perset/cpu.csv "$SETS" --no-torch
python3 $D/summarize_perset_metrics.py /tmp/perset/*.csv > $D/perset/summary.txt
```

四 build 身份：`strings bin/vggt-cli | grep -c 'pi4: graph D built'`（每个 build =1）
+ 运行期日志里的 graph B 节点数（363 / 355 / 323）。
