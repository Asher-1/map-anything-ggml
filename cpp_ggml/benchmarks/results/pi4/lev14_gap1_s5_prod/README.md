# lev14-Gap1-S5：Vulkan refiner 索引构建生产切换——host 零 index

日期：2026-11-26（loaded day：compositor 3–8% util，见 `gpu_load_pmon.txt`；A/B 为
same-load 交替）。状态：**S5 验收通过，Gap1 关闭**。无新 ggml patch（0016–0019
的 API 已足够；本步只改 `src/vggt_graph.cpp`）。

计划与验收标准见 `../lev14_gap1_plan/README.md` §4：
> S5 集成 + gate + A/B：gate 30/30；same-load A/B geo/trk 各 ≥3 轮全胜；
> patch replay-cmp 全文件 identical；四 build 重建（#9）。

## 1. 做了什么

S1–S4 的 device 路径只在 `MAPGGML_*_DEBUG` 下做影子比对；S5 把它切成生产默认，
与 CUDA 的 `gpu_refiner_slots → 容量决策 → gpu_refiner_fill` 控制流同构：

| 阶段 | CUDA（patch 0009）| Vulkan（S5）|
|---|---|---|
| slots | `gpu_refiner_slots`：bins_raw + bins_sub + pool_level ×4，每级 1 同步点 | `vk_refiner_slots` = `vk_refiner_bins`（ld 上传 1 MB + `ggml_vk_refiner_bins`，读回 `{bmin,bmax}`）+ `vk_refiner_chain`（`ggml_vk_refiner_pool_chain` 单 submit，读回 4 × n_alive）|
| zdom | host 公式 | host 公式逐字：`min(1024, span+1)`、`min(1024,(span>>l)+1)` |
| 容量决策 | host：`n_alive > gb_caps` → 重建 graph-B | 同 |
| fill | `gpu_refiner_fill`（写 graph-B 输入张量）| `vk_refiner_fill`（`ggml_vk_refiner_fill` 单 submit 16 dispatch）|
| upload | 无 | 无（`upload_cond` 仍按帧/重建上传，与索引无关）|

实现要点（`src/vggt_graph.cpp`）：

- `vk_idx_enabled()`：Vulkan && !`MAPGGML_NO_VK_IDX` && 影子探针全关 &&
  scratch 分配未失败。**`MAPGGML_NO_VK_IDX=1` 恢复 host 路径**（同二进制 A/B 控制组）。
- `ld / bins / bminmax` 从 bctx（graph-B 张量，重建即失效）挪进 `vkpool` 专用缓冲
  （一次性按硬上限分配，重建后存活，首次 build 前就存在）；da 表仍按
  `Rh[l]*Rw[l]*1024` 硬上限一次分配、按运行时 zdom 前缀寻址（pitfall #22）。
- **链的 pool 成员哨兵 = 链运行时的 `gb_caps[l]`**，而零行在 fill 时才定位于最终容量：
  容量变更触发 graph-B 重建后**重打一次链**（只重打链：bins / zdom / n_alive 与容量
  无关）。首个迭代必然重建，所以链跑两次（多 ~1 ms，仅首帧）。
- 首次 build 前 `gb_caps` 仍是 −1 初值：重建前的链用正的占位哨兵
  （`max(gb_caps[l],1)`，链断言 sentinel > 0），由重建后的重打覆盖。
- 影子探针（`vk_bins_shadow / vk_pool_shadow / vk_fill_shadow`）强制走 host 路径，
  与生产共用 `vk_scratch / vk_chain_params / vk_fill_setup`（同一份参数构建代码，
  影子比对的就是生产喂给 ggml 的参数）。
- 计时键：`refiner_vk_idx_iters`（走设备路径的迭代数，S×3 = 6 为全部）、
  `refiner_vk_fill`；`refiner_idx_bins / refiner_idx_pool` 在设备路径下 = 读回含同步的
  设备阶段 wall。

## 2. Layout（iron rule #4）

本步不新增数组，所有 layout 见 S3/S4 README（`../lev14_gap1_s3_chain/`、
`../lev14_gap1_s4_fill/`）。生产路径与影子路径喂给 ggml 的参数由同一函数构建。

## 3. 证据链

| 判据 | 结果 | 文件 |
|---|---|---|
| 同二进制 ON/OFF 输出一致：kart 512 f16（`--tracking` 关，S=2）| ON / OFF（`MAPGGML_NO_VK_IDX=1`）/ S4 基线 三者 7/7 md5 相同；6/6 迭代走设备路径 | `md5_probe.txt` |
| teaser（`--images`，balanced 512 → 592×576）f16 | ON / OFF / S4 基线 三者 7/7 md5 相同；6/6 迭代走设备路径 | `md5_probe.txt` |
| gate：kart 默认 tier | **9/9** | `gate_summary.txt` |
| gate：kart `--f16-act` | **6/6** | `gate_summary.txt` |
| gate：teaser 默认 tier | **9/9** | `gate_summary.txt` |
| gate：teaser `--f16-act` | **6/6** | `gate_summary.txt` |
| fleet Vulkan（omega/pi3/pi3x/mapanything/vggt/dust3r × 在册量化）| **18/18** | `gate_summary.txt` |
| patch 栈（无改动）| verify PASS | `verify_patch_stack.log` |
| 四 build 重建（pitfall #9）| vulkan / cpu / cuda / dump rc=0 | `build_all.status` |

teaser 7 个输出 md5：conf 42fe1f1eb2f8、depth f6a2a8410171、local_points
b9c1b58d583d、points 74f81b89f93b、pose a443d234a609、pose_raw 8b64c32d144e、
scale fa1d41daebe3。索引逐字节 identical（S1–S4 已证）⇒ 模型输出不变，gate 指标
与 S4 完全同一组数（本步不改任何浮点运算）。

## 4. Same-load A/B（teaser 512 S=2，f16，repeats 10 warmup 3）

ctrl = `MAPGGML_NO_VK_IDX=1`，new = 默认；同一二进制，4 轮 ctrl→new 交替，
不与 build/gate 并发。同场官方 torch（`bench_torch_pi3x.py --arch pi4`，fp32，
`torch.cuda.synchronize`）与 CUDA：

| 轮次 | geo ctrl | geo new | Δgeo | trk ctrl | trk new | Δtrk |
|---|---|---|---|---|---|---|
| r1 | 342.4 | 273.0 | −69.4 | 928.5 | 858.9 | −69.6 |
| r2 | 343.0 | 271.8 | −71.2 | 918.0 | 861.4 | −56.6 |
| r3 | 337.2 | 271.6 | −65.6 | 922.8 | 856.5 | −66.3 |
| r4 | 349.3 | 276.8 | −72.6 | 930.2 | 864.2 | −66.0 |

**geo 4/4 全胜（−65.6…−72.6 ms，均值 −69.7），trk 4/4 全胜（−56.6…−69.6，均值
−64.6）。** 本轮负载稳定（ctrl geo 337–349），4 轮全部计入。

| | P50 (ms) | vs torch |
|---|---|---|
| 官方 torch（同场，fp32）| 195.1 | 1.00x |
| CUDA（同场，默认路径）| 201.9 | 1.03x |
| Vulkan ctrl（host index）| 337–349 | 1.75x |
| **Vulkan new** | **272–277** | **1.40x** |

原始 JSON：`ab_gap1s5_r{1..4}_{ctrl,new}_{geo,trk}.json/`（本目录；2026-11-27 从 pi4 根目录移入）、
`ab_gap1s5_cuda_geo.json/`、`torch_same_run.json`。

## 5. 分解（r4，每帧 6 次迭代，`--timing` 热态）

| 阶段 | ctrl | new | CUDA |
|---|---|---|---|
| slots（含 bins + 读回）| 18.8 | 3.9 | — |
| fill | 25.6 | 1.6 | — |
| index upload | 33.6 | 0.0 | — |
| host_idx 合计 | 44.3 | 5.5 | 7.4 |
| stage1 backbone | 80.9 | 81.0 | 65.6 |
| stage2 point head | 49.0 | 48.0 | 45.0 |
| stage3 refiner（graph compute）| 128.0 | 129.9 | 69.4 |
| 合计 | 349.3 | 276.8 | 201.9 |

78 ms 的 host 索引 + 上传被压到 ~7 ms（= 两个读回同步点 + fill 提交），与 A/B 的
−70 ms 吻合（余下 ~1 ms 为首帧链重打与 scratch 首触，不在 P50）。

## 6. 踩坑记录（本步新增）

- **重建前的链哨兵**：`gb_caps` 初值 −1 → 链断言 `sentinel > 0` 直接 abort。
  重建前的哨兵只是占位，取 `max(gb_caps[l],1)`；真正 load-bearing 的是
  **容量变更后必须重打链**（成员哨兵指向零行，零行随容量移动）。
- **上一轮留下的未闭合 `#ifdef MAP_USE_VULKAN`**（`build_graph_b` 内）：会让
  CUDA 构建整段丢掉 pool / up / cond 输入张量。四 build 全重建才暴露；
  `awk` 统计预处理深度 = 0 作为收尾自检。
- **`slots_ok` 在设备路径成功时没有置 true**：表现为 ON 静默 `rc=1`、无任何
  日志、OFF 正常——先按"返回 false 的位置"二分（`[gb]` trace 都没打出来 ⇒
  失败在容量决策之前），再读自己刚写的代码才发现是同一个很小的错（连续写了两次）。
- **`--timing` 单帧日志的 `refiner_idx_lvl0≈150–200 ms` 是首帧首触页错误**，
  不是回归（S3/S4 同样）；热态只看 `bench_latency.py`。

## 7. 剩余 gap（两后端 vs 官方 torch 195.1 ms，同场）

- CUDA 201.9（1.03x）：backbone 65.6 + point head 45.0 + refiner 69.4 ≈ 180，
  胶水/读回 ~9 ms + host_idx 7.4；
- Vulkan 273–277（1.40x）：refiner **130 ms（CUDA 的 1.9x）**是最大单块
  （im2col GEMM 无 cuBLAS 深度 + 小 op dispatch），其次 backbone +15 ms、
  point head +3 ms、host 胶水 +5 ms；
- 下一步按 profile 排序：Vulkan refiner GEMM 与 dispatch 税；CUDA backbone
  小 op 税与 host 同步/胶水。
