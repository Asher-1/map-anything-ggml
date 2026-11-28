
日期：2026-11-26（loaded day：compositor 18–93% util，见 `gpu_load_pmon.txt`、
`pmon_*_start/end.txt`；A/B 为 same-load 交替，同场 torch/CUDA 在同一批次内）。
状态：**lev15 验收通过**。ggml patch **0020**（`0020-vulkan-fused-submconv-coopmat2.patch`，
4 个文件 +230/−4）+ `src/vggt_graph.cpp` 路由 + `tests/submconv_vk_probe.cpp`。

承接 `../lev14_gap1_plan/README.md` §5 的剩余分解：Gap1（S5）之后 Vulkan refiner graph
仍是 130 ms（CUDA 的 1.9x），主体是 submanifold conv 的 im2col GEMM。

## 1. 做了什么

把 refiner 的 submanifold conv（CUDA 侧 lev7 的 `ggml_cuda_submconv_tc`）做成 Vulkan
coopmat2 的**fused gather+GEMM**：B 操作数在 shader 内按行索引现场解码，不再物化 im2col。

| 层 | 改动 |
|---|---|
| shader | `mul_mm_cm2.comp` 新增 `MUL_MAT_GATHER`：B 矩阵元素 = `X[idx[n][k/C] * C + k%C]`，`k = blockCoords[1]*BK + coordInBlock[1]`，`n = blockCoords[0]`；idx 越界与 n ≥ N 的行解码为零行 |
| host | `ggml_vk_submconv_tc`：**单 dispatch、f32 累加、无 split-K**；两档 tile 表（按 Co 升序）`{BM 128, BN 32, BK 64, BS 32}`、`{256, 64, 32, 32}`，取第一个 BM ≥ Co 的档；`p.batch_stride_b` 携带 log2(C)，`p.N` 同时是 X 行数与输出真实行数 |
| 管线创建 | `pipeline_matmul_gather`（设备成员）；`GGML_OP_CUSTOM` + tag 在 `build_graph` 内原生派发，`supports_op` 做 Co 与 layout 守卫 |
| builder | `submconv()`：`Vulkan && f16path && Cc <= 64 && !f16a()` 时 `cast(x,w→F16)` + `ggml_custom_4d(tag)` + `ggml_backend_supports_op` 回退守卫 + bias add |

- 路由上限 **Co ≤ 64**：只覆盖 level 0/1（C=32/64）；Co ≥ 128 实测不如 im2col（§4）。
- **`MAPGGML_NO_VK_SUBM_TC=1` 恢复 im2col 路径**（同二进制 A/B 控制组）。
- 调参旋钮：`MAPGGML_VKSUBM_WT`（tile 表）、`MAPGGML_VKSUBM_TILE`（强制档位，仅微基准用）。

## 2. Layout（iron rule #4）

所有张量 ne0 最快；`k = kk*C + c`（kk ∈ [0,27)，c ∈ [0,C)），C 为 2 的幂：

| 张量 | ggml ne | 内存公式 | numpy 等价 |
|---|---|---|---|
| src0 X | F16 {C, N, 1, 1} | `x[n*C + c]` | (N, C) |
| src1 idx | I32 {27, Npad} | `idx[n*27 + kk]`；行 [N, Npad) 不读 | (Npad, 27) |
| src2 W | F16 {27*C, Co} | `w[(co*27 + kk)*C + c]` | (Co, 27, C) |
| dst | F32 {Co, N, 1, 1} | `d[n*Co + co]` | (N, Co) |

`d[n][co] = Σ_kk Σ_c X[idx[n][kk]][c] · W[co][kk][c]`。push constants：M = Co、N = N、
K = 27C；W 作为 A 操作数（K×M 行主），X 作为 B（解码 gather）。idx 越界（哨兵）与
N-padding 行在 shader 内解码为零，**不需要 concat 零行**（旧 im2col 路径需要）。

## 3. 证据链

| 判据 | 结果 | 文件 |
|---|---|---|
| 同二进制 ON/OFF：不经 refiner 的 9 个输出 md5 | conf / dynamic_mask / motion / pose / pose_raw / scale / track_conf / tracks / visibility **9/9 逐字节相同** | `md5_probe.txt` |
| 同二进制 ON/OFF：经 refiner 的 4 个输出 | depth / local_points / points / tracks_3d 改变（预期，见下）| `md5_probe.txt` |
| gate：kart 512 f16（`--tracking`）ON | **PASS**（local_points max 1.15050 / med 0.00861，points max 1.10589，tracks_3d mean 0.086253）| `cmp_on.txt` |
| gate：同上 OFF（im2col 控制组）| **PASS**（local_points max 1.73851 / med 0.00918，points max 1.72150，tracks_3d mean 0.081306）| `cmp_off.txt` |
| gate：kart 默认 tier ×3 后端 | **9/9** | `gate_summary.txt` |
| gate：kart `--f16-act` ×2 后端 | **6/6** | `gate_summary.txt` |
| gate：teaser 默认 tier ×3 后端 | **9/9** | `gate_summary.txt` |
| gate：teaser `--f16-act` ×2 后端 | **6/6** | `gate_summary.txt` |
| fleet Vulkan（omega/pi3/pi3x/mapanything/vggt/dust3r × f16 f32 q8_0 q6_K q5_K 在册）| **18/18** | `gate_fleet_vk.txt` |
| pi4 Vulkan（f16 f32 q8_0）| **3/3**（合计 21/21）| `gate_fleet_vk.txt` |
| patch 栈 | verify PASS（replay byte-identical，reverse 回到 pristine HEAD）| `verify_patch_stack.log` |
| 四 build 重建（pitfall #9）| vulkan / cpu / cuda / dump rc=0 | `build_all.status` |

**ON/OFF 的 md5 不一致是预期**：fused 路径 f32 累加，旧 im2col 路径走 Vulkan 的
`matmul_f16_f16acc`（f16 累加，K = 27C 时误差 maxrel ~3e-2，见 §4 微基准的 A_maxrel）。
判据是 gate：两侧都 PASS，且 fused **逐项不劣**——local_points max 1.150 vs 1.739、
points max 1.106 vs 1.722（中位 rel 基本持平 0.0086 vs 0.0092、0.0549 vs 0.0536），
tracks_3d mean 0.086 vs 0.081 / max 1.7777 vs 1.7788。差异被 refiner 迭代放大：
旧路径的 f16acc 噪声不是"参照"，fused 更接近 torch。

二进制身份（pitfall #20）：`strings build-vulkan/lib/libggml-vulkan.so | grep -c
matmul_gather_f16_` = 5；`build-vulkan/bin/vggt-cli` 引用 `ggml_vk_submconv_tc_fun`（`nm -D`
可见），其余三个 build 为 0（`#ifdef MAP_USE_VULKAN`）。

## 4. 微基准与 Same-load A/B

**微基准**（`tests/submconv_vk_probe.cpp`，RTX 4090，60 次预热 + 50 次计时 + 两轮交替取
min；`MAPGGML_PROBE_RAW=1`；`probe_final.log`，当时 `pmon` 无活跃计算进程）：

| level | N | C=Co | GFLOP | im2col (ms) | fused (ms) | 加速 | im2col maxrel | fused maxrel | fused GB/s |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 262144 | 32 | 14.50 | 1.171 | **0.371** | **3.16x** | 2.83e-2 | 1.30e-5 | 1221 |
| 1 | 65536 | 64 | 14.50 | 0.603 | **0.234** | **2.58x** | 3.02e-2 | 1.73e-5 | 970 |
| 2 | 16384 | 128 | 14.50 | 0.291 | 不路由 | — | 4.14e-2 | — | — |
| 3 | 4096 | 256 | 14.50 | 0.178 | 不路由 | — | 6.80e-2 | — | — |
| 4 | 1024 | 512 | 14.50 | 1.065 | 不路由 | — | 5.36e-2 | — | — |

maxrel 均相对 f64 参考。"不路由"= 调参会话实测 fused 不如 im2col（lvl2 0.316 ms =
0.92x；lvl3/lvl4 仅 0.21x/0.43x，compute-bound 且每个 M tile 重复 gather），因此
`supports_op` 以最大 tile 的 BM（64）封顶。patch 注释里的 3.3x / 2.7x 来自调参会话
（im2col 基线 1.200 / 0.616 ms），与本表在噪声内一致。

**Same-load A/B**（teaser 512 S=2，f16，repeats 10 warmup 3；ctrl = `MAPGGML_NO_VK_SUBM_TC=1`，
new = 默认；同一二进制，交替，不与 build/gate 并发）：

| 轮次 | geo ctrl | geo new | Δgeo | trk ctrl | trk new | Δtrk |
|---|---|---|---|---|---|---|
| r1 | 243.8 | 210.3 | −33.5 | 814.1 | 755.7 | −58.4 |
| r2 | 244.9 | 207.4 | −37.5 | 802.1 | 763.6 | −38.5 |
| r3 | 245.7 | 208.6 | −37.1 | 805.2 | 761.3 | −43.9 |
| r4（同场批次）| 271.5 | 225.7 | −45.8 | — | — | — |

**geo 4/4、trk 3/3 全胜**；geo 均值 −36（r1–r3）/ trk 均值 −47 ms。r4 的绝对值整体上移
（负载更重），差值反而更大。

同场对照（r4 同一批次内依次运行，官方 torch 用
`/home/asher/anaconda3/envs/python3.13/bin/python scripts/bench_torch_pi3x.py --arch pi4`，
fp32 + `torch.cuda.synchronize`）：

| | P50 (ms) | vs torch |
|---|---|---|
| 官方 torch（同场，fp32）| 198.1 | 1.00x |
| CUDA（同场，f16）| 210.3 | 1.06x |
| Vulkan ctrl（im2col）| 271.5 | 1.37x |
| **Vulkan new（fused）** | **225.7** | **1.14x** |

原始 JSON：`ab_lev15_{geo,trk}_r*_*.json/`（本目录；2026-11-27 从 pi4 根目录移入）、
`ab_lev15_cuda_geo.json/`、`torch_same_run.json`。

## 5. 分解（同场批次内的 `--timing` 热态样本，每帧 6 次迭代）

| 阶段 | ctrl（im2col）| new（fused）| CUDA |
|---|---|---|---|
| stage1 backbone | 79.0 | 79.4 | 74.0 |
| stage2 point head | 47.9 | 47.2 | 46.2 |
| **stage3 refiner（graph compute）** | **125.9** | **79.9（−46.0）** | 71.9 |
| host_idx（读回同步 + fill）| 4.2 | 3.3 | 6.2 |
| 合计 inference_total | 273.4 | 223.7 | 211.2 |

A/B 样本内逐轮一致：refiner 111–115 → 72.6–76.7 ms，backbone / point head / host_idx
在噪声内不变——收益全部来自 refiner graph。单次 `--timing` 运行的分解
（`bd_ctrl.log` / `bd_new.log`：stage3 123.91 → 81.57）是另一种负载状态，以同场表为准。

## 6. 踩坑记录（本步新增）

- **管线按需编译机制**（`ggml_vk_load_shaders` 被每个 compile request 重入）：walk 只
  claim `pipeline.get()==requested.get()` 的那条，而 walk 本身也要对既有对象再调一次
  `ggml_vk_create_pipeline`。两种写法各崩一次——(a) 每次 walk 都 `make_shared+push_back`
  → 新对象 ≠ requested；(b) 加 `if (empty())` 守卫 → 连 walk 的匹配也被跳过。症状都是
  `pipeline->pipeline==nullptr` → `vkCmdBindDescriptorSets` 处 SIGSEGV。定式：**对象只建
  一次，create 每次 walk 重复**（`create_mm_pipelines` 的 first_call 语义）。定位靠
  临时 fprintf 打印 `requested / g0..gN` 指针与 hit 名（DBGWALK），确认"指针一致但无 hit"。
- **reduce 管线要显式请求**：split-K 的 `pipeline_matmul_split_k_reduce` 没有在 walk 里被
  create，lvl2 一开 auto split-K 就崩。
- **空闲桌面 GPU 的冷时钟假象**：几毫秒的突发负载跑在 idle 时钟——预热 3 次时 lvl2 的
  im2col 在 0.3 与 8.2 ms 之间双峰，伪造出"11x 加速"。改成 60 次预热后结论反转为 0.92x。
  **几毫秒级的微基准必须看预热曲线是否收敛，再看比值。**
- **split-K 无益**：各 level 最好持平、最差 1.7x（每个 K 片重复 gather）；整条路径删除，
  代码回到单 dispatch。
- **`GGML_OP_CUSTOM` + `graph_compute` 不会回退**：不支持的节点直接报错，所以
  `supports_op` 必须与 host 派发的断言同口径（否则非 coopmat2 设备在运行时 abort）。
- **fleet 临时脚本的三个坑**：`cd "$(dirname "$0")/.."` 在 /tmp 下跑飞；第一个参数只当
  单个 arch；默认量化列表不含 q5_K。最终调用
  `bash /tmp/…/gate_fleet_vk.sh "" "f16 f32 q8_0 q6_K q5_K"`（脚本副本见本目录）。
- **官方 torch 基准的解释器**：`flex_gemm` 只装在
  `/home/asher/anaconda3/envs/python3.13/bin/python`，默认 `python3` 报
  `ModuleNotFoundError`——参照侧失败先分类（pitfall #26），不是回归。

## 7. 剩余 gap（对同场官方 torch 198.1 ms）

- **CUDA 210.3（1.06x，+12.2 ms）**：backbone 74.0 + point head 46.2 + refiner 71.9；
- **Vulkan 225.7（1.14x，+27.6 ms）**，对 CUDA 逐阶段：refiner **+8.0 ms**（79.9 vs 71.9，
  剩余主体是 Co ≥ 128 的 im2col level 2–4 与小 op dispatch）、backbone **+5.4 ms**
  （79.4 vs 74.0）、point head +1.0 ms；host 胶水 Vulkan 更少（3.3 vs 6.2）；
- 微基准里 lvl4 的 im2col 只有 27 GB/s（1.065 ms / 14.5 GFLOP），远低于其他 level 的
  ~380 GB/s——下一个要 profile 的单点；其次两后端共同的小 op dispatch 税。
