# lev14-Gap1-S4：Vulkan device index fill（patch 0019）——graph-B 索引输入不再经 host

日期：2026-11-26。状态：**S4 验收通过，尚未接入生产**（shadow 模式，
`MAPGGML_VKFILL_DEBUG=1` 才运行；生产路径 7 个输出文件 md5 不变，见 §4）。
gate 与 same-load A/B 归 S5（生产切换时一并做）。

计划与验收标准见 `../lev14_gap1_plan/README.md` §4：
> S4 fill kernels：out_* 全缓冲区与 host upload 逐字节 identical
> （7/7 md5 判据）。

## 1. 做了什么

S3 的链（patch 0018）只在 device 上产出 slot 坐标 / 表 / 成员下标；host 仍要
跑 `fill_refiner_indices`（33.8 ms/帧）再上传 47 个数组（26.9 ms/帧）。
S4 新增 `ggml_vk_refiner_fill(backend, io)`：在链之后，**一次 submit、一个
fence、16 个 dispatch** 把全部 graph-B 索引输入直接写进生产张量：

| 阶段 | kernel | 产物（== host 数组）|
|---|---|---|
| conv0 | `refiner_conv0.comp`（0014，并入本 submit）| `b_idx[0]` = ref_conv[0] |
| gather ×4 | `refiner_fill_gather.comp`（nk=27, shift=0）| `b_idx[l]` = ref_conv[l]，l=1..4：`find_slot(l, r+k0, c+k1, z+k2)` 否则哨兵 `gb_caps[l]` |
| up ×4 | 同一 kernel（nk=1, shift=1；level 0 走 dense 坐标 `(t/W, t%W, bins[t])`）| `b_up_idx[i]` = ref_up[i] |
| pool ×4 | `refiner_fill_pool.comp`（{8,cap} 交错 → 8 张）| `b_pool_idx[l][k]` = ref_pidx[l][k] |
| pinv ×1 | `refiner_fill_pinv.comp`（四级并写）| `b_pool_inv[l]` = ref_pinv[l] |
| cond / feat | `refiner_fill_cond.comp` / `refiner_fill_feat.comp` | `b_cond_idx` / `b_feat` |

`t >= n_alive` 的尾部按 host 同样规则填（哨兵 / 0），因此整个容量一次写完，
不需要 host 预填。链的 emit 新增一个 binding：把每个 `out_cnt[s]` 镜像到
`pcnt[s]`（**跨级共享的 pool_cnt**：各级按序执行，`pcnt[t]` 最终等于"live
集合覆盖 t 的最后一级"的计数，正是 host `1.0f/pool_cnt[t]` 在整个 pool 循环
之后读到的值）。

## 2. Layout（iron rule #4，两侧逐字；flat，无重解释）

```
device                                              host（fill_refiner_indices）
bins      {N0}     I32  in（链的输入）              bins_scratch / slot_z[0]
pcnt      {N0}     I32  in（链的输出）              pool_cnt（pool 循环结束后）
rays      {W,H,3}  F32  in（主图输出 a_rays_ld）    rx = plane0, ry = plane1（flat n = 像素）
ld        {N0}     F32  in（上传的 log-depth）      ld
lv[i].out_xyz {3*N0} / da / out_pidx {8*N0} / out_n  slot_r/c/z[i+1] / da_table / ref_pidx
out_conv[l]  {cap[l]*27} I32  flat t*27+k           ref_conv[l]（[0]: N0*27）
out_pool[l-1][k] {cap[l]} I32  flat t               ref_pidx[l-1][k]
out_pinv[l-1]   {cap[l]} F32  flat t                ref_pinv[l-1]
out_up[i]       {cap[3-i]} I32                      ref_up[i]
out_cond        {cap[4]}   I32                      ref_cond = c4 + Wp*r4
out_feat        {3*N0}     F32  flat 3*n+{0,1,2}    ref_feat
```

find_slot 的 bounds 与 host 逐字相同：`0<=r<Hl[l]`、`0<=c<Wl[l]`、`0<=z<zdom[l]`，
表 cell `(r*Rw[l]+c)*zdom[l]+z`，`INT_MAX` = 无 slot。

## 3. 证据链

| 判据 | 结果 | 文件 |
|---|---|---|
| 对抗探针（tests/refiner_pool_vk_probe.cpp）| **126/126 PASS**（原 110 + 16 个 FILL case）：每个链 case 之后跑 fill，47 个输出数组逐元素比对（I32 精确、F32 **逐位**，含 `1.0f/cnt` 除法）；输出先投毒 `0x5A`，验证大段尾部全部被写；`pcnt` 对 host 共享 pool_cnt 语义单独校验 | `adversarial.log` |
| 真实数据 kart 512 f16（6 迭代）| 链 24/24 级 IDENTICAL + fill **6/6 × 47 数组逐字节 IDENTICAL**（写到生产 `b_*` 张量再读回 memcmp）| `shadow_kart_f16.log` |
| 真实数据 teaser 518×518 f16（6 迭代，奇数网格）| 链 24/24 + fill 6/6 IDENTICAL | `shadow_teaser_f16.log` |
| 影子零足迹 | ON/OFF 7 个输出文件 md5 相同 | `md5_probe.txt` |
| patch 栈 | replay byte-identical + reverse 回 pristine HEAD | `verify_patch_stack.log` |

## 4. 耗时（loaded-day 指示值，非基准）

`[VKFILL] fill` = 一次 `ggml_vk_refiner_fill`（16 dispatch + fence；不含读回）：

| 数据 | 热态每次 | 首次（5 条新 pipeline 冷启动）|
|---|---|---|
| kart 512（N0=262144）| **0.12–0.27 ms** | 19.75 ms |
| teaser 518（N0=340992）| **0.11–0.14 ms** | 0.89 ms |

被替代的 host 工作（同一进程同一帧的 `--timing` 分解）：`refiner_idx_fill`
27.8–33.8 ms + `refiner_upload` 23.9–26.9 ms ≈ **52–60 ms/帧**（P0 热态分解
fill 27 + upload 31）。加 S3 的链 ≈ 0.9 ms，整块 host index 路径（P0：slots
20 + fill 27 + upload 31 = 78 ms）降到 ~1.1 ms GPU + 同步点。端到端收益在
S5 用 same-load A/B（bench_latency 热态）测量。

注意：`--timing` 单帧日志里的 `refiner_idx_lvl0 ≈ 150–200 ms` 是首帧首触页
错误成本（S3 的日志同样是 199 ms），不是回归；热态数字只看 bench_latency。

## 5. 踩坑（已修，记入判据）

- **`pcnt == nullptr` 时绝不能把 emit 的第 11 个 binding 绑到 `bins`**：emit
  无条件写 `pcnt[slot] = cnt`，单级 API 的 `nullptr` 分支一度把计数写进
  bins，后续层级级联错位（探针 all-equal L0→1 4 个 mismatch 是首个信号）。
  现在绑 `out_cnt`（同值同下标，且是 scratch 输出）。
- **探针必须让链的哨兵 == fill 的哨兵**（都是 gb_caps[l]）。探针曾为区分
  层级给链传 `1000001..`，而 fill twin 用 cap，于是 `pool*` 恰好每 slot
  4 个 mismatch（k 为奇数的成员走哨兵分支）。首个 mismatch 的值
  `dev=1000002` 直接指出了这一点。
- **生成 patch 时 ggml 子模块的索引可能停在更早的 patch**：`git diff`
  （worktree vs index）会把 0018+0019 一起卷进 0019，replay 时 0019 被
  SKIPPED。正确基线是 `HEAD + 0001..0018` 的重放树（本次用 `git archive` +
  逐个 `git apply` 重建后 `git diff --cached`）。
