# lev14-Gap1-S3：Vulkan device pool 四级链（patch 0018）——单 submit、2 个同步点

日期：2026-11-26（loaded day：桌面 GPU ~10-30% util）。状态：**S3 验收通过，
尚未接入生产**（shadow 模式，`MAPGGML_VKPOOL_DEBUG=1` 才运行；生产路径的
输出文件 md5 不变，见 §5）。gate 与 same-load A/B 归 S5（生产切换时一并做）。

计划与验收标准见 `../lev14_gap1_plan/README.md` §4：
> S3 四级链 + n_alive readback：全 levels slot/coords/counts 与 host
> identical；同步点的 wall 开销测量。S3 须一并处理 host DA 表在奇数网格下
> 合并桶的问题（S2 README §7）。

## 1. 做了什么

| 项 | S2（0017，单级） | S3（0018，链） |
|---|---|---|
| API | `ggml_vk_refiner_pool`：一级 4 个 dispatch + 1 个 fence | 新增 `ggml_vk_refiner_pool_chain`：四级 16 个 dispatch + **1 个 fence** |
| host 同步点/迭代 | bins 1 + 每级 1 = 5 | **2**（bins 后读 `{bmin,bmax}`；链尾读 4 个 `n_alive`） |
| 表 | 每级 2 张：`da`（first-toucher 下标）+ `da_s`（slot），都要 INT_MAX 填充 | **每级 1 张**：reduce 把 first-toucher 标志写进 `flags[t]`，emit 不再重测表，直接把 slot 写回同一张表 → INT_MAX 填充减半 |
| 过期 slot | 不存在（单级按精确 n 分发） | 每级全 bound `N0` 分发；`l0 >= 2` 先读父级 `out_cnt[t]`（本级 emit 前整块 memset 0），为 0 即过期，**在读坐标之前**丢弃 |
| host 奇数网格 bug | — | 已修：DA 表 pitch/容量用可达维度 `Rh[l]=ceil(Rh[l-1]/2)`（518→259→130→65→33），不再用 `Hl[l]=H>>l`（259→129→64→32） |

`n` 只有 device 知道，所以链不能按精确 parent 数分发；alive 判定靠
`usec==1`（`in_cnt[t]!=0`）/`usec==0`（`t<nlive`，仅 l0==1）两个 push constant。

## 2. Layout（iron rule #4，两侧逐字；全部 flat I32）

```
device（每级 l0 = 1..4，输出 lv[l0-1]）              host（build_refiner_slots）
bins      {N0}            t = r*W + c               slot_z[0][t]
xyz[l]    {3*N0}          3*s + {0,1,2} = {r2,c2,z2} slot_r/c/z[l0][s]
cnt[l]    {N0}            s -> #members              pool_cnt（每级快照 host_pool_l）
pidx[l]   {8*N0}          s*8 + k -> parent slot     ref_pidx[l0-1][k][s]
da[l]     {Rh[l0]*Rw[l0]*zdom[l0]}  cell (r2*Rw[l0]+c2)*zdom+z2
                            claim/reduce: first-toucher t | emit 后: slot | INT_MAX = 空
n[l]      {1}             n_alive[l0]
bsum {nb} / boff {nb+1} / flags {N0}   nb = ceil(N0/256)（四级共用 scratch）
```

`da` 的 cell 公式与 host `find_slot` 的 `((size_t)r*Rw[l]+c)*zdom[l]+z` 一致。

## 3. 证据链

| 判据 | 结果 | 文件 |
|---|---|---|
| 对抗探针（tests/refiner_pool_vk_probe.cpp）| **110/110 PASS**：单级 7 例 + 链 7 例（uniform 3 pass / all-equal / hard-cap / shrink 3 pass / 518×518 / 512×512-sparse / n=256），每级 n/xyz/cnt/8 pidx 对独立 hashmap twin，外加每张表 addressed 前缀全量解码（claimed 数 == n_alive、值 == twin slot）| `adversarial.log` |
| 真实数据 kart 512 f16（6 迭代）| 24/24 级 IDENTICAL（fnv xyz/pidx 全等）| `shadow_kart_f16.log` |
| 真实数据 teaser 518×518 f16（6 迭代，奇数网格）| 24/24 级 IDENTICAL | `shadow_teaser_f16.log` |
| 影子零足迹 | ON/OFF 7 个输出文件 md5 相同 | `md5_probe_{on,off}.txt` |
| patch 栈 | replay byte-identical + reverse 回 pristine HEAD | `verify_patch_stack.log` |

## 4. 踩坑（已修，记入判据）

- **四个 pass 的 push constant 块必须同布局**。给 C++ 结构加 `nlive/usec`
  时漏改 `refiner_pool_root.comp`，root 按旧偏移把总数写到 `boff[sentinel]`
  （越界），emit 读到的 `boff[nb]` 是上一个 pass 的残留——症状是"level ≥ 2
  的 n 等于更早 pass 的 n"。`push_constant_size` 断言只比 C++ 侧与 pipeline
  元数据，shader 块偏小是合法的，抓不到。判别法：全新缓冲首个 pass PASS、
  第二个 pass 才 FAIL。
- 探针的表解码不能用带 bounds 的 `find_slot`：odd 网格下 host 也把
  `r2 == Hl[l]` 的 slot 存进表（只是 find_slot 查不到），要用 twin 的原始
  hashmap（同 key）比对。

## 5. 同步点 wall 开销（loaded-day 指示值，非基准）

`refiner_vk_chain_probe` = upload ld(1 MB) + bins + fence + 读 bminmax + 链 +
读 4 个 n（不含后面的逐级比对读回）：

| 数据 | 热态每次 | 首次（pipeline 冷编译）|
|---|---|---|
| kart 512（N0=262144，zdom 558/279/140/70/35）| **0.94 ms** | 40.9 ms |
| teaser 518（N0=340992）| **0.92 ms** | 2.05 ms |

对照 P0 基线 Vulkan 的 host slots ≈ 20 ms/迭代；本步只切换 shadow，端到端
收益在 S5 用 same-load A/B 测量。
