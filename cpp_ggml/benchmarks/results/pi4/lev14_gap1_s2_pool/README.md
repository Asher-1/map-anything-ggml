# lev14-Gap1-S2：Vulkan device pool 单级（patch 0017）——shadow 验收通过，无排序的 scan-rank

日期：2026-11-26（loaded day：桌面 GPU 10% util，构建期间 load 峰值 ≈9）。
状态：**S2 验收通过，尚未接入生产**。device pool（level 0 → 1）的
slot 编号 / 坐标 / `pool_cnt` / 8 个成员索引与 host 逐 slot identical；
对抗探针把同一 kernel 链到 level 4（含 518×518 奇数网格）全部 PASS；
gate 30/30 + fleet Vulkan 18/18。
**本步没有延迟结论**：S2 按设计是 shadow 模式（生产路径零改动），
probe 墙钟仅为 loaded-day 指示值（§6.5）。

计划与验收标准见 `../lev14_gap1_plan/README.md` §4：
> S2 pool_level 单级原型（level 1）：first-touch 编号 + 共享 pool_cnt
> 与 host 逐 slot cmp；排序方案微基准定型。

## 1. 结论先行：排序可以整个去掉

CUDA 孪生（patch 0009）的 pool step 是 atomicMin claim → **CUB radix
sort**（按 earliest-parent t 排 claimed cells）→ 按排名编号。规划 §3
把它列为 Vulkan 侧的头号风险（无 CUB，需自写 radix/bitonic，或退回
"按 t 升序 atomicCAS claim"的串行方案，pitfall #23 警告过后者）。

从 host 循环本身推导，而不是从 CUDA 实现推导：

- host 是 `for t in 0..n_alive[l]` 升序，首次见到 key(t) 就分配
  `slot = n_alive++`。所以 **slot(t) = 首次出现者中下标小于 t 的个数**
  ——这是一个前缀和，不是排序问题。
- `da[key(t)] = atomicMin(da[key(t)], t)`（INT_MAX 为空）之后
  `is_first[t] = (da[key(t)] == t)` 恰好标出首次出现者。
- 剩下的只是对 `is_first` 做排他扫描。parent 下标天然升序，排名即
  first-touch 序。

| 维度 | A. 照搬 CUDA：claim + radix sort | B. scan-rank（本步） | C. 升序 atomicCAS 串行 claim |
|---|---|---|---|
| work | O(n) + O(n·passes) | O(n)，每 pass 恒定 | O(n) |
| 关键路径 | 排序网络 / 多次全局往返 | 1 次 atomicMin + 3 次扫描 | n 次 CAS 串行依赖链 |
| 额外全局内存 | claimed-cell 数组 + 排序 scratch | `bsum{nb}` + `boff{nb+1}`（nb = ceil(n/256)，N0=262144 → 4 KB + 4 KB） | 无 |
| dispatch 数 | 4 子 pass | 4（memset + claim/reduce/root/emit） | 1 |
| 实现依赖 | 需要自写 radix（Vulkan 无 CUB） | 无 | 无 |
| 顺序保证 | 显式排序 | 构造性的（下标序） | 构造性的 |

选 B：它把"复现 first-touch 序"从**排序后保持**变成**按定义成立**，
不引入任何新的依赖；C 的串行链与 host 现状同阶（host 注释实测 53 vs
20 ms 的并行化净亏损就是这个方向），没有理由把 host 的串行链搬到 GPU。
A 是 CUDA 侧为了用现成库的合理选择，在 Vulkan 侧只剩成本。

## 2. 算法（4 个 pass，一次同步 submit）

`n` 个 parent，256 线程/workgroup，`nb = ceil(n/256)`：

| pass | 每 | 做什么 |
|---|---|---|
| claim | 1 线程 = 1 parent t | `z2 = z>>1`；`z2 >= zdomc` → return（== host `continue`）；`atomicMin(da[cell], t)` |
| reduce | 1 线程 = 1 parent t | 重算 key，`flag = (da[cell] == t)`；block 树形归约 → `bsum[block]` |
| root | 单 workgroup，512 线程 | 线程 li 拥有连续块区间 `[li*per, min(nb,(li+1)*per))`（`per = ceil(nb/512)`）；Hillis-Steele 包含扫描 → `boff[]` 排他、`boff[nb] = total` |
| emit | 1 线程 = 1 parent t | block 内 Hillis-Steele 包含扫描取排他名次 → `slot = boff[block] + excl`；写 `out_xyz`、`da_s[cell] = slot`、8 个成员、`out_cnt`；t==0 写 `out_n = boff[nb]` |

reduce 不复用 claim 的输出再归约一次表：表有 `Rp2*Cp2*zdomc` 个 cell
（远多于 n），按 **parent** 而不是按 cell 做归约才是 O(n)。

## 3. Layout（iron rule #4，两侧逐字）

全部一维连续 I32，flat 语义两侧相同（不存在轴序重解释）：

| 张量 | 形状 | 语义 | 对应 host 量 |
|---|---|---|---|
| `bins` | `{N0}` | 入，仅 l0==1：`t = r*W + c` 处的 z-bin | `slot_z[0]`（S1 的输出） |
| `in_xyz` | `{3, cap}` | 入，仅 l0≥2：`3*t + {0,1,2}` = parent `{r, c, z}` | `slot_r/c/z[l0-1]` |
| `da` | `{Rp2*Cp2*zdomc}` | scratch：cell → 首次出现者下标（INT_MAX = 空） | — |
| `da_s` | `{Rp2*Cp2*zdomc}` | 出：cell → child slot（即下一级的 `da_p`） | `da_table[l0]` 的 `cell.slot` |
| `da_p` | `{Rp*Cp*zdomp}` | 入，仅 l0≥2：上一级的 `da_s` | `find_slot(l0-1, …)` |
| `bsum` / `boff` | `{nb}` / `{nb+1}` | block 计数 / 排他扫描 | — |
| `out_xyz` | `{3, cap}` | `3*s + {0,1,2}` = `{r>>1, c>>1, z>>1}` | `slot_r/c/z[l0]` |
| `out_cnt` | `{cap}` | 映射进该桶的 parent 数 | `pool_cnt[s]` |
| `out_pidx` | `{8, cap}` | `s*8 + k`：parent 在 `(2*r2+((k>>2)&1), 2*c2+((k>>1)&1), 2*z2+(k&1))` 的 slot 或 sentinel | `ref_pidx[l0-1][k][s]`（k 序同 host） |
| `out_n` | `{1}` | child slot 总数 | `n_alive[l0]` |

cell 公式：`(r2 * Cp2 + c2) * zdomc + z2`，`Cp2 = ceil(Cp/2)`；cell 的
r2/c2 可达上界见 §5.3。

## 4. 实现

### 4.1 patch 0017（`third_party/ggml-patches/0017-vulkan-refiner-pool-device.patch`，685 行，7 文件 +606）

| 文件 | 改动 |
|---|---|
| `vulkan-shaders/refiner_pool_{claim,reduce,root,emit}.comp` | 新增 79 / 73 / 73 / 159 行，共用同一 push constant 块（12 × int32） |
| `.../vulkan-shaders-gen.cpp` | 4 个 `string_to_spv("refiner_pool_*", …)` |
| `src/ggml-vulkan/ggml-vulkan.cpp` | 4 个 pipeline 成员、`vk_refiner_pool_push_constants`、4 条 `create_pipeline`（256 / 256 / 512 / 256 线程）、`ggml_vk_refiner_pool()` |
| `include/ggml-vk-refiner.h` | `ggml_vk_refiner_pool_params` + API + layout 契约 |

API（同步，fence 协议同 patch 0014/0016）：

```cpp
void ggml_vk_refiner_pool(ggml_backend_t backend, const ggml_tensor * bins,
        const ggml_tensor * in_xyz, ggml_tensor * da, ggml_tensor * da_s,
        const ggml_tensor * da_p, ggml_tensor * bsum, ggml_tensor * boff,
        ggml_tensor * out_xyz, ggml_tensor * out_cnt, ggml_tensor * out_pidx,
        ggml_tensor * out_n, const ggml_vk_refiner_pool_params * prm);
// 序列：memset(da) + memset(da_s) = INT_MAX -> sync -> claim -> sync
//       -> reduce -> sync -> root -> sync -> emit -> sync -> submit -> fence
```

断言覆盖：全 I32 连续；`l0 ∈ [1,4]`；l0==1 时 `in_xyz == da_p ==
nullptr`、`n == H*W`、`Rp == H && Cp == W`；l0≥2 时 `Rp >= Hp`、
`Cp >= Wp`、`da_p >= Rp*Cp*zdomp`；`da/da_s >= ceil(Rp/2)*ceil(Cp/2)*zdomc`；
输出容量 ≥ `3n / n / 8n`。

**两个非显然的设计点**：

1. **`da_s` 必须是独立表**。若把 slot 号就地写回 `da`，被覆盖的值 s
   可能恰好等于另一个 parent 的下标 t，使它误判自己是首次出现者。
2. **`da_s` 前缀必须填 INT_MAX**。emit 只写首次出现者的 cell；下一级把
   `da_s` 当 `da_p` 查表，垃圾值会伪造出 pool 成员。链式（l0≥2）才
   需要，l0==1 时无害，所以 API 统一填。

### 4.2 src 侧 shadow 接线（`src/vggt_graph.cpp`，+175 行）

生产路径零改动；全部在 `#ifdef MAP_USE_VULKAN` 内。

- `MAPGGML_VKPOOL_DEBUG` 未设 → `vk_pool_probe()` 为 false，不创建张量、
  不调 kernel（同一二进制 A/B）。
- `VkPoolProbe`：专用设备缓冲一次分配（`ggml_backend_alloc_buffer` +
  `ggml_backend_tensor_alloc`，不走 gallocr——pitfall #16/#22），
  `~VkPoolProbe` 释放。DA 表按硬上限 `Hl[1]*Wl[1]*1024` 分配。
- `build_refiner_slots`：`l == 0` 迭代结束处快照
  `host_pool_l1`——`pool_cnt` 是跨级共享的（深级覆盖浅级计数），不快照
  就会被后续级覆盖。
- run 循环钩子（host index fill 之后、upload 之前）：上传 `ld` →
  `ggml_vk_refiner_bins`（S1）→ `ggml_vk_refiner_pool(l0=1)` → 读回 →
  与 `slot_r/c/z[1]`、`n_alive[1]`、`host_pool_l1`、`ref_pidx[0][k]`
  逐项比对 + FNV-1a → `fprintf(stderr, "[VKPOOL] …")`。不新增 timing key。

## 5. 对抗探针修掉的三类缺陷（真实数据全部碰不到）

`tests/refiner_pool_vk_probe.cpp`（324 行，手工编译，不进 CMake）：
参照是 **hashmap twin**（以 (r,c,z) 为键的独立实现，即官方 FlexGEMM
语义），不是 host 直接寻址表的复制。每个 case 把同一个 kernel 链到
第 4 级。

### 5.1 `pool_cnt` ≠ 命中数

host 的 `pool_cnt` 在 pool 循环里按"映射进桶的 parent"计数，只丢弃
`z2 >= zdom[l+1]`；`find_slot` 的拒绝（level-0 `z >= zdom[0]` 的硬上限
parent；坐标越过子网格的 slot）**不影响计数**——它们计数但
`pidx = sentinel`。首版 emit 把 `cnt` 实现成命中数，hard-cap case
（zdom = 1024）差 1。修法：`ex`（存在，计数）与 `hit`（成员）分离。

### 5.2 `find_slot` 的 zdomp 界

level 0 的 parent 若 `z >= zdom[0]`（span ≥ 1024 硬上限）确实存在于
bins 里，但 host `find_slot(0, …)` 返回 -1。emit 必须显式带上
`nz < zdomp`；`zdomp-bound` case（z ∈ {1023, 1024}）专测此项。

### 5.3 奇数父维 → 可达维度复合（本步最大的发现）

518×518 输入：`Hl = 518, 259, 129, 64, 32`。level 1 有 259 行，parent
`r = 258` → child `r2 = 129 = Hl[2]`，**越出子网格一行**——host 照样
存储这个 slot（`slot_r[2]` 里出现 129），`find_slot` 因 `r >= Hl[2]`
拒绝它。两处受影响：

- cell 间距若用 `Wl[l0]`（= 128）推导，`c2 = 129` 会混叠进下一行；
- 这个越界会**沿级复合**：可达维度 `reach[0] = 518`，
  `reach[l+1] = ceil(reach[l]/2)` → 518 → 259 → **130** → **65** →
  **33**，而 `Hl = 518 → 259 → 129 → 64 → 32`。用 `Hl/Hp` 推导间距在
  l0=3、4 仍然错（第二轮探针 L2→3 的 pidx、L3→4 的 n 失败）。

修法：API 直接传 parent 的**真实可达维度** `Rp, Cp`（l0==1：H, W；
l0≥2：上一级的 `Rp2, Cp2`），cell 间距 = `ceil(Cp/2)`，父表行距 =
`Cp`。512 输入每级都是偶数，`reach == Hl`，与 host 完全一致——所以
真实数据 shadow 对这个缺陷是**假阴性**的，只有对抗探针能抓到
（pitfall #38）。

### 5.4 探针自身的一个缺陷（非 kernel）

twin 的 `reach[]` 最初只按 H 推导（单数组），非方形 case（2×127）
下 `Cp` 被错设，触发 API 断言。已拆成 `rh[] / rw[]`。记在这里是因为
它说明"参照侧不一致"时要先怀疑参照（pitfall #15）。

## 6. 验收证据

### 6.1 真实数据 shadow：24/24 迭代 IDENTICAL

`MAPGGML_VKPOOL_DEBUG=1`，`--H 512 --W 512 --S 2 --tracking`，每次迭代
逐 slot 比对 `n` / xyz / cnt / 8×pidx：

| 运行 | 帧 | 迭代 | mismatch | n（dev == host） | zdom01 |
|---|---|---|---|---|---|
| kart f16 | `/tmp/frames512.bin` | 6 | 0 | 113094, 108502, 107660, 113934, 108359, 107310 | 558,279 … 545,273 |
| kart f32 | 同上 | 6 | 0 | 113082, 108173, 107580, 114097, 108168, 107386 | 558,279 … 544,272 |
| kart q8_0 | 同上 | 6 | 0 | 113351, 108715, 108354, 113924, 108454, 107137 | 563,282 … 547,274 |
| teaser f16 | `/tmp/vggt_smoke/frames_512.bin` | 6 | 0 | 90948, 87367, 86376, 90948, 88668, 87126 | 211,106 … 205,103 |

合计 24 迭代 × (xyz + cnt + 8 pidx) ≈ 24 × ~109k × 12 ≈ 31M 个整数逐项
相等，xyz 与 pidx 的 FNV-1a 两侧相同，无 assert。日志 `probe_*.log`。

### 6.2 对抗探针：12/12 case、29 个层级比较 ALL PASS（`adversarial.log`）

| case | HxW | 级数 | 覆盖 | 结果 |
|---|---|---|---|---|
| uniform | 64×64 | 4 | 4 级链式 | 4/4 |
| all-equal | 64×64 | 4 | 每桶 8 成员 | 4/4 |
| hard-cap | 16×16 | 4 | zdom = 1024,1024,747,374,187；cnt≠命中数（§5.1） | 4/4 |
| zdomp-bound | 32×32 | 2 | z ∈ {1023, 1024}：计数但不命中（§5.2） | 2/2 |
| multi-z-col | 64×64 | 2 | 同一 (r2,c2) 列多个 child slot | 2/2 |
| n = 4 / 254 / 256 / 258 | 2×2…2×129 | 1 | workgroup 尾界（单 block、255 尾、对齐、257 尾） | 4/4 |
| tail-first | 2×129 | 1 | 首次出现者全在尾 block 的 2 个活线程 | 1/1 |
| **518×518-chain** | 518×518 | 4 | n = 268324 → nb = 1049（root `per = 3`）；奇数父维 + 可达维度复合（§5.3）；注意 device 结果 == twin（官方语义），而 host 在同输入下会合并桶（§7） | 4/4（n = 266648 / 253025 / 169569 / 34567） |
| 512×512-sparse | 512×512 | 4 | 生产形状 + 重 zdom drop（zdom = 1024,1024,1000,500,250） | 4/4 |

### 6.3 生产路径零足迹（同一二进制，probe ON vs OFF）

kart f16 / f32 / q8_0 + teaser f16，各 13 个输出 `.bin`，**52/52 md5
全等**（`md5_probe_on.txt` vs `md5_probe_off.txt`）；`o.meta.json`
仅 `/timing_ms/*` 不同。

### 6.4 patch 栈终验（iron rule #1）

`bash scripts/verify_ggml_patch_stack.sh`：`git archive HEAD` + 升序
16 patch → **16/16 applied、无 SKIPPED**、与 live worktree 逐字节一致；
降序 reverse-apply → 回到 pristine HEAD。`RESULT: PASS`
（`verify_patch_stack.log`）。live worktree 上逐 patch 的
`git apply --check --reverse`：0005/0006/0012（既有的升序顺序脆弱，
S1 README §6）与 0014/0016（0017 改了它们新增的 header / cpp /
gen.cpp 行）报失败，均属"后 patch 改了前 patch 的行"这一类，
fresh 重放已证明无实害。

### 6.5 四 build 重建（pitfall #9）与 gate

build-cpu / cuda / dump / vulkan 全部重建成功；`MAPGGML_VKPOOL_DEBUG`
字符串仅存在于 build-vulkan（cpu/cuda/dump 为 0）。gate 口径与
S1 / lev14-vk5 相同：

| 组 | 结果 | 与 S1 日志对比 |
|---|---|---|
| pi4 kart（f16/f32/q8_0 × CPU/CUDA/Vulkan） | **9/9** | 整文件逐字节相同 |
| pi4 kart f16act（× CUDA/Vulkan） | **6/6** | 整文件逐字节相同 |
| pi4 teaser（× CPU/CUDA/Vulkan） | **9/9** | 整文件逐字节相同 |
| pi4 teaser f16act（× CUDA/Vulkan） | **6/6** | 整文件逐字节相同 |
| **pi4 合计** | **30/30** | |
| fleet Vulkan（6 模型 × 各自 K 档位） | **18/18** | 18/18 cell 逐 cell 相同 |

fleet 显式传 `"f16 q8_0 q6_K q5_K"`，cell 数 == 18（pi3 / vggt 取
q5_K，其余取 q6_K），无 `CLI FAILED`。

**耗时指示值（不是测量结论）**：probe 行的墙钟含 ld 上传、两次
memset（`da`/`da_s` 前缀 ≈ 2 × 256×256×zdom[1] × 4 B，zdom[1]≈279 时
≈ 146 MB）、4 次 dispatch、读回，以及 host 侧逐项比对与 FNV 哈希：
kart 1.41–3.58 ms/迭代（首迭代 ≈3.5），teaser 1.05–2.99 ms。它是
设备开销的**上界**，且是 loaded-day 数字；S3 链到 4 级、S5 集成后再
用 `--timing` 出结论。

## 7. Open finding：host DA 表在奇数网格下合并不同的桶（先于本步存在，未修）

`build_refiner_slots`（`src/vggt_graph.cpp`，pool 循环）的 cell 下标：

```cpp
// 表容量 = Hl[l+1] * Wl[l+1] * 1024（硬上限），只寻址 * zdom[l+1] 前缀
da_table[l + 1][((size_t)r2 * Wl[l + 1] + c2) * zdom[l + 1] + z2]
```

父维为奇数时 child 坐标可以等于 `Wl[l+1]`（518：level 1 有 259 列，
`c = 258 → c2 = 129 = Wl[2]`），间距为 `Wl[l+1]` 的下标把
`((r2, 129, z2)` 与 `(r2+1, 0, z2)` 映射到**同一个 cell**——两个不同的桶
被合并成一个 slot（§5.3 的可达维度复合就是这件事的另一面；device
kernel 用 `ceil(Cp/2)` 作间距，不受影响）。

**实测**（把 host 循环的下标算术逐字照抄，随机 bins，对照以 (r2,c2,z2)
为键的集合）：

| 输入 | span | L0→1 | L1→2 | L2→3 | L3→4 |
|---|---|---|---|---|---|
| 512×512 | 500 | 0 / 260606 | 0 / 247116 | 0 / 165307 | 0 / 32690 |
| 518×518 | 500 | 0 / 266693 | **115** / 252932 | **1343** / 169490 | **949** / 34611 |
| 518×518 | 1023 | 0 / 267540 | **60** / 260512 | **943** / 211769 | **1517** / 67518 |

（单元格 = 被合并的桶组数 / 真实桶数；首例 `{(0,129,43), (1,0,43)}`。）
512 下每级为零；518 下约 0.05%–3% 的桶受影响。

**范围界定（两点都核过）**：

- **不是 heap 越界**：越界下标只越过“被寻址前缀”，仍落在硬上限
  分配的未用尾部（如 L1→2 最大 2113144 < 17040384）。真正越过分配
  需要 `zdom[l] == 1024`，即 level-0 span ≥ 2046 个 bin（log-depth
  跨度 8，≈3000× 深度比），实际不可达。未用尾部被写入的 cell 带
  当前 gen，下一次 build `da_gen++` 后即失效，不会串到下一次。
- **pi4 的登记分辨率是 512**（`run_mapggml.sh` 的 `model_info`、gate 的
  `RES[pi4]=512`），所以当前没有受影响的运行路径；触发条件是任何
  `Hl[l]` 在某级为奇数的输入尺寸（非 16 的倍数）。

建议：S3 把 host 的间距/容量改用可达维度（`rh[l+1] = ceil(rh[l]/2)`，
与本步 device kernel 及 `tests/refiner_pool_vk_probe.cpp` 的 twin 同一
公式），并用 518 口径补一个 gate cell；CUDA 侧 patch 0009 的 device
index build 是否有同类问题未核查。

## 8. 复现

（仓库根 `.gitignore` 忽略 `*.log`：本目录的 `*.log` 只存在于本地，
入库的是合并副本 `evidence_logs.txt` 与汇总 `gate_summary.txt`。）

```bash
cd cpp_ggml
cmake --build build-vulkan -j8          # 新 shader 由 file(GLOB) 拾取
for b in build-cpu build-cuda build-dump; do cmake --build $b --target vggt-cli -j8; done
nm -D build-vulkan/lib/libggml-vulkan.so | grep -c ggml_vk_refiner_pool  # 1
for k in claim reduce root emit; do strings build-vulkan/lib/libggml-vulkan.so | grep -c refiner_pool_$k; done  # 4
bash scripts/verify_ggml_patch_stack.sh                                 # RESULT: PASS

# shadow probe (real data)
MAPGGML_VKPOOL_DEBUG=1 build-vulkan/bin/vggt-cli --model models/gguf/pi4-f16.gguf \
    --bin /tmp/frames512.bin --H 512 --W 512 --S 2 --tracking --out-prefix /tmp/s2_probe/on 2>&1 | grep VKPOOL
# adversarial probe (以构建成功为前提：shader 编译失败时旧库仍会被运行)
g++ -O2 -std=c++17 -I third_party/ggml/include tests/refiner_pool_vk_probe.cpp \
    -o /tmp/refiner_pool_vk_probe -L build-vulkan/lib -lggml -lggml-base -lggml-vulkan \
    -Wl,-rpath,$PWD/build-vulkan/lib && /tmp/refiner_pool_vk_probe     # ALL PASS
# gate (30/30 + fleet Vulkan 18/18)
bash scripts/e2e_gate_matrix.sh pi4 "f16 f32 q8_0"
MAPGGML_F16ACT=1 bash scripts/e2e_gate_matrix.sh pi4 "f16 f32 q8_0"
bash /tmp/gate_pi4_teaser.sh pi4 "f16 f32 q8_0"          # teaser frames + ref=/tmp/mapggml/ref/pi4
MAPGGML_F16ACT=1 bash /tmp/gate_pi4_teaser.sh pi4 "f16 f32 q8_0"
bash /tmp/gate_fleet_vk.sh "vggt_omega pi3 pi3x mapanything vggt dust3r" "f16 q8_0 q6_K q5_K"   # == e2e_gate_matrix.sh 的 BUILDS=(build-vulkan) 版
```

## 9. 下一步（S3–S5）

- **S3 四级链 + n_alive readback**：`ggml_vk_refiner_pool` 的 l0≥2 路径
  已由对抗探针验证（in_xyz / da_p / da_s 链式），S3 只需在 shadow 里
  串起来 + 4 个同步点的墙钟；同时处理 §7（host 桶合并）——注意
  device 版遵循官方语义，host 修好后两边才在 518 下可比。
- **S4 fill kernels**：conv/pinv/up/cond/feat 的设备端填充，7/7 md5
  判据。
- **S5 集成 + A/B**：生产路径切到 device 输出，same-load A/B。集成时
  memset 成本要重估：`da`/`da_s` 按 runtime zdom 前缀填（已是），且
  l0==1 时 `da_s` 可免填（下一级若改成直接读 `da` 的首次出现者下标
  则需重新论证）。
