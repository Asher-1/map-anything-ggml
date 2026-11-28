# lev14-Gap1-S1：Vulkan device bins（patch 0016）——shadow 验收通过，生产路径零足迹

日期：2026-11-25（loaded day：外部 ninja -j12×2 构建，load ≈33）。
状态：**S1 验收通过，尚未接入生产**。device bins 与 host 逐字节
identical、bmin/bmax 一致；gate 30/30 + fleet Vulkan 18/18。
**本步没有延迟结论**：S1 按设计是 shadow 模式（生产路径零改动），
没有收益可测；probe 打印的墙钟仅为 loaded-day 指示值（§5.1）。

计划与验收标准见 `../lev14_gap1_plan/README.md` §4：
> S1 bins_raw/bins_sub + readback：device bins 与 host 逐字节
> identical；bmin/bmax 一致。~1 kernel + 归约。

## 1. 范围：Gap1 里唯一不需要 hashmap 的一段

Gap1 病理（lev14 勘察）：pi4 refiner 的 pooled levels 1-4 的
`find_slot` / first-touch / `n_alive` 仍在 host 串行执行，每迭代
~43 ms host index 计算 + ~27 ms H2D upload，合计 ≈70 ms。这是 CUDA
patch 0009 已解决问题的 Vulkan 孪生。

`build_refiner_slots`（`src/vggt_graph.cpp`）的 host phase-1 开头是
一段与 hashmap 无关的纯逐像素整数化：

```
b = (int)std::nearbyintf(log_depth[n] * 256.0f);   // raw bin
bmin/bmax 归约（serial min/max）
bins_scratch[n] -= bmin;                           // == slot_z[0][n]
```

S1 把这整段搬到 device，对应 CUDA 的 `k_bins_raw` + `k_bins_sub`
（`src/ggml-cuda/refiner_idx.cu`）。它同时是 S2-S5 的地基：device
`bins` 就是 level-1 pool 的输入 `slot_z[0]`，device `bmin/bmax` 是
`zdom[l] = min(1024, (span>>l)+1)` 的 `span` 来源。

**与 CUDA 参考的一处有意差异**：CUDA 的 raw→sub 之间回 host 读
`bminmax` 再算 `zdom`；Vulkan 版把 `bminmax` 留在 device，raw→sub
合并为**一次同步 submit**（`ggml_vk_sync_buffers` 作 barrier），不
做 host 往返。`zdom` 的 device 侧计算留给 S3（n_alive readback）。

## 2. Layout（iron rule #4，两侧逐字）

| 张量 | ggml 形状/类型 | flat 语义 | 对应 host 量 |
|---|---|---|---|
| `ld` | `{N0}` F32 | `t = r*W + c`（行主序像素网格），当前 log-depth | `Pi4Impl::run` 的 `ld` |
| `bins` (raw 相) | `{N0}` I32 | `int(roundEven(ld[t]*256.0))` | 局部 `b` |
| `bins` (sub 相) | `{N0}` I32 | `raw - bminmax[0]` | `bins_scratch[t]` == `slot_z[0][t]` |
| `bminmax` | `{2}` I32 | 入 `{INT_MAX, INT_MIN}`；出 `{bmin, bmax}`（**raw** bin 域） | `bmin` / `bmax` |

`N0 = H*W = 262144`（512×512）。三张量均一维连续，不存在
`{W,H,C,S}` ↔ `(S,C,H,W)` 那类轴序陷阱；风险全部集中在**舍入**
一处（§4）。

## 3. 实现

### 3.1 patch 0016（`third_party/ggml-patches/0016-vulkan-refiner-bins-device.patch`，227 行）

| 文件 | 改动 |
|---|---|
| `src/ggml-vulkan/vulkan-shaders/refiner_bins.comp` | 新增（83 行），单源双相 |
| `.../vulkan-shaders-gen.cpp` | `refiner_bins_raw`（PHASE_SUB=0）/`refiner_bins_sub`（PHASE_SUB=1）两个 SPV |
| `src/ggml-vulkan/ggml-vulkan.cpp` | 2 个 pipeline 成员、`vk_refiner_bins_push_constants{N0}`、2 条 `create_pipeline`（workgroup 256）、`ggml_vk_refiner_bins()` |
| `include/ggml-vk-refiner.h` | API 声明 + layout 契约注释 |

**shader（raw 相）**：每线程 `b = int(roundEven(ld[n]*256.0))` 写
`bins[n]`；workgroup 内 shared 树归约（`s=128..1`，9 级 barrier）后
lane0 对 `bminmax[0/1]` 各做一次 `atomicMin/atomicMax(int)`。
N0=262144 → 1024 个 workgroup → 总计 1024 次原子，而非 262144 次
在两个 cell 上争用。**尾线程（`n >= N0`）贡献归约单位元而不是
`return`**——`barrier()` 要求 workgroup 全体到达（探针 N=255/257/
262181 三个尾部形状专测此项）。单位元：`lo = INT_MAX`、
`hi = INT_MIN`。

**shader（sub 相）**：`bins[n] -= bminmax[0]`，尾线程直接 return。
binding 0（`ld`）在两相都声明，使两个 pipeline 共享同一 descriptor
layout（launcher 两次绑定同样三个 buffer）。

**API**（同步）：

```cpp
void ggml_vk_refiner_bins(ggml_backend_t backend, const ggml_tensor * ld,
                          ggml_tensor * bins, ggml_tensor * bminmax);
// asserts: F32/I32/I32, contiguous, nelems(bins)==N0, nelems(bminmax)==2
// submit: raw -> ggml_vk_sync_buffers -> sub -> ggml_vk_sync_buffers
//         -> one submit -> waitForFences(device->fence)
```

fence 协议沿用 patch 0014 的 `ggml_vk_refiner_conv0`（同一
`device->fence`，submit 后 wait + resetFences）。

### 3.2 src 侧 shadow 接线（`src/vggt_graph.cpp`，+93 行）

生产路径零改动；全部 Vulkan 代码在 `#ifdef MAP_USE_VULKAN` 内。

- `MAPGGML_VKBINS_DEBUG` 未设 → `vk_bins_probe()` 为 false，不创建
  张量、不调 kernel：**同一二进制的 A/B**（unset env == 生产路径）。
- `build_graph_b()`：`if (vk_bins_probe())` 才创建 `b_ld0` F32{N0} /
  `b_bins_dev` I32{N0} / `b_bminmax` I32{2}（均 `ggml_set_input`，由
  gallocr 在 bctx 分配）；`free_graph_b` 置空。
- run 循环钩子：**graph-B 重建与 `upload_cond()` 之后**、index fill
  之前调 `vk_bins_shadow(ld)`。位置是时序 bug 的修正结果——首帧首
  迭代 `need=true` 时 graph_b 尚不存在，`b_ld0 == nullptr`。
- `vk_bins_shadow`：上传 `ld` + `bminmax={INT_MAX,INT_MIN}` →
  `ggml_vk_refiner_bins` → 读回 → 与 `bins_scratch` 逐元素比对 +
  FNV-1a，与 `host_bmin/host_bmax` 比对 →
  `fprintf(stderr, "[VKBINS] N0=%d %s: ...")`。不新增 timing key。
- 无守卫的 bookkeeping 仅两行：`build_refiner_slots` 末尾记录
  `host_bmin = bmin; host_bmax = bmax;`（+ 两个 int 成员）。因此
  build-cpu/cuda/dump 也须重建才与源码一致（pitfall #9，§5.5）。

## 4. 数值等价论证

kernel 对每个元素只做**一次**浮点决策：`roundEven(ld*256.0)`。

1. `*256.0` 是 2 的幂缩放——精确，无舍入（除溢出到 ±inf，见下）。
2. `roundEven` == 默认 `FE_TONEAREST` 下的 `nearbyintf`；src 与 ggml
   均无 `fesetround`（grep 确认）。`nearbyintf` 不触发 FE_INEXACT，
   也不受 `-ffast-math` 的重写影响。
3. 之后全是整数运算（减法、min/max），无结合序敏感性：归约树形状
   与 host 串行 min/max 无关。
4. 域：`int(roundEven(f))` 对 |f| < 2^31 精确；pi4 的 log-depth 实测
   raw bin 范围约 [-430, 170]，距溢出 6 个数量级。subnormal/±0 的
   `*256` 同样精确（探针覆盖）。

真实数据几乎不会落到唯一的敏感点——**精确 .5 平局**——所以仅靠
gate 帧 shadow 比对会对错误舍入模式产生假阴性（pitfall #38）。故
另写对抗性探针（§5.2）把边界种进去。

## 5. 验收证据

### 5.1 真实数据 shadow probe：24/24 迭代 IDENTICAL

`MAPGGML_VKBINS_DEBUG=1`，每次迭代对 N0=262144 个元素逐元素比对：

| 运行 | 迭代 | mismatch | bmin/bmax（dev == host） | 日志 |
|---|---|---|---|---|
| kart f16 | 6 | 0 | {-424,133} {-424,126} {-424,121} {-420,169} {-420,142} {-420,124} | `probe_kart_f16.log` |
| kart f32 | 6 | 0 | {-424,133} … {-420,123} | `probe_kart_f32.log` |
| kart q8_0 | 6 | 0 | {-429,133} {-428,128} {-429,121} {-423,166} {-424,140} {-424,122} | `probe_kart_q8_0.log` |
| teaser f16 | 6 | 0 | {-48,162} {-46,159} {-45,159} {-48,162} {-44,160} {-43,161} | `probe_teaser_f16.log` |

每次迭代 dev 与 host 的 FNV-1a 哈希相等；负 `bmin` 路径（全部）
与正 `bmax` 均覆盖；合计 24 × 262144 ≈ 6.3M 元素，零 mismatch，
无 assert。

probe 打印的 "upload+kernel+readback" 墙钟（首迭代 27.0 ms，后续
0.6–5.8 ms）**是 loaded day 的指示值，不是测量结论**，且包含
shadow 专有的 D2H 读回，与 S5 集成后的真实开销无关。

### 5.2 对抗性探针：12/12 ALL PASS（`tests/refiner_bins_vk_probe.cpp`）

独立于 CLI：直接调 `ggml_vk_refiner_bins`，每 case 专用设备缓冲
（pitfall #16），与 host twin 逐元素 + `{bmin,bmax}` 比对。

| case | N | 覆盖 | bminmax |
|---|---|---|---|
| ties | 1201 | `ld=(k+0.5)/256`，k 奇/偶 × 正/负：精确 .5 平局（-2.5→-2、-3.5→-4） | {-600,600} |
| near-ties | 1202 | 每个平局的 `nextafterf(±∞)` 邻域 | {-300,301} |
| special | 64 | ±0、±最小 subnormal、±FLT_MIN、±1e-30、\|raw\| 至 2^21 的整数与 ±.5 平局 | {-2097156,2097156} |
| random+tail | 262181 | xorshift 均匀 [-8,8] + 37 线程尾 | {-2048,2048} |
| N=1 | 1 | bmin == bmax | {-1832,-1832} |
| N=255/256/257 | — | workgroup 尾界（255 尾、恰好对齐、257 尾） | {-2045,2006} ×3 |
| N=262144 | — | 生产形状 | {-2048,2048} |
| all-positive | 100000 | raw bin 全正 | {512,4608} |
| all-negative | 100000 | raw bin 全负 | {-4608,-512} |
| all-equal | 5000 | span=0 → 全 0 | {316,316} |

日志：`adversarial.log`。

### 5.3 生产路径零足迹（同一二进制，probe ON vs OFF）

kart f16 `--tracking`，14 个输出 `.bin` md5 全等（`md5_probe_on.txt`
vs `md5_probe_off.txt`）；`o.meta.json` 仅 `/timing_ms/*` 不同（去掉
`timing_ms` 后 JSON 逐键相同）。

### 5.4 patch 栈终验（iron rule #1）

`bash scripts/verify_ggml_patch_stack.sh`（本步新增，§6）：
`git archive HEAD` + 升序 15 patch → **15/15 applied、无 SKIPPED**、
与 live worktree 逐字节一致；降序 reverse-apply → 回到 pristine HEAD。
`RESULT: PASS`（`verify_patch_stack.log`）。`apply_ggml_patches.sh`
在 live worktree 上独立运行：15 processed，worktree 无变化（幂等）。

### 5.5 四 build 重建（pitfall #9）与 gate

src 的无守卫 bookkeeping（§3.2）使 build-cpu/cuda/dump 的旧二进制
与源码不一致，四个 build 全部重建（vggt_graph.cpp.o 22:55:48-22:56:05，
增量 no-op；`MAPGGML_VKBINS_DEBUG` 字符串仅存在于 build-vulkan 二进制，
符合守卫设计）。gate 口径与 lev14-vk5 相同，全部在重建后的二进制上跑：

| 组 | 结果 | 日志 |
|---|---|---|
| pi4 kart（f16/f32/q8_0 × CPU/CUDA/Vulkan） | **9/9** | `gate_kart.log` |
| pi4 kart f16act（× CUDA/Vulkan） | **6/6** | `gate_kart_f16act.log` |
| pi4 teaser（× CPU/CUDA/Vulkan） | **9/9** | `gate_teaser.log` |
| pi4 teaser f16act（× CUDA/Vulkan） | **6/6** | `gate_teaser_f16act.log` |
| **pi4 合计** | **30/30** | |
| fleet Vulkan（6 模型 × 各自 gate 档位） | **18/18** | `gate_fleet_vulkan.log` + `gate_fleet_vulkan_q5k.log` |

cell 数 == `GATE: PASS` 行数，无 `CLI FAILED`（非 0/0 空跑，pitfall #39）。

**与 lev14 final gate 日志的逐字对比**（shadow 模式下指标理应不变，实测
如此）：

- pi4 四组日志与 lev14 final gate 日志（归档副本：
  `../lev14_vk5_norm_sg/gate_{kart,kart_f16act,teaser,teaser_f16act}.log`，
  原 /tmp/l14v2_gate_*_final.log 已清理）**逐字节相同**（30 cell，
  三后端、f16/f32/q8_0 × default/f16act）；
- fleet 18 cell 的指标正文与 final fleet Vulkan 日志（归档副本：
  `../lev14_vk5_norm_sg/gate_fleet_vulkan.log`，原 /tmp/l14v2_gate_fleet_vk2.log
  已清理）逐 cell 相同
  （按 cell 头解析比对；排除日志结尾 `====` 分隔线后 18/18 一致）。

**fleet 口径的一个坑**（本次踩到）：`e2e_gate_matrix.sh` 的默认档位是
`f16 f32 q8_0 q6_K`，而 fleet 定义中 pi3 / vggt 的 K 档是 **q5_K**
（AGENTS §8）。只传 archs 不传 quants 会得到 **16/16**——两个 q5_K
cell 被 `[[ -z $gguf ]] && continue` 静默跳过，且 16/16 看起来像
全绿。本次补跑 `"pi3 vggt" "q5_K"` 2/2 才凑齐 18/18。跑 fleet 时要
显式传 `"f16 q8_0 q6_K q5_K"`，并核对 cell 数 == 18。

## 6. patch 栈审计事件：0010 在 fresh worktree 上永不生效（先于本步存在）

生成 0016 前按铁律做全栈 `--check --reverse`，0005/0006/0010/0012
报失败。用 `git archive HEAD` 干净重放定位，两类原因：

1. **升序 reverse-check 天然顺序脆弱**：后 patch 改了前 patch 新增的
   行，前 patch 的 reverse 上下文即失配（0005/0006/0012 属此类，
   live worktree 上是假失败）。0016 落地后 0014 也进入此类（0016 改
   了 0014 新建的 `ggml-vk-refiner.h`）——fresh worktree 上 0014 先
   于 0016 应用，无实害。
2. **0010 真缺陷**：0003 曾被重生成为超集，已含 0010 对
   `ggml-cuda.h` / `ggml-cuda.cu` 的 hunks → 0010 forward 与 reverse
   check 双失败 → `apply_ggml_patches.sh` 把**整个** 0010 判为
   "superseded" 跳过 → 0010 独有的两个新文件
   `src/ggml-cuda/submconv_tc.cu` / `.cuh` 在 fresh worktree 永不生成，
   而 `ggml-cuda.cu` 已 `#include "ggml-cuda/submconv_tc.cuh"`
   → **CUDA fresh build 必断**（现有 build 目录靠增量构建掩盖了它）。

修复：0010 重生成为**仅两个新文件的 diff** + 前导说明（473→421 行）。
验证：重放 == worktree（`diff -rq` 空），降序 reverse 全回 HEAD。

方法论上的判别（本步踩到一次）：第一次 /tmp 重放后把**已被
reverse-apply 过的副本**当成重放结果去 diff，得出"全部文件不同"的
错误中间结论。重放验证必须在干净副本上做、并在任何 reverse 之前
比对——已固化进 `verify_ggml_patch_stack.sh` 的流程。

## 7. 复现

```bash
cd cpp_ggml
cmake --build build-vulkan -j8          # 新 shader 由 file(GLOB) 拾取
for b in build-cpu build-cuda build-dump; do cmake --build $b --target vggt-cli -j6; done
strings build-vulkan/lib/libggml-vulkan.so | grep -c refiner_bins_   # 2 (binary identity, pitfall #7)
bash scripts/verify_ggml_patch_stack.sh                                 # RESULT: PASS

# shadow probe (real data)
MAPGGML_VKBINS_DEBUG=1 build-vulkan/bin/vggt-cli --model models/gguf/pi4-f16.gguf \
    --bin /tmp/frames512.bin --H 512 --W 512 --S 2 --tracking --out-prefix /tmp/s1_probe/on 2>&1 | grep VKBINS
# adversarial probe
g++ -O2 -std=c++17 -I third_party/ggml/include tests/refiner_bins_vk_probe.cpp \
    -o /tmp/refiner_bins_vk_probe -L build-vulkan/lib -lggml -lggml-base -lggml-vulkan \
    -Wl,-rpath,$PWD/build-vulkan/lib && /tmp/refiner_bins_vk_probe
# gate (30/30 + fleet Vulkan 18/18)
bash scripts/e2e_gate_matrix.sh pi4 "f16 f32 q8_0"
MAPGGML_F16ACT=1 bash scripts/e2e_gate_matrix.sh pi4 "f16 f32 q8_0"
bash /tmp/gate_pi4_teaser.sh pi4 "f16 f32 q8_0"          # teaser frames + ref=/tmp/mapggml/ref/pi4
MAPGGML_F16ACT=1 bash /tmp/gate_pi4_teaser.sh pi4 "f16 f32 q8_0"
# fleet Vulkan 18/18: MUST pass the quants explicitly — the script default
# "f16 f32 q8_0 q6_K" silently drops the pi3/vggt q5_K cells (16/16, §5.5)
bash /tmp/gate_fleet_vk.sh "vggt_omega pi3 pi3x mapanything vggt dust3r" "f16 q8_0 q6_K q5_K"   # = e2e_gate_matrix.sh, BUILDS=(build-vulkan)
#   (本次实际执行：默认档位 16/16 + 补跑 "pi3 vggt" "q5_K" 2/2)
```

## 8. 下一步

- **S2 pool_level 单级原型（level 1）**：first-touch 编号 + 单一共享
  `pool_cnt`，与 host 逐 slot cmp（29k/90k 判据）。排序替代方案
  （t 升序 atomicCAS）**必须先微基准**（pitfall #23）。
- S3 四级链 + n_alive readback（`zdom` 在此转到 device）→ S4 fill
  kernels（7/7 md5 判据，pitfall #22 的 `zdom[0]` 教训）→ S5 集成 +
  gate + same-load A/B（收益在此才兑现，预计 geometry P50 → ~240 ms）。
- S5 集成时 `vk_bins_shadow` / `b_*` probe 张量转为 "对照模式" 保留
  或删除，二选一；在那之前保持现状（unset env == 生产）。
