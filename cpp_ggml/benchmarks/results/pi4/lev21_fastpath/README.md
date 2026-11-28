# lev21 / lev22 / lev23：pi4 “再快一点”的 lever（输出逐位恒等）

> 用户点名的三个 lever：graph D 直接写输出布局、CUDA 主图、Vulkan host_idx 残余。
> 三者**全部输出逐位恒等**（teaser 512×512 S=2，CUDA/Vulkan × f16/f32/q8_0 六个
> md5 + CUDA `--tracking` 13 个输出文件，对照改动前二进制与同二进制控制臂）。
> 改动：`src/vggt_graph.cpp`（lev21 epilogue、lev22a staged F16）+ 两个 ggml patch
> （0021 Vulkan refiner 同步点合一、0022 CUDA mul_mat F16 直写 dst；这两个旧 id 现已
> 并入 `0002` / `0001`，映射表见 `third_party/ggml-patches/README.md`）。
> 同二进制控制臂：`MAPGGML_NO_EPILOG=1`、`MAPGGML_NO_F16W=1`、`MAPGGML_NO_MM16=1`、
> `MAPGGML_NO_AUGCPY=1`（lev23）。
> 本机有持续桌面负载（Xorg/gnome-shell/chrome/Qoder），所有延迟都是同负载交错 A/B。
> 后续：lev24（池化融合核 + tc bias，patch 0003）见 `../lev24_pool_fuse/README.md`。

## 1. 做了什么

| lever | 内容 | 收益（同负载交错 A/B 中位数） | 位置 |
|---|---|---|---|
| lev21 | graph D 的收尾数学并入 graph B 尾部（最后一帧迭代），直接按 `local_points` / `conf` 的最终布局写出 | Vulkan glue 5.77→1.48 ms/帧；CUDA 2.18→0.94 | `epi()`，`build_graph_b` 尾部 |
| 0021 | Vulkan refiner：bins 前后两个同步点合一（12 次运行逐位相同） | host_idx 3.98→2.04 ms，e2e −0.6 | 旧 `0021-*`，现 `0002-ggml-pi4-refiner-and-submconv.patch` |
| lev22a | 岛内权重加载时一次 staged F16，省掉每帧 ~370 个权重 cast 核。**仅 CUDA**（Vulkan 已关，见 §3） | CUDA stage1 −2.9 ms | `stage_f16` / `finalize_f16_weights` |
| lev22b | cuBLAS 直接写 F16 dst，省掉 F16 temp→F32→F16 双转换（patch 0022） | CUDA stage1 −9.9、stage2 −4.0 | `mul_mat_f16` / `lin16` / `conv_2d_p16` |
| lev23 | refiner 的哨兵补齐源：`cast`+`ggml_concat` 改成一次 `cpy` 直写持久 `{C, cap+1}` 缓冲（仅 CUDA，§3） | CUDA stage3 −2.7（−4.1%），e2e −2.8（−1.9%） | `aug_cpy` / `aug16` / `build_graph_b` 的 `pad` |

**lev21 epilogue。** graph D（每帧 3 次迭代之后：`{4,N0} = [rx·d·s, ry·d·s, d·s,
sigmoid(conf)]` 一次读回 + host 散写）整体消失：同样的数学挂在 graph B 的尾部，
只在最后一次迭代之后执行（用 `get_rows` 选最后一帧的迭代），输出直接就是 CLI 要
写的连续缓冲。`graph_d` / `dgalloc` 保留给 `MAPGGML_NO_EPILOG=1` 控制臂。

**lev22a staged F16。** 岛内（`--f16-act` 的 encoder/decoder island）每个权重在
图里都是一个 `cast(F32→F16)` 节点，每帧重算（nsys：~370 个 cpy 核，~6 ms）。现在
`w16()` 首次碰到一个 **只被岛 helper 消费** 的 F32 权重（`enc.blocks.*`、`enc.norm.*`、
`gdec.frame_block.*`、`gdec.global_block.*`、`gdec.readout.*`）时把张量本身 retype 成
F16，直接返回——零节点。所有静态图建完后 `finalize_f16_weights()`：
(1) 给每个权重做 shadow（staged 的按 F32 指向旧字节）；(2) 清空 wbuf 重新分配（按
最终类型）；(3) **一张** cast 图（`ggml_cast`，highway 权重先 `ggml_scale(1/4)`）——
和被删掉的图内 cast 节点是同一个算子，所以逐位相同；(4) 其余权重搬到新位置；
(5) 重绑所有图里的 view 节点（gallocr 只在 `buffer==NULL` 时初始化 view，见 §5）。
副作用：f16 tier 的权重缓冲 2.00 GB → 1.47 GB。`weights_final=true` 之后的 w16
调用（graph B 每次重建）仍走图内 cast。

**lev22b（patch 0022）。** `ggml_mul_mat` 永远返回 F32（ggml.c 写死），cuBLAS impl
因此对 F16 compute 总是写 F16 temp 再 `to_fp32_cuda`，`lin16` 再 cast 回 F16。patch
让 cuBLAS 在 `dst->type == compute_type` 时直接写 dst；构建器侧 `mul_mat_f16()` 在
分配前把结果 retype F16（gallocr 按分配时的类型取尺寸）。仅 CUDA；Vulkan/CPU 保持
cast。非 F32 dst 且 compute 类型不同则 `GGML_ABORT`。

## 2. 数值（逐位恒等）

`md5run.sh <tag> <backend> <tier>`（`EXTRA` 环境变量为额外 CLI 参数）对 7 个输出文件
取 md5 再 md5。基线 = 改动前的二进制（`md5_baseline_default.txt` /
`md5_baseline_vk_f16act.txt`）。

| 路径 | f16 | f32 | q8_0 |
|---|---|---|---|
| CUDA 默认 | 8a70c739 ✓ | 1cb25e79 ✓ | 80c35dbd ✓ |
| CUDA 默认（lev23 之后，新臂 = `MAPGGML_NO_AUGCPY=1` 控制臂，`md5_lev23.txt`） | 8a70c739 ✓ | 1cb25e79 ✓ | 80c35dbd ✓ |
| Vulkan 默认 | 88c1fae7 ✓ | 459551e9 ✓ | 30b2b480 ✓ |
| Vulkan `--f16-act` | 7e5731b0 ✓ | d47d7135 ✓ | 33055e3f ✓ |

CUDA `--tracking`（f16）：13 个输出文件（pose/pose_raw/scale/depth/local_points/conf/
points/tracks/visibility/track_conf/tracks_3d/dynamic_mask/motion）新 vs 控制臂
（`MAPGGML_NO_F16W=1 MAPGGML_NO_MM16=1`）e13127e3 相同。CPU 无岛、两个 lever 都不
启用（两臂 1a97a93f 相同）。CUDA 上两个 lever 都作用于默认路径（enc16/dec16/ph16
岛），不只 `--f16-act`。**Vulkan 默认路径没有岛**（零 staged 权重），lev22a 在 Vulkan 上
只在 `--f16-act` tier 触发。

| gate | 结果 | 日志 |
|---|---|---|
| pi4 矩阵 f16/f32/q8_0 × CPU/CUDA/Vulkan（`--tracking`） | 9/9 PASS | `gate_lev22.log` |
| pi4 `--f16-act` tier × CUDA/Vulkan（`MAPGGML_F16ACT=1`） | 6/6 PASS | `gate_f16act_lev22.log` |
| fleet Vulkan（7 arch，`"f16 f32 q8_0 q6_K q5_K"`） | 21/21 PASS | `gate_fleet_vk_lev22.txt` |
| 关闭 Vulkan staged F16 之后重跑以上三项 | 9/9 + 6/6 + 21/21 PASS | `gate_vkoff.log` / `gate_f16act_vkoff.log` / `gate_fleet_vk_vkoff.txt` |
| patch 栈 | `verify_ggml_patch_stack.sh` PASS（当时 0001–0022；0007 是已回退的负结果，不在栈里。现栈为 0001–0003） | — |

## 3. Same-load A/B（CUDA f16，`ab_lev22.py 6` → `ab_lev22_cuda_f16.json`）

三臂交错 6 轮（偶数轮反序），每臂 `--warmup 3 --repeats 10` 取最后一次；桌面负载
（pmon：gnome-shell 5% / chrome / Qoder）。

| | ctl（NO_F16W+NO_MM16） | 2b（NO_MM16） | 2b+2b2c |
|---|---|---|---|
| inference_total | 165.56 | 163.48 (−2.1) | **150.68 (−14.9, −9.0%)** |
| stage1_backbone | 55.71 | 52.83 (−2.9, −5.2%) | **43.30 (−12.4, −22.3%)** |
| stage2_point_head | 38.97 | 39.52 | 36.61 (−2.4) |
| stage3_refiner | 64.32 | 64.59 | 64.32 |

lev21 epilogue（`/tmp/s9`，带负载当天，各 1 次）：Vulkan e2e 161.29→158.75，
glue_pts 4.74→1.48（glue_d 3.03→0、glue_d_get 1.03→1.48）；CUDA e2e 185.3→179.5，
glue 1.75+0.43+0.72 → 0.94。patch 0021（Vulkan，12 次运行）：host_idx 中位
3.975→2.040 ms，e2e 159.19→158.56。

### Vulkan 上的 lev22a：已关（11-27）

上一版在这里写的“**中性**：157.22 → 156.74（−0.3%，噪声内），加载 +87 ms”是**空测**，
作废。原因：那次 A/B 跑在 Vulkan **默认路径**上（`ab_lev22.py 6 f16 vulkan`），而
Vulkan 默认路径没有岛、staged 权重数为 0——两臂二进制走的是同一条代码，−0.3% 只是
桌面负载的噪声。81 ms 的加载开销却是真实的（`--f16-act` 才有 308 个 staged 权重）。

有效的测量在 lever 真正触发的 tier 上做（`ab_lev22_vulkan_f16act.py <关闭前的 Vulkan
二进制>` →
`ab_lev22_vulkan_f16act.json`，改动前的 Vulkan 二进制，`--f16-act`，两臂交错 6 轮；
身份：stage 臂 stderr 有 1 行 `island weights staged F16`，cast 臂 0 行）：

| | cast（NO_F16W） | staged F16 |
|---|---|---|
| inference_total | 202.31 | 201.00 (−1.31, −0.6%) |
| stage1_backbone | 57.47 | 55.67 (−1.79, −3.1%) |
| stage2_point_head | 40.66 | 41.98 (+1.32，噪声；该 stage 无 staged 权重) |
| stage3_refiner | 96.75 | 95.84 (−0.92，噪声；同上) |

每帧只省 ~1.3 ms，加载多 ~81 ms，约 62 帧才回本；用户更在意 Vulkan 的加载时间，
所以 `stage16_ok()` 现在只对 CUDA 返回 true。Vulkan 六个 md5 回到基线
（`md5_baseline_default.txt` / `md5_baseline_vk_f16act.txt`，staged 日志 0 行），CUDA
三 md5 与 `--tracking` e13127e3 不变。fleet gate 里 `q5_K` 必须显式传给脚本——默认 QUANTS
不含它，不传就是 19/19 而不是 21/21（缺 `pi3 q5_K` / `vggt q5_K`，静默 `continue`）。

nsys 主段（CUDA 主图，最长 back-to-back kernel 连续段，`mseg.py <sqlite>`）：

| | kernels | wall |
|---|---|---|
| 2b 之前 | 4179 | 57.3 ms |
| 2b 之后 | 2552 | 38.9 ms（cpy_scalar_contiguous 291 次 6.15 ms = GEMM 输出 cast） |
| 2b+2b2c 之后 | 2164 | 31.1 ms（convert_unary 200→6 次；cpy_scalar_contiguous 97 次 1.27 ms） |

剩余：k_bin_bcast 6.25 ms/1277 次、h1688gemm 6.03、flash 3.61、norm 2.44、
cpy_scalar 1.83（q/k/v permute + q→F32 / o→F16）。

### lev23：refiner 的哨兵补齐源改成 cpy（11-27，`ab_lev23.py 6 f16 cuda` → `ab_lev23_cuda_f16.json`）

按阶段计时：inference_total ~152 ms = stage1 44.1 + stage2 37.1 + **stage3 64.4（42%）**
+ 写出。stage3 里 host 索引 7.9 ms（host_idx 3.97 + idx_slots 2.01 + idx_fill 1.96），
其余 ~56 ms 是 graph B 的 GPU 计算（2 帧 × 3 次迭代）。nsys（必须
`--cuda-graph-trace=node`：默认的 graph 粒度不记录 replay 内的核）每次迭代 369 核、
busy 11.3 ms：submconv_tc v13+v11 4.2 ms（37%）、k_get_rows 1.8（16%）、cuBLAS 1.3（12%）、
k_bin_bcast+norm+unary 1.8（16%）、cpy_scalar_contiguous 1.0（9%）、**concat_cont ×31
0.68（6%）**。

lev23 拿的就是那 6%：每次卷积/池化/上采样 gather 之前都要 `cast(x→F16)` +
`ggml_concat(x16, 零行)`——concat 一个块拷一行（~180 GB/s），把整份激活再物化一遍，
只为追加哨兵索引要读的那一行。现在 `{C, cap+1}` 的补齐源是 bctx 里的持久缓冲：
建图时只清零末行（其余行每次 compute 都被 cpy 覆盖），激活直接 cpy 进它的前 cap 行
视图，一个 cpy 核取代 cast+concat；f32 源（池化/上采样）的 cpy 是 D2D memcpy。
上采样 gather 源是下一层的宽度 `{C_lt, al(lt+1)+1}`，与同层卷积/池化的缓冲不共用
（零行位置会互相覆盖）。trace 对账（`/tmp/s11/st3`，3 次运行）：graph B 372→360
节点，`concat_cont` 每次执行少 28 个核、busy 33.98→21.86 ms，D2D memcpy 多 8 个/次，
零行的微型 cast 核消失（`cpy_scalar_contiguous` −360，全是 1 µs 档）。

| | ctl（`MAPGGML_NO_AUGCPY=1`） | lev23 |
|---|---|---|
| inference_total | 149.53 | **146.69 (−2.84, −1.9%)** |
| stage3_refiner | 64.61 | **61.94 (−2.67, −4.1%)** |
| refiner_host_idx | 4.15 | 4.11 |

md5（`md5_lev23.txt`）：CUDA f16/f32/q8_0、`--f16-act`、`--tracking`、Vulkan 六个、
CPU f16 全部等于基线（口径见 §5-7）；gate 9/9 + f16act 6/6（`gate_lev23.log`、
`gate_lev23_f16act.log`）。只改 CUDA builder，Vulkan/CPU 的图未动，fleet VK 未重跑。

stage3 剩下的大头都要新 CUDA patch：submconv tc 37%（对 FlexGEMM Triton 的硬骨头）、
池化 8 路 gather+add、tc 核外的 bias add。后两项已在 **lev24** 落地（patch 0003，
池化融合核 stage3 −2.9 ~ −6.0 ms；tc bias 折入墙钟中性）——见
`../lev24_pool_fuse/README.md`。

## 4. 加载时间

finalize（仅 CUDA）：371 个权重 529 MB 16 ms。Vulkan 上关掉之前量到 308 个 454 MB
~81 ms（cast 图 + 非 staged 权重的 host 往返拷贝——Vulkan 没有 buffer `cpy_tensor`），
是这个 lever 被关掉的原因之一。
`MAPGGML_F16W_VERIFY=1` 读回逐权重校验（非 staged vs 旧字节、staged vs host 转换），
`=2` 再把 wbuf 快照一份、第一次推理后比对（权重是否被推理覆盖）。

## 5. 定位链里踩到的坑（都已写进代码注释）

1. **Vulkan 的 wbuf 是 multi-buffer**：单个 VK buffer 上限 `suballocation_block_size`
   = 1 GiB，`ggml_backend_alloc_ctx_tensors` 把 2.0 GB 拆成 2 个子 buffer 并包装。
   shadow 不能挂在外层 multi-buffer 上：Vulkan 的 `tensor_subbuffer` 直接把
   `tensor->buffer->context` 当 vk buffer 上下文解引用（SIGSEGV 在
   `ggml_vk_tensor_subbuffer`）。必须用权重**自己的子 buffer**。
2. **gallocr 会把 `data==NULL` 的叶子分进自己的池**：第一版 `stage_f16` 把 staged
   权重的 buffer/data 置空，主图 build 末尾 `ggml_gallocr_alloc_graph` 就把它分配进
   了 gallocr 池（101 MB 那个 buffer）。finalize 时 shadow 的 buffer 是池、data 是旧
   wbuf 地址，cast 读的是错位数据——Vulkan `--f16-act` 每个输出都错，而“读回校验”
   因为源和目标走同一条错误路径而显示全对（pitfall #15 的变体）。修法：只 retype，
   **保留旧 F32 的 buffer/data**（finalize 前没有任何 compute）。
3. **gallocr 不重绑已初始化的 view**：权重地址变了之后，图里所有 view 节点
   （residual_scales / register_tokens 等）还指着旧 wbuf → CUDA illegal memory
   access；跳过 (5) 直接 SIGBUS。必须 `n->buffer=nullptr; ggml_backend_view_init(n)`。
4. `ggml_fp32_to_fp16`（ggml-base）是软件位技巧，tie 舍入可能与设备的 `__float2half`
   不同——staged 字节必须由**设备 cast** 产生，不能在 host 转。
5. **空测：A/B 必须跑在 lever 真正触发的 tier 上**。Vulkan 默认路径没有岛，
   `stage16_ok()` 对它是 false，两臂走同一条代码——测出的“中性”只是噪声（§3）。
   测之前先确认 lever 触发了：行为学身份（这里是 stderr 的 `island weights staged
   F16` 行数，stage 臂 1 / cast 臂 0）比代码阅读可靠。
6. **编辑源码和构建不能并行**。同一批里发出 SearchReplace 和 cmake --build，
   build-vulkan 在源码写完前 2 s 编译了旧源码（object mtime 14:36:56 < 源码
   14:36:58），二进制是旧的而构建“成功”。构建单独一步，验收看 object mtime >
   源码 mtime（#20 的构建身份检查）。
7. **md5 依赖 warmup/repeats 口径**。`md5run.sh`（warmup 3 / repeats 10）和
   `md5all.sh`（warmup 1 / repeats 2）对同一个二进制给出不同 digest，而且新旧两臂
   同样地不同：graph B 的容量跟着迭代历史增长，容量不同 cuBLAS 会选到别的 kernel
   （f32 舍入不同）。对照基线必须用录制基线时的同一脚本，否则“两臂一致但都不等于
   基线”会被误读成回归（lev23 第一次对 md5 就撞上了）。
8. `ggml_backend_tensor_memset(t, 0, 0, SIZE_MAX)` 不是“到末尾”：它和 `tensor_set`
   一样断言 `offset + size <= ggml_nbytes`，直接 abort。要传真实长度。

## 6. 复现

```bash
cd cpp_ggml
bash scripts/verify_ggml_patch_stack.sh                 # 0001–0003
for d in build-cpu build-cuda build-vulkan build-dump; do cmake --build $d --target vggt-cli -j 16; done
for t in f16 f32 q8_0; do bash benchmarks/results/pi4/lev21_fastpath/md5run.sh new cuda $t; done
EXTRA='--f16-act' bash benchmarks/results/pi4/lev21_fastpath/md5run.sh new vulkan f16
python3 benchmarks/results/pi4/lev21_fastpath/ab_lev22.py 6 f16 cuda
# lev23（同二进制，ctl = MAPGGML_NO_AUGCPY=1）
MAPGGML_NO_AUGCPY=1 bash benchmarks/results/pi4/lev21_fastpath/md5run.sh ctl cuda f16
python3 benchmarks/results/pi4/lev21_fastpath/ab_lev23.py 6 f16 cuda
# Vulkan staged F16 已关；上一版这里的 `ab_lev22.py 6 f16 vulkan` 是空测
# （默认路径无岛），有效测量是 --f16-act tier 上的 `ab_lev22_vulkan_f16act.py <bin>`（需保留
# 改动前的 Vulkan 二进制）。
bash scripts/e2e_gate_matrix.sh pi4 "f16 f32 q8_0"
MAPGGML_F16ACT=1 bash scripts/e2e_gate_matrix.sh pi4 "f16 f32 q8_0"
bash benchmarks/results/pi4/lev15_vk_fused_submconv/gate_fleet_vk.sh "" "f16 f32 q8_0 q6_K q5_K"
```
