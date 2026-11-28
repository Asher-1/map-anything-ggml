# lev24：pi4 CUDA refiner 的池化融合核 + tc 核内 bias（输出逐位恒等）

> lev23（见 `../lev21_fastpath/README.md` §3）收尾时点名的两个 stage3 lever：
> 「池化 8 路 gather+add」和「tc 核外的 bias add」。两者都落在 ggml 侧，作为一个新 patch
> 追加到栈顶：`third_party/ggml-patches/0003-ggml-pi4-refiner-pool-and-tc-bias.patch`
> （`bash scripts/verify_ggml_patch_stack.sh` → `RESULT: PASS`）。
> **仅 CUDA**（Vulkan / CPU 的图未动，Vulkan 二进制 md5 不变）。
> 同二进制控制臂：`MAPGGML_NO_POOLFUSE=1`、`MAPGGML_NO_TCBIAS=1`。
> 本机有持续桌面负载，所有延迟都是同负载交错 A/B；臂间 4 s 间隔（见 §5）。

## 1. 做了什么

| lever | 内容 | graph B 节点 | 位置 |
|---|---|---|---|
| pool 融合核 | 每个池化层原来的 8×`get_rows`（F16→F32）+ 7×`add`（左结合）换成一个自定义核：一个线程算一个 (c, r)，按图里**同样的从左到右顺序**做 F32 累加 | 360 → 304 | `refiner_pool.cu`、`build_graph_b` 的 pool 段 |
| tc bias 折入 | submconv tensor-core 核在 epilogue 里直接加 bias，省掉核外的 `add`（仅非 split-K 的启动） | 304 → 280 | `submconv_tc.cu` 的 `submconv_tc_epilogue`、builder 的 tc 分支 |

**pool 融合核。** `ggml_custom_4d` 的 9 个源 = 补齐源 `aug` + 8 个 I32 索引表
（`GGML_MAX_SRC` = 10，`n_args < 10`，所以随后的 `mul(psum, 1/8)` 保留为独立节点）。
契约写在 `ggml-cuda.h`：dst F32 `{C, n}` 连续；`aug` F16 或 F32、`{C, cap+1}` 连续；
src[1..8] I32 连续且 `ne[0] == n`；C 是 2 的幂且 32 ≤ C ≤ 512。索引越界指向哨兵行
（全零，由 lev23 的持久缓冲保证），所以与原链逐位相同。

**tc bias 折入。** `src[3]` 为 F32 `{Co}` 或 `nullptr`。v11（Co ≤ 32）恒可折入；
v13 只有 `ksplit == 1` 时可折入（split-K 用 atomicAdd，bias 不安全）。判定只有一个来源：
`submconv_tc_ksplit(N, CI)`（从 .cu 移到 .cuh），builder 用
`ggml_cuda_submconv_tc_bias_foldable(cap, x->ne[0], Cc)` 决定走折入还是原来的
`add(reshape(bias, {Cc,1,1}))`。`--f16-act` tier 的 tc 分支本来就关着，所以这个 lever
只影响默认 tier。

## 2. 数值（逐位恒等，`md5_lev24.txt`）

口径：`../lev21_fastpath/md5run.sh`（warmup 3 / repeats 10，7 个几何输出文件）；
tracking 用 `md5track.sh`（warmup 1 / repeats 2，全部 14 个输出文件）。

| | 结果 |
|---|---|
| CUDA f16 / f32 / q8_0，四臂（new / pool / bias / ctl） | 4 × 3 个 digest 全部相同，且 == 改动前基线 `8a70c739` / `1cb25e79` / `80c35dbd` |
| CUDA `--f16-act` f16 / f32 / q8_0 | new == ctl；f16 == 基线 `9e6055f9`（该 tier 下 tc 关闭，只有 pool 生效） |
| CUDA `--tracking`（14 文件） | f16 / f32 / q8_0 / f16-act f16 四组 new == ctl（`7aceaed6` / `037fc879` / `b69f5052` / `226d40a2`） |
| Vulkan f16 / f32 / q8_0（默认 + `--f16-act`） | 六个 == 基线；二进制 md5 `cc3e15f5` 不变 |
| CPU f16 | `1a97a93f` == 基线 |

- gate：`gate_lev24.log` 9/9 PASS，`gate_lev24_f16act.log` 6/6 PASS。
- CPU 二进制 md5 变了（`3ebf07ef` → `33228468`）但输出不变：CPU 构建同样编译
  `vggt_graph.cpp`，这次改动让后面的行号移动，`GGML_ASSERT` / log 宏里内嵌的
  `__LINE__` 跟着变；非 CUDA 构建里 `POOLFUSE` / `TCBIAS` 字符串计数为 0，新代码没有编进去。
  CPU f32 / q8_0 没有改动前基线条目（builder 未改）。
- 没有重跑 fleet Vulkan gate：Vulkan / CPU 图未动、Vulkan 二进制未变。

## 3. Same-load A/B（CUDA f16，teaser 512×512 S=2）

两次独立会话，绝对值相差 2–3 ms（桌面负载不同），所以只看**同一会话内**的差。

**会话 1**（`ab_lev24.py 6 f16` → `ab24_f16.txt`，三臂，中位数）：

| | ctl | pool | new (pool + bias) |
|---|---|---|---|
| inference_total | 162.02 | **154.49 (−7.53, −4.7%)** | 156.34 (−5.68, −3.5%) |
| stage1_backbone | 45.04 | 44.99 | 44.14 |
| stage2_point_head | 38.94 | 39.31 | 39.05 |
| stage3_refiner | 68.63 | **62.67 (−5.97, −8.7%)** | 63.31 (−5.32, −7.8%) |
| refiner_host_idx | 5.95 | 6.17 | 5.88 |

**会话 2**（`ab_bias.py 8 f16` → `abb_f16.txt`，四臂，为了把 bias 单独拎出来；下面是
相对 ctl 的**逐轮成对差 ± 标准误**，比中位数更稳）：

| stage3_refiner | bias（只开 bias） | pool（只开 pool） | new |
|---|---|---|---|
| Δ vs ctl (ms) | −0.15 ± 0.79 | **−2.90 ± 0.96** | **−4.71 ± 0.98** |

结论：

- **pool 融合核是真实收益**：stage3 −2.9 ~ −6.0 ms（−4% ~ −9%），e2e −1.9 ~ −7.5 ms。
- **bias 折入在墙钟上是中性的**（−0.15 ± 0.79 ms）：它省掉每次 graph B 执行 12 个、每次
  推理 72 个 bias add 核（v11 24 + 非 split-K 的 v13 48），但 nsys 里 v11 自身变慢（§4），
  两者相抵。保留它的理由是输出恒等、节点更少、寄存器不升、无 spill；需要时可
  `MAPGGML_NO_TCBIAS=1` 关掉。

## 4. nsys 对账（`kcls.py` → `nsys_kernel_classes.txt`，整次运行 = 8 次推理 × 2 帧）

| 核类 | ctl | new | 说明 |
|---|---|---|---|
| `k_get_rows_float` | 92.7 ms / 2160 | 56.1 ms / 624 | −1536 个 = 每次推理 192 = 4 pool × 8 × 3 迭代 × 2 帧 |
| `k_bin_bcast` | 144.6 ms / 21280 | 143.6 ms / 19360 | −1920 个 = 每次推理 240（168 个 pool add + 72 个 tc bias add） |
| `submconv_tc_v11` | 55.9 ms / 192 | 66.6 ms / 192 | **+10.7 ms**，见下 |
| 总 busy | 1215.1 ms（51243 核） | 1193.3 ms（47979 核） | −1.8% |

- 采样顺序反过来（new 先跑，`*_b.sqlite`）结论不变：v11 56.20 → 68.85 ms，即和**臂**
  相关而不是和顺序相关。
- 不是寄存器压力：`ptxas_old.txt` vs `ptxas_new.txt`——v11 **58 → 54** 个寄存器，v13 三个
  实例（153 / 92 / 92）完全不变，全部 0 spill。
- 墙钟上没有体现（§3：bias 臂 stage3 −0.15 ± 0.79 ms，new 臂比 pool 臂更好）。
  graph B 的节点数变了（360 → 280），`gallocr` 的缓冲布局随之移动，单类核的自身时间
  会受布局影响（同一现象见 `../lev21_fastpath/README.md` §5-7：容量不同时 cuBLAS 会换核）。
  没有再往深追：总 busy 是降的，墙钟也是降的。

## 5. 踩到的坑

1. **新增 `.cu` 文件后必须重新 configure。** `ggml-cuda/CMakeLists.txt` 用 configure 时的
   `file(GLOB *.cu)`，已有的 build 树看不到 `refiner_pool.cu`，链接报
   `undefined reference to ggml_cuda_refiner_pool_fun`。`cmake -S . -B build-cuda`
   （和 `build-dump`）重配一次即可；新 worktree 不受影响。
2. **新 `.cu` 第一行要 include 自己的 `.cuh`。** `common.cuh`（提供 `__half`）是经
   `.cuh` 间接引入的，漏掉就是一串 `identifier "__half" is undefined`。
3. **背靠背进程的 A/B 有 stage1 carry-over 伪象。** 第一轮三臂无间隔时 ctl 的 stage1
   反而快 3–4 ms、e2e 持平；臂间加 4 s 就消失了。两个 A/B 脚本都带 `time.sleep(4)`。
4. 生成 patch：`git add -N <新文件> && git diff -- <只列本 patch 的 6 个文件>`，
   核对 `diff --git` 头正好 6 个，再跑 verify（规则见 `third_party/ggml-patches/README.md`）。

## 6. 复现

```bash
cd cpp_ggml
bash scripts/verify_ggml_patch_stack.sh                       # 0001–0003
for d in build-cpu build-cuda build-vulkan build-dump; do cmake --build $d --target vggt-cli -j 16; done
M=benchmarks/results/pi4/lev21_fastpath/md5run.sh
for t in f16 f32 q8_0; do bash $M new cuda $t; MAPGGML_NO_POOLFUSE=1 MAPGGML_NO_TCBIAS=1 bash $M ctl cuda $t; done
python3 benchmarks/results/pi4/lev24_pool_fuse/ab_lev24.py 6 f16      # 三臂 → /tmp/p5/lev24/
python3 benchmarks/results/pi4/lev24_pool_fuse/ab_bias.py 8 f16       # 四臂（bias 单独一臂）
bash scripts/e2e_gate_matrix.sh pi4 "f16 f32 q8_0"
MAPGGML_F16ACT=1 bash scripts/e2e_gate_matrix.sh pi4 "f16 f32 q8_0"
```

## 7. stage3 还剩什么

lev23 README 末尾列的三项（tc 37%、池化 gather+add、tc 核外 bias）到这里清完两项；
tc 本体（本次 trace：v13 167 + v11 56 ms / 8 次推理，按 lev23 的逐迭代 trace 占 refiner
GPU 时间 ~37%）仍是对 FlexGEMM Triton 的硬骨头，需要新的核设计，不是图层面的改动能动的。
