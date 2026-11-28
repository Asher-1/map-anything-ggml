# lev18 / lev19：pi4 host 胶水瘦身（零拷贝 + 并行化 + 读回合一 + 每视图一次上传）

> 全部是**纯拷贝 / 逐元素**改动，输出逐位恒等；只改 `src/vggt_graph.cpp`，无 ggml patch。
> 同二进制开关：`MAPGGML_NO_ZEROCOPY=1`（a）、`MAPGGML_NO_OMPGLUE=1`（b）、
> `MAPGGML_NO_XYCACHE=1`（lev19）。两开关全开 = 旧路径对照组。

## 1. 做了什么

- **(a) b_cond 设备侧转置**：graph A 多输出一个槽位主序张量
  `a_cond_t = cont(permute(reshape(a_cond, T,1,512), 2,0,1,3))` → `{512, Hp·Wp}`；
  graph B 用跨图 `ggml_view_2d` 直接读它（`ggml_backend_view_init`）。
  省掉 2 MB 读回 + host 转置 + 2 MB 上传（原 `refiner_upload_cond` 2.0 ms）。
- **(b) a_tok 零拷贝**：graph A 的 `a_geom` 通过 `ggml_backend_tensor_alloc` 别名到
  `out_geom` 显存（地址恒定，CUDA graph 可重放），graph A 内 `get_rows` 按视图取切片。
  省掉 8.4 MB 读回 + 2×4.2 MB 上传。
- **(c) host 逐元素循环 OpenMP 并行**（平面拆分 + sigmoid、exp→clamp→log、
  local_points 的 exp 累加、world_points）：逐元素独立，`static` 划分，逐位恒等。
- **(d) Vulkan chain 读回合一**：`n[0..3]` 放进一个 `{16} int` 张量，每槽 16 字节对齐，
  一次 `tensor_get` 取回 4 个计数（原 4 次同步读回）。
- **lev19 (e)**：CUDA 设备索引的 `rx/ry` **每视图只上传一次**（同视图 3 次迭代间
  只有 `ld += res` 变化），6 次迭代里 4 次从 3 MB 降到 1 MB。

## 2. Layout（iron rule #4）

- `a_cond`（graph A 的 `conv1x1_p32` 输出）原始布局 **`[ch][y][x]`（通道在外）**；
  graph B 消费的 `c2` 是 **`[t][ch]`（槽位在外）**：
  `c2[t*512 + ch] = host_cond[ch*Hp*Wp + t]`，t = y*Wp + x。两者不是别名关系，
  必须真转置（`reshape(T,1,512)` → `permute(2,0,1,3)` → `cont` → `{512, T}`，
  flat 下标 ch*T + t，与 c2 逐元素同值）。
- `out_geom {C, P, S}`（ne0 = C 最快）；视图 s 的切片是
  `view_3d(out_geom, C, P, 1, nb1, nb2, s*C*P*4)`，与原 host `tok` 切片逐字节一致。
- `n_all {16} int`：`dn[l] = host[4*l]`。**每槽必须 16 字节**：Vulkan 的
  `minStorageBufferOffsetAlignment` 要求子缓冲偏移对齐，4 字节间隔会触发
  `GGML_ASSERT(allow_misalign || misalign_bytes == 0)`。

## 3. 证据链

- glue 分解字段（`glue_*`、`refiner_*`，`glue.py` 解析）在改动前后逐项对照：
  `refiner_upload_cond` 2.0 → 0.0，`glue_main_get` 1.5 → 0.1，`glue_a_set` 0.8 → 0.0。
- md5：**22 文件与基线逐位恒等**（`md5_base.txt`；lev19 的 CUDA 复验 `md5_lev19_cuda.txt`，
  10 个共有文件一致，额外一行为 tracking 的 scale）。
- gate：**MATRIX 9/9 PASS**（lev17+18+19 一并验证）；fleet Vulkan **21/21 PASS**。

## 4. Same-load A/B

lev18（chrome GPU 进程持续 31% SM，全程一致，3 轮交错；`vk.log` / `cuda.log`）：

| 配置 | Vulkan p50 | CUDA p50 |
|---|---|---|
| ctrl（旧路径） | 191.2 / 192.2 / 191.0 | 192.6 / 192.9 / 193.8 |
| zc only | 187.4 / 187.3 / 187.2 | 188.6 / 188.8 / 189.4 |
| omp only | 187.4 / 187.3 / 187.6 | 190.3 / 190.6 / 190.8 |
| **both（默认）** | **183.1 / 183.4 / 183.6** | **186.4 / 185.2 / 184.8** |

**lev18 = Vulkan −8.1 ms、CUDA −7.0 ms**（两项可加：zc −4，omp −3…−4）。

lev19（CUDA，同二进制，3 轮 × 6 样本中位；`ab_lev19_xycache_{off,on}.txt`）：

| | off | on | Δ |
|---|---|---|---|
| `refiner_idx_slots`（中位） | 4.1 / 6.2 / 5.8 | 2.9 / 4.0 / 4.9 | **−1.2** |
| inference p50（安静瞬间样本） | 171.3–173.7 | **163.9–164.3** | — |

**负结果（已回退）**：锁页暂存上传。直接测量上传段 host 时间：可分页
`cudaMemcpyAsync` 0.33–0.65 ms / 3 MB，锁页 0.39–0.48 ms——多出的 3 MB host memcpy
吃掉了驱动暂存的节省。“可分页异步拷贝很慢”的假设被实测否定，先量后改。

## 5. 分解（512×512 S=2 geo；Vulkan 列取自轻负载瞬间样本，CUDA 列混有负载样本，仅看量级）

| 阶段 | Vulkan | CUDA | 官方 torch |
|---|---|---|---|
| stage1 backbone | 50.6 | ~55–58 | 44.7 |
| stage2 point head（graph A ×2） | 41.0 | 38.1 | 42.0 |
| stage3 refiner（graph B ×6） | 73.4 | ~62–67 | 70.6 |
| host 胶水（含 refiner 索引） | ~9–11 | ~7–9 | 5.3 |
| **总计** | **174–182** | **164.2**（6 样本 163.9–164.3） | **161.6–162.5** |

## 6. 同场状态（轻桌面负载，交错 3 轮，`same_scene/`，pmon 采样见 `pmon_load.log`）

| | r1 | r2 | r3 |
|---|---|---|---|
| 官方 torch fp32 | 172.9 | 199.7（突发负载） | 172.6 |
| Vulkan | 179.7 | 181.8 | 182.2 |
| CUDA | 179.3 | 178.4 | 189.7（突发负载） |

- **CUDA 安静态 164.2 vs torch 161.6–162.5：差 ~2 ms，已在同量级**。
- **Vulkan 安静态 174–181：仍差 ~12 ms**，构成 = 主图 +6、refiner graph +3、胶水 +4.5。
- 剩余 lever（按预期排序）：Vulkan refiner 索引三次提交（bins/pool/fill 各带 fence）
  合一；host 胶水循环进一步缩小；CUDA refiner 索引的 5 个同步点（需 patch）。

## 7. 踩坑记录

- **“a_cond 的字节就是 c2 布局”是错的**：原始是通道在外，`upload_cond` 做的是真转置。
  动手前把两侧布局写下来（#4）才发现。
- **Vulkan 子缓冲必须对齐**：4 字节间隔的 `n[l]` 触发 misalign 断言；改 16 字节槽。
- **stage 回归的误判**：lev18 首测时所有阶段（含未改的 stage1）都变慢，先怀疑 OMP
  线程自旋——用 `OMP_WAIT_POLICY=passive` / 8 线程实验否定，真相是 chrome 在测。
  结论只认**同批次**的对照。
- **`pin_up` 命名冲突**：与已有的 `PinnedHost pin_up[4]` 成员重名，编译失败后改名；
  错误是从旧二进制测的（字符串计数 = 0）——每次改完都用
  `strings bin | grep -c <新开关名>` 验证重编。
- 用户正在使用桌面（gnome-shell / chrome / Xorg / 本 IDE 的 GPU 进程），
  无法获得独占 GPU：所有 A/B 同负载交错，安静态数字单独标注。

## 8. 复现命令

```bash
# 阶段 + refiner 细分（stage2.sh：6 样本中位）
/tmp/.../stage2.sh build-vulkan/bin/vggt-cli 6
# 同二进制 A/B（不要 export！）
env MAPGGML_NO_ZEROCOPY=1 MAPGGML_NO_OMPGLUE=1 ...   # lev18 对照
env MAPGGML_NO_XYCACHE=1 ...                        # lev19 对照
env MAPGGML_NO_LEANROPE=1 ...                       # lev17 对照（见 ../lev17_lean_rope）
# md5（CUDA+Vulkan × geo+trk，22 文件）
env -u MAPGGML_NO_ATTN16 /tmp/.../md5run.sh <tag>
```
