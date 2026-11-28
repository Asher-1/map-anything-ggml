# lev17：pi4 专用精简 rope（去冗余拷贝，节点数 −32%，逐位恒等）

## 1. 做了什么

基类 `Impl::rope_apply` 每次 28 个提交节点：对 x/c/s 的半区视图各做一次 `cont`（12 次
拷贝）、末尾 3 次 concat 再 1 次全量 `cont`。pi4 新增 `rope_half` / `rope_lean`
（`Pi4Impl` 成员，`lean_rope()` 默认 ON，`MAPGGML_NO_LEANROPE=1` 为对照）：

- 半区用**带步长的视图**直接参与 `mul/sub/add`（不拷贝）；
- `concat` 的输出本身就是连续的，去掉末尾 `cont`；
- 每次 7 个节点（4 mul + sub + add + concat），算术与算子顺序不变。

基类 `rope_apply` 未改（vggt/pi3 等其它 builder 的 `attention()` 仍在用，AGENTS §1
向后兼容）；pi4 的 encoder periodic rope（`rope_lean`）与 decoder grid rope
（`rope_grid` 的 lean 分支，两次 `rope_half`）都走新路径。

## 2. Layout（iron rule #4）

- `x2d {dh, R}`，R = nh·T·B 按内存序展开；一行 = 一个 head 行；
- `x1` = 维度 [0, dh/2)，`x2` = [dh/2, dh)，行步长 dh·4 字节（视图，不 cont）；
- 表行由构造是平铺的半区（[a|a]、[a|a|a|a]），前半 == 后半，所以 c1/s1 同时服务
  a、b 两支（旧代码本来也只用了 c1/s1）；
- 输出行 = [x1·c1 − x2·s1 | x2·c1 + x1·s1]，与旧实现逐元素同值。

## 3. 证据链

| | 改前 | 改后 |
|---|---|---|
| 主图节点数（Vulkan） | 6844 | **5888** |
| 主图节点数（CUDA） | 7743 | **6681** |
| perf logger CONT 次数 | 551 | 188 |

（`vk_perf_logger_lev17.log`；基线见 `../lev16_vk_flash_f16kv/vk_perf_logger_on.log`。）

## 4. Same-binary A/B（同负载交错，3 轮 × 10 repeats；`ab_stage.txt`）

| | off（stage1） | on（stage1） | Δ |
|---|---|---|---|
| Vulkan | 54.1 / 53.6 / 53.7 | 51.2 / 51.4 / 51.0 | **−2.6** |
| CUDA | 69.0 / 67.7 / 68.8 | 58.6 / 57.6 / 59.2 | **−10.2** |

总计：Vulkan 186.2/186.3/183.6 → 181.3/182.6/180.5；CUDA 195.4/203.5/199.5 →
187.9/185.4/194.6。测量期间有间歇性桌面负载（Xorg/gnome-shell 13–32% SM，
偶发 chrome 60%），绝对值高于安静态，**只比较同批次差值**。

## 5. 精度

- md5：22 文件与基线**逐位恒等**（`md5_lev17.txt`，含 CUDA + Vulkan × geo + tracking）。
- gate：**MATRIX 9/9 PASS**；fleet Vulkan **21/21 PASS**
  （`../lev18_host_glue/gate_matrix_pi4_lev17_19.log`、`gate_fleet_vk_lev17_19.txt`）。

## 6. 踩坑记录

- **节点数模型在 Vulkan 上高估**：3200 节点 × ~2.7 µs ≈ 8.8 ms 的预期，实测只有
  2.6 ms——Vulkan 的小 `cont` 本身便宜，主图的 launch 地板并不是均匀的“每节点单价”；
  CUDA（graph 节点开销更高）实测 −10.2，与模型同量级。排序 lever 时以
  **同后端实测**为准，不跨后端外推。
- 编辑事故两次：(1) 用 python 批量替换时同一参数列表在探针函数里也出现一次，
  断言失败文件未改——锚点必须带唯一上下文；(2) SearchReplace 的 original_text
  跨进了下一个 block（dump 块的 3 行被吞），编译报错后回读修复——替换文本
  结尾落在 block 边界时，new_text 必须把被跨过的行原样带回。

## 7. 剩余 gap

见 `../lev18_host_glue/README.md` §6。
