# lev16：Vulkan F32 attention 的 K/V 转 F16（只改 src，无 ggml patch）

> 负载条件：本 lever 的 A/B 在**安静 GPU** 下测得（`nvidia-smi pmon` 无计算进程；
> 测量期间曾发现 3 个遗留后台监控进程，已 kill，kill 前后数字一致）。

## 1. 做了什么

`Pi4Impl::attention4`：Vulkan 保持 F32 decoder（dec16 岛是 CUDA 专属），
此前 F32 路径把 F32 的 K/V 直接喂给 flash_attn_ext。现在在转置拷贝之前把
K/V `ggml_cast` 成 F16（`attn16() && k->type == GGML_TYPE_F32`），Q 仍为 F32。

## 2. Layout（iron rule #4）

- q/k/v：`{dh=64, nh=16, T, B}`，ne0 最快（行主序 head 行）；
- `ggml_permute(0,2,1,3)+cont` → `{64, T, nh, B}`（flash 的 K/V 布局）；
- cast 是逐元素操作，不改布局，只改 K/V 的尾数位宽；dst 类型 F16。

## 3. 证据链

- 微基准 `fa_bench`（T=1029 B=2）：coopmat2 flash F32 K/V 289 µs vs F16 98 µs；
  T=2058：543 vs 160。生产 perf logger 读到与之一致的 289/543。
- ON 态 perf logger（`vk_perf_logger_on.log`）：FLASH 1029 行 2×75 µs、
  35×86 µs、16×146 µs ≈ 5.3 ms，86–119 TFLOPS；MUL_MAT 行不变（cast 不触碰 GEMM）。

## 4. Same-binary A/B（`MAPGGML_NO_ATTN16=1` 为对照）

| | off | on | Δ |
|---|---|---|---|
| CLI stage1（3 轮） | 66.1 / 66.1 / 66.2 | 52.5 / 52.5 / 52.5 | −13.7 |
| bench_latency p50（交错 3 轮） | 192.5 / 193.0 / 194.8 | 179.7 / 180.9 / 179.0 | −12.8…−15.8 |

原始 JSON：`ab_bench/{off,on}_r{1,2,3}/`。

## 5. 精度

- md5：CUDA + Vulkan × geo(teaser 512) + tracking(kart 512) 共 **22 个输出文件与基线逐位一致**
  （`md5_base.txt` vs `md5_lev16_on.txt`）。本后端 F32 K/V 与 F16 K/V
  输出逐位相同，说明 coopmat2 flash 的累加精度在两种输入下走同一条路径（f16 累加），
  只有 K/V 尾数参与乘法——落在同一舍入内。
- gate：`scripts/e2e_gate_matrix.sh pi4` → **MATRIX 9/9 PASS**（`gate_matrix_pi4_lev16.log`）。
- 诚实记录：官方 pi4 在 bf16 autocast 下跑 attention，K/V 的 F16 化与官方同类，
  不是“更精确”，而是把一个明显偏慢的 F32 路径拉回到官方的数值域。

## 6. 踩坑记录

- **shell 复用导致 `export MAPGGML_NO_ATTN16=1` 泄漏**：上一会话的“ON”A/B 实际是 OFF，
  得出“GPU 省 13 ms 但 wall 不变”的假结论——控制身份错误（pitfall #20 同类）。
  修复：所有 A/B 用 `env -u VAR` / `VAR=1 cmd` 前缀形式，并用
  `env | grep -c "MAPGGML\|GGML"` 确认为 0 再测。
- **每帧 9 个 graph 全部 GPU-bound**（gdb 断点时间线：main ×1、graph A ×2、graph B ×6，
  host 入队后都在 `ggml_vk_wait_for_fence` 等待），同步读回 ~45 次/帧：所以 GPU 时间
  省下的会 1:1 反映到 wall。
- 结论性副产物：`vkdec16`（Vulkan F16 decoder 岛）实测更慢（stage1 61.9 vs 52.5），
  默认关闭，开关 `MAPGGML_VK_DEC16` 留作复现。

## 7. 剩余 gap

见 `../lev18_host_glue/README.md` §6（lev16/17/18/19 之后的同场状态）。
