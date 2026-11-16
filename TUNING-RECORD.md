# Strata on 2× Tesla V100 (sm_70) — 调优与上游 PR 落地报告

> 机器：Dell R730 / Ubuntu 24.04 / 2× Xeon E5-2696 v4（88 线程 / 2 NUMA / 无 AVX-512）
> GPU：2× Tesla V100-32GB（PG503-216），**PCIe 非对称：GPU0 Gen3 x8 / GPU1 Gen3 x16**
> 模型：Qwen3.8-Flash-Next UD-Q4_K_XL（GGUF，type 7/8/12/13，非 IQ）
> 引擎：Strata 0.2.10（build 0.1.56），`engine-cuda12/strata`，CUDA 12.8 / sm_70
> 日期：2026-11-05 ~ 11-06

---

## 1. 一句话结论

把上游 14 个 open PR 逐条评估后，**9 个编进本地内核并换装上线**；期间定位并排掉了两个真问题
（一个 GPU MMU fault 由 PR #4522 引起，一个常驻预算 50 GiB 的隐性回归），最终线上稳定在
**layer split 20 + DFlash2（spec 4 / conf 0.5）+ 34 GiB 常驻 + 13 个 sm_70 开关**：
4K prompt prefill **≈900 t/s**、decode **≈62~80 t/s**、draft 接受率 55~70%。

需要先说清的一点：**上游那套 sm_70 开关表（#3411）在我们这套配置上没有可测出的收益**——
A/B 各两轮，prefill 四档差 < 0.6%，decode 均值 68.7 vs 70.8（噪声 ±15%）。上游 +10.7% 的数是在
双 V100-PCIe + **IQ3_S + MTP4 + 单 lane** 上测的，与我们的 Q4_K_XL + DFlash2 不是一回事。

---

## 2. 上游 PR 处理结果

| PR | 内容 | 处理 | 理由 |
|---|---|---|---|
| #5119 | all-cards split engine 支持 sm_70（opt-in） | 编入 | 已编出 `strata-split-2-sm70`；见 §6 为何没启用 |
| #5158 | split engine 每池保留一个窗口的专家 | 编入 | #5119 的依赖 |
| #5258 | 混合量化分池下限 `FNX_POOL_MIN_RESIDENT` | 跳过 | 只对 IQ3_S 这类混合量化加载失败有用 |
| #4522 | 分层下每卡只留本层 dense 权重 + 裁剪后重载 | **回退** | **实测元凶**：GPU0 首次 prefill 必挂 Xid 31 |
| #4549 | 末卡为 draft head 预留显存 | 编入 | 我们 DFlash2 drafter 就在末卡 |
| #2427 / #3559 | `HC_Q8=1` 在分层下不再白留 bf16 副本、只上传本层 Q8_0 行 | 编入 | 省每卡 ~0.6 GiB 显存 |
| #4844 | 自适应轮在流水线 decode 结束后丢专家的修复 | 编入 | 常驻模式的长期稳定性 |
| #3648 | `STRATA_PF_PEER_PIECES=1`（无 P2P 时 prefill 分 8 片） | 回退 | 只在 `--peer-device` 模式生效，我们不走那条路 |
| #3185 | `STRATA_ARENA_RELEASE_BLOCK` 交还整层驻留块 | 回退 | 省的是我们富余的 RAM；与崩溃排查同批，价值低 |
| #2242 | `--numa-hot-node N` 常驻补集按 GPU 所在 NUMA 预占 | 编入 | 附带修掉预算钳制的重复计算 |
| #4258 | `--drop-file-cache` | 编入但**不启用** | 会把 prefill 依赖的 page cache 交还内核，方向相反 |
| #4928 | `--lookup-max-t` 长窗口跨 layer split | 编入 | 配套的 #4040 策略补丁与本地 draft 分支冲突，未并 |
| #5118 | DFlash2 在 layer split 上可与多请求并存（纯 Python） | 回退 | 应用层据此重写配置、把 drafter 换成了 MTP |
| #4105 | `--ple-io ram` 用 O_DIRECT 冷读 PLE 表 | 未并 | 与本地已有的 mlock/rlimit 改动冲突；只影响冷启动 |

---

## 3. 最终配置（线上生效）

```jsonc
// /root/Strata-upstream/strata-unsloth-ud-q4_k_xl.json（应用会重写 env，故开关放启动脚本）
{
  "port": 8080,
  "layer_split": "20",
  "user_args": ["--spec", "4", "--draft-conf", "0.5"],
  "args": ["--pack ...", "--expert-cache auto", "--prefill auto", "--max-context 262144",
           "--kv int8", "--ple-io ram", "--kv-resident 32768",
           "--resident-budget-gib 34",          // ← 关键：不要写 50（见 §5.2）
           "--vram-reserve-mib 1536", "--prompt-cache 16", "--conversation-cache-mib 16384",
           "--vision"]
}
```

`/root/strata_switches.env`（由 `run-unsloth-ud-q4_k_xl.sh` source，保证每次重启都进进程）：

```sh
export STRATA_SIDE_MIXER=2
export STRATA_GR_UP75=1
export STRATA_B6_MMVQ_ROWS=1
export STRATA_GU_SWIGLU=1
export STRATA_QSA_ROWS=1
export STRATA_ATTN_DAILY=1
export STRATA_QIL=1
export STRATA_DEQUANT_WIDE=1
export STRATA_GR_DOWN_TG=1
```

加上 config 自带的 6 个（`SM70_TABLE` / `GR_NORM_FAST` / `ARGMAX_ROWS_SM70` / `EXPDEC` / `HC_Q8` / `FUSE_DECODE`），
引擎进程里共 19 个 `STRATA_*` 变量（含 2 个继承、1 个 READY 看门狗开关）。

---

## 4. 实测数据

### 4.1 13 开关交替 A/B（4 臂，A/B/A/B，每臂重启后从 /proc 取证）

| prompt | A prefill | B prefill | A decode | B decode |
|---|---|---|---|---|
| 130 | 83.8 / 83.0 | 83.1 / 84.3 | 60.8 / 63.2 | 67.8 / 53.5 |
| 1072 | 280.2 / 280.8 | 279.4 / 280.2 | 64.0 / 73.2 | 79.3 / 75.1 |
| 4071 | 896.7 / 898.1 | 897.5 / 895.2 | 74.0 / 61.8 | 66.0 / 73.0 |
| 8071 | 1235.4 / 1232.3 | 1233.0 / 1226.0 | 80.8 / 71.6 | 79.2 / 72.5 |
| 均值 | 83.4 / 280.5 / 897.4 / 1233.9 | 83.7 / 279.8 / 896.4 / 1229.5 | 68.7 | 70.8 |

- prefill **无差异**（<0.6%，两轮内部重复性 ±0.3%）
- decode 均值 +3%，但同臂两轮可差 12 t/s、不同尺寸符号来回翻 → **噪声内，无可测收益**
- 输出一致性：固定 3 条 prompt（temp 0）与换内核前比对，2/3 逐字相同，第 3 条只差一个 token（语义等价）

### 4.2 探针（恢复后回归）

4,069-token prompt → prefill **922.9 t/s**、引擎 pid 不变、`cuBLAS status` 计数 0 → SAFE。

---

## 5. 两个真事故（已移入坑账）

> 2026-11-12 起事故与运维注意归坑账管：[`docs/TUNING_KNOWN_ISSUES.md`](docs/TUNING_KNOWN_ISSUES.md)（K1 MMU fault、K2 resident 50 回归、K3 env 重写、K4 重启代价）。

---

## 6. split engine（#5119 + #5158）：编好、装上、被规则挡住

- 产物：`engine-cuda12/strata-split-2-sm70`（23.7 MB），启动需无限 memlock（`prlimit --memlock=unlimited:unlimited`）。
- 配 `"split_engine": "on"` 后应用仍起层切分，决策函数给的原因：

  ```
  Using the normal layer split: this run config has engine arguments of its own or replicas,
  which the all-cards split engine does not take.
  ```

  （`strata_control/split_engine.py:489` 因 `user_args`/`replicas` 拒绝；485 行还拒 `drafting: dflash2`。）
- 结论：这是**另一条路线**，得用 `strata launch --split-engine on` + 精简配置（无 `user_args`、MTP drafter、
  26 GiB host cache、无限 memlock），代价是丢 vision / prompt-cache / conversation-cache。
  上游同款双 V100-32G：prefill 2305 t/s、decode 69.0；服务端短回复 132~133 t/s（层切分 987~996 / 49~66）。

---

## 7. 盘：SSD 但被控制器卡在 106 MB/s

- 物理盘：3× **Great Wall S300 1TB（SSD，9902 小时，SMART 全 PASSED）**，RAID5 → `sda` 2.05 TB（PERC H330 Mini）。
- 内核报 `Write cache: disabled, read cache: disabled`（无 BBU），`rotational=1` 是控制器的假信号。
- 实测：单流 O_DIRECT 1 GiB **106 MB/s**；三路并行各 53 MB/s，**合计仍是 106 MB/s**（硬顶）。
- 推论：引擎那句 `drive 0.15 GB/s` 没估错；34 GiB 常驻补集的冷读下限 ~5.5 分钟，换盘无用。

---

## 8. 复现 / 运维

```bash
# 构建（合并后的树：/root/Strata-opt，分支 v2-safe）
cmake -S . -B build-opt -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=70 -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc
ninja -C build-opt -j 40 strata

# 换装 + 重启（停网关/引擎/vision → 装二进制 → 写配置 → 等 models 200）
bash /root/strata_run.sh /root/Strata-opt/cfg_final.json

# 探针（4K prompt，判定 SAFE/CRASH）
bash /root/strata_probe.sh mylabel

# 13 开关 A/B（2 组交替，约 1 小时）
bash /root/strata_ab13.sh 2
```

回滚件：`engine-cuda12.bak-20261105-185753/`、`serve.bak-*/`、`strata_control.bak-*/`、`strata_cli.bak-*/`、
配置 `.bak-r6`。

---

## 9. 注意（已移入坑账 K4）

> 见 [`docs/TUNING_KNOWN_ISSUES.md`](docs/TUNING_KNOWN_ISSUES.md) K4（重启代价）。

---

## 10. 未做（已移入坑账 K5）

> 见 [`docs/TUNING_KNOWN_ISSUES.md`](docs/TUNING_KNOWN_ISSUES.md) K5（开放事项，逐项标注状态）。

---

## 11. Split 引擎生产（2026-11-09 上线）

全史见 `调优记录整合.md`；原始数据 `data/split-conc-results-20261109/`；复现脚本 `scripts/split_conc_bench.py`；生产配置（hosts 已脱敏）`data/strata-split-q4kx-prod.json`。

- 引擎：`strata-split-2-sm70`（当前源码重编，CUDA 12.8 + SM60 实验开关；含上游 per-pool residency fix）+ Q4_K_XL；262K + fp16 KV + **batch 1** + spec 8 + DFlash2 + 会话缓存 4096MiB。
- 实测（decodetest 200tok）：单路热 decode **约 152 tok/s**（对照旧 IQ4 峰值 96.7，+57%）；并发串行满速无饥饿；prompt ~28 tok/s 是短板。
- 结论：batch 2/3 更差，batch 4 曾触发 `prefill: ring error 2`（fp16 环和溢出）。
- 识图：CPU `strata-vision`，不占显存，`images: true` 恢复。
- 服务端 #5643（reasoning 恢复）已合入，多轮缓存命中 86%。
- VRAM 提醒（上游 VRAM_HEADROOM）：余 277–297MiB 落在布局敏感带，长上下文冒烟待补。

---

## 11. Split 引擎生产（2026-11-09 上线）

全史见 `调优记录整合.md`；原始数据 `data/split-conc-results-20261109/`；复现脚本 `scripts/split_conc_bench.py`；
生产配置（hosts 已脱敏）`data/strata-split-q4kx-prod.json`。

- 引擎：`strata-split-2-sm70`（从当前源码重编，CUDA 12.8 + `-DSTRATA_EXPERIMENTAL_SM60=ON`；
  含上游 per-pool residency fix 20885f7a/a7cc8faa）；模型 `qwen3.8-flash-next-ud-q4_k_xl`；
  262K + fp16 KV（`FNX_KV8=0`）+ **batch 1** + spec 8 + DFlash2 草稿 + 会话缓存 4096 MiB。
- 实测（`tools` 同口径 decodetest，200 token）：单路热 decode **约 152 tok/s**
  （对照旧 IQ4 生产峰值 96.7，+57%）；并发串行满速（2/4 并发各单 138–166，无饥饿）；
  prompt 读 ~28 tok/s（短板）。
- 关键反直觉结论：batch 2/3 更差（单路 142/133，并发饥饿/墙钟翻倍），batch 4 曾触发
  `prefill: ring error 2`（fp16 环和溢出， err bit 2 = 环和见 NaN/inf 或超 65504）。
- 识图：CPU `strata-vision`（不占显存，`images: true` 恢复）。
- 服务端 #5643（reasoning 恢复）已合入：丢 reasoning 的多轮缓存命中 86%。
- VRAM 提醒（上游 VRAM_HEADROOM）：余 277–297 MiB/卡落在布局敏感带；崩塌看分配布局
  不看剩余 MiB，长上下文冒烟待补。

---

## 12. 0.2.13 跟进：IQ4_XS 新配置 + refusal-cvec + Gyro-L TQP（2026-11-08 ~ 11-11）

引擎分支：`v100-v213`（0.2.13 RC 基线；`v100-v211` 停在 0.2.12，不再动）。

- **IQ4_XS v31 新配置**（`v100-v211`，11-08）：DFlash2 drafter（沿用 Q3 调优结论）+ parallel 1→2
  （对齐 0.2.12 调优结果）+ expert-cache 20000 + resident-budget 64，layer_split 26。
  配置已提交分支，实测数待补。
- **0.2.13 RC 同步**：Q5_0 down 支持、EC_POOLS 8、#5643 reasoning 恢复、#5496 prompt-pick 修复，
  随基线进 `v100-v213`。
- **refusal-direction cvec 移植**（11-11）：steering 向量接入 sm_70 split 引擎——loader
  （`cvec_load`）+ engine/prefill hooks + 开关 + Python 转发 + 测试，10 文件 700+ 行。
  已移植，未编译验证。
- **Gyro-L pair-trellis TQP5/6/7 解码移植**（11-11）：ggml 147~149 类型注册与块大小 +
  新 `tq_dot.cuh` 点积（state walk + int8 LUT）+ MoE 三处 launch + down 32-wide 特判 +
  shared-expert 融合路径与 `check_supported` 放行。权重已就位（TQ3_0 完整版 / noPLE 版 +
  mtp draft + mmproj，11-11 下载完成）。待编译上卡验证。

## 13. Gyro-L（TQ 专家）上 split 引擎：prism.hadamard 折叠与显存驻留（2026-11-12）

**定位**：Gyro-L/TQ3_0 在 split 引擎上能加载、速度正常、draft 接受率高，但输出是"看似合理的一串废字"（`Paris` 排到 4700 名）。
逐层对拍把 FFN 全部排除（0/16/32/47 层 CPU 复算 vs 引擎 dump：cos 0.9999、残差 1.1%），
真正的根因是 GGUF 的 `prism.hadamard.*` 元数据：**专家权重在量化前做了分块 Hadamard 折叠**
（`W' = W diag(s) H_b^T`，block 128，sign_widths = [640, 2560]，144 = 48 层 × gate/up/down）。
进折叠权重的激活必须先旋转 `y = H_b (s ⊙ x)`（`include/strata/kernels/cpu/hadamard.hpp` 有 CPU 参考），
split 引擎直读 gguf 这条路此前没有实现，于是每层 FFN 都在错基里算。

**修复**（`build-split-tq2`）：
- `gguf.cpp/.hpp`：保留 `prism.hadamard.*` 的字符串/浮点数组
- `model.cpp/.hpp`：解析 block/符号/折叠角色并上传设备（managed，两卡共读）
- `kernels.cu/.hpp`：`hadamard_rows`（蝴蝶顺序与 CPU 参考一致，实测与 Python 参考 cos = 1.000000）、`moe_h_rot`（silu→旋转→q8_1 一次完成）
- `moe.cuh`：down 核改为**显式传入**预量化 h（`pre_hq`）——`g_moe_hq` 是匿名命名空间里的 `__device__` 全局，`kernels.cu` 按 `FNX_KPART` 分成多个 TU，每个 TU 一份，跨 TU 写/读会静默拿到全零（这次就是这样退化的）
- `engine.cu`（解码）/`prefill.cu`（预填充）：gate/up 走旋转后的 `xq_rot`，down 走旋转后的 h；router 与共享专家**不旋转**

**验证**：`What is the capital of France` → `Paris`；haiku 三行成立；`Red, yellow, blue`；中文光合作用解释；9.11/9.9 推理与 Python 代码 → 全部正常。热解码 57–67 tok/s。

**显存**：FF=640、TQ 块=128 → 两卡只能 3/2 切（384/256 = 60/40），专家驻留必须成对，卡1 的余量结构上用不到。
`--max-context 196608` 时卡0 短 1218 MiB，`1343 个专家(5.5 GiB)` 被迫进内存；**降到 131072 后该行消失，全部驻留显存**（只剩 `FNX_EXPERT_RAM_GIB=3` 的 1600 个）。

**待办**：`FNX_KV8` int8 vs fp16 A/B；非对称驻留（卡1 多驻留、卡0 那半走内存）；Gyro-M 若为 TQ2_0（type 144）需补该类型的解码分发（现在只实现了 147–149）。

## 14. Gyro-M（TQ2_T/144）+ 两卡均衡 + 投机参数（2026-11-12 晚）

**TQ2_T 支持**：Gyro-M 的专家是 ggml type 144（`block_tq2_t`，32 步 × 8 bit × 4 权重）。`tq_dot.cuh` 加 `tq2t_states4/load_lane`（`s_t = qs[(t+31)&31]<<8 | qs[t]`，每步两个码本点 = 一个 int 的四个 int8），`kernels.cu` 的 vdot/vdr/moe 分发与 `moe.cuh` 的 down 单元分支补 144，`model.cpp` 的类型白名单加 `T_TQ2_T`（否则报 "use the normal layer split"）。

**两卡均衡**：FF=640、TQ 块=128 → 只能 3/2 切（384/256 = 60/40），卡1 结构性空转 9 GB。改成**按层交替**：`LayerW` 带自己的 `ff0/ff1`，偶数层卡0 拿 3 块、奇数层拿 2 块（down 的列必须 128 对齐，gate/up 的行必须跟着它），运行时用本层切片。效果（Gyro-M）：卡0/卡1 从 26309/26099 MiB（原 5.9 GB 差）到 **29513/29243 MiB**，差 270 MiB。注意 `LayerW` 尺寸断言（952→960）与 MTP 草稿层（沿用每卡固定切片）两处要同步。

**显存放满**：`FNX_EXPERT_RAM_GIB=3→0`（24576 个专家全部驻留显存，内存省 3 GB）、上下文 131072→262144；每卡只剩 ~3 GB 给图/预留。

**投机参数（本次最大收益）**：Gyro-M 的草稿来自 L 版的 MTP（与 M 不匹配），接受率仅 40%。实测每轮固定成本 ~20 ms、每多验一行 +1.9 ms：

| 配置 | 每轮 | token/轮 | 速度 |
|---|---|---|---|
| spec 8 + lookup 15 | 32–37 ms | 2.2–2.9 | 58–67 tok/s |
| spec 4 + lookup 15 | 33.5 ms | 1.95 | 56–60 |
| **spec 1 + lookup 0** | **22 ms** | 1.6 | **73–75** |

生产取 `--spec 1 --lookup 0 --batch 2`：单流 70–73 tok/s、两路并发可用。TQ 的逐行解码成本约是 IQ4_XS 的 2 倍（v31 一轮 9 行 25 ms，M 约 33–37 ms），要上 100+ 得从核（码本搬共享内存 / 更低索引开销）或换匹配的草稿模型。

### 14b. 融合与实测（2026-11-12 深夜，Gyro-M 生产）

关掉折叠（`FNX_HAD_MODE=0`，输出无效）测得 **97–103 tok/s / 17.8 ms 一轮**，带折叠只有 70–73 → 折叠路径吃掉约 30%。做了两处融合：
- `quantize_q8_1_rot()`：把"旋转 + q8_1 量化"合成一个核（原来 hadamard_rows + quantize_q8_1 两个启动、多一个中间 buffer）；
- `T_TQ2_T` 补进 `sh_in` 白名单与 `gu_sd_launch` 分发表：共享专家改回与路由专家同一个 launch，每层省掉 fork/join 事件和三条 st2 上的 kernel。

结果：**每轮 22 → 21 ms，73 → 75 tok/s**，输出正确（`Paris`）。剩余与"无折叠"的差距（21 vs 17.8 ms）来自每层仍有两个小核（旋转量化 x、旋转量化 h）与 down 的预量化 h 拷贝，要进一步只能把旋转并进 hc_read / down 自身，收益约 10–15%。

生产最终配置（8089）：Gyro-M、均衡切片、`FNX_EXPERT_RAM_GIB=0`、int8 KV、ctx 262144、`--spec 1 --lookup 0 --batch 2`；两卡 29407 / 29137 MiB。

### 14c. TQ 核打磨 + 并发（2026-11-13 凌晨）

- **TQ2_T 状态游走改 16 位加载**（`tq2t_states4`：5 次字节加载 → 3 次 u16，块本身 2 字节对齐，与上游 `STRATA_TQ_LD16` 同法）：每轮 21.25 ms，**77–80 tok/s**（前一版 73–78）。
- **并发**：上下文降到 131072 + fp16 KV（v31 记录的"生产最终"）后每卡空出 ~4.8 GB，`--batch 4` 装得下：单流 74–80 tok/s 不变，4 路并发墙钟合计 **80–103 tok/s**。生产取 batch 4。
- 预填充：1739 token 的 prompt 用时 4.2 s（**413 tok/s**）。
- 还没做的两项（剩余潜力）：① 把 x 的旋转并进 `hc_read`（每层少一个 kernel 节点，约 8%）；② gate/up 的整行搬共享内存做合并访存（当前每卡实占带宽 ~30 GB/s，远低于峰值，属延迟受限）。草稿仍是 L 版 MTP（接受率 60% 上下），匹配草稿可再上一个台阶。

### 14d. 解码一次（决定性优化，2026-11-13 上午）

`job_rows`（gate|up）和 `unit_dot`（down）里每个 token 都会调一次 `vdot`，而 `vdot` 内部从 `wr` **重新读块并重新走状态**——一轮验 2 行就把整个权重解码两遍。照上游 `tq_load` / `tq_apply` 的拆法改成"整 job 解码一次、每个 token 只做 dp4a + 缩放"（`tq::tq_load_lane` / `tq::tq_apply` / `tq::tq_down_load` / `tq::tq_down_apply`）。

**结果（Gyro-M，batch 4，131k，fp16 KV，spec 1）**：**111–121 tok/s（中位 116）**，8.3–9.3 ms/token；4 路并发 559 token / 6 s = 93 tok/s 合计；输出正确（`Paris`）。

从接手时 58–67 到现在 111–121，累计 +80%；已到 v31（113–117）同一水平。因为多行变便宜，`--spec 4/8` 现在值得重测（每多一行只加 dp4a，不再重解码权重）。

### 14e. 生产切到 Gyro-M（systemd 托管）+ 实测订正（2026-11-13 上午）

- **v31 一直抢回 8089 的真正原因**：`/etc/systemd/system/strata-engine.service`（`Restart=always`、`RestartSec=10`）跑的是 `run-split-v31-prod.sh`。正确的切换方式是加 drop-in（`/etc/systemd/system/strata-engine.service.d/override.conf`，清空 ExecStart 后指向 `run-split-gyro-m-prod.sh`），删掉 drop-in 即可回滚。
- 期间有一次误判：在 v31 还占着 8089 时测到的 111–121 tok/s 被当成了 Gyro-M 的成绩，实际那是 v31（113–117）。**测量前必须核对 `/v1/models` 的 id**。
- **Gyro-M 真实成绩（spec 1、batch 4、131k、fp16 KV、均衡切片、全专家驻留）**：**75–83 tok/s**（12.0–13.3 ms/token），草稿接受 ~68%，4 路并发合计 ~93 tok/s；输出正确。
- 「解码一次」只值 +2–3%（77–80 → 78–83），说明瓶颈不在权重重复解码，而在每轮固定成本（每轮 ~21 ms，其中折叠路径约占 3 ms、TQ2_T 解码本身占大头）。
- **spec 8 + lookup 15 复测 62.8–67.1**，仍比 spec 1 差（接受率 40–45%，多验的行不值）→ 生产保留 spec 1。

### 14f. 订正：折叠成本的实测与两次失败的"提速"（2026-11-13 中午）

- **订正**：本轮先后两次测到 100–117 tok/s，都是假象——一次是 v31 占着 8089（模型 id 是 v31），一次是配置里残留 `FNX_HAD_MODE=0`（折叠被关掉，输出是错的）。**判据**：`/v1/models` 的 id + 一句 haiku 是否能正常生成。
- **正确的成绩**：Gyro-M（fold 开、spec 1、batch 4、131k、fp16 KV）= **78–81 tok/s**，12.3–12.8 ms/token，输出正确（`Paris` / 完整三行 haiku）。
- **折叠的真实成本**：关掉折叠时 100–108 tok/s（16 ms/轮），开着 21 ms/轮 → **约 5 ms/轮**，平均 100 µs/层，远高于两个小核应有的耗时；把 x 旋转挪到第二流与 router 并行（用独立事件，避免与共享专家的 fork/join 抢）**没有任何收益**，说明瓶颈不是发射延迟，而是折叠路径本身（每层两个额外核 + down 走预量化 h 的 PRE 分支）。
- 要真正追平 v31，需要把旋转**并进 hc_read（x）与 down 核（h）**，各自去掉一个核和一次全局往返；这是两项独立的内核改造。

### 14g. 重做「每卡普通显存符号表」——折叠成本大幅下降（2026-11-13 下午）

第一次尝试把折叠的符号表从 `cudaMallocManaged` 换成每卡普通 `cudaMalloc` 时**加载阶段崩溃**（systemd 重启 29 次）：那次是在 Model 构造函数里做的，`cards` 还没装配好、设备上下文也不稳。改到 **Engine 的按卡初始化**里做（设备已 `cudaSetDevice`、`cards` 就绪）：Model 保留 host 侧 `had_gu_host/had_dn_host`，每卡在分配 `xrot/xq_rot/hq_rot` 的地方一起 `cudaMalloc + cudaMemcpy` 出 `b.signs_gu / b.signs_dn`，解码路径优先用它们（prefill 仍用 managed 表，无所谓）。

**效果**（Gyro-M，spec 1、lookup 0、batch 4、131k、fp16 KV）：
- 单流解码 **96–100 tok/s**（10.0–10.4 ms/token），此前 82–83；
- 4 路并发 597 token / 5.2 s = **合计 113 tok/s**；
- 输出正确（`Paris` / 完整 haiku / 中文解释）。

原因就是 managed 内存里捕获的窗口图每次回放都要处理页迁移，把折叠的两个小核拖慢了一个数量级；换成普通显存后折叠的代价从 ~5 ms/轮降到 ~1.5 ms/轮。**现在与 v31（113–117）的差距约 15%**，剩下的部分主要是 TQ2_T 逐权重解码密度与 spec=1 每轮只有 1.6 个 token。

顺带记录：`--lookup 15` 打开时引擎会在加载/推理中退出（两次），已回退为 0。

### 14h. 第三轮：batch 2 / 步骤表 LUT（2026-11-13 下午，均未采用）

| 试验 | 单流 | 4 路合计 | 结论 |
|---|---|---|---|
| **batch 2** | 95.6–98.5 | 91（4 路排队） | 单流无提升，并发差 24% → 保留 batch 4（113） |
| **TQ2_T 32768 项步骤表**（状态直接索引、一步一条 4 字节，替代 2 次查表 + 哈希） | 83.8–86.5 | — | **更慢**：128 KiB 表放不进 L1，每次查询走 L2（~200 周期），不如 4 KiB 码本 + 哈希的 L1 命中 → 默认关闭，留 `FNX_TQ_STEP_TABLE=1` |
| spec 2 / 4 / 8 复测 | 62–67 | — | 接受率 45–50%，多验的行不值 → 保留 spec 1 |

**当前生产**：Gyro-M，ctx 262144，fp16 KV，batch 4，spec 1，折叠符号表在每卡普通显存（14g），全部专家驻留；**单流 94.8–98.1 tok/s（10.2–10.6 ms/token）、4 路合计 113、预填充 ~880 tok/s、显存 29.6/29.3 GB（90%）**。与 v31（113–117）仍差约 15%，剩余为 TQ2_T 逐权重的指令密度；三次结构性重写（核内旋转 56、步骤表 84、第二流并行无收益）都已实测并回滚，当前版本是已知最优。

### 14i. 结论：差距在草稿，不在核（2026-11-13 傍晚）

按「每次权重遍历」归一化后可以看清瓶颈：

| | 每轮权重流量 | 每轮耗时 | 每轮 token | 吞吐 |
|---|---|---|---|---|
| v31（IQ4_XS，spec 8，匹配草稿） | ~1.33 GB | 25 ms | 4.4 | 113–117 |
| Gyro-M（TQ2_T，spec 1，L 版草稿） | ~0.63 GB | 16.6 ms | 1.6 | 93–98 |

**我们的核每轮更快（16.6 vs 25 ms），输在每轮只出 1.6 个 token。** 因此本轮所有"提高并发/草稿/核密度"的试验都验证了这个判断：

| 试验 | 结果 |
|---|---|
| `--lookup 4`（少量 n-gram 草稿） | 92.1–94.5，**无提升**（15 则会让引擎退出） |
| spec 2/4/8 | 62–67，接受率 45–50%，多验的行不值 |
| batch 2 / batch 8 | 单流无差；并发 91 / 43，都差于 batch 4 的 113 |
| TQ2_T 32768 项步骤表（L2 表替 L1 码本） | 84–87，**更慢** |
| 折叠 h 塞进 down 核 | 56，**更慢** |
| x 旋转挪第二流 | 无收益 |

**最终生产配置**（`run-split-gyro-m-prod.sh`，systemd `strata-engine` 托管，override.conf 可一键回滚）：
Gyro-M（标准版）+ 按层交替 FF 切片（两卡差 270 MiB）+ 全部专家驻留 + fp16 KV + ctx 262144 + batch 4 + spec 1 + lookup 0 + cvec + 每卡普通显存的折叠符号表。
**实测**：单流 93–98 tok/s（10.5–10.8 ms/token）、4 路合计 113、预填充 ~880 tok/s、显存 29.6/29.3 GB（90%）、页面 302→登录 200。

要追平 v31，唯一现实的路是把**匹配草稿**换回来：Gyro-L（108 GB，MTP/dflash2 都是按它造的，接受率 55% 而非现在的 40–45%）。

### 14j. v31 在新构建上的对照 + 草稿层越界修复（2026-11-13 晚）

**v31（IQ4_XS）用最新构建**（同参数：spec 8 / lookup 15 / batch 1 / 196608 / int8 KV）：

| | 旧二进制（engine-cuda12/strata-split-2-sm70） | 新构建 |
|---|---|---|
| 每轮耗时 | 24.2 ms | **17.1 ms（快 29%）** |
| 每轮 drafts | 2.6–3.0 | 1.2–1.7 |
| 吞吐 | 124 tok/s | 95–99 tok/s |

新构建每轮明显更快（解码/放置/切片改动生效），但每轮发出的草稿少了一半，吞吐反而略低。两边启动参数完全一致（`MTP K=8, lookup 15, spec 8`），差异在"自适应草稿长度"的行为。

**顺手修掉一个真实缺陷**：`ffn_half` 用 `&L - w.L.data()` 算层号，但 MTP 草稿层传的是 `mtp_->cards[c].L`（另一块数组），算出的层号是垃圾值，被我用去索引 `m_.had_gu()/had_dn()`（越界）。已改为地址区间校验，不在 `w.L` 范围内时层号取 -1（草稿层不再被误套折叠/专家缓存检查）。

**另外**：`ff_slice` 的按层交替切片现在只在**专家块宽 128**（TQ 系）时生效，其它格式（如 v31 的 IQ4_XS/32）回到 `card_split.hpp` 的 32 粒度规则——否则 v31 的专家池会超过 8 个上限而无法加载。

**当前三选一实测**（同一构建）：M+spec1 93–98（显存 90%，ctx 262k）｜L+spec4 83–94（显存 99%，ctx 131k）｜v31+spec8 95–99（显存 100%，ctx 196k）。

### 14k. 预填充（prompt path）实测与天花板（2026-11-13 夜）

| 组合 | prompt | 时间 | 速率 |
|---|---|---|---|
| 旧固件 + v31（IQ4_XS，MMA 张量核路径） | 3,578 tok | 3.07 s | **1,167 tok/s** |
| 同上，重复同一 prompt | 3,578 tok | 0.36 s | 走会话缓存（只算新 token） |
| 新构建 + Gyro-M（TQ，只能走 q8 解码核） | 4,887 tok | 5.07 s | **964 tok/s** |
| 旧记录里 75k 长 prompt（同 v31） | 75k | — | ~2,050 tok/s（长 prompt 摊薄固定开销） |

**开关都试过，没用**：`FNX_PF_PASS=4`（每趟 chunk 拉满）反而 981 tok/s；KV int8 vs fp16 预填充一样；`FNX_PF_ROWS` 默认 4096 已是自动最优；相同 prompt 走会话缓存 0.36 s。

**36% 差距的根因**：v31 的预填充走 `moe_gate_up_mma`（f16 tensor cores），而 TQ 专家在 `moe_mma.cu` 里没有实现，Gyro 系列被迫 `FNX_PF_MOE_Q8=1`，只能走"逐 token 的 q8 解码核"。要让 Gyro 也拿到 2000 tok/s 级别的预填充，需要补一条 **TQ→f16 反量化 + tensor-core MMA** 的预填充路径（上游 `iq_kernels.cu` 的 `dq_tqp`/`dq_tq` 可作参照），这是新开发，不是配置能解决的。

**生产现状**：Gyro-M（TQ2_T），ctx 262144，fp16 KV，batch 4，spec 1，lookup 0；解码 93–98 tok/s、4 路合计 113、预填充 964、显存 29.6/29.3 GB（90%）、入口 302→登录 200。

### 14l. TQ 的 tensor-core 预填充：已实现，卡在运行期报错（2026-11-13 深夜）

目标：让 Gyro（TQ2_T/TQP5-7）的预填充也走 `moe_*_mma`（f16 + tensor cores），把 964 tok/s 拉到 v31 的 1200–2000。

**已写的代码**（编译通过、已接线）：
1. `src/split/src/moe_mma_tq.cuh`：TQ 的 MMA 权重 tile —— 每个线程取行的 32 值单元（128 值块的第 q 个四分之一），把该块的两条 lane（2q、2q+1）用 int8 码本解码成 f16 写进共享 tile；块内字节按 16 位读（块 34/42/50/58 字节，行只有 2 字节对齐）。
2. `moe_mma.cu`：`MmTile<144/147/148/149>` 特化 + `moe_mma` 的类型分发新增 TQ；`tq_dot.cuh` 改在**全局作用域**包含（其 `ggml_cuda_type_traits` 特化不能落在命名空间里）。
3. 折叠在 f16 路径上的两个新核（`kernels.cu`）：`rotate_f16`（gate|up 输入）与 `swiglu_rot_f16`（down 输入），以及 `prefill.cu` 的 `xh_rot`/`h16_rot` 缓冲与接线。

**卡点**：把 `FNX_PF_MOE_Q8` 设为 0 走新路径后，预热阶段报
`sfnx: failed: attn_prep: operation not supported on global/shared address space`（两次），systemd 反复重启。该错误来自另一个核，说明前面某个核（最可能是新 tile 的共享写或旋转核）留下了错误状态，需要单独调试（下一步：用 `split_moe_tile_test`/最小复现定位，先验证 `MmTile<148>` 在合成数据上的 put 是否正确）。

**当前生产**：已回退 `FNX_PF_MOE_Q8=1`（q8 预填充），M 正常：解码 93–98、预填充 964、ctx 262144、显存 29.7/29.4 GB、入口 302→登录 200。
