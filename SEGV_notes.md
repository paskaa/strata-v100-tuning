# SEGV 崩溃调查记录（2026-11-15，已复现 + root cause 初步）

## 现象（3 次确认，dmesg）
- `strata-split-2-[362363]: segfault ... error 15`（修复前版本，11:55）
- `strata-split-2-[456298]: segfault at 58ed9fecd660 ip ... error 15`（修复后，15:52，core 12.6GB）
- `strata-split-2-[483299]: segfault at 5ff374c62c00 ip ... error 15`（修复后，17:10，core 20.8GB）

## Root cause（gdb core 483299 分析）
- **SIGSEGV，主线程，rip == 崩溃地址 0x5ff374c62c00**
- **rax = 0x5ff374c62c00（== rip）**：`call/jmp rax` 执行了 rax 指向的野地址
- rip 附近全零（`add %al,(%rax)`，0x0000）→ **数据段/未初始化内存**（非真实代码）
- rbp = 0xff（无效帧指针）、rbx = rip+0x10、rdi=rsi=0x7c00db204b20（疑似 this/对象，析构后悬空）
- **结论**：调用被破坏的**函数指针**（rax）→ 跳转数据段野地址 → SEGV。典型 use-after-free / 悬空 std::function / 虚表指针破坏。
- **caller 帧未获**：core 写慢（mlock 页写回），栈区（rsp=0x7ffccd773188 高地址）在 core 后部未写到；core 20.8GB 已删（写未链接 inode 永久卡死）。

## 发生条件
- 双槽并发 decode（batch2 + 懒槽位），约 9-10 轮压测（每轮 2 并发 × 60-220 token）后偶发
- 崩溃日志最后一行：`lazy slot: released slot 1's lane (now 1)` → **懒槽位释放路径嫌疑最大**
- 与 NaN 无关（NaN 修复未触发，drafts dropped=0）

## 相关代码线索（悬空候选，按嫌疑排序）
1. `maybe_release_idle_lane`（sfnx.cpp ~610）：释放 slot 的 lane 后 `s.lane=-1`、`s.sess.reset()`，但 `s.bl`（BatchLane）的 lane 字段未重置；释放后 slot 的 bl/sess 悬空
2. `remove_lane`（engine.cu ~856）：cur_ 恢复修复过（done 1 token），但 lanes_ 指针/引用可能仍有悬空
3. `use_lane` / `BatchDecoder::window`：`lanes_[i].history` / `lanes_[i].pos` 访问
4. `save_routes` / `on_pool_short` / `e.dump`：std::function 回调（Session 无虚函数，generate/read 用 std::function emit/progress）

## 环境问题（D 状态 core 写卡死）
- SEGV 后写 core（15-20GB），进程卡 ext4 写回（`folio_wait_bit_common`，mlock 页锁），D 状态，磁盘写无进展（45s 增 0G）。
- kill -9 / GPU 重置 ×5 / drop_caches / 等待 1h+ 均无效 → **需重启系统清理**。
- 生产遇 SEGV 会：崩溃 + 写 core 卡死 + GPU 内存不释放 + 服务不可用，直到重启。

## 待办
- [x] 复现 SEGV（483299 core 20.8GB）
- [x] root cause 初步（call rax 野指针）
- [ ] 清理 D 状态进程 483299（需重启系统，破坏性，待用户确认）
- [ ] 复现 + 抓 caller 帧（gdb attach 失败因 D 状态；或 core 写完）
- [ ] 修复悬空引用（重点 bl.lane、remove_lane、use_lane）
- [ ] 重建安装包（含 NaN 修复 + SEGV 修复）

---

## 2026-11-16 复现 #4（82384）：remove_lane 字段读修复后仍崩
- **背景**：已修复 `remove_lane` 的 `h`（lanes_.back() 引用）在 pop_back 后读 block_n/arena_block 的 UB（engine.cu ~886），编译部署（md5 b30b71f0）。压测 `nan_stress2.py 30 2 60`。
- **结果**：第 6 轮（双并发）完成后崩，仍 `lazy slot: released slot 1's lane (now 1)` 为最后一行 → **remove_lane 字段读修复是红鲱鱼，未挡住真凶**。
- **core 现场（部分 core，gdb）**：
  - SIGSEGV 主线程（LWP 82384），`ip == rax == 0x58e98c7a69d0` → `call rax` 悬空函数指针
  - `rbp = 0xff`（无效帧指针，栈/帧损坏）、`r11 = 0x65a87ea7b5ab6cac`（垃圾）
  - `rdi = rsi = r13 = 0x7ce2fc204b20`（落在 libc.so.6 数据段 0x7ce2fc200000-0x206000，偏移 0x4b20）→ 非堆 this，疑似陈旧参数
  - `rbx = 0x58e98c7a69e0`（=ip+0x10）、`r12 = 0x58e98c581720`、`r15 = 0x58e98c581728`（相差 8）
- **地址映射**：二进制基址 0x58e9429dd000-0x58e947170000（~70MB）；崩溃目标 0x58e98c7a69d0 **超出二进制末尾 ~1.16GB**，且不在任何映射 → **已 munmap 的大块匿名 mmap 区**（模型权重/专家竞技场/KV 池级）里的悬空指针，被当代码执行（NX 页 → error 15）。
- **5 个线程 do_exit**、主线程 `do_coredump → elf_core_dump → pipe_write` 卡 apport 管道；apport D 状态 `ext4_da_map_blocks`，core 写 ~2.5MB/s（11.7GB/30GB+）→ 极慢。杀 apport + 引擎回收。
- **结论**：懒槽位 RELEASE 路径存在 use-after-free（悬空函数指针），与 remove_lane 字段读无关。真正的调用者（`call rax` 所在函数）需栈区，而栈在 core 后部未写到，无法从部分 core 取得。

## 处置（2026-11-16，已被下文取代）
- ~~**禁用懒槽位 RELEASE**（md5 5a0d5e36）~~ / ~~深挖需快速 core 或 ASan~~ → **已不需要**：见下。

---

## 2026-11-16 定案：调用者抓到 + 源码根因 + 修复

### core 不可用时怎么抓 caller（FaultDump）
core 30GB+ 写盘卡死机器、apport D 状态、gdb attach 失败、`backtrace()` 在信号处理器里取到的是处理器自己的栈（`FaultDump::handle → libc __restore_rt → 野地址`，信号帧无法穿越）。
→ 在 `sfnx.cpp` 匿名命名空间加 `struct FaultDump`，`main()` 最早处 `install()`：`sigaction` 处理 SIGSEGV/SIGBUS/SIGILL/SIGFPE（`SA_NODEFER|SA_RESTART`，`_exit(139)`），`setrlimit(RLIMIT_CORE, 0)` 杜绝 core 卡死机器；处理器里**手动读 `ucontext_t` 寄存器 + 从 `rsp` 起读原始栈 40 字**，落在 exe 范围的打印 `exe+0x偏移`；`install()` 用 `dl_iterate_phdr`（回调签名 `int(struct dl_phdr_info*, size_t, void*)`，返回 int、非 const）记 exe base。
`addr2line -e 二进制 -f -C 0x偏移` 解析（该二进制无行号，只有函数名）。

### 崩溃现场（PID 237240）
```
FATAL SIGSEGV fault at 0x5f20e6e935e0; base 0x5f208bc5c000+0x483b8a0
rip == rax = 0x5f20e44aa0b0   rbp = 0xff   rsi = rdi = 0x7095a5204b20
stack[0] = exe+0x103cc0  →  fnx::Session::read(...)
```
反汇编崩溃点：`103cae: mov rax,[r13+0x10]`（std::function 的 `_M_destroyer`，偏移 +0x10）→ `103cbe: call rax`（`rdi=rsi=r13`，`edx=3=_M_destroy_functor`），紧跟 `call Engine::prefill`。
→ **std::function 的 `_M_destroyer` 函数指针是垃圾 = 对象已释放**（std::function 布局：`_M_operation`@0、`_M_invoker`@0x8、`_M_destroyer`@0x10、`_M_alloc`@0x18）。

### 源码根因（sfnx.cpp BGEN，~1064 行）
```cpp
fnx::Session& s = lane_for(i);            // 绑定 Session 引用
for (;;) { ... if (make_room(...)) break; decode_step(); }   // 这里会销毁 s
s.read(r.ids, st, progress(i, r.seq), r.hints);              // 在已释放内存上跑
```
`decode_step() → finish_slot → maybe_release_idle_lane() → s.sess.reset()` 销毁了 `s` 正引用的 Session。日志顺序完全吻合（`slot 0 done` → `remove_lane: dropped lane 1` → `lazy slot: released slot 1's lane (now 1)` → `FATAL SIGSEGV`）。
- **`reading` 不能当守卫**：槽在读开始前 `free()` 为真；且 `reading>=0` 会连带阻断 `resume_paused()`（623 行守卫），使 make_room 循环腾不出页 → 死循环。
- **修复**：新增成员 `int admitting = -1;`。`maybe_release_idle_lane` 循环内 `if (i == admitting) continue;`；BGEN 两条 return 路径 + read 的三处 try/catch 里清 `admitting = -1`。GEN 路径（991）安全（其 make_room 不触发 decode_step；`sl.bl` 在 1160 用当前 `sl.lane` `start()` 重建）。

### 修复验证 → 暴露同路径第二缺陷
md5 44eb20f3（FaultDump + admitting）跑 30 轮双并发：**SEGV 未再出现**，崩溃点从第 6-7 轮后移到**第 24 轮**，但改为 CUDA
`sfnx: failed: verify_rows sync: an illegal memory access was encountered`，
且同样紧跟 `remove_lane: dropped lane 1 (33 pages)` + `lazy slot: released slot 1's lane (now 1)` + `arena: K/V pool 83 -> 147 pages`。
→ 同一条懒槽位释放/重建路径的第二个缺陷（decoder 地址的 K/V 页已回池）。`best_slot` 只遍历 `free()` 槽位，lane/sess swap 已排除。

### 最终生产配置（md5 9a1c176c6167d68ab38ef160130280b6）
**admitting 修复保留**（SEGV 的源码级修复）+ **懒槽位 RELEASE 关闭**（`maybe_release_idle_lane` 顶部 `return;`）。
理由：两种崩溃都出自 RELEASE 路径；`--batch 2` 只有 2 槽位，解码时两 lane 页本就同时驻留，释放出的 33 页无人可复用（池只从 83 涨到 147，0.16 GiB），而 churn 引发的 arena 增长要重映射 GPU 内存 → 收益可忽略、风险是崩溃。空闲页回收仍由 on_pool_short / pause_one / IDLE_PARK 承担。

### 二进制谱系
| md5 | 内容 |
|---|---|
| 5a0d5e36 | 禁用 release 版（前轮部署） |
| e43270d9 | 诊断 v1（FaultDump+backtrace，取栈失败） |
| aaa32736 | 诊断 v2（手动栈行走，成功抓现场）；也是旧 `dist/strata-v31-install.tar.gz` 包内二进制 |
| 44eb20f3 | FaultDump + admitting 修复（SEGV 已修；第 24 轮 CUDA IMA） |
| **9a1c176c** | **当前生产** = FaultDump + admitting + RELEASE off |

备份：`engine-cuda12/strata-split-2-sm70.bak-20261116-admittingfix`（44eb20f3）、`.bak-20261116-predanglingfix`（aaa32736）。

### 待办
- [x] 抓 caller 帧（FaultDump 手动栈行走）
- [x] 源码级修复 SEGV（admitting）
- [x] 30 轮双并发验证
- [x] 重建安装包（含 9a1c176c）
- [x] CUDA IMA 根因 + 修复（见下）
- [ ] `/var/lib/apport/coredump` 残留 15.6G 不完整 core（82384 的 11.86G + 124100 的 3.70G）可删（破坏性，待确认）

---

## 2026-11-16 下午：CUDA IMA 根因定案 + 修复（懒槽位 RELEASE 重开）

### 现场指纹（两次独立复现，签名完全一致）
```
sfnx: remove_lane: dropped lane 1 (33 pages)
sfnx: lazy slot: released slot 1's lane (now 1)
sfnx: slot 0 (lane 0) admitted: prompt 209 = 208 reused + 1 read; 1 slots decoding
fnx: arena: K/V pool 83 -> 147 pages (own 83, at most 3787); slots lent 147 / 147      ← 每次崩溃前都有
sfnx: slot 1 (lane 1) admitted: prompt 208 = 0 reused + 208 read in 1149 ms; 2 slots decoding
sfnx: failed: verify_rows sync: an illegal memory access was encountered
```
第 24 轮、第 29 轮各崩一次。**共性：`K/V pool 83 -> 147` 这行池增长，紧跟在 `remove_lane` 之后、IMA 之前。**

### 根因：`Engine::remove_lane` 泄漏会话 K/V 页（engine.cu ~881）
`remove_lane` 的文档注释（engine.hpp:146）写明归还"**block、LaneDev 状态和 K/V 页**"，但实现只归还了**状态块**：
```cpp
if (!h.arena_block)
    for (int p = h.block0; p < h.block0 + h.block_n; ++p) free_pages_.push_back(p);   // 状态块
lanes_.pop_back();         // ← h.pages（该 lane 的会话 K/V 页）随 LaneHost 一起销毁，永远离开 free_pages_
```
`h.pages` 是逻辑→物理页表，内核靠它寻址（`kernels.hpp:194` `pool + g.pt[r / g.rows] * page`）。这些页不进 `free_pages_` 后：
1. 池子自己的页（own 83）被一轮轮抽干；
2. `ensure_pages_of` 只能 `arena_set` 去**借专家 arena 的 slot**（`83 + ARENA_STEP(64) = 147`，engine.cu:531/717）；
3. 借还（`arena_set` 增长 / `arena_refill` 回灌专家权重）与仍在寻址这些页的活动 lane 相撞 → `verify_rows` 同步时 IMA。

### 修复
1. **`remove_lane` 归还 `h.pages`**（对齐它自己的文档），并按 `free_pages_` 的约定 `std::greater<int>()` 重排。
2. **`arena_top_in_use()`**：`arena_reclaim` / `arena_churn` 原来算"最高在用页"只看 `L.pages`，不看状态块。而状态块若是 arena 借来的（`add_lane` 的 `from_arena` 路径，`arena_block=true`，remove_lane 注释"lent for good"终身不还），give-back 会把专家权重回灌到**还活着的状态块**上。抽成共用函数，把 `block0 + block_n` 也算进 top。
3. 保留 `admitting` 守卫（SEGV 修复）与 `Engine::audit_pages()`（见下）。

### `Engine::audit_pages()`：把偶发 IMA 变成同步可识别的报错
每页在池顶以下必须**恰好一个**持有者（`free_pages_` / 某 lane 的会话页 / 某 lane 的状态块）；各卡的 `b.lanes` 条数必须与 `lanes_` 一致；每 lane 的**设备页表**必须与主机 `L.pages` 逐项相等（多则越界读、少则野下标 → 正是 IMA 的来源）。在 `remove_lane()` / `add_lane()` 后同步检查，失败即打印并 `abort()`（不被外层 `catch` 吞掉）。
本次排查中它 0 次触发——说明记账在 lane 变化瞬间是自洽的，破口在之后的 arena 借还；这也正是它作为常驻守卫的价值。

### 验证
| 场景 | 修复前 | 修复后 |
|---|---|---|
| 30 轮双并发（生产配置） | 第 24、29 轮 IMA | **0 错误，4785 tok，PID 不变** |
| 期间 `arena: K/V pool` 借还次数 | 每次崩溃前必有增长 | **0 次**（池子 own 83 页够用，不再借专家 arena） |
| 30 轮双并发 + `FNX_ARENA_CHURN=1` | — | **0 IMA / 0 审计告警**，`arena_set` 被调 **2696 次**（正常仅约 10 次）、lane 增删 31 次 |

判别点：**修好泄漏后池增长次数归零，IMA 随之消失** —— 增长是症状，泄漏是病因。

### 二进制谱系（续）
| md5 | 内容 |
|---|---|
| 44eb20f3 | FaultDump + admitting（SEGV 已修；第 24 轮 CUDA IMA） |
| 9a1c176c | + RELEASE off（前一轮的生产配置） |
| c935fc18 | 诊断版：+ `audit_pages`（RELEASE 开）；第 29 轮仍 IMA，审计器 0 次触发 |
| **f32f538f** | **当前生产** = FaultDump + admitting + `remove_lane` 归还会话页 + `arena_top_in_use()` + `audit_pages` 常驻守卫 |

备份：`engine-cuda12/strata-split-2-sm70.bak-20261116-current`（9a1c176c）、`.bak-20261116-admittingfix`（44eb20f3）。
