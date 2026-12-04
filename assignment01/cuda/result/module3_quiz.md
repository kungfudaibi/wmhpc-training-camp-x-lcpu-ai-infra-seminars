# Module 3 答卷 — SIMT 执行

> 硬件：NVIDIA GeForce RTX 3050 Laptop GPU（CC 8.6） ｜ 日期：2026-08-30
> 参考阅读：Guide 2.3.1–2.3.2、1.2.2.2

## prob 3.1 — warp 编号计算（已批改）

设 blockDim = (8, 8, 1)：
- (a) 线性编号 = x + y·8 = 3 + 40 = **43**；43/32 = **warp 1**；43%32 = **lane 11**。
- (b) 64 线程 → **2 个 warp**（正好装满）。
- (c) blockDim = (33,1,1) → **2 个 warp**：warp 0 满载，warp 1 只有 1 个线程、31 lane 闲置。浪费点：warp 只要还有线程就占满整个调度/发射槽位，闲置 lane 被 mask 仍照付发射开销。**warp 不满 32 也按 32 计**。

## prob 3.2 — divergence 实验（已完成）

- 实测：warp 内奇偶分 3.680 ms ／ warp 对齐分 1.850 ms，**比值 1.99 ≈ 2×**——验证分歧 warp 串行跑两条路径的模型。
- 预测成立：warp 对齐版快，因为每个 warp 只走一条分支、无分歧；奇偶版每个 warp 都要 mask 掉一半 lane 先跑 if 再跑 else。
- 分支一大一小时：奇偶分 = 时间由**两分支之和**决定（每 warp 都串行跑两条路）；warp 对齐分 = 由**较重一侧**决定（不同分支的 warp 是独立 warp、并行调度，轻侧先释放）。

## prob 3.3 — __syncthreads 实验（进行中）

- 现象（注释掉 sync）：首错位置 32 / 64 / 128，均在 warp 起始边界，`got 0` = 读到未写入的 shared memory → 错误按整 warp 成块出现。
- (a) 线程 `t` 读的 `buf[255-t]` 由**线程 255-t** 写，二者必在不同 warp；跨 warp 无顺序保证 → 可能读早于写。`__syncthreads()` 保证 block 内所有写完成后再放行读。
- (b) 关键算式：线程 `t` 在 warp `w` 里 ⟹ `255-t` 在 warp `7-w` 里（穷举验证：warp 0↔7、1↔6、2↔5、3↔4）。**t 与 255-t 同 warp ⟺ w = 7-w ⟺ w = 3.5，无解** → BLOCK=256（8 warp，偶数）**不存在自读 warp，没有任何位置被 lockstep 保证**。
- 实测（/tmp 探针，同一 kernel，40 次）：BLOCK=256 + 4096 blocks → 256 个位置**全部**至少错过一次（0 个被保证）；改成 2 blocks → 160 个从未错（只 warp 4/6/7 出过）。结论：handout 说的"一直对"是**概率**——写是每个 warp 第一条指令，通常全部先写完，只有个别 warp 抢跑才错；block 越少越难观察到错。
- 真正被保证的条件：**生产者与消费者同 warp**（同 warp 锁步 ⟹ 写必先于读）。这要求 warp 数为**奇数**：BLOCK=224（7 warp）时中间 warp `t=96..127` 写的和读的都是 `[96,127]`，自配对 → 实测 40 次全对，其余位置照样随机错。

## prob 3.4 — 全 grid 同步（已批改）

- 学员答案：拆成两次 kernel。✅ 方向对（栅栏落在 kernel 边界）。
- ❗表术问题：重点**不是"一次读一次写"**，而是"**需要全 grid 对齐的位置切一刀**"；两个 kernel 各自都会读也会写。中间结果必须落在 **global memory**——shared memory 的生命周期只到 block 结束，跨 kernel 传不过去。
- 三层同步能力：warp 内无同步（本身就是一条执行流）/ block 内 `__syncthreads()` / **grid 无指令**。
- 为什么不给 grid 栅栏：4096 block / 20 SM，绝大多数 block 还在排队；栅栏会让先完成的 block 等一个没上岗的 block → 死锁。"block 顺序不可控 = 可扩展"的另一面。
- 另一条路（未提到，补）：**cooperative groups `grid.sync()`**（Guide 2.3.6）——运行时真正的 grid 栅栏，但必须用 `cudaLaunchCooperativeKernel` 启动且 **grid 必须能整体同时驻留**（先算 occupancy 上限）。代价：牺牲可扩展性。

## prob 3.5 — block 内归约 from-scratch（已完成，PASS）

两版实现均正确：`s = 1,2,…,128` + `tid % (2*s) == 0`；`s = 128,…,1` + `tid < s`；循环上下界用 `blockDim.x`（运行期值，防止编译器展开/把 `%` 优化成位运算）。

**实测**：interleaved 0.1206 ms ／ contiguous 0.0764 ms ／ **比值 1.58×**（阈值 1.5×；A100 参考 2.22×、V100 2.33×）。

**差距来源（warp 发射次数）**：两版加法次数完全相同（255 次/block），差别在活跃线程的分布：

| | 加法指令的 warp 发射次数/block | 有效 lane | 白占 lane 槽 |
|---|---|---|---|
| contiguous | **12** | 255 | 129 |
| interleaved | **47** | 255 | 1249 |

- interleaved 活跃线程按 `tid % (2s)` 撒开，**每轮 8 个 warp 全在场**（s=1..16 各 8 次发射），累计 47 次；contiguous 活跃线程挤在低编号，逐轮收缩为 warp 0–3 → 0–1 → 只有 warp 0，累计 12 次。
- 机制：**发射是按 cycle 串行的稀缺资源**（每 SM 4 个 sub-partition，各每 cycle 最多发 1 条 warp 指令）。一条只有 4/32 活跃 lane 的加法照样占满一个 issue slot，同调度器下别的 warp 只能等下一拍。
- ⚠️ 注意措辞：warp 之间**不是排队串行**，等的是"发射机会"而非"等它算完"；也**不是** warp 提前退出——循环里有 `__syncthreads()`，所有 warp 每轮都必须到栅栏，省下的是发射次数。
- 为何只有 1.58× 而非 4×：本卡 20 SM × 6 block/SM ≈ 120 个 block 并发，空出的发射槽能被其他 block 的 warp 填上，差距被**并发度稀释**。

### prob 3.5 选做 — shuffle 版（已完成）

- 结构：装载 → 一次 `__syncthreads()` → **warp 0 独自**把 256 压到 32（`s = 32..224`，`buf[tid] += buf[tid + s]`）→ warp 0 内用 `__shfl_down_sync` 按 offset 16→8→4→2→1 累加到寄存器 → lane 0 写 `out[b]`。
- 实测：**shuffle 0.0511 ms** ／ contiguous 0.0766 ms = **1.50×**；三版排序 interleaved 0.1207 > contiguous 0.0766 > shuffle 0.0511 ✓
- 踩过的坑：`int value` 把浮点截断；`__shfl_down_sync` 的返回值必须接住并**累加**（它不改 `buf`）；delta 要 16→1 递减而非固定 1；收尾循环若全 block 都跑会互相踩，必须 `if (tid < 32)`。
- **为什么删掉循环里的 `__syncthreads()` 是对的**：第一段读写全在 warp 0 内（无跨 warp 依赖），且每次读的 `buf[tid+s]`（下标 ≥32）都是装载阶段的**原值**、不依赖上一轮结果（无跨轮依赖）。**同步的必要性来自跨 warp 的读写依赖——依赖消失，栅栏就没有存在意义**。
- WARN 是误报：`report_speedup(label, base, opt, ...)` 的 ratio = base/opt，把快的 shuffle 放在 base 位算出 0.67 < 1.5 才触发；应写成 `report_speedup("contiguous / shuffle", ms_c, ms_s, ...)`。

## Module 3 小结

SIMT 的三个"漏口"：**warp 才是调度单位**（3.2 分歧、3.5 发射次数）、**block 内需显式同步**（3.3 的 race、3.4 的 kernel 边界）、**block 间无同步机制**（3.4）。性能推理必须回到 warp 层。
