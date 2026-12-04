# Module 2 答卷 — 第一个 CUDA 程序

> 硬件：NVIDIA GeForce RTX 3050 Laptop GPU（CC 8.6） ｜ 日期：2026-08-30
> 参考阅读：Guide 2.1 全章、2.6；LCPU 讲义 Part 1

## prob 2.1 — 向量加法填空（已完成，PASS）

六格答案：`__global__` ／ `blockIdx.x * blockDim.x + threadIdx.x` ／ `idx < n` ／ `cudaMemcpyHostToDevice` ／ `(n + TPB - 1) / TPB` ／ `<<<blocksPerGrid, threadsPerBlock>>>`。

- 向上取整公式 `(n + TPB - 1)/TPB`：n 恰整除时不白加块，有余数时补一块。
- 溢出安全的等价写法：`(n - 1)/TPB + 1`。

## prob 2.2 — 修饰符选择（已批改）

| 场景 | 答案 | 备注 |
|---|---|---|
| (a) kernel（CPU 启动、GPU 执行） | `__global__` | |
| (b) 仅被 kernel 调用的辅助函数 | `__device__` | |
| (c) host 和 device 都要调用 | `__host__ __device__` | ❗单写 `__host__` 只在 host 端编译，device 调不到 |
| (d) 全程不变的系数表 | `__constant__` | |
| (e) block 内共享暂存数组 | `__shared__` | |

## prob 2.3 — 显式管理 → Unified Memory（已完成，PASS）

- 改动：`cudaMallocManaged` 替换 malloc + cudaMalloc；删光 `cudaMemcpy`；kernel 启动后、CPU 读结果前补 `cudaDeviceSynchronize()`；计时窗口保持不变。
- 耗时：显式管理 98.1 ms ／ UM 63.2 ms（UM 版波动大，94.9/63.2）。**本卡上 UM 更快**——因卡而异的情形。
- **(a)** 同步的必要性：kernel 启动异步，host 需等待 kernel 写完再读结果；原版中该同步隐含在 device→host 的 `cudaMemcpy`（同步拷贝，先等前序 kernel）。
- **(b)** 机制：显式版是 3 次整块同步拷贝；UM 版无拷贝，改为 kernel 读 a/b、CPU 读 c 时的**按需逐页迁移**（首次触碰带 page fault）。快不是因为"少搬"，而是本环境（WSL2）下迁移路径比显式拷贝便宜。

## prob 2.4 — 异步时序判断题（已批改）

| 题 | 答案 | 要点 |
|---|---|---|
| (a) `<<<>>>` 返回时 kernel 一定已执行完 | **错** ✅ | kernel 启动异步，host 提交后立即返回 |
| (b) 同 stream 的 DtoH `cudaMemcpy` 等前面的 kernel 完成 | **对** ❗ | stream 是 FIFO 执行队列；同 stream 内设备侧顺序有保证，DtoH memcpy 排在 kernel 之后、先等它跑完（这就是 2.3(a) 的隐含同步） |
| (c) kernel 内非法访存在启动语句处同步报出 | **错** ✅ | 运行期错误是异步的，只在后续同步点（`cudaDeviceSynchronize`/`cudaGetLastError`）暴露 |

## prob 2.5 — 找 bug（已完成，PASS）

- Bug：`threads = 2048` 超过 max threads/block = 1024，启动配置非法（`cudaErrorInvalidConfiguration`）。
- 修复：`threads = 1024`，补 `CUDA_CHECK_KERNEL()`。
- 为什么原版一声不吭：kernel 启动异步，配置非法不会在启动语句处报错；不检查（`cudaGetLastError`）错误被吞掉 → kernel 没跑 → `h_c` 保持 0 → FAIL。相关上限：prob 0.2 的 max threads/block = 1024。

## prob 2.6 — 二维矩阵加法填空（已完成，PASS）

- 空 1/2：`row = blockIdx.y * blockDim.y + threadIdx.y`，`col = blockIdx.x * blockDim.x + threadIdx.x`（x→列、y→行）。
- 空 3：`row < M && col < N` 双向边界保护。
- 空 4：`blocks((N+tx-1)/tx, (M+ty-1)/ty)` 双向向上取整，用 `threads.x/y` 而非硬编码。
- 直觉：2816 blocks × 256 线程 ≈ 72 万线程 > 70 万元素，多出的由边界保护拦住。

## prob 2.7 — grid-stride loop（已完成，PASS）

- 改 kernel 不改 launch（64×256=16384 线程，n=16M）：每线程跨 `gridDim.x * blockDim.x`（线程总数）为步长循环处理多个元素。
- 结构：起点 `threadIdx.x + blockIdx.x*blockDim.x`，步长 `blockDim.x * gridDim.x`，边界并入循环条件。外层 `if (idx < n)` 可省（循环条件已覆盖），留作微优化无害。

## prob 2.8 — whoami 执行顺序实验（已完成）

- 现象：16 个 block 报到的顺序**每次运行都不同**（如 `0,1,6,7,…` vs `1,0,7,6,…`），且按 SM 容量成组/成对出现。
- (a) 顺序由**硬件 block 调度器**决定——分派给有空闲容量的 SM，时机取决于各 SM 状态，程序员无法控制；不是 grid 决定。
- (b) 正确性**不能依赖** block 执行顺序。这正是 **Guide 1.1 scalable programming model** 的前提：block 独立、顺序无保证，同一 kernel 才能在任意 SM 数量的 GPU 上正确运行（少 SM 串行、多 SM 并行）。"顺序不可控 = 可扩展"。

## prob 2.9 — SAXPY from scratch（已完成，judge 7/7 PASS）

- 命令行读 n；固定公式生成数据；host 端 double 累加输出 `SUM=%.0f`；n≤0 特判；自写 CHECK 宏；grid-stride kernel。
- 待补（handout 要求但 judge 不查）：cudaEvent 计时。
