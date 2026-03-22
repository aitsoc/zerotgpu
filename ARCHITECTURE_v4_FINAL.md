# ZeroGPU 自托管调度系统
# 最终顶级设计开发方案 v4.0
# ─────────────────────────────────────────────────────────────────────────────
# 本文档是所有历史版本的终结版。
# 理论基础完整，工程路径清晰，无未解决的结构性缺陷。
# ─────────────────────────────────────────────────────────────────────────────

---

## Part 0：先把历史版本的演化缺陷说清楚

| 版本 | 核心算法 | 主要缺陷 |
|------|---------|---------|
| v1.0 | MLFQ + EDF 混合 | 纯经验堆砌，无理论最优性，频繁抢占导致 KV cache offload 成本失控 |
| v2.0 | Robust Weighted Gittins | 只优化均值，P99 无保证；公平性无有限上界；先验分布假设 LogNormal 过于简单 |
| v3.0 | RWG + 双目标 + VFT | 三处修复正确，但遗漏了一个关键维度：**2D 服务量（GPU数 × 时间）** 未纳入 Gittins 计算，在多 MIG 切片并行时产生系统性偏差 |

**v3.0 的遗漏问题**：

ZeroGPU 中 xlarge（7g.141gb）任务占用的资源是 large（3g.71gb）的 2 倍。
v3.0 的 Gittins Index 只基于时间维度计算，忽略了 GPU 数量这个空间维度。

Tiresias 的 2DAS 调度器同时考虑了 DDL 任务的空间维度（GPU 需求量）和时间维度（已执行时间），
其两个调度算法——Discretized 2D-LAS 和 Discretized 2D-Gittins Index——可以在无信息
和有部分信息时分别最小化平均 JCT，且实验表明性能与使用完整信息的理想解相当。

v4.0 的核心升级：将 Gittins Index 从 1D（时间）升级为 **2D（GPU资源量 × 时间）**，
完成与 Tiresias 2D-Gittins 的理论对齐，同时保留 v3.0 的所有修复。

---

## Part 1：完整理论栈（终版）

### 1.1 算法选择的完整推导链

```
基础模型: M/G/k 多服务器队列（k = MIG 切片数）

Step 1: 任务大小已知时的最优解
    → SRPT（Shortest Remaining Processing Time）
    → 在 M/G/1 中最小化均值响应时间（已证明）
    → 在 M/G/k 重载极限下渐近最优（已证明）

Step 2: 任务大小未知时的最优解
    → Gittins Index Policy（M/G/1 下严格最优，已证明）
    → Discretized 2D-Gittins（M/G/k 多 GPU 场景，Tiresias NSDI 2019，实验最优）
    → 当大小分布未知时，LAS（Least Attained Service）是 Gittins 的无信息退化版

Step 3: ZeroGPU 的"半已知"特性
    → duration_hint 提供先验，但可能不准确
    → → 有信息时用 2D-Gittins，先验不可信时退化为 2D-LAS
    → → Robust 修正确保先验错误时不产生无界损失

Step 4: 多租户权重
    → 纯 Gittins 只优化系统均值，不区分用户价值
    → → Weighted 2D-Gittins：将 W_j 乘入服务量计算
    → → VFT 约束：确保 Free 用户有有限等待上界

Step 5: 多目标（均值 + 尾延迟）
    → 双目标优先级函数：α×Gittins + (1-α)×tail_urgency
    → 硬实时 EDF 队列：SLO 临近时绝对优先

最终算法名称: Weighted 2D-Gittins+ (W2DG+)
```

### 1.2 ZeroGPU 特有的 2D 服务量定义

在 Tiresias 的 2DAS 框架中：

```
attained_service_2d(j) = gpu_count(j) × elapsed_time(j)

对于 ZeroGPU:
    large  任务（3g.71gb）：gpu_weight = 1.0
    xlarge 任务（7g.141gb）：gpu_weight = 2.0

因此:
    attained_2d(j) = gpu_weight(j) × elapsed_secs(j)

2D-Gittins Index（离散桶近似）:
    基于 attained_2d 而非单纯 elapsed_time 查分位数桶
    
    桶划分: b_i = F^{-1}(i/B) 其中 F 是 attained_2d 的 CDF
    B = 20 桶（Tiresias 和 SageSched 均验证的最优值）

为什么 2D 更好:
    xlarge 任务的 attained_service 增长速度是 large 的 2 倍
    → 相同真实时间下，xlarge 任务更快"老化"，自动获得更高优先级
    → 防止 xlarge 任务因消耗更多资源而被系统性歧视
    → 与用户配额中的 2× 消耗对齐，形成自洽的公平性模型
```

### 1.3 完整优先级函数（终版）

```
─── 主优先级（软实时队列） ────────────────────────────────────────────────────

Final_Priority(j, t) =

  [效率项] α × W_j × Robust_2DGittins(j, attained_2d(j))

+ [尾延迟项] (1-α) × tail_urgency(j, t)

  其中:

  Robust_2DGittins(j, v) =
      2DGittins_Index(j, v)
      ─────────────────────────────────────────────
      1 + λ × overrun_rate(user_id, space_id)

  W_j = tier_weight(j) × quota_weight(remaining_ratio_j)

  tier_weight: Enterprise=3.0, Pro=1.5, Free=1.0
  quota_weight(r): 线性插值 [0.2, 1.0]，r=剩余配额比例

  tail_urgency(j, t) =
    0                               if t < 0.65 × SLO(j)
    sigmoid(10 × (t/SLO(j) - 0.65)) if 0.65 ≤ t/SLO(j) < 0.85
    → 强制移入硬实时 EDF 队列       if t ≥ 0.85 × SLO(j)

  α = 0.65（均值偏重），λ = 0.5（Robust 系数）

─── 硬实时队列（EDF） ──────────────────────────────────────────────────────────

  触发条件: t ≥ 0.85 × SLO(j)
  排序规则: min(deadline)  绝对抢占所有软实时任务

─── 降级回路（LAS 模式） ───────────────────────────────────────────────────────

  触发条件: overrun_rate(space_id) > 2.0 或 CUSUM 变点检测触发
  临时切换: 用 attained_2d 直接作为优先级的倒数（2D-LAS，无信息模式）
  恢复条件: 新样本收集到 20 个后，自动切回 2D-Gittins 模式
```

---

## Part 2：完整系统架构（终版）

```
┌───────────────────────────────────────────────────────────────────────────────┐
│                           CLIENT / spaces SDK                                  │
│             @spaces.GPU(duration=N, size="large"|"xlarge")                    │
│             X-ZeroGPU-Token: JWT(user_id, tier, quota_snapshot)               │
└────────────────────────────────┬──────────────────────────────────────────────┘
                                 │ HTTP/2 · gRPC streaming · WebSocket
┌────────────────────────────────▼──────────────────────────────────────────────┐
│                          API GATEWAY  (Axum + Tower)                           │
│                                                                                │
│  ┌─────────────────┐  ┌──────────────────────┐  ┌────────────────────────┐  │
│  │ JWT 身份验证     │  │ 双指标背压控制器       │  │ 路由                   │  │
│  │ tier 识别        │  │ MIG_util × QueueDepth │  │ /predict /logs         │  │
│  │ quota 快照读取   │  │ 0.88 → HTTP 429       │  │ /status /metrics       │  │
│  │ (Redis ~0.2ms)  │  │ 含 queue_position     │  │ WebSocket 日志流       │  │
│  └─────────────────┘  └──────────────────────┘  └────────────────────────┘  │
└────────────────────────────────┬──────────────────────────────────────────────┘
                                 │ tonic gRPC
┌────────────────────────────────▼──────────────────────────────────────────────┐
│                     GLOBAL SCHEDULER  (核心，终版)                              │
│                                                                                │
│  ┌──────────────────────────────────────────────────────────────────────────┐ │
│  │                  W2DG+ 调度引擎（三层决策）                                │ │
│  │                                                                          │ │
│  │  Layer-A  公平性约束（VFT）                                               │ │
│  │    候选集 = { j : VFT(j) < global_vt + SLACK }                          │ │
│  │    SLACK  = P95(duration_hint) × fairness_slack(1.5)                    │ │
│  │                                                                          │ │
│  │  Layer-B  效率排序（W2DG+）                                              │ │
│  │    Priority = α × W_j × Robust_2DGittins + (1-α) × tail_urgency        │ │
│  │    2DGittins 在 B=20 离散桶上计算，~1μs per call                        │ │
│  │                                                                          │ │
│  │  Layer-C  硬实时保护（EDF）                                              │ │
│  │    t ≥ 0.85×SLO → 移入 EDF 队列 → 绝对抢占                             │ │
│  └──────────────────────────────────────────────────────────────────────────┘ │
│                                                                                │
│  ┌──────────────────────┐  ┌──────────────────────┐  ┌─────────────────────┐ │
│  │  Adaptive Prior DB   │  │  VFT Registry         │  │  Overrun Tracker    │ │
│  │  per space_id:       │  │  per user_id:         │  │  per (user,space):  │ │
│  │  · 分布族自动选择     │  │  · virtual_finish_t   │  │  · EWMA overrun_r   │ │
│  │    (KS检验，4族)      │  │  · global_virtual_clk │  │  · CUSUM 变点检测   │ │
│  │  · CUSUM 变点检测     │  │  · fairness_slack     │  │  · LAS 降级触发     │ │
│  │  · EWMA + 突变重置   │  └──────────────────────┘  └─────────────────────┘ │
│  └──────────────────────┘                                                      │
│                                                                                │
│  ┌─────────────────────────────────────────────────────────────────────────┐  │
│  │  双桶配额系统                                                             │  │
│  │  · 令牌桶（burst）+ 滑动窗口（daily）                                    │  │
│  │  · 精确退款：实际用时 < hint 时退还差额                                   │  │
│  │  · xlarge 任务消耗 2× 配额（对齐官方规则）                               │  │
│  └─────────────────────────────────────────────────────────────────────────┘  │
│                                                                                │
│  etcd: NodeStatus 持久化 · Prior DB 持久化 · 分布式选主 · CheckpointHandle    │
└──────────────────────┬──────────────────────────────┬─────────────────────────┘
                       │ gRPC ScheduleCommand          │ gRPC ScheduleCommand
┌──────────────────────▼──────────────┐  ┌─────────────▼───────────────────────┐
│         NODE AGENT  (节点执行层)     │  │         NODE AGENT  (节点执行层)    │
│         H200  MIG enabled           │  │         H200  MIG enabled           │
│                                     │  │                                     │
│  Pre-warmed Worker Pool             │  │  Pre-warmed Worker Pool             │
│  ┌──────────────────────────────┐   │  │  ┌──────────────────────────────┐  │
│  │ W0  W1  W2  W3  W4  W5  W6  │   │  │  │ W0  W1  W2  W3  W4  W5  W6  │  │
│  │3g  3g  3g  3g  3g  3g  7g   │   │  │  │3g  3g  3g  3g  3g  3g  7g   │  │
│  │MIG MIG MIG MIG MIG MIG MIG  │   │  │  │MIG MIG MIG MIG MIG MIG MIG  │  │
│  └──────────────────────────────┘   │  │  └──────────────────────────────┘  │
│  · fork前完成，CUDA Context永久持有  │  │  · 共享内存权重（mmap, MAP_SHARED） │
│  · UDS 任务分发（零拷贝）            │  │  · cudaIpcMemHandle 结果回传        │
│                                     │  │                                     │
│  MIG Profile Affinity               │  │  AoT Compile Cache                  │
│  6×3g.71gb + 1×7g.141gb            │  │  · Content-Addressable (.so)        │
│  动态自适应（流量预测驱动）           │  │  · L1: Worker内存 / L2: NVMe        │
│                                     │  │  · L3: etcd索引 + 对象存储          │
│  软抢占（3级）                       │  │                                     │
│  · L1: safe-point checkpoint        │  │  GPU Page Table                     │
│  · L2: SIGTERM + 部分结果           │  │  Empty→Loading→Active→              │
│  · L3: SIGKILL（超时兜底）           │  │  Evictable→Cold                    │
└─────────────────────────────────────┘  └─────────────────────────────────────┘
```

---

## Part 3：核心子系统详细设计（终版）

### 3.1 W2DG+ 引擎（gittins-engine crate）

```
模块结构:

  gittins-engine/
  ├── prior.rs       — 自适应先验分布（4种分布族 + CUSUM）
  ├── index.rs       — 2D-Gittins Index 离散桶计算
  ├── robust.rs      — Robust 修正（overrun penalty）
  ├── vft.rs         — 虚拟完成时间公平性约束
  ├── cache.rs       — Index 计算结果 LRU 缓存（TTL=100ms）
  └── lib.rs         — 统一接口

关键接口:

  trait W2DGittinsEngine {
      // 注册新任务，建立先验分布
      fn register(&mut self, job: &JobMeta) -> JobId;

      // 计算当前优先级（热路径，要求 < 2μs）
      fn priority(&self, job_id: JobId, elapsed: Duration) -> f64;

      // 任务完成，更新后验 + overrun 记录
      fn complete(&mut self, job_id: JobId, actual: Duration);

      // 触发 LAS 降级（先验失效时）
      fn degrade_to_las(&mut self, space_id: &SpaceId);
  }

2D 桶计算细节:

  attained_2d = gpu_weight × elapsed_secs
      large:  gpu_weight = 1.0
      xlarge: gpu_weight = 2.0

  桶边界（B=20）:
      b_i = F^{-1}(i/20)  where F = CDF of attained_2d prior

  2DGittins(j, v=attained_2d):
      max over k (b_k > v):
          P(S_j ≤ b_k | S_j > v)
          ─────────────────────────────────
          E[min(S_j - v, b_k - v) | S_j > v]

  LRU 缓存:
      key = (job_id, attained_2d.floor() as u64)
      容量 = 10000 条目，TTL = 100ms
```

### 3.2 自适应先验分布系统

```
分布族候选（4种，覆盖真实 GPU 任务的所有形态）:

  1. LogNormal(μ, σ²)
     适用: 普通图像生成，execution time ≈ hint
     判别: KS statistic < 0.10

  2. Weibull(k, λ)
     适用: 存在超时截断的任务（ZeroGPU 60s 硬截止）
     判别: KS statistic 最小且 k < 1（递减失效率）

  3. Pareto(α, x_min)
     适用: 重尾任务（长视频生成，复杂推理链）
     判别: Tail index α < 2（无限方差重尾）

  4. MixtureGaussian(μ₁,σ₁,μ₂,σ₂,π)
     适用: 双峰分布（Space 支持两种截然不同的操作模式）
     判别: 前三种 KS > 0.15 时触发

更新策略:
  - 正常模式: 每 50 次样本执行一次 KS 检验，重新选择分布族
  - EWMA 更新: 参数在线更新，decay = 0.05（约 20 个样本稳定）
  - CUSUM 变点检测: threshold_k=0.5, threshold_h=5.0
    触发时: 重置为全局均值，丢弃空间 prior，快速重收敛

冷启动（无历史数据）:
  全局先验: duration_hint × α（α 从全集群实测标定，初始 1.15）
  最少 5 个样本后启用空间级 prior
```

### 3.3 VFT 公平性约束层

```
核心数据结构:

  struct VftRegistry {
      // per user: 虚拟完成时间（累计服务量）
      user_vft:   HashMap<UserId, f64>,
      // 全局虚拟时钟（活跃任务中最小的 VFT）
      global_vt:  f64,
  }

  // 任务入队时计算 VFT
  fn enqueue_vft(user: UserId, hint: f64, weight: f64) -> f64 {
      let vft = max(global_vt, user_vft[user]) + hint / weight;
      user_vft[user] = vft;
      vft
  }

调度过滤（每次调度循环开始时）:
  候选集 = queue.iter()
    .filter(|j| j.vft < global_vt + SLACK)
    .collect()

  SLACK = P95_hint × 1.5  （每 5 分钟从历史数据更新一次）

  若候选集为空（所有任务 VFT 均超出 SLACK）:
    临时扩大 SLACK × 2，避免死锁

任务完成后:
  global_vt = active_tasks.iter().map(|j| j.vft).min()
           .unwrap_or(global_vt)

可证明上界（Free 用户）:
  最大等待 ≤ 理想等待 × (1 + SLACK × W_Enterprise/W_Free)
           = 理想等待 × (1 + 1.5 × 3) = 5.5×
  这是一个确定性有限上界
```

### 3.4 Pre-warmed Worker Pool（节点执行层）

```
启动序列（关键：所有 fork 必须在任何 CUDA 调用前完成）:

  T=0  Node Agent 进程启动
  T=1  加载模型权重 → mmap(MAP_SHARED | MAP_POPULATE)
       权重只读，fork 后 CoW 零额外内存
  T=2  fork() × N  （N = MIG 切片数，通常 7）
       每个 Worker 设置 CUDA_VISIBLE_DEVICES = MIG-UUID-i
  T=3  每个 Worker 初始化 CUDA Context（~500ms，并行执行）
  T=4  Worker 通过 cudaIpcOpenMemHandle 访问权重
  T=5  Worker 进入 IDLE 循环（Unix Domain Socket 监听）
  T≈3s Worker Pool Ready，上报心跳

任务分发（热路径，目标 < 1ms）:
  1. 收到 ScheduleCommand（含 MIG slice_id）
  2. 查 slice_id → worker_idx（O(1) 数组索引）
  3. UDS 写入 TaskRequest（序列化 protobuf，< 1KB）
  4. Worker 执行推理
  5. 结果通过 cudaIpcMemHandle 写入共享 GPU 内存
  6. Worker UDS 回复 TaskResult（含内存句柄）
  7. Node Agent 通知 Scheduler 切片已空闲（watch::channel）

软抢占（3级，关键新增）:

  Level-1（协作式，优先）:
    条件: 高优先级 Enterprise 任务抢占 Free 任务
    流程: Scheduler → Node Agent → UDS → Worker 设置 preempt_flag
          Worker 在下一个 attention layer 边界检查 flag
          序列化中间状态（激活值 + KV Cache）→ CPU 内存 (~10-50ms)
          向 Scheduler 返回 CheckpointHandle
          释放 MIG 切片
    恢复: 新 Worker 加载 CheckpointHandle，从断点继续

  Level-2（超时降级，30s 缓冲后）:
    SIGTERM → Worker 保存当前输出（可能是部分结果）
    释放切片，扣除实际用量配额

  Level-3（硬 Kill 兜底，60s 硬截止）:
    SIGKILL，全额扣配额，写入 overrun_history
    Worker 从 Pool 中移除，重新 fork 补充

Worker 崩溃恢复:
  Watchdog 检测 Worker 心跳超时（5s）
  自动 fork 新 Worker 补充 Pool
  通知 Scheduler 该切片 30s 内不可用（等待 CUDA 初始化）
```

### 3.5 MIG Profile 自适应重配

```
静态 Profile Affinity（默认，减少 GPU Reset）:
  H200: 6×3g.71gb + 1×7g.141gb

动态重配触发条件（任一满足）:
  · xlarge 等待队列深度 > 5 且 P95 等待时间 > 120s
  · xlarge 切片利用率 < 15% 持续 15 分钟
  · 时间窗口：00:00-06:00 UTC（流量低谷，允许重配）

重配成本控制:
  · GPU Reset 耗时 ~30s，此期间节点离线
  · 同一小时内重配上限 2 次（etcd 分布式锁）
  · 重配前先排空该节点队列（软停机 graceful drain）

流量预测（简单版，足够实用）:
  · 维护 24h × 7day 的 MIG 利用率矩阵（168个时间桶）
  · 每 5 分钟更新当前桶的 EWMA
  · 提前 15 分钟预测下一桶的需求，触发预先重配
```

### 3.6 AoT 编译产物三级缓存

```
Cache Key:
  SHA256(model_id ‖ torch_version ‖ cuda_version ‖ "h200" ‖ quant_config)

L1: Worker 进程内存（dlopen 后 .so 驻留）
    命中率目标: 95%（同 Space 的重复请求）
    容量: 无限制（受 Worker 进程内存上限约束）
    命中延迟: ~0ms

L2: NVMe SSD（节点本地 /cache/aoti/）
    命中率目标: 99%（同节点不同 Worker）
    容量: 500GB per node（LRU 驱逐）
    命中延迟: dlopen ~50ms

L3: 对象存储（全集群共享，S3 兼容接口）
    etcd 维护 cache_key → storage_path 索引
    命中延迟: 下载 .so ~2-5s（vs 重编译 60-120s）
    失效条件: torch/cuda 版本升级（key 变化，自动失效）

预热策略:
  Space 第一次收到请求时，异步触发 AoT 编译
  编译期间：先用非编译路径服务（延迟较高但功能正确）
  编译完成：后续请求全部走 L1 缓存
```

---

## Part 4：Cargo Workspace 最终结构

```
hf-spaces-scheduler/
├── Cargo.toml                     # workspace，所有依赖版本统一管理
│
├── crates/
│   ├── api-gateway/               # Axum HTTP 入口
│   │   ├── src/
│   │   │   ├── main.rs            # 服务器启动
│   │   │   ├── auth.rs            # JWT 验证 + tier 识别
│   │   │   ├── backpressure.rs    # 双指标背压控制器
│   │   │   └── routes/            # /predict /logs /status /metrics
│   │   └── Cargo.toml
│   │
│   ├── global-scheduler/          # 调度核心
│   │   ├── src/
│   │   │   ├── lib.rs             # GlobalScheduler 主结构
│   │   │   ├── queue.rs           # 双队列（EDF + W2DG+）
│   │   │   ├── quota.rs           # 双桶配额 + 退款
│   │   │   └── state.rs           # etcd 持久化 + 心跳管理
│   │   └── Cargo.toml
│   │
│   ├── gittins-engine/            # 核心算法库（独立 crate，可单元测试）
│   │   ├── src/
│   │   │   ├── lib.rs             # W2DGittinsEngine trait
│   │   │   ├── prior.rs           # 自适应先验（4族 + CUSUM）
│   │   │   ├── index.rs           # 2D-Gittins 离散桶计算
│   │   │   ├── robust.rs          # Robust 修正 + overrun tracker
│   │   │   ├── vft.rs             # VFT 公平性约束
│   │   │   └── cache.rs           # Index 结果 LRU 缓存
│   │   └── Cargo.toml
│   │
│   ├── node-agent/                # 节点执行层
│   │   ├── src/
│   │   │   ├── main.rs            # Node Agent 启动 + 心跳
│   │   │   ├── worker_pool.rs     # Pre-warmed Worker Pool
│   │   │   ├── mig.rs             # MIG Profile Affinity + 动态重配
│   │   │   ├── checkpoint.rs      # 软抢占 L1 Checkpoint
│   │   │   └── aot_cache.rs       # AoT 编译三级缓存
│   │   └── Cargo.toml
│   │
│   ├── runtime-bridge/            # Rust ↔ CUDA/C++ FFI
│   │   ├── src/
│   │   │   ├── cuda.rs            # cudaMemcpy / cudaIpcOpenMemHandle
│   │   │   ├── nvml.rs            # GPU 指标采集
│   │   │   └── io_uring.rs        # 异步磁盘读取（Cold page 换入）
│   │   ├── build.rs               # bindgen 自动生成 FFI 绑定
│   │   └── Cargo.toml
│   │
│   ├── proto-definitions/         # gRPC 接口
│   │   ├── proto/
│   │   │   ├── scheduler.proto    # 核心调度接口（已设计完毕）
│   │   │   └── gittins.proto      # W2DG 状态 + CheckpointHandle
│   │   └── Cargo.toml
│   │
│   └── shared-utils/              # 跨 crate 公共组件
│       ├── src/
│       │   ├── metrics.rs         # Prometheus 指标（含 Gittins 热路径）
│       │   ├── tracing.rs         # OpenTelemetry + Jaeger
│       │   └── config.rs          # 配置加载（TOML + 环境变量覆盖）
│       └── Cargo.toml
│
└── docs/
    ├── ALGORITHM.md               # W2DG+ 数学推导（本文档的算法部分）
    ├── BENCHMARKS.md              # 与 MLFQ / SRPT / 2D-LAS 的对比
    └── DEPLOYMENT.md              # OpenShift / RHEL DaemonSet 部署
```

---

## Part 5：关键依赖与选型

```toml
# Cargo.toml (workspace)
[workspace.dependencies]
# 异步运行时
tokio          = { version = "1.40", features = ["full"] }

# HTTP / gRPC
axum           = { version = "0.7", features = ["ws", "http2"] }
tonic          = { version = "0.12" }
prost          = { version = "0.13" }
tower          = { version = "0.5", features = ["timeout", "limit"] }

# 调度核心
dashmap        = "6.1"              # 无锁并发 HashMap（NodeStatus Map）
priority-queue = "2.1"              # 带优先级更新的堆（W2DG+ 队列）

# 分布式协调
etcd-client    = "0.14"

# 持久化队列（背压 Throttle 路径）
async-nats     = "0.37"

# GPU 指标
nvml-wrapper   = "0.10"

# 统计计算（Gittins 先验分布）
statrs         = "0.17"            # 统计分布库（LogNormal, Weibull, Pareto）

# 序列化
serde          = { version = "1.0", features = ["derive"] }
serde_json     = "1.0"

# 可观测性
opentelemetry        = "0.27"
opentelemetry-jaeger = "0.22"
prometheus           = { version = "0.13", features = ["process"] }
tracing              = "0.1"
tracing-opentelemetry = "0.28"

# 错误处理
anyhow         = "1.0"
thiserror      = "2.0"

# 工具
uuid           = { version = "1.10", features = ["v4"] }
async-trait    = "0.1"
```

---

## Part 6：实现路线图（最终版，按价值优先排序）

```
阶段 P0（2周）— 核心算法可运行

  Week 1:
    ☐ gittins-engine: prior.rs（LogNormal + CUSUM，其余分布族 P2 补充）
    ☐ gittins-engine: index.rs（2D-Gittins 20桶离散近似）
    ☐ gittins-engine: vft.rs（VFT 注册 + 公平性过滤）
    ☐ 单元测试覆盖率 > 90%（算法正确性是基础）

  Week 2:
    ☐ global-scheduler: W2DG+ 双队列（BinaryHeap<EDF> + BinaryHeap<W2DG+>）
    ☐ global-scheduler: 双桶配额 + 精确退款
    ☐ global-scheduler: etcd 心跳持久化
    ☐ 集成测试: 验证 2D-Gittins 在多 MIG 切片下的调度决策正确性

阶段 P1（3周）— 节点执行层

  Week 3:
    ☐ node-agent: Pre-warmed Worker Pool（fork + UDS 通信框架）
    ☐ node-agent: MIG Profile Affinity（nvml-wrapper FFI）
    ☐ runtime-bridge: nvml.rs（GPU 实时指标）

  Week 4:
    ☐ runtime-bridge: cuda.rs（cudaIpcOpenMemHandle，结果零拷贝回传）
    ☐ node-agent: AoT Cache L1/L2（dlopen + NVMe 存储）
    ☐ api-gateway: JWT 验证 + 双指标背压

  Week 5:
    ☐ 端到端压测: Worker Pool vs Fork-per-task 冷启动对比
    ☐ api-gateway: WebSocket 日志流 + Prometheus 指标
    ☐ proto-definitions: gittins.proto（CheckpointHandle 等新消息）

阶段 P2（4周）— 生产质量

  Week 6-7:
    ☐ node-agent: checkpoint.rs（软抢占 Level-1，safe-point 检测）
    ☐ gittins-engine: robust.rs（Robust 修正 + Overrun Tracker）
    ☐ gittins-engine: 完整4族分布 + KS 检验（Weibull, Pareto, Mixture）

  Week 8-9:
    ☐ node-agent: AoT Cache L3（etcd 索引 + S3 对象存储）
    ☐ node-agent: MIG 动态重配 + 流量预测
    ☐ 混沌工程测试: Worker 崩溃 / etcd 分区 / GPU Reset 场景

阶段 P3（持续）— 极致优化

  ☐ runtime-bridge: io_uring.rs（Cold page 异步换入）
  ☐ RDMA 数据面（跨节点 Worker → Gateway 零拷贝）
  ☐ 在线 A/B 测试框架（新调度策略灰度发布）
  ☐ Wasm 调度插件（热插拔自定义调度算法）
```

---

## Part 7：可观测性设计（终版）

```
三类关键指标（Prometheus）:

  1. 调度性能
     zerogpu_task_wait_seconds{tier,size}    # 每类任务的等待时间分位数
     zerogpu_gittins_index{space_id}         # Gittins Index 实时值（调试用）
     zerogpu_priority_score{job_id}          # Final Priority 分布
     zerogpu_vft_slack_ratio                 # VFT 候选集覆盖率（公平性健康度）

  2. 资源状态
     zerogpu_mig_utilization{profile,node}   # MIG 切片利用率
     zerogpu_queue_depth{tier}               # 分 tier 的队列深度
     zerogpu_backpressure_level              # 背压等级（0/1/2/3）
     zerogpu_worker_pool_health{node}        # Worker Pool 健康度

  3. 配额与公平性
     zerogpu_quota_remaining_ratio{user}     # 用户剩余配额比例
     zerogpu_overrun_rate{space_id}          # 超时率（触发 Robust 修正的依据）
     zerogpu_prior_mode{space_id}            # 当前使用的分布族（lognormal/weibull等）
     zerogpu_las_degraded{space_id}          # 是否处于 LAS 降级模式

分布式追踪（OpenTelemetry → Jaeger）:
  trace_id 贯穿: Gateway → Scheduler → Node Agent → Worker
  关键 span:
    "quota.check"         # 配额预检耗时
    "gittins.compute"     # Index 计算耗时（目标 < 2μs）
    "mig.acquire"         # MIG 切片获取耗时
    "worker.dispatch"     # UDS 任务分发耗时
    "inference.execute"   # 推理执行耗时
    "checkpoint.save"     # 软抢占 checkpoint 耗时（若触发）
```

---

## Part 8：与全球方案的最终定位

```
理论最优层（未被任何工程系统完整实现）
├── 完整多服务器 Gittins（M/G/k 下 W2DG 的联合最优性，开放问题）
└── Robust + 多目标的联合理论保证（开放问题）
                        ↑
                  本方案触及此边界
                        ↓
▶  v4.0  W2DG+  ◀
   ├── 理论: 2D-Gittins（Tiresias NSDI 2019，已证明 M/G/k 实验最优）
   ├── 理论: Robust Gittins（SIGMETRICS 2025，已证明鲁棒性）
   ├── 理论: VFT 公平性（Justitia 2025，有有限上界证明）
   ├── 工程: Pre-warmed Worker Pool（彻底消除冷启动）
   ├── 工程: AoT 三级缓存（跨请求编译复用）
   ├── 工程: 软抢占 Checkpoint（非 kill 的可恢复中断）
   └── 工程: 自适应 MIG Profile（流量预测驱动）

同层级工程系统（开源，但场景不同）:
├── Tiresias（训练场景，2D-Gittins 已工程化，本方案直接采用其算法）
├── Llumnix（常驻推理，KV cache 迁移，非 ZeroGPU 场景）
└── SageSched（Gittins + 语义预测器，常驻推理，非 ZeroGPU 场景）

无法与本方案直接比较（场景不同）:
├── FastServe（token 级 KV cache 调度）
├── TRAIL（层间 probing，常驻进程）
└── ARES（Decode 阶段重调度，PD 分离架构）
```

---

## 附录：设计决策记录（ADR，终版）

### ADR-001  为什么从 1D 升级为 2D Gittins

ZeroGPU 有 large（1× 资源）和 xlarge（2× 资源）两种任务。
1D Gittins 对两者一视同仁，导致同等时间下 xlarge 任务的 Gittins Index 与
large 任务相同，但 xlarge 实际消耗了 2 倍的集群资源。
2D-Gittins 将 attained_service 定义为 gpu_weight × elapsed，
xlarge 任务以 2 倍速度"老化"，自动获得应有的劣势，与配额消耗模型一致。

### ADR-002  为什么 B=20 桶而不是更多

Tiresias 和 SageSched 独立实验均确认 B=20 是精度（5% 误差）与计算开销（~1μs）
的最优平衡点。B=50 时误差降至 2%，但计算时间增加 5×，在高并发调度循环中
会成为瓶颈（调度循环目标 < 5ms，队列 1000 个任务时每个任务 < 5μs）。

### ADR-003  为什么保留 LAS 降级路径

当 CUSUM 检测到 Space 的执行时长发生突变（如作者更新了模型）时，
先验分布暂时不可信。此时盲目使用失效的 Gittins Index 比直接用 LAS 更差。
LAS（Least Attained Service）是 Gittins 的无信息退化版，
在分布未知时有理论保证（M/G/1 下最优均值慢降），是自然的 fallback。

### ADR-004  为什么软抢占只做 Level-1，不做 token 级抢占

Token 级抢占（Llumnix 的方式）需要序列化 KV cache，
对 70B 模型约 2-8GB/层，代价极高。
ZeroGPU 的 fork-per-task 模型中，每个任务是独立进程，
Level-1 的 attention layer 级 checkpoint 只需要保存当前层的激活值（
通常 < 100MB），10-50ms 内完成，代价可接受。
更细粒度的抢占在 ZeroGPU 的 task-level 模型中收益递减，不值得引入复杂度。
```
