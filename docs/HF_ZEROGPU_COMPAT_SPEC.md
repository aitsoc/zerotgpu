# ZeroTGPU × Hugging Face ZeroGPU 兼容规范

**文档编号**: ZT-ZG-CS-001  
**版本**: v1.2（Source-verified; full Space runtime scope amendment）  
**状态**: 规范草案；完整 Space runtime 已纳入目标，当前实现仍为 L0  
**源码核验日期**: 2026-11-11；平台范围修订：2026-12-01  
**适用项目**: ZeroTGPU（本仓库 `huggingface/ZeroTGPU/`）

**规范基线（固定快照；升级任一组件都必须重跑一致性测试）**：

| 组件 | 快照 | 在本规范中的角色 |
|---|---|---|
| `spaces` | `0.52.0.dev5` | Device API 客户端、装饰器、fork worker、CUDA 模拟、启动流程的权威实现 |
| `huggingface_hub` | `2.5.0.dev0` | L3 Hub API 客户端与数据模型 |
| `hub-docs` | 2026-11 快照 | 用户可见配额、硬件、时长、托管限制 |
| Python | `3.10 – 3.14`（`spaces` 要求 `>=3.10,<3.15`） | 运行时矩阵 |
| PyTorch | `2.8.0 – 2.13.0` | CUDA 模拟、AOTInductor 路径 |
| Gradio | `4.x – 7.x` | `<7` 走官方 patch；`7+` 走原生集成 |
| pydantic | `1.x` 与 `2.x` | 官方响应模型必须双版本可解析 |

> 本规范中的 **MUST / MUST NOT / SHOULD / SHOULD NOT / MAY** 按 RFC 2119 / RFC 8174 解释。  
> 本规范定义“与 HF ZeroGPU 兼容”的目标契约，不改变 ZeroTGPU 现有研究型调度算法；两者通过 `scheduling.profile` 显式切换。Plombir + ZeroTGPU 的选定平台目标包含完整 Space build/deploy/runtime 生命周期，因此 L3 的 Space-runtime API 子集是平台验收范围，不代表完整 Hub API。
> 文中安全、隔离、SLO 类要求可能严于 HF 官方实现；它们不改变 wire 兼容，但属于 ZeroTGPU 自托管场景的附加平台要求。

**证据等级**（每条关键结论都应能追溯到其中之一）：

| 标记 | 含义 | 例子 |
|---|---|---|
| **E1** | 在固定源码快照中逐行核验 | `spaces/zero/client.py` 的 `get_duration_seconds()` |
| **E2** | 在官方文档中核验 | `hub-docs/docs/hub/spaces-zerogpu.md` 的配额表 |
| **E3** | 设计决策/推断，官方未公开 | 调度器内部权重、配额取整策略、resident worker TTL |

## 0. 结论先行

### 0.1 项目定位

ZeroTGPU 当前是“受 HF ZeroGPU 启发的自托管 GPU 调度平台原型”，**不是** HF ZeroGPU 的实现、复刻或官方分支。  
要成为“HF ZeroGPU 兼容实现”，不能只保留 `@spaces.GPU` 的语法糖，必须补齐四层契约：

1. **设备 API 契约**：`/schedule`、`/allow`、`/release`、`/startup-report`、`/queue-size`，以及 `X-IP-Token`、SSE 队列、`allowToken` 租约。
2. **Space 运行时契约**：未修改的 Gradio Space 进程内导入官方 `spaces` 包；启动时 CUDA 模拟、根级 `.to("cuda")`、`fork` worker、张量打包/搬运、真实执行用户函数。
3. **调度与配额契约**：匿名/Free/PRO/Team/Enterprise 配额、24 小时窗口、`xlarge` 2×、短任务优先、每 Space 并发队列。
4. **Hub 生命周期契约（平台目标 L3）**：Space runtime/hardware/quota/logs API 经 Plombir 公开 Hub façade 调用，由 ZeroTGPU 提供运行态；L3 是完整 Space 平台验收要求。

**L2 是宣称“HF ZeroGPU-compatible runtime”的最低级别**；L1 只能称“Device API 兼容”，不能称“可运行 HF ZeroGPU Space”。本平台完整 Space 生命周期目标还必须通过 L3 的明确 API 子集。

### 0.2 “100% 兼容”的严格定义

“100% 兼容”在不同语境下含义不同。本规范把它拆成四个可判定等级：

| 等级 | 名称 | 判定标准 | 本规范是否承诺 |
|---|---|---|---|
| **C-Wire** | Wire 兼容 | 未修改的官方 `spaces` 客户端完成所有调用路径，无需改代码、改参数、改解析 | **承诺** |
| **C-Behavior** | 行为兼容 | 官方文档可见的配额、时长、队列、硬件、错误提示与官方一致 | **承诺** |
| **C-Quirk** | 怪癖兼容 | 官方客户端已知的边界行为、解析限制、错误分支被保留并可测试 | **承诺** |
| **C-Service** | 服务等价 | 与 HF 生产调度器逐位一致（内部权重、数据库、计费实现） | **不承诺，也无法验证** |

因此，本规范中的“100% 兼容”= **C-Wire + C-Behavior + C-Quirk**，针对本规范定义的接口面。  
HF 官方服务端源码未公开，任何声称“与 HF 生产服务 100% 等价”的说法都不具备可验证性；本规范拒绝这种表述。  
ZeroTGPU 可以宣称：

- L1：“ZeroGPU Device API compatible”
- L2：“HF ZeroGPU-compatible runtime”
- L3：“HF ZeroGPU-compatible platform (self-hosted)”

且必须同时说明“基于 `spaces==0.52.0.dev5` 的客户端契约，不是 HF 官方实现”。

### 0.3 本轮源码核验发现的关键修正（相对 v1.0）

| # | v1.0 的写法 | 核验后的事实 | 影响 |
|---|---|---|---|
| 1 | 最终配额 `actual × duration_factor × multiplier` | `duration_factor` 只影响客户端发送的 `durationSeconds`（预约/超时）；最终配额按**实际 GPU 持有秒数 × quota_multiplier** | 计费公式、验收场景、账本字段全部修正 |
| 2 | 匿名配额按 IP hash | 官方客户端无 token 时的错误是 “Space app has reached its GPU limit”；文档称 “shared pool” | Strict Mode 改为 **Space 级共享池**；IP 限流只能作为外层防滥用 |
| 3 | `ZEROGPU_CUDA_*` 控制模拟显存 | `0.52.0.dev5` 中这些变量只被读入 `Config`，`spaces.zero` 不使用；实际值来自 `spaces/zero/configs.json` | 不能靠环境变量伪造 48GB/96GB；必须匹配 `configs.json` |
| 4 | `large` 模拟 48GB、`xlarge` 模拟 96GB | 模拟层对两种尺寸都报告 `configs.json` 的整卡内存 `101973950464` 字节 | 删掉“large 必须模拟 48GB”的错误要求；实际 MIG 显存由真实设备决定 |
| 5 | `taskId` 可做幂等键 | `taskId = id(task)`，是函数 id，不是调用 id；并发调用会重复 | 禁止用 `taskId` 去重；改为服务端 `grant_id` + orphan 回收 |
| 6 | worker 复用仍会 `/allow` | 复用路径**不调用** `/allow`；父进程用新 token 直接 `/release` | 增加“复用租约”计费语义；`/release` 204 不能一概视为未使用 |
| 7 | SSE 事件可随意分块 | `sse_parse()` 按 `iter_text()` 的每个 chunk 解析；一个 chunk 只能放一个完整事件 | 增加 chunk 纪律、重复 `succeeded` 缓解、C9 验收 |
| 8 | 官方客户端校验证书 | `httpx.Client(..., verify=False)` | 安全模型改为“回环/UDS/可信网络”，不能依赖客户端 TLS 校验 |
| 9 | Gradio 4+ 统一 patch | Gradio `<7.0.0.dev0` 走 `spaces.zero.gradio.patch()`；`7+` 走原生集成 | 运行时矩阵必须区分 |
| 10 | `release` 409 可容忍 | 官方客户端对 409 抛 `RuntimeError`；只容忍 204/404/其他 2xx | 幂等释放必须返回 200，不能返回 409 |
| 11 | L3 只列部分字段 | `SpaceRuntime` 还有 `storage`、`devMode`、`hotReloading`、`volumes`；`ZeroGpuQuota` 用 `current` 而非 `remaining` | L3 模型修正 |
| 12 | `duration` 用 `total_seconds()` | 官方用 `timedelta.seconds`（模 24h，负数回绕），再 `round()`（银行家舍入） | 增加边界验收 |
| 13 | 未提 `xlarge_threshold` | 启动打包超过 `45097156608` 字节时，`default_gpu_size()` 返回 `xlarge`，客户端因此**不乘** `duration_factor`；但 `/schedule` 请求仍不发送 `gpuSize` | 服务端仍按 `large` 处理缺省值；该 quirk 只影响客户端时长计算，不得据此擅自按 2× 配额预占 |
| 14 | 未提 O_DIRECT | `torch.pack()` 用 `O_DIRECT` 写 offload 文件 | 文件系统/磁盘必须支持 O_DIRECT |
| 15 | `/queue-size` 可返回对象 | 官方 `get_queue_size()` 直接 `res.json()`，Strict 必须返回 JSON number | 已修正 |

> 以上均为 **E1**，除非另有标注。规范后文不再重复解释，但在关键条目上保留证据标记。

---

## 1. 目标、范围与非目标

### 1.1 目标

- 让一个**未修改的 Gradio Space**（只依赖官方 `spaces` 包和 `@spaces.GPU`）可以运行在 ZeroTGPU 上。
- 让官方 `spaces` 客户端的 `/schedule`、`/allow`、`/release` 协议可以无改动工作。
- 让配额、队列优先级、GPU 规格与 HF 文档中的用户可见行为一致或可解释地兼容。
- 保留 ZeroTGPU 现有的多节点、TiKV、ADAPT/Gittins 调度能力，但将其放在 HF 兼容约束之后。
- 实现 `huggingface_hub` Space runtime、hardware、quota、logs API 子集，支撑 Plombir 管理的完整 Space 生命周期。

### 1.2 范围

**纳入：**

- Gradio SDK Space 的 ZeroGPU 动态分配。
- 单节点/多节点 GPU 池，`large` / `xlarge` 两种逻辑规格。
- 匿名、Free、PRO、Team、Enterprise 五类调用者。
- 设备 API、Space 运行时、调度器、节点代理、配额账本、可观测性、安全边界。
- 与 `huggingface_hub` 的 L3 Space-runtime 兼容接口（本平台完整运行时目标的必需阶段）。

**不纳入（本规范 v1.1）：**

- Docker/Static Space 的 ZeroGPU 兼容（HF 官方当前也只支持 Gradio）。
- 完整复刻 HF Hub 的模型/数据集/社交功能。
- HF 官方精确的计费系统、发票、支付通道；本规范只定义配额账本接口。
- 训练任务、分布式多机多卡训练。
- 对 `torch.compile` 的兼容（官方明确不支持；只支持 AOTInductor/AoT）。
- 与 HF 生产调度器逐位一致（见 0.2 的 C-Service）。

### 1.3 设计原则

1. **协议优先**：先对齐官方 `spaces` 客户端的 wire protocol，再谈内部实现。
2. **严格模式与扩展模式分离**：`scheduling.profile=hf-zerogpu` 时 HF 行为优先；`adapt-research` 保留研究算法。
3. **租约即真相**：GPU 使用权只由 `allowToken` 租约授予；没有租约就没有 GPU。
4. **配额强一致**：配额预留/扣减必须原子、可审计、可重放；不能只做指标统计。
5. **运行时不可欺骗**：服务端必须验证 PID、cgroup、Space 身份、GPU UUID，不能信任客户端自报。
6. **怪癖也是契约**：官方客户端的解析限制、错误分支、默认值必须保留；不能“顺手修好”导致客户端不兼容。
7. **可回退**：每个阶段都有 feature flag 和兼容性测试，不破坏现有 `/predict` 路径。

---

## 2. 术语与角色

| 术语 | 含义 |
|---|---|
| **Space** | 一个 Gradio 应用实例（代码 + 配置 + 运行时），不是一条元数据记录。 |
| **Space Runtime** | 实际运行 Gradio 进程的容器/Pod；内部导入官方 `spaces` 包。 |
| **Device API** | 官方 `spaces.zero.client` 调用的调度器接口：`/schedule`、`/allow`、`/release` 等。 |
| **Lease / 租约** | 一次 GPU 使用授权，由 `allowToken` 标识，绑定 Space、PID、GPU UUID、时间窗口。 |
| **Grant / 授权** | 一次 `/schedule` 成功产生的逻辑授权；服务端生成 `grant_id`，用于审计与回收。 |
| **Resident Worker** | 已完成过至少一个任务、仍持有 CUDA 上下文并等待复用的 fork 子进程。 |
| **Reuse Grant** | `idle=true` 且复用 resident worker 的授权；官方客户端不会再次 `/allow`。 |
| **Principal** | 调用者身份：anonymous、free、pro、team、enterprise。 |
| **Quota Window** | 24 小时配额窗口，从首次 GPU 使用开始计时。 |
| **GPU Profile** | `large`（半卡）或 `xlarge`（整卡）。 |
| **Half-slice** | 容量原子单位；`large=1`，`xlarge=2`。 |
| **Worker** | Space 进程内 `fork` 出来的 GPU 执行子进程，不是每任务独立容器。 |
| **Strict Mode** | `scheduling.profile=hf-zerogpu`，HF 用户可见行为优先。 |
| **Extension Mode** | `scheduling.profile=adapt-research`，保留 ADAPT/VFT 研究行为。 |
| **C-Wire / C-Behavior / C-Quirk** | 见 0.2 的兼容判定等级。 |

### 2.1 角色与信任边界

```text
Visitor / API caller
   │  Authorization: Bearer hf_xxx（可选）
   │  X-IP-Token: <JWT 或 opaque token>（由 Hub/Gradio 转发）
   ▼
Plombir public Hub API façade（identity + repo ACL）
   │ scoped principal + immutable commit
   ▼
ZeroTGPU private runtime provider ──► Space Builder / lifecycle controller
   ▼
Space Runtime (Gradio container, untrusted user code)
   │  SPACES_ZERO_DEVICE_API_URL（回环/UDS）
   ▼
Device API sidecar (per Space / per node, trusted)
   │  mTLS / workload identity
   ▼
Global Scheduler ──► Node Agent ──► GPU / MIG
   │
   └──► Quota Ledger (TiKV/SQL), Lease Store, Audit Log
```

**信任假设：**

- Space 内用户代码是**不可信**的；Device API sidecar、Scheduler、Node Agent 是可信控制面。
- Space 不能伪造自己的 `space_id`、`cgroupPath`、`pid` 或 GPU UUID；sidecar 必须用 mTLS/工作负载身份绑定。
- `X-IP-Token` 由可信边缘签发；Space 只能转发，不能自行签发。
- `allowToken` 是 bearer secret；只能通过本地 UDS/回环网络传给 Space，不得写入日志。
- **官方客户端 `httpx.Client(verify=False)`**：它不校验证书。Strict Mode 不能把“客户端会验证 TLS”当作安全边界；必须使用回环/UDS sidecar 或受信网络，并在 sidecar 到 Scheduler 之间使用 mTLS。

---

## 3. 兼容级别

| 级别 | 名称 | 必须满足 | 可以宣称 |
|---|---|---|---|
| **L0** | 语法兼容 | 仅 `@spaces.GPU` 装饰器形式兼容；不保证官方客户端/运行时 | “API 形状相似”，**不得**称 ZeroGPU 兼容 |
| **L1** | 设备 API 兼容 | 官方 `spaces` 客户端可完成 `/schedule` → `/allow` → `/release`；有租约、SSE、配额错误语义；C9/C10 通过 | “ZeroGPU Device API compatible” |
| **L2** | 运行时兼容 | 未修改的 Gradio Space 能在 ZeroTGPU 上真实执行 `@spaces.GPU` 函数；CUDA 模拟、fork worker、张量搬运、worker 复用、配置探测、O_DIRECT 全部通过 | “HF ZeroGPU-compatible runtime” |
| **L3** | Hub 兼容 | `huggingface_hub` 的 Space runtime/hardware/quota/logs API 经 Plombir 公开 façade 调用，运行态由 ZeroTGPU 提供；Space 生命周期可见 | “HF ZeroGPU-compatible platform (self-hosted)” |

**强制要求：**

- `ZG-COMP-001`：任何对外宣称“兼容 HF ZeroGPU”的构建 MUST 至少达到 L2。
- `ZG-COMP-002`：L2 必须使用**未修改的官方 `spaces` 包**（pin 版本）；如需 patch，必须有上游 issue/PR 或明确的 vendor diff，并在 README 中披露。
- `ZG-COMP-003`：L0/L1 构建的 README、API 文档和营销文案 MUST 明确标注级别，不得混淆。
- `ZG-COMP-004`：Strict Mode 下，HF 兼容约束优先于 ADAPT 评分；不得为了算法指标破坏用户可见的配额/队列语义。
- `ZG-COMP-005`：L2 必须包含 **Conformance Harness**（附录 F），并在 CI 中跑官方客户端源码路径；只跑自研 mock 不算。
- `ZG-COMP-006`：任何“100% 兼容”表述 MUST 同时给出 0.2 的四个等级，并明确不包含 C-Service。

---

## 4. 总体架构与组件映射

### 4.1 目标拓扑

```text
Plombir Hub API facade ──authz + immutable commit──► ZeroTGPU private controller
                                                           │ build/deploy
                                                           ▼
┌──────────────────────────────────────────────────────────────┐
│ Space Pod / Container                                        │
│  ┌─────────────────────────────┐   ┌──────────────────────┐  │
│  │ Gradio app (untrusted)      │   │ Device API sidecar   │  │
│  │  import spaces              │──▶│ /schedule /allow     │  │
│  │  @spaces.GPU                │   │ /release /startup... │  │
│  │  fork worker ── CUDA ───────┼──▶│ mTLS to scheduler    │  │
│  └─────────────────────────────┘   └──────────┬───────────┘  │
└───────────────────────────────────────────────┼──────────────┘
                                                │
                        ┌───────────────────────▼────────────────┐
                        │ Global Scheduler                       │
                        │  - queue / priority / admission        │
                        │  - lease store / quota ledger          │
                        │  - Space registry / node registry      │
                        │  - resident worker registry            │
                        └───────────────┬────────────────────────┘
                                        │ gRPC
                        ┌───────────────▼────────────────────────┐
                        │ Node Agent                             │
                        │  - GPU/MIG inventory                   │
                        │  - lease bind / allow / release        │
                        │  - cgroup/PID validation               │
                        │  - process cleanup / UUID fencing      │
                        │  - resident worker eviction            │
                        └───────────────┬────────────────────────┘
                                        │
                        ┌───────────────▼────────────────────────┐
                        │ NVIDIA RTX Pro 6000 Blackwell / MIG    │
                        └────────────────────────────────────────┘
```

### 4.2 与现有 ZeroTGPU 组件的映射

| 现有组件 | 目标职责 | 需要的改造 |
|---|---|---|
| `crates/api-gateway` | ZeroTGPU 私有 runtime provider、现有 `/predict` | 新增 Device API façade 或由 sidecar 承担；向 Plombir 提供 L3 所需的私有 runtime-provider API；公开 Hub 路由由 Plombir 鉴权和 façade |
| `crates/global-scheduler` | 全局队列、节点选择、TiKV 状态 | 新增 lease store、quota ledger、HF 严格优先级、Space 并发队列、resident worker registry |
| `crates/node-agent` | 节点执行、容器、UDS worker | 从“每任务容器”改为“Space 容器 + 进程内 fork worker”；新增 allow/release/cgroup 校验、worker 回收 |
| `crates/gittins-engine` | ADAPT 评分、GpuSize、UserTier | 新增 `Anonymous` tier；HF 严格模式下作为 tie-breaker；新增配额/优先级输入 |
| `crates/proto-definitions` | gRPC 契约 | 新增 principal、lease、cgroup、task_id、grant_id、quota reservation 字段 |
| `python-sdk` | 兼容 `@spaces.GPU` | 不再自造 `spaces` 包；改为测试/示例 SDK，生产使用官方 `spaces` |
| `worker-runtime` | 模型 adapter、UDS worker | 改为 Space 内 fork worker 的执行入口；支持真实用户函数、张量打包/搬运 |
| `runtime-bridge` | CUDA/NVML 边界 | 只读发现真实 MIG UUID/profile、CUDA 模拟、内存统计、O_DIRECT offload 磁盘；GPU Operator 管理 MIG 配置 |
| `docs/*` | 设计文档 | 统一到本规范；修正硬件/后端/算法命名漂移 |

### 4.3 关键架构决策

- **D1：Space 是容器/Pod，不是任务容器。**  
  `@spaces.GPU` 必须在 Space 进程内生效；每任务 Podman 容器无法复用模型内存，也无法让官方 `spaces` 包 `fork`。因此 Strict Mode 下，一个 Space 对应一个长期运行的容器/Pod，GPU 任务在其内部 fork。
- **D2：Device API 放在 Space 旁边的 sidecar。**  
  `SPACES_ZERO_DEVICE_API_URL` 指向 `127.0.0.1:<port>` 或 Unix socket sidecar。sidecar 用 mTLS/工作负载身份向 Scheduler 证明 `space_id`，避免 Space 伪造身份。也允许 gateway 直接实现 Device API，但必须解决同样的身份绑定问题。
- **D3：GPU 容量按真实 MIG UUID 原子记账。**  
  `large_free` 和 `xlarge_free` 是从实际 profile/UUID inventory 推导的视图，不能独立超发。Scheduler/Node Agent 必须预留并绑定唯一实例；profile 组合由 NVIDIA 驱动报告，不能按 H200 half-slice 公式推断。
- **D4：配额账本与调度队列解耦。**  
  Scheduler 可以在内存中做快速排序，但配额预留/扣减必须落 TiKV/SQL，支持重启恢复和幂等重放。
- **D5：官方 `spaces` 包优先。**  
  不在生产路径维护自研 `zerotgpu.decorator` 的“伪兼容”；自研包只用于本地测试或非 HF 扩展。
- **D6：Resident worker 是 GPU 的“软占用”。**  
  官方客户端在 `idle=true` 时复用 worker，且不会再次 `/allow`。因此 GPU 释放后，worker 仍持有 CUDA 上下文；Scheduler 必须把它视为 resident，直到 worker 退出或被驱逐。否则会出现“release 后 GPU 被重新分配，但旧 worker 仍在执行”的跨租户风险。
- **D7：GPU 型号探测是兼容性的一部分。**  
  `spaces/zero/config.py` 读取 `/proc/driver/nvidia/gpus/*/information` 的 `Model:` 行，匹配 `configs.json`。探测失败会回退 H200 配置（`duration_factor=1.0`、`xlarge_threshold=null`），与 RTX Pro 6000 的官方行为不一致。Strict Mode 必须让容器看到正确的只读信息文件。
- **D8：SSE 必须按 chunk 纪律输出。**  
  官方 `sse_parse()` 以 `iter_text()` 的每个 chunk 为单位解析；一个 chunk 只能放一个完整事件。服务端必须每个事件单独 flush，并对 `succeeded` 做重复发送缓解（见 6.3）。
- **D9：复用授权的计费从 grant 开始。**  
  复用路径没有 `/allow`，不能按 allow 启动计费；必须按 `grant → release` 计费，且 `/release` 返回 200 而不是 204，避免官方客户端打印 “GPU device not used” 警告。

---

## 5. 数据模型与状态机

### 5.1 核心实体

```text
Space
  space_id            string  (namespace/name 或 UUID)
  revision            uint64
  owner_principal     string
  sdk                 "gradio" | "docker" | "static"
  app_file            string
  app_port            uint16
  hardware_profile    "zero-a10g"        # 规范 wire 值；"zero-gpu" 仅作为请求别名归一化
  desired_state       "running" | "paused" | "stopped"
  runtime_state       SpaceStage
  max_concurrency     uint32
  env_vars            map<string,string>
  secret_refs         []string
  created_at / updated_at

Principal
  subject_id          string  (user/org；匿名使用 space_id 作为共享池主体)
  tier                anonymous|free|pro|team|enterprise
  token_id            string?
  scopes              []string

GpuProfile
  name                "large" | "xlarge"
  hardware_family     "rtx-pro-6000-blackwell" | "h200-legacy"
  allocated_vram_bytes uint64   (large=半卡级隔离, xlarge=整卡；以实际 MIG/设备 profile 为准)
  emulated_memory_bytes uint64  (configs.json 的整卡内存，RTX Pro 6000 = 101973950464)
  quota_multiplier    1 | 2
  duration_factor     1.0 | 1.5
  xlarge_threshold    uint64?  (RTX Pro 6000 = 45097156608)
  mig_profile         string?
  half_slices         1 | 2  (调度/配额权重，不声明硬件拓扑)

ScheduleRequest
  grant_id            string  (服务端生成，非客户端幂等键)
  space_id            string
  space_revision      uint64
  task_id             int64   (官方 id(task)，函数级，不是调用级)
  principal           Principal
  cgroup_path         string
  duration_seconds    uint32  (客户端已乘 duration_factor 并 round())
  gpu_size            "large" | "xlarge"
  enable_queue        bool
  token_version       uint16  (必须 2)
  received_at         timestamp

Lease
  allow_token         string  (256-bit, 不可猜测)
  grant_id            string
  space_id            string
  space_revision      uint64
  principal_id        string
  node_id             string
  gpu_uuid            string
  nvidia_index        int
  gpu_size            "large" | "xlarge"
  state               queued|admitted|running|released|failed|aborted|expired|rejected
  allow_required      bool    (复用授权为 false)
  requested_secs      uint32  (客户端发送的 durationSeconds)
  reserved_quota_secs uint32  (requested_secs × quota_multiplier)
  pid                 int?
  granted_at          timestamp
  allowed_at          timestamp?
  billing_started_at  timestamp?  (allow 或 reuse grant)
  released_at         timestamp?
  fail                bool
  expires_at          timestamp

ResidentWorker
  space_id            string
  space_revision      uint64
  gpu_uuid            string
  nvidia_index        int
  worker_pid          int?
  state               starting|idle|busy|evicting|dead
  last_grant_at       timestamp
  idle_since          timestamp?
  ttl_seconds         uint32

QuotaWindow
  scope_id            string  (principal_id 或 anonymous 的 space_id)
  tier                string
  base_secs           uint32  (120/300/2400/2400/3600)
  used_secs           uint32
  overquota_used_secs uint32
  reserved_secs       uint32
  anchor_at           timestamp?  (首次使用时间)
  reset_at            timestamp?  (anchor+24h)
```

### 5.2 Space 状态机

与 `huggingface_hub._space_api.SpaceStage` 对齐（E1）：

```text
NO_APP_FILE / CONFIG_ERROR
BUILDING → APP_STARTING → RUNNING
     │           │            │
     │           ├→ RUNTIME_ERROR
     │           └→ BUILD_ERROR → BUILDING（重试）
     └→ BUILD_ERROR

RUNNING → RUNNING_BUILDING → RUNNING
RUNNING → PAUSED → RUNNING
RUNNING → STOPPED → RUNNING
RUNNING → DELETING
```

完整枚举：`NO_APP_FILE`、`CONFIG_ERROR`、`BUILDING`、`BUILD_ERROR`、`RUNNING`、`RUNNING_BUILDING`、`RUNTIME_ERROR`、`DELETING`、`STOPPED`、`PAUSED`、`APP_STARTING`、`RUNNING_APP_STARTING`。  
`huggingface_hub` 把 `BUILDING`、`RUNNING_BUILDING`、`APP_STARTING`、`RUNNING_APP_STARTING` 视为 intermediate；`wait_for_space()` 轮询到非 intermediate 为止。

要求：

- `ZG-SPACE-001`：`startup-report` 成功前，Space MUST 处于 `APP_STARTING`，不得接受 `/schedule`。
- `ZG-SPACE-002`：`PAUSED`/`STOPPED` 时 MUST 拒绝新租约；已有租约按策略完成或中止。
- `ZG-SPACE-003`：Space 版本变更 MUST 递增 `revision`；旧 revision 的租约不得跨版本复用。
- `ZG-SPACE-004`：`RUNNING_BUILDING`/`RUNNING_APP_STARTING` MUST 保留旧 revision 的可用实例，直到新 revision 启动成功或失败。
- `ZG-SPACE-005`：L3 的 `wait_for_space()` 必须能在上述状态上终止；不得返回未知 stage。

### 5.3 Lease 状态机

```text
QUEUED ──admit──▶ ADMITTED ──allow(pid)──▶ RUNNING ──release──▶ RELEASED
   │                  │                       │
   ├─timeout──────────┼──allow TTL 过期───────┼──fail=true──▶ FAILED
   ├─cancel───────────┘                       └──overrun────▶ ABORTED
   └─quota reject──▶ REJECTED

ADMITTED(reuse, allow_required=false) ──reuse grant──▶ RUNNING
```

硬件证据：NVIDIA 官方 MIG 支持表列出 RTX PRO 6000 Blackwell Server Edition
（96GB、最多 4 个 MIG 实例）；NVIDIA 产品页说明实例彼此隔离且各自拥有
显存、缓存和计算资源。见 [NVIDIA MIG Supported GPUs](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/supported-gpus.html)
和 [RTX PRO 6000 Blackwell Server Edition](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/)。

说明：

- 普通路径：`/schedule` 成功 → `ADMITTED`；子进程 `/allow` → `RUNNING`；父进程 `/release` → `RELEASED`。
- 复用路径：`/schedule` 返回 `idle=true`，客户端复用 resident worker，**不调用 `/allow`**；服务端把该授权视为 `RUNNING`，从 `granted_at` 开始计费。
- `REJECTED` 只用于配额/参数拒绝；不产生 `allowToken`。
- `FAILED` 与 `ABORTED` 的区别：`FAILED` 是任务异常/worker crash；`ABORTED` 是超时/客户端断连/平台主动终止。

要求：

- `ZG-LEASE-001`：`allowToken` MUST 是密码学随机、至少 256-bit，不得包含可预测的 job id。
- `ZG-LEASE-002`：`allowToken` MUST 只绑定一个活跃 lease；同一 PID 的重复 `/allow` 在 TTL 内可幂等返回 200，不同 PID MUST 409。
- `ZG-LEASE-003`：`ADMITTED` 超过 `allow_ttl`（默认 60s）未 `/allow`，MUST 自动过期、释放 GPU、退还预留配额。
- `ZG-LEASE-004`：`RUNNING` 租约必须有心跳/租约续期；节点失联超过 TTL 后由 Scheduler 回收并计费到失联前最后确认时间。
- `ZG-LEASE-005`：`RELEASED`/`FAILED`/`ABORTED`/`EXPIRED` 为终态；重复 release MUST 幂等并返回 200（已完成）；404 仅用于 token 从未存在/已过期且客户端可容忍；不得 409。
- `ZG-LEASE-006`：复用授权的 `billing_started_at` MUST 等于 `granted_at`，且 `allow_required=false`；不得等待一个永远不会到来的 `/allow`。
- `ZG-LEASE-007`：同一 Space 的 resident worker 在同一 `gpu_uuid` 上最多一个；不同 Space 不得共享 CUDA 上下文。

### 5.4 Resident Worker 状态机

```text
STARTING ──init ok──▶ IDLE ──grant──▶ BUSY ──release／task end──▶ IDLE
    │                   │                 │
    ├─init fail──▶ DEAD  ├─evict──────────┴──▶ EVICTING ──▶ DEAD
    └────────────────────┴─crash──────────────────────────▶ DEAD
```

要求：

- `ZG-RES-001`：resident worker 处于 `IDLE` 时 MUST NOT 计费，但 MUST 保留绑定的 MIG UUID/硬件实例，直到被驱逐或 TTL 到期。
- `ZG-RES-002`：`IDLE` 超过 `resident_ttl`（默认 120s，可配置）MUST 被 Node Agent 终止并释放 GPU。
- `ZG-RES-003`：Scheduler 需要把 GPU 分配给其他 Space 时，MUST 先驱逐 resident worker；驱逐完成前不得把同一 GPU 授予新租约。
- `ZG-RES-004`：resident worker 的 `IDLE → BUSY` 由 `/schedule` 的 reuse grant 触发；服务端 MUST 用 `grant_id` 记录本次复用，便于审计。
- `ZG-RES-005`：resident worker `DEAD` 后 MUST 清理 offload 文件、共享内存、UDS、子进程，并允许 GPU 重新分配。

### 5.5 配额窗口

- `scope_id`：已认证用户为 `principal_id`；匿名为 `space_id`（官方客户端无 token 时的错误是 “Space app has reached its GPU limit”，文档称 shared pool）。
- 窗口从**首次 GPU 使用**开始，24 小时后重置；不是自然日 00:00。
- `base_secs`：anonymous 120、free 300、pro/team 2400、enterprise 3600。
- `reserved_secs` 是 `/schedule` 时的保守预留；最终按实际持有秒数结算，多退少补。
- `overquota_used_secs` 只对 pro/team/enterprise 生效，受 pending credits 上限约束。

要求：

- `ZG-QTA-001`：窗口 MUST 从首次 GPU 使用开始计时，24 小时后重置。
- `ZG-QTA-002`：窗口未使用时 `reset_at` 可为空；首次扣费后设置 `anchor_at` 和 `reset_at=anchor+24h`。
- `ZG-QTA-003`：匿名配额 MUST 以 Space 为共享池主体；可以叠加 IP 限流作为外层防滥用，但不得把匿名配额改成“每 IP 2 分钟”而破坏官方共享池语义。
- `ZG-QTA-004`：配额账本 MUST 持久化、幂等、可审计；Scheduler 重启后不得丢失已扣费记录。
---

## 6. Device API 规范（L1/L2 核心）

> 本章以 `spaces==0.52.0.dev5` 的 `spaces/zero/{client,api,utils}.py` 为权威实现（E1）。  
> HF 未在 `hub-docs` 中完整公开 Device API 的 REST 细节；任何与本规范不一致的“官方文档”都应视为文档缺口，而不是实现依据。  
> 升级 `spaces` 版本时，必须重跑附录 F 的 Conformance Harness，并逐条更新本章。

### 6.1 通用约定

#### 6.1.1 客户端实际行为

官方 `spaces.zero.client.api_client()`（E1）：

```python
httpx.Client(
    base_url=Config.zero_device_api_url,
    timeout=60,
    verify=False,
)
```

由此得到以下**不可假设**的事实：

- 官方客户端**不校验证书**（`verify=False`）。Strict Mode 的安全边界不能依赖客户端 TLS 校验；必须使用回环/UDS sidecar 或受信网络。
- 每个请求的超时是 60 秒；SSE 的 ping 间隔必须显著小于 60 秒（建议 10–15 秒）。
- `base_url` 可以是 `http://127.0.0.1:18080`、`http://unix:/...`（如果 httpx 版本支持）或 `https://...`；sidecar 必须支持至少 HTTP over loopback。
- 客户端不会发送 `Authorization: Bearer`；认证信息在 `token` 查询参数和/或 `X-IP-Token` 请求头。
- 客户端不会发送 `X-Request-Id`；不要依赖它做幂等。
- 客户端不会重试 `/allow`、`/release`、`/queue-size`；只对 `/startup-report` 的 404 和 `/schedule` 的 `RemoteProtocolError` 有特殊处理。

#### 6.1.2 URL 与参数

- Base URL：`SPACES_ZERO_DEVICE_API_URL`。
- 参数命名：**必须使用官方 camelCase**，不得改成 snake_case。
- 查询参数由 `httpx` 编码；`bool` 序列化为 `true`/`false`（小写）。
- 官方客户端发送的 `enableQueue` 始终为 `true`；`tokenVersion` 始终为 `2`（`client.schedule()` 显式传 2，尽管 `APIClient.schedule()` 的默认值是 1）。
- `durationSeconds` 只在非 `None` 时发送；官方客户端**总是发送**（`get_duration_seconds()` 在 `duration=None` 时返回 60，再经 `round()`）。
- `gpuSize` 只在非 `None` 时发送；`size=None` 时**不发送**，服务端 MUST 按默认 `large` 处理。注意：即使客户端内部的 `default_gpu_size()` 因 `xlarge_threshold` 返回 `xlarge`，`api_client().schedule()` 收到的仍是原始的 `gpu_size=None`，因此请求不会携带 `gpuSize=xlarge`；该内部值只影响 `durationSeconds` 是否乘 `duration_factor`。
- `token` 只在非 `None` 时发送；匿名请求不发送。
- `cgroupPath` 总是发送；官方 `utils.self_cgroup_device_path()` 可能因 `/proc/self/cgroup` 格式不符而本地抛错（见 7.2）。

#### 6.1.3 响应头枚举（必须逐字匹配）

| Header | 允许值 | 客户端解析 |
|---|---|---|
| `X-Authenticated` | `regular` \| `pro`；匿名省略 | `ScheduleMetadata.auth`，pydantic `Literal['regular','pro']` |
| `X-Queuing-Reason` | `node` \| `concurrency`；立即获批可省略 | `ScheduleMetadata.queuing_reason` |
| `X-Approve-Result` | `approved` \| `runs-exceeded` \| `quota-exceeded` \| `illegal-duration` \| `pending-overquota-exceeded` | `ScheduleMetadata.approve_result` |

**关键**：`ScheduleMetadata` 是 pydantic 模型，`Literal` 会校验。服务端返回 `X-Authenticated: free`、`X-Queuing-Reason: space`、`X-Approve-Result: ok` 等非法值会让客户端直接抛 `ValidationError`，而不是进入业务错误分支。  
- `X-Authenticated` 的映射：free → `regular`；pro/team/enterprise → `pro`；anonymous → 省略。  
- 不要返回空字符串；省略比空值安全。

#### 6.1.4 `Content-Type` 的硬性要求

`APIClient.schedule()` 在状态码为 200 或 429 时会直接访问：

```python
if "text/event-stream" in res.headers['content-type']:
```

如果响应缺少 `Content-Type`，官方客户端会抛 `KeyError`，而不是可读错误。因此：

- 所有 200/429 响应 MUST 带 `Content-Type`。
- 立即获批 JSON：`application/json`。
- 排队 SSE：`text/event-stream`（可以带 `; charset=utf-8`）。
- 429 JSON：`application/json`；**不得**带 `text/event-stream`，否则客户端会把它当队列流解析。
- 非 200/429 的错误响应不强制 `Content-Type`，但建议 `application/json` 便于排障。

#### 6.1.5 官方调用序列

```text
POST /startup-report
POST /schedule?cgroupPath=...&taskId=...&enableQueue=true&tokenVersion=2&durationSeconds=...&gpuSize=...&token=...
  ├─ 200 application/json  → ScheduleResponse
  ├─ 200 text/event-stream → ping / failed / succeeded
  └─ 429 application/json  → QuotaInfos
POST /allow?allowToken=...&pid=...
POST /release?allowToken=...&fail=false
GET  /queue-size
```

#### 6.1.6 `taskId` 的真实语义（重要）

官方 `wrappers.py`：

```python
task_id = id(task)
```

`task` 是**被装饰的函数对象**，不是一次调用。因此：

- 同一函数的并发调用会发送相同的 `taskId`。
- 不同函数即使同一请求也可能有不同 `taskId`。
- 服务端 **MUST NOT** 把 `taskId` 当作幂等键、调用 ID 或去重键；否则会把并发调用误判为重复。
- 幂等/审计使用服务端生成的 `grant_id`；客户端没有提供调用级 ID。
- 官方客户端在 `RemoteProtocolError` 时重试 `/schedule`，会复用同一个 `taskId` 和 `duration`，但显式 `gpuSize` 会丢失，回退到 `default_gpu_size()`（通常返回 `None`，请求省略 `gpuSize`，服务端按 `large` 处理；若启动打包超过 `xlarge_threshold` 则返回 `xlarge`，**只影响时长因子计算**，请求仍不带 `gpuSize`，见 6.3.9）；服务端必须把重试当成新请求，并回收第一次的 orphan grant。

#### 6.1.7 错误响应体

官方客户端对非 200/429 主要看状态码，不解析 body。但人类排障需要稳定错误码。建议：

```json
{
  "error": "quota_exceeded",
  "code": "quota_exceeded",
  "message": "Requested 90s, only 5s left",
  "trace_id": "..."
}
```

要求：

- `ZG-API-001`：所有错误响应 SHOULD 带 `trace_id`；不得包含 token、secret、用户输入。
- `ZG-API-002`：429 的 body MUST 是合法 `QuotaInfos` JSON，不能是上面的通用错误对象；因为官方客户端会直接 `QuotaInfos(**res.json())`。
- `ZG-API-003`：200 JSON 的 body MUST 是合法 `ScheduleResponse`；不得包裹 `{"data": ...}`。
- `ZG-API-004`：SSE 的 `succeeded` data MUST 是合法 `ScheduleResponse`；不得是 `{"data": ...}`。
- `ZG-API-005`：不得用 HTTP 202/307/308 代替 200；官方客户端只接受 200/429，其他状态会进入错误分支。

---

### 6.2 `POST /startup-report`

**用途**：Space 运行时在 ASGI lifespan startup 阶段向调度器报到，证明“应用已启动、可以接单”。

**请求**：

```http
POST /startup-report
```

无 body、无查询参数、无 `Authorization`。身份由 sidecar mTLS/工作负载身份或网关注入。

**官方客户端行为（E1）**：

```python
retries, max_retries = 0, 2
while (status := client.startup_report()) is httpx.codes.NOT_FOUND:
    time.sleep(1)
    if (retries := retries + 1) > max_retries:
        raise RuntimeError("Error while initializing ZeroGPU: NotFound")
if status is not httpx.codes.OK:
    raise RuntimeError("Error while initializing ZeroGPU: Unknown")
```

精确语义：

- 404：最多 3 次调用（初始 + 2 次重试），每次重试前 `sleep(1)`；第 3 次仍 404 后再睡 1 秒，抛 `NotFound`。
- 任何非 200 且非 404 的状态（包括 401/403/409/500）：**不重试**，立即抛 `Unknown`。
- 200：成功，继续启动。
- 客户端不读取 body；body 可为空。

| 状态码 | 含义 | 客户端行为 |
|---|---|---|
| `200` | 已注册/已就绪 | 继续启动 |
| `404` | Space 尚未注册/尚未分配 | 重试 2 次；仍 404 则 `RuntimeError("...NotFound")` |
| `401/403` | 身份无效 | 立即 `RuntimeError("...Unknown")`，记录审计 |
| `409` | Space 状态不允许（PAUSED/STOPPED） | 立即失败 |
| `5xx` | 控制面故障 | 立即失败；不得静默降级为“无 GPU 模式” |

**要求**：

- `ZG-API-010`：`/startup-report` MUST 幂等；同一 Space revision 重复调用返回 200。
- `ZG-API-011`：MUST 将 Space 从 `APP_STARTING` 推进到 `RUNNING`，并记录 `runtime_started_at`。
- `ZG-API-012`：MUST 绑定调用者身份到 `space_id`；不能仅凭 `cgroupPath` 或源 IP 信任。
- `ZG-API-013`：如果 Space 配置为 ZeroGPU 但节点没有可用 GPU profile，SHOULD 返回 409 并给出可读原因，而不是让应用启动后每次调度都失败。
- `ZG-API-014`：`/startup-report` MUST 在 `torch.pack()` 完成之后调用；服务端不得在收到 report 前授予任何租约。
- `ZG-API-015`：如果 Space 在 `startup-report` 之前崩溃，服务端 MUST 在 `startup_timeout`（建议 10 分钟）后把 revision 标记为 `RUNTIME_ERROR`，不得无限 `APP_STARTING`。

---

### 6.3 `POST /schedule`

**用途**：为一个 `@spaces.GPU` 调用申请 GPU；立即成功返回 JSON，需要排队返回 SSE。

#### 6.3.1 请求

```http
POST /schedule?cgroupPath=%2Fkubepods%2F...&taskId=140234&enableQueue=true&tokenVersion=2&durationSeconds=90&gpuSize=large&token=<X-IP-Token>
```

| 参数 | 类型 | 必填 | 官方行为（E1） | 服务端要求 |
|---|---|---|---|---|
| `cgroupPath` | string | 是 | `utils.self_cgroup_device_path()` | MUST 校验格式；allow 时用真实 `/proc/<pid>/cgroup` 复核 |
| `taskId` | int64 | 是 | `id(task)`，函数级 | 只作提示/审计；**禁止**当幂等键 |
| `enableQueue` | bool | 是 | 客户端始终 `true` | `false` 返回 400；不支持绕过队列 |
| `tokenVersion` | int | 是 | 客户端传 `2` | 非 `2` 返回 400 |
| `durationSeconds` | int | 否 | 客户端已乘 `duration_factor` 并 `round()` | MUST 为正整数；0/负数按 6.3.7 处理 |
| `gpuSize` | string | 否 | `large`（默认）或 `xlarge`；`None` 时不发送 | 缺省/`large` → 1 half-slice；`xlarge` → 2；其他 400 |
| `token` | string | 否 | `X-IP-Token` 原样；无 token 走匿名 | 可为 JWT 或 opaque；验证失败按 6.3.8 回退 |

**请求头（可选）**：

```http
X-IP-Token: <jwt 或 opaque>
```

官方客户端只从 Gradio 请求上下文读取 `x-ip-token`（小写）并把它作为 `token` 查询参数；它不会主动设置同名请求头。因此服务端应：

- 优先使用 `token` 查询参数；
- 也接受 `X-IP-Token` 请求头，便于反向代理；
- 两者同时存在且不一致时，返回 400 并审计（防止代理层混淆）。

#### 6.3.2 `durationSeconds` 的精确计算

官方 `client.get_duration_seconds()`（E1）：

```python
gpu_size = gpu_size if gpu_size is not None else default_gpu_size()
duration_seconds = duration.seconds if duration is not None else 60
if gpu_size != 'xlarge':
    duration_seconds *= zerogpu_config['duration_factor']
return duration_seconds
```

调用处：

```python
duration_seconds=round(duration_seconds)
```

关键点：

1. **默认 60 秒**，不是 30。
2. `duration` 在 `wrappers.process_duration()` 中转换：`int`/`float` → `timedelta(seconds=duration)`；`timedelta` 原样。
3. 使用 `timedelta.seconds`，**不是** `total_seconds()`：
   - 负数 `timedelta(seconds=-1)` 的 `.seconds` 是 `86399`；
   - 超过 24 小时的 `timedelta` 只取模 24h 的余数；
   - 微秒被丢弃（`timedelta(seconds=1.9).seconds == 1`）。
4. `duration_factor` 只对**非 xlarge**生效；RTX Pro 6000 配置为 `1.5`，H200 配置为 `1.0`。
5. `round()` 是 Python 的银行家舍入（`.5` 到偶数）：
   - 60 × 1.5 = 90.0 → `90`
   - 45 × 1.5 = 67.5 → `68`
   - 1 × 1.5 = 1.5 → `2`
   - 3 × 1.5 = 4.5 → `4`
   - 129598.5 → `129598`
6. `duration=None` 且 `size=None` 时，`default_gpu_size()` 可能是 `xlarge`（启动打包超过阈值）；此时不乘 `duration_factor`。
7. 服务端收到的是**整数**；不要再乘 `duration_factor`，也不要假设它是实际运行时长。

**要求**：

- `ZG-API-020`：服务端 MUST 把 `durationSeconds` 解释为“客户端允许的最大 GPU 运行时长（已含半卡补偿）”，不是最终计费秒数。
- `ZG-API-021`：服务端 MUST NOT 再次乘 `duration_factor`；重复乘会导致 2.25× 误差。
- `ZG-API-022`：服务端 MUST 接受 `durationSeconds` 为 JSON 整数；拒绝浮点/字符串（400）。
- `ZG-API-023`：`durationSeconds <= 0` MUST 返回 429 + `wait < 0` + `X-Approve-Result: illegal-duration`，让官方客户端抛 `ZeroGPUIllegalDuration`，而不是通用 `RuntimeError`。
- `ZG-API-024`：`durationSeconds > max_duration_seconds` MUST 按 `illegal-duration` 处理；默认上限见 8.4（产品决策，建议 120s，可配置）。

#### 6.3.3 响应 A：立即获批（200 JSON）

```http
HTTP/1.1 200 OK
Content-Type: application/json
X-Authenticated: regular
X-Approve-Result: approved

{"idle":true,"nvidiaIndex":0,"nvidiaUUID":"MIG-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx","allowToken":"zt_lease_7f3c..."}
```

字段语义（E1）：

| 字段 | 类型 | 含义 |
|---|---|---|
| `idle` | bool | 该 GPU 当前没有其他活跃任务；客户端可复用 resident worker。`false` 时客户端新建 worker |
| `nvidiaIndex` | int | 逻辑 GPU/MIG 索引，作为客户端 `workers` 字典键 |
| `nvidiaUUID` | str | 真实 GPU/MIG UUID；子进程用它设置 `CUDA_VISIBLE_DEVICES` |
| `allowToken` | str | 租约令牌，交给 `/allow` 和 `/release` |

**`idle` 的精确语义**：

- `idle=true` 只表示“GPU 当前空闲，且该 Space 的 resident worker（如果有）可以复用”。
- 如果该 Space 没有 resident worker，`idle=true` 仍然无害；客户端会新建 worker 并调用 `/allow`。
- `idle=false` 时，客户端会新建 worker 并调用 `/allow`；旧的 worker 被 `workers.pop()` 丢弃，不会复用。
- 服务端 MUST NOT 对“已有其他 Space 活跃租约”的 GPU 返回 `idle=true`。
- 服务端 SHOULD 在“同一 Space 的 resident worker 仍存活且空闲”时返回 `idle=true`，否则官方客户端每次都会 fork 新 worker，模型内存复用失效。

#### 6.3.4 响应 B：排队（200 SSE）

```http
HTTP/1.1 200 OK
Content-Type: text/event-stream
Cache-Control: no-cache
Connection: keep-alive
X-Accel-Buffering: no
X-Queuing-Reason: node
X-Approve-Result: approved
```

事件格式（E1）：

```text
event: ping

event: failed

event: succeeded
data: {"idle":true,"nvidiaIndex":0,"nvidiaUUID":"MIG-...","allowToken":"zt_lease_..."}

```

解析器 `sse_parse()` 的精确行为：

```python
event, *data = text.strip().splitlines()
assert event.startswith('event:')
event = event[6:].strip()
if event in ('ping', 'failed'):
    return QueueEvent(event=event)
assert event == 'succeeded'
(data,) = data
assert data.startswith('data:')
data = data[5:].strip()
return QueueEvent(event=event, data=ScheduleResponse.parse_raw(data))
```

由此得到**硬性 framing 规则**：

1. 每个 `iter_text()` chunk 必须恰好包含一个完整事件。
2. `ping`/`failed` 事件本规范要求只发送 `event:` 一行；**不得**带 `data:` 行。官方解析器会忽略这两类事件的额外行，但多行会增大 chunk 边界歧义，Strict Mode 禁止。
3. `succeeded` 事件必须恰好有 `event: succeeded` + 一行 `data: {...}`；不能多行，不能有 `id:`、`retry:`、注释行。
4. 事件之间用空行分隔；chunk 末尾的空白会被 `strip()` 忽略。
5. 不能把两个事件放在同一个 chunk：
   - `event: ping\n\nevent: succeeded\ndata: {...}` → 解析器只返回 `ping`，**静默丢弃 succeeded**；
   - 客户端会一直等待，直到 60 秒超时或连接断开。
6. 不能把一个事件拆成多个 chunk：解析器会在第一个不完整 chunk 上 `assert` 失败，客户端抛 `AssertionError`，不是可读错误。

**服务端输出纪律（必须同时满足）**：

- 使用 HTTP/1.1 chunked transfer；每个事件一次 `write()` + `flush()`。
- 禁用响应压缩（`Content-Encoding` 不得为 gzip/br/zstd）；压缩会改变 chunk 边界。
- 禁用代理缓冲：`X-Accel-Buffering: no`、`Cache-Control: no-cache`。
- 设置 `TCP_NODELAY`；不要在事件之间做 Nagle 合并。
- 事件之间至少间隔 10ms（建议 50ms），降低内核/代理合并概率。
- `ping` 间隔 10–15 秒；必须小于客户端 60 秒超时。
- 队列超时 60 秒；从进入队列开始计时，不是从 HTTP 连接建立开始。
- 客户端断开后 MUST 取消排队；如果 `succeeded` 已生成但客户端断开，租约进入 orphan 回收（见 6.3.9）。

**重复 `succeeded` 缓解（SHOULD）**：

由于官方客户端按 chunk 解析，网络层仍可能把 `ping` 和 `succeeded` 合并。为降低“succeeded 被 ping 吞掉”的概率：

- 服务端在 grant 后，可以每 100ms 重发同一个 `succeeded` 事件，最多 2 秒，直到写失败/客户端关闭。
- 重复事件必须使用**同一个** `allowToken` 和 `grant_id`；不得生成多个租约。
- 客户端收到第一个 `succeeded` 就返回；后续写入会因连接关闭而失败，服务端忽略 `BrokenPipe`。
- 这不是官方协议的一部分，而是服务端对官方解析器缺陷的兼容缓解；不得改变事件格式。

#### 6.3.5 响应 C：配额/时长错误（429）

```http
HTTP/1.1 429 Too Many Requests
Content-Type: application/json
X-Authenticated: regular
X-Approve-Result: quota-exceeded

{"left":5,"wait":18.5}
```

`QuotaInfos` 模型（E1）：

```python
class QuotaInfos(BaseModel):
    left: int
    wait: timedelta
```

硬性要求：

- `left` MUST 是整数（JSON number，不带小数）。pydantic v2 会接受 `5.0` 但拒绝 `5.5`，v1 会做强制转换；为避免跨版本差异，服务端必须直接发整数。
- `wait` 推荐返回数字秒（JSON number，可为负浮点）；pydantic v1/v2 都接受 int/float/ISO 8601 duration。
- `wait` 为负时，客户端抛 `ZeroGPUIllegalDuration`。
- `wait == 0` 且已认证时，客户端抛 `ZeroGPUQuotaExceeded`，消息为 “You have exceeded your ZeroGPU runs limit”。
- `wait > 0` 且已认证时，客户端抛 `ZeroGPUQuotaExceeded`，消息包含 `requested vs left` 和 `Try again in {wait}`。
- 无 token 时，无论 `wait` 为何，客户端抛 “Space app has reached its GPU limit”。
- `X-Approve-Result: pending-overquota-exceeded` 优先于 `wait` 分支，客户端抛 `ZeroGPUPendingCreditsExceeded`。

**客户端分支顺序（必须按此设计响应）**：

```text
1. X-Approve-Result == pending-overquota-exceeded → PendingCreditsExceeded
2. wait < 0 → IllegalDuration
3. token is None → QuotaExceeded("Space app has reached its GPU limit")
4. wait == 0 → QuotaExceeded("runs limit")
5. wait > 0 → QuotaExceeded("requested vs left, try again in wait")
```

**`requested` 的显示公式（E1）**：

```python
requested = round(duration_seconds)          # duration_seconds 已含 duration_factor
requested *= 2 if gpu_size == 'xlarge' else 1
```

所以 `large` 请求 60s → 客户端显示 `90s requested`；`xlarge` 请求 60s → 显示 `120s requested`。

**`X-Approve-Result` 与场景映射**：

| 场景 | HTTP | `wait` | `X-Approve-Result` | 客户端异常 |
|---|---|---:|---|---|
| 配额不足 | 429 | > 0 | `quota-exceeded` | `ZeroGPUQuotaExceeded` |
| runs 限制 | 429 | 0 | `runs-exceeded` | `ZeroGPUQuotaExceeded` |
| 时长非法/超上限 | 429 | < 0 | `illegal-duration` | `ZeroGPUIllegalDuration` |
| 挂起 overquota 超限 | 429 | 任意 | `pending-overquota-exceeded` | `ZeroGPUPendingCreditsExceeded` |
| 匿名共享池耗尽 | 429 | 任意 | `quota-exceeded` | `ZeroGPUQuotaExceeded`（Space app 文案） |

#### 6.3.6 响应 D：其他状态码

| 状态码 | 含义 | 官方客户端行为（E1） |
|---|---|---|
| `400` | 参数非法（tokenVersion、gpuSize、duration 格式） | `RuntimeError("ZeroGPU API /schedule error: 400 (Bad Request)")` |
| `401` | 代理 token 过期/签名无效，且边缘拒绝回退 | `ZeroGPUClientError("Expired ZeroGPU proxy token")` |
| `404` | Space 未注册/已删除 | 通用 `RuntimeError` |
| `409` | 同一请求正在处理/状态冲突 | 通用 `RuntimeError`；客户端不会自动重试 |
| `429` | 配额/时长/挂起超额 | 见 6.3.5 |
| `503` | 无可用 GPU（非排队模式/节点全忙） | `ZeroGPUClientError("No GPU was available")` |
| 其他 `4xx/5xx` | 内部错误 | 通用 `RuntimeError`，包含状态码和 reason phrase |

**注意**：

- `503` 只适用于 `enableQueue=false` 或明确的“不排队”路径；官方客户端始终 `enableQueue=true`，所以正常应使用 SSE `failed` 而不是 503。
- `401` 应尽量少用：如果 token 无效但可以回退匿名，优先回退匿名（省略 `X-Authenticated`），不要让整个请求失败。官方客户端会打印 “Falling back to IP-based quotas”。
- `409` 对 `/schedule` 不是可重试信号；客户端不会自动重试，用户会看到错误。需要幂等时用 200 + 同一 grant。

#### 6.3.7 `durationSeconds` 边界

| 输入 | 客户端发送 | 服务端建议 |
|---|---:|---|
| `duration=None` | 60（large → 90） | 正常 |
| `duration=45` large | 68 | 正常 |
| `duration=45` xlarge | 45 | 正常 |
| `duration=0` | 0 | 429 + `wait=-1` + `illegal-duration` |
| `duration=-1`（int） | `timedelta(seconds=-1).seconds=86399` → large 129598（round） | 按超上限处理；这是官方 `.seconds` 怪癖，不要试图“修正” |
| `duration=timedelta(days=1, seconds=5)` | 5（large → 8） | 只取模 24h；按 8 秒处理 |
| `duration=1.9` | `timedelta(seconds=1.9).seconds=1` → large 2 | 按 2 秒处理 |
| `duration=True` | `timedelta(seconds=True).seconds=1` → large 2 | 不特殊处理 |

**要求**：

- `ZG-API-025`：服务端 MUST NOT 试图“修正” `.seconds` 的回绕；它必须按客户端发送的整数处理，否则与官方客户端显示不一致。
- `ZG-API-026`：服务端 SHOULD 记录原始 `durationSeconds` 和 `gpuSize`，便于排查 `duration_factor` 配置错误。

#### 6.3.8 token 处理与回退

官方客户端：

- 从 Gradio 请求头 `x-ip-token` 读取 token；
- 尝试 base64 解码 JWT payload；失败只 warning，不阻止请求；
- 如果 payload 有 `error` 字段，warning “Falling back to IP-based quotas ({token_error})”；
- 仍然把 token 作为 `token` 查询参数发送。

服务端要求：

- `ZG-API-027`：token 可以是 JWT，也可以是 opaque token；不得假设一定能 base64 解码。
- `ZG-API-028`：JWT MUST 验证签名、`exp`、`nbf`（如有）、`aud`/`iss`（如有）；不得只解码 payload。
- `ZG-API-029`：token 无效/过期时，SHOULD 回退匿名配额，省略 `X-Authenticated`，并记录 `token_fallback` 指标；只有在边缘明确要求拒绝时才返回 401。
- `ZG-API-030`：token 有效但用户无权益时，不得授予已认证配额；按匿名或 429 处理。
- `ZG-API-031`：服务端 MUST NOT 把 token 写入 URL 访问日志；查询参数中的 token 必须在日志中脱敏。

#### 6.3.9 SSE 断连、重试与 orphan

官方客户端在 `next(res)` 抛 `httpx.RemoteProtocolError` 时：

```python
if not _first_attempt:
    raise RuntimeError("Error while re-trying after queue disconnect")
return schedule(task_id, duration, _first_attempt=False)
```

注意：递归重试**没有传 `gpu_size`**，所以第二次请求不会携带显式 `gpuSize`，而是回退 `default_gpu_size()`。通常它返回 `None`，请求省略 `gpuSize`，服务端按 `large` 处理；但若启动打包超过 `xlarge_threshold`，`default_gpu_size()` 返回 `xlarge`，此时时长不会再乘 `duration_factor`。这是官方客户端的 bug/怪癖，服务端无法修复，只能：

- 第一次请求如果已经 grant，必须视为 orphan，在 `allow_ttl` 后回收；
- 第二次请求按新的 `gpuSize`（可能是 large）重新排队；
- 不要因为 `taskId` 相同就复用第一次的 xlarge grant。

**要求**：

- `ZG-API-032`：SSE 连接断开后，服务端 MUST 取消排队；如果已经 grant，MUST 标记 orphan，并在 `allow_ttl`（默认 60s）后释放/退配额。
- `ZG-API-033`：服务端 MUST NOT 用 `taskId` 关联两次请求；只使用服务端 `grant_id`。
- `ZG-API-034`：如果客户端在 `succeeded` 后断开，官方客户端会尝试 `release(event.data.allowToken)`；服务端 MUST 接受该 release 并幂等处理。
- `ZG-API-035`：服务端 SHOULD 在 SSE 响应中定期发送 `ping`；如果 60 秒内没有任何事件，客户端可能超时/断开。

#### 6.3.10 `/schedule` 要求汇总

- `ZG-API-040`：`/schedule` MUST 在 GPU 可用且无需排队时返回 200 JSON；需要排队时 MUST 返回 200 SSE，不能返回 202/长轮询。
- `ZG-API-041`：SSE 连接断开时，服务端 MUST 取消排队；如果已产生租约但客户端未收到，MUST 在 `allow_ttl` 后回收。
- `ZG-API-042`：队列超时默认 60s；超时 MUST 发送 `event: failed`，并释放预留。
- `ZG-API-043`：`X-Approve-Result`、`X-Authenticated`、`X-Queuing-Reason` MUST 与 6.1.3 一致；不得用 body 字段替代（官方客户端只读头）。
- `ZG-API-044`：同一个 `(space_id, task_id)` 在 30s 内重复请求 MUST NOT 被自动幂等；`task_id` 不是调用 ID。需要幂等时使用 `grant_id` 或显式客户端请求 ID（官方客户端不发送）。
- `ZG-API-045`：`durationSeconds` 必须为正整数；`0`/负数/非有限值 → 429 + `wait<0`（按官方客户端可读性优先），或 400（仅在明确不支持时）。
- `ZG-API-046`：`gpuSize=xlarge` 时，服务端 MUST 按 2× 配额预留，并记录 `quota_multiplier=2`。
- `ZG-API-047`：Strict Mode 下，官方客户端发送的 `durationSeconds` 已乘过 profile 的 `duration_factor`（RTX Pro 6000 的 `large` 为 1.5，`xlarge` 为 1.0）；服务端 MUST NOT 再次乘 `1.5`。
- `ZG-API-048`：`token` 存在但签名无效/过期/无权益时，服务端 MUST NOT 授予已认证配额；SHOULD 回退匿名并省略 `X-Authenticated`。
- `ZG-API-049`：所有 200/429 响应 MUST 带 `Content-Type`；缺失会导致客户端 `KeyError`。
- `ZG-API-050`：`X-Authenticated` 的 team/enterprise 映射为 `pro`；不得返回 `team`/`enterprise`（不在 Literal 中）。
- `ZG-API-051`：SSE 必须每个事件单独 chunk + flush；不得压缩；不得把多个事件合并到一个 chunk。
- `ZG-API-052`：`succeeded` SHOULD 重复发送（同一 token）以缓解 chunk 合并；重复不得产生多个租约。
- `ZG-API-053`：`idle` MUST 准确反映 resident worker 可复用性；不得为了“让客户端新建 worker”而随意返回 false（会破坏模型复用）。
- `ZG-API-054`：服务端 MUST 为每次 grant 生成不可猜测的 `allowToken`；不得使用 `taskId` 或函数名派生。
- `ZG-API-055`：SSE MUST NOT 发送空 chunk 或纯空白 chunk；前者会提前结束 `sse_stream()`，后者会触发 `sse_parse()` 解包异常。

---

### 6.4 `POST /allow`

**用途**：fork 出来的子进程在真正使用 GPU 前，把租约绑定到自己的 PID。

**请求**：

```http
POST /allow?allowToken=zt_lease_...&pid=12345
```

官方客户端：

```python
pid = os.getpid()
assert pid != 1, "Allowing PID 1 on ZeroGPU will end up killing your Space"
assert api_client().allow(allow_token=allow_token, pid=pid) is httpx.codes.OK
```

因此：

- `/allow` 必须**恰好返回 200**；201/202/204 都会触发 `AssertionError`。
- 客户端在子进程内调用，`pid` 是 fork 后的子进程 PID。
- 父进程不会代替子进程 allow。
- 官方客户端自身拒绝 PID 1；服务端也必须拒绝，不能依赖客户端。

| 状态码 | 含义 | 客户端行为 |
|---|---|---|
| `200` | 绑定成功，租约进入 `RUNNING`，开始计费 | 继续 `torch.unpatch/init/move` |
| `400` | 缺少参数/pid 非法 | `AssertionError`（assert 失败）→ 任务异常 |
| `403` | PID=1、PID 不属于该 Space cgroup、UID 不匹配 | `AssertionError` → 任务异常 |
| `404` | token 不存在/已过期/已释放 | `AssertionError` → 任务异常 |
| `409` | token 已绑定其他 PID，或状态不是 `ADMITTED` | `AssertionError` → 任务异常 |
| `410` | token 已过期（可用 404 替代，但需文档化） | `AssertionError` → 任务异常 |

**要求**：

- `ZG-API-060`：MUST 拒绝 `pid == 1`；返回 403，并记录安全审计。
- `ZG-API-061`：MUST 读取 `/proc/<pid>/cgroup`（或等价容器元数据），验证 PID 属于 `cgroupPath` 对应的 Space；不匹配返回 403。
- `ZG-API-062`：MUST 验证调用来自该 Space 的 sidecar/工作负载身份；仅有 allowToken 不足以允许任意进程。
- `ZG-API-063`：`allow` 成功后 MUST 记录 `allowed_at`、`pid`、`gpu_uuid`，并启动计费时钟。
- `ZG-API-064`：`allow` 之前，租约指定的 GPU MUST NOT 作为可用 CUDA 设备暴露给 Space；设备节点如存在，必须由 cgroup/运行时限制访问。`allow` 之后只暴露租约指定的 GPU/MIG UUID。
- `ZG-API-065`：同一 token 同一 PID 的重复 allow 在 TTL 内 SHOULD 幂等 200；不同 PID MUST 409。
- `ZG-API-066`：复用授权（`allow_required=false`）不会收到 `/allow`；服务端 MUST 在 `/schedule` 时直接把该 grant 视为 `RUNNING`，不得等待 allow 直到超时。
- `ZG-API-067`：`allow` 成功后，Node Agent MUST 确认 `nvidiaUUID` 仍属于该节点/租约；如果 UUID 变化（节点重启/MIG 重建），返回 409 并释放预留。

---

### 6.5 `POST /release`

**用途**：任务结束（成功/失败）后释放 GPU。

**请求**：

```http
POST /release?allowToken=zt_lease_...&fail=false
```

官方客户端：

```python
res = api_client().release(allow_token=allow_token, fail=fail)
if res is httpx.codes.NO_CONTENT:  # 204
    warnings.warn("GPU device not used", RuntimeWarning)
    return None
if res is httpx.codes.NOT_FOUND:   # 404
    if not allow_404:
        warnings.warn("ZeroGPU API /release warning: 404 Not Found")
    return None
if httpx.codes.is_success(res):
    return None
raise RuntimeError(f"ZeroGPU API /release error: {res} ({reason})")
```

因此：

| 状态码 | 含义 | 客户端行为 |
|---|---|---|
| `200` | 已释放并计费 | 正常返回 |
| `204` | 非复用租约从未使用（未 allow） | 警告 “GPU device not used”；返回 None |
| `404` | token 未知/已过期 | 仅在 `allow_404=true` 时静默；否则 warning；返回 None |
| `409` | 状态冲突（如已释放） | **抛 `RuntimeError`**，即使任务已经成功 |
| 其他 `2xx` | 已释放 | 正常返回 |
| 其他 `4xx/5xx` | 内部错误 | 抛 `RuntimeError` |

**要求**：

- `ZG-API-070`：`release` MUST 幂等；重复释放不得重复扣费。重复释放建议返回 200（已完成），不要返回 409。
- `ZG-API-071`：**非复用租约**（`allow_required=true`）从未 allow MUST 返回 204，且不扣配额、不记 GPU 使用；**不得**因为“当前没有 resident worker”就把复用授权误判为 204。
- `ZG-API-072`：已 allow 的租约 MUST 按实际 GPU 持有时间计费（见第 8 章），即使 `fail=true`。
- `ZG-API-073`：`fail=true` MUST 记录任务失败原因/事件，但不改变计费规则；除非产品策略明确“失败不收费”，需配置化。
- `ZG-API-074`：释放后 MUST 清理 GPU 上的进程/显存/MIG 状态；下一个租约不得看到上一个租户的数据。
- `ZG-API-075`：如果 Space 进程崩溃，sidecar/Node Agent MUST 在租约 TTL 内自动 release/fail，并记录 orphan lease 指标。
- `ZG-API-076`：**复用授权**：`allow_required=false` 的 grant 在 `/release` 时 MUST 返回 200（不是 204），并按 `granted_at → released_at` 计费；即使 resident worker 在 release 前已死亡/被驱逐，也不得改为 204。否则每次 worker 复用都会打印 “GPU device not used”，且配额可能漏记。
- `ZG-API-077`：`release` 的 `fail` 参数 MUST 解析为布尔；`fail=1`/`fail=true`/`fail=false` 都应接受；非法值 400。
- `ZG-API-078`：`release` 不得要求 `pid`；官方客户端不发送。
- `ZG-API-079`：`release` 失败（5xx）时，客户端会抛 `RuntimeError`；服务端 SHOULD 让 release 尽量成功，把清理/对账放到异步任务。

---

### 6.6 `GET /queue-size`

**用途**：Gradio UI/监控读取队列长度。

官方客户端：

```python
res = self.client.get('/queue-size')
assert res.status_code == 200, res.status_code
size = res.json()
return size
```

响应：

```json
3
```

要求：

- `ZG-API-080`：Strict Mode MUST 返回裸 JSON number（整数或浮点），不得返回 `{"queue_size": 3}`、数组或字符串。
- `ZG-API-081`：状态码 MUST 为 200；非 200 会触发 `AssertionError`。
- `ZG-API-082`：返回值 SHOULD 包含该 Space 的 `node` + `concurrency` 等待任务总数；至少不能只返回全局节点队列而忽略 Space 并发队列。
- `ZG-API-083`：必须是无副作用、低延迟接口；不得触发调度。
- `ZG-API-084`：匿名/已认证请求都可调用；不得要求 token。

---

### 6.7 SSE 细节与断连

#### 6.7.1 网络与缓冲

- `Content-Type: text/event-stream`。
- 建议头：`Cache-Control: no-cache`、`Connection: keep-alive`、`X-Accel-Buffering: no`。
- 禁止 `Content-Encoding`（gzip/br/zstd）；压缩会合并/拆分 chunk。
- 每个事件单独 HTTP chunk；写后立即 flush。
- `TCP_NODELAY` 开启；事件间隔 ≥ 10ms。
- 反向代理必须关闭缓冲；否则 `iter_text()` 可能一次收到多个事件。

#### 6.7.2 心跳与超时

- 心跳：每 10–15 秒 `event: ping`；必须小于客户端 60 秒超时。
- 队列超时：默认 60 秒；从进入队列开始计时。
- 心跳不重置队列超时；它只防止 HTTP 连接空闲超时。
- 客户端在 `ping` 时检查 `ctx.disconnected()`；如果页面关闭，客户端主动 `res.close()` 并抛 “Connection closed by visitor while queueing”。

#### 6.7.3 断连检测

- 服务端通过 TCP 关闭/心跳写失败感知。
- 客户端断开后 MUST 取消排队。
- 如果 `succeeded` 已生成但客户端断开：
  - 租约进入 `ADMITTED`，等待 `/allow`；
  - 超过 `allow_ttl` 未 allow，回收并退配额；
  - 如果客户端在断开前已经调用 `/release`，按 release 处理。

#### 6.7.4 事件内容

- 不允许在 SSE 中发送未转义的多行 JSON；`data:` 必须单行。
- 不允许发送空 chunk：`sse_stream()` 遇到 `len(text) == 0` 会 `break`，客户端随后抛 “Unexpected end of stream”。
- 不允许发送纯空白 chunk：`sse_parse()` 会因 `splitlines()` 为空而在解包时抛 `ValueError`。
- 不允许 `id:`、`retry:`、注释行（`:` 开头）。
- `failed` 事件不带 data；客户端只用它触发 `ZeroGPUQueueTimeout`。
- `succeeded` 事件的 data 必须是 `ScheduleResponse` JSON；字段类型必须正确。
- 如果服务端需要传递失败原因，写入日志/审计，不要塞进 SSE data（客户端不解析）。

---

### 6.8 Device API 错误码表

| HTTP | code | 场景 | 官方客户端表现 |
|---|---|---|---|
| 400 | `invalid_argument` | 参数缺失/非法 | 通用 `RuntimeError` |
| 401 | `proxy_token_expired` | X-IP-Token 过期/签名错，且边缘拒绝回退 | “Expired ZeroGPU proxy token” |
| 403 | `pid_not_allowed` | PID=1 / cgroup 不匹配 | allow assert/任务异常 |
| 404 | `space_not_found` | Space 未注册 | startup 重试/失败 |
| 404 | `lease_not_found` | allow/release token 未知 | release 可容忍；allow 任务异常 |
| 409 | `lease_conflict` | 重复/状态冲突 | schedule 通用错误；release 抛 `RuntimeError` |
| 410 | `lease_expired` | allow TTL 过期 | 任务中止 |
| 429 | `quota_exceeded` | 配额不足 | `ZeroGPUQuotaExceeded` |
| 429 | `illegal_duration` | 请求超过最大时长 | `ZeroGPUIllegalDuration` |
| 429 | `runs_exceeded` | 次数限制 | `ZeroGPUQuotaExceeded` |
| 429 | `pending_overquota_exceeded` | 挂起超额 | `ZeroGPUPendingCreditsExceeded` |
| 503 | `no_gpu_available` | 无可用 GPU（非队列） | `ZeroGPUClientError` |
| 504 | `scheduler_timeout` | 调度超时 | 通用 `RuntimeError`；建议改用 SSE failed |

---

### 6.9 Device API 兼容性检查清单

在进入第 7 章之前，L1 构建必须通过：

- [ ] 官方 `spaces` 客户端未修改，能 import 并连接 sidecar。
- [ ] `/startup-report` 200/404/500 三条路径与 6.2 一致。
- [ ] `/schedule` 200 JSON、200 SSE、429 四个分支、401、503 全部回放。
- [ ] `sse_parse()` 对每个事件 chunk 不抛异常。
- [ ] 多事件合并 chunk 的行为被记录（预期丢事件），并有重复 `succeeded` 缓解。
- [ ] `/allow` 恰好 200；PID 1/cgroup 不匹配被拒绝。
- [ ] `/release` 200/204/404/409 行为与 6.5 一致。
- [ ] `/queue-size` 返回裸数字。
- [ ] `X-Authenticated`/`X-Queuing-Reason`/`X-Approve-Result` 只出现允许值。
- [ ] 所有 200/429 都有 `Content-Type`。
- [ ] `taskId` 没有被当幂等键。
- [ ] `durationSeconds` 没有二次乘 `duration_factor`。
---

## 7. Space 运行时规范（L2 核心）

> 本章以 `spaces==0.52.0.dev5` 的 `spaces/zero/{decorator,wrappers,lifecycle,gradio,middleware,config}.py`、`spaces/zero/torch/*` 为权威实现（E1）。  
> L2 的关键不是“我们重新实现 CUDA 模拟”，而是**让官方包在正确的容器/文件系统/设备条件下运行**；任何自研替代都会破坏 C-Wire。

### 7.1 运行时镜像与依赖

Strict Mode 必须满足以下矩阵：

| 项 | 要求 | 证据 |
|---|---|---|
| SDK | Gradio 4+；官方当前仅支持 Gradio（Docker/Static 不支持 ZeroGPU） | E2 |
| Python | `3.10 – 3.14`；官方测试矩阵为 3.10.13 / 3.12.12 | E1/E2 |
| PyTorch | `2.8.0 – 2.13.0`；AOTInductor 需要 2.8+ | E2 |
| `spaces` 包 | pin `0.52.0.dev5` 或经验证的等效版本；不得自研同名包 | E1 |
| pydantic | `1.x` 与 `2.x` 都要通过；官方包声明 `pydantic>=1,<3` | E1 |
| CUDA | 与 PyTorch wheel 匹配；驱动由节点提供 | E1 |
| 应用入口 | `app.py` / `app_file`；`app_port` 默认 7860 | E2 |
| 模型加载 | 必须在模块顶层 `.to("cuda")` 可用（见 7.4） | E2 |
| cgroup | `/proc/self/cgroup` 必须可读，且有 `:devices:` 行（v1）或 `::` 行（v2） | E1 |
| GPU 信息 | `/proc/driver/nvidia/gpus/*/information` 必须可读，`Model:` 与 `configs.json` 匹配 | E1 |
| offload | `ZEROGPU_OFFLOAD_DIR` 所在文件系统必须支持 `O_DIRECT` | E1 |

**要求**：

- `ZG-RT-001`：Strict Mode MUST 使用官方 `spaces` 包；`import spaces` 必须解析到官方包，不得被 `python-sdk/zerotgpu` 覆盖。
- `ZG-RT-002`：`spaces` MUST 在任何真实 CUDA 初始化之前导入；如果检测到 CUDA 已初始化，官方包会抛 `RuntimeError(BAD_FORK_EXCEPTION_MESSAGE)`，平台 MUST 让启动失败而不是绕过。
- `ZG-RT-003`：Space 容器 MUST 以非 root、只读根文件系统、最小权限运行；用户代码不得访问宿主机 GPU 管理接口。
- `ZG-RT-004`：Space 的 `requirements.txt` / 依赖安装 MUST 可复现；镜像 digest 固定，禁止运行时任意 `pip install`（除非 dev mode 明确允许）。
- `ZG-RT-005`：镜像 MUST 同时提供 pydantic v1 与 v2 的测试变体；不能只测当前默认版本。
- `ZG-RT-006`：Gradio `<7.0.0.dev0` MUST 走官方 `spaces.zero.gradio.patch()`；Gradio `7+` MUST 使用带原生 ZeroGPU 集成的版本，或在应用入口显式调用 `spaces.startup()`（官方别名 `zerogpu_startup`）。不得假设 `7+` 会自动 patch。
- `ZG-RT-007`：`/proc/driver/nvidia/gpus` 必须以只读方式挂载，且 `Model:` 行精确匹配 `configs.json`；不得伪造为 H200 默认值。
- `ZG-RT-008`：`ZEROGPU_OFFLOAD_DIR` MUST 位于支持 `O_DIRECT` 的本地文件系统（ext4/xfs/overlayfs 等），不得使用 tmpfs；容量至少为“打包张量总大小 + 20% 缓冲”。

### 7.2 环境变量

官方 `spaces/config.py` 在 import 时读取环境变量（E1）。**import 之后再改环境变量无效**。

| 变量 | 默认 | 官方行为 | Strict Mode 要求 |
|---|---|---|---|
| `SPACES_ZERO_GPU` | unset | `1/t/true` → `Config.zero_gpu=True`，启用 ZeroGPU 模式 | MUST 为 `true` |
| `SPACES_ZERO_DEVICE_API_URL` | unset | ZeroGPU 模式下必须非空，否则 import 时 `AssertionError` | MUST 指向 sidecar |
| `ZEROGPU_V2` | `true` | `true` 使用 `torch/patching.py`；`false` 使用 legacy patching | SHOULD 为 `true` |
| `ZEROGPU_OFFLOAD_DIR` | `~/.zerogpu/tensors` | `torch.pack()` 的 O_DIRECT 目标 | MUST 在支持 O_DIRECT 的可写卷 |
| `ZEROGPU_MMAP_AUTOPRUNE_PATTERN` | `~/.cache/huggingface/hub/models--*/blobs/*` | `torch.pack()` 后清理匹配的 mmap 文件 | 可按模型缓存路径调整 |
| `ZEROGPU_PROC_SELF_CGROUP_PATH` | `/proc/self/cgroup` | `self_cgroup_device_path()` 读取 | 默认即可；容器必须可读 |
| `ZERO_GPU_PATCH_TORCH_DEVICE` | unset | 仅 legacy `patching_legacy.py` 使用 | Strict 不应依赖 |
| `ZEROGPU_CUDA_DEVICE_NAME` | `NVIDIA H200 MIG 3g.71gb` | **只读入 `Config`，`spaces.zero` 不使用** | **无效**；不要用它设置模拟设备名 |
| `ZEROGPU_CUDA_TOTAL_MEMORY` | `74625056768` | **只读入 `Config`，`spaces.zero` 不使用** | **无效** |
| `ZEROGPU_CUDA_RESERVED_MEMORY` | `0` | **只读入 `Config`，`spaces.zero` 不使用** | **无效** |
| `ZEROGPU_CUDA_CAPABILITY_MAJOR/MINOR` | `9/0` | **只读入 `Config`，`spaces.zero` 不使用** | **无效** |
| `ZEROGPU_CUDA_MULTI_PROCESSOR_COUNT` | `60` | **只读入 `Config`，`spaces.zero` 不使用** | **无效** |
| `ZEROTGPU_SPACE_ID` | unset | 平台自定义 | MUST 由 sidecar 注入 |
| `ZEROTGPU_SPACE_REVISION` | unset | 平台自定义 | MUST 由 sidecar 注入 |
| `ZEROTGPU_NODE_ID` | unset | 平台自定义 | MUST 由 sidecar 注入 |
| `ZEROTGPU_DEVICE_API_TOKEN` | unset | 平台自定义 | 仅 sidecar 可见；不得暴露给用户代码 |

**重要修正（E1）**：`ZEROGPU_CUDA_*` 在 `0.52.0.dev5` 中是**死配置**。`spaces/zero/torch/static.py` 直接使用 `spaces/zero/configs.json` 的 `model/memory/sm_major/sm_minor/sm_count`。因此：

- 不能通过环境变量让 `large` 报告 48GB 或让设备名变成 RTX Pro 6000。
- 要改变模拟值，只能修改 `configs.json`（不推荐，会破坏官方包完整性）或让 `get_config()` 匹配到正确的 `Model:`。
- 如果 `/proc/driver/nvidia/gpus` 不可读，`get_config()` 会 warning 并回退 `configs.json[0]`（H200：`memory=74625056768`、`duration_factor=1.0`、`xlarge_threshold=null`），导致与 RTX Pro 6000 官方行为不一致。

**要求**：

- `ZG-RT-010`：`SPACES_ZERO_GPU` / `SPACES_ZERO_DEVICE_API_URL` MUST 由平台注入；用户代码不得覆盖为伪造值（sidecar 需校验/隔离环境）。
- `ZG-RT-011`：`ZEROTGPU_*` 平台变量 MUST 不出现在用户可见日志/异常中；sidecar 身份 token 必须只读。
- `ZG-RT-012`：Strict Mode MUST 通过 `/proc/driver/nvidia/gpus/*/information` 让 `get_config()` 选中 RTX Pro 6000 配置；不得依赖 `ZEROGPU_CUDA_*`。
- `ZG-RT-013`：平台 MUST 在容器启动时检查 `Config.zero_gpu` 和 `Config.zero_device_api_url`；缺失时直接失败，不要等到第一次 `@spaces.GPU`。
- `ZG-RT-014`：`ZEROGPU_OFFLOAD_DIR` MUST 可写；启动前 MUST 清理旧文件，避免上一次 Space 的残留张量被复用。
- `ZG-RT-015`：`/proc/self/cgroup` 的格式 MUST 能让 `self_cgroup_device_path()` 成功返回；否则官方客户端在发请求前就会 `IndexError`。平台应在启动时自检并给出明确错误。

### 7.3 启动顺序（强制）

```text
1. 容器启动；真实 GPU 设备节点存在但被 cgroup/eBPF 拒绝访问
2. Python 启动，最先 import spaces
3. spaces.zero.__init__ 检测 SPACES_ZERO_GPU=true
   → zerogpu_mode_enable()
      → torch.is_in_bad_fork() 检查
      → torch.patch()（CUDA 模拟）
      → 清空并创建 ZEROGPU_OFFLOAD_DIR
   → Gradio <7：spaces.zero.gradio.patch()
   → Gradio 7+：原生集成或显式 spaces.startup()
4. 应用 import 模型，执行 model.to("cuda")（模拟成功）
5. ASGI lifespan startup
   → ZeroGPUMiddleware 在 forwarded startup 之前调用 zerogpu_startup()
      → config.get_config()
      → torch.pack()（O_DIRECT 写 offload）
      → 如果 total_size > xlarge_threshold，default_gpu_size = "xlarge"
      → POST /startup-report
6. 平台标记 Space RUNNING，开始接受 /schedule
7. 请求进入 @spaces.GPU
   → /schedule
   → fork worker
   → 子进程 /allow(pid)
   → torch.unpatch() + torch.init(nvidiaUUID) + torch.move()
   → 执行用户函数
   → 父进程 /release
```

官方 Gradio 集成细节（E1）：

- `spaces/zero/__init__.py` 在 import 时检查 `importlib.metadata.version('gradio')`；`< 7.0.0.dev0` 时调用 `gradio.patch()` 并设置 `context.set_context_getter(gradio.get_zerogpu_context)`。
- `gradio.patch()` 替换 `App.create_app`、`gr.mount_gradio_app`、`routes.mount_gradio_app`、`http_server.start_server`，并 patch `Queue`/异常。
- `App.create_app` 使用 `skip_zerogpu_startup=True`；`mount_gradio_app` 使用默认（启动时执行 `zerogpu_startup`）。
- `http_server.start_server` 在 `zerogpu_mode_enabled()` 时也会调用 `zerogpu_startup()`。
- 因此，Gradio `<7` 的正常启动路径会自动 pack + startup-report；如果应用自己又调用 `spaces.startup()`，可能重复 pack/report（官方 `startup` 是 public alias），平台应避免重复调用。

**要求**：

- `ZG-RT-020`：`/startup-report` MUST 在 `torch.pack()` 之后、应用对外服务之前调用。
- `ZG-RT-021`：如果 `/startup-report` 失败，Space MUST 进入 `RUNTIME_ERROR`，不得对外提供“无 GPU 模式”的假成功。
- `ZG-RT-022`：Space 的 readiness probe MUST 以 `/startup-report` 成功为准，而不是仅看 HTTP 端口。
- `ZG-RT-023`：应用重新加载/热更新后 MUST 重新执行 startup 流程并递增 revision。
- `ZG-RT-024`：`torch.pack()` 失败（O_DIRECT 不支持、磁盘满、张量不可打包）MUST 让 Space 进入 `RUNTIME_ERROR`，不得继续接受请求。
- `ZG-RT-025`：平台 MUST 记录 `torch.pack()` 的 `total_size`、耗时、offload 文件大小；超过 `xlarge_threshold` 时记录 `default_gpu_size=xlarge`（仅时长因子语义，不改变请求）。
- `ZG-RT-026`：Gradio `7+` 如果没有原生 ZeroGPU 集成，平台 MUST 在镜像文档中要求应用显式调用 `spaces.startup()`；否则 `startup-report` 永远不会发生。

### 7.4 CUDA 模拟与根级模型加载

HF ZeroGPU 的关键用户体验：

```python
import spaces
from diffusers import DiffusionPipeline

pipe = DiffusionPipeline.from_pretrained(...)
pipe.to("cuda")          # 启动时没有真实 GPU，但必须成功

@spaces.GPU
def generate(prompt):
    return pipe(prompt).images
```

官方 `torch.patch()` 的关键替换（E1）：

| API | 模拟值/行为 |
|---|---|
| `torch.cuda.is_available()` | `True` |
| `torch.cuda.device_count()` | `1` |
| `torch.cuda.current_device()` | `0` |
| `torch.cuda.get_device_name()` | `config['model']`（RTX Pro 6000 为 `NVIDIA RTX PRO 6000 Blackwell Server Edition`） |
| `torch.cuda.get_device_capability()` | `(config['sm_major'], config['sm_minor'])`（RTX Pro 6000 为 `(12, 0)`） |
| `torch.cuda.get_device_properties()` | `name`、`major/minor`、`total_memory=config['memory']`、`multi_processor_count=config['sm_count']`（RTX Pro 6000 为 188） |
| `torch.cuda.memory.memory_stats_as_nested_dict()` | 预置的零值字典（CUDA 12/13 与 11 两套结构） |
| `torch.cuda.cudart` | 模拟对象 |
| `torch.cuda.synchronize()` | no-op |
| `torch._C._cuda_init` | 抛异常，阻止真实 CUDA 初始化 |
| `torch.device` | `_DeviceStringOnly`，只接受字符串设备 |
| `torch.Tensor._make_subclass` / `UntypedStorage` | 拦截以记录 CUDA 张量 |
| `bitsandbytes` | 官方 `bitsandbytes().patch()` |

模拟内存常量（E1）：

```python
CUDA_TOTAL_MEMORY = config['memory']              # RTX Pro 6000: 101973950464
pytorch_base_memory = 309002240
CUDA_MEM_GET_INFO = (CUDA_TOTAL_MEMORY - pytorch_base_memory, CUDA_TOTAL_MEMORY)
```

**注意**：`large` 和 `xlarge` 的模拟层都报告 `config['memory']`（整卡），不是 48GB/96GB。`large` 的真实显存限制发生在 `torch.unpatch()` 之后，由真实 MIG/设备决定。因此：

- 不要在模拟层强制 `large=48GB`；那会改变官方 `torch.cuda.get_device_properties()` 的返回值。
- 真实 `large` 任务在 `torch.init(nvidiaUUID)` 后应看到 MIG 48GB（或等价的 48GB 隔离）；`xlarge` 看到整卡。
- 如果真实设备不支持 MIG，必须用其他机制保证 48GB 隔离；不得让 `large` 任务使用整卡显存。

`torch.pack()` 与 `torch.move()`（E1）：

- `torch.pack()`：
  - 只打包 `cuda_aliases` 中记录的模拟 CUDA 张量；
  - 使用 `O_DIRECT` 打开 `ZEROGPU_OFFLOAD_DIR/<id>`，写入张量数据；
  - 返回总未打包字节数；
  - 如果 `total_size > xlarge_threshold`，`zerogpu_startup()` 把 `default_gpu_size` 标记为 `xlarge`；这**只影响** `get_duration_seconds()` 是否乘 `duration_factor`，不会让 `/schedule` 请求携带 `gpuSize`；
  - 打包后清理 mmap 文件（`ZEROGPU_MMAP_AUTOPRUNE_PATTERN`），`gc.collect()`，`malloc_trim()`。
- `torch.move()`：
  - 在 worker 内把打包张量从磁盘/CPU 搬到真实 CUDA；
  - 使用 `O_DIRECT` 读取；
  - 调用 `torch.cuda.synchronize()`。
- `torch.init(nvidia_uuid)`：
  - 设置 `os.environ['CUDA_VISIBLE_DEVICES'] = nvidia_uuid`；
  - 调用 `torch.Tensor([0]).cuda()` 触发真实 CUDA 初始化。
- `torch.is_in_bad_fork()`：
  - 用 `ProcessPoolExecutor(fork)` 在子进程调用 `torch.cuda._is_in_bad_fork`；
  - 如果父进程已经初始化 CUDA，启动时抛 `BAD_FORK_EXCEPTION_MESSAGE`。

**O_DIRECT 的硬性要求**：

- `packing.py` 使用 `os.O_CREAT | os.O_WRONLY | os.O_DIRECT` 和 `os.O_RDONLY | os.O_DIRECT`。
- 文件系统必须支持 O_DIRECT；tmpfs、部分网络文件系统、部分 overlay 配置不支持，会返回 `EINVAL`。
- 缓冲区/偏移/长度必须对齐（官方代码已处理）；平台只需保证文件系统支持。
- 磁盘空间至少为打包张量总大小 + 20%；否则 `torch.pack()` 失败，Space 进入 `RUNTIME_ERROR`。
- 官方 `VM_MAX_SIZE = min(2**38, TOTAL_MEMORY // 2)`；大张量可能占用数 GiB 临时空间。

**要求**：

- `ZG-RT-030`：Strict Mode MUST 在 `@spaces.GPU` 外提供官方 CUDA 模拟，使 `torch.cuda.is_available()`、`.to("cuda")`、常见 allocation/copy 调用不崩溃。
- `ZG-RT-031`：模拟模式 MUST 记录/打包所有 CUDA 张量；启动完成后 `torch.pack()` 将其转入 offload，释放模拟显存。
- `ZG-RT-032`：`@spaces.GPU` 内 MUST 切换到真实 CUDA；`torch.init(nvidiaUUID)` 绑定租约 GPU，`torch.move()` 把打包张量搬到真实显存。
- `ZG-RT-033`：不得要求用户把模型加载移进 `@spaces.GPU`；根级加载是官方推荐路径，必须支持。
- `ZG-RT-034`：不支持 `torch.compile`；MUST 明确报错或降级提示。AOTInductor/AoT（`torch.export` + `aoti`）MAY 支持，需 PyTorch 2.8+。
- `ZG-RT-035`：bitsandbytes、flash-attn 等库的兼容性 SHOULD 按官方推荐版本测试；不兼容时给出明确错误，不得静默产生错误结果。
- `ZG-RT-036`：CUDA 模拟不得被用户代码用于绕过配额；真实 GPU 访问只能发生在 `allow`/reuse grant 之后。
- `ZG-RT-037`：模拟层的 `total_memory` MUST 等于 `configs.json` 的 `memory`；不得按 `large`/`xlarge` 改写这个值。
- `ZG-RT-038`：`torch.pack()` 的 offload 文件 MUST 在任务/worker 退出后清理；不得跨 Space 复用。
- `ZG-RT-039`：如果 `torch.pack()` 的 `total_size` 超过 `xlarge_threshold`，平台 MUST 记录 `default_gpu_size=xlarge` 这一客户端 quirk；但由于请求仍省略 `gpuSize`，严格模式 MUST 按 `large` 预占，不得擅自按 2× 配额预占。若 Space 确实需要整卡，必须由应用显式写 `size="xlarge"`。

### 7.5 `@spaces.GPU` 装饰器语义

以官方 `spaces/zero/decorator.py` 为准（E1）：

```python
@spaces.GPU
def fn(...): ...

@spaces.GPU(duration=120)
def fn(...): ...

@spaces.GPU(duration=get_duration, size="xlarge")
def fn(...): ...
```

#### 7.5.1 非 ZeroGPU 环境

`_GPU()` 的第一行：

```python
if not zerogpu_mode_enabled():
    return task
```

因此：

- `SPACES_ZERO_GPU` 未设置时，装饰器是 **effect-free**：返回原函数，不联网、不申请 GPU、不设置 `zerogpu` 标记。
- 非 ZeroGPU 环境中的 `async` 函数不会被拒绝；它原样返回。
- 非 ZeroGPU 环境中的生成器函数原样返回。
- 这是官方行为；不要在非 ZeroGPU 环境强制报错。

#### 7.5.2 参数与 legacy 分支

```python
def GPU(task=None, *, duration=None, size=None, **kwargs):
    if "enable_queue" in kwargs:
        warnings.warn("`enable_queue` parameter is now ignored and always set to `True`")
    if not callable(task):
        if isinstance(task, str):
            size = task
        elif task is not None:
            duration = task
        return partial(_GPU, duration=duration, size=size)
    return _GPU(task, duration, size)
```

因此：

- `@spaces.GPU(45)` → `duration=45`。
- `@spaces.GPU("xlarge")` → `size="xlarge"`。
- `@spaces.GPU(45, size="xlarge")` → `duration=45, size="xlarge"`。
- `enable_queue` 接受但忽略，并发出 warning；队列始终启用。
- `size` **不在装饰时校验**；`size="foo"` 会一路传到服务端，服务端应返回 400。
- `duration` 可以是 `int`、`float`、`timedelta` 或 callable；`bool` 是 `int` 子类，按 0/1 秒处理。

#### 7.5.3 缓存与重复装饰

```python
decorated_cache: dict[Callable, Callable] = {}
...
if task in decorated_cache:
    return decorated_cache[task]
```

因此：

- 同一个函数重复装饰，返回**第一次**的 wrapper；后续 `duration`/`size` 被忽略。
- wrapper 本身也在缓存中：`decorated_cache[decorated] = decorated`。
- 如果代码先 `@spaces.GPU(duration=10)` 再 `@spaces.GPU(duration=100)` 包同一函数，第二次不会生效。
- 平台/测试不得假设“后装饰覆盖前装饰”。

#### 7.5.4 async

```python
if inspect.iscoroutinefunction(task):
    raise NotImplementedError
```

- 仅在 ZeroGPU 模式、且函数是 `async def` 时抛 `NotImplementedError`（无消息）。
- 非 ZeroGPU 模式不抛。
- ZeroTGPU 如要支持 async，必须通过显式扩展开关，不得默认改变官方语义。

#### 7.5.5 生成器

- `inspect.isgeneratorfunction(task)` → `generator_function_wrapper`。
- 每次 `yield` 通过 `res_queue` 返回；客户端断开时设置 `stop_event`，worker 关闭生成器。
- 全局超时 `GENERATOR_GLOBAL_TIMEOUT = 20 * 60` 秒；超时抛 `queue.Empty`（未包装），客户端看到异常。
- 生成器结束（`EndResult`）后父进程 `/release`，worker 保存以便复用。
- 生成器异常 → `/release(fail=True)`，抛 `ZeroGPUTaskException`。
- 生成器任务不要求一次返回全部结果；但 worker 一次只能跑一个生成器。

#### 7.5.6 duration 的精确语义

- 默认 60 秒。
- 数字 duration 在 `wrappers.process_duration()` 中转为 `timedelta`。
- `client.get_duration_seconds()` 使用 `.seconds`，再乘 `duration_factor`（非 xlarge），最后 `round()`。
- 服务端收到整数；不要再次乘。
- 官方客户端在任务运行超过 `duration_seconds` 时只发 warning（`duration_warning`），**不会 kill**；服务端可以按硬超时策略终止（见 8.4），但客户端不会主动停止。
- duration 是“最大运行时长”，不是“计费时长”；计费按实际持有秒数（见 8.4）。

#### 7.5.7 size 与默认值

- `size=None` → 请求不发送 `gpuSize`，服务端按 `large` 处理；`default_gpu_size()` 仅用于判断 `durationSeconds` 是否乘 `duration_factor`。
- 即使 `torch.pack()` 超过 `xlarge_threshold` 使 `default_gpu_size()` 返回 `xlarge`，请求仍省略 `gpuSize`；客户端只是不再乘 `duration_factor`，不会自动获得整卡。
- `size="large"` / `"xlarge"` 显式指定；只有显式 `"xlarge"` 才会发送 `gpuSize=xlarge`。
- `size` 非法值不在装饰时校验；服务端 400。
- `xlarge` 配额乘数 2；`large` 1。
- `xlarge` 在队列中通常更晚（见 8.2）。

#### 7.5.8 返回值、异常与 pickle

- 参数和返回值必须可 pickle；`worker.arg_queue.put()` 失败会 `release(fail=True)` 并抛 `PicklingError`。
- worker 内用户异常被包装为 `ExceptionResult`；父进程打印 traceback，`/release(fail=True)`，抛 `ZeroGPUTaskException(message=error_cls, worker=(exception, traceback))`。
- 原异常类型/消息保留在 `worker_exception`；Gradio 的 `ErrorProxy` 会尽量转成 `gr.Error`。
- 结果不可 pickle 时，worker 返回 `ExceptionResult(PicklingError)`；父进程按任务失败处理。
- `functools.wraps` 保留元数据；`setattr(decorated, 'zerogpu', None)` 是官方标记。

#### 7.5.9 并发与 forked

- wrapper 内有 `workers: dict[nvidiaIndex, Worker]`；每个 GPU 索引一个 worker。
- `global forked`：worker 子进程内再次调用装饰函数时，直接执行原函数，不递归 `/schedule`。
- 父进程的多个线程可以并发调用同一 wrapper；每个调用独立 `/schedule`、独立 token；同一 GPU 的 worker 一次只执行一个任务。
- 装饰器要求在下一节逐条给出（`ZG-RT-040`–`ZG-RT-058`）。

**要求**：

- `ZG-RT-040`：非 ZeroGPU 环境 MUST effect-free，直接返回原函数；不得联网、不得申请 GPU。
- `ZG-RT-041`：默认 `duration=60`；支持 `int`、`float`、`datetime.timedelta`、以及 `Callable[..., duration]`；动态 duration 必须用与目标函数相同的 `args/kwargs` 调用。
- `ZG-RT-042`：默认 `size="large"`；支持 `"xlarge"`；非法值 MUST 由服务端 400。为兼容旧代码，`@spaces.GPU(45)` MUST 解释为 `duration=45`，`@spaces.GPU("xlarge")` MUST 解释为 `size="xlarge"`。
- `ZG-RT-043`：兼容旧参数 `enable_queue`：接受但忽略，并发出 warning；队列始终启用。
- `ZG-RT-044`：`async def` 函数在 ZeroGPU 模式下 MUST 抛 `NotImplementedError`；非 ZeroGPU 模式原样返回。ZeroTGPU 如要支持 async，必须通过显式扩展开关。
- `ZG-RT-045`：生成器函数 MUST 支持流式 yield；客户端断开时 MUST 关闭生成器并 release；全局超时 20 分钟。
- `ZG-RT-046`：装饰器 MUST 保留 `functools.wraps` 元数据；同一函数重复装饰 MUST 返回第一次的 wrapper（官方 `decorated_cache`）；不得让第二次 duration/size 生效。
- `ZG-RT-047`：在已 fork 的 worker 内再次调用装饰函数 MUST 直接执行原函数，不得递归 `/schedule`。
- `ZG-RT-048`：参数/返回值 MUST 可 pickle；不可 pickle 时 MUST release(fail=true) 并抛出清晰异常。
- `ZG-RT-049`：用户异常 MUST 保留原异常类型/消息/traceback；父进程 release(fail=true)，不得吞掉异常。
- `ZG-RT-050`：任务达到请求 duration 时 SHOULD 发出 warning（官方 `duration_warning`）；服务端可随后中止，但客户端不强制 kill。
- `ZG-RT-051`：多个并发调用 MUST 线程安全；每个调用独立 schedule/lease；worker 按 `nvidiaIndex` 复用，不得把两个任务塞进同一 worker 同时执行。
- `ZG-RT-052`：`size` 非法值 MUST NOT 在装饰时崩溃；服务端 MUST 返回 400，客户端显示通用 RuntimeError。
- `ZG-RT-053`：`duration` 为负数/跨天时，MUST 保留官方 `.seconds` 回绕行为；不得在平台侧修正。
- `ZG-RT-054`：`round()` MUST 使用 Python 银行家舍入；测试必须覆盖 `.5` 边界。
- `ZG-RT-055`：`task_id = id(task)` 是函数级，不是调用级；平台不得用它做幂等/去重。
- `ZG-RT-056`：`decorated_cache` 的行为必须测试；重复装饰、wrapper 再装饰、不同 duration/size 都要覆盖。
- `ZG-RT-057`：`zerogpu` 标记 MUST 只在 ZeroGPU 模式的 wrapper 上设置；非 ZeroGPU 的原函数不得被添加该属性。
- `ZG-RT-058`：`@spaces.GPU` 的 `duration`/`size` 不得在平台侧预校验为“更严格”的值；必须以官方客户端发送的请求为准。

### 7.6 Fork/Worker 协议

官方 `wrappers.py` 的关键流程（E1）：

1. `multiprocessing.get_context("fork")`。
2. 父进程 `/schedule` 得到 `allowToken`、`nvidiaIndex`、`nvidiaUUID`、`idle`。
3. `workers.pop(nvidiaIndex)`：
   - 如果 worker 存在、进程存活、`idle=true`，复用；
   - 否则新建 `Worker`。
4. 新建 `Worker`：
   - 创建 `arg_queue`、`res_queue`、`stop_event`；
   - 计算需要关闭的 server FDs（`get_process_connections()` 匹配 `server_ports`）；
   - `fork` 子进程，`target=worker_loop`，`daemon=True`；
   - 启动 sentinel 线程，等待子进程退出后 `apply_cleanups(pid)` 并向 `res_queue` 放 `None`。
5. 子进程 `worker_loop`：
   - `global forked = True`；
   - 注册 `SIGTERM` 处理器关闭 `arg_queue`；
   - 从 `arg_queue` 取 `(args, kwargs), worker_context_setup`；
   - 第一次任务时调用 `worker_init`：
     - 关闭继承的 FDs；
     - 移除 tqdm multiprocessing lock；
     - `client.allow(allow_token)`（断言 200）；
     - `torch.unpatch()`；
     - `torch.init(nvidia_uuid)`；
     - `torch.move()`；
   - 之后每个任务不再 allow；
   - 执行用户函数，结果放入 `res_queue`；
   - 生成器按 yield 逐个放入，结束放 `EndResult`。
6. 父进程：
   - 把 `(args, kwargs)` 放入 `arg_queue`；`PicklingError` → `release(fail=True)`；
   - 等待 `res_queue`：
     - `None` → worker 死亡/中止 → `release(fail=True, allow_404=True)`，抛 `ZeroGPUTaskAborted`；
     - `ExceptionResult` → `release(fail=True)`，抛 `ZeroGPUTaskException`；
     - `OkResult` → 保存 worker 到 `workers[nvidiaIndex]`，`release()`，返回结果。
7. 生成器：
   - `yield_queue` + `fill_yield_queue` 线程；
   - `EndResult` → 保存 worker，`release()`；
   - `GeneratorExit` → `stop_event.set()`，worker 关闭生成器。

**关键兼容点（E1）**：

- **复用路径不调用 `/allow`**。子进程只在第一次 `worker_init` 时 allow；后续任务直接复用 CUDA 上下文。
- 父进程每次都用**新的** `allowToken` 调用 `/release`，即使这个 token 从未 allow。
- `idle=false` 时新建 worker；旧 worker 被 `pop` 丢弃，但官方客户端不会显式 terminate 它；平台/Node Agent 应负责回收。
- `Worker` 是 `daemon=True`；父进程退出时子进程会被终止。
- 子进程关闭继承的 server FDs；否则 Gradio 端口/连接会泄漏。
- `assert worker.arg_queue.empty()` / `assert worker.res_queue.empty()`：复用前队列必须为空；如果平台注入消息会触发 assert。
- worker 的 `forked` 是模块级全局；子进程内所有装饰函数都直接执行。
- `pid == 1` 被官方客户端拒绝；容器 entrypoint 必须是 Gradio 进程或 init，worker PID > 1。

**要求**：

- `ZG-RT-060`：Strict Mode MUST 使用 fork（或等价的 COW 进程模型），不得用 spawn 重新加载模型；否则启动延迟和内存占用不可接受。
- `ZG-RT-061`：子进程 MUST 在 `/allow` 之前关闭所有不需要的监听 FD/继承句柄，避免端口/连接泄漏。
- `ZG-RT-062`：`/allow` MUST 在子进程内、使用子进程 PID 调用；父进程不得代替子进程 allow。
- `ZG-RT-063`：Worker MUST 一次只执行一个任务；任务完成后保持 idle 以便复用，或按策略退出。
- `ZG-RT-064`：Worker 崩溃/被杀时，父进程 MUST 检测到并 `/release(fail=true)`，不得留下租约。
- `ZG-RT-065`：Worker 结果通道 MUST 支持大结果（图片/音频/张量）；超过阈值时使用共享内存/分块，不得无限占用队列。
- `ZG-RT-066`：Space 停止/重启时 MUST 终止所有 worker，清理 UDS、共享内存、offload 文件。
- `ZG-RT-067`：Worker 不得成为 PID 1；容器 entrypoint 必须是 Gradio 进程或 init，fork 子进程 PID > 1。
- `ZG-RT-068`：复用 worker 时，平台 MUST NOT 要求客户端再次 `/allow`；服务端必须按 5.3/8.4 的 reuse grant 计费。
- `ZG-RT-069`：`idle=false` 导致的旧 worker 丢弃，平台 MUST 在 `worker_reap_ttl` 内终止并清理；不得让旧 worker 继续占用 GPU。
- `ZG-RT-070`：Worker 的 `torch.unpatch()` 必须在 `torch.init()` 之前；顺序错误会导致 CUDA 模拟残留或真实 CUDA 初始化失败。
- `ZG-RT-071`：Worker 的 `torch.move()` 必须在用户函数之前完成；不得在用户函数中懒加载打包张量。
- `ZG-RT-072`：Worker 的 SRV FDs 关闭列表必须基于 `server_ports`；平台不得把 sidecar/控制面 FD 暴露给子进程。

### 7.7 多 GPU 与并发

- `nvidiaIndex` 是逻辑索引，`nvidiaUUID` 是物理/MIG UUID；二者必须一一映射。
- 一个 Space 可以同时持有多个不同 GPU 的 worker；同一 GPU 同一时刻只能有一个活跃任务（除非产品明确支持共享）。
- HF 的 `large`/`xlarge` quota multiplier 分别为 1/2；这是调度权重，不定义 NVIDIA MIG profile 或硬件份额。
- 每 Space 默认最大并发 GPU 任务数建议为 1；如开启多 GPU，必须显式配置 `max_concurrency`，且不得超过实际可租用 MIG UUID 数量。
- `idle=true` 只对同一个 `nvidiaIndex` 的 worker 复用；不同 GPU 不能复用同一个 worker。
- resident worker 在空闲时仍占用绑定的 MIG UUID；Scheduler 必须将其排除出可用 inventory，否则会超卖。

**要求**：

- `ZG-RT-080`：调度器/Node Agent MUST 原子预留唯一 MIG UUID；不得出现两个租约同时占用同一实例。
- `ZG-RT-081`：`xlarge` 与 `large` 的配额权重 MUST 保持 `xlarge=2`、`large=1`；实际节点容量以可租用 MIG UUID/profile 清单表示。
- `ZG-RT-082`：同一 Space 的并发任务超过 `max_concurrency` 时 MUST 进入 `concurrency` 队列，而不是直接 503。
- `ZG-RT-083`：跨 Space 不得共享 worker/进程/显存；GPU 释放后必须清理。
- `ZG-RT-084`：resident worker 空闲时 MUST 保留其 MIG UUID；驱逐完成前不得把同一实例授予其他 Space。
- `ZG-RT-085`：`nvidiaIndex` 到 `nvidiaUUID` 的映射 MUST 在租约生命周期内稳定；不得在 allow 后改变。

### 7.8 运行时错误与降级

| 场景 | 行为 | 官方/平台依据 |
|---|---|---|
| `spaces` 导入晚于 CUDA 初始化 | 启动失败，提示 `BAD_FORK_EXCEPTION_MESSAGE` | E1 |
| `torch.pack()` 失败 | Space `RUNTIME_ERROR`，不接单 | E1/平台 |
| `/startup-report` 404 超过重试 | 启动失败，`RuntimeError("...NotFound")` | E1 |
| `/startup-report` 非 200/404 | 启动失败，`RuntimeError("...Unknown")` | E1 |
| `/schedule` 503 | 客户端抛 `ZeroGPUClientError("No GPU was available")` | E1 |
| `/schedule` 429 | 按配额错误提示；不得自动重试到死循环 | E1 |
| `/allow` 403/404/409 | 客户端 assert 失败；父进程 release(fail=true)，任务异常 | E1 |
| `/release` 409 | 客户端抛 `RuntimeError`，即使任务成功 | E1 |
| Worker OOM | 任务失败，release(fail=true)，GPU 清理；不得影响其他 Space | 平台 |
| 客户端断开 | 排队取消；运行中 best-effort abort；release | E1/平台 |
| 节点失联 | 租约 TTL 回收；任务标记 failed；配额按已确认时间计费 | 平台 |
| Gradio 版本不支持 | 启动失败，提示支持的版本范围 | 平台 |
| pydantic 校验失败 | 客户端异常；服务端必须保证枚举/类型正确 | E1 |
| offload 磁盘满 | `torch.pack()` 失败，Space `RUNTIME_ERROR` | E1/平台 |
| cgroup 文件格式不符 | 客户端 `IndexError`（`self_cgroup_device_path`） | E1 |
| GPU 型号探测失败 | 回退 H200 配置，duration_factor=1.0；Strict 视为配置错误 | E1 |

**要求**：

- `ZG-RT-090`：任何运行时错误 MUST 记录 `space_id`、`revision`、`trace_id`、`stage`，但不得记录用户输入/输出/token。
- `ZG-RT-091`：Space 进入 `RUNTIME_ERROR` 后 MUST 停止接受新租约；已有 worker 必须清理。
- `ZG-RT-092`：平台 MUST 提供 `spaces`/Gradio/PyTorch/pydantic 版本自检，启动时打印到日志。
- `ZG-RT-093`：如果 `get_config()` 回退到 H200 而节点是 RTX Pro 6000，平台 MUST 告警并拒绝宣称 Strict 兼容（除非显式允许 legacy profile）。

### 7.9 官方运行时怪癖清单（本章摘要）

| # | 怪癖 | 影响 | 平台对策 |
|---|---|---|---|
| 1 | `ZEROGPU_CUDA_*` 是死配置 | 不能靠环境变量改模拟显存/设备名 | 用 `configs.json` + `/proc` 探测 |
| 2 | `large`/`xlarge` 模拟内存都是整卡 | 不能按尺寸改 `total_memory` | 真实隔离在 unpatch 后 |
| 3 | `xlarge_threshold` 只影响时长因子 | 大模型不显式指定 size 时不会获得整卡；duration 不乘 1.5 | 记录 quirk；缺省按 large，提示显式 `size="xlarge"` |
| 4 | `duration.seconds` 回绕 | 负数/跨天时长怪异 | 不修正，按整数处理 |
| 5 | `round()` 银行家舍入 | `.5` 边界 | 测试覆盖 |
| 6 | `decorated_cache` 忽略后续参数 | 重复装饰无效 | 文档/测试 |
| 7 | 复用 worker 不 allow | 计费必须从 grant 开始 | reuse grant |
| 8 | `idle=false` 丢弃旧 worker | 可能泄漏 | Node Agent 回收 |
| 9 | `torch.pack()` O_DIRECT | tmpfs 失败 | 文件系统要求 |
| 10 | Gradio 7 不自动 patch | startup-report 缺失 | 原生集成/显式 startup |
| 11 | `verify=False` | 不能依赖客户端 TLS | 回环/UDS |
| 12 | `release` 409 抛错 | 幂等必须 200 | 返回 200 |
| 13 | `taskId` 是函数 id | 不能做幂等 | grant_id |
| 14 | SSE 按 chunk 解析 | 合并/拆分都坏 | chunk 纪律 + 重复 succeeded |
| 15 | `sse_parse` 对多行 data 断言 | 不能发多行 JSON | 单行 data |

---

## 8. 调度与配额规范

### 8.1 队列模型

两层队列：

1. **Space 并发队列**：该 Space 已有 `max_concurrency` 个活跃 GPU 任务时，新任务进入 `concurrency` 队列。
2. **节点/全局队列**：Space 有并发额度，但没有符合硬件 profile 的空闲 MIG UUID 时，进入 `node` 队列。

要求：

- `ZG-SCH-001`：`X-Queuing-Reason` MUST 准确反映原因；`concurrency` 优先于 `node`。
- `ZG-SCH-002`：队列 MUST 按 Space 隔离统计；一个 Space 的长队列不得阻塞其他 Space 的可用容量。
- `ZG-SCH-003`：队列超时默认 60s；超时后释放预留、发 `failed`。
- `ZG-SCH-004`：SSE 断开后 MUST 从队列移除；不得继续占用配额预留。
- `ZG-SCH-005`：resident worker 空闲占用的 MIG UUID MUST 排除出可用容量；不能把“空闲”当“可用”。
- `ZG-SCH-006`：队列排序 MUST 是确定性的；相同输入必须产生相同顺序，便于回放和审计。

### 8.2 严格模式优先级（HF 兼容）

官方文档给出的是用户可见规则，不是完整算法（E2）：

- 未认证：Low；Free：Medium；PRO/Team/Enterprise：Highest。
- 剩余配额影响优先级。
- 声明时长越短，队列优先级越高。
- `xlarge` 通常排队概率更高、等待更长。
- 节点级队列 + Space 并发队列。

Strict Mode 使用**字典序**，避免“加权和”让某个维度被抵消：

```text
1. eligibility：Space RUNNING、配额足够、请求合法
2. tier_priority：enterprise/team/pro = 3，free = 2，anonymous = 1
3. quota_bucket：按剩余配额比例分桶（高 → 低）
4. duration_bucket：按 durationSeconds 分桶（短 → 长）
5. xlarge_penalty：xlarge 在同等条件下排后（+1 bucket）
6. adapt_score：ADAPT/Gittins 作为 tie-breaker（高 → 低）
7. enqueue_time：FIFO
```

**注意**：这是 ZeroTGPU 的实现设计（E3），不是 HF 公开算法。官方只承诺“tier/剩余配额/短时长/xlarge 影响优先级”；本规范用字典序保证这些维度不被 ADAPT 分数抵消。

要求：

- `ZG-SCH-010`：Strict Mode MUST 先满足 tier/quota/duration，再使用 ADAPT 分数；不得让 ADAPT 把 Low 匿名任务排到 PRO 前面。
- `ZG-SCH-011`：同一 tier、同一 quota bucket 内，声明时长更短的任务 MUST 不晚于更长任务被考虑（除非触发老化/公平例外）。
- `ZG-SCH-012`：`xlarge` MUST 在容量不足时优先让位给 `large`（或至少施加可配置惩罚），避免整卡请求长期占用半卡容量。
- `ZG-SCH-013`：剩余配额比例低的用户 SHOULD 排在后面；配额耗尽且无 overquota 权限的用户 MUST 不进入 GPU 队列（直接 429）。
- `ZG-SCH-014`：Strict Mode 下 VFT 只能作为同 tier/同 duration bucket 内的公平 tie-breaker 或软约束；不得违反 HF 的 tier 优先级。
- `ZG-SCH-015`：所有排序决策 MUST 记录可解释字段（tier、quota bucket、duration bucket、score、wait），便于审计和复现。
- `ZG-SCH-016`：`scheduling.profile=adapt-research` 可保留现有 ADAPT 主排序，但不得对外宣称 HF 兼容。
- `ZG-SCH-017`：官方文档的“剩余配额影响优先级”MUST 以 `remaining/base` 的比例分桶，而不是绝对秒数；否则企业用户永远压过 Free。
- `ZG-SCH-018`：`duration_bucket` MUST 使用客户端发送的 `durationSeconds`（含 duration_factor），而不是实际运行时长；否则排序会随执行波动。

### 8.3 配额档位

| Principal | 基础配额 | 队列优先级 | 超额 |
|---|---:|---|---|
| anonymous | 120s / 24h | Low | 不允许（Space 级共享池） |
| free | 300s / 24h | Medium | 不允许（官方 Free 不提供 credits） |
| pro | 2400s / 24h | Highest | 可用 credits，$1/10min |
| team | 2400s / 24h | Highest | 可用 credits |
| enterprise | 3600s / 24h | Highest | 可用 credits |

**匿名共享池（E1/E2）**：

- 官方客户端无 token 时的错误是 “Space app has reached its GPU limit”。
- 官方文档称 “Unauthenticated requests use a shared pool with stricter limits”。
- 因此 Strict Mode 的匿名配额 MUST 以 `space_id` 为主体记账；不能按“每个 IP 2 分钟”实现，否则同一 Space 的共享池语义被破坏。
- IP 限流可以作为外层防滥用（例如每 IP 每分钟请求数），但不得改变共享池的配额账本。

要求：

- `ZG-QTA-010`：配额窗口 MUST 从**首次 GPU 使用**开始计时，24 小时后重置；不是自然日 00:00。
- `ZG-QTA-011`：窗口未使用时 `reset_at` 可为空；首次扣费后设置 `anchor_at` 和 `reset_at=anchor+24h`。
- `ZG-QTA-012`：`xlarge` 的配额成本 MUST 为 `large` 的 2 倍。
- `ZG-QTA-013`：配额预留 MUST 在 `/schedule` 时原子完成；预留失败返回 429，不得先给 GPU 再扣费。
- `ZG-QTA-014`：最终扣费按实际 GPU 持有时间计算（见 8.4）；未使用完的预留 MUST 退还。
- `ZG-QTA-015`：`fail=true` 仍按实际持有时间计费；如需失败退款，必须是显式产品策略，不得默认改变。
- `ZG-QTA-016`：PRO/Team/Enterprise 的 overquota 使用 MUST 受 pending credits 上限约束；超过上限返回 429 + `pending-overquota-exceeded`。
- `ZG-QTA-017`：匿名配额 MUST 按 Space 共享池记账；IP 限流只能作为外层防滥用。
- `ZG-QTA-018`：配额账本 MUST 持久化、幂等、可审计；Scheduler 重启后不得丢失已扣费记录。
- `ZG-QTA-019`：配额查询接口（L3）MUST 返回 `base/current/resetsAt/overquotaUsed`，与 `huggingface_hub.ZeroGpuQuota` 字段一致。
- `ZG-QTA-020`：Hosting limits（Free 2 / PRO 10 / Org 50）SHOULD 在 Space 创建/迁移时校验；不满足返回明确错误。
- `ZG-QTA-021`：runs limit 是可选产品能力；如果启用，MUST 用 `wait == 0` + `X-Approve-Result: runs-exceeded` 表达，以便官方客户端显示 “runs limit”。如果未启用，永不要返回 `wait == 0` 表示配额不足。
- `ZG-QTA-022`：Team/Enterprise 的配额和队列优先级 MUST 与 PRO 一致（官方文档：40/60 分钟、Highest）；`X-Authenticated` 仍映射为 `pro`。
- `ZG-QTA-023`：overquota credits 的扣减 MUST 在基础配额耗尽后发生；不得提前占用 credits。
- `ZG-QTA-024`：配额账本 MUST 支持按 `scope_id + anchor_at` 唯一约束；不得出现同一窗口双记账。

### 8.4 计费与超时

#### 8.4.1 术语

- `requested_secs`：客户端发送的 `durationSeconds`，已含 `duration_factor`，是**最大运行时长/预约时长**。
- `reserved_quota_secs`：`requested_secs × quota_multiplier`，在 `/schedule` 时保守预留。
- `actual_gpu_secs`：实际持有 GPU 的墙钟秒数。
- `charged_quota_secs`：最终计入配额的秒数。

#### 8.4.2 最终公式（v1.1 修正）

```text
reserved_quota_secs = requested_secs × quota_multiplier
charged_quota_secs  = ceil(actual_gpu_secs) × quota_multiplier
```

其中：

- `quota_multiplier`：`large=1`、`xlarge=2`。
- `actual_gpu_secs`：
  - 普通路径：`allow` 成功 → `release`（或 abort）的墙钟秒数；
  - 复用路径：`/schedule` grant → `release` 的墙钟秒数（因为没有 `/allow`）；
  - 从未使用：0。
- `duration_factor` **不进入最终公式**；它只影响客户端发送的 `requested_secs`。
- 取整：向上取整到秒；`ceil(0)=0`。
- 最小计费：0 秒（未使用/未执行）；allow/reuse 后立即 release 可按产品策略收 1 秒，默认 0 秒（更接近“实际使用”语义）。
- 未使用完的 `reserved_quota_secs - charged_quota_secs` MUST 退还。

#### 8.4.3 示例

| 场景 | 客户端发送 | 实际持有 | 计费 | 说明 |
|---|---:|---:|---:|---|
| `large` 请求 60s | 90 | 70s | 70 | duration_factor 只影响请求上限 |
| `large` 请求 60s | 90 | 90s | 90 | 用满 |
| `large` 请求 60s | 90 | 0s | 0 | 未执行/未使用 |
| `xlarge` 请求 60s | 60 | 45s | 90 | 官方文档示例：45s effective → 90s quota |
| `xlarge` 请求 60s | 60 | 60s | 120 | 2× |
| `large` 实际 45s | 68 | 45s | 45 | 预约 68，退还 23 |
| 复用 worker，grant→release 30s | 90 | 30s | 30 | 无 allow；200 release |
| 复用 worker，grant→release 0.2s（pickle 失败） | 90 | 0.2s | 1 | 可配置为 0；需审计 |

**官方文档交叉验证（E2）**：`spaces-zerogpu.md` 明确写 “`xlarge` consumes 2× more daily quota than `large` (e.g. a 45s effective task duration consumes 90s of quota)”。这与 `ceil(actual)×2` 一致；与 v1.0 的 `actual×duration_factor×multiplier` 不一致。

#### 8.4.4 超时

- 软超时：达到 `requested_secs` 时，官方客户端发 `duration_warning`；服务端记录 `overrun`，不立即杀。
- 硬超时：`hard_limit = requested_secs + max(30s, 0.25 × requested_secs)`；超过后 Scheduler/Node Agent MAY abort，`release(fail=true)`，计费到 abort 时刻。
- 队列超时：60s；不计费。
- `allow` TTL：60s；不计费；超时释放预留。
- `resident` TTL：120s（可配置）；不计费；超时驱逐。
- 节点失联：计费到最后一个确认心跳；剩余时间不计费（或按产品策略，需审计）。

#### 8.4.5 要求

- `ZG-QTA-030`：最终计费 MUST 使用 `ceil(actual_gpu_secs) × quota_multiplier`；不得乘 `duration_factor`。
- `ZG-QTA-031`：`duration_factor` MUST 只用于客户端请求/预约上限；服务端不得二次乘。
- `ZG-QTA-032`：复用授权 MUST 从 `granted_at` 开始计费；不得因为缺少 `/allow` 而漏记或返回 204。
- `ZG-QTA-033`：`/release` 204 只用于 `allow_required=true` 且从未 allow 的非复用租约；复用授权（`allow_required=false`）一律返回 200 并按 `granted_at → released_at` 计费。
- `ZG-QTA-034`：所有计费事件 MUST 写入审计：`lease_id`、`grant_id`、`principal`、`space`、`start`、`end`、`actual_secs`、`multiplier`、`charged_secs`、`reason`。
- `ZG-QTA-035`：预留/结算 MUST 支持幂等重放；同一个 `grant_id` 重复结算不得重复扣费。
- `ZG-QTA-036`：如果实际持有超过 `requested_secs`，MUST 按实际计费（而不是只按请求）；硬超时后计费到 abort。
- `ZG-QTA-037`：如果 `actual_gpu_secs` 无法确定（节点失联），MUST 使用最后一个确认心跳时间，并在审计中标记 `estimated=true`。
- `ZG-QTA-038`：配额对账任务 MUST 每日检查 `reserved + used + overquota` 与账本一致；差异告警。
- `ZG-QTA-039`：`fail=true` 不自动退款；退款必须是显式配置，并在 L3/文档中说明。
- `ZG-QTA-040`：`xlarge` 的 `reserved_quota_secs` MUST 为 `requested_secs × 2`；这与客户端错误消息里的 `requested *= 2` 一致。

### 8.5 公平性与防饿死

- HF 的“最短时长优先”可能饿死长任务；ZeroTGPU 可以在不破坏 tier 优先级的前提下做 aging。
- Aging 规则：同一 tier、同一 quota bucket 内，等待超过 `aging_threshold`（Strict Mode 默认 30s，必须小于 `max_wait`）的任务提升一个 duration bucket；每 15s 最多提升一次；记录 `aging_promoted` 指标。
- VFT：Strict Mode 只作为同 tier 内的软约束；不得让 Free 任务压过 PRO。
- 每 Space 并发上限防止单 Space 占满集群。
- 预留容量：为 High tier 保留一定比例 half-slices（可选），避免 Low tier 长期占满。

要求：

- `ZG-SCH-020`：Aging MUST 可关闭；Strict Mode 默认开启但只影响同 tier。
- `ZG-SCH-021`：不得出现无限等待：每个任务 MUST 有 `max_wait`（Strict Mode 默认 60s，与队列超时一致；可配置但不得无限）或明确的配额拒绝。
- `ZG-SCH-022`：调度器 MUST 输出 `queue_wait_seconds` 直方图（按 tier/size/reason）。
- `ZG-SCH-023`：Aging 不得改变 `X-Queuing-Reason`；它只影响同 tier 内的顺序。
- `ZG-SCH-024`：resident worker 驱逐优先级 SHOULD 低于活跃任务；不得为了驱逐而中断正在执行的任务（除非节点 drain/超卖保护）。

---

## 9. 硬件与节点规范

### 9.1 规范 GPU Profile

| 字段 | `large` | `xlarge` | 证据 |
|---|---|---|---|
| 硬件 | 半张 NVIDIA RTX Pro 6000 Blackwell | 整张 NVIDIA RTX Pro 6000 Blackwell | E2 |
| 逻辑分配显存 | 半卡级（厂商标称 48GB；实际可用字节由 MIG/profile 决定） | 整卡级（厂商标称 96GB） | E2 |
| 模拟层 `total_memory` | `101973950464` 字节（整卡） | `101973950464` 字节（整卡） | E1 |
| `duration_factor` | 1.5 | 1.0（不乘） | E1 |
| `quota_multiplier` | 1 | 2 | E2 |
| half-slices | 1 | 2 | E3 |
| `xlarge_threshold` | `45097156608` 字节 | 同左 | E1 |
| 模拟 compute capability | `(12, 0)` | `(12, 0)` | E1 |
| 模拟 SM 数 | 188 | 188 | E1 |
| 官方 `Model:` 字符串 | `NVIDIA RTX PRO 6000 Blackwell Server Edition` | 同左 | E1 |

说明：

- 本规范其他章节中的 `half-slice(s)` 只表示兼容 HF 配额/调度的逻辑权重；不表示设备可将任意 profile 拼接成半卡或整卡，也不替代真实 MIG UUID/profile 清单。
- `duration_factor=1.5` 来自 `spaces/zero/configs.json` 的 RTX Pro 6000 配置：客户端会把非 xlarge 的请求时长乘以 1.5 后再发给调度器。它用于补偿半卡性能，不等同于配额乘数。
- `xlarge` 不乘 `duration_factor`，但配额乘数为 2。
- `xlarge_threshold` 只用于 `zerogpu_startup()` 设置 `default_gpu_size`，进而影响 `get_duration_seconds()`；它不会把 `gpuSize=xlarge` 放入请求。Strict Mode 必须按缺省 `large` 处理请求，不得据此擅自按 xlarge 预占。
- RTX PRO 6000 的实际 MIG profile 必须从目标驱动与设备查询；ZeroTGPU 不得假设 H200 的 `3g.71gb`/`7g.141gb` profile，也不得把旧 profile 名映射成 RTX PRO 6000 的 48/96GB 容量。
- GPU Operator 负责按声明式配置预置 MIG 布局；Node Agent 只读枚举 MIG UUID/profile 并上报。调度期间禁止 Node Agent 直接重置 GPU 或修改 MIG 模式。
- 每张 96GB GPU 上实际可并存的 MIG profile 组合由设备能力决定。若 48GB 与 96GB profile 不能同时存在，必须由队列/容量如实表达，不能虚报两类空闲容量。改变 profile 组合属于 GPU 级维护操作，必须先 fencing 该物理 GPU、停止新租约、排空所有实例，再经 GPU Operator 完成并重新发现 UUID。
- 模拟层对 `large` 和 `xlarge` 都报告整卡内存；真实 `large` 的 48GB 限制由 MIG/设备隔离在 `torch.unpatch()` 后生效。不要把模拟层的 `total_memory` 改成 48GB。

要求：

- `ZG-HW-001`：Strict Mode 的 `large` MUST 绑定由 NVIDIA 实际枚举、具备 48GB MIG profile 的 RTX PRO 6000 Blackwell Server Edition 实例；`xlarge` MUST 独占 96GB MIG profile。无满足条件的 profile 时 MUST fail closed；不得用 H200 141GB、CUDA 内存模拟、MPS 或调度配额冒充显存隔离。
- `ZG-HW-002`：`large` 的 `duration_factor` MUST 为 1.5（RTX Pro 6000），`xlarge` 为 1.0；客户端/服务端不得重复乘。
- `ZG-HW-003`：节点 MUST 以实际 MIG UUID/profile 清单报告容量；Scheduler 原子预留可用实例。`large/xlarge` 计数只能是该清单的派生视图。
- `ZG-HW-004`：MIG UUID 必须稳定、可绑定；`nvidiaIndex` 与 UUID 的映射必须可查询。
- `ZG-HW-005`：H200 legacy profile MAY 支持，但必须使用单独 `hardware_family=h200-legacy`，并在 UI/文档标注“非 Strict 兼容”。
- `ZG-HW-006`：节点 MUST 定期上报 GPU 温度、功耗、利用率、显存、MIG 空闲；异常节点自动 drain。
- `ZG-HW-007`：GPU 释放后 MUST 清理租户进程、CUDA 上下文和 offload 文件；不得因单租约释放而重置整卡或修改 MIG 配置。
- `ZG-HW-008`：Strict Mode MUST 让容器内 `/proc/driver/nvidia/gpus/*/information` 的 `Model:` 精确匹配 `configs.json`；否则 `get_config()` 会回退 H200，`duration_factor` 变成 1.0。
- `ZG-HW-009`：`xlarge_threshold` MUST 使用 `configs.json` 的 `45097156608`；不得硬编码为其他值。
- `ZG-HW-010`：模拟层 `total_memory` MUST 为 `101973950464`；实际 `large` 设备的可用显存可以小于该值。
- `ZG-HW-011`：`duration_factor` MUST 从 `configs.json` 读取，不得在 Scheduler 硬编码 1.5；H200 节点必须得到 1.0。
- `ZG-HW-012`：如果节点是 RTX Pro 6000 但 `Model:` 不匹配，平台 MUST 视为配置错误并拒绝 Strict 调度；不得静默回退 H200。
- `ZG-HW-013`：Strict GPU inventory MUST 同时校验物理 GPU 型号和驱动报告的 MIG profile 容量；只接纳精确匹配的 48GB/96GB profile，不得把 H200 或其他显存容量 profile 映射为 RTX Strict `large/xlarge`。
- `ZG-HW-014`：GPU task container MUST 使用 NVIDIA CDI `--device` 绑定与 discovered MIG UUID 对应的单一设备；CDI spec 缺失/过期、绑定失败或用户尝试覆盖 GPU 可见性变量时 MUST fail closed。

### 9.2 节点容量模型

```text
inventory = discovered MIG instances keyed by their driver-assigned UUID
free(profile_class) = discovered instances(profile_class)
                    - active leases
                    - resident workers                         # idle resident still occupies its UUID
large_capacity = count(free(profile_class >= 48GB and < 96GB))
xlarge_capacity = count(free(profile_class >= 96GB))
```

禁止：

- 将 `large_free` / `xlarge_free` 当作独立容量真相；它们必须从真实 profile/UUID inventory 推导。
- 将物理 GPU 的 profile 组合推断为可组合的 half-slices；实际 MIG inventory 是容量真相。
- 让两个 `large` 租约绑定同一个 MIG UUID。
- 把 resident worker 的空闲 GPU 当作“可用”再授予其他 Space。

要求：

- `ZG-HW-020`：Scheduler MUST 用事务/compare-and-swap 预留具体 MIG UUID 或其唯一 slot lease；失败则重新选节点。
- `ZG-HW-021`：Node Agent MUST 在 allow 前再次校验 GPU UUID 仍属于该租约；防止节点重启后 UUID 变化。
- `ZG-HW-022`：节点 drain 时 MUST 停止新租约，已有租约按策略完成或迁移（v1 只支持完成/中止）。
- `ZG-HW-023`：resident worker 驱逐 MUST 先停止/终止 worker，再释放 MIG UUID；不得先释放容量再杀进程。
- `ZG-HW-024`：节点重启后 MUST 重新枚举 GPU/MIG UUID，并使旧租约失效；不得复用旧 UUID 映射。
- `ZG-HW-025`：容量计算 MUST 以真实 MIG UUID/profile 清单为唯一真相；`large/xlarge` 只是经验证 profile 的调度类别视图。

### 9.3 GPU 隔离

- 推荐 MIG：每个 `large` 绑定一个约 48GB MIG 实例；`xlarge` 绑定约 96GB 的整卡级 MIG 实例或整卡。
- 若设备/驱动没有具备硬件隔离的 48GB/96GB profile，Strict Mode 不提供该 GPU。MPS、CUDA_VISIBLE_DEVICES、设备 cgroup、显存软配额都不能单独提供显存隔离，禁止作为 MIG 等价替代。
- MIG 配置由 NVIDIA GPU Operator 的声明式节点配置管理；ZeroTGPU Node Agent 只发现并消费已创建的实例。运行中重配是单物理 GPU 维护工作，不是每个 Space 请求的调度动作。
- 任务容器必须通过 NVIDIA CDI 的单一设备名（Podman `--device nvidia.com/gpu=<physical-index>:<mig-device-index>`）暴露租约指定的 MIG 实例；仅设置 `NVIDIA_VISIBLE_DEVICES`/`CUDA_VISIBLE_DEVICES` 不构成设备访问控制。宿主 CDI spec 必须与 GPU Operator 当前 MIG inventory 一致。
- resident worker 空闲时：
  - 方案 A（推荐）：SIGSTOP 暂停 worker，保留 CUDA 上下文；下一次 reuse grant 时 SIGCONT。
  - 方案 B：保留设备访问但由 sidecar 监控；发现无租约 GPU 活动则 kill。
  - 方案 C：release 时 revoke 设备访问；但会破坏 CUDA 上下文，导致复用失败，不推荐。
- 跨 Space 不得共享 MIG 实例、CUDA 上下文、共享内存、offload 文件。

要求：

- `ZG-HW-030`：没有有效租约/reuse grant 的容器 MUST 未被注入租约的 CDI GPU device；仅有设备节点存在或 CUDA 环境变量不够。
- `ZG-HW-031`：`allow` 前租约 GPU MUST NOT 作为可用 CUDA 设备；`allow` 后只暴露租约指定的 MIG UUID。
- `ZG-HW-032`：release/abort 后 MUST 清理 GPU 进程和显存上下文；不得删除或修改节点级 MIG 配置，下一个租户不得读取残留。
- `ZG-HW-033`：resident worker 的暂停/恢复 MUST 不改变官方客户端的 worker 复用语义；不能要求客户端重新 allow。
- `ZG-HW-034`：GPU 清理 MUST 包括：杀死残留租户进程、清理 offload/UDS/共享内存并核验实例归属；常规 release 不得 reset MIG。整卡/MIG 重置仅允许在节点被 fencing 且所有租约结束的维护流程中执行。
- `ZG-HW-035`：节点 MUST 支持按 GPU UUID 查询当前租约、Space、PID；用于审计和故障排查。
---

## 10. Hub 兼容 API（L3 Space-runtime 子集）

L3 不是 L2 runtime compatibility 的前置条件；但完整 Plombir + ZeroTGPU
Space 平台配置必须实现本章明确列出的 runtime/hardware/quota/logs 子集。
公开 `/api/spaces/...` 路由由 Plombir 进行身份认证与授权，再调用
ZeroTGPU 私有 runtime-provider API；ZeroTGPU Device API 仍是独立的
Space-sidecar 到调度器调用面。该要求不扩展为完整 Hub API 兼容。  
本章以 `huggingface_hub==2.5.0.dev0` 的 `_space_api.py` / `hf_api.py` 为准（E1）。

### 10.1 Space runtime

```http
GET /api/spaces/{repo_id}/runtime
Authorization: Bearer <hf_token>
```

响应需能被 `huggingface_hub._space_api.SpaceRuntime` 解析：

```json
{
  "stage": "RUNNING",
  "hardware": {
    "current": "zero-a10g",
    "requested": "zero-a10g"
  },
  "gcTimeout": -1,
  "storage": "small",
  "devMode": false,
  "volumes": []
}
```

`SpaceRuntime.__init__` 的实际读取逻辑（E1）：

```python
self.stage = data["stage"]
self.hardware = (data.get("hardware") or {}).get("current")
self.requested_hardware = (data.get("hardware") or {}).get("requested")
self.sleep_time = data.get("gcTimeout")
self.storage = data.get("storage")
self.dev_mode = data.get("devMode", False)
self.hot_reloading = SpaceHotReloading(raw_hr) if (raw_hr := data.get("hotReloading")) is not None else None
self.volumes = [Volume(**v) for v in raw_volumes] if raw_volumes is not None else None
self.raw = data
```

要求：

- `ZG-HUB-001`：`stage` MUST 使用 `SpaceStage` 的 12 个值之一；不得返回小写或未知值。
- `ZG-HUB-002`：`hardware.current/requested` MUST 可被 `SpaceHardware` 解析。`huggingface_hub` 当前枚举的 ZeroGPU wire 值是 `zero-a10g`（显示名 ZeroGPU）；服务端 MUST 返回 `zero-a10g`，不得返回 `zero-gpu`（虽然 Python 不做枚举校验，但 `zero-gpu` 不是官方 wire 值）。
- `ZG-HUB-003`：`gcTimeout` 对应 Space 休眠时间；`-1` 表示不休眠；与 HF 语义一致。
- `ZG-HUB-004`：`storage` MUST 为 `small|medium|large` 或省略；不得返回其他值。
- `ZG-HUB-005`：`devMode` 缺省为 `false`；`hotReloading` 可选，若返回必须包含 `status` 和 `replicaStatuses`。
- `ZG-HUB-006`：`volumes` 可选；每个 volume 必须包含 `type`、`source`、`mountPath`，可选 `revision`、`readOnly`、`path`。
- `ZG-HUB-007`：响应可以带额外字段；`SpaceRuntime.raw` 会保留它们，不得因为多余字段失败。
- `ZG-HUB-008`：`repo_id` 的路径参数必须支持 `namespace/name`；私有 Space 的 403/404 语义与 HF 一致。
- `ZG-HUB-009`：`wait_for_space()` 必须能在 `BUILDING`、`RUNNING_BUILDING`、`APP_STARTING`、`RUNNING_APP_STARTING` 上继续轮询，在 `RUNNING`/`BUILD_ERROR`/`RUNTIME_ERROR`/`CONFIG_ERROR`/`NO_APP_FILE`/`STOPPED`/`PAUSED`/`DELETING` 上终止。

### 10.2 请求/设置硬件

```http
POST /api/spaces/{repo_id}/hardware
Content-Type: application/json

{"flavor": "zero-a10g", "sleepTimeSeconds": -1}
```

`request_space_hardware()` 的实际 payload（E1）：

```python
payload = {"flavor": hardware}
if sleep_time is not None:
    payload["sleepTimeSeconds"] = sleep_time
```

响应：同 `SpaceRuntime`。

要求：

- `ZG-HUB-010`：MUST 校验 principal 的 hosting limit（Free 2 / PRO 10 / Org 50）和 `zero-a10g` 可用容量。
- `ZG-HUB-011`：切换硬件 MUST 触发 Space revision/重启；旧租约按策略完成或中止。
- `ZG-HUB-012`：不支持 ZeroGPU 的节点池 MUST 返回 400/409，不得接受后静默降级到 CPU。
- `ZG-HUB-013`：`sleepTimeSeconds=-1` MUST 表示不休眠；其他整数表示空闲多少秒后休眠；`gcTimeout` 必须回显。
- `ZG-HUB-014`：`SpaceHardware` 枚举还包含 `rtx-pro-6000` 等值；L3 可以支持这些普通 GPU flavor，但 ZeroGPU 兼容只要求 `zero-a10g`。

### 10.3 休眠、暂停、重启、Dev Mode

| 操作 | 官方客户端 | Endpoint | Payload |
|---|---|---|---|
| 设置休眠 | `set_space_sleep_time()` | `POST /api/spaces/{repo_id}/sleeptime` | `{"seconds": <int>}` |
| 暂停 | `pause_space()` | `POST /api/spaces/{repo_id}/pause` | 无 |
| 重启 | `restart_space(factory_reboot=...)` | `POST /api/spaces/{repo_id}/restart` | `?factory=true`（可选） |
| 开启 Dev Mode | `enable_space_dev_mode()` | `POST /api/spaces/{repo_id}/dev-mode` | `{"enabled": true}` |
| 关闭 Dev Mode | `disable_space_dev_mode()` | `POST /api/spaces/{repo_id}/dev-mode` | `{"enabled": false}` |

要求：

- `ZG-HUB-020`：这些接口 MUST 返回 `SpaceRuntime`（除明确无响应外）；客户端会直接 `SpaceRuntime(r.json())`。
- `ZG-HUB-021`：pause MUST 停止新租约；restart MUST 递增 revision 并重建 Space 容器。
- `ZG-HUB-022`：`factory=true` MUST 触发 factory reboot（清空构建缓存/重新构建）；不得忽略。
- `ZG-HUB-023`：Dev Mode 只影响应用重启，不应停止 Space 容器；与官方语义一致。
- `ZG-HUB-024`：这些接口可在单独的 L2-only 部署中省略；完整平台配置必须实现本规范列出的 Space 生命周期接口。

### 10.4 ZeroGPU 配额

```http
GET /api/spaces/zero-gpu/quota
Authorization: Bearer <hf_token>
```

响应：

```json
{
  "base": 2400,
  "current": 1810,
  "resetsAt": "2026-09-30T09:12:03Z",
  "overquotaUsed": 0
}
```

`ZeroGpuQuota.__init__`（E1）：

```python
self.base = data["base"]
self.remaining = data["current"]
self.resets_at = parse_datetime(resets_at) if (resets_at := data.get("resetsAt")) is not None else None
self.overquota_used = data.get("overquotaUsed")
```

要求：

- `ZG-HUB-030`：字段 MUST 与 `huggingface_hub.ZeroGpuQuota` 一致；`base/current/overquotaUsed` 单位为 GPU-seconds。
- `ZG-HUB-031`：未认证 MUST 401；token 缺少 billing 读权限 MUST 403，并返回可读错误。
- `ZG-HUB-032`：`resetsAt` 为 null 表示尚未使用；否则为 RFC 3339 UTC。
- `ZG-HUB-033`：`current` 是剩余额度，不是已用额度；`base - current` 才是已用。
- `ZG-HUB-034`：`overquotaUsed` 可为 null/省略；表示未使用 paid credits。
- `ZG-HUB-035`：该接口 SHOULD 支持 `hf spaces zero-gpu quota` CLI（`huggingface_hub.cli.spaces`）。
- `ZG-HUB-036`：匿名请求没有 principal，MUST 401；不得返回 Space 共享池的匿名额度。

### 10.5 硬件列表

```http
GET /api/spaces/hardware
```

响应是 `JobHardwareInfo` 数组：

```json
[
  {
    "name": "zero-a10g",
    "prettyName": "ZeroGPU",
    "cpu": "8 vCPU",
    "ram": "32 GB",
    "ephemeralStorage": "50 GB",
    "accelerator": {
      "type": "gpu",
      "model": "RTX Pro 6000 Blackwell",
      "quantity": "1",
      "vram": "96 GB",
      "manufacturer": "Nvidia"
    },
    "unitCostMicroUSD": 0,
    "unitCostUSD": 0.0,
    "unitLabel": "minute"
  }
]
```

要求：

- `ZG-HUB-040`：字段 MUST 使用 `name/prettyName/cpu/ram/ephemeralStorage/accelerator/unitCostMicroUSD/unitCostUSD/unitLabel`；`JobHardwareInfo` 会直接读取这些 key。
- `ZG-HUB-041`：`accelerator` 可为 null；若存在，必须包含 `type/model/quantity/vram/manufacturer`。
- `ZG-HUB-042`：`ephemeralStorage` 可省略（默认 `N/A`）；其他字段必需。
- `ZG-HUB-043`：ZeroGPU 可以是 `unitCostUSD=0`（免费层）或实际价格；不要为了“看起来免费”而隐藏 paid tier 的价格。
- `ZG-HUB-044`：列表 SHOULD 包含 `cpu-basic`、`zero-a10g` 和普通 GPU flavor；至少包含 `zero-a10g`。

### 10.6 Space 日志（SSE）

```http
GET /api/spaces/{repo_id}/logs/{run|build}
Authorization: Bearer <hf_token>
```

官方客户端 `_fetch_space_logs_sse()`（E1）：

- Endpoint：`{endpoint}/api/spaces/{repo_id}/logs/{log_type}`，`log_type = "build" if build else "run"`。
- 只解析以 `data: {` 开头的行；空 `data:` 是 keep-alive，会被跳过。
- 事件 JSON 至少包含 `data` 和 `timestamp`；`fetch_space_logs()` 返回 `event["data"]`。
- `follow=False`：读超时 5s；只返回服务器 `Date` + 1s 之前的缓冲日志。
- `follow=True`：最多重试 5 次；退避 1–10s；按事件 index/`timestamp` 去重。
- 404/403 等永久错误立即抛出，不重试。
- 连接提前结束（`DecodingError`）在 no-follow 模式下视为正常结束。

要求：

- `ZG-HUB-050`：SSE 行 MUST 以 `data: {` 开头；JSON 必须包含 `data`（字符串）和 `timestamp`（RFC 3339）。
- `ZG-HUB-051`：keep-alive MUST 使用空 `data:` 行，不得发送注释行（客户端只筛 `data: {`）。
- `ZG-HUB-052`：`follow=false` MUST 在 5s 内返回当前缓冲；不得阻塞到任务结束。
- `ZG-HUB-053`：`follow=true` MUST 支持断线重连；事件 `timestamp` 必须单调，便于客户端去重。
- `ZG-HUB-054`：日志 MUST 脱敏 secrets/token/用户输入输出；不得把 `allowToken` 写入日志。
- `ZG-HUB-055`：`build` 日志和 `run` 日志必须分开；构建失败时 `build` 可用，运行失败时 `run` 可用。
- `ZG-HUB-056`：不要复用 Device API 的 SSE 格式；L3 logs 是 `data: {"data": "...", "timestamp": "..."}`，与 `/schedule` 的 `event:` 格式不同。

### 10.7 `huggingface_hub` 兼容验收

```python
from huggingface_hub import HfApi

api = HfApi(endpoint="https://zerotgpu.example.com")
runtime = api.get_space_runtime("owner/space")
assert runtime.stage == "RUNNING"
assert runtime.hardware == "zero-a10g"

quota = api.get_zero_gpu_quota()
print(quota.base, quota.remaining, quota.resets_at)

hardware = api.list_spaces_hardware()
assert any(hw.name == "zero-a10g" for hw in hardware)

for line in api.fetch_space_logs("owner/space", follow=False):
    print(line, end="")
```

要求：

- `ZG-HUB-060`：上述调用 MUST 在不修改 `huggingface_hub` 的情况下工作（仅改 endpoint/token）。
- `ZG-HUB-061`：`SpaceRuntime`/`ZeroGpuQuota` 的 dataclass 解析不得因多余字段失败；响应可带扩展字段。
- `ZG-HUB-062`：如果只实现 Device API，MUST 在 README 中明确 L1/L2，不宣称 `huggingface_hub` 兼容。
- `ZG-HUB-063`：`wait_for_space()` MUST 在 `APP_STARTING`/`RUNNING_APP_STARTING` 上继续轮询，不得提前返回。
- `ZG-HUB-064`：`pause_space()`/`restart_space()` 的返回必须能被 `SpaceRuntime` 解析；不得返回 `{"ok": true}`。

### 10.8 L3 的边界

- L3 不要求实现 HF Hub 的模型/数据集/社交功能。
- L3 不要求与 HF 生产 billing 系统一致；只要求字段/语义可解析。
- L3 的 `zero-a10g` 是历史 wire 名，不代表真实 A10G；ZeroGPU 实际硬件是 RTX Pro 6000 Blackwell。文档必须解释这一点，避免用户误解。
- 日志/事件接口可在 L2-only 部署中省略；完整平台配置必须支持本规范列出的日志接口，才能通过平台级验收。

---

## 11. 安全规范

### 11.1 租约与 GPU 隔离

- `ZG-SEC-001`：没有有效租约/reuse grant 的进程 MUST 无法把真实 GPU 作为 CUDA 设备使用；设备节点访问必须由 cgroup/eBPF/运行时限制，CUDA 模拟不得把模拟设备伪装成可执行真实 kernel 的设备。
- `ZG-SEC-002`：`allow` 前租约 GPU MUST NOT 作为可用 CUDA 设备；`allow` 后只暴露租约指定的 MIG UUID。
- `ZG-SEC-003`：`allowToken` MUST 绑定 `space_id + revision + gpu_uuid + pid + expiry`；不得跨 Space/跨节点重用。
- `ZG-SEC-004`：`allow` MUST 校验 PID 的 cgroup、UID、容器 ID；PID 1 一律拒绝。
- `ZG-SEC-005`：release/abort 后 MUST 清理 GPU 进程、显存、MIG 配置；下一个租户不得读取残留。
- `ZG-SEC-006`：resident worker 空闲时 MUST 被暂停或监控；不得在没有租约的情况下继续执行 CUDA kernel。
- `ZG-SEC-007`：`nvidiaUUID` 必须是节点上真实存在且属于该租约的 GPU/MIG UUID；allow 时复核，防止 UUID 伪造/过期。
- `ZG-SEC-008`：跨 Space 不得共享 MIG 实例、CUDA 上下文、共享内存、offload 文件、UDS。

### 11.2 身份与 token

- `ZG-SEC-010`：`X-IP-Token` MUST 验证签名和 `exp`；如 token 带 `aud`/`iss` 则 MUST 校验；不得只 base64 解码。验证失败时不得授予已认证配额，应回退匿名或由边缘返回 401。
- `ZG-SEC-011`：`X-IP-Token` MUST 通过 TLS 或回环/UDS 传输；不得写入 URL 日志/访问日志；sidecar 需脱敏。
- `ZG-SEC-012`：`Authorization: Bearer hf_...` MUST 通过 Hub whoami/introspection 验证；缓存时间 ≤ 5 分钟；撤销后尽快失效。
- `ZG-SEC-013`：匿名身份 MUST 使用 Space 级共享池；可以叠加 IP hash 速率限制，但不得改变共享池配额语义。不得存储原始 IP。
- `ZG-SEC-014`：管理 API MUST 使用独立 admin scope；Space 运行时 token 不得调用管理 API。
- `ZG-SEC-015`：所有 token/secret MUST 支持轮换；轮换期间允许旧 token 短时间重叠。
- `ZG-SEC-016`：官方客户端 `verify=False`；如果 Device API 不是回环/UDS，必须由 sidecar 终止 TLS 并使用 mTLS 到 Scheduler；不得把公网 TLS 当作唯一安全边界。
- `ZG-SEC-017`：`allowToken` 在查询字符串中传输，必须避免被反代访问日志记录；建议 sidecar 使用 UDS/回环，并在日志中脱敏。

### 11.3 容器与供应链

- `ZG-SEC-020`：Space 容器 MUST 非 root、只读根 FS、drop capabilities、seccomp/AppArmor、网络策略最小化。
- `ZG-SEC-021`：不得把宿主机 Docker/Podman socket、`/dev/nvidiactl` 管理接口、`nvidia-smi` 写权限暴露给用户代码。
- `ZG-SEC-022`：镜像 MUST 固定 digest；禁止用户代码在运行时拉取任意镜像（Strict Mode）。
- `ZG-SEC-023`：secrets MUST 以文件/临时环境注入，任务结束清理；日志/事件/异常必须脱敏。
- `ZG-SEC-024`：Space 之间 MUST 网络隔离；默认禁止访问其他 Space/控制面；Device API 只允许 sidecar。
- `ZG-SEC-025`：审计日志 MUST 记录 schedule/allow/release/deny/abort、principal、space、lease、GPU、原因；保留期可配置。
- `ZG-SEC-026`：`/proc/driver/nvidia/gpus` 只读挂载不得暴露可写控制面；用户代码不得修改 `Model:`。
- `ZG-SEC-027`：`ZEROGPU_OFFLOAD_DIR` 必须是每 Space 隔离的目录；不得让不同 Space 共享同一个 offload 路径。
- `ZG-SEC-028`：worker 子进程继承的 FDs 必须在 `worker_init` 关闭；sidecar/控制面 FD 不得进入用户进程。

### 11.4 滥用与配额

- `ZG-SEC-030`：匿名共享池必须防止“换 IP 绕过”；IP 限流、并发限制、Space 维度限制可以作为外层防护。
- `ZG-SEC-031`：同一 token 的并发请求必须受 `max_concurrency` 和配额预留约束；不得通过并发请求超卖。
- `ZG-SEC-032`：`taskId` 可被用户代码伪造/复用；不得作为安全边界。
- `ZG-SEC-033`：`cgroupPath` 是客户端自报；不得单独作为身份凭证；必须用 sidecar 身份 + `/proc/<pid>/cgroup` 复核。
- `ZG-SEC-034`：`/queue-size` 不得泄露其他 Space 的队列详情；只返回聚合数字。
- `ZG-SEC-035`：错误消息不得泄露内部节点、GPU UUID、其他租户信息；可以返回 trace_id 供支持排查。

---

## 12. 可观测性与 SLO

### 12.1 指标

建议命名 `zerotgpu_zerogpu_*`：

| 指标 | 类型 | 标签 |
|---|---|---|
| `zerotgpu_zerogpu_schedule_requests_total` | counter | `result`, `tier`, `size`, `queuing_reason` |
| `zerotgpu_zerogpu_queue_depth` | gauge | `reason=node` / `reason=concurrency`, `tier`, `size` |
| `zerotgpu_zerogpu_queue_wait_seconds` | histogram | `tier`, `size`, `reason` |
| `zerotgpu_zerogpu_lease_active` | gauge | `node`, `gpu_size` |
| `zerotgpu_zerogpu_lease_duration_seconds` | histogram | `gpu_size`, `result`, `reuse` |
| `zerotgpu_zerogpu_quota_used_seconds_total` | counter | `tier`, `principal_type`, `reuse` |
| `zerotgpu_zerogpu_quota_reserved_seconds` | gauge | `tier`, `size` |
| `zerotgpu_zerogpu_quota_rejected_total` | counter | `reason` |
| `zerotgpu_zerogpu_startup_report_total` | counter | `result` |
| `zerotgpu_zerogpu_allow_total` | counter | `result` |
| `zerotgpu_zerogpu_release_total` | counter | `result`, `fail`, `reuse` |
| `zerotgpu_zerogpu_orphan_leases` | gauge | `node`, `reason` |
| `zerotgpu_zerogpu_resident_workers` | gauge | `state`, `node` |
| `zerotgpu_zerogpu_resident_evictions_total` | counter | `reason` |
| `zerotgpu_zerogpu_gpu_half_slices_free` | gauge | `node`, `profile` |
| `zerotgpu_zerogpu_gpu_utilization` | gauge | `node`, `gpu_uuid` |
| `zerotgpu_zerogpu_preemption_total` | counter | `reason` |
| `zerotgpu_zerogpu_config_profile_total` | counter | `model`, `fallback` |
| `zerotgpu_zerogpu_pack_bytes` | histogram | `result` |
| `zerotgpu_zerogpu_pack_seconds` | histogram | `result` |
| `zerotgpu_zerogpu_sse_disconnects_total` | counter | `phase=queue` / `phase=grant` |
| `zerotgpu_zerogpu_reuse_grants_total` | counter | `tier`, `size` |
| `zerotgpu_zerogpu_token_fallback_total` | counter | `reason` |
| `zerotgpu_zerogpu_billing_seconds_total` | counter | `tier`, `size`, `reuse` |
| `zerotgpu_zerogpu_billing_mismatch_total` | counter | `reason` |

### 12.2 日志与追踪

- 结构化 JSON 日志；字段：`ts`、`level`、`service`、`trace_id`、`space_id`、`revision`、`lease_id`、`grant_id`、`principal_hash`、`node_id`、`gpu_uuid`、`event`、`reuse`。
- 不记录：原始 token、secret、用户输入/输出、完整 IP、`allowToken`。
- 每个 `/schedule` 请求生成 `trace_id`，贯穿 sidecar → scheduler → node → worker 事件。
- SSE/任务事件保留至少 24h，支持按 job/lease 查询。
- 关键事件：`schedule.received`、`schedule.queued`、`schedule.granted`、`schedule.rejected`、`allow.ok`、`allow.denied`、`release.ok`、`lease.orphan`、`worker.reuse`、`worker.evicted`、`pack.ok`、`pack.fail`、`config.fallback`。
- 日志中 `durationSeconds`、`gpuSize`、`requested_quota_secs` 必须可查，便于排查 double-factor。

### 12.3 SLO（建议）

| 指标 | 目标 |
|---|---|
| `/schedule` 立即获批 p95 | < 100ms（不含排队） |
| `/allow` p95 | < 50ms |
| `/release` p95 | < 100ms |
| 队列等待（PRO）p95 | < 30s（正常负载） |
| 租约泄漏 | 0（24h 内 orphan=0） |
| Device API 可用性 | 99.9% |
| startup-report 成功率 | 99.9% |
| 配额账本一致性 | 100%（对账无差异） |
| `torch.pack()` 失败率 | < 0.1%（O_DIRECT/磁盘问题除外） |
| resident worker 驱逐 p95 | < 5s |
| SSE 事件丢失 | 0（按 C9 测试） |
| 复用授权计费遗漏 | 0（C11） |

### 12.4 告警

必须告警：

- `orphan_leases > 0` 持续 5 分钟。
- `billing_mismatch_total > 0`。
- `config_profile_total{fallback="true"} > 0` 且节点是 RTX Pro 6000。
- `pack_fail` 连续 3 次。
- `release_total{result="409"} > 0`（客户端会抛错）。
- `release_total{result="204", reuse="true"} > 0`（复用计费错误）。
- `sse_disconnects` 异常升高。
- `quota_reserved_seconds` 长期不回落（预留泄漏）。
- `resident_workers{state="idle"}` 接近容量上限（容量被空闲 worker 占满）。

---

## 13. 验收与一致性测试

### 13.1 测试层级

- **单元**：参数校验、状态机、配额取整、优先级排序、token 校验、`duration.seconds`/`round()` 边界。
- **集成**：Device API + Scheduler + Node Agent + fake GPU；SSE/allow/release 全链路；pydantic v1/v2。
- **端到端**：真实 Gradio Space + 官方 `spaces` 包 + 真实 GPU/MIG；Gradio 4/5/6/7 矩阵。
- **一致性**：官方客户端源码路径逐条回放；直接 import `spaces.zero.api.sse_parse`。
- **混沌**：节点宕机、worker crash、SSE 断连、租约过期、TiKV 故障、磁盘满、O_DIRECT 不支持。
- **安全**：PID 1、cgroup 伪造、token 重放、跨 Space 租约、secret 泄漏、resident worker 越权。
- **性能**：100+ 并发 Space、24h soak、内存/显存泄漏、队列公平性、worker 复用率。

### 13.2 关键验收场景（Given/When/Then）

#### C1：未修改的 Gradio Space 真实执行

```gherkin
Given 一个只依赖官方 spaces 包的 Gradio Space
And 模型在模块顶层 pipe.to("cuda")
When 访问页面并调用 @spaces.GPU 函数
Then 函数在真实 GPU 上执行并返回正确结果
And 日志显示 /schedule → /allow → /release
And 没有使用 EchoModelAdapter 或伪结果
And torch.cuda.get_device_name() 在 @spaces.GPU 内是真实设备名
```

#### C2：装饰器语义

```gherkin
Given @spaces.GPU、@spaces.GPU(duration=120)、@spaces.GPU(duration=callable, size="xlarge")
When 分别调用
Then 默认 duration=60、动态 duration 收到相同 args/kwargs、xlarge 配额按 2×
And async 函数在 ZeroGPU 模式抛 NotImplementedError，在非 ZeroGPU 模式原样返回
And generator 能流式 yield 并在断连时释放
And 不可 pickle 参数触发 release(fail=true)
And 同一函数重复装饰返回第一次的 wrapper
And @spaces.GPU(45) 等价于 duration=45
And @spaces.GPU("xlarge") 等价于 size="xlarge"
And 非法 size 不在装饰时崩溃，服务端返回 400
```

#### C3：SSE 队列

```gherkin
Given 节点无空闲 half-slice
When 客户端 POST /schedule
Then 返回 200 text/event-stream
And 每 15s 收到 event: ping
When 60s 内仍无 GPU
Then 收到 event: failed
And 客户端抛 ZeroGPUQueueTimeout
And 预留配额被释放
```

#### C4：配额分支

```gherkin
Given free 用户已使用 295s
When 请求 durationSeconds=10
Then 返回 429，X-Approve-Result=quota-exceeded
And body.left=5
And body.wait>0
And 不产生租约

When 请求 durationSeconds=0
Then 返回 429，X-Approve-Result=illegal-duration
And body.wait<0
And 客户端抛 ZeroGPUIllegalDuration

When 服务器返回 wait=0
Then 客户端抛 ZeroGPUQuotaExceeded，消息包含 "runs limit"

When 服务器返回 X-Approve-Result=pending-overquota-exceeded
Then 客户端抛 ZeroGPUPendingCreditsExceeded
```

#### C5：allow/release 安全

```gherkin
Given 一个有效 allowToken
When 使用 pid=1 调用 /allow
Then 返回 403
And 租约仍为 ADMITTED
When 使用不属于该 Space cgroup 的 pid 调用 /allow
Then 返回 403
When 使用正确 pid 调用 /allow
Then 恰好返回 200，租约 RUNNING
When 再次 /release
Then 200，按实际时间扣费，重复 release 不重复扣费

When /release 返回 204
Then 客户端警告 "GPU device not used" 并返回 None
When /release 返回 404
Then 客户端 warning 并返回 None
When /release 返回 409
Then 客户端抛 RuntimeError
```

#### C6：容量不超卖

```gherkin
Given 节点只有 2 个 half-slices
When 同时调度 2 个 xlarge
Then 只批准 1 个，另一个排队或 503
And 不会出现两个 xlarge 同时绑定同一 GPU

Given 一个 resident worker 空闲占用 1 个 half-slice
When 调度一个 large
Then 只有在剩余容量足够时才批准
And 不得把 resident 占用的 half-slice 再卖一次
```

#### C7：Hub 兼容（L3）

```gherkin
Given huggingface_hub 指向 ZeroTGPU endpoint
When 调用 get_space_runtime / request_space_hardware / set_space_sleep_time / pause_space / restart_space / get_zero_gpu_quota / list_spaces_hardware / fetch_space_logs
Then 返回对象可被官方 dataclass 解析
And 字段值与 ZeroTGPU 内部状态一致
And fetch_space_logs 能处理 data: {"data": "...", "timestamp": "..."}
```

#### C8：启动与 startup-report

```gherkin
Given SPACES_ZERO_GPU=true 且 SPACES_ZERO_DEVICE_API_URL 指向 sidecar
When Gradio 应用启动
Then spaces 在任何 CUDA 初始化之前导入
And torch.pack() 在 startup-report 之前完成
And startup-report 成功后才对外服务

When startup-report 连续 3 次 404
Then 客户端抛 RuntimeError("Error while initializing ZeroGPU: NotFound")
And Space 进入 RUNTIME_ERROR

When startup-report 返回 500
Then 客户端立即抛 RuntimeError("...Unknown")
And 不重试
```

#### C9：SSE framing 与官方解析器

```gherkin
Given 服务端发送 event: ping\n\n
Then spaces.zero.api.sse_parse(chunk) 返回 QueueEvent(event="ping")

Given 服务端发送 event: succeeded\ndata: {...}\n\n
Then sse_parse 返回 ScheduleResponse

Given 服务端把 ping 和 succeeded 放在同一个 chunk
Then sse_parse 只返回 ping，succeeded 被静默丢弃
And 这是官方解析器的已知缺陷；服务端必须通过“一个事件一个 chunk + 重复 succeeded”缓解

Given 服务端把 succeeded 拆成两个 chunk
Then sse_parse 在第一个 chunk 上 AssertionError
And 客户端不会优雅处理；必须禁止
```

#### C10：RemoteProtocolError 重试

```gherkin
Given 客户端在排队时 SSE 连接被代理切断
When 客户端捕获 RemoteProtocolError
Then 它用同一个 taskId 重新 POST /schedule
And 第二次请求没有显式 gpuSize（官方 bug；回退 default_gpu_size()，通常为 None，服务端按 large 处理）
And 第一次请求如果已 grant，服务端在 allow_ttl 后回收
And 不得复用第一次的 xlarge grant
```

#### C11：worker 复用计费

```gherkin
Given 第一次调用 @spaces.GPU 完成
And worker 仍存活，parent 已 release 第一次 token
When 第二次调用同一函数
Then /schedule 返回 idle=true
And 客户端复用 worker，不调用 /allow
And 父进程用第二次 token /release
Then 服务端返回 200（不是 204）
And 按 grant→release 计费
And 客户端不打印 "GPU device not used"
And 配额账本只扣一次
```

#### C12：pydantic v1/v2

```gherkin
Given pydantic 1.x 和 2.x 两个环境
When 解析 ScheduleResponse、QuotaInfos（wait 为 int/float/ISO 8601）、ScheduleMetadata
Then 两个版本都成功
And left 为整数时成功
And wait=-1.5 时解析为负数 timedelta
And 非法 X-Authenticated 值在两个版本都抛 ValidationError
```

#### C13：L3 日志/硬件/配额

```gherkin
Given huggingface_hub 2.5.0.dev0
When 调用 list_spaces_hardware()
Then 至少有一个 name="zero-a10g"，且字段完整

When 调用 fetch_space_logs(follow=False)
Then 5s 内返回缓冲日志，行内容为 data 字段
And 空 data: keep-alive 被跳过

When 调用 get_zero_gpu_quota()
Then base/current/resetsAt/overquotaUsed 可解析
And 401 时抛 HfHubHTTPError，不当作 404 Space
```

#### C14：配置探测与 duration_factor

```gherkin
Given 节点是 RTX Pro 6000，容器内 /proc/driver/nvidia/gpus/*/information 的 Model 正确
When spaces.zero.config.get_config() 被调用
Then 返回 model="NVIDIA RTX PRO 6000 Blackwell Server Edition"
And duration_factor=1.5
And xlarge_threshold=45097156608

Given torch.pack() 的 total_size 超过 xlarge_threshold 且应用未显式 size="xlarge"
When 官方客户端构造 /schedule 请求
Then durationSeconds 不乘 duration_factor
And 请求不包含 gpuSize
And 服务端按 large 预占（不得擅自按 xlarge 预占）

Given /proc/driver/nvidia/gpus 不可读
When get_config() 被调用
Then 回退 H200：duration_factor=1.0，xlarge_threshold=null
And Strict Mode 告警/拒绝
```

#### C15：O_DIRECT 与 offload

```gherkin
Given ZEROGPU_OFFLOAD_DIR 位于支持 O_DIRECT 的 ext4/xfs
When 启动打包大模型
Then torch.pack() 成功，生成 offload 文件
And torch.move() 在 worker 内成功恢复

Given ZEROGPU_OFFLOAD_DIR 位于 tmpfs
When torch.pack() 尝试 O_DIRECT
Then 返回 EINVAL，Space 进入 RUNTIME_ERROR
And 不得静默降级到 buffered I/O
```

#### C16：Gradio 版本矩阵

```gherkin
Given Gradio 4/5/6
When import spaces
Then spaces.zero.gradio.patch() 被调用
And startup-report 在 lifespan startup 发生

Given Gradio 7+
When import spaces
Then 不调用 gradio.patch()
And 必须使用原生集成或显式 spaces.startup()
And 否则 startup-report 不发生，测试必须失败
```

#### C17：token 回退

```gherkin
Given X-IP-Token 是过期 JWT
When /schedule
Then 服务端不授予已认证配额
And 回退匿名共享池，省略 X-Authenticated
And 客户端 warning "Falling back to IP-based quotas"

Given token 签名无效但未过期
When /schedule
Then 不得信任 payload；按匿名或 401
```

#### C18：匿名共享池

```gherkin
Given 同一 Space 的匿名用户 A 已使用 120s
When 匿名用户 B 从另一个 IP 调用同一 Space
Then B 也被拒绝（共享池耗尽）
And 不能通过换 IP 绕过

Given 另一个 Space 的匿名用户
Then 它有自己的 120s 共享池
```

### 13.3 一致性矩阵

| 官方客户端路径 | 必须测试 | 源码 |
|---|---|---|
| `api_client()` `verify=False`/timeout 60 | C10/C17 | `client.py:48-54` |
| `startup_report()` 200/404/500 | C8 | `client.py:57-66` |
| `get_duration_seconds()` `.seconds`/factor/round | C2/C14 | `client.py:93-102` |
| `schedule()` 参数/headers | C1/C3/C4 | `client.py:105-160`、`api.py:94-142` |
| `sse_parse()` ping/failed/succeeded | C9 | `api.py:61-82` |
| `QuotaInfos` 分支顺序 | C4/C12 | `client.py:125-190` |
| `RemoteProtocolError` 重试 | C10 | `client.py:196-201` |
| `allow()` PID 1/200 | C5 | `client.py:264-268` |
| `release()` 204/404/409 | C5 | `client.py:274-305` |
| `get_queue_size()` 裸数字 | C3 | `api.py:180-184` |
| `@spaces.GPU` effect-free/cache/async/legacy | C2 | `decorator.py:71-127` |
| fork worker/allow/reuse | C1/C11 | `wrappers.py:58-235` |
| generator/stop_event/timeout | C2 | `wrappers.py:282-442` |
| `torch.patch/unpatch/pack/move/init` | C1/C15 | `torch/patching.py:299-470` |
| `static.py` 模拟常量 | C14 | `torch/static.py:14-40` |
| `configs.json` 探测/fallback | C14 | `zero/config.py:22-49`、`configs.json` |
| Gradio patch/7+ | C16 | `zero/__init__.py:22-31`、`zero/gradio.py:126-174` |
| `middleware` lifespan startup | C8 | `middleware.py:31-55` |
| `SpaceRuntime` 字段 | C7 | `_space_api.py:201-250` |
| `ZeroGpuQuota` 字段 | C7/C13 | `_space_api.py:406-432` |
| `fetch_space_logs` SSE | C13 | `hf_api.py:8724-8806` |
| `list_spaces_hardware` | C13 | `hf_api.py:8265-8310` |

### 13.4 级别退出标准

| 级别 | 退出标准 |
|---|---|
| **L1** | C3/C4/C5/C8/C9/C10/C12 通过；官方客户端未修改；无 orphan/重复扣费；SSE framing 测试通过 |
| **L2** | L1 + C1/C2/C11/C14/C15/C16/C17/C18 通过；真实 Gradio Space 端到端；worker 复用计费正确；配置探测正确；O_DIRECT 成功 |
| **L3** | L2 + C7/C13 通过；`huggingface_hub` 无修改调用成功；日志/硬件/配额字段完整 |

### 13.5 兼容性认证报告

每次发布必须生成 `conformance-report.json`，至少包含：

```json
{
  "spec_version": "1.1",
  "spaces_version": "0.52.0.dev5",
  "huggingface_hub_version": "2.5.0.dev0",
  "python_versions": ["3.10.13", "3.12.12"],
  "pydantic_versions": ["1.10.x", "2.13.x"],
  "gradio_versions": ["4.x", "5.x", "6.x", "7.x"],
  "torch_versions": ["2.8.0", "2.13.0"],
  "level": "L2",
  "scenarios": {
    "C1": "pass",
    "C2": "pass",
    "C3": "pass",
    "C4": "pass",
    "C5": "pass",
    "C6": "pass",
    "C8": "pass",
    "C9": "pass",
    "C10": "pass",
    "C11": "pass",
    "C12": "pass",
    "C14": "pass",
    "C15": "pass",
    "C16": "pass",
    "C17": "pass",
    "C18": "pass"
  },
  "known_limitations": [
    "C-Service not claimed",
    "SSE chunk coalescing mitigated but not theoretically eliminated",
    "Gradio 7 requires native integration"
  ]
}
```

要求：

- `ZG-TEST-001`：没有 `conformance-report.json` 的构建不得宣称 L1/L2/L3。
- `ZG-TEST-002`：报告中的版本必须与实际运行版本一致；不得手写。
- `ZG-TEST-003`：任何 `known_limitations` 必须在 README/发布说明中同步。
- `ZG-TEST-004`：C9/C11/C14 是“容易假通过”的场景，必须有原始 chunk/账本/探测日志作为证据。
---

## 14. 现有实现差距（Gap Analysis）

> 代码差距基线：2026-12-02。placement epoch fencing、device grant 生命周期（`/schedule`、SSE 排队、`/allow`、`/release`、`/revoke`）、配额预留/结算账本、SHA-256 token 摘要、PID/cgroup 校验、CDI + cgroup v2/eBPF 设备访问与 gRPC mTLS 均已实现；workspace 单元测试通过，但尚未运行官方客户端 conformance 或 Linux/GPU 硬件验收。
>
> 结论：ZeroTGPU 当前仍为 **L0（语法相似）**。它与 L2 的差距不在 Device API 端点本身，而在 **官方 `spaces` 运行时、真实用户函数执行、跨存储事务/崩溃恢复与硬件验收**。

### 14.1 能力判定总表

| 能力 | 当前状态 | L2 要求 | 判定 |
|---|---|---|---|
| `@spaces.GPU` 语法 | 自研 `python-sdk/zerotgpu` 提供同名装饰器 | 使用官方 `spaces` 包 | ❌ 仅 L0 |
| Device API | `/startup-report`、`/schedule`（含 SSE 排队票据）、`/allow`、`/release`、`/queue-size` 与签名身份绑定均已实现 | 官方 `spaces` 客户端回放、chunk 纪律与 C9/C10/C14 一致性测试 | ❌ 未做 conformance，不能宣称 L1 |
| 租约 | grant 生命周期、SHA-256 token 摘要、Space/revision/PID/GPU 绑定、allow/release/revoke 与审计查询已实现 | 复用租约计费、TTL 回收与跨存储事务/崩溃恢复 | ⚠️ |
| Space 运行时 | Gateway + Scheduler placement 启动/停止长驻 Node Agent 容器，并带 readiness 回报 | Ingress、revision rollout、官方 `spaces` 进程内 fork worker | ❌ |
| CUDA 模拟 | 无 | `torch.patch/pack/move/init` | ❌ |
| 用户函数执行 | 当前 Worker 要求显式 adapter；尚未执行 Space 原函数 | 在真实 GPU 执行原函数 | ❌ |
| 配额账本 | 24h 窗口、预留/结算、overquota 与持久化已实现 | HF 五档 tier 语义与匿名 Space 共享池 | ⚠️ |
| 匿名档位 | 匿名请求使用全局 `hf-device-anonymous` scope；`UserTier` 仍无 `Anonymous` | Space 级共享池 120s/24h | ❌ |
| MIG 容量 | 心跳上报真实 MIG slot；Scheduler 按 UUID 预留 grant 并对 quota 失败补偿 | 跨 key 原子事务、陈旧心跳/并发派发验收 | ⚠️ |
| 官方客户端回放 | 无 | Conformance Harness | ❌ |
| L3 Hub API | 无 | runtime/hardware/quota/logs | ❌（完整平台目标必需） |

### 14.2 协议层差距

| 现状 | 证据 | 差距 | 优先级 |
|---|---|---|---|
| `GET /queue-size`、签名身份绑定的 startup-report、`/schedule`（含 SSE 排队票据）、`/allow`、`/release`、`/revoke` 已实现 | `crates/api-gateway/src/routes/mod.rs`、`device_identity.rs`、`space_store.rs`、`crates/global-scheduler/src/{lib.rs,service.rs,state.rs}` | 官方客户端回放/chunk 纪律、Space 侧 fork worker 触发与 C9/C10/C14 验收未完成；不能宣称 L1 兼容 | P0 |
| `PredictPayload` 只有 `user_id/space_id/tier/gpu_size/duration_hint_secs/image_ref/env_vars/secrets` | 同文件 `:80-92` | 无 `cgroupPath`、`taskId`、`enableQueue`、`tokenVersion`、`token`；无 `allowToken` | P0 |
| `/predict` 不接受 `function_name/args/kwargs` | 网关结构体与 `python-sdk/zerotgpu/client.py` 不一致 | 用户函数参数无法到达执行端 | P0 |
| `/schedule` 已有 SSE 排队票据（ping/failed/succeeded 事件） | `crates/api-gateway/src/routes/mod.rs`、`crates/global-scheduler/src/state.rs` | 尚未由官方 `sse_parse()` 按 chunk 回放验证；重复 `succeeded` 缓解与客户端断连 orphan 回收需一致性测试 | P0 |
| 本地 JWT + 静态 enterprise-token 仍用于 `/predict`；Device API 使用签名 placement 身份与 SHA-256 token scope | `crates/api-gateway/src/auth.rs`、`device_identity.rs`、`routes/mod.rs` | 官方 `X-IP-Token` 语义、token 回退与五档 tier 映射未验证 | P0 |
| `x-approve-result`、`x-queuing-reason`、`x-authenticated` 已按官方枚举返回 | `crates/api-gateway/src/routes/mod.rs` | 需 conformance 验证所有分支与非法值处理 | P0 |
| 新增 device grant RPC 已携带 principal/quota scope/cgroup/task id/grant id | `crates/proto-definitions/proto/scheduler.proto` | 旧 `SubmitTaskRequest` 仍无这些字段；两协议面未统一 | P0 |
| `duration_hint * 1.5` 统一超时 | `crates/global-scheduler/src/lib.rs:650`、`:681` | 未区分 size/profile；xlarge 被错误乘 1.5 | P1 |

### 14.3 运行时层差距

| 现状 | 证据 | 差距 | 优先级 |
|---|---|---|---|
| Scheduler 通过持久 StateStore CAS 分配带 epoch 的 Space placement，并提供 get/claim/transition gRPC；Gateway 依赖 Scheduler placement 路由到 Node Agent，Start/Stop 携带 epoch；签名 `/startup-report` 推进 Scheduler 与 Space Store 的 readiness 状态 | `crates/global-scheduler/src/state.rs`、`crates/global-scheduler/src/service.rs`、`crates/proto-definitions/proto/scheduler.proto`、`crates/api-gateway/src/routes/mod.rs`、`device_identity.rs`、`space_store.rs`、`crates/node-agent/src/service.rs` | Space Store 与 Scheduler 仍是两套存储、未实现跨存储事务及完整迁移；gRPC mTLS 与证书白名单已配置，但 workload identity 绑定与轮换流程未验收；没有应用端口探测/Ingress/流量切换或 revision rollout/rollback；startup-report 尚未接入官方 Space fork worker | P0（架构级） |
| node-agent 保留每任务 Podman + UDS worker 路径，并提供按 Space/revision 命名的 detached-container `StartSpace`/`StopSpace` RPC；容器可注入 ZeroGPU Device API URL；孤儿清理器仅清理带 `job-id` 的任务容器 | `crates/node-agent/src/service.rs`、`container_runtime.rs`、`reaper.rs`、`crates/proto-definitions/proto/scheduler.proto` | 长驻容器尚无端口发布/Ingress、应用监听探测、官方 `spaces` fork worker 集成或 PID/cgroup GPU 授权 | P0（架构级） |
| 默认不再隐式选择 Echo；未配置 `ZEROTGPU_MODEL_ADAPTER` 时 Worker 明确失败，但执行路径仍只调 adapter | `worker-runtime/python_worker.py::_load_model_adapter`、`_execute_inference` | 避免合成结果伪装成功；仍未执行 Space 用户函数 | P0 |
| 自研 `class spaces`，默认 `duration=30`，装饰时校验 size，async 走 `to_thread` | `python-sdk/zerotgpu/decorator.py:18`、`:30-38`、`:90-93` | 与官方语义不符；不得进入 L2 生产路径 | P0 |
| 无 CUDA 模拟、`torch.pack/move/init`、bad-fork 检查 | — | 根级 `.to("cuda")` 直接失败 | P0 |
| 无 `/proc/driver/nvidia/gpus` 探测 | — | `get_config()` 会回退 H200，`duration_factor` 变 1.0 | P1 |
| 无 O_DIRECT offload 卷 | — | `torch.pack()` 在 tmpfs/部分 overlay 上 `EINVAL` | P1 |
| checkpoint 是 JSON 占位，不是张量序列化 | `crates/node-agent/src/checkpoint.rs:273`、`:303` | 不能宣称“断点恢复” | P2（文档修正） |
| AoT 是本地缓存/占位 | `crates/node-agent/*` | 与 AOTInductor 不同；不得当作兼容卖点 | P2（文档修正） |

### 14.4 调度与配额层差距

| 现状 | 证据 | 差距 | 优先级 |
|---|---|---|---|
| `UserTier` 只有 `Free/Pro/Enterprise`；权重 1.0/1.5/3.0 | `crates/gittins-engine/src/lib.rs:41-45` | 缺 Anonymous、Team；层次与 HF 的 Low/Medium/Highest 不对应 | P0 |
| Scheduler 的 device grant 要求 Space placement ready，按 UUID CAS 预留 GPU，并对 quota 预留失败补偿；token 仅存 SHA-256 摘要；grant/allow/release/revoke 已通过 gRPC 与 HTTP 暴露 | `crates/global-scheduler/src/lib.rs`、`service.rs`、`state.rs`、`crates/api-gateway/src/routes/mod.rs` | 跨 key 补偿仍有崩溃窗口；Strict Mode 优先级、HF 五档权益/匿名池与 resident worker 复用计费未实现 | P0 |
| `GpuSize::quota_multiplier()` 已是 1/2 | `gittins-engine` | 此值不是设备隔离或全局原子资源预留；没有 scheduler 持久化 UUID lease | P0 |
| ADAPT 为主排序，VFT 软约束 | `crates/global-scheduler/src/lib.rs`、`gittins-engine/src/vft.rs` | Strict Mode 需 tier→quota→duration 优先，ADAPT 只做 tie-breaker | P0 |
| 软队列每轮只派发一个 | `global-scheduler` | 吞吐不足；队列积压 | P1 |
| `dispatch_hard` 过期任务直接删除 | `global-scheduler` | 无 `failed` 状态/审计；配额无法对账 | P1 |
| 无 resident worker 概念 | — | 复用路径无法计费，容量会被空闲 worker 占满 | P0 |

ZeroGPU Space 启动回报需要配置 `ZEROTGPU_DEVICE_API_BASE_URL` 和至少 32 字节的 `ZEROTGPU_DEVICE_API_SIGNING_SECRET`；所有 Gateway 副本必须使用相同签名密钥。生产环境的 Device API URL 必须经 HTTPS 暴露（开发/测试仅允许 loopback HTTP）。这只启用签名 readiness 回报，不代表服务间 mTLS、官方 Device API 调度端点或应用 Ingress 已完成。

### 14.5 硬件与节点层差距

| 现状 | 证据 | 差距 | 优先级 |
|---|---|---|---|
| 历史方案曾写 H200 MIG 3g.71gb/7g.141gb | `docs/ARCHITECTURE_v4_FINAL.md`；SDK 配置见 `python-sdk/README.md` | H200 配置仅为历史方案；当前以驱动 inventory 和本规范的 RTX Strict profile 要求为准 | P2（文档） |
| NodeHeartbeat 已携带 Unix `heartbeat_at_secs`；旧/零时间戳按 stale fail-closed；Space grant 仅从其 ready placement 所在节点挑选 GPU UUID | `crates/node-agent/src/heartbeat.rs`、`scheduler.proto`、`crates/global-scheduler/src/state.rs`、`crates/global-scheduler/src/lib.rs` | 设备 lease 与 grant/quota 仍为跨 key 补偿式写入；无崩溃重协调与硬件验收 | P0 |
| `large_free`/`xlarge_free` 容量 | `crates/node-agent/src/heartbeat.rs`、`scheduler.proto` | 由节点空闲真实 MIG slot 派生；任务调度仍依赖心跳快照，Space grant 路径虽然已按时间戳拒绝陈旧节点，仍需集群并发压力和故障注入验收 | P0 |
| Node Agent inventory | `crates/runtime-bridge/src/nvml.rs`、`crates/node-agent/src/worker_pool.rs` | 已增加多 GPU UUID/profile/model 只读发现、RTX PRO 精确 profile allowlist 和 CDI 单实例绑定；尚未在目标 GPU/CDI 节点验证 | P0（硬件验收） |
| MIG profile 配置 | GPU Operator/节点部署配置 | Node Agent 不再创建/重置实例；部署依赖管理员预置 Operator MIG config，并在布局变化后刷新 CDI spec | P0（部署前置条件） |
| GPU 清理/租约撤销 | `crates/node-agent/src/{container_runtime.rs,device_access.rs,service.rs}` | CDI 单实例注入、grant/release/revoke 与 PID/cgroup/UID fencing 已实现；跨租户清理与崩溃恢复仍需硬件故障注入验收 | P0 |
| 无 `/proc/driver/nvidia/gpus` 只读挂载 | — | 配置探测失败 | P1 |
| 无 `xlarge_threshold` 处理 | — | 缺省请求仍按 large；应记录客户端 quirk，不擅自预占 2× | P1 |

### 14.6 安全与多租户差距

| 现状 | 差距 | 优先级 |
|---|---|---|
| grant 仅存 SHA-256 token 摘要；allow 校验 PID/cgroup/UID 与 Space 归属 | 跨租户句柄回收、崩溃后残留上下文仍需故障注入验证 | P0 |
| `release` / `revoke` 已撤销 grant 并回收设备访问 | resident worker 的复用租约与 TTL 未实现 | P0 |
| Podman 网络 `none` + env secrets + CDI 单实例注入 | 缺 capabilities、seccomp、只读根 FS 的系统化验证 | P1 |
| `allowToken` 以摘要持久化，明文仅通过本地响应传递 | 需验证访问日志不含明文 token | P0 |
| Space audit 与 grant 生命周期事件可查询 | 计费对账与跨存储事务审计未完成 | P0 |
| 无跨 Space GPU 清理验证 | 显存/共享内存/offload 残留 | P1 |

### 14.7 可观测性与测试差距

| 现状 | 差距 | 优先级 |
|---|---|---|
| 有 Prometheus 指标、任务事件历史/SSE | 缺租约、配额、队列原因、orphan、resident、pack、config fallback 指标 | P1 |
| 无 Conformance Harness | 无法证明官方客户端可用 | P0 |
| 无 pydantic v1/v2、Gradio 4–7、PyTorch 2.8–2.13 矩阵 | 版本升级即可能破坏 | P1 |
| 无真实 GPU/MIG E2E | 只能证明“接口形状” | P0（L2 出口） |
| 无计费对账 | 重复扣费/漏记无法发现 | P0 |

### 14.8 架构冲突清单（必须显式解决）

| # | 冲突 | 现有假设 | HF 要求 | 结论 |
|---|---|---|---|---|
| A1 | 执行单元 | 每任务一个 Podman 容器 | 一个 Space 容器内 `fork` worker | 必须新增 Space Runtime；旧模型保留给 `/predict` |
| A2 | 用户代码 | worker 调固定 adapter | worker 执行任意用户函数 | 必须改为函数分发 + pickle 协议 |
| A3 | Space | 元数据记录 | 长期运行进程 + revision + readiness | 必须新增生命周期管理 |
| A4 | 容量 | `large_free`/`xlarge_free` 独立 | half-slice 原子记账 | 必须改为单一容量池 |
| A5 | 排序 | ADAPT 主排序 | tier/quota/duration 优先 | Strict Mode 降级 ADAPT |
| A6 | 身份 | 本地 JWT/静态 token | `X-IP-Token` + 匿名共享池 | 必须新增 principal 解析与回退 |
| A7 | 释放 | 任务结束即销毁 | worker 复用 + reuse grant | 必须新增 resident 生命周期 |

### 14.9 缺口优先级与阻塞关系

```text
P0（不做就无法宣称 L1/L2）
  ├─ Space Runtime（A1/A3）
  ├─ Device API + Lease（A6）
  ├─ Quota Ledger（A4 的账本部分）
  ├─ 官方客户端 Conformance Harness
  └─ 真实 GPU 执行用户函数（A2）

P1（不做则“能跑但不可信/不可运营”）
  ├─ half-slice 原子容量 + resident 记账
  ├─ SSE chunk 纪律 + 重复 succeeded
  ├─ config 探测 + duration_factor 按 profile
  ├─ O_DIRECT offload
  ├─ 审计/指标/对账
  └─ Gradio 4–7 / pydantic 1–2 矩阵

P2（L3 或增强）
  ├─ Hub runtime/hardware/quota/logs
  ├─ aging/公平性
  ├─ 多 GPU 并发
  └─ checkpoint/AoT（当前为占位，先修正文档）
```

**不可宣称清单（当前）**：

- 不得称“HF ZeroGPU 兼容”“ZeroGPU runtime compatible”“可直接运行 HF ZeroGPU Space”。
- 不得称“支持根级 `.to("cuda")`”“支持 worker 复用”“支持匿名配额”。
- 不得把 `crates/node-agent` 的 checkpoint/AoT 占位描述为官方 AoT/断点恢复。
- 可以称：“受 HF ZeroGPU 启发的自托管 GPU 调度平台原型（L0）”。

---

## 15. 迁移路线图

> 原则：**先证明协议，再证明运行时，最后证明平台**。  
> 任何阶段都不允许修改官方 `spaces` 包来“让测试通过”；如果确实需要 patch，必须有上游 issue/PR 与 vendor diff，并在发布说明中披露（`ZG-COMP-002`）。

### Phase 0：规范冻结与测试基座（1–2 周）

**交付物**

- 评审并冻结本规范 v1.2；L2 是运行时兼容门槛，完整平台配置还必须达到 L3 Space-runtime API 子集。
- 新增配置 `scheduling.profile = hf-zerogpu | adapt-research`，默认 `adapt-research`，避免影响现有行为。
- 新增 `compat.hf_zerogpu.enabled=false` feature flag；`/predict` 路径不变。
- 建立 `tests/compat/`：
  - 官方 `spaces==0.52.0.dev5` 源码依赖（只读，不得 vendored 修改）；
  - fake Device API（可注入 200/429/SSE/断连）；
  - `ChunkWriter`（精确控制 SSE chunk 边界）；
  - 官方 `sse_parse()` 直接导入测试；
  - pydantic 1.x/2.x 双环境。
- 修正文档：硬件（RTX Pro 6000）、TiKV/InMemory、ADAPT 命名、`docs/AGENTS.md` 过时描述；显著标注当前 L0。

**出口标准**

- CI 能在无 GPU 环境跑完协议回放（C3/C4/C5/C8/C9/C10/C12）。
- 文档不再出现“已兼容/已支持 ZeroGPU”的未实现表述。
- `conformance-report.json` 能生成，`level` 字段为 `"L0"`。

**风险**

- 若此阶段直接改运行时，会把协议缺陷和运行时缺陷混在一起，无法定位。

### Phase 1：Device API + 租约 + 配额账本（3–4 周）

**交付物**

- 实现 `/startup-report`、`/schedule`、`/allow`、`/release`、`/queue-size`。
- Lease Store：`allowToken`、`grant_id`、状态机、TTL、orphan 回收。
- Quota Ledger：24h 窗口、预留/结算、匿名 Space 共享池、overquota 上限。
- `X-IP-Token` 解析/验签/回退；`X-Authenticated`/`X-Queuing-Reason`/`X-Approve-Result` 枚举。
- SSE：一个事件一个 chunk、ping、60s 队列超时、断连取消、重复 `succeeded` 缓解。
- 调度器 half-slice 原子预留的最小实现（先单节点）。
- 审计事件与核心指标。

**出口标准**

- C3/C4/C5/C8/C9/C10/C12 全过；官方客户端未修改。
- 无重复扣费、无 orphan 租约（24h soak）。
- `release` 200/204/404/409 行为与 6.5 完全一致。
- `durationSeconds` 无二次乘 `duration_factor`。

**风险**

- 时空侧：`taskId` 被误当幂等键；必须用 `grant_id`。
- SSE 合并：代理/压缩会破坏 chunk；CI 必须用 `ChunkWriter` 做负向测试。

### Phase 2：Space Runtime + 真实函数执行（4–6 周）

**交付物**

- Space 容器/Pod 生命周期：创建、启动、readiness、revision、停止、清理。
- 官方 `spaces` 包 + Gradio 4–6 patch；Gradio 7 走原生集成或显式 `spaces.startup()`。
- 启动顺序：`import spaces` → CUDA 模拟 → 模型根级 `.to("cuda")` → `torch.pack()` → `/startup-report`。
- `torch.pack/move/init`、O_DIRECT offload 卷、bad-fork 检查、config 探测。
- fork worker：`/allow(pid)`、`torch.unpatch/init/move`、执行用户函数、pickle 结果、`/release`。
- worker 复用：`idle=true`、不重复 `/allow`、reuse grant 计费、resident 驱逐。
- 生成器、异常、不可 pickle 参数、`decorated_cache`、async 拒绝。
- 至少 5 个 sample Space：diffusers 文生图、transformers 文本生成、embedding、音频、生成器流式。

**出口标准**

- C1/C2/C11/C14/C15/C16/C17/C18 全过。
- 官方 `spaces` 包未修改；`import spaces` 解析到官方包。
- 真实 GPU 上函数输出与 CPU 参考一致（容差内）。
- worker 复用不打印 “GPU device not used”，账本只扣一次。
- `torch.pack()` 在 ext4/xfs 上成功，在 tmpfs 上明确失败。

**风险**

- Gradio 版本差异大；必须锁定矩阵并把 7+ 单列。
- O_DIRECT 在 overlayfs 上的支持取决于内核/底层 FS；部署前必须做节点自检。
- 大模型 pack 时间/磁盘可能超过 Space 启动预算；需要预热与容量规划。

### Phase 3：硬件/容量/严格调度（3–5 周）

**交付物**

- RTX PRO 6000 Blackwell 节点；从目标驱动枚举并验证 48GB/96GB MIG profile；`large`/`xlarge` 映射来自真实 profile，不硬编码 H200 profile 名。
- GPU Operator 声明式 MIG 配置、节点 fencing/排空与重发现流程；ZeroTGPU 运行时只读实例清单，禁止无 fencing 的 `nvidia-smi` MIG 重配。
- MIG UUID 原子租约；resident worker 计入容量；驱逐顺序（先停进程，再释放容量）。
- Strict Mode 字典序：tier → quota bucket → duration bucket → xlarge penalty → ADAPT → FIFO。
- aging（仅同 tier）、队列超时、硬超时 abort、节点 drain、GPU 清理/重置。
- 节点自检：`/proc/driver/nvidia/gpus`、O_DIRECT、NVML、MIG profile 清单、驱动/CUDA 版本和 UUID 唯一性。

**出口标准**

- C6 通过；24h soak 无超卖、无 orphan、无跨租户残留。
- 节点故障/重启后旧租约全部失效，UUID 映射重建。
- Strict Mode 下 PRO 任务不被匿名/Free 压过；短任务优先可复现。
- resident idle 不计费但占容量；驱逐后容量正确回收。

**风险**

- 没有硬件支持的 48GB/96GB MIG profile 时，该节点不进入 HF Strict 池；不得用“软限制”冒充。
- `xlarge` 长期占用整卡会降低 `large` 吞吐；需要容量配比与队列策略。

### Phase 4：Hub Space-runtime 兼容 API（2–4 周，完整平台必需）

**交付物**

- `GET /api/spaces/{repo_id}/runtime`
- `POST /api/spaces/{repo_id}/hardware`
- `POST /api/spaces/{repo_id}/sleeptime`
- `POST /api/spaces/{repo_id}/pause`
- `POST /api/spaces/{repo_id}/restart`
- `POST /api/spaces/{repo_id}/dev-mode`
- `GET /api/spaces/zero-gpu/quota`
- `GET /api/spaces/hardware`
- `GET /api/spaces/{repo_id}/logs/{run|build}`（SSE）

**出口标准**

- C7/C13 通过；`huggingface_hub==2.5.0.dev0` 无修改调用成功。
- `SpaceRuntime`、`ZeroGpuQuota`、`JobHardwareInfo` 字段完整；多余字段不导致失败。
- 日志 `data: {"data": "...", "timestamp": "..."}` 可被 `fetch_space_logs()` 解析。

**风险**

- L3 容易被误认为“完整 Hub”；README 必须限定为“Space runtime/hardware/quota/logs 子集”。

### Phase 5：生产加固（持续）

- 安全审计/渗透测试：PID 1、cgroup 伪造、token 重放、跨 Space 租约、设备逃逸。
- 混沌：节点宕机、worker crash、SSE 断连、TiKV 故障、磁盘满、O_DIRECT 失败。
- 性能：100+ Space、1000+ 并发排队、7 天 soak、worker 复用率、pack 吞吐。
- 配额对账：每日 `reserved + used + overquota` 与账本一致；差异告警。
- 版本漂移：每周对最新 `spaces`/`huggingface_hub` 跑 Harness；失败即开 issue。

### 依赖关系与禁止顺序

```text
Phase 0 ──▶ Phase 1 ──▶ Phase 2 ──▶ Phase 3 ──▶ Phase 4
                │            │
                └─ 可并行：配额账本、审计、指标
                             └─ 可并行：O_DIRECT/节点自检
```

禁止：

- 在 Phase 1 之前做 L3（会掩盖 Device API 缺陷）。
- 在 Phase 2 之前宣称“可运行 ZeroGPU Space”。
- 用自研 `spaces` 包替代官方包来“先跑通”。
- 为了通过 E2E 修改官方客户端/解析器。

---

## 16. 开放问题与产品决策

> 以下仍需结合真实部署参数确认；D10/D11 已由平台架构基线作出推荐决策。  
> “建议”是本规范推荐的默认值，不是 HF 官方承诺。

| ID | 问题 | 选项 | 建议 | 影响章节 | 阻塞 |
|---|---|---|---|---|---|
| D1 | 单次请求最大时长 | 60 / 120 / 300 / 按 tier | 120s，可配置；超过按 `illegal-duration` | 6.3.7、8.4 | 是 |
| D2 | 是否实现 runs limit | 无 / 每窗口次数 | 默认关闭；启用时用 `wait=0` + `runs-exceeded` | 6.3.5、8.3 | 否 |
| D3 | resident worker 空闲 TTL | 30 / 120 / 300s | 120s；按节点显存/排队压力自适应 | 5.4、9.3 | 是 |
| D4 | Gradio 7+ 集成方式 | 等待原生 / 显式 `spaces.startup()` / fork patch | 原生优先；否则应用显式 startup，并在镜像文档标注 | 7.3、13.2 C16 | 是 |
| D5 | 匿名外层限流 | 无 / 每 IP 速率 / 每 Space 并发 | 每 IP 速率 + 每 Space 并发；不得改共享池配额 | 5.5、8.3、11.4 | 是 |
| D6 | 是否支持 H200 legacy | 不支持 / 独立 profile | 独立 `h200-legacy`，不算 Strict；文档标注 | 9.1 | 否 |
| D7 | L3 是否包含 logs | 否 / 是 | 是（L3 的价值主要在排障）；否则明确“L3-lite” | 10.6 | 否 |
| D8 | 计费取整 | floor / round / ceil | `ceil(actual_gpu_secs)`；与文档示例一致 | 8.4 | 是 |
| D9 | 失败是否退款 | 不退 / 全退 / 按阶段 | 默认不退；`fail=true` 仍计费；退款是显式策略 | 8.4.5 | 是 |
| D10 | Device API 部署形态 | Gateway 直连 / 每 Space sidecar | 采用 per-Space sidecar（回环/UDS）；sidecar 到 Scheduler 使用 workload identity/mTLS，见 [ADR-0001](../../../docs/decisions/0001-zero-space-runtime-ownership.md) | 2.1、4.3 D2 | 否（架构基线） |
| D11 | Space 隔离 | Podman / K8s | 生产 Kubernetes + GPU Operator/MIG；Podman 仅本地开发，硬件能力须经验收，见 [ADR-0001](../../../docs/decisions/0001-zero-space-runtime-ownership.md) | 14.8 A1 | 否（架构基线） |
| D12 | 每 Space 默认并发 | 1 / 2 / 按 tier | 1；显式配置才放开 | 7.7、8.1 | 是 |
| D13 | 是否保留 `xlarge_threshold` 语义 | 保留 / 禁用 | 保留官方 quirk：只影响客户端时长因子；缺省 `gpuSize` 仍按 `large`，不自动升级整卡 | 6.1.2、7.4、9.1 | 是 |
| D14 | Team/Enterprise 配额映射 | 40/60 分钟 / 统一 | Team=2400s、Enterprise=3600s；`X-Authenticated` 映射 `pro` | 8.3 | 否 |
| D15 | overquota credits 定价 | 无 / $1/10min / 自定义 | 默认关闭；启用时与官方文档口径一致并单独披露 | 8.3、8.4 | 否 |
| D16 | checkpoint/AoT 表述 | 保留 / 修正 | 修正为“实验性/占位”，不得作为 HF 兼容能力 | 14.3 | 是（文档） |
| D17 | 审计/日志保留 | 7 / 30 / 90 天 | 30 天；配额与租约审计 90 天；不含 PII | 12.2 | 否 |
| D18 | Docker/Static Space | 支持 / 不支持 | 不纳入 HF 兼容；作为扩展另立规范 | 1.2 | 否 |
| D19 | Hub 响应是否接受 `zero-gpu` | 是 / 否 | 请求可接受别名；响应只写 `zero-a10g` | 10.1 | 否 |
| D20 | SSE 重复 `succeeded` | 不重复 / 重复 2s | 重复 2s（同一 token），缓解 chunk 合并 | 6.3.4 | 否 |

**决策记录要求**

- 每个 D 项的决定必须写入 `docs/decisions/`（ADR），包含：背景、选项、决定、影响条款、回滚方式。
- 规范条款与 ADR 冲突时，以 ADR 为准，但必须同步修订规范；不得口头决定。

---

## 附录 A：请求/响应示例

> 所有示例中的 UUID/token 均为占位。  
> Device API 示例默认 `Content-Type` 已设置；实际实现必须满足 6.1.4。  
> SSE 示例用 `── chunk ──` 标注 HTTP chunk 边界；真实响应中不能出现该标记。

### A.1 `/startup-report`

```http
POST /startup-report HTTP/1.1
Host: 127.0.0.1:18080

HTTP/1.1 200 OK
Content-Length: 0
```

404 重试路径：

```text
第 1 次：404 → sleep(1)
第 2 次：404 → sleep(1)
第 3 次：404 → sleep(1) → RuntimeError("Error while initializing ZeroGPU: NotFound")
```

500 路径：

```text
第 1 次：500 → 立即 RuntimeError("Error while initializing ZeroGPU: Unknown")，不重试
```

### A.2 `/schedule` 立即获批（large / free）

```http
POST /schedule?cgroupPath=%2Fkubepods%2Fpod123&taskId=140234&enableQueue=true&tokenVersion=2&durationSeconds=90&gpuSize=large&token=eyJhbGciOi... HTTP/1.1
Host: 127.0.0.1:18080

HTTP/1.1 200 OK
Content-Type: application/json
X-Authenticated: regular
X-Approve-Result: approved

{"idle":true,"nvidiaIndex":0,"nvidiaUUID":"MIG-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee","allowToken":"zt_lease_7f3c9a2e"}
```

说明：

- `durationSeconds=90` 是客户端把 `duration=60` 乘以 `duration_factor=1.5` 后的结果。
- `X-Authenticated: regular` 对应 free；pro/team/enterprise 用 `pro`；匿名省略。
- `idle=true` 表示该 GPU 当前空闲；客户端可能复用 resident worker。

### A.3 `/schedule` 排队（SSE）

```http
POST /schedule?...&gpuSize=xlarge HTTP/1.1

HTTP/1.1 200 OK
Content-Type: text/event-stream
Cache-Control: no-cache
X-Accel-Buffering: no
X-Queuing-Reason: node
X-Approve-Result: approved

── chunk 1 ──
event: ping

── chunk 2 ──
event: ping

── chunk 3 ──
event: succeeded
data: {"idle":false,"nvidiaIndex":1,"nvidiaUUID":"MIG-11111111-2222-3333-4444-555555555555","allowToken":"zt_lease_8a4d"}

```

**硬性要求**：每个 `── chunk ──` 之间是一个独立的 HTTP chunk；不能把 `ping` 和 `succeeded` 合并，也不能把 `succeeded` 拆开。

### A.4 `/schedule` 配额不足

```http
HTTP/1.1 429 Too Many Requests
Content-Type: application/json
X-Authenticated: regular
X-Approve-Result: quota-exceeded

{"left":5,"wait":18.5}
```

客户端：

```text
ZeroGPUQuotaExceeded: You have requested 90s of GPU time but only 5s left.
Please try again in 18.5 seconds.
```

（具体文案由官方客户端拼接；服务端只需保证 `left`/`wait` 类型正确。）

### A.5 `/schedule` 时长非法

```http
HTTP/1.1 429 Too Many Requests
Content-Type: application/json
X-Approve-Result: illegal-duration

{"left":0,"wait":-1.0}
```

客户端抛 `ZeroGPUIllegalDuration`。服务端必须在 `wait < 0` 时使用该头；否则会被当成配额不足。

### A.6 `/schedule` runs 限制

```http
HTTP/1.1 429 Too Many Requests
Content-Type: application/json
X-Approve-Result: runs-exceeded

{"left":0,"wait":0}
```

客户端抛 `ZeroGPUQuotaExceeded`，消息包含 “runs limit”。

### A.7 `/schedule` 挂起 overquota 超限

```http
HTTP/1.1 429 Too Many Requests
Content-Type: application/json
X-Approve-Result: pending-overquota-exceeded

{"left":0,"wait":0}
```

客户端优先匹配该头，抛 `ZeroGPUPendingCreditsExceeded`；`wait` 值不影响分支。

### A.8 `/schedule` 参数非法

```http
HTTP/1.1 400 Bad Request
Content-Type: application/json

{"error":"invalid_argument","message":"gpuSize must be large or xlarge","trace_id":"..."}
```

客户端抛通用 `RuntimeError`。注意：`gpuSize=foo` 不在装饰时校验，必须由服务端拒绝。

### A.9 `/schedule` 代理 token 过期

```http
HTTP/1.1 401 Unauthorized
Content-Type: application/json

{"error":"proxy_token_expired","message":"Expired ZeroGPU proxy token","trace_id":"..."}
```

客户端抛 `ZeroGPUClientError("Expired ZeroGPU proxy token")`。如果边缘允许匿名回退，应优先回退而不是 401。

### A.10 `/schedule` 无可用 GPU（非队列）

```http
HTTP/1.1 503 Service Unavailable
Content-Type: application/json

{"error":"no_gpu_available","message":"No GPU was available","trace_id":"..."}
```

仅用于 `enableQueue=false` 或明确不排队路径；官方客户端始终 `enableQueue=true`，正常应走 SSE `failed`。

### A.11 `/allow`

```http
POST /allow?allowToken=zt_lease_7f3c9a2e&pid=12345 HTTP/1.1

HTTP/1.1 200 OK
Content-Length: 0
```

拒绝：

```http
HTTP/1.1 403 Forbidden
Content-Type: application/json

{"error":"pid_not_allowed","message":"PID 1 is not allowed","trace_id":"..."}
```

冲突：

```http
HTTP/1.1 409 Conflict
Content-Type: application/json

{"error":"lease_conflict","message":"allowToken already bound to pid 12346","trace_id":"..."}
```

### A.12 `/release`

成功：

```http
POST /release?allowToken=zt_lease_7f3c9a2e&fail=false HTTP/1.1

HTTP/1.1 200 OK
Content-Length: 0
```

从未使用（无 allow、无 resident）：

```http
HTTP/1.1 204 No Content
```

未知 token：

```http
HTTP/1.1 404 Not Found
```

冲突（不应发生；客户端会抛错）：

```http
HTTP/1.1 409 Conflict
Content-Type: application/json

{"error":"lease_conflict","message":"lease already released","trace_id":"..."}
```

**复用授权必须返回 200**；返回 204 会让官方客户端打印 “GPU device not used”，并可能漏记配额。

### A.13 `/queue-size`

```http
GET /queue-size HTTP/1.1

HTTP/1.1 200 OK
Content-Type: application/json

3
```

不得返回 `{"queue_size":3}`。

### A.14 L3 `GET /api/spaces/{repo_id}/runtime`

```http
HTTP/1.1 200 OK
Content-Type: application/json

{
  "stage": "RUNNING",
  "hardware": {"current": "zero-a10g", "requested": "zero-a10g"},
  "gcTimeout": -1,
  "storage": "small",
  "devMode": false,
  "hotReloading": null,
  "volumes": []
}
```

### A.15 L3 `GET /api/spaces/hardware`

```http
HTTP/1.1 200 OK
Content-Type: application/json

[
  {
    "name": "zero-a10g",
    "prettyName": "ZeroGPU",
    "cpu": "8 vCPU",
    "ram": "32 GB",
    "ephemeralStorage": "50 GB",
    "accelerator": {
      "type": "gpu",
      "model": "RTX Pro 6000 Blackwell",
      "quantity": "1",
      "vram": "96 GB",
      "manufacturer": "Nvidia"
    },
    "unitCostMicroUSD": 0,
    "unitCostUSD": 0.0,
    "unitLabel": "minute"
  }
]
```

### A.16 L3 `GET /api/spaces/zero-gpu/quota`

```http
HTTP/1.1 200 OK
Content-Type: application/json

{"base":2400,"current":1810,"resetsAt":"2026-11-12T09:12:03Z","overquotaUsed":0}
```

`current` 是剩余额度；`base - current = 590` 是已用。

### A.17 L3 日志 SSE

```http
GET /api/spaces/owner/space/logs/run HTTP/1.1
Accept: text/event-stream

HTTP/1.1 200 OK
Content-Type: text/event-stream

data: {"data":"Starting app...\n","timestamp":"2026-11-11T10:00:00.000Z"}

data: {"data":"GPU task started\n","timestamp":"2026-11-11T10:00:01.000Z"}

data:

```

注意：

- 行首必须是 `data: {`（客户端只筛这个前缀）。
- 空 `data:` 是 keep-alive。
- 不要用 `event:` 格式；这与 `/schedule` 的 SSE 不同。

### A.18 官方风格 Gradio Space

```python
import spaces
import gradio as gr
from diffusers import DiffusionPipeline

pipe = DiffusionPipeline.from_pretrained("black-forest-labs/FLUX.1-schnell")
pipe.to("cuda")  # 启动时无真实 GPU，由官方 CUDA 模拟承接

@spaces.GPU(duration=60, size="large")
def generate(prompt: str):
    return pipe(prompt).images[0]

gr.Interface(fn=generate, inputs="text", outputs="image").launch()
```

该示例必须在 L2 下无修改运行；不得要求用户改成 `@zerotgpu.GPU` 或把模型加载移进函数。

---

## 附录 B：环境变量清单

> 官方变量在 `spaces/config.py` import 时读取；import 后再改无效（E1）。  
> “Strict”列表示该变量在 `scheduling.profile=hf-zerogpu` 下的要求。

| 变量 | 来源 | 默认 | 作用 | Strict 要求 |
|---|---|---|---|---|
| `SPACES_ZERO_GPU` | 官方 | unset | `1/t/true` 启用 ZeroGPU 模式 | MUST `true` |
| `SPACES_ZERO_DEVICE_API_URL` | 官方 | unset | Device API base URL；ZeroGPU 模式下非空断言 | MUST 指向 sidecar |
| `ZEROGPU_V2` | 官方 | `true` | `true` 用 `torch/patching.py`；`false` 用 legacy | SHOULD `true` |
| `ZEROGPU_OFFLOAD_DIR` | 官方 | `~/.zerogpu/tensors` | `torch.pack()` O_DIRECT 目录 | MUST 可写且支持 O_DIRECT |
| `ZEROGPU_MMAP_AUTOPRUNE_PATTERN` | 官方 | Hugging Face 缓存 glob | pack 后清理 mmap 文件 | 按模型缓存调整 |
| `ZEROGPU_PROC_SELF_CGROUP_PATH` | 官方 | `/proc/self/cgroup` | cgroup 路径读取 | 默认即可，容器可读 |
| `ZEROGPU_CUDA_DEVICE_NAME` | 官方 | `NVIDIA H200 MIG 3g.71gb` | 仅读入 `Config`，`spaces.zero` 不使用 | ❌ 无效；不要依赖 |
| `ZEROGPU_CUDA_TOTAL_MEMORY` | 官方 | `74625056768` | 仅读入 `Config`，不使用 | ❌ 无效 |
| `ZEROGPU_CUDA_RESERVED_MEMORY` | 官方 | `0` | 仅读入 `Config`，不使用 | ❌ 无效 |
| `ZEROGPU_CUDA_CAPABILITY_MAJOR` | 官方 | `9` | 仅读入 `Config`，不使用 | ❌ 无效 |
| `ZEROGPU_CUDA_CAPABILITY_MINOR` | 官方 | `0` | 仅读入 `Config`，不使用 | ❌ 无效 |
| `ZEROGPU_CUDA_MULTI_PROCESSOR_COUNT` | 官方 | `60` | 仅读入 `Config`，不使用 | ❌ 无效 |
| `ZERO_GPU_PATCH_TORCH_DEVICE` | 官方 legacy | unset | 仅 legacy patching 使用 | 不依赖 |
| `CUDA_VISIBLE_DEVICES` | 官方 worker | — | `torch.init(nvidia_uuid)` 设置为租约 UUID | 由 worker 设置，不得被用户覆盖 |
| `ZEROTGPU_SPACE_ID` | 平台 | unset | sidecar 绑定 Space 身份 | MUST 注入且用户不可写 |
| `ZEROTGPU_SPACE_REVISION` | 平台 | unset | revision 绑定 | MUST 注入 |
| `ZEROTGPU_NODE_ID` | 平台 | unset | 节点身份 | MUST 注入 |
| `ZEROTGPU_DEVICE_API_TOKEN` | 平台 | unset | sidecar 工作负载身份 | 仅 sidecar 可见 |
| `ZEROTGPU_OFFLOAD_QUOTA_BYTES` | 平台 | 由节点容量计算 | offload 磁盘配额 | SHOULD 设置 |
| `ZEROTGPU_RESIDENT_TTL_SECONDS` | 平台 | `120` | resident worker 空闲 TTL | SHOULD 可配置 |
| `ZEROTGPU_MAX_CONCURRENCY` | 平台 | `1` | 每 Space 并发 GPU 任务 | SHOULD 可配置 |
| `ZEROTGPU_MAX_DURATION_SECONDS` | 平台 | `120` | 单次请求硬上限 | SHOULD 可配置（D1） |

**安全要求**：

- `ZEROTGPU_*` 不得出现在用户可见日志/异常中。
- `SPACES_ZERO_DEVICE_API_URL` 不得指向公网不可信地址；Strict Mode 必须是回环/UDS 或受信网络。
- `allowToken` 不通过环境变量传递；它由 `/schedule` 响应给父进程，再由父进程交给 worker。
- 任何 token/secret 不得写入镜像层或 Space 仓库。

---

## 附录 C：需求追踪矩阵

> 规则：每个 `ZG-*` 需求必须在 `conformance/manifest.yaml` 中映射到至少一个测试；没有映射的 MUST 视为发布阻塞。  
> 详见附录 F 的 Harness 设计。

### C.1 按章节汇总

| ID 段 | 主题 | 级别 | 主要验证 |
|---|---|---|---|
| `ZG-COMP-001..006` | 兼容级别与宣称 | L1–L3 | 文档审计 + `conformance-report.json` |
| `ZG-SPACE-001..005` | Space 状态机 | L2/L3 | C7/C8 |
| `ZG-LEASE-001..007` | 租约 | L1 | C5/C10/C11 |
| `ZG-RES-001..005` | resident worker | L2 | C11/C6 |
| `ZG-QTA-001..004` | 配额窗口（模型） | L1 | C4 |
| `ZG-API-001..005` | 响应体/状态码 | L1 | C3/C4/C9 |
| `ZG-API-010..015` | startup-report | L1 | C8 |
| `ZG-API-020..026` | duration/参数 | L1 | C2/C4/C14 |
| `ZG-API-027..035` | token/断连/重试 | L1 | C10/C17 |
| `ZG-API-040..055` | schedule 汇总 | L1 | C3/C4/C9 |
| `ZG-API-060..067` | allow | L1 | C5 |
| `ZG-API-070..079` | release | L1 | C5/C11 |
| `ZG-API-080..084` | queue-size | L1 | C3 |
| `ZG-RT-001..008` | 运行时环境 | L2 | C1/C14/C15/C16 |
| `ZG-RT-010..015` | 环境变量 | L2 | C14/C16 |
| `ZG-RT-020..026` | 启动顺序 | L2 | C8/C15 |
| `ZG-RT-030..039` | CUDA 模拟/pack | L2 | C1/C15 |
| `ZG-RT-040..058` | 装饰器语义 | L2 | C2 |
| `ZG-RT-060..072` | fork/worker | L2 | C1/C11 |
| `ZG-RT-080..085` | 多 GPU/并发 | L2 | C6 |
| `ZG-RT-090..093` | 错误/降级 | L2 | C8/C14/C16 |
| `ZG-SCH-001..006` | 队列模型 | L2 | C3/C6 |
| `ZG-SCH-010..018` | 严格优先级 | L2 | C6 |
| `ZG-SCH-020..024` | 公平性 | L2 | C6 |
| `ZG-QTA-010..024` | 配额档位 | L1/L2 | C4/C18 |
| `ZG-QTA-030..040` | 计费/超时 | L1/L2 | C4/C11 |
| `ZG-HW-001..012` | GPU profile | L2 | C6/C14 |
| `ZG-HW-020..025` | 节点容量 | L2 | C6 |
| `ZG-HW-030..035` | GPU 隔离 | L2 | C5/C6/安全 |
| `ZG-HUB-001..009` | L3 runtime | L3 | C7 |
| `ZG-HUB-010..014` | L3 hardware | L3 | C7 |
| `ZG-HUB-020..024` | L3 生命周期 | L3 | C7 |
| `ZG-HUB-030..036` | L3 quota | L3 | C7/C13 |
| `ZG-HUB-040..044` | L3 hardware list | L3 | C13 |
| `ZG-HUB-050..056` | L3 logs | L3 | C13 |
| `ZG-HUB-060..064` | hub 验收 | L3 | C7/C13 |
| `ZG-SEC-001..008` | 租约/隔离 | L1/L2 | C5/安全 |
| `ZG-SEC-010..017` | 身份/token | L1 | C17/安全 |
| `ZG-SEC-020..028` | 容器/供应链 | L2 | 安全 |
| `ZG-SEC-030..035` | 滥用/配额 | L1/L2 | C18/安全 |
| `ZG-TEST-001..004` | 认证报告 | L1–L3 | 发布流程 |

### C.2 P0 发布门槛（MUST）

| 需求 | 为什么是 P0 |
|---|---|
| `ZG-COMP-001/002` | 防止 L0 冒充 L2；禁止自研 `spaces` |
| `ZG-API-040..054` | 官方客户端全部调用路径 |
| `ZG-API-060..079` | 租约安全与计费 |
| `ZG-RT-001/002/020/024` | 官方包、启动顺序、pack 失败 |
| `ZG-RT-060..072` | fork worker 与真实执行 |
| `ZG-QTA-010..018/030..037` | 配额/计费正确 |
| `ZG-HW-003/020..025/030..034` | 不超卖、不残留 |
| `ZG-SEC-001..008/010..017` | 无租约无 GPU、token 安全 |
| `ZG-TEST-001..004` | 可验证的发布声明 |

### C.3 测试证据要求

- `C1`：真实 GPU 日志、worker PID、函数输出、`nvidia-smi` 快照。
- `C4`：429 响应原文、客户端异常类型、账本前后差值。
- `C5`：allow/release 状态码、PID/cgroup 记录、租约状态。
- `C9`：原始 HTTP chunk 十六进制/长度、`sse_parse()` 返回值。
- `C11`：`granted_at`/`released_at`、账本扣减、客户端无 warning。
- `C14`：`get_config()` 返回值、`/proc` 文件内容、`duration_factor`。
- `C15`：文件系统类型、O_DIRECT 返回值、pack 字节数。
- 证据必须由 CI 生成并存档；手写报告无效。

---

## 附录 D：官方源码对照索引

> 快照：`spaces==0.52.0.dev5`、`huggingface_hub==2.5.0.dev0`。  
> 行号为该快照的实际行号；升级后必须重新核对。

| 行为 | 源码位置 | 本规范章节 |
|---|---|---|
| `TOKEN_HEADER = 'X-IP-Token'` | `spaces/zero/client.py:30` | 6.1 |
| `DEFAULT_SCHEDULE_DURATION = 60` | `client.py:32` | 7.5 |
| `api_client()`：`timeout=60, verify=False` | `client.py:48` | 6.1.1 |
| `startup_report()` 404 重试/非 200 失败 | `client.py:54` | 6.2 |
| `get_duration_seconds()`：`.seconds`、factor、默认 60 | `client.py:93-102` | 6.3.2 |
| `schedule()` 参数与错误分支 | `client.py:105` | 6.3 |
| `pending-overquota-exceeded` 分支 | `client.py:140` | 6.3.5 |
| 匿名 “Space app has reached its GPU limit” | `client.py:160` | 6.3.5/8.3 |
| `RemoteProtocolError` 递归重试（丢失 `gpu_size`） | `client.py:196-201` | 6.3.9/C10 |
| `allow()`：PID 1 断言、要求 200 | `client.py:268` | 6.4 |
| `release()`：204/404/409 分支 | `client.py:274` | 6.5 |
| `_get_token_and_payload()` JWT 解码失败仅 warning | `client.py:308-316` | 6.3.8 |
| `ScheduleResponse` / `ScheduleMetadata` / `QuotaInfos` | `spaces/zero/api.py:38/45/51` | 6.3.3/6.3.5 |
| `sse_parse()` 按 chunk 解析、断言 | `api.py:61` | 6.3.4/6.7 |
| `APIClient.startup_report/schedule/allow/release/get_queue_size` | `api.py:90/94/144/155/166` | 6.2–6.6 |
| `worker_init()`：FD 关闭、allow、unpatch/init/move | `spaces/zero/wrappers.py:105` | 7.6 |
| `task_id = id(task)` | `wrappers.py:167`、`:289` | 6.1.6 |
| `worker_loop()` / `Worker` 复用 | `wrappers.py:232` | 7.6 |
| `generator_function_wrapper()` | `wrappers.py:282` | 7.5.5 |
| `GENERATOR_GLOBAL_TIMEOUT = 20*60` | `wrappers.py:47` | 7.5.5 |
| `decorated_cache` | `spaces/zero/decorator.py:23`、`:104-118` | 7.5.3 |
| `torch.patch/unpatch` | `spaces/zero/torch/patching.py:303/328` | 7.4 |
| `torch.pack/init/move/is_in_bad_fork` | `patching.py:392/411/444/450` | 7.4 |
| O_DIRECT 写/读 | `spaces/zero/torch/packing.py:108/204` | 7.4 |
| `VM_MAX_SIZE` | `packing.py:23` | 7.4 |
| `CUDA_TOTAL_MEMORY` / `CUDA_MEM_GET_INFO` | `spaces/zero/torch/static.py:19-20` | 7.4/9.1 |
| `pytorch_base_memory = 309002240` | `static.py:12` | 7.4 |
| `get_config()` 读 `/proc/driver/nvidia/gpus/*/information` | `spaces/zero/config.py:26` | 7.2/9.1 |
| `configs.json` 两套 profile | `spaces/zero/configs.json:1-20` | 9.1 |
| `zerogpu_mode_enabled/startup` | `spaces/zero/lifecycle.py:32/36` | 7.3 |
| Gradio `<7` patch 条件 | `spaces/zero/__init__.py:29-38` | 7.3 |
| ZeroGPU 启用条件 | `spaces/zero/__init__.py:41-43` | 7.2 |
| lifespan startup → `zerogpu_startup()` | `spaces/zero/middleware.py:49-53` | 7.3 |
| `SpaceStage` / `SpaceHardware` | `huggingface_hub/_space_api.py:22/68` | 5.2/10.1 |
| `SpaceRuntime` | `_space_api.py:201` | 10.1 |
| `ZeroGpuQuota` | `_space_api.py:406` | 10.3 |
| `get_space_runtime` | `huggingface_hub/hf_api.py:8245` | 10.1 |
| `list_spaces_hardware` | `hf_api.py:8265` | 10.5 |
| `get_zero_gpu_quota` | `hf_api.py:8288` | 10.3 |
| `request_space_hardware` | `hf_api.py:8329` | 10.2 |
| `set_space_sleep_time` / `pause_space` | `hf_api.py:8379/8425` | 10.3 |
| `enable/disable_space_dev_mode` | `hf_api.py:8464/8503` | 10.3 |
| `restart_space` | `hf_api.py:8548` | 10.3 |
| `_stream_sse_events` / `_fetch_space_logs_sse` | `hf_api.py:8593/8724` | 10.6 |
| `fetch_space_logs` | `hf_api.py:8743` | 10.6 |

**复核命令**（在本仓库根目录）：

```bash
# 确认版本
grep -n '^version' spaces-0.52.0.dev5/pyproject.toml
grep -n '__version__' huggingface_hub/src/huggingface_hub/__init__.py

# 确认关键行为
sed -n '90,205p' spaces-0.52.0.dev5/spaces/zero/client.py
sed -n '55,90p' spaces-0.52.0.dev5/spaces/zero/api.py
sed -n '160,260p' spaces-0.52.0.dev5/spaces/zero/wrappers.py
cat spaces-0.52.0.dev5/spaces/zero/configs.json
```

---

## 附录 E：官方行为怪癖清单

> 这些不是“可以顺手修好”的 bug；它们是必须保留并可测试的兼容行为（C-Quirk）。  
> 每条都应在 Harness 中有对应断言。

### E.1 网络与协议

| # | 怪癖 | 源码 | 服务端/平台义务 | 测试 |
|---|---|---|---|---|
| Q01 | 客户端 `verify=False` | `client.py:48` | 不能依赖 TLS 校验；使用回环/UDS/mTLS sidecar | 安全测试 |
| Q02 | 每个请求 60s 超时 | `client.py:48` | SSE ping 必须 < 60s | C9 |
| Q03 | 200/429 缺 `Content-Type` 会 `KeyError` | `api.py:94` | 所有 200/429 必须带头 | C3/C4 |
| Q04 | `X-Authenticated` 只接受 `regular` / `pro` | `api.py:45` | 匿名省略；team/enterprise 映射 `pro` | C4/C12 |
| Q05 | `X-Approve-Result` 只接受 5 个值 | `api.py:45` | 不得返回 `ok`/`free` 等 | C4/C12 |
| Q06 | `QuotaInfos.left` 必须是整数 | `api.py:51` | 不得返回浮点/字符串 | C4/C12 |
| Q07 | `wait` 可为负/0/正/ISO 8601 | `api.py:51` | 用符号表达分支，不靠 HTTP 状态扩展 | C4 |
| Q08 | 429 分支顺序固定 | `client.py:140-190` | pending 优先，其次 wait<0，然后 token，再 wait | C4 |
| Q09 | 无 token 一律 “Space app has reached its GPU limit” | `client.py:160` | 匿名共享池；不要返回 `wait=0` 冒充 runs | C18 |
| Q10 | 401 文案固定 “Expired ZeroGPU proxy token” | `client.py:261` | 只有明确拒绝时才用 401 | C17 |
| Q11 | 503 文案固定 “No GPU was available” | `client.py` | 仅非队列路径使用 | C3 |
| Q12 | 客户端不重试 allow/release/queue-size | `api.py` | 服务端必须幂等/快速成功 | C5 |
| Q13 | `RemoteProtocolError` 重试丢失 `gpuSize` | `client.py:196-201` | 第一次 grant 视为 orphan；第二次按新请求 | C10 |
| Q14 | `taskId = id(task)` 是函数级 | `wrappers.py:167` | 禁止用作幂等/调用 ID | C1/C10 |
| Q15 | `sse_parse()` 按 chunk 解析 | `api.py:61` | 一个事件一个 chunk | C9 |
| Q16 | 多事件合并会静默丢事件 | `api.py:61` | 重复 `succeeded` 缓解；禁止合并 | C9 |
| Q17 | 拆分事件会 `AssertionError` | `api.py:61` | 禁止拆分；`data:` 单行 | C9 |
| Q18 | `ping`/`failed` 不带 data | `api.py:61` | 不要塞 data 行 | C9 |
| Q19 | `queue-size` 返回裸 JSON number | `api.py:166` | 不得包对象/数组 | C3 |
| Q20 | `release` 204 触发 “GPU device not used” | `client.py:274` | 复用授权必须 200 | C11 |
| Q21 | `release` 409 抛 `RuntimeError` | `client.py:274` | 幂等释放返回 200；不要 409 | C5 |
| Q22 | `allow` 必须恰好 200 | `client.py:268` | 201/202/204 都会 assert 失败 | C5 |
| Q23 | 客户端自身拒绝 PID 1 | `client.py:268` | 服务端也必须拒绝 | C5 |

### E.2 运行时与 PyTorch

| # | 怪癖 | 源码 | 平台义务 | 测试 |
|---|---|---|---|---|
| Q24 | `ZEROGPU_CUDA_*` 是死配置 | `spaces/config.py`、`zero/torch/static.py` | 用 `configs.json` + `/proc` 探测，不靠 env | C14 |
| Q25 | 模拟层 `total_memory` 对 large/xlarge 都是整卡 | `static.py:19` | 不要按 size 改写；真实隔离在 unpatch 后 | C14 |
| Q26 | 配置探测失败回退 H200 | `zero/config.py:26` | Strict 视为配置错误；不得静默 | C14 |
| Q27 | `duration.seconds` 而非 `total_seconds()` | `client.py:99` | 负数/跨天回绕不得修正 | C2 |
| Q28 | `round()` 是银行家舍入 | `client.py` 调用处 | `.5` 边界测试 | C2 |
| Q29 | `xlarge_threshold` 只改时长因子、不改 `gpuSize` | `lifecycle.py`、`client.py:121-129` | 缺省仍按 `large`；记录 quirk；测试大模型 | C14 |
| Q30 | `torch.pack()` 使用 O_DIRECT | `packing.py:108/204` | 文件系统必须支持；tmpfs 失败 | C15 |
| Q31 | `torch.unpatch()` 必须先于 `init()` | `wrappers.py:105` | 顺序错误会初始化失败 | C1 |
| Q32 | `torch.move()` 必须先于用户函数 | `wrappers.py:105` | 不得懒加载 | C1 |
| Q33 | `decorated_cache` 忽略后续参数 | `decorator.py:104` | 重复装饰测试 | C2 |
| Q34 | `enable_queue` 忽略并 warning | `decorator.py` | 队列始终启用 | C2 |
| Q35 | `@spaces.GPU(45)` = duration | `decorator.py` | legacy 参数兼容 | C2 |
| Q36 | `@spaces.GPU("xlarge")` = size | `decorator.py` | legacy 参数兼容 | C2 |
| Q37 | async 在 ZeroGPU 模式抛 `NotImplementedError` | `decorator.py` | 非 ZeroGPU 原样返回 | C2 |
| Q38 | 非 ZeroGPU 模式 effect-free | `decorator.py` | 不得联网/申请 GPU | C2 |
| Q39 | 生成器全局超时 20 分钟 | `wrappers.py:47` | 超时异常可观测 | C2 |
| Q40 | 参数/结果必须可 pickle | `wrappers.py` | 失败 release(fail=true) | C2 |
| Q41 | 复用 worker 不再 `/allow` | `wrappers.py:105` | reuse grant 从 grant 计费 | C11 |
| Q42 | `idle=false` 丢弃旧 worker | `wrappers.py:232` | Node Agent 回收，避免泄漏 | C11 |
| Q43 | Gradio `<7` 才自动 patch | `zero/__init__.py:29-38` | 7+ 原生或显式 startup | C16 |
| Q44 | `startup-report` 404 最多 3 次调用 | `client.py:54` | 404 语义必须是“尚未注册”，不是“永久失败” | C8 |
| Q45 | `startup-report` 非 200/404 立即失败 | `client.py:54` | 5xx 不得被当成可重试 | C8 |

### E.3 L3 Hub

| # | 怪癖 | 源码 | 平台义务 | 测试 |
|---|---|---|---|---|
| Q46 | `SpaceRuntime.sleep_time` 读 `gcTimeout` | `_space_api.py:201` | 字段名不能改 | C7 |
| Q47 | `ZeroGpuQuota.remaining` 读 `current` | `_space_api.py:406` | 不能返回 `remaining` | C7 |
| Q48 | `resetsAt` 可空 | `_space_api.py:406` | 未使用时为 null | C7 |
| Q49 | `hardware.current/requested` 是嵌套对象 | `_space_api.py:201` | 不能返回字符串 | C7 |
| Q50 | 日志只筛 `data: {` | `hf_api.py:8593` | 行首必须匹配；空 `data:` 是 keep-alive | C13 |
| Q51 | `follow=False` 5s 超时 | `hf_api.py:8743` | 不得阻塞到任务结束 | C13 |
| Q52 | `follow=True` 最多 5 次重试/1–10s 退避 | `hf_api.py:8593` | 时间戳单调、可去重 | C13 |
| Q53 | `zero-a10g` 是 wire 名，不是真实 A10G | `_space_api.py:68` | 文档解释；响应不得写 `zero-gpu` | C7 |

---

## 附录 F：Conformance Harness 设计

### F.1 目标

1. 证明**未修改的官方客户端**能完成全部调用路径。
2. 证明服务端行为在 pydantic、Gradio、PyTorch 版本矩阵下稳定。
3. 把每个 `ZG-*` 需求映射到可执行测试与证据。
4. 在官方版本升级时快速发现漂移。

### F.2 目录布局（建议）

```text
conformance/
├── manifest.yaml                 # 需求 → 测试 → 证据
├── harness/
│   ├── fake_device_api.py        # 可编程 Device API（200/429/SSE/断连）
│   ├── chunk_writer.py           # 精确控制 SSE chunk 边界
│   ├── record_proxy.py           # 记录原始请求/响应/chunk
│   ├── ledger_assert.py          # 配额账本不变量
│   ├── gpu_fixture.py            # 真实/MIG/fake GPU 自检
│   └── report.py                 # 生成 conformance-report.json
├── cases/
│   ├── test_c01_runtime.py
│   ├── ...
│   └── test_c18_anonymous_pool.py
├── spaces/
│   ├── diffusers_txt2img/
│   ├── transformers_textgen/
│   ├── embedding/
│   ├── audio/
│   └── generator_stream/
└── golden/
    ├── schedule_immediate.json
    ├── schedule_sse_chunks.txt
    ├── quota_429.json
    └── hub_runtime.json
```

### F.3 测试技术

#### F.3.1 直接导入官方解析器

```python
from spaces.zero.api import sse_parse

def test_ping_chunk():
    ev = sse_parse("event: ping\n\n")
    assert ev.event == "ping"
```

这能证明服务端输出与官方解析器逐字兼容，而不是与自研 mock 兼容。

#### F.3.2 用真实 HTTP 驱动官方客户端

- 启动 `fake_device_api.py`（uvicorn），设置 `SPACES_ZERO_DEVICE_API_URL`。
- 导入官方 `spaces.zero.client.schedule()`，传入构造好的 `task_id/duration/gpu_size`。
- 只 mock 请求上下文（`spaces.zero.context`）以提供 `x-ip-token` 与断连状态；**不修改 client/api 代码**。
- 断言返回的 `ScheduleResponse`、异常类型、HTTP 状态。

#### F.3.3 ChunkWriter

```python
class ChunkWriter:
    def __init__(self, transport):
        self.transport = transport
    def event(self, payload: bytes):
        self.transport.write(payload)   # 一个事件一个 chunk
        self.transport.flush()
    def coalesce(self, *payloads):      # 负向测试：故意合并
        self.transport.write(b"".join(payloads))
        self.transport.flush()
    def split(self, payload: bytes, at: int):  # 负向测试：故意拆分
        self.transport.write(payload[:at]); self.transport.flush()
        self.transport.write(payload[at:]); self.transport.flush()
```

断言：

- `event()` → 官方解析成功。
- `coalesce(ping, succeeded)` → 只得到 `ping`（记录为已知缺陷）。
- `split(succeeded)` → `AssertionError`。

#### F.3.4 账本不变量

每个计费场景后检查：

```text
reserved_total - charged_total - refunded_total == 0
sum(ledger.charged) == sum(audit.charged)
同一 grant_id 只出现一次 charged 事件
reuse grant 的 billing_started_at == granted_at
```

#### F.3.5 真实 GPU / MIG

- 夜间流水线在真实 RTX Pro 6000 节点跑 C1/C6/C11/C14/C15。
- 节点自检：
  - `/proc/driver/nvidia/gpus/*/information` 的 `Model:`；
  - `nvidia-smi -L` 的 MIG UUID；
  - O_DIRECT 写读测试；
  - `torch.cuda.get_device_name()`（真实，unpatch 后）。
- 失败时上传：`nvidia-smi -q`、dmesg 片段、pack 日志、租约账本快照。

#### F.3.6 版本矩阵

| 维度 | 值 | 频率 |
|---|---|---|
| pydantic | 1.10.x、2.13.x | 每次 PR |
| Gradio | 4.x、5.x、6.x、7.x | 每次 PR（7 可 nightly） |
| Python | 3.10.13、3.12.12 | 每次 PR |
| PyTorch | 2.8.0、2.13.0 | nightly |
| spaces | `0.52.0.dev5`（pin）+ latest | PR + weekly |
| huggingface_hub | `2.5.0.dev0`（pin）+ latest | PR + weekly |

#### F.3.7 防作弊

- 断言 `spaces.__file__` 指向官方包路径，不是 `python-sdk/zerotgpu`。
- 断言官方包文件哈希与 pin 版本一致（允许上游 patch 时显式记录 diff）。
- 断言测试没有 monkeypatch `spaces.zero.client`/`api` 的解析函数。
- 断言 `/schedule` 请求由官方 `httpx` 发出（抓包/代理记录）。
- 断言 `conformance-report.json` 的版本来自运行时，不是环境变量/手写。

### F.4 CI 流水线

```text
stage 1: lint + 单元测试（2–5 min）
stage 2: 协议回放 + pydantic 矩阵（5–10 min）
stage 3: fake GPU E2E + SSE chunk 负向测试（10–15 min）
stage 4: 真实 GPU/MIG E2E（nightly，20–40 min）
stage 5: 版本漂移（weekly，对 latest spaces/hub）
```

失败处理：

- 协议回放失败 → 阻塞合并。
- 真实 GPU 失败 → 阻塞发布，不阻塞合并（除非改动运行时）。
- 版本漂移失败 → 开 issue，标注影响的 `ZG-*`。

### F.5 报告格式

`conformance-report.json` 必须包含：

```json
{
  "spec_version": "1.1",
  "generated_at": "2026-11-11T12:00:00Z",
  "spaces_version": "0.52.0.dev5",
  "huggingface_hub_version": "2.5.0.dev0",
  "python_versions": ["3.10.13", "3.12.12"],
  "pydantic_versions": ["1.10.x", "2.13.x"],
  "gradio_versions": ["4.x", "5.x", "6.x", "7.x"],
  "torch_versions": ["2.8.0", "2.13.0"],
  "level": "L2",
  "scenarios": {
    "C1": {"status": "pass", "evidence": ["sha256:..."]},
    "C2": {"status": "pass", "evidence": ["sha256:..."]},
    "C3": {"status": "pass", "evidence": ["sha256:..."]},
    "C4": {"status": "pass", "evidence": ["sha256:..."]},
    "C5": {"status": "pass", "evidence": ["sha256:..."]},
    "C6": {"status": "pass", "evidence": ["sha256:..."]},
    "C8": {"status": "pass", "evidence": ["sha256:..."]},
    "C9": {"status": "pass", "evidence": ["sha256:..."]},
    "C10": {"status": "pass", "evidence": ["sha256:..."]},
    "C11": {"status": "pass", "evidence": ["sha256:..."]},
    "C12": {"status": "pass", "evidence": ["sha256:..."]},
    "C14": {"status": "pass", "evidence": ["sha256:..."]},
    "C15": {"status": "pass", "evidence": ["sha256:..."]},
    "C16": {"status": "pass", "evidence": ["sha256:..."]},
    "C17": {"status": "pass", "evidence": ["sha256:..."]},
    "C18": {"status": "pass", "evidence": ["sha256:..."]}
  },
  "known_limitations": [
    "C-Service not claimed",
    "SSE chunk coalescing mitigated but not theoretically eliminated",
    "Gradio 7 requires native integration"
  ]
}
```

### F.6 需求覆盖规则

- `manifest.yaml` 必须为每个 MUST 列出：`id`、`scenario`、`test_path`、`evidence`。
- CI 生成覆盖率：未映射的 MUST → 失败。
- 新增需求必须同时新增测试；禁止“先写规范，测试以后补”。
- 删除/降级需求必须走 ADR，并在报告中记录。

---

## 附录 G：不可验证边界与宣称口径

> 本附录是“诚实性”约束：不能把 HF 未公开的服务端实现当作可验证承诺。

### G.1 不可验证清单

| # | 声明 | 为什么不可验证 | 本规范态度 |
|---|---|---|---|
| G1 | 与 HF 生产调度器逐位一致 | 服务端源码/权重/数据库未公开 | 不承诺（C-Service） |
| G2 | 与 HF 配额取整完全一致 | 官方仅公开“2×/分钟”示例，未公开取整 | 不承诺；采用 `ceil` 并文档化 |
| G3 | 与 HF 队列优先级完全一致 | 官方只公开 tier/剩余配额/时长/xlarge 方向 | 不承诺；字典序是实现设计（E3） |
| G4 | 与 HF 匿名共享池完全一致 | “shared pool” 的池粒度未公开 | 采用 Space 级共享池；标注为设计决策 |
| G5 | 与 HF `X-IP-Token` 签发完全一致 | 签发密钥/claims/边缘逻辑未公开 | 只保证“可验证/可回退” |
| G6 | 与 HF billing/credits 完全一致 | 计费系统未公开 | 只保证字段/语义可解析（L3） |
| G7 | 与 HF 生产代理的 SSE chunk 行为一致 | 代理/压缩/内核未公开 | 只保证客户端解析器可工作 |
| G8 | 与 HF 全部 Hub 功能兼容 | 只实现 Space 子集 | L3 明确限定范围 |
| G9 | 与所有 Gradio 版本兼容 | Gradio 7 集成方式未定 | 锁定矩阵；7+ 单列 |
| G10 | 与所有驱动/MIG 版本兼容 | 驱动行为随版本变化 | 节点自检 + 版本矩阵 |
| G11 | 与 HF 生产硬件完全同构 | 节点型号/代次/固件未公开 | 只保证逻辑 profile |
| G12 | 性能/延迟与 HF 相同 | 网络/集群/调度不同 | 只承诺自托管 SLO |
| G13 | `zero-a10g` 代表真实 A10G | 它是历史 wire 名 | 文档解释实际硬件 |
| G14 | 失败任务退款与 HF 一致 | 官方退款策略未公开 | 默认不退；可配置并披露 |
| G15 | runs limit 阈值与 HF 一致 | 官方阈值未公开 | 默认关闭；启用时自定义并披露 |

### G.2 允许的宣称口径

| 级别 | 允许的表述 | 必须同时说明 |
|---|---|---|
| L0 | “提供与 `@spaces.GPU` 相似的装饰器语法” | 不是 HF ZeroGPU 兼容 |
| L1 | “ZeroGPU Device API compatible（基于 `spaces==0.52.0.dev5`）” | 不含运行时/真实 Space |
| L2 | “HF ZeroGPU-compatible runtime（self-hosted）” | 不含 C-Service；不是 HF 官方实现 |
| L3 | “HF ZeroGPU-compatible platform (self-hosted)，覆盖 Space runtime/hardware/quota/logs 子集” | 不含模型/数据集/社交/完整 billing |

### G.3 发布声明模板

```text
ZeroTGPU <version> 达到 <L1|L2|L3>（基于 spaces==0.52.0.dev5、huggingface_hub==2.5.0.dev0）。
本实现不是 Hugging Face 官方 ZeroGPU，也不承诺与 HF 生产调度器逐位一致（C-Service）。
兼容范围：<Device API | Space runtime | Hub Space API 子集>。
已知限制：<Gradio 7 集成方式 / SSE chunk 合并缓解 / 匿名共享池粒度 / ...>。
一致性报告：conformance-report.json（sha256: ...）。
```

### G.4 评审门槛

- 任何对外文档/README/营销页出现“100% 兼容”“完全兼容”“官方实现”字样，必须：
  1. 链接到本附录 G.1；
  2. 给出 C-Wire/C-Behavior/C-Quirk 的证据；
  3. 明确不包含 C-Service。
- 没有 `conformance-report.json` 的构建不得使用 L1/L2/L3 标签。
- 兼容级别变更必须走 ADR，并在 CHANGELOG 中记录。

---

## 评审建议与下一步

1. **先决策 D1/D3/D5/D8/D10/D11**：它们决定协议边界、计费公式、部署形态和测试基座。
2. **冻结 Phase 0**：把本规范转成 `conformance/manifest.yaml` 与 issue 清单；没有测试映射的需求不得进入实现。
3. **优先 Phase 1**：Device API + 租约 + 配额账本，用官方客户端做协议回放；此时仍可宣称 L1。
4. **Phase 2 才谈 L2**：Space Runtime、CUDA 模拟、fork worker、真实函数执行；不要提前宣称“可运行 HF Space”。
5. **L3 最后做**：Hub API 是“平台兼容”的加分项，不是 L2 的前置条件。
6. **每个阶段更新本规范**：源码快照升级、发现新怪癖、产品决策变化，都必须回写并重跑 Harness。

---

**文档结束**
