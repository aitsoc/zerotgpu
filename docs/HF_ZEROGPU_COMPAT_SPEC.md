# ZeroTGPU × Hugging Face ZeroGPU Compatibility Specification

**Document ID**: ZT-ZG-CS-001  
**Version**: v1.2 (Source-verified; full Space runtime scope amendment)  
**Status**: Specification draft; the full Space runtime is in scope, current implementation remains L0  
**Source verification date**: 2026-11-11; platform scope revision: 2026-12-01  
**Applies to**: ZeroTGPU (this repository `huggingface/ZeroTGPU/`)

**Specification baseline (fixed snapshots; upgrading any component requires re-running conformance tests)**:

| Component | Snapshot | Role in this specification |
|---|---|---|
| `spaces` | `0.52.0.dev5` | Authoritative implementation of the Device API client, decorators, fork worker, CUDA simulation, startup flow |
| `huggingface_hub` | `2.5.0.dev0` | L3 Hub API client and data models |
| `hub-docs` | 2026-11 snapshot | User-visible quota, hardware, duration, hosting limits |
| Python | `3.10 – 3.14` (`spaces` requires `>=3.10,<3.15`) | Runtime matrix |
| PyTorch | `2.8.0 – 2.13.0` | CUDA simulation, AOTInductor path |
| Gradio | `4.x – 7.x` | `<7` uses official patch; `7+` uses native integration |
| pydantic | `1.x` and `2.x` | Official response models must parse on both versions |

> **MUST / MUST NOT / SHOULD / SHOULD NOT / MAY** in this specification are interpreted per RFC 2119 / RFC 8174.  
> This specification defines the target contract for "compatible with HF ZeroGPU"; it does not change ZeroTGPU's existing research scheduling algorithms; the two are switched explicitly via `scheduling.profile`. Plombir + ZeroTGPU's selected platform target includes the complete Space build/deploy/runtime lifecycle, so the L3 Space-runtime API subset is part of platform acceptance; it does not imply the full Hub API.
> Security, isolation, and SLO requirements in this document may be stricter than the official HF implementation; they do not change wire compatibility, but are additional platform requirements for the ZeroTGPU self-hosted scenario.

**Evidence levels** (every key conclusion should be traceable to one of these):

| Marker | Meaning | Example |
|---|---|---|
| **E1** | Verified line-by-line in the fixed source snapshot | `get_duration_seconds()` in `spaces/zero/client.py` |
| **E2** | Verified in official documentation | Quota table in `hub-docs/docs/hub/spaces-zerogpu.md` |
| **E3** | Design decision / inference, not publicly disclosed by official sources | Scheduler internal weights, quota rounding policy, resident worker TTL |

## 0. Executive Summary

### 0.1 Project Positioning

ZeroTGPU is currently a "self-hosted GPU scheduling platform prototype inspired by HF ZeroGPU"; it is **not** an implementation, clone, or official branch of HF ZeroGPU.  
To become an "HF ZeroGPU-compatible implementation", keeping only `@spaces.GPU` syntactic sugar is insufficient; four layers of contracts must be completed:

1. **Device API contract**: `/schedule`, `/allow`, `/release`, `/startup-report`, `/queue-size`, plus `X-IP-Token`, SSE queue, `allowToken` lease.
2. **Space runtime contract**: an unmodified Gradio Space imports the official `spaces` package in-process; CUDA simulation at startup, root-level `.to("cuda")`, `fork` worker, tensor packing/transfer, real execution of user functions.
3. **Scheduling and quota contract**: anonymous/Free/PRO/Team/Enterprise quotas, 24-hour window, `xlarge` 2×, short-task-first, per-Space concurrency queue.
4. **Hub lifecycle contract (platform target L3)**: Space runtime/hardware/quota/logs API called through Plombir's public Hub façade, with ZeroTGPU providing runtime state; L3 is a complete Space platform acceptance requirement.

**L2 is the minimum level to claim "HF ZeroGPU-compatible runtime"**; L1 may only claim "Device API compatible", not "can run an HF ZeroGPU Space". The complete Space lifecycle target for this platform must also pass the explicit L3 API subset.

### 0.2 Strict Definition of "100% Compatible"

"100% compatible" means different things in different contexts. This specification splits it into four verifiable levels:

| Level | Name | Criterion | Promise made by this specification |
|---|---|---|---|
| **C-Wire** | Wire compatibility | Unmodified official `spaces` client completes all call paths, with no code, parameter, or parsing changes | **Promised** |
| **C-Behavior** | Behavior compatibility | Officially documented quotas, duration, queue, hardware, error messages match official behavior | **Promised** |
| **C-Quirk** | Quirk compatibility | Known edge behavior, parsing limits, and error branches of the official client are preserved and testable | **Promised** |
| **C-Service** | Service equivalence | Bit-for-bit match with the HF production scheduler (internal weights, database, billing implementation) | **Not promised, and not verifiable** |

Therefore, "100% compatible" in this specification = **C-Wire + C-Behavior + C-Quirk**, for the interface surface defined in this specification.  
The HF official server source is not public; any claim of "100% equivalence with the HF production service" is not verifiable; this specification rejects such wording.  
ZeroTGPU may claim:

- L1: "ZeroGPU Device API compatible"
- L2: "HF ZeroGPU-compatible runtime"
- L3: "HF ZeroGPU-compatible platform (self-hosted)"

and must simultaneously state "based on the `spaces==0.52.0.dev5` client contract, not an official HF implementation".

### 0.3 Key Corrections Found in This Source Verification (vs. v1.0)

| # | v1.0 wording | Verified fact | Impact |
|---|---|---|---|
| 1 | Final quota `actual × duration_factor × multiplier` | `duration_factor` only affects the `durationSeconds` (reservation/timeout) sent by the client; final quota bills **actual GPU-held seconds × quota_multiplier** | Billing formula, acceptance scenarios, and ledger fields all corrected |
| 2 | Anonymous quota by IP hash | Official client error when no token is "Space app has reached its GPU limit"; docs call it "shared pool" | Strict Mode changed to **Space-level shared pool**; IP rate limiting only as outer anti-abuse |
| 3 | `ZEROGPU_CUDA_*` controls emulated memory | In `0.52.0.dev5` these variables are only read into `Config`, `spaces.zero` does not use them; actual values come from `spaces/zero/configs.json` | Cannot fake 48GB/96GB via env vars; must match `configs.json` |
| 4 | `large` emulates 48GB, `xlarge` emulates 96GB | Emulation layer reports `configs.json` whole-card memory `101973950464` bytes for both sizes | Removed the wrong requirement "large must emulate 48GB"; actual MIG memory depends on real device |
| 5 | `taskId` can be an idempotency key | `taskId = id(task)`, a function id, not a call id; concurrent calls collide | Do not dedupe on `taskId`; use server-side `grant_id` + orphan reclamation |
| 6 | Worker reuse still `/allow` | Reuse path does **not** call `/allow`; parent uses a fresh token directly `/release` | Added "reuse lease" billing semantics; `/release` 204 cannot uniformly be treated as unused |
| 7 | SSE events can be chunked arbitrarily | `sse_parse()` parses per `iter_text()` chunk; one chunk may contain only one complete event | Added chunk discipline, duplicate `succeeded` mitigation, C9 acceptance |
| 8 | Official client validates certificates | `httpx.Client(..., verify=False)` | Security model changed to "loopback / UDS / trusted network"; cannot rely on client TLS verification |
| 9 | Unified Gradio 4+ patch | Gradio `<7.0.0.dev0` uses `spaces.zero.gradio.patch()`; `7+` uses native integration | Runtime matrix must distinguish |
| 10 | `release` 409 tolerated | Official client raises `RuntimeError` on 409; only 204/404/other 2xx tolerated | Idempotent release must return 200, must not return 409 |
| 11 | L3 lists only some fields | `SpaceRuntime` also has `storage`, `devMode`, `hotReloading`, `volumes`; `ZeroGpuQuota` uses `current`, not `remaining` | L3 model corrected |
| 12 | `duration` uses `total_seconds()` | Official uses `timedelta.seconds` (mod 24h, negative wraps), then `round()` (banker's rounding) | Added boundary acceptance |
| 13 | `xlarge_threshold` not mentioned | When startup packing exceeds `45097156608` bytes, `default_gpu_size()` returns `xlarge`, so client does **not** multiply `duration_factor`; but `/schedule` request still sends no `gpuSize` | Server still treats default as `large`; this quirk only affects client duration calculation, must not independently pre-reserve 2× quota |
| 14 | O_DIRECT not mentioned | `torch.pack()` writes offload files with `O_DIRECT` | Filesystem/disk must support O_DIRECT |
| 15 | `/queue-size` may return an object | Official `get_queue_size()` returns `res.json()` directly; Strict must return a JSON number | Corrected |

> All of the above are **E1** unless otherwise noted. The rest of the specification does not re-explain them, but key entries retain evidence markers.

---

## 1. Goals, Scope, Non-Goals

### 1.1 Goals

- Let an **unmodified Gradio Space** (depending only on the official `spaces` package and `@spaces.GPU`) run on ZeroTGPU.
- Let the official `spaces` client's `/schedule`, `/allow`, `/release` protocol work without changes.
- Keep quota, queue priority, GPU specs consistent with, or explainably compatible with, user-visible behavior in HF documentation.
- Retain ZeroTGPU's existing multi-node, TiKV, ADAPT/Gittins scheduling capabilities, but place them after HF compatibility constraints.
- Implement the `huggingface_hub` Space runtime, hardware, quota, logs API subset to support Plombir-managed complete Space lifecycle.

### 1.2 Scope

**Included:**

- ZeroGPU dynamic allocation for Gradio SDK Spaces.
- Single-node / multi-node GPU pools, `large` / `xlarge` logical sizes.
- Anonymous, Free, PRO, Team, Enterprise five caller classes.
- Device API, Space runtime, scheduler, node agent, quota ledger, observability, security boundary.
- L3 Space-runtime compatibility interface with `huggingface_hub` (required phase for this platform's complete runtime target).

**Not included (this specification v1.1):**

- ZeroGPU compatibility for Docker/Static Spaces (HF official currently only supports Gradio).
- Full replication of HF Hub model/dataset/social features.
- HF official precise billing system, invoicing, payment channels; this specification only defines the quota ledger interface.
- Training jobs, distributed multi-node multi-card training.
- `torch.compile` compatibility (officially unsupported; only AOTInductor/AoT).
- Bit-for-bit match with the HF production scheduler (see C-Service in 0.2).

### 1.3 Design Principles

1. **Protocol first**: align the official `spaces` client wire protocol first, then internal implementation.
2. **Separate Strict Mode and Extension Mode**: `scheduling.profile=hf-zerogpu` prioritizes HF behavior; `adapt-research` retains research algorithms.
3. **Lease is truth**: GPU usage rights are granted only via `allowToken` lease; no lease, no GPU.
4. **Quota strong consistency**: quota reservation/deduction must be atomic, auditable, replayable; not just metric statistics.
5. **Runtime cannot be fooled**: server must verify PID, cgroup, Space identity, GPU UUID; cannot trust client self-report.
6. **Quirks are contracts**: official client parsing limits, error branches, defaults must be preserved; cannot "fix them in passing" and break client compatibility.
7. **Reversible**: every phase has feature flags and compatibility tests; does not break existing `/predict` path.

---

## 2. Terminology and Roles

| Term | Meaning |
|---|---|
| **Space** | A Gradio app instance (code + config + runtime), not just a metadata record. |
| **Space Runtime** | The container/Pod actually running the Gradio process; imports the official `spaces` package internally. |
| **Device API** | The scheduler interface called by official `spaces.zero.client`: `/schedule`, `/allow`, `/release`, etc. |
| **Lease** | One GPU usage authorization, identified by `allowToken`, bound to Space, PID, GPU UUID, time window. |
| **Grant** | A logical authorization produced by a successful `/schedule`; server generates `grant_id` for audit and reclamation. |
| **Resident Worker** | A `fork` child process that has completed at least one task, still holds CUDA context, and awaits reuse. |
| **Reuse Grant** | Authorization when `idle=true` and reusing a resident worker; official client does not `/allow` again. |
| **Principal** | Caller identity: anonymous, free, pro, team, enterprise. |
| **Quota Window** | 24-hour quota window, counted from first GPU use. |
| **GPU Profile** | `large` (half-card) or `xlarge` (full card). |
| **Half-slice** | Capacity atomic unit; `large=1`, `xlarge=2`. |
| **Worker** | GPU execution child `fork`ed inside a Space process, not a separate per-task container. |
| **Strict Mode** | `scheduling.profile=hf-zerogpu`, HF user-visible behavior prioritized. |
| **Extension Mode** | `scheduling.profile=adapt-research`, retains ADAPT/VFT research behavior. |
| **C-Wire / C-Behavior / C-Quirk** | See compatibility levels in 0.2. |

### 2.1 Roles and Trust Boundaries

```text
Visitor / API caller
   │  Authorization: Bearer hf_xxx (optional)
   │  X-IP-Token: <JWT or opaque token> (forwarded by Hub/Gradio)
   ▼
Plombir public Hub API façade (identity + repo ACL)
   │ scoped principal + immutable commit
   ▼
ZeroTGPU private runtime provider ──► Space Builder / lifecycle controller
   ▼
Space Runtime (Gradio container, untrusted user code)
   │  SPACES_ZERO_DEVICE_API_URL (loopback / UDS)
   ▼
Device API sidecar (per Space / per node, trusted)
   │  mTLS / workload identity
   ▼
Global Scheduler ──► Node Agent ──► GPU / MIG
   │
   └──► Quota Ledger (TiKV/SQL), Lease Store, Audit Log
```

**Trust assumptions:**

- User code inside Space is **untrusted**; Device API sidecar, Scheduler, Node Agent are trusted control plane.
- Space cannot forge its `space_id`, `cgroupPath`, `pid`, or GPU UUID; sidecar must bind via mTLS / workload identity.
- `X-IP-Token` is issued by trusted edge; Space can only forward, not issue itself.
- `allowToken` is a bearer secret; pass to Space only over local UDS / loopback network; never write to logs.
- **Official client `httpx.Client(verify=False)`**: it does not verify certificates. Strict Mode cannot treat "client will verify TLS" as a security boundary; must use loopback/UDS sidecar or trusted network, and use mTLS between sidecar and Scheduler.

---

## 3. Compatibility Levels

| Level | Name | Required | May claim |
|---|---|---|---|
| **L0** | Syntax compatible | Only `@spaces.GPU` decorator form compatible; no guarantee of official client / runtime | "Similar API shape", must **not** claim ZeroGPU compatible |
| **L1** | Device API compatible | Official `spaces` client can complete `/schedule` → `/allow` → `/release`; has lease, SSE, quota error semantics; C9/C10 pass | "ZeroGPU Device API compatible" |
| **L2** | Runtime compatible | Unmodified Gradio Space really executes `@spaces.GPU` functions on ZeroTGPU; CUDA simulation, fork worker, tensor transfer, worker reuse, config detection, O_DIRECT all pass | "HF ZeroGPU-compatible runtime" |
| **L3** | Hub compatible | `huggingface_hub` Space runtime/hardware/quota/logs API called through Plombir public façade, runtime state provided by ZeroTGPU; Space lifecycle visible | "HF ZeroGPU-compatible platform (self-hosted)" |

**Mandatory requirements:**

- `ZG-COMP-001`: Any externally claimed "HF ZeroGPU compatible" build MUST reach at least L2.
- `ZG-COMP-002`: L2 MUST use **unmodified official `spaces` package** (pinned version); if patching, must have upstream issue/PR or explicit vendor diff, disclosed in README.
- `ZG-COMP-003`: L0/L1 build README, API docs, and marketing copy MUST clearly label level, no confusion.
- `ZG-COMP-004`: In Strict Mode, HF compatibility constraints take priority over ADAPT scoring; must not break user-visible quota/queue semantics for algorithm metrics.
- `ZG-COMP-005`: L2 MUST include **Conformance Harness** (Appendix F), run official client source paths in CI; self-built mocks alone don't count.
- `ZG-COMP-006`: Any "100% compatible" claim MUST give all four levels from 0.2 and explicitly exclude C-Service.

---

## 4. Overall Architecture and Component Mapping

### 4.1 Target Topology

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

### 4.2 Mapping to Existing ZeroTGPU Components

| Existing component | Target responsibility | Required changes |
|---|---|---|
| `crates/api-gateway` | ZeroTGPU private runtime provider, existing `/predict` | Add Device API façade or delegate to sidecar; provide L3-required private runtime-provider API to Plombir; public Hub routes authenticated and façade'd by Plombir |
| `crates/global-scheduler` | Global queue, node selection, TiKV state | Add lease store, quota ledger, HF strict priority, Space concurrency queue, resident worker registry |
| `crates/node-agent` | Node execution, containers, UDS workers | Change from "per-task container" to "Space container + in-process fork worker"; add allow/release/cgroup validation, worker reclamation |
| `crates/gittins-engine` | ADAPT scoring, GpuSize, UserTier | Add `Anonymous` tier; in HF strict mode act as tie-breaker; add quota/priority inputs |
| `crates/proto-definitions` | gRPC contract | Add principal, lease, cgroup, task_id, grant_id, quota reservation fields |
| `python-sdk` | `@spaces.GPU` compatibility | No longer build a custom `spaces` package; convert to test/example SDK, production uses official `spaces` |
| `worker-runtime` | Model adapter, UDS worker | Change to in-Space fork worker execution entry; support real user functions, tensor packing/transfer |
| `runtime-bridge` | CUDA/NVML boundary | Read-only discovery of real MIG UUID/profile, CUDA simulation, memory stats, O_DIRECT offload disk; GPU Operator manages MIG config |
| `docs/*` | Design docs | Unify to this specification; correct hardware/backend/algorithm naming drift |

### 4.3 Key Architecture Decisions

- **D1: Space is a container/Pod, not a task container.**  
  `@spaces.GPU` must take effect inside the Space process; per-task Podman containers cannot reuse model memory, and cannot let the official `spaces` package `fork`. Therefore in Strict Mode, one Space corresponds to one long-running container/Pod, GPU tasks fork inside it.
- **D2: Device API sits in a sidecar next to the Space.**  
  `SPACES_ZERO_DEVICE_API_URL` points to `127.0.0.1:<port>` or a Unix socket sidecar. sidecar uses mTLS / workload identity to prove `space_id` to Scheduler, preventing Space forgery. Gateway may directly implement Device API, but must solve the same identity binding problem.
- **D3: GPU capacity accounted atomically by real MIG UUID.**  
  `large_free` and `xlarge_free` are views derived from actual profile/UUID inventory, cannot oversell. Scheduler/Node Agent must reserve and bind a unique instance; profile combinations reported by NVIDIA driver, cannot infer via H200 half-slice formula.
- **D4: Quota ledger decoupled from scheduling queue.**  
  Scheduler may sort in memory for speed, but quota reservation/deduction must persist to TiKV/SQL, support restart recovery and idempotent replay.
- **D5: Official `spaces` package first.**  
  Do not maintain self-built `zerotgpu.decorator` "pseudo-compatible" in production path; self-built package only for local testing or non-HF extensions.
- **D6: Resident worker is GPU "soft occupancy".**  
  Official client reuses worker when `idle=true`, and does not `/allow` again. Thus after GPU release, worker still holds CUDA context; Scheduler must treat it as resident until worker exits or is evicted. Otherwise there is a cross-tenant risk: "after release GPU is re-allocated, but old worker still executing".
- **D7: GPU model detection is part of compatibility.**  
  `spaces/zero/config.py` reads `Model:` line in `/proc/driver/nvidia/gpus/*/information`, matches `configs.json`. On detection failure falls back to H200 config (`duration_factor=1.0`, `xlarge_threshold=null`), inconsistent with official RTX Pro 6000 behavior. Strict Mode must let container see correct read-only info file.
- **D8: SSE must follow chunk discipline.**  
  Official `sse_parse()` parses per `iter_text()` chunk; one chunk only one complete event. Server must flush each event separately, and mitigate duplicate `succeeded` (see 6.3).
- **D9: Reuse authorization billing starts at grant.**  
  Reuse path has no `/allow`, cannot start billing at allow; must bill `grant → release`, and `/release` returns 200 not 204, to avoid official client printing "GPU device not used" warning.

---

## 5. Data Model and State Machines

### 5.1 Core Entities

```text
Space
  space_id            string  (namespace/name or UUID)
  revision            uint64
  owner_principal     string
  sdk                 "gradio" | "docker" | "static"
  app_file            string
  app_port            uint16
  hardware_profile    "zero-a10g"        # canonical wire value; "zero-gpu" only a request alias normalized
  desired_state       "running" | "paused" | "stopped"
  runtime_state       SpaceStage
  max_concurrency     uint32
  env_vars            map<string,string>
  secret_refs         []string
  created_at / updated_at

Principal
  subject_id          string  (user/org; anonymous uses space_id as shared-pool subject)
  tier                anonymous|free|pro|team|enterprise
  token_id            string?
  scopes              []string

GpuProfile
  name                "large" | "xlarge"
  hardware_family     "rtx-pro-6000-blackwell" | "h200-legacy"
  allocated_vram_bytes uint64   (large=half-card isolation, xlarge=full card; per actual MIG/device profile)
  emulated_memory_bytes uint64  (whole-card memory in configs.json, RTX Pro 6000 = 101973950464)
  quota_multiplier    1 | 2
  duration_factor     1.0 | 1.5
  xlarge_threshold    uint64?  (RTX Pro 6000 = 45097156608)
  mig_profile         string?
  half_slices         1 | 2  (scheduling/quota weight, not hardware topology)

ScheduleRequest
  grant_id            string  (server generated, not client idempotency key)
  space_id            string
  space_revision      uint64
  task_id             int64   (official id(task), function-level, not call-level)
  principal           Principal
  cgroup_path         string
  duration_seconds    uint32  (client already multiplied duration_factor and round())
  gpu_size            "large" | "xlarge"
  enable_queue        bool
  token_version       uint16  (must be 2)
  received_at         timestamp

Lease
  allow_token         string  (256-bit, unguessable)
  grant_id            string
  space_id            string
  space_revision      uint64
  principal_id        string
  node_id             string
  gpu_uuid            string
  nvidia_index        int
  gpu_size            "large" | "xlarge"
  state               queued|admitted|running|released|failed|aborted|expired|rejected
  allow_required      bool    (reuse authorization is false)
  requested_secs      uint32  (durationSeconds sent by client)
  reserved_quota_secs uint32  (requested_secs × quota_multiplier)
  pid                 int?
  granted_at          timestamp
  allowed_at          timestamp?
  billing_started_at  timestamp?  (allow or reuse grant)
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
  scope_id            string  (principal_id or anonymous space_id)
  tier                string
  base_secs           uint32  (120/300/2400/2400/3600)
  used_secs           uint32
  overquota_used_secs uint32
  reserved_secs       uint32
  anchor_at           timestamp?  (first-use time)
  reset_at            timestamp?  (anchor+24h)
```

### 5.2 Space State Machine

Aligned with `huggingface_hub._space_api.SpaceStage` (E1):

```text
NO_APP_FILE / CONFIG_ERROR
BUILDING → APP_STARTING → RUNNING
     │           │            │
     │           ├→ RUNTIME_ERROR
     │           └→ BUILD_ERROR → BUILDING (retry)
     └→ BUILD_ERROR

RUNNING → RUNNING_BUILDING → RUNNING
RUNNING → PAUSED → RUNNING
RUNNING → STOPPED → RUNNING
RUNNING → DELETING
```

Full enum: `NO_APP_FILE`, `CONFIG_ERROR`, `BUILDING`, `BUILD_ERROR`, `RUNNING`, `RUNNING_BUILDING`, `RUNTIME_ERROR`, `DELETING`, `STOPPED`, `PAUSED`, `APP_STARTING`, `RUNNING_APP_STARTING`.  
`huggingface_hub` treats `BUILDING`, `RUNNING_BUILDING`, `APP_STARTING`, `RUNNING_APP_STARTING` as intermediate; `wait_for_space()` polls until non-intermediate.

Requirements:

- `ZG-SPACE-001`: before `startup-report` succeeds, Space MUST be in `APP_STARTING` and MUST NOT accept `/schedule`.
- `ZG-SPACE-002`: when `PAUSED`/`STOPPED`, MUST reject new leases; existing leases complete or abort per policy.
- `ZG-SPACE-003`: Space version change MUST increment `revision`; old-revision leases MUST NOT be reused across versions.
- `ZG-SPACE-004`: `RUNNING_BUILDING`/`RUNNING_APP_STARTING` MUST retain a working old-revision instance until new revision succeeds or fails.
- `ZG-SPACE-005`: L3 `wait_for_space()` must terminate on these states; unknown stage not returned.

### 5.3 Lease State Machine

```text
QUEUED ──admit──▶ ADMITTED ──allow(pid)──▶ RUNNING ──release──▶ RELEASED
   │                  │                       │
   ├─timeout──────────┼──allow TTL expired────┼──fail=true──▶ FAILED
   ├─cancel───────────┘                       └──overrun────▶ ABORTED
   └─quota reject──▶ REJECTED

ADMITTED(reuse, allow_required=false) ──reuse grant──▶ RUNNING
```

Hardware evidence: NVIDIA official MIG support table lists RTX PRO 6000 Blackwell Server Edition
(96GB, up to 4 MIG instances); NVIDIA product page says instances are isolated and each has
own memory, cache, and compute resources. See [NVIDIA MIG Supported GPUs](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/supported-gpus.html)
and [RTX PRO 6000 Blackwell Server Edition](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/).

Notes:

- Normal path: `/schedule` success → `ADMITTED`; child `/allow` → `RUNNING`; parent `/release` → `RELEASED`.
- Reuse path: `/schedule` returns `idle=true`, client reuses resident worker, **does not call `/allow`**; server treats this authorization as `RUNNING`, bills from `granted_at`.
- `REJECTED` only for quota/parameter rejection; no `allowToken` produced.
- `FAILED` vs `ABORTED`: `FAILED` is task error / worker crash; `ABORTED` is timeout / client disconnect / platform-initiated termination.

Requirements:

- `ZG-LEASE-001`: `allowToken` MUST be cryptographically random, at least 256-bit, no predictable job id.
- `ZG-LEASE-002`: `allowToken` MUST bind to one active lease; repeated `/allow` from same PID within TTL can idempotently return 200; different PID MUST 409.
- `ZG-LEASE-003`: `ADMITTED` exceeding `allow_ttl` (default 60s) without `/allow` MUST auto-expire, release GPU, refund reserved quota.
- `ZG-LEASE-004`: `RUNNING` lease must have heartbeat / lease renewal; after node loss beyond TTL Scheduler reclaims and bills to last confirmed time before loss.
- `ZG-LEASE-005`: `RELEASED`/`FAILED`/`ABORTED`/`EXPIRED` are terminal; repeated release MUST be idempotent and return 200 (already done); 404 only for token never existed / already expired and client-tolerated; must not 409.
- `ZG-LEASE-006`: reuse authorization `billing_started_at` MUST equal `granted_at`, `allow_required=false`; must not wait for an `/allow` that never comes.
- `ZG-LEASE-007`: per Space, at most one resident worker on the same `gpu_uuid`; different Spaces MUST NOT share CUDA context.

### 5.4 Resident Worker State Machine

```text
STARTING ──init ok──▶ IDLE ──grant──▶ BUSY ──release / task end──▶ IDLE
    │                   │                 │
    ├─init fail──▶ DEAD  ├─evict──────────┴──▶ EVICTING ──▶ DEAD
    └────────────────────┴─crash──────────────────────────▶ DEAD
```

Requirements:

- `ZG-RES-001`: resident worker in `IDLE` MUST NOT be billed, but MUST retain bound MIG UUID / hardware instance until evicted or TTL expires.
- `ZG-RES-002`: `IDLE` beyond `resident_ttl` (default 120s, configurable) MUST be terminated by Node Agent and GPU released.
- `ZG-RES-003`: when Scheduler needs to allocate GPU to another Space, MUST evict resident worker first; must not grant same GPU to a new lease before eviction completes.
- `ZG-RES-004`: resident worker `IDLE → BUSY` triggered by `/schedule` reuse grant; server MUST record this reuse with `grant_id` for audit.
- `ZG-RES-005`: after resident worker `DEAD`, MUST clean up offload files, shared memory, UDS, child processes, and allow GPU re-allocation.

### 5.5 Quota Window

- `scope_id`: authenticated user is `principal_id`; anonymous is `space_id` (official client error when no token is "Space app has reached its GPU limit", docs call shared pool).
- Window starts at **first GPU use**, resets after 24 hours; not natural day 00:00.
- `base_secs`: anonymous 120, free 300, pro/team 2400, enterprise 3600.
- `reserved_secs` is conservative reservation at `/schedule`; final settlement by actual held seconds, refund overpayment / charge shortfall.
- `overquota_used_secs` only for pro/team/enterprise, bounded by pending credits cap.

Requirements:

- `ZG-QTA-001`: window MUST start at first GPU use, reset after 24 hours.
- `ZG-QTA-002`: `reset_at` may be null when window unused; after first charge set `anchor_at` and `reset_at=anchor+24h`.
- `ZG-QTA-003`: anonymous quota MUST use Space as shared-pool subject; may overlay IP rate limiting as outer anti-abuse, but must not turn anonymous quota into "per IP 2 minutes" breaking official shared-pool semantics.
- `ZG-QTA-004`: quota ledger MUST persist, be idempotent, auditable; Scheduler restart must not lose charged records.
---
## 6. Device API Specification (L1/L2 Core)

> This chapter takes `spaces/zero/{client,api,utils}.py` from `spaces==0.52.0.dev5` as the authoritative implementation (E1).  
> HF has not fully published the Device API REST details in `hub-docs`; any "official documentation" inconsistent with this specification is treated as a documentation gap, not an implementation basis.  
> When upgrading `spaces` version, MUST re-run the Conformance Harness in Appendix F and update this chapter item by item.

### 6.1 Common Conventions

#### 6.1.1 Actual Client Behavior

Official `spaces.zero.client.api_client()` (E1):

```python
httpx.Client(
    base_url=Config.zero_device_api_url,
    timeout=60,
    verify=False,
)
```

From which the following facts are **not to be assumed**:

- Official client **does not verify certificates** (`verify=False`). Strict Mode's security boundary cannot rely on client TLS verification; must use loopback/UDS sidecar or trusted network.
- Per-request timeout is 60 seconds; SSE ping interval must be well below 60 seconds (recommended 10–15 seconds).
- `base_url` can be `http://127.0.0.1:18080`, `http://unix:/...` (if httpx version supports), or `https://...`; sidecar must support at least HTTP over loopback.
- Client does not send `Authorization: Bearer`; authentication is in `token` query parameter and/or `X-IP-Token` request header.
- Client does not send `X-Request-Id`; do not rely on it for idempotency.
- Client does not retry `/allow`, `/release`, `/queue-size`; only `/startup-report` 404 and `/schedule` `RemoteProtocolError` have special handling.

#### 6.1.2 URL and Parameters

- Base URL: `SPACES_ZERO_DEVICE_API_URL`.
- Parameter naming: **must use official camelCase**, not snake_case.
- Query parameters are encoded by `httpx`; `bool` serializes to `true`/`false` (lowercase).
- Official client always sends `enableQueue=true`; `tokenVersion` always `2` (`client.schedule()` explicitly passes 2, although `APIClient.schedule()` default is 1).
- `durationSeconds` only sent when not `None`; official client **always sends it** (`get_duration_seconds()` returns 60 when `duration=None`, then `round()`).
- `gpuSize` only sent when not `None`; when `size=None`, **not sent**, server MUST treat default `large`. Note: even if client-internal `default_gpu_size()` returns `xlarge` due to `xlarge_threshold`, `api_client().schedule()` still receives original `gpu_size=None`, so request will not carry `gpuSize=xlarge`; this internal value only affects whether `durationSeconds` is multiplied by `duration_factor`.
- `token` only sent when not `None`; anonymous requests do not send it.
- `cgroupPath` always sent; official `utils.self_cgroup_device_path()` may locally throw if `/proc/self/cgroup` format is unexpected (see 7.2).

#### 6.1.3 Response Header Enumeration (must match verbatim)

| Header | Allowed values | Client parsing |
|---|---|---|
| `X-Authenticated` | `regular` \| `pro`; anonymous omitted | `ScheduleMetadata.auth`, pydantic `Literal['regular','pro']` |
| `X-Queuing-Reason` | `node` \| `concurrency`; omitted if immediately approved | `ScheduleMetadata.queuing_reason` |
| `X-Approve-Result` | `approved` \| `runs-exceeded` \| `quota-exceeded` \| `illegal-duration` \| `pending-overquota-exceeded` | `ScheduleMetadata.approve_result` |

**Key**: `ScheduleMetadata` is a pydantic model; `Literal` validates. Server returning `X-Authenticated: free`, `X-Queuing-Reason: space`, `X-Approve-Result: ok`, etc. causes client to throw `ValidationError` directly instead of entering business-error branch.  
- `X-Authenticated` mapping: free → `regular`; pro/team/enterprise → `pro`; anonymous → omitted.  
- Do not return empty string; omitting is safer than empty value.

#### 6.1.4 `Content-Type` Hard Requirement

`APIClient.schedule()` directly accesses for status 200 or 429:

```python
if "text/event-stream" in res.headers['content-type']:
```

If response lacks `Content-Type`, official client throws `KeyError`, not a readable error. Therefore:

- All 200/429 responses MUST include `Content-Type`.
- Immediately approved JSON: `application/json`.
- Queued SSE: `text/event-stream` (may include `; charset=utf-8`).
- 429 JSON: `application/json`; must **not** be `text/event-stream`, else client treats it as queue stream.
- Non-200/429 error responses are not required to have `Content-Type`, but `application/json` recommended for troubleshooting.

#### 6.1.5 Official Call Sequence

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

#### 6.1.6 Real Semantics of `taskId` (important)

Official `wrappers.py`:

```python
task_id = id(task)
```

`task` is **the decorated function object**, not a single call. Therefore:

- Concurrent calls to the same function send the same `taskId`.
- Different functions in the same request may have different `taskId`.
- Server **MUST NOT** treat `taskId` as idempotency key, call ID, or dedup key; else concurrent calls are misjudged as duplicates.
- Idempotency/audit uses server-generated `grant_id`; client does not provide a call-level ID.
- Official client retries `/schedule` on `RemoteProtocolError`, reusing same `taskId` and `duration`, but explicit `gpuSize` is dropped, falling back to `default_gpu_size()` (usually returns `None`, request omits `gpuSize`, server treats as `large`; if startup packing exceeds `xlarge_threshold` returns `xlarge`, **only affects duration-factor calculation**, request still has no `gpuSize`, see 6.3.9); server must treat retry as a new request and reclaim first orphan grant.

#### 6.1.7 Error Response Body

Official client mainly checks status code for non-200/429, does not parse body. But human troubleshooting needs stable error codes. Recommended:

```json
{
  "error": "quota_exceeded",
  "code": "quota_exceeded",
  "message": "Requested 90s, only 5s left",
  "trace_id": "..."
}
```

Requirements:

- `ZG-API-001`: all error responses SHOULD include `trace_id`; must not contain token, secret, user input.
- `ZG-API-002`: 429 body MUST be valid `QuotaInfos` JSON, not the generic error object above; because official client does `QuotaInfos(**res.json())` directly.
- `ZG-API-003`: 200 JSON body MUST be valid `ScheduleResponse`; not wrapped `{"data": ...}`.
- `ZG-API-004`: SSE `succeeded` data MUST be valid `ScheduleResponse`; not `{"data": ...}`.
- `ZG-API-005`: must not use HTTP 202/307/308 instead of 200; official client only accepts 200/429, other statuses enter error branch.

---

### 6.2 `POST /startup-report`

**Purpose**: Space runtime reports to scheduler in ASGI lifespan startup phase, proving "app started, can take work".

**Request**:

```http
POST /startup-report
```

No body, no query params, no `Authorization`. Identity injected by sidecar mTLS / workload identity or gateway.

**Official client behavior (E1)**:

```python
retries, max_retries = 0, 2
while (status := client.startup_report()) is httpx.codes.NOT_FOUND:
    time.sleep(1)
    if (retries := retries + 1) > max_retries:
        raise RuntimeError("Error while initializing ZeroGPU: NotFound")
if status is not httpx.codes.OK:
    raise RuntimeError("Error while initializing ZeroGPU: Unknown")
```

Precise semantics:

- 404: at most 3 calls (initial + 2 retries), `sleep(1)` before each retry; after 3rd 404 sleep 1s again, throw `NotFound`.
- Any non-200 non-404 status (including 401/403/409/500): **no retry**, immediately throw `Unknown`.
- 200: success, continue startup.
- Client does not read body; body may be empty.

| Status | Meaning | Client behavior |
|---|---|---|
| `200` | Registered / ready | continue startup |
| `404` | Space not registered / not assigned | retry 2 times; still 404 → `RuntimeError("...NotFound")` |
| `401/403` | Identity invalid | immediate `RuntimeError("...Unknown")`, log audit |
| `409` | Space state not allowed (PAUSED/STOPPED) | immediate failure |
| `5xx` | Control plane failure | immediate failure; must not silently degrade to "no GPU mode" |

**Requirements**:

- `ZG-API-010`: `/startup-report` MUST be idempotent; repeated call for same Space revision returns 200.
- `ZG-API-011`: MUST advance Space from `APP_STARTING` to `RUNNING`, record `runtime_started_at`.
- `ZG-API-012`: MUST bind caller identity to `space_id`; cannot trust based only on `cgroupPath` or source IP.
- `ZG-API-013`: if Space configured ZeroGPU but node has no available GPU profile, SHOULD return 409 with readable reason rather than app starts then every schedule fails.
- `ZG-API-014`: `/startup-report` MUST be called after `torch.pack()` completes; server MUST NOT grant any lease before receiving report.
- `ZG-API-015`: if Space crashes before `startup-report`, server MUST mark revision `RUNTIME_ERROR` after `startup_timeout` (suggested 10 minutes), not stay `APP_STARTING` indefinitely.

---

### 6.3 `POST /schedule`

**Purpose**: request a GPU for a `@spaces.GPU` call; immediate success returns JSON, queuing returns SSE.

#### 6.3.1 Request

```http
POST /schedule?cgroupPath=%2Fkubepods%2F...&taskId=140234&enableQueue=true&tokenVersion=2&durationSeconds=90&gpuSize=large&token=<X-IP-Token>
```

| Param | Type | Required | Official behavior (E1) | Server requirement |
|---|---|---|---|---|
| `cgroupPath` | string | yes | `utils.self_cgroup_device_path()` | MUST validate format; at allow time re-check with real `/proc/<pid>/cgroup` |
| `taskId` | int64 | yes | `id(task)`, function-level | hint/audit only; **forbidden** as idempotency key |
| `enableQueue` | bool | yes | client always `true` | `false` returns 400; no queue bypass |
| `tokenVersion` | int | yes | client passes `2` | non-`2` returns 400 |
| `durationSeconds` | int | no | client already multiplied `duration_factor` and `round()` | MUST be positive integer; 0/negative per 6.3.7 |
| `gpuSize` | string | no | `large` (default) or `xlarge`; `None` not sent | absent/`large` → 1 half-slice; `xlarge` → 2; others 400 |
| `token` | string | no | `X-IP-Token` verbatim; no token → anonymous | may be JWT or opaque; on validation failure fall back per 6.3.8 |

**Optional request headers**:

```http
X-IP-Token: <jwt or opaque>
```

Official client reads only `x-ip-token` (lowercase) from Gradio request context and passes it as `token` query parameter; it does not actively set the same-named header. Therefore server should:

- Prefer `token` query parameter;
- Also accept `X-IP-Token` request header for reverse proxies;
- If both present and inconsistent, return 400 and audit (prevent proxy confusion).

#### 6.3.2 Precise `durationSeconds` Calculation

Official `client.get_duration_seconds()` (E1):

```python
gpu_size = gpu_size if gpu_size is not None else default_gpu_size()
duration_seconds = duration.seconds if duration is not None else 60
if gpu_size != 'xlarge':
    duration_seconds *= zerogpu_config['duration_factor']
return duration_seconds
```

At call site:

```python
duration_seconds=round(duration_seconds)
```

Key points:

1. **Default 60 seconds**, not 30.
2. `duration` converted in `wrappers.process_duration()`: `int`/`float` → `timedelta(seconds=duration)`; `timedelta` as-is.
3. Uses `timedelta.seconds`, **not** `total_seconds()`:
   - `timedelta(seconds=-1).seconds` is `86399` for negative;
   - `timedelta` over 24 hours takes mod-24h remainder;
   - microseconds discarded (`timedelta(seconds=1.9).seconds == 1`).
4. `duration_factor` applies only to **non-xlarge**; RTX Pro 6000 configured `1.5`, H200 `1.0`.
5. `round()` is Python banker's rounding (`.5` to even):
   - 60 × 1.5 = 90.0 → `90`
   - 45 × 1.5 = 67.5 → `68`
   - 1 × 1.5 = 1.5 → `2`
   - 3 × 1.5 = 4.5 → `4`
   - 129598.5 → `129598`
6. `duration=None` and `size=None`, `default_gpu_size()` may be `xlarge` (startup packing over threshold); then no `duration_factor`.
7. Server receives **integer**; do not multiply `duration_factor` again; do not assume it is actual run time.

**Requirements**:

- `ZG-API-020`: server MUST interpret `durationSeconds` as "max GPU run time client allows (already includes half-card compensation)", not final billed seconds.
- `ZG-API-021`: server MUST NOT multiply `duration_factor` again; double-multiply causes 2.25× error.
- `ZG-API-022`: server MUST accept `durationSeconds` as JSON integer; reject float/string (400).
- `ZG-API-023`: `durationSeconds <= 0` MUST return 429 + `wait < 0` + `X-Approve-Result: illegal-duration`, letting official client throw `ZeroGPUIllegalDuration`, not generic `RuntimeError`.
- `ZG-API-024`: `durationSeconds > max_duration_seconds` MUST be handled as `illegal-duration`; default cap in 8.4 (product decision, suggested 120s, configurable).

#### 6.3.3 Response A: Immediate Approval (200 JSON)

```http
HTTP/1.1 200 OK
Content-Type: application/json
X-Authenticated: regular
X-Approve-Result: approved

{"idle":true,"nvidiaIndex":0,"nvidiaUUID":"MIG-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx","allowToken":"zt_lease_7f3c..."}
```

Field semantics (E1):

| Field | Type | Meaning |
|---|---|---|
| `idle` | bool | GPU currently has no other active task; client can reuse resident worker. `false` → client creates new worker |
| `nvidiaIndex` | int | logical GPU/MIG index, key for client `workers` dict |
| `nvidiaUUID` | str | real GPU/MIG UUID; child process sets `CUDA_VISIBLE_DEVICES` with it |
| `allowToken` | str | lease token, passed to `/allow` and `/release` |

**Precise `idle` semantics**:

- `idle=true` only means "GPU currently free, and this Space's resident worker (if any) can be reused".
- If Space has no resident worker, `idle=true` is still harmless; client creates new worker and calls `/allow`.
- `idle=false`, client creates new worker and calls `/allow`; old worker is `workers.pop()`'d and not reused.
- Server MUST NOT return `idle=true` for a GPU that has an active lease from another Space.
- Server SHOULD return `idle=true` when "same Space's resident worker still alive and idle", else official client forks new worker each time, breaking model-memory reuse.

#### 6.3.4 Response B: Queued (200 SSE)

```http
HTTP/1.1 200 OK
Content-Type: text/event-stream
Cache-Control: no-cache
Connection: keep-alive
X-Accel-Buffering: no
X-Queuing-Reason: node
X-Approve-Result: approved
```

Event format (E1):

```text
event: ping

event: failed

event: succeeded
data: {"idle":true,"nvidiaIndex":0,"nvidiaUUID":"MIG-...","allowToken":"zt_lease_..."}

```

Precise behavior of parser `sse_parse()`:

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

Resulting **hard framing rules**:

1. Each `iter_text()` chunk MUST contain exactly one complete event.
2. `ping`/`failed` events in this spec MUST send only `event:` line; **no** `data:` line. Official parser ignores extra lines for these events, but multi-line increases chunk-boundary ambiguity; forbidden in Strict Mode.
3. `succeeded` event MUST have exactly `event: succeeded` + one `data: {...}` line; no extra lines, no `id:`, `retry:`, comment lines.
4. Events separated by blank line; trailing whitespace at chunk end ignored by `strip()`.
5. Two events in one chunk not allowed:
   - `event: ping\n\nevent: succeeded\ndata: {...}` → parser returns only `ping`, **silently discards succeeded**;
   - client waits until 60s timeout or connection close.
6. One event split across multiple chunks not allowed: parser `assert` fails on first incomplete chunk, client throws `AssertionError`, not readable error.

**Server output discipline (must satisfy all)**:

- HTTP/1.1 chunked transfer; per event one `write()` + `flush()`.
- Disable response compression (`Content-Encoding` not gzip/br/zstd); compression changes chunk boundaries.
- Disable proxy buffering: `X-Accel-Buffering: no`, `Cache-Control: no-cache`.
- Set `TCP_NODELAY`; no Nagle coalescing between events.
- At least 10ms between events (suggested 50ms), reduce kernel/proxy merge probability.
- `ping` every 10–15 seconds; must be < client 60s timeout.
- Queue timeout 60 seconds; counted from queue entry, not HTTP connection start.
- On client disconnect MUST cancel queuing; if `succeeded` produced but client disconnected, lease enters orphan reclamation (see 6.3.9).

**Duplicate `succeeded` mitigation (SHOULD)**:

Because official client parses per chunk, network layer may still merge `ping` and `succeeded`. To reduce probability of "succeeded swallowed by ping":

- After grant, server MAY re-send same `succeeded` event every 100ms, up to 2 seconds, until write failure / client close.
- Duplicate events MUST use **same** `allowToken` and `grant_id`; must not create multiple leases.
- Client returns on first `succeeded`; subsequent writes fail due to closed connection; server ignores `BrokenPipe`.
- Not part of official protocol, but server compensation for official parser defect; must not change event format.

#### 6.3.5 Response C: Quota/Duration Error (429)

```http
HTTP/1.1 429 Too Many Requests
Content-Type: application/json
X-Authenticated: regular
X-Approve-Result: quota-exceeded

{"left":5,"wait":18.5}
```

`QuotaInfos` model (E1):

```python
class QuotaInfos(BaseModel):
    left: int
    wait: timedelta
```

Hard requirements:

- `left` MUST be integer (JSON number, no fraction). pydantic v2 accepts `5.0` but rejects `5.5`, v1 coerces; to avoid cross-version differences, server must send integer.
- `wait` recommended numeric seconds (JSON number, may be negative float); pydantic v1/v2 accept int/float/ISO 8601 duration.
- `wait` negative → client throws `ZeroGPUIllegalDuration`.
- `wait == 0` and authenticated → client throws `ZeroGPUQuotaExceeded`, message "You have exceeded your ZeroGPU runs limit".
- `wait > 0` and authenticated → client throws `ZeroGPUQuotaExceeded`, message contains `requested vs left` and `Try again in {wait}`.
- No token → client throws "Space app has reached its GPU limit" regardless of `wait`.
- `X-Approve-Result: pending-overquota-exceeded` takes priority over `wait` branch, client throws `ZeroGPUPendingCreditsExceeded`.

**Client branch order (respond per this order)**:

```text
1. X-Approve-Result == pending-overquota-exceeded → PendingCreditsExceeded
2. wait < 0 → IllegalDuration
3. token is None → QuotaExceeded("Space app has reached its GPU limit")
4. wait == 0 → QuotaExceeded("runs limit")
5. wait > 0 → QuotaExceeded("requested vs left, try again in wait")
```

**`requested` display formula (E1)**:

```python
requested = round(duration_seconds)          # duration_seconds already includes duration_factor
requested *= 2 if gpu_size == 'xlarge' else 1
```

So `large` 60s request → client displays `90s requested`; `xlarge` 60s request → displays `120s requested`.

**`X-Approve-Result` scenario mapping**:

| Scenario | HTTP | `wait` | `X-Approve-Result` | Client exception |
|---|---|---:|---|---|
| quota insufficient | 429 | > 0 | `quota-exceeded` | `ZeroGPUQuotaExceeded` |
| runs limit | 429 | 0 | `runs-exceeded` | `ZeroGPUQuotaExceeded` |
| illegal duration / over cap | 429 | < 0 | `illegal-duration` | `ZeroGPUIllegalDuration` |
| pending overquota exceeded | 429 | any | `pending-overquota-exceeded` | `ZeroGPUPendingCreditsExceeded` |
| anonymous shared pool exhausted | 429 | any | `quota-exceeded` | `ZeroGPUQuotaExceeded` (Space app wording) |

#### 6.3.6 Response D: Other Status Codes

| Status | Meaning | Official client behavior (E1) |
|---|---|---|
| `400` | invalid params (tokenVersion, gpuSize, duration format) | `RuntimeError("ZeroGPU API /schedule error: 400 (Bad Request)")` |
| `401` | proxy token expired / invalid signature, edge rejects fallback | `ZeroGPUClientError("Expired ZeroGPU proxy token")` |
| `404` | Space not registered / deleted | generic `RuntimeError` |
| `409` | same request being processed / state conflict | generic `RuntimeError`; client does not auto-retry |
| `429` | quota / duration / pending overquota | see 6.3.5 |
| `503` | no GPU available (non-queuing mode / all nodes busy) | `ZeroGPUClientError("No GPU was available")` |
| other `4xx/5xx` | internal error | generic `RuntimeError`, includes status and reason phrase |

**Notes**:

- `503` only applies to `enableQueue=false` or explicit "no queue" path; official client always `enableQueue=true`, so normally use SSE `failed` not 503.
- `401` should be used sparingly: if token invalid but can fall back anonymous, prefer anonymous fallback (omit `X-Authenticated`), don't fail whole request. Official client prints "Falling back to IP-based quotas".
- `409` on `/schedule` is not a retryable signal; client does not auto-retry; user sees error. For idempotency use 200 + same grant.

#### 6.3.7 `durationSeconds` Boundaries

| Input | Client sends | Server suggestion |
|---|---:|---|
| `duration=None` | 60 (large → 90) | normal |
| `duration=45` large | 68 | normal |
| `duration=45` xlarge | 45 | normal |
| `duration=0` | 0 | 429 + `wait=-1` + `illegal-duration` |
| `duration=-1` (int) | `timedelta(seconds=-1).seconds=86399` → large 129598 (round) | treat as over-cap; this is official `.seconds` quirk, don't try to "fix" |
| `duration=timedelta(days=1, seconds=5)` | 5 (large → 8) | mod-24h; treat as 8 seconds |
| `duration=1.9` | `timedelta(seconds=1.9).seconds=1` → large 2 | treat as 2 seconds |
| `duration=True` | `timedelta(seconds=True).seconds=1` → large 2 | no special handling |

**Requirements**:

- `ZG-API-025`: server MUST NOT try to "correct" `.seconds` wrap-around; handle by integer client sent, else inconsistent with official client display.
- `ZG-API-026`: server SHOULD record raw `durationSeconds` and `gpuSize` for debugging `duration_factor` misconfiguration.

#### 6.3.8 Token Handling and Fallback

Official client:

- reads token from Gradio header `x-ip-token`;
- tries base64-decode JWT payload; on failure only warns, doesn't block request;
- if payload has `error` field, warns "Falling back to IP-based quotas ({token_error})";
- still passes token as `token` query parameter.

Server requirements:

- `ZG-API-027`: token may be JWT or opaque; must not assume base64-decodable.
- `ZG-API-028`: JWT MUST verify signature, `exp`, `nbf` (if any), `aud`/`iss` (if any); must not just decode payload.
- `ZG-API-029`: token invalid / expired → SHOULD fall back anonymous quota, omit `X-Authenticated`, record `token_fallback` metric; return 401 only if edge explicitly requires rejection.
- `ZG-API-030`: token valid but user not entitled → must not grant authenticated quota; treat as anonymous or 429.
- `ZG-API-031`: server MUST NOT write token to URL access logs; token in query params must be redacted in logs.

#### 6.3.9 SSE Disconnect, Retry, Orphan

Official client when `next(res)` throws `httpx.RemoteProtocolError`:

```python
if not _first_attempt:
    raise RuntimeError("Error while re-trying after queue disconnect")
return schedule(task_id, duration, _first_attempt=False)
```

Note: recursive retry **does not pass `gpu_size`**, so second request has no explicit `gpuSize`, falls back `default_gpu_size()`. Usually `None`, request omits `gpuSize`, server treats as `large`; but if startup packing exceeds `xlarge_threshold`, `default_gpu_size()` returns `xlarge`, then duration no longer multiplied by `duration_factor`. This is an official-client bug/quirk, server can't fix, can only:

- If first request already granted, treat as orphan, reclaim after `allow_ttl`;
- Second request re-queues with new `gpuSize` (maybe large);
- Don't reuse first xlarge grant just because `taskId` is same.

**Requirements**:

- `ZG-API-032`: after SSE disconnect, server MUST cancel queuing; if already granted, MUST mark orphan and release / refund quota after `allow_ttl` (default 60s).
- `ZG-API-033`: server MUST NOT correlate two requests by `taskId`; use server `grant_id` only.
- `ZG-API-034`: if client disconnects after `succeeded`, official client attempts `release(event.data.allowToken)`; server MUST accept release and handle idempotently.
- `ZG-API-035`: server SHOULD periodically send `ping` in SSE; if no event within 60s, client may timeout / disconnect.

#### 6.3.10 `/schedule` Requirements Summary

- `ZG-API-040`: `/schedule` MUST return 200 JSON when GPU available and no queuing; when queuing MUST return 200 SSE, not 202 / long-polling.
- `ZG-API-041`: on SSE disconnect, server MUST cancel queuing; if lease produced but client not received, reclaim after `allow_ttl`.
- `ZG-API-042`: queue timeout default 60s; on timeout MUST send `event: failed` and release reservation.
- `ZG-API-043`: `X-Approve-Result`, `X-Authenticated`, `X-Queuing-Reason` MUST match 6.1.3; must not replace with body fields (official client reads headers only).
- `ZG-API-044`: same `(space_id, task_id)` within 30s MUST NOT auto-idempotent; `task_id` is not a call ID. For idempotency use `grant_id` or explicit client request ID (official client does not send).
- `ZG-API-045`: `durationSeconds` must be positive integer; `0`/negative/non-finite → 429 + `wait<0` (official client readability first), or 400 (only if explicitly unsupported).
- `ZG-API-046`: `gpuSize=xlarge`, server MUST reserve 2× quota, record `quota_multiplier=2`.
- `ZG-API-047`: Strict Mode, official client `durationSeconds` already multiplied by profile `duration_factor` (RTX Pro 6000 `large` 1.5, `xlarge` 1.0); server MUST NOT multiply `1.5` again.
- `ZG-API-048`: `token` present but invalid signature / expired / not entitled, server MUST NOT grant authenticated quota; SHOULD fall back anonymous and omit `X-Authenticated`.
- `ZG-API-049`: all 200/429 responses MUST have `Content-Type`; missing → client `KeyError`.
- `ZG-API-050`: `X-Authenticated` team/enterprise map to `pro`; must not return `team`/`enterprise` (not in Literal).
- `ZG-API-051`: SSE MUST one event per chunk + flush; no compression; no multiple events in one chunk.
- `ZG-API-052`: `succeeded` SHOULD re-send (same token) to mitigate chunk merging; duplicate must not create multiple leases.
- `ZG-API-053`: `idle` MUST accurately reflect resident worker reusability; must not randomly return false to "make client create new worker" (breaks model reuse).
- `ZG-API-054`: server MUST generate unguessable `allowToken` per grant; must not derive from `taskId` or function name.
- `ZG-API-055`: SSE MUST NOT send empty chunk or pure-whitespace chunk; former ends `sse_stream()` early, latter triggers `sse_parse()` unpack error.

---

### 6.4 `POST /allow`

**Purpose**: `fork`ed child process, before really using GPU, binds lease to its own PID.

**Request**:

```http
POST /allow?allowToken=zt_lease_...&pid=12345
```

Official client:

```python
pid = os.getpid()
assert pid != 1, "Allowing PID 1 on ZeroGPU will end up killing your Space"
assert api_client().allow(allow_token=allow_token, pid=pid) is httpx.codes.OK
```

Therefore:

- `/allow` MUST return **exactly 200**; 201/202/204 trigger `AssertionError`.
- Client calls in child process; `pid` is forked child PID.
- Parent does not allow on behalf of child.
- Official client itself rejects PID 1; server must also reject, cannot rely on client.

| Status | Meaning | Client behavior |
|---|---|---|
| `200` | bind success, lease `RUNNING`, billing starts | continue `torch.unpatch/init/move` |
| `400` | missing params / invalid pid | `AssertionError` (assert fail) → task error |
| `403` | PID=1, PID not in Space cgroup, UID mismatch | `AssertionError` → task error |
| `404` | token not found / expired / released | `AssertionError` → task error |
| `409` | token already bound other PID, or state not `ADMITTED` | `AssertionError` → task error |
| `410` | token expired (may use 404 instead, but document) | `AssertionError` → task error |

**Requirements**:

- `ZG-API-060`: MUST reject `pid == 1`; return 403, log security audit.
- `ZG-API-061`: MUST read `/proc/<pid>/cgroup` (or equivalent container metadata), verify PID belongs to Space matching `cgroupPath`; mismatch → 403.
- `ZG-API-062`: MUST verify call is from that Space's sidecar / workload identity; allowToken alone insufficient.
- `ZG-API-063`: after `allow` success, record `allowed_at`, `pid`, `gpu_uuid`, start billing clock.
- `ZG-API-064`: before `allow`, GPU specified by lease MUST NOT be exposed as available CUDA device to Space; if device node exists, must restrict access via cgroup / runtime. After `allow`, only expose lease-specified GPU/MIG UUID.
- `ZG-API-065`: repeated allow same token same PID within TTL SHOULD idempotent 200; different PID MUST 409.
- `ZG-API-066`: reuse authorization (`allow_required=false`) does not receive `/allow`; server MUST treat grant as `RUNNING` at `/schedule`, not wait for allow until timeout.
- `ZG-API-067`: after `allow` success, Node Agent MUST confirm `nvidiaUUID` still belongs to node / lease; if UUID changed (node restart / MIG rebuild), return 409 and release reservation.

---

### 6.5 `POST /release`

**Purpose**: release GPU after task ends (success / failure).

**Request**:

```http
POST /release?allowToken=zt_lease_...&fail=false
```

Official client:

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

Therefore:

| Status | Meaning | Client behavior |
|---|---|---|
| `200` | released and billed | normal return |
| `204` | non-reuse lease never used (not allowed) | warn "GPU device not used"; return None |
| `404` | token unknown / expired | silent only if `allow_404=true`; else warning; return None |
| `409` | state conflict (e.g. already released) | **throws `RuntimeError`**, even if task already succeeded |
| other `2xx` | released | normal return |
| other `4xx/5xx` | internal error | throws `RuntimeError` |

**Requirements**:

- `ZG-API-070`: `release` MUST be idempotent; repeated release must not double-charge. Repeated release suggested 200 (already done), not 409.
- `ZG-API-071`: **non-reuse lease** (`allow_required=true`) never allowed MUST return 204, no quota charge, no GPU usage recorded; **must not** misclassify reuse authorization as 204 because "no current resident worker".
- `ZG-API-072`: allowed lease MUST bill by actual GPU-held time (see Chapter 8), even if `fail=true`.
- `ZG-API-073`: `fail=true` MUST record task failure reason / event, but doesn't change billing rule; unless product policy explicitly "no charge on failure", make configurable.
- `ZG-API-074`: after release, MUST clean up GPU processes / memory / MIG state; next lease must not see previous tenant's data.
- `ZG-API-075`: if Space process crashes, sidecar / Node Agent MUST auto release/fail within lease TTL, record orphan lease metric.
- `ZG-API-076`: **reuse authorization**: `allow_required=false` grant on `/release` MUST return 200 (not 204), bill `granted_at → released_at`; even if resident worker died / evicted before release, must not change to 204. Otherwise every worker reuse prints "GPU device not used", and quota may be missed.
- `ZG-API-077`: `release` `fail` param MUST parse bool; `fail=1`/`fail=true`/`fail=false` accepted; invalid → 400.
- `ZG-API-078`: `release` MUST NOT require `pid`; official client does not send.
- `ZG-API-079`: `release` failure (5xx) → client throws `RuntimeError`; server SHOULD make release reliable, async cleanup / reconciliation.

---

### 6.6 `GET /queue-size`

**Purpose**: Gradio UI / monitoring reads queue length.

Official client:

```python
res = self.client.get('/queue-size')
assert res.status_code == 200, res.status_code
size = res.json()
return size
```

Response:

```json
3
```

Requirements:

- `ZG-API-080`: Strict Mode MUST return bare JSON number (int or float), not `{"queue_size": 3}`, array, or string.
- `ZG-API-081`: status MUST be 200; non-200 triggers `AssertionError`.
- `ZG-API-082`: return SHOULD include total waiting tasks for this Space's `node` + `concurrency`; at least not only global node queue ignoring Space concurrency queue.
- `ZG-API-083`: must be side-effect-free, low-latency; must not trigger scheduling.
- `ZG-API-084`: anonymous / authenticated requests both allowed; must not require token.

---

### 6.7 SSE Details and Disconnect

#### 6.7.1 Network and Buffering

- `Content-Type: text/event-stream`.
- Recommended headers: `Cache-Control: no-cache`, `Connection: keep-alive`, `X-Accel-Buffering: no`.
- Forbid `Content-Encoding` (gzip/br/zstd); compression merges / splits chunks.
- Per event separate HTTP chunk; flush after write.
- `TCP_NODELAY` on; event interval ≥ 10ms.
- Reverse proxy must disable buffering; else `iter_text()` may receive multiple events at once.

#### 6.7.2 Heartbeat and Timeout

- Heartbeat: `event: ping` every 10–15s; must be < client 60s timeout.
- Queue timeout: default 60s; counted from queue entry.
- Heartbeat does not reset queue timeout; only prevents HTTP connection idle timeout.
- Client checks `ctx.disconnected()` on `ping`; if page closed, client `res.close()` and throws "Connection closed by visitor while queueing".

#### 6.7.3 Disconnect Detection

- Server senses TCP close / heartbeat write failure.
- On client disconnect MUST cancel queuing.
- If `succeeded` produced but client disconnected:
  - lease enters `ADMITTED`, waits `/allow`;
  - no allow within `allow_ttl`, reclaim and refund quota;
  - if client already called `/release` before disconnect, handle as release.

#### 6.7.4 Event Content

- No unescaped multi-line JSON in SSE; `data:` must be single line.
- No empty chunk: `sse_stream()` `break`s on `len(text) == 0`, client then throws "Unexpected end of stream".
- No pure-whitespace chunk: `sse_parse()` `splitlines()` empty, unpack throws `ValueError`.
- No `id:`, `retry:`, comment lines (starting `:`).
- `failed` event has no data; client uses only to trigger `ZeroGPUQueueTimeout`.
- `succeeded` data must be `ScheduleResponse` JSON; field types correct.
- If server needs to convey failure reason, log / audit, don't stuff in SSE data (client doesn't parse).

---

### 6.8 Device API Error Code Table

| HTTP | code | Scenario | Official client behavior |
|---|---|---|---|
| 400 | `invalid_argument` | missing / invalid params | generic `RuntimeError` |
| 401 | `proxy_token_expired` | X-IP-Token expired / signature wrong, edge rejects fallback | "Expired ZeroGPU proxy token" |
| 403 | `pid_not_allowed` | PID=1 / cgroup mismatch | allow assert / task error |
| 404 | `space_not_found` | Space not registered | startup retry / fail |
| 404 | `lease_not_found` | allow/release token unknown | release tolerated; allow task error |
| 409 | `lease_conflict` | duplicate / state conflict | schedule generic error; release throws `RuntimeError` |
| 410 | `lease_expired` | allow TTL expired | task aborted |
| 429 | `quota_exceeded` | quota insufficient | `ZeroGPUQuotaExceeded` |
| 429 | `illegal_duration` | requested over max duration | `ZeroGPUIllegalDuration` |
| 429 | `runs_exceeded` | runs limit | `ZeroGPUQuotaExceeded` |
| 429 | `pending_overquota_exceeded` | pending overquota | `ZeroGPUPendingCreditsExceeded` |
| 503 | `no_gpu_available` | no GPU (non-queue) | `ZeroGPUClientError` |
| 504 | `scheduler_timeout` | scheduling timeout | generic `RuntimeError`; suggest SSE failed |

---

### 6.9 Device API Compatibility Checklist

Before proceeding to Chapter 7, L1 build MUST pass:

- [ ] Official `spaces` client unmodified, can import and connect to sidecar.
- [ ] `/startup-report` 200/404/500 three paths match 6.2.
- [ ] `/schedule` 200 JSON, 200 SSE, 429 four branches, 401, 503 all replayed.
- [ ] `sse_parse()` no exception per event chunk.
- [ ] Multi-event merged chunk behavior recorded (expected event loss), with duplicate `succeeded` mitigation.
- [ ] `/allow` exactly 200; PID 1 / cgroup mismatch rejected.
- [ ] `/release` 200/204/404/409 behavior matches 6.5.
- [ ] `/queue-size` returns bare number.
- [ ] `X-Authenticated`/`X-Queuing-Reason`/`X-Approve-Result` only allowed values.
- [ ] All 200/429 have `Content-Type`.
- [ ] `taskId` not used as idempotency key.
- [ ] `durationSeconds` not multiplied by `duration_factor` again.
---
## 7. Space Runtime Specification (L2 Core)

> This chapter takes `spaces/zero/{decorator,wrappers,lifecycle,gradio,middleware,config}.py`, `spaces/zero/torch/*` from `spaces==0.52.0.dev5` as authoritative (E1).  
> The key to L2 is not "we re-implement CUDA simulation", but **making the official package run under correct container / filesystem / device conditions**; any self-built replacement breaks C-Wire.

### 7.1 Runtime Image and Dependencies

Strict Mode MUST satisfy the following matrix:

| Item | Requirement | Evidence |
|---|---|---|
| SDK | Gradio 4+; official currently supports only Gradio (Docker/Static don't support ZeroGPU) | E2 |
| Python | `3.10 – 3.14`; official test matrix 3.10.13 / 3.12.12 | E1/E2 |
| PyTorch | `2.8.0 – 2.13.0`; AOTInductor needs 2.8+ | E2 |
| `spaces` package | pin `0.52.0.dev5` or verified equivalent; no self-built same-named package | E1 |
| pydantic | `1.x` and `2.x` both pass; official declares `pydantic>=1,<3` | E1 |
| CUDA | matches PyTorch wheel; driver provided by node | E1 |
| app entry | `app.py` / `app_file`; `app_port` default 7860 | E2 |
| model loading | must support module-top-level `.to("cuda")` (see 7.4) | E2 |
| cgroup | `/proc/self/cgroup` readable, has `:devices:` line (v1) or `::` line (v2) | E1 |
| GPU info | `/proc/driver/nvidia/gpus/*/information` readable, `Model:` matches `configs.json` | E1 |
| offload | `ZEROGPU_OFFLOAD_DIR` filesystem must support `O_DIRECT` | E1 |

**Requirements**:

- `ZG-RT-001`: Strict Mode MUST use official `spaces`; `import spaces` must resolve to official package, not overridden by `python-sdk/zerotgpu`.
- `ZG-RT-002`: `spaces` MUST be imported before any real CUDA initialization; if CUDA already initialized, official package throws `RuntimeError(BAD_FORK_EXCEPTION_MESSAGE)`, platform MUST fail startup not bypass.
- `ZG-RT-003`: Space container MUST run non-root, read-only root FS, minimal privileges; user code must not access host GPU management interfaces.
- `ZG-RT-004`: Space `requirements.txt` / dependency install MUST be reproducible; image digest pinned; no arbitrary runtime `pip install` (unless dev mode explicitly allowed).
- `ZG-RT-005`: image MUST provide pydantic v1 and v2 test variants; not just current default.
- `ZG-RT-006`: Gradio `<7.0.0.dev0` MUST use official `spaces.zero.gradio.patch()`; Gradio `7+` MUST use version with native ZeroGPU integration, or app entry explicitly calls `spaces.startup()` (official alias `zerogpu_startup`). Must not assume `7+` auto-patches.
- `ZG-RT-007`: `/proc/driver/nvidia/gpus` MUST be mounted read-only, `Model:` exact match `configs.json`; must not fake H200 default.
- `ZG-RT-008`: `ZEROGPU_OFFLOAD_DIR` MUST be on local FS supporting `O_DIRECT` (ext4/xfs/overlayfs etc.), not tmpfs; capacity at least "packed tensor total size + 20% buffer".

### 7.2 Environment Variables

Official `spaces/config.py` reads env vars at import time (E1). **Changing env vars after import has no effect**.

| Variable | Default | Official behavior | Strict Mode requirement |
|---|---|---|---|
| `SPACES_ZERO_GPU` | unset | `1/t/true` → `Config.zero_gpu=True`, enables ZeroGPU mode | MUST be `true` |
| `SPACES_ZERO_DEVICE_API_URL` | unset | in ZeroGPU mode must be non-empty else import-time `AssertionError` | MUST point to sidecar |
| `ZEROGPU_V2` | `true` | `true` uses `torch/patching.py`; `false` legacy patching | SHOULD be `true` |
| `ZEROGPU_OFFLOAD_DIR` | `~/.zerogpu/tensors` | `torch.pack()` O_DIRECT target | MUST be on writable O_DIRECT-capable volume |
| `ZEROGPU_MMAP_AUTOPRUNE_PATTERN` | `~/.cache/huggingface/hub/models--*/blobs/*` | cleanup matching mmap files after `torch.pack()` | adjustable per model cache path |
| `ZEROGPU_PROC_SELF_CGROUP_PATH` | `/proc/self/cgroup` | read by `self_cgroup_device_path()` | default OK; container must be readable |
| `ZERO_GPU_PATCH_TORCH_DEVICE` | unset | only legacy `patching_legacy.py` uses | Strict should not rely on |
| `ZEROGPU_CUDA_DEVICE_NAME` | `NVIDIA H200 MIG 3g.71gb` | **only read into `Config`, `spaces.zero` does not use** | **invalid**; don't use to set emulated device name |
| `ZEROGPU_CUDA_TOTAL_MEMORY` | `74625056768` | **only read into `Config`, `spaces.zero` does not use** | **invalid** |
| `ZEROGPU_CUDA_RESERVED_MEMORY` | `0` | **only read into `Config`, `spaces.zero` does not use** | **invalid** |
| `ZEROGPU_CUDA_CAPABILITY_MAJOR/MINOR` | `9/0` | **only read into `Config`, `spaces.zero` does not use** | **invalid** |
| `ZEROGPU_CUDA_MULTI_PROCESSOR_COUNT` | `60` | **only read into `Config`, `spaces.zero` does not use** | **invalid** |
| `ZEROTGPU_SPACE_ID` | unset | platform custom | MUST be injected by sidecar |
| `ZEROTGPU_SPACE_REVISION` | unset | platform custom | MUST be injected by sidecar |
| `ZEROTGPU_NODE_ID` | unset | platform custom | MUST be injected by sidecar |
| `ZEROTGPU_DEVICE_API_TOKEN` | unset | platform custom | sidecar only; not exposed to user code |

**Important correction (E1)**: `ZEROGPU_CUDA_*` in `0.52.0.dev5` are **dead config**. `spaces/zero/torch/static.py` directly uses `model/memory/sm_major/sm_minor/sm_count` from `spaces/zero/configs.json`. Therefore:

- Cannot make `large` report 48GB or change device name to RTX Pro 6000 via env vars.
- To change emulation values, can only modify `configs.json` (not recommended, breaks official package integrity) or make `get_config()` match correct `Model:`.
- If `/proc/driver/nvidia/gpus` unreadable, `get_config()` warns and falls back to `configs.json[0]` (H200: `memory=74625056768`, `duration_factor=1.0`, `xlarge_threshold=null`), inconsistent with official RTX Pro 6000 behavior.

**Requirements**:

- `ZG-RT-010`: `SPACES_ZERO_GPU` / `SPACES_ZERO_DEVICE_API_URL` MUST be injected by platform; user code must not override with forged values (sidecar must validate / isolate environment).
- `ZG-RT-011`: `ZEROTGPU_*` platform vars MUST NOT appear in user-visible logs / exceptions; sidecar identity token read-only.
- `ZG-RT-012`: Strict Mode MUST let `get_config()` select RTX Pro 6000 config via `/proc/driver/nvidia/gpus/*/information`; must not rely on `ZEROGPU_CUDA_*`.
- `ZG-RT-013`: platform MUST check `Config.zero_gpu` and `Config.zero_device_api_url` at container start; fail immediately if missing, don't wait for first `@spaces.GPU`.
- `ZG-RT-014`: `ZEROGPU_OFFLOAD_DIR` MUST be writable; before startup MUST clean old files, avoid reusing previous Space's residual tensors.
- `ZG-RT-015`: `/proc/self/cgroup` format MUST let `self_cgroup_device_path()` return; else official client `IndexError` before request. Platform should self-check at startup with clear error.

### 7.3 Startup Order (mandatory)

```text
1. Container starts; real GPU device nodes exist but cgroup/eBPF denies access
2. Python starts, import spaces first
3. spaces.zero.__init__ detects SPACES_ZERO_GPU=true
   → zerogpu_mode_enable()
      → torch.is_in_bad_fork() check
      → torch.patch() (CUDA simulation)
      → clear and create ZEROGPU_OFFLOAD_DIR
   → Gradio <7: spaces.zero.gradio.patch()
   → Gradio 7+: native integration or explicit spaces.startup()
4. App imports model, executes model.to("cuda") (simulated success)
5. ASGI lifespan startup
   → ZeroGPUMiddleware calls zerogpu_startup() before forwarded startup
      → config.get_config()
      → torch.pack() (O_DIRECT write offload)
      → if total_size > xlarge_threshold, default_gpu_size = "xlarge"
      → POST /startup-report
6. Platform marks Space RUNNING, accepts /schedule
7. Request enters @spaces.GPU
   → /schedule
   → fork worker
   → child /allow(pid)
   → torch.unpatch() + torch.init(nvidiaUUID) + torch.move()
   → execute user function
   → parent /release
```

Official Gradio integration details (E1):

- `spaces/zero/__init__.py` checks `importlib.metadata.version('gradio')` at import; if `< 7.0.0.dev0` calls `gradio.patch()` and `context.set_context_getter(gradio.get_zerogpu_context)`.
- `gradio.patch()` replaces `App.create_app`, `gr.mount_gradio_app`, `routes.mount_gradio_app`, `http_server.start_server`, patches `Queue` / exceptions.
- `App.create_app` uses `skip_zerogpu_startup=True`; `mount_gradio_app` uses default (startup runs `zerogpu_startup`).
- `http_server.start_server` also calls `zerogpu_startup()` when `zerogpu_mode_enabled()`.
- Therefore Gradio `<7` normal startup auto packs + startup-report; if app also calls `spaces.startup()`, may double pack/report (official `startup` is public alias); platform should avoid double call.

**Requirements**:

- `ZG-RT-020`: `/startup-report` MUST be called after `torch.pack()`, before app serves.
- `ZG-RT-021`: if `/startup-report` fails, Space MUST enter `RUNTIME_ERROR`, not expose "no GPU mode" fake success.
- `ZG-RT-022`: Space readiness probe MUST be based on `/startup-report` success, not just HTTP port.
- `ZG-RT-023`: after app reload / hot update, MUST re-run startup and increment revision.
- `ZG-RT-024`: `torch.pack()` failure (O_DIRECT unsupported, disk full, unpackable tensor) MUST put Space `RUNTIME_ERROR`, stop accepting requests.
- `ZG-RT-025`: platform MUST record `torch.pack()` `total_size`, duration, offload file size; when exceeding `xlarge_threshold` record `default_gpu_size=xlarge` (duration-factor semantics only, doesn't change request).
- `ZG-RT-026`: Gradio `7+` without native ZeroGPU integration, platform MUST require app to explicitly call `spaces.startup()` in image docs; else `startup-report` never happens.

### 7.4 CUDA Simulation and Root-Level Model Loading

HF ZeroGPU key user experience:

```python
import spaces
from diffusers import DiffusionPipeline

pipe = DiffusionPipeline.from_pretrained(...)
pipe.to("cuda")          # no real GPU at startup, but must succeed

@spaces.GPU
def generate(prompt):
    return pipe(prompt).images
```

Key replacements of official `torch.patch()` (E1):

| API | Emulated value / behavior |
|---|---|
| `torch.cuda.is_available()` | `True` |
| `torch.cuda.device_count()` | `1` |
| `torch.cuda.current_device()` | `0` |
| `torch.cuda.get_device_name()` | `config['model']` (RTX Pro 6000 → `NVIDIA RTX PRO 6000 Blackwell Server Edition`) |
| `torch.cuda.get_device_capability()` | `(config['sm_major'], config['sm_minor'])` (RTX Pro 6000 → `(12, 0)`) |
| `torch.cuda.get_device_properties()` | `name`, `major/minor`, `total_memory=config['memory']`, `multi_processor_count=config['sm_count']` (RTX Pro 6000 → 188) |
| `torch.cuda.memory.memory_stats_as_nested_dict()` | preset zero-value dict (CUDA 12/13 and 11 two structures) |
| `torch.cuda.cudart` | emulated object |
| `torch.cuda.synchronize()` | no-op |
| `torch._C._cuda_init` | throws, blocks real CUDA init |
| `torch.device` | `_DeviceStringOnly`, string device only |
| `torch.Tensor._make_subclass` / `UntypedStorage` | intercepted to record CUDA tensors |
| `bitsandbytes` | official `bitsandbytes().patch()` |

Emulation memory constants (E1):

```python
CUDA_TOTAL_MEMORY = config['memory']              # RTX Pro 6000: 101973950464
pytorch_base_memory = 309002240
CUDA_MEM_GET_INFO = (CUDA_TOTAL_MEMORY - pytorch_base_memory, CUDA_TOTAL_MEMORY)
```

**Note**: `large` and `xlarge` emulation both report `config['memory']` (full card), not 48GB/96GB. `large`'s real VRAM limit occurs after `torch.unpatch()`, determined by real MIG/device. Therefore:

- Don't force `large=48GB` in emulation; that changes official `torch.cuda.get_device_properties()` return.
- Real `large` task after `torch.init(nvidiaUUID)` should see MIG 48GB (or equivalent 48GB isolation); `xlarge` sees full card.
- If real device has no MIG, must use other mechanism to ensure 48GB isolation; `large` task must not use full-card VRAM.

`torch.pack()` and `torch.move()` (E1):

- `torch.pack()`:
  - only packs simulated CUDA tensors recorded in `cuda_aliases`;
  - opens `ZEROGPU_OFFLOAD_DIR/<id>` with `O_DIRECT`, writes tensor data;
  - returns total unpacked bytes;
  - if `total_size > xlarge_threshold`, `zerogpu_startup()` marks `default_gpu_size` `xlarge`; this **only affects** whether `get_duration_seconds()` multiplies `duration_factor`, doesn't make `/schedule` request carry `gpuSize`;
  - after packing cleans mmap files (`ZEROGPU_MMAP_AUTOPRUNE_PATTERN`), `gc.collect()`, `malloc_trim()`.
- `torch.move()`:
  - in worker moves packed tensors from disk/CPU to real CUDA;
  - uses `O_DIRECT` read;
  - calls `torch.cuda.synchronize()`.
- `torch.init(nvidia_uuid)`:
  - sets `os.environ['CUDA_VISIBLE_DEVICES'] = nvidia_uuid`;
  - calls `torch.Tensor([0]).cuda()` to trigger real CUDA init.
- `torch.is_in_bad_fork()`:
  - uses `ProcessPoolExecutor(fork)` in child to call `torch.cuda._is_in_bad_fork`;
  - if parent already initialized CUDA, startup throws `BAD_FORK_EXCEPTION_MESSAGE`.

**O_DIRECT hard requirements**:

- `packing.py` uses `os.O_CREAT | os.O_WRONLY | os.O_DIRECT` and `os.O_RDONLY | os.O_DIRECT`.
- FS must support O_DIRECT; tmpfs, some network FS, some overlay configs don't, returns `EINVAL`.
- buffer/offset/length alignment handled by official code; platform just ensures FS support.
- Disk space at least packed tensor total + 20%; else `torch.pack()` fails, Space `RUNTIME_ERROR`.
- Official `VM_MAX_SIZE = min(2**38, TOTAL_MEMORY // 2)`; large tensors may use several GiB temporary space.

**Requirements**:

- `ZG-RT-030`: Strict Mode MUST provide official CUDA simulation outside `@spaces.GPU`, so `torch.cuda.is_available()`, `.to("cuda")`, common allocation/copy calls don't crash.
- `ZG-RT-031`: simulated mode MUST record / pack all CUDA tensors; after startup `torch.pack()` moves to offload, releases emulated VRAM.
- `ZG-RT-032`: inside `@spaces.GPU` MUST switch to real CUDA; `torch.init(nvidiaUUID)` binds lease GPU, `torch.move()` moves packed tensors to real VRAM.
- `ZG-RT-033`: must not require user to move model loading into `@spaces.GPU`; root-level loading is official recommended path, must support.
- `ZG-RT-034`: `torch.compile` unsupported; MUST clear error or downgrade hint. AOTInductor/AoT (`torch.export` + `aoti`) MAY support, needs PyTorch 2.8+.
- `ZG-RT-035`: bitsandbytes, flash-attn compatibility SHOULD test official recommended versions; if incompatible clear error, no silent wrong result.
- `ZG-RT-036`: CUDA simulation must not be used by user code to bypass quota; real GPU access only after `allow` / reuse grant.
- `ZG-RT-037`: emulation `total_memory` MUST equal `memory` in `configs.json`; must not rewrite per `large`/`xlarge`.
- `ZG-RT-038`: `torch.pack()` offload files MUST be cleaned after task/worker exit; not reused across Spaces.
- `ZG-RT-039`: if `torch.pack()` `total_size` exceeds `xlarge_threshold`, platform MUST record `default_gpu_size=xlarge` client quirk; but since request still omits `gpuSize`, Strict Mode MUST reserve `large`, must not independently reserve 2× quota. If Space really needs full card, app must explicitly set `size="xlarge"`.

### 7.5 `@spaces.GPU` Decorator Semantics

Per official `spaces/zero/decorator.py` (E1):

```python
@spaces.GPU
def fn(...): ...

@spaces.GPU(duration=120)
def fn(...): ...

@spaces.GPU(duration=get_duration, size="xlarge")
def fn(...): ...
```

#### 7.5.1 Non-ZeroGPU Environment

`_GPU()` first line:

```python
if not zerogpu_mode_enabled():
    return task
```

Therefore:

- When `SPACES_ZERO_GPU` unset, decorator is **effect-free**: returns original function, no network, no GPU request, no `zerogpu` mark.
- `async` functions in non-ZeroGPU env not rejected; returned as-is.
- Generator functions in non-ZeroGPU env returned as-is.
- This is official behavior; don't force error in non-ZeroGPU env.

#### 7.5.2 Parameters and Legacy Branches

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

Therefore:

- `@spaces.GPU(45)` → `duration=45`.
- `@spaces.GPU("xlarge")` → `size="xlarge"`.
- `@spaces.GPU(45, size="xlarge")` → `duration=45, size="xlarge"`.
- `enable_queue` accepted but ignored, warning; queue always enabled.
- `size` **not validated at decoration**; `size="foo"` passed to server, server returns 400.
- `duration` can be `int`, `float`, `timedelta`, or callable; `bool` is `int` subclass, treated 0/1 seconds.

#### 7.5.3 Caching and Repeated Decoration

```python
decorated_cache: dict[Callable, Callable] = {}
...
if task in decorated_cache:
    return decorated_cache[task]
```

Therefore:

- Same function re-decorated returns **first** wrapper; later `duration`/`size` ignored.
- wrapper itself cached: `decorated_cache[decorated] = decorated`.
- If code first `@spaces.GPU(duration=10)` then `@spaces.GPU(duration=100)` wraps same function, second has no effect.
- Platform/tests must not assume "later decoration overrides earlier".

#### 7.5.4 async

```python
if inspect.iscoroutinefunction(task):
    raise NotImplementedError
```

- Only in ZeroGPU mode and `async def`, throws `NotImplementedError` (no message).
- Non-ZeroGPU mode doesn't throw.
- ZeroTGPU to support async must use explicit extension flag, not change official semantics by default.

#### 7.5.5 Generators

- `inspect.isgeneratorfunction(task)` → `generator_function_wrapper`.
- each `yield` returned via `res_queue`; on client disconnect `stop_event` set, worker closes generator.
- global timeout `GENERATOR_GLOBAL_TIMEOUT = 20 * 60` seconds; timeout throws `queue.Empty` (unwrapped), client sees exception.
- after generator ends (`EndResult`) parent `/release`, worker saved for reuse.
- generator exception → `/release(fail=True)`, throws `ZeroGPUTaskException`.
- generator task doesn't need return all results at once; but worker runs only one generator at a time.

#### 7.5.6 Precise `duration` Semantics

- Default 60 seconds.
- numeric duration converted to `timedelta` in `wrappers.process_duration()`.
- `client.get_duration_seconds()` uses `.seconds`, multiplies `duration_factor` (non-xlarge), `round()` last.
- server receives integer; don't multiply again.
- official client only sends `duration_warning` when task exceeds `duration_seconds`, **doesn't kill**; server may abort by hard-timeout policy (see 8.4), but client won't stop itself.
- duration is "max run time", not "billed time"; billing by actual held seconds (see 8.4).

#### 7.5.7 `size` and Defaults

- `size=None` → request omits `gpuSize`, server treats `large`; `default_gpu_size()` only decides whether `durationSeconds` multiplies `duration_factor`.
- Even if `torch.pack()` exceeding `xlarge_threshold` makes `default_gpu_size()` return `xlarge`, request still omits `gpuSize`; client just doesn't multiply `duration_factor`, doesn't auto get full card.
- `size="large"` / `"xlarge"` explicit; only explicit `"xlarge"` sends `gpuSize=xlarge`.
- invalid `size` not validated at decoration; server 400.
- `xlarge` quota multiplier 2; `large` 1.
- `xlarge` usually queued later (see 8.2).

#### 7.5.8 Return Values, Exceptions, Pickle

- args and return value must be picklable; `worker.arg_queue.put()` failure `release(fail=True)` and throws `PicklingError`.
- user exception in worker wrapped `ExceptionResult`; parent prints traceback, `/release(fail=True)`, throws `ZeroGPUTaskException(message=error_cls, worker=(exception, traceback))`.
- original exception type/message preserved in `worker_exception`; Gradio `ErrorProxy` converts to `gr.Error` where possible.
- unpicklable result → worker returns `ExceptionResult(PicklingError)`; parent treats task failed.
- `functools.wraps` preserves metadata; `setattr(decorated, 'zerogpu', None)` official mark.

#### 7.5.9 Concurrency and Forked

- wrapper has `workers: dict[nvidiaIndex, Worker]`; one worker per GPU index.
- `global forked`: inside worker child, calling decorated function again executes original directly, no recursive `/schedule`.
- parent's multiple threads can concurrently call same wrapper; each call independent `/schedule`, independent token; same GPU worker runs one task at a time.
- decorator requirements listed item by item next (`ZG-RT-040`–`ZG-RT-058`).

**Requirements**:

- `ZG-RT-040`: non-ZeroGPU env MUST effect-free, return original; no network, no GPU.
- `ZG-RT-041`: default `duration=60`; support `int`, `float`, `datetime.timedelta`, `Callable[..., duration]`; dynamic duration called with same `args/kwargs` as target.
- `ZG-RT-042`: default `size="large"`; support `"xlarge"`; invalid MUST server 400. For legacy compat, `@spaces.GPU(45)` MUST mean `duration=45`, `@spaces.GPU("xlarge")` MUST mean `size="xlarge"`.
- `ZG-RT-043`: legacy `enable_queue`: accept but ignore, warning; queue always enabled.
- `ZG-RT-044`: `async def` in ZeroGPU mode MUST throw `NotImplementedError`; non-ZeroGPU returned as-is. ZeroTGPU to support async must use explicit extension flag.
- `ZG-RT-045`: generator function MUST support streaming yield; on client disconnect MUST close generator and release; global timeout 20 minutes.
- `ZG-RT-046`: decorator MUST preserve `functools.wraps` metadata; same function re-decorated MUST return first wrapper (official `decorated_cache`); second duration/size MUST NOT take effect.
- `ZG-RT-047`: inside already-forked worker, calling decorated function again MUST execute original, not recursive `/schedule`.
- `ZG-RT-048`: args/return MUST be picklable; if not, MUST release(fail=true) and raise clear exception.
- `ZG-RT-049`: user exception MUST preserve original type/message/traceback; parent release(fail=true), don't swallow.
- `ZG-RT-050`: at requested duration SHOULD warn (official `duration_warning`); server may then abort, but client doesn't force kill.
- `ZG-RT-051`: concurrent calls MUST be thread-safe; each call independent schedule/lease; worker reused by `nvidiaIndex`, two tasks not run in same worker concurrently.
- `ZG-RT-052`: invalid `size` MUST NOT crash at decoration; server MUST return 400, client generic RuntimeError.
- `ZG-RT-053`: `duration` negative / cross-day, MUST preserve official `.seconds` wrap; not correct on platform.
- `ZG-RT-054`: `round()` MUST use Python banker's rounding; tests cover `.5` boundary.
- `ZG-RT-055`: `task_id = id(task)` function-level, not call-level; platform must not use for idempotency / dedup.
- `ZG-RT-056`: `decorated_cache` behavior MUST test; repeated decoration, re-decorating wrapper, different duration/size all covered.
- `ZG-RT-057`: `zerogpu` mark MUST only be set on ZeroGPU-mode wrapper; non-ZeroGPU original not given attribute.
- `ZG-RT-058`: `@spaces.GPU` `duration`/`size` MUST NOT be pre-validated stricter on platform; go by official client request.

### 7.6 Fork/Worker Protocol

Key flow of official `wrappers.py` (E1):

1. `multiprocessing.get_context("fork")`.
2. parent `/schedule` gets `allowToken`, `nvidiaIndex`, `nvidiaUUID`, `idle`.
3. `workers.pop(nvidiaIndex)`:
   - if worker exists, process alive, `idle=true`, reuse;
   - else create new `Worker`.
4. create new `Worker`:
   - create `arg_queue`, `res_queue`, `stop_event`;
   - compute server FDs to close (`get_process_connections()` match `server_ports`);
   - `fork` child, `target=worker_loop`, `daemon=True`;
   - start sentinel thread, after child exits `apply_cleanups(pid)` and put `None` in `res_queue`.
5. child `worker_loop`:
   - `global forked = True`;
   - register `SIGTERM` handler closes `arg_queue`;
   - get `(args, kwargs), worker_context_setup` from `arg_queue`;
   - first task calls `worker_init`:
     - close inherited FDs;
     - remove tqdm multiprocessing lock;
     - `client.allow(allow_token)` (assert 200);
     - `torch.unpatch()`;
     - `torch.init(nvidia_uuid)`;
     - `torch.move()`;
   - subsequent tasks no allow;
   - execute user function, put result in `res_queue`;
   - generator yields one by one, ends `EndResult`.
6. parent:
   - put `(args, kwargs)` in `arg_queue`; `PicklingError` → `release(fail=True)`;
   - wait `res_queue`:
     - `None` → worker died / aborted → `release(fail=True, allow_404=True)`, throws `ZeroGPUTaskAborted`;
     - `ExceptionResult` → `release(fail=True)`, throws `ZeroGPUTaskException`;
     - `OkResult` → save worker `workers[nvidiaIndex]`, `release()`, return result.
7. generator:
   - `yield_queue` + `fill_yield_queue` thread;
   - `EndResult` → save worker, `release()`;
   - `GeneratorExit` → `stop_event.set()`, worker closes generator.

**Key compatibility points (E1)**:

- **Reuse path does not call `/allow`**. Child allows only on first `worker_init`; subsequent tasks reuse CUDA context directly.
- Parent calls `/release` each time with a **fresh** `allowToken`, even if token never allowed.
- `idle=false`, create new worker; old worker `pop`'d, official client doesn't explicitly terminate; platform / Node Agent should reclaim.
- `Worker` is `daemon=True`; parent exit kills child.
- child closes inherited server FDs; else Gradio port / connection leaks.
- `assert worker.arg_queue.empty()` / `assert worker.res_queue.empty()`: reuse requires empty queues; platform-injected messages trigger assert.
- worker `forked` is module-global; all decorated functions in child execute directly.
- `pid == 1` rejected by official client; container entrypoint must be Gradio process or init, worker PID > 1.

**Requirements**:

- `ZG-RT-060`: Strict Mode MUST use fork (or equivalent COW process model), not spawn reload model; else startup latency and memory unacceptable.
- `ZG-RT-061`: child MUST close all unneeded listening FDs / inherited handles before `/allow`, avoid port / connection leaks.
- `ZG-RT-062`: `/allow` MUST be called in child, with child PID; parent must not allow on behalf.
- `ZG-RT-063`: Worker MUST run one task at a time; after task stay idle for reuse, or exit per policy.
- `ZG-RT-064`: on worker crash / kill, parent MUST detect and `/release(fail=true)`, no lease left.
- `ZG-RT-065`: worker result channel MUST support large results (image/audio/tensor); above threshold use shared memory / chunking, not unbounded queue.
- `ZG-RT-066`: on Space stop / restart MUST terminate all workers, clean UDS, shared memory, offload files.
- `ZG-RT-067`: Worker MUST NOT be PID 1; container entrypoint must be Gradio process or init, fork child PID > 1.
- `ZG-RT-068`: reusing worker, platform MUST NOT require client to `/allow` again; server bills reuse grant per 5.3/8.4.
- `ZG-RT-069`: old worker dropped due to `idle=false`, platform MUST terminate and clean within `worker_reap_ttl`; no old worker holding GPU.
- `ZG-RT-070`: worker `torch.unpatch()` before `torch.init()`; wrong order leaves CUDA simulation residue or real CUDA init fails.
- `ZG-RT-071`: worker `torch.move()` before user function; no lazy-loading packed tensors inside user function.
- `ZG-RT-072`: worker SRV-FD close list based on `server_ports`; platform must not expose sidecar / control-plane FDs to child.

### 7.7 Multi-GPU and Concurrency

- `nvidiaIndex` logical index, `nvidiaUUID` physical/MIG UUID; 1:1 mapping.
- One Space can hold multiple different GPUs' workers; same GPU one active task at a time (unless product explicitly supports sharing).
- HF `large`/`xlarge` quota multiplier 1/2; scheduling weight, not defining NVIDIA MIG profile or hardware share.
- Per Space default max concurrent GPU tasks suggested 1; if multi-GPU, explicitly configure `max_concurrency`, not exceeding actual leasable MIG UUID count.
- `idle=true` only reuses worker for same `nvidiaIndex`; different GPUs can't share worker.
- idle resident worker still occupies bound MIG UUID; Scheduler must exclude from available inventory else oversell.

**Requirements**:

- `ZG-RT-080`: scheduler / Node Agent MUST atomically reserve unique MIG UUID; no two leases on same instance.
- `ZG-RT-081`: `xlarge` vs `large` quota weight MUST keep `xlarge=2`, `large=1`; actual node capacity in leasable MIG UUID/profile list.
- `ZG-RT-082`: per-Space concurrent tasks exceeding `max_concurrency` MUST enter `concurrency` queue, not direct 503.
- `ZG-RT-083`: no cross-Space sharing worker / process / VRAM; clean after GPU release.
- `ZG-RT-084`: idle resident worker MUST retain MIG UUID; not grant same instance to other Space before eviction completes.
- `ZG-RT-085`: `nvidiaIndex` → `nvidiaUUID` mapping MUST be stable during lease; not change after allow.

### 7.8 Runtime Errors and Degradation

| Scenario | Behavior | Official / platform basis |
|---|---|---|
| `spaces` imported after CUDA init | startup fails, `BAD_FORK_EXCEPTION_MESSAGE` | E1 |
| `torch.pack()` fails | Space `RUNTIME_ERROR`, not accepting work | E1 / platform |
| `/startup-report` 404 over retry | startup fails, `RuntimeError("...NotFound")` | E1 |
| `/startup-report` non-200/404 | startup fails, `RuntimeError("...Unknown")` | E1 |
| `/schedule` 503 | client `ZeroGPUClientError("No GPU was available")` | E1 |
| `/schedule` 429 | quota error; no auto-retry loop | E1 |
| `/allow` 403/404/409 | client assert fails; parent release(fail=true), task error | E1 |
| `/release` 409 | client `RuntimeError`, even if task succeeded | E1 |
| Worker OOM | task fails, release(fail=true), GPU cleanup; no effect on other Spaces | platform |
| client disconnect | cancel queuing; best-effort abort if running; release | E1 / platform |
| node lost | lease TTL reclaim; task failed; quota billed to confirmed time | platform |
| Gradio unsupported | startup fails, supported version range | platform |
| pydantic validation fails | client exception; server ensure enum / type correct | E1 |
| offload disk full | `torch.pack()` fails, Space `RUNTIME_ERROR` | E1 / platform |
| cgroup file format mismatch | client `IndexError` (`self_cgroup_device_path`) | E1 |
| GPU model detection fails | fall back H200 config, duration_factor=1.0; Strict treats as config error | E1 |

**Requirements**:

- `ZG-RT-090`: any runtime error MUST record `space_id`, `revision`, `trace_id`, `stage`, but not user input / output / token.
- `ZG-RT-091`: Space `RUNTIME_ERROR` MUST stop accepting new leases; existing workers cleaned.
- `ZG-RT-092`: platform MUST self-check `spaces` / Gradio / PyTorch / pydantic versions, print to logs at startup.
- `ZG-RT-093`: if `get_config()` falls back H200 but node is RTX Pro 6000, platform MUST warn and not claim Strict compatible (unless explicitly allow legacy profile).

### 7.9 Official Runtime Quirks (Chapter Summary)

| # | Quirk | Impact | Platform mitigation |
|---|---|---|---|
| 1 | `ZEROGPU_CUDA_*` dead config | can't change emulated VRAM / device name via env | `configs.json` + `/proc` detection |
| 2 | `large`/`xlarge` emulated memory full card | can't change `total_memory` by size | real isolation after unpatch |
| 3 | `xlarge_threshold` only affects duration factor | big model not full card unless size explicit; duration not ×1.5 | record quirk; default large, hint explicit `size="xlarge"` |
| 4 | `duration.seconds` wrap | weird negative / cross-day | don't correct, integer |
| 5 | `round()` banker's rounding | `.5` boundary | test coverage |
| 6 | `decorated_cache` ignores later params | repeated decoration ineffective | docs / tests |
| 7 | reuse worker not allow | billing must start at grant | reuse grant |
| 8 | `idle=false` drops old worker | possible leak | Node Agent reclaim |
| 9 | `torch.pack()` O_DIRECT | tmpfs fails | FS requirement |
| 10 | Gradio 7 no auto patch | startup-report missing | native integration / explicit startup |
| 11 | `verify=False` | can't rely on client TLS | loopback / UDS |
| 12 | `release` 409 throws | idempotent must be 200 | return 200 |
| 13 | `taskId` is function id | not for idempotency | grant_id |
| 14 | SSE per-chunk parsing | merge / split both break | chunk discipline + duplicate succeeded |
| 15 | `sse_parse` asserts multi-line data | no multi-line JSON | single-line data |

---

## 8. Scheduling and Quota Specification

### 8.1 Queue Model

Two-level queue:

1. **Space concurrency queue**: when Space already has `max_concurrency` active GPU tasks, new tasks enter `concurrency` queue.
2. **Node / global queue**: Space has concurrency capacity but no free MIG UUID matching hardware profile, enters `node` queue.

Requirements:

- `ZG-SCH-001`: `X-Queuing-Reason` MUST accurately reflect reason; `concurrency` before `node`.
- `ZG-SCH-002`: queue MUST count per Space; one Space's long queue must not block other Space's available capacity.
- `ZG-SCH-003`: queue timeout default 60s; on timeout release reservation, `failed`.
- `ZG-SCH-004`: after SSE disconnect MUST remove from queue; no continued quota reservation.
- `ZG-SCH-005`: idle resident worker's occupied MIG UUID MUST be excluded from available capacity; idle ≠ available.
- `ZG-SCH-006`: queue ordering MUST be deterministic; same input same order, replayable / auditable.

### 8.2 Strict Mode Priority (HF-compatible)

Official docs give user-visible rules, not complete algorithm (E2):

- unauthenticated: Low; Free: Medium; PRO/Team/Enterprise: Highest.
- remaining quota affects priority.
- shorter declared duration, higher queue priority.
- `xlarge` usually higher queuing chance, longer wait.
- node-level queue + Space concurrency queue.

Strict Mode uses **lexicographic order**, avoiding weighted sum where a dimension cancels:

```text
1. eligibility: Space RUNNING, quota sufficient, request valid
2. tier_priority: enterprise/team/pro = 3, free = 2, anonymous = 1
3. quota_bucket: remaining quota ratio bucketed (high → low)
4. duration_bucket: durationSeconds bucketed (short → long)
5. xlarge_penalty: xlarge queued later under same conditions (+1 bucket)
6. adapt_score: ADAPT/Gittins tie-breaker (high → low)
7. enqueue_time: FIFO
```

**Note**: this is ZeroTGPU implementation design (E3), not HF public algorithm. Official only promises "tier / remaining quota / short duration / xlarge affect priority"; this spec uses lexicographic to ensure those dimensions aren't cancelled by ADAPT score.

Requirements:

- `ZG-SCH-010`: Strict Mode MUST satisfy tier / quota / duration first, then ADAPT; not let ADAPT put Low anonymous before PRO.
- `ZG-SCH-011`: same tier, same quota bucket, shorter declared task MUST NOT be considered later than longer (unless aging / fairness exception).
- `ZG-SCH-012`: `xlarge` MUST yield to `large` under capacity pressure (or at least configurable penalty), avoid full-card long holding half-card capacity.
- `ZG-SCH-013`: user with low remaining-quota ratio SHOULD queue later; quota exhausted without overquota MUST NOT enter GPU queue (direct 429).
- `ZG-SCH-014`: Strict Mode VFT only fairness tie-breaker / soft constraint within same tier / same duration bucket; not violate HF tier priority.
- `ZG-SCH-015`: all ordering decisions MUST record explainable fields (tier, quota bucket, duration bucket, score, wait), auditable / reproducible.
- `ZG-SCH-016`: `scheduling.profile=adapt-research` may retain ADAPT primary ordering, but not claim HF-compatible.
- `ZG-SCH-017`: official "remaining quota affects priority" MUST bucket by `remaining/base` ratio, not absolute seconds; else enterprise always over Free.
- `ZG-SCH-018`: `duration_bucket` MUST use client `durationSeconds` (with duration_factor), not actual run time; else ordering fluctuates with execution.

### 8.3 Quota Tiers

| Principal | Base quota | Queue priority | Overquota |
|---|---:|---|---|
| anonymous | 120s / 24h | Low | not allowed (Space-level shared pool) |
| free | 300s / 24h | Medium | not allowed (official Free has no credits) |
| pro | 2400s / 24h | Highest | credits allowed, $1/10min |
| team | 2400s / 24h | Highest | credits allowed |
| enterprise | 3600s / 24h | Highest | credits allowed |

**Anonymous shared pool (E1/E2)**:

- Official client no-token error "Space app has reached its GPU limit".
- Official docs "Unauthenticated requests use a shared pool with stricter limits".
- Strict Mode anonymous quota MUST account by `space_id`; cannot do "per IP 2 minutes", else same Space shared-pool semantics broken.
- IP rate limiting as outer anti-abuse (e.g. per-IP request count / min), but must not change shared-pool quota ledger.

Requirements:

- `ZG-QTA-010`: quota window MUST start at **first GPU use**, reset after 24h; not natural day 00:00.
- `ZG-QTA-011`: `reset_at` null when unused; after first charge set `anchor_at` and `reset_at=anchor+24h`.
- `ZG-QTA-012`: `xlarge` quota cost MUST be 2× `large`.
- `ZG-QTA-013`: quota reservation MUST be atomic at `/schedule`; on reservation failure return 429, no GPU-then-charge.
- `ZG-QTA-014`: final charge by actual GPU-held time (see 8.4); unused reservation MUST be refunded.
- `ZG-QTA-015`: `fail=true` still billed by actual time; failure refund must be explicit product policy, not default change.
- `ZG-QTA-016`: PRO/Team/Enterprise overquota bounded by pending credits cap; over cap 429 + `pending-overquota-exceeded`.
- `ZG-QTA-017`: anonymous quota by Space shared pool; IP limiting only outer anti-abuse.
- `ZG-QTA-018`: quota ledger MUST persist, idempotent, auditable; restart no lost charged records.
- `ZG-QTA-019`: quota query API (L3) MUST return `base/current/resetsAt/overquotaUsed`, matching `huggingface_hub.ZeroGpuQuota` fields.
- `ZG-QTA-020`: hosting limits (Free 2 / PRO 10 / Org 50) SHOULD validate at Space create / migrate; clear error if unmet.
- `ZG-QTA-021`: runs limit optional product feature; if enabled, MUST express `wait == 0` + `X-Approve-Result: runs-exceeded`, official client shows "runs limit". If disabled, never `wait == 0` for insufficient quota.
- `ZG-QTA-022`: Team/Enterprise quota and queue priority MUST match PRO (official 40/60 min, Highest); `X-Authenticated` still `pro`.
- `ZG-QTA-023`: overquota credits deducted after base quota exhausted; not pre-use.
- `ZG-QTA-024`: quota ledger MUST have unique constraint `scope_id + anchor_at`; no double-charge in same window.

### 8.4 Billing and Timeout

#### 8.4.1 Terminology

- `requested_secs`: client `durationSeconds`, includes `duration_factor`, **max run time / reservation time**.
- `reserved_quota_secs`: `requested_secs × quota_multiplier`, conservative reservation at `/schedule`.
- `actual_gpu_secs`: actual wall-clock seconds holding GPU.
- `charged_quota_secs`: final seconds counted against quota.

#### 8.4.2 Final Formula (v1.1 correction)

```text
reserved_quota_secs = requested_secs × quota_multiplier
charged_quota_secs  = ceil(actual_gpu_secs) × quota_multiplier
```

Where:

- `quota_multiplier`: `large=1`, `xlarge=2`.
- `actual_gpu_secs`:
  - normal path: wall-clock seconds `allow` success → `release` (or abort);
  - reuse path: `/schedule` grant → `release` wall-clock seconds (no `/allow`);
  - never used: 0.
- `duration_factor` **not in final formula**; only affects client `requested_secs`.
- rounding: round up to second; `ceil(0)=0`.
- min billing: 0s (unused / not executed); allow/reuse then immediate release may charge 1s per product policy, default 0s (closer to "actual use").
- unused `reserved_quota_secs - charged_quota_secs` MUST be refunded.

#### 8.4.3 Examples

| Scenario | Client sent | Actual held | Billed | Note |
|---|---:|---:|---:|---|
| `large` 60s request | 90 | 70s | 70 | duration_factor only affects request cap |
| `large` 60s request | 90 | 90s | 90 | full |
| `large` 60s request | 90 | 0s | 0 | not executed / unused |
| `xlarge` 60s request | 60 | 45s | 90 | official example: 45s effective → 90s quota |
| `xlarge` 60s request | 60 | 60s | 120 | 2× |
| `large` actual 45s | 68 | 45s | 45 | reserved 68, refund 23 |
| reuse worker, grant→release 30s | 90 | 30s | 30 | no allow; 200 release |
| reuse worker, grant→release 0.2s (pickle fail) | 90 | 0.2s | 1 | configurable 0; audit |

**Official cross-check (E2)**: `spaces-zerogpu.md` says "`xlarge` consumes 2× more daily quota than `large` (e.g. a 45s effective task duration consumes 90s of quota)". Consistent with `ceil(actual)×2`; inconsistent with v1.0 `actual×duration_factor×multiplier`.

#### 8.4.4 Timeouts

- soft timeout: at `requested_secs` official client sends `duration_warning`; server records `overrun`, not kill immediately.
- hard timeout: `hard_limit = requested_secs + max(30s, 0.25 × requested_secs)`; after, Scheduler / Node Agent MAY abort, `release(fail=true)`, bill to abort time.
- queue timeout: 60s; not billed.
- `allow` TTL: 60s; not billed; on timeout release reservation.
- `resident` TTL: 120s (configurable); not billed; on timeout evict.
- node lost: bill to last confirmed heartbeat; remaining not billed (or product policy, audit).

#### 8.4.5 Requirements

- `ZG-QTA-030`: final billing MUST use `ceil(actual_gpu_secs) × quota_multiplier`; not multiply `duration_factor`.
- `ZG-QTA-031`: `duration_factor` MUST only be client request / reservation cap; server not re-multiply.
- `ZG-QTA-032`: reuse authorization MUST bill from `granted_at`; not miss / 204 due to missing `/allow`.
- `ZG-QTA-033`: `/release` 204 only for `allow_required=true` never-allowed non-reuse lease; reuse authorization (`allow_required=false`) always 200, bill `granted_at → released_at`.
- `ZG-QTA-034`: all billing events MUST audit: `lease_id`, `grant_id`, `principal`, `space`, `start`, `end`, `actual_secs`, `multiplier`, `charged_secs`, `reason`.
- `ZG-QTA-035`: reservation / settlement MUST idempotent replay; repeated settlement same `grant_id` no double charge.
- `ZG-QTA-036`: if actual held exceeds `requested_secs`, MUST bill actual (not just request); after hard timeout bill to abort.
- `ZG-QTA-037`: if `actual_gpu_secs` undeterminable (node lost), MUST use last confirmed heartbeat, mark `estimated=true` in audit.
- `ZG-QTA-038`: daily quota reconciliation MUST check `reserved + used + overquota` vs ledger; alert on diff.
- `ZG-QTA-039`: `fail=true` no auto refund; refund explicit config, documented L3 / docs.
- `ZG-QTA-040`: `xlarge` `reserved_quota_secs` MUST be `requested_secs × 2`; matches client error `requested *= 2`.

### 8.5 Fairness and Starvation Prevention

- HF "shortest duration first" may starve long tasks; ZeroTGPU can age without breaking tier priority.
- Aging: same tier, same quota bucket, waiting past `aging_threshold` (Strict default 30s, < `max_wait`), promote one duration bucket; at most every 15s; record `aging_promoted`.
- VFT: Strict only soft constraint within same tier; not let Free override PRO.
- per-Space concurrency cap prevents one Space hogging cluster.
- reserved capacity: reserve proportion half-slices for High tier (optional), avoid Low tier long occupy.

Requirements:

- `ZG-SCH-020`: Aging MUST be cancellable; Strict default on but same-tier only.
- `ZG-SCH-021`: no infinite wait: each task MUST have `max_wait` (Strict default 60s, same queue timeout; configurable but not infinite) or explicit quota rejection.
- `ZG-SCH-022`: scheduler MUST emit `queue_wait_seconds` histogram (by tier / size / reason).
- `ZG-SCH-023`: Aging MUST NOT change `X-Queuing-Reason`; only same-tier ordering.
- `ZG-SCH-024`: resident worker eviction priority SHOULD be below active tasks; not interrupt running task for eviction (unless node drain / oversell protection).

---

## 9. Hardware and Node Specification

### 9.1 Canonical GPU Profile

| Field | `large` | `xlarge` | Evidence |
|---|---|---|---|
| hardware | half NVIDIA RTX Pro 6000 Blackwell | full NVIDIA RTX Pro 6000 Blackwell | E2 |
| logical allocated VRAM | half-card level (vendor 48GB; actual bytes per MIG/profile) | full-card level (vendor 96GB) | E2 |
| emulation `total_memory` | `101973950464` bytes (full card) | `101973950464` bytes (full card) | E1 |
| `duration_factor` | 1.5 | 1.0 (not multiplied) | E1 |
| `quota_multiplier` | 1 | 2 | E2 |
| half-slices | 1 | 2 | E3 |
| `xlarge_threshold` | `45097156608` bytes | same left | E1 |
| emulated compute capability | `(12, 0)` | `(12, 0)` | E1 |
| emulated SM count | 188 | 188 | E1 |
| official `Model:` string | `NVIDIA RTX PRO 6000 Blackwell Server Edition` | same left | E1 |

Notes:

- `half-slice(s)` elsewhere means logical weight for HF quota / scheduling compat; not that device can compose arbitrary profile into half / full card, nor replace real MIG UUID / profile list.
- `duration_factor=1.5` from RTX Pro 6000 config in `spaces/zero/configs.json`: client multiplies non-xlarge request duration by 1.5 before sending scheduler. Used to compensate half-card perf, not quota multiplier.
- `xlarge` not multiplied `duration_factor`, but quota multiplier 2.
- `xlarge_threshold` only used by `zerogpu_startup()` to set `default_gpu_size`, affecting `get_duration_seconds()`; doesn't put `gpuSize=xlarge` in request. Strict Mode must treat request as default `large`, not reserve xlarge.
- RTX PRO 6000 actual MIG profile must query target driver / device; ZeroTGPU must not assume H200 `3g.71gb` / `7g.141gb`, nor map old profile names to RTX PRO 6000 48/96GB capacity.
- GPU Operator presets MIG layout via declarative node config; Node Agent read-only enumerates MIG UUID / profile and reports. During scheduling Node Agent must not reset GPU or modify MIG mode.
- Actual MIG profile combinations per 96GB GPU depend on device capability. If 48GB and 96GB profiles can't coexist, queue / capacity must reflect truth, no phantom both. Changing profile combo is GPU-level maintenance: first fence physical GPU, stop new leases, drain all instances, then GPU Operator completes and rediscover UUID.
- Emulation reports full-card memory for `large` and `xlarge`; real `large` 48GB limit via MIG / device isolation after `torch.unpatch()`. Don't change emulation `total_memory` to 48GB.

Requirements:

- `ZG-HW-001`: Strict Mode `large` MUST bind NVIDIA-enumerated RTX PRO 6000 Blackwell Server Edition instance with 48GB MIG profile; `xlarge` MUST exclusive 96GB MIG profile. No matching profile MUST fail closed; no H200 141GB, CUDA memory simulation, MPS, or scheduling quota as VRAM isolation.
- `ZG-HW-002`: `large` `duration_factor` MUST be 1.5 (RTX Pro 6000), `xlarge` 1.0; client / server not re-multiply.
- `ZG-HW-003`: node MUST report capacity by real MIG UUID / profile list; Scheduler atomically reserves available instance. `large/xlarge` counts only derived view of list.
- `ZG-HW-004`: MIG UUID stable, bindable; `nvidiaIndex` ↔ UUID mapping queryable.
- `ZG-HW-005`: H200 legacy profile MAY support, but separate `hardware_family=h200-legacy`, mark "not Strict compatible" in UI / docs.
- `ZG-HW-006`: node MUST periodically report GPU temperature, power, utilization, VRAM, MIG free; abnormal node auto drain.
- `ZG-HW-007`: after GPU release MUST clean tenant processes, CUDA context, offload files; single-lease release must not reset full card or modify MIG config.
- `ZG-HW-008`: Strict Mode MUST make container `/proc/driver/nvidia/gpus/*/information` `Model:` exact match `configs.json`; else `get_config()` falls back H200, `duration_factor` 1.0.
- `ZG-HW-009`: `xlarge_threshold` MUST use `45097156608` from `configs.json`; not hardcode other.
- `ZG-HW-010`: emulation `total_memory` MUST be `101973950464`; real `large` device VRAM may be less.
- `ZG-HW-011`: `duration_factor` MUST read from `configs.json`, not hardcoded 1.5 in Scheduler; H200 node gets 1.0.
- `ZG-HW-012`: if node is RTX Pro 6000 but `Model:` mismatch, platform MUST treat config error, reject Strict scheduling; no silent H200 fallback.
- `ZG-HW-013`: Strict GPU inventory MUST validate physical GPU model and driver-reported MIG profile capacity; only exact 48GB / 96GB profiles, no H200 or other VRAM profiles mapped to RTX Strict `large/xlarge`.
- `ZG-HW-014`: GPU task container MUST bind single device via NVIDIA CDI `--device` matching discovered MIG UUID; missing / stale CDI spec, bind failure, user override GPU visibility vars MUST fail closed.

### 9.2 Node Capacity Model

```text
inventory = discovered MIG instances keyed by their driver-assigned UUID
free(profile_class) = discovered instances(profile_class)
                    - active leases
                    - resident workers                         # idle resident still occupies its UUID
large_capacity = count(free(profile_class >= 48GB and < 96GB))
xlarge_capacity = count(free(profile_class >= 96GB))
```

Forbidden:

- treat `large_free` / `xlarge_free` as independent capacity truth; must derive from real profile / UUID inventory.
- infer physical GPU profile combos as composable half-slices; real MIG inventory is capacity truth.
- two `large` leases bound same MIG UUID.
- treat idle resident worker GPU as "available" to grant other Space.

Requirements:

- `ZG-HW-020`: Scheduler MUST reserve specific MIG UUID or unique slot lease via transaction / CAS; on failure re-select node.
- `ZG-HW-021`: Node Agent MUST re-verify GPU UUID still belongs to lease before allow; prevent UUID change after node restart.
- `ZG-HW-022`: on node drain MUST stop new leases, existing per policy complete or migrate (v1 complete / abort only).
- `ZG-HW-023`: resident worker eviction MUST stop / terminate worker before releasing MIG UUID; not release capacity then kill process.
- `ZG-HW-024`: after node restart MUST re-enumerate GPU / MIG UUID, invalidate old leases; no reuse old UUID mapping.
- `ZG-HW-025`: capacity MUST use real MIG UUID / profile list as sole truth; `large/xlarge` only validated-profile scheduling-category view.

### 9.3 GPU Isolation

- Recommended MIG: `large` one ~48GB MIG instance; `xlarge` ~96GB full-card MIG instance or full card.
- If device / driver lacks hardware-isolated 48GB / 96GB profile, Strict Mode doesn't offer that GPU. MPS, CUDA_VISIBLE_DEVICES, device cgroup, soft VRAM quota can't individually provide VRAM isolation; not allowed as MIG equivalent.
- MIG config managed by NVIDIA GPU Operator declarative node config; ZeroTGPU Node Agent only discovers and consumes created instances. Runtime reconfig is per-physical-GPU maintenance, not per-Space scheduling action.
- Task container MUST expose lease-specified MIG instance via single NVIDIA CDI device name (Podman `--device nvidia.com/gpu=<physical-index>:<mig-device-index>`); only setting `NVIDIA_VISIBLE_DEVICES` / `CUDA_VISIBLE_DEVICES` isn't device access control. Host CDI spec must match GPU Operator current MIG inventory.
- idle resident worker:
  - Option A (recommended): SIGSTOP pause worker, retain CUDA context; SIGCONT on next reuse grant.
  - Option B: retain device access but sidecar monitors; kill on no-lease GPU activity.
  - Option C: revoke device access on release; breaks CUDA context, reuse fails, not recommended.
- no cross-Space sharing MIG instance, CUDA context, shared memory, offload files.

Requirements:

- `ZG-HW-030`: container without valid lease / reuse grant MUST NOT be injected lease CDI GPU device; device node present or CUDA env not enough.
- `ZG-HW-031`: before `allow`, lease GPU MUST NOT be available CUDA device; after `allow`, only lease-specified MIG UUID exposed.
- `ZG-HW-032`: after release / abort, MUST clean GPU processes and VRAM context; not delete / modify node-level MIG config; next tenant no residue.
- `ZG-HW-033`: resident worker pause / resume MUST NOT change official client worker reuse semantics; no client re-allow.
- `ZG-HW-034`: GPU cleanup MUST include killing residual tenant processes, cleaning offload / UDS / shared memory and verifying instance ownership; normal release no MIG reset. Full-card / MIG reset only in fenced node, all leases ended maintenance flow.
- `ZG-HW-035`: node MUST support querying current lease, Space, PID by GPU UUID; for audit / troubleshooting.
---
## 10. Hub-Compatible API (L3 Space-runtime Subset)

L3 is not a prerequisite for L2 runtime compatibility; but the complete Plombir + ZeroTGPU
Space platform configuration MUST implement the runtime/hardware/quota/logs subset listed in this chapter.
Public `/api/spaces/...` routes are authenticated and authorized by Plombir, then call
ZeroTGPU private runtime-provider API; ZeroTGPU Device API remains an independent
Space-sidecar to scheduler call surface. This requirement does not extend to full Hub API compatibility.  
This chapter follows `_space_api.py` / `hf_api.py` from `huggingface_hub==2.5.0.dev0` (E1).

### 10.1 Space runtime

```http
GET /api/spaces/{repo_id}/runtime
Authorization: Bearer <hf_token>
```

Response must be parseable by `huggingface_hub._space_api.SpaceRuntime`:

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

Actual `SpaceRuntime.__init__` reading logic (E1):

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

Requirements:

- `ZG-HUB-001`: `stage` MUST be one of 12 `SpaceStage` values; no lowercase / unknown.
- `ZG-HUB-002`: `hardware.current/requested` MUST be parseable by `SpaceHardware`. `huggingface_hub` current ZeroGPU wire value `zero-a10g` (display name ZeroGPU); server MUST return `zero-a10g`, not `zero-gpu` (Python doesn't enforce enum but `zero-gpu` isn't official wire value).
- `ZG-HUB-003`: `gcTimeout` Space sleep time; `-1` no sleep; same HF semantics.
- `ZG-HUB-004`: `storage` MUST be `small|medium|large` or omitted; no other.
- `ZG-HUB-005`: `devMode` default `false`; `hotReloading` optional, if present must contain `status` and `replicaStatuses`.
- `ZG-HUB-006`: `volumes` optional; each volume must contain `type`, `source`, `mountPath`, optional `revision`, `readOnly`, `path`.
- `ZG-HUB-007`: response may have extra fields; `SpaceRuntime.raw` retains; no failure on extra.
- `ZG-HUB-008`: `repo_id` path param must support `namespace/name`; private Space 403/404 same as HF.
- `ZG-HUB-009`: `wait_for_space()` must keep polling on `BUILDING`, `RUNNING_BUILDING`, `APP_STARTING`, `RUNNING_APP_STARTING`, terminate on `RUNNING`/`BUILD_ERROR`/`RUNTIME_ERROR`/`CONFIG_ERROR`/`NO_APP_FILE`/`STOPPED`/`PAUSED`/`DELETING`.

### 10.2 Request / Set Hardware

```http
POST /api/spaces/{repo_id}/hardware
Content-Type: application/json

{"flavor": "zero-a10g", "sleepTimeSeconds": -1}
```

`request_space_hardware()` actual payload (E1):

```python
payload = {"flavor": hardware}
if sleep_time is not None:
    payload["sleepTimeSeconds"] = sleep_time
```

Response: same `SpaceRuntime`.

Requirements:

- `ZG-HUB-010`: MUST validate principal hosting limit (Free 2 / PRO 10 / Org 50) and `zero-a10g` capacity.
- `ZG-HUB-011`: hardware switch MUST trigger Space revision / restart; old leases complete or abort per policy.
- `ZG-HUB-012`: node pool without ZeroGPU MUST return 400/409, no accept-then-silent-CPU-fallback.
- `ZG-HUB-013`: `sleepTimeSeconds=-1` no sleep; other int sleep after N seconds idle; `gcTimeout` echoed.
- `ZG-HUB-014`: `SpaceHardware` enum also has `rtx-pro-6000` etc.; L3 may support those GPU flavors, but ZeroGPU compat only requires `zero-a10g`.

### 10.3 Sleep, Pause, Restart, Dev Mode

| Op | Official client | Endpoint | Payload |
|---|---|---|---|
| set sleep | `set_space_sleep_time()` | `POST /api/spaces/{repo_id}/sleeptime` | `{"seconds": <int>}` |
| pause | `pause_space()` | `POST /api/spaces/{repo_id}/pause` | none |
| restart | `restart_space(factory_reboot=...)` | `POST /api/spaces/{repo_id}/restart` | `?factory=true` (optional) |
| enable Dev Mode | `enable_space_dev_mode()` | `POST /api/spaces/{repo_id}/dev-mode` | `{"enabled": true}` |
| disable Dev Mode | `disable_space_dev_mode()` | `POST /api/spaces/{repo_id}/dev-mode` | `{"enabled": false}` |

Requirements:

- `ZG-HUB-020`: these MUST return `SpaceRuntime` (unless explicitly no response); client does `SpaceRuntime(r.json())`.
- `ZG-HUB-021`: pause MUST stop new leases; restart MUST increment revision and rebuild Space container.
- `ZG-HUB-022`: `factory=true` MUST trigger factory reboot (clear build cache / rebuild); not ignore.
- `ZG-HUB-023`: Dev Mode only affects app restart, shouldn't stop Space container; same official semantics.
- `ZG-HUB-024`: these may be omitted in L2-only deployment; full platform config MUST implement listed Space lifecycle API.

### 10.4 ZeroGPU Quota

```http
GET /api/spaces/zero-gpu/quota
Authorization: Bearer <hf_token>
```

Response:

```json
{
  "base": 2400,
  "current": 1810,
  "resetsAt": "2026-09-30T09:12:03Z",
  "overquotaUsed": 0
}
```

`ZeroGpuQuota.__init__` (E1):

```python
self.base = data["base"]
self.remaining = data["current"]
self.resets_at = parse_datetime(resets_at) if (resets_at := data.get("resetsAt")) is not None else None
self.overquota_used = data.get("overquotaUsed")
```

Requirements:

- `ZG-HUB-030`: fields MUST match `huggingface_hub.ZeroGpuQuota`; `base/current/overquotaUsed` in GPU-seconds.
- `ZG-HUB-031`: unauthenticated MUST 401; token missing billing read scope MUST 403, readable error.
- `ZG-HUB-032`: `resetsAt` null means not used; else RFC 3339 UTC.
- `ZG-HUB-033`: `current` is remaining, not used; `base - current` is used.
- `ZG-HUB-034`: `overquotaUsed` may be null / omitted; not using paid credits.
- `ZG-HUB-035`: this SHOULD support `hf spaces zero-gpu quota` CLI (`huggingface_hub.cli.spaces`).
- `ZG-HUB-036`: anonymous has no principal, MUST 401; must not return Space anonymous shared-pool quota.

### 10.5 Hardware List

```http
GET /api/spaces/hardware
```

Response is `JobHardwareInfo` array:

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

Requirements:

- `ZG-HUB-040`: fields MUST use `name/prettyName/cpu/ram/ephemeralStorage/accelerator/unitCostMicroUSD/unitCostUSD/unitLabel`; `JobHardwareInfo` reads these keys directly.
- `ZG-HUB-041`: `accelerator` may be null; if present must contain `type/model/quantity/vram/manufacturer`.
- `ZG-HUB-042`: `ephemeralStorage` may be omitted (default `N/A`); other fields required.
- `ZG-HUB-043`: ZeroGPU may `unitCostUSD=0` (free tier) or actual price; don't hide paid tier to look free.
- `ZG-HUB-044`: list SHOULD include `cpu-basic`, `zero-a10g`, regular GPU flavors; at least `zero-a10g`.

### 10.6 Space Logs (SSE)

```http
GET /api/spaces/{repo_id}/logs/{run|build}
Authorization: Bearer <hf_token>
```

Official client `_fetch_space_logs_sse()` (E1):

- Endpoint: `{endpoint}/api/spaces/{repo_id}/logs/{log_type}`, `log_type = "build" if build else "run"`.
- Only parses lines starting `data: {`; empty `data:` keep-alive skipped.
- Event JSON at least `data` and `timestamp`; `fetch_space_logs()` returns `event["data"]`.
- `follow=False`: read timeout 5s; only buffered logs before server `Date` + 1s.
- `follow=True`: max 5 retries; backoff 1–10s; dedup by event index / `timestamp`.
- 404 / 403 permanent errors thrown immediately, not retried.
- Early connection end (`DecodingError`) treated as normal end in no-follow mode.

Requirements:

- `ZG-HUB-050`: SSE lines MUST start `data: {`; JSON must contain `data` (string) and `timestamp` (RFC 3339).
- `ZG-HUB-051`: keep-alive MUST use empty `data:`, no comment lines (client only filters `data: {`).
- `ZG-HUB-052`: `follow=false` MUST return current buffer within 5s; not block till task end.
- `ZG-HUB-053`: `follow=true` MUST support reconnect; event `timestamp` monotonic, client dedup.
- `ZG-HUB-054`: logs MUST redact secrets / token / user I/O; `allowToken` not logged.
- `ZG-HUB-055`: `build` and `run` logs separate; build failure `build` available, runtime failure `run` available.
- `ZG-HUB-056`: don't reuse Device API SSE format; L3 logs `data: {"data": "...", "timestamp": "..."}`, different from `/schedule` `event:` format.

### 10.7 `huggingface_hub` Compatibility Acceptance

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

Requirements:

- `ZG-HUB-060`: above calls MUST work without modifying `huggingface_hub` (only endpoint / token).
- `ZG-HUB-061`: `SpaceRuntime` / `ZeroGpuQuota` dataclass parsing not fail on extra fields; response may have extension fields.
- `ZG-HUB-062`: if only Device API, MUST clearly L1/L2 in README, not claim `huggingface_hub` compatible.
- `ZG-HUB-063`: `wait_for_space()` MUST keep polling `APP_STARTING` / `RUNNING_APP_STARTING`, not return early.
- `ZG-HUB-064`: `pause_space()` / `restart_space()` return must parse `SpaceRuntime`; not `{"ok": true}`.

### 10.8 L3 Boundary

- L3 does not require HF Hub model / dataset / social features.
- L3 does not require matching HF production billing; only parseable field / semantic.
- L3 `zero-a10g` is legacy wire name, not real A10G; actual ZeroGPU hardware is RTX Pro 6000 Blackwell. Docs must explain to avoid misunderstanding.
- Logs / events API may be omitted in L2-only deployment; full platform config must support listed logs API for platform acceptance.

---

## 11. Security Specification

### 11.1 Lease and GPU Isolation

- `ZG-SEC-001`: process without valid lease / reuse grant MUST NOT use real GPU as CUDA device; device node access restricted by cgroup / eBPF / runtime; CUDA simulation must not disguise emulated device as one capable of running real kernels.
- `ZG-SEC-002`: before `allow`, lease GPU MUST NOT be available CUDA device; after `allow`, only lease-specified MIG UUID exposed.
- `ZG-SEC-003`: `allowToken` MUST bind `space_id + revision + gpu_uuid + pid + expiry`; no cross-Space / cross-node reuse.
- `ZG-SEC-004`: `allow` MUST verify PID's cgroup, UID, container ID; PID 1 always rejected.
- `ZG-SEC-005`: after release / abort, MUST clean GPU processes, VRAM, MIG config; next tenant no residue.
- `ZG-SEC-006`: idle resident worker MUST be paused or monitored; no CUDA kernel without lease.
- `ZG-SEC-007`: `nvidiaUUID` must really exist on node and belong to lease; re-verify at allow, prevent forged / stale UUID.
- `ZG-SEC-008`: no cross-Space sharing MIG instance, CUDA context, shared memory, offload files, UDS.

### 11.2 Identity and Token

- `ZG-SEC-010`: `X-IP-Token` MUST verify signature and `exp`; if token has `aud` / `iss`, MUST verify; not just base64. On failure not grant authenticated quota; fall back anonymous or edge 401.
- `ZG-SEC-011`: `X-IP-Token` MUST transport over TLS or loopback / UDS; not written to URL / access logs; sidecar redacts.
- `ZG-SEC-012`: `Authorization: Bearer hf_...` MUST verify via Hub whoami / introspection; cache ≤ 5 min; invalidate after revocation.
- `ZG-SEC-013`: anonymous MUST use Space shared pool; may overlay IP-hash rate limiting, not change shared-pool quota. No raw IP stored.
- `ZG-SEC-014`: admin API MUST use separate admin scope; Space runtime token can't call admin API.
- `ZG-SEC-015`: all token / secret MUST support rotation; overlap old token briefly during rotation.
- `ZG-SEC-016`: official client `verify=False`; if Device API not loopback / UDS, sidecar terminates TLS and mTLS to Scheduler; public TLS not sole security boundary.
- `ZG-SEC-017`: `allowToken` in query string, avoid reverse-proxy access logs; sidecar UDS / loopback, redact logs.

### 11.3 Container and Supply Chain

- `ZG-SEC-020`: Space container MUST non-root, read-only root FS, drop capabilities, seccomp / AppArmor, minimal network policy.
- `ZG-SEC-021`: must not expose host Docker / Podman socket, `/dev/nvidiactl` admin, `nvidia-smi` write permission to user code.
- `ZG-SEC-022`: image MUST pin digest; no arbitrary runtime image pull by user code (Strict Mode).
- `ZG-SEC-023`: secrets injected as file / temp env, cleaned after task; logs / events / exceptions redacted.
- `ZG-SEC-024`: network isolation between Spaces; default deny other Space / control plane; Device API sidecar only.
- `ZG-SEC-025`: audit logs MUST record schedule / allow / release / deny / abort, principal, space, lease, GPU, reason; configurable retention.
- `ZG-SEC-026`: `/proc/driver/nvidia/gpus` read-only, no writable control plane; user code can't modify `Model:`.
- `ZG-SEC-027`: `ZEROGPU_OFFLOAD_DIR` per-Space isolated directory; no shared offload path across Spaces.
- `ZG-SEC-028`: worker child inherited FDs closed in `worker_init`; sidecar / control-plane FD not in user process.

### 11.4 Abuse and Quota

- `ZG-SEC-030`: anonymous shared pool must prevent "IP rotation bypass"; IP rate limiting, concurrency limit, Space dimension as outer protection.
- `ZG-SEC-031`: same token concurrent requests bounded by `max_concurrency` and quota reservation; no oversell via concurrency.
- `ZG-SEC-032`: `taskId` can be forged / reused by user code; not a security boundary.
- `ZG-SEC-033`: `cgroupPath` client-reported; not sole credential; verify with sidecar identity + `/proc/<pid>/cgroup`.
- `ZG-SEC-034`: `/queue-size` must not leak other Space queue details; only aggregate number.
- `ZG-SEC-035`: error messages must not leak internal nodes, GPU UUID, other tenants; `trace_id` OK for support.

---

## 12. Observability and SLO

### 12.1 Metrics

Suggested naming `zerotgpu_zerogpu_*`:

| Metric | Type | Labels |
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

### 12.2 Logs and Tracing

- structured JSON logs; fields `ts`, `level`, `service`, `trace_id`, `space_id`, `revision`, `lease_id`, `grant_id`, `principal_hash`, `node_id`, `gpu_uuid`, `event`, `reuse`.
- not logged: raw token, secret, user I/O, full IP, `allowToken`.
- each `/schedule` request generates `trace_id`, through sidecar → scheduler → node → worker events.
- SSE / task events retained ≥24h, queryable by job / lease.
- key events `schedule.received`, `schedule.queued`, `schedule.granted`, `schedule.rejected`, `allow.ok`, `allow.denied`, `release.ok`, `lease.orphan`, `worker.reuse`, `worker.evicted`, `pack.ok`, `pack.fail`, `config.fallback`.
- `durationSeconds`, `gpuSize`, `requested_quota_secs` queryable in logs, debug double-factor.

### 12.3 SLO (suggested)

| Metric | Target |
|---|---|
| `/schedule` immediate-approval p95 | < 100ms (excl. queuing) |
| `/allow` p95 | < 50ms |
| `/release` p95 | < 100ms |
| queue wait (PRO) p95 | < 30s (normal load) |
| lease leak | 0 (orphan=0 in 24h) |
| Device API availability | 99.9% |
| startup-report success | 99.9% |
| quota ledger consistency | 100% (recon no diff) |
| `torch.pack()` failure rate | < 0.1% (excl. O_DIRECT / disk) |
| resident worker eviction p95 | < 5s |
| SSE event loss | 0 (per C9 test) |
| reuse-authorization billing miss | 0 (C11) |

### 12.4 Alerts

Must alert:

- `orphan_leases > 0` for 5 min.
- `billing_mismatch_total > 0`.
- `config_profile_total{fallback="true"} > 0` and node RTX Pro 6000.
- `pack_fail` 3 consecutive.
- `release_total{result="409"} > 0` (client throws).
- `release_total{result="204", reuse="true"} > 0` (reuse billing error).
- `sse_disconnects` abnormally rising.
- `quota_reserved_seconds` not falling (reservation leak).
- `resident_workers{state="idle"}` near capacity (capacity occupied by idle workers).

---

## 13. Acceptance and Conformance Tests

### 13.1 Test Levels

- **Unit**: param validation, state machine, quota rounding, priority ordering, token verification, `duration.seconds` / `round()` boundary.
- **Integration**: Device API + Scheduler + Node Agent + fake GPU; SSE / allow / release full path; pydantic v1 / v2.
- **End-to-end**: real Gradio Space + official `spaces` package + real GPU / MIG; Gradio 4 / 5 / 6 / 7 matrix.
- **Conformance**: replay official client source paths; directly import `spaces.zero.api.sse_parse`.
- **Chaos**: node crash, worker crash, SSE disconnect, lease expiry, TiKV failure, disk full, O_DIRECT unsupported.
- **Security**: PID 1, cgroup forgery, token replay, cross-Space lease, secret leak, resident worker overreach.
- **Performance**: 100+ concurrent Spaces, 24h soak, memory / VRAM leak, queue fairness, worker reuse rate.

### 13.2 Key Acceptance Scenarios (Given/When/Then)

#### C1: Unmodified Gradio Space Real Execution

```gherkin
Given a Gradio Space depending only on official spaces package
And model at module top-level pipe.to("cuda")
When visit page and call @spaces.GPU function
Then function executes on real GPU and returns correct result
And logs show /schedule → /allow → /release
And no EchoModelAdapter or fake result used
And torch.cuda.get_device_name() inside @spaces.GPU is real device name
```

#### C2: Decorator Semantics

```gherkin
Given @spaces.GPU, @spaces.GPU(duration=120), @spaces.GPU(duration=callable, size="xlarge")
When called respectively
Then default duration=60, dynamic duration receives same args/kwargs, xlarge quota 2×
And async function in ZeroGPU mode throws NotImplementedError, non-ZeroGPU returns as-is
And generator streams yield and releases on disconnect
And unpicklable args trigger release(fail=true)
And same function re-decorated returns first wrapper
And @spaces.GPU(45) equals duration=45
And @spaces.GPU("xlarge") equals size="xlarge"
And invalid size doesn't crash at decoration, server returns 400
```

#### C3: SSE Queue

```gherkin
Given node no free half-slice
When client POST /schedule
Then returns 200 text/event-stream
And event: ping every 15s
When still no GPU within 60s
Then event: failed received
And client throws ZeroGPUQueueTimeout
And reserved quota released
```

#### C4: Quota Branches

```gherkin
Given free user used 295s
When request durationSeconds=10
Then returns 429, X-Approve-Result=quota-exceeded
And body.left=5
And body.wait>0
And no lease produced

When request durationSeconds=0
Then returns 429, X-Approve-Result=illegal-duration
And body.wait<0
And client throws ZeroGPUIllegalDuration

When server returns wait=0
Then client throws ZeroGPUQuotaExceeded, message contains "runs limit"

When server returns X-Approve-Result=pending-overquota-exceeded
Then client throws ZeroGPUPendingCreditsExceeded
```

#### C5: allow/release Security

```gherkin
Given a valid allowToken
When call /allow with pid=1
Then returns 403
And lease still ADMITTED
When call /allow with pid not in Space cgroup
Then returns 403
When call /allow with correct pid
Then exactly 200, lease RUNNING
When call /release again
Then 200, billed actual time, repeated release no double charge

When /release returns 204
Then client warns "GPU device not used", returns None
When /release returns 404
Then client warning, returns None
When /release returns 409
Then client throws RuntimeError
```

#### C6: No Capacity Oversell

```gherkin
Given node only 2 half-slices
When schedule 2 xlarge concurrently
Then approve only 1, other queued or 503
And no two xlarge bound same GPU

Given a resident worker idle occupies 1 half-slice
When schedule a large
Then approved only if remaining capacity sufficient
And resident half-slice not sold again
```

#### C7: Hub Compatibility (L3)

```gherkin
Given huggingface_hub points to ZeroTGPU endpoint
When call get_space_runtime / request_space_hardware / set_space_sleep_time / pause_space / restart_space / get_zero_gpu_quota / list_spaces_hardware / fetch_space_logs
Then returned objects parseable by official dataclass
And field values match ZeroTGPU internal state
And fetch_space_logs handles data: {"data": "...", "timestamp": "..."}
```

#### C8: Startup and startup-report

```gherkin
Given SPACES_ZERO_GPU=true and SPACES_ZERO_DEVICE_API_URL points to sidecar
When Gradio app starts
Then spaces imported before any CUDA init
And torch.pack() completes before startup-report
And startup-report success before serving

When startup-report 3 consecutive 404
Then client throws RuntimeError("Error while initializing ZeroGPU: NotFound")
And Space enters RUNTIME_ERROR

When startup-report returns 500
Then client immediately throws RuntimeError("...Unknown")
And no retry
```

#### C9: SSE Framing and Official Parser

```gherkin
Given server sends event: ping\n\n
Then spaces.zero.api.sse_parse(chunk) returns QueueEvent(event="ping")

Given server sends event: succeeded\ndata: {...}\n\n
Then sse_parse returns ScheduleResponse

Given server puts ping and succeeded in same chunk
Then sse_parse returns only ping, succeeded silently dropped
And this is known official parser defect; server must mitigate with "one event per chunk + duplicate succeeded"

Given server splits succeeded into two chunks
Then sse_parse AssertionError on first chunk
And client can't recover; must forbid
```

#### C10: RemoteProtocolError Retry

```gherkin
Given client SSE connection cut while queuing
When client catches RemoteProtocolError
Then re-POST /schedule with same taskId
And second request has no explicit gpuSize (official bug; falls back default_gpu_size(), usually None, server large)
And if first request already granted, server reclaims after allow_ttl
And first xlarge grant not reused
```

#### C11: Worker Reuse Billing

```gherkin
Given first @spaces.GPU call completes
And worker still alive, parent already released first token
When second call same function
Then /schedule returns idle=true
And client reuses worker, no /allow
And parent /release with second token
Then server returns 200 (not 204)
And bills grant→release
And client doesn't print "GPU device not used"
And quota ledger charges once
```

#### C12: pydantic v1/v2

```gherkin
Given pydantic 1.x and 2.x environments
When parse ScheduleResponse, QuotaInfos (wait int/float/ISO 8601), ScheduleMetadata
Then both versions succeed
And integer left succeeds
And wait=-1.5 parses negative timedelta
And invalid X-Authenticated throws ValidationError in both
```

#### C13: L3 Logs / Hardware / Quota

```gherkin
Given huggingface_hub 2.5.0.dev0
When call list_spaces_hardware()
Then at least one name="zero-a10g", fields complete

When call fetch_space_logs(follow=False)
Then buffered logs within 5s, line content is data field
And empty data: keep-alive skipped

When call get_zero_gpu_quota()
Then base/current/resetsAt/overquotaUsed parseable
And 401 throws HfHubHTTPError, not 404 Space
```

#### C14: Config Detection and duration_factor

```gherkin
Given node RTX Pro 6000, container /proc/driver/nvidia/gpus/*/information Model correct
When spaces.zero.config.get_config() called
Then returns model="NVIDIA RTX PRO 6000 Blackwell Server Edition"
And duration_factor=1.5
And xlarge_threshold=45097156608

Given torch.pack() total_size exceeds xlarge_threshold and app not explicit size="xlarge"
When official client constructs /schedule request
Then durationSeconds not multiplied by duration_factor
And request has no gpuSize
And server reserves large (not reserve xlarge independently)

Given /proc/driver/nvidia/gpus unreadable
When get_config() called
Then falls back H200: duration_factor=1.0, xlarge_threshold=null
And Strict Mode warns / rejects
```

#### C15: O_DIRECT and Offload

```gherkin
Given ZEROGPU_OFFLOAD_DIR on O_DIRECT-capable ext4/xfs
When pack big model at startup
Then torch.pack() succeeds, offload file generated
And torch.move() restores in worker

Given ZEROGPU_OFFLOAD_DIR on tmpfs
When torch.pack() tries O_DIRECT
Then EINVAL, Space RUNTIME_ERROR
And no silent fallback to buffered I/O
```

#### C16: Gradio Version Matrix

```gherkin
Given Gradio 4 / 5 / 6
When import spaces
Then spaces.zero.gradio.patch() called
And startup-report in lifespan startup

Given Gradio 7+
When import spaces
Then gradio.patch() not called
And must use native integration or explicit spaces.startup()
And else startup-report doesn't happen, test must fail
```

#### C17: Token Fallback

```gherkin
Given X-IP-Token expired JWT
When /schedule
Then server doesn't grant authenticated quota
And falls back anonymous shared pool, omit X-Authenticated
And client warning "Falling back to IP-based quotas"

Given token signature invalid but not expired
When /schedule
Then don't trust payload; anonymous or 401
```

#### C18: Anonymous Shared Pool

```gherkin
Given anonymous user A in same Space used 120s
When anonymous user B from another IP calls same Space
Then B also rejected (shared pool exhausted)
And can't bypass by changing IP

Given anonymous user in another Space
Then has own 120s shared pool
```

### 13.3 Conformance Matrix

| Official client path | Must test | Source |
|---|---|---|
| `api_client()` `verify=False` / timeout 60 | C10 / C17 | `client.py:48-54` |
| `startup_report()` 200 / 404 / 500 | C8 | `client.py:57-66` |
| `get_duration_seconds()` `.seconds` / factor / round | C2 / C14 | `client.py:93-102` |
| `schedule()` params / headers | C1 / C3 / C4 | `client.py:105-160`, `api.py:94-142` |
| `sse_parse()` ping / failed / succeeded | C9 | `api.py:61-82` |
| `QuotaInfos` branch order | C4 / C12 | `client.py:125-190` |
| `RemoteProtocolError` retry | C10 | `client.py:196-201` |
| `allow()` PID 1 / 200 | C5 | `client.py:264-268` |
| `release()` 204 / 404 / 409 | C5 | `client.py:274-305` |
| `get_queue_size()` bare number | C3 | `api.py:180-184` |
| `@spaces.GPU` effect-free / cache / async / legacy | C2 | `decorator.py:71-127` |
| fork worker / allow / reuse | C1 / C11 | `wrappers.py:58-235` |
| generator / stop_event / timeout | C2 | `wrappers.py:282-442` |
| `torch.patch/unpatch/pack/move/init` | C1 / C15 | `torch/patching.py:299-470` |
| `static.py` emulation constants | C14 | `torch/static.py:14-40` |
| `configs.json` detection / fallback | C14 | `zero/config.py:22-49`, `configs.json` |
| Gradio patch / 7+ | C16 | `zero/__init__.py:22-31`, `zero/gradio.py:126-174` |
| `middleware` lifespan startup | C8 | `middleware.py:31-55` |
| `SpaceRuntime` fields | C7 | `_space_api.py:201-250` |
| `ZeroGpuQuota` fields | C7 / C13 | `_space_api.py:406-432` |
| `fetch_space_logs` SSE | C13 | `hf_api.py:8724-8806` |
| `list_spaces_hardware` | C13 | `hf_api.py:8265-8310` |

### 13.4 Level Exit Criteria

| Level | Exit criteria |
|---|---|
| **L1** | C3/C4/C5/C8/C9/C10/C12 pass; official client unmodified; no orphan / double charge; SSE framing test pass |
| **L2** | L1 + C1/C2/C11/C14/C15/C16/C17/C18 pass; real Gradio Space e2e; worker reuse billing correct; config detection correct; O_DIRECT success |
| **L3** | L2 + C7/C13 pass; `huggingface_hub` unmodified call success; logs / hardware / quota fields complete |

### 13.5 Compatibility Certification Report

Every release MUST generate `conformance-report.json`, at least:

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

Requirements:

- `ZG-TEST-001`: builds without `conformance-report.json` must not claim L1/L2/L3.
- `ZG-TEST-002`: versions in report must match actual run versions; not hand-written.
- `ZG-TEST-003`: any `known_limitations` must sync to README / release notes.
- `ZG-TEST-004`: C9/C11/C14 "easy false-pass" scenarios must have raw chunk / ledger / detection log evidence.
---
## 14. Current Implementation Gap Analysis

> Code gap baseline: 2026-12-02. placement epoch fencing, device grant lifecycle (`/schedule`, SSE queuing, `/allow`, `/release`, `/revoke`), quota reservation / settlement ledger, SHA-256 token digest, PID/cgroup verification, CDI + cgroup v2/eBPF device access, and gRPC mTLS are implemented; workspace unit tests pass, but official-client conformance and Linux / GPU hardware acceptance have not been run.
>
> Conclusion: ZeroTGPU remains **L0 (syntactic similarity)**. The gap to L2 is not the Device API endpoints themselves, but **official `spaces` runtime, real user-function execution, cross-store transactions / crash recovery, and hardware acceptance**.

### 14.1 Capability Assessment Summary

| Capability | Current status | L2 requirement | Verdict |
|---|---|---|---|
| `@spaces.GPU` syntax | self-built `python-sdk/zerotgpu` provides same-named decorator | use official `spaces` package | ❌ L0 only |
| Device API | `/startup-report`, `/schedule` (SSE queue tickets), `/allow`, `/release`, `/queue-size`, signed identity binding implemented | official `spaces` client replay, chunk discipline, C9/C10/C14 conformance tests | ❌ no conformance, can't claim L1 |
| Lease | grant lifecycle, SHA-256 token digest, Space / revision / PID / GPU binding, allow / release / revoke, audit query implemented | reuse-lease billing, TTL reclaim, cross-store transaction / crash recovery | ⚠️ |
| Space runtime | Gateway + Scheduler placement starts / stops long-lived Node Agent container, with readiness report | Ingress, revision rollout, official `spaces` in-process fork worker | ❌ |
| CUDA simulation | none | `torch.patch/pack/move/init` | ❌ |
| User function execution | current Worker requires explicit adapter; doesn't execute original Space function | execute original function on real GPU | ❌ |
| Quota ledger | 24h window, reservation / settlement, overquota, persistence implemented | HF five-tier semantics, anonymous Space shared pool | ⚠️ |
| Anonymous tier | anonymous uses global `hf-device-anonymous` scope; `UserTier` still no `Anonymous` | Space shared pool 120s / 24h | ❌ |
| MIG capacity | heartbeat reports real MIG slots; Scheduler reserves grant by UUID, compensates quota failure | cross-key atomic transaction, stale-heartbeat / concurrent-dispatch acceptance | ⚠️ |
| Official client replay | none | Conformance Harness | ❌ |
| L3 Hub API | none | runtime / hardware / quota / logs | ❌ (required for full platform target) |

### 14.2 Protocol-Layer Gaps

| Current | Evidence | Gap | Priority |
|---|---|---|---|
| `GET /queue-size`, signed startup-report, `/schedule` (SSE tickets), `/allow`, `/release`, `/revoke` implemented | `crates/api-gateway/src/routes/mod.rs`, `device_identity.rs`, `space_store.rs`, `crates/global-scheduler/src/{lib.rs,service.rs,state.rs}` | official-client replay / chunk discipline, Space-side fork-worker trigger, C9/C10/C14 acceptance incomplete; can't claim L1 | P0 |
| `PredictPayload` only `user_id/space_id/tier/gpu_size/duration_hint_secs/image_ref/env_vars/secrets` | same file `:80-92` | no `cgroupPath`, `taskId`, `enableQueue`, `tokenVersion`, `token`; no `allowToken` | P0 |
| `/predict` doesn't accept `function_name/args/kwargs` | gateway struct vs `python-sdk/zerotgpu/client.py` mismatch | user-function args can't reach execution | P0 |
| `/schedule` has SSE queue tickets (ping / failed / succeeded) | `crates/api-gateway/src/routes/mod.rs`, `crates/global-scheduler/src/state.rs` | not yet verified by official `sse_parse()` per chunk; duplicate `succeeded` mitigation and client-disconnect orphan reclaim need conformance tests | P0 |
| local JWT + static enterprise-token still for `/predict`; Device API uses signed placement identity + SHA-256 token scope | `crates/api-gateway/src/auth.rs`, `device_identity.rs`, `routes/mod.rs` | official `X-IP-Token` semantics, token fallback, five-tier mapping unverified | P0 |
| `x-approve-result`, `x-queuing-reason`, `x-authenticated` returned per official enum | `crates/api-gateway/src/routes/mod.rs` | conformance must verify all branches and invalid-value handling | P0 |
| new device grant RPCs carry principal / quota scope / cgroup / task id / grant id | `crates/proto-definitions/proto/scheduler.proto` | legacy `SubmitTaskRequest` still lacks these; two protocol surfaces not unified | P0 |
| `duration_hint * 1.5` uniform timeout | `crates/global-scheduler/src/lib.rs:650`, `:681` | size / profile not distinguished; xlarge wrongly multiplied by 1.5 | P1 |

### 14.3 Runtime-Layer Gaps

| Current | Evidence | Gap | Priority |
|---|---|---|---|
| Scheduler allocates epoch-bound Space placement via persistent StateStore CAS, get / claim / transition gRPC; Gateway routes via placement to Node Agent, Start / Stop carry epoch; signed `/startup-report` advances Scheduler + Space Store readiness | `crates/global-scheduler/src/state.rs`, `service.rs`, `crates/proto-definitions/proto/scheduler.proto`, `crates/api-gateway/src/routes/mod.rs`, `device_identity.rs`, `space_store.rs`, `crates/node-agent/src/service.rs` | Space Store and Scheduler are two stores, no cross-store transaction / full migration; gRPC mTLS + cert allowlist configured but workload-identity binding / rotation not accepted; no app-port probe / Ingress / traffic switching / revision rollout / rollback; startup-report not wired to official Space fork worker | P0 (architecture) |
| node-agent keeps per-task Podman + UDS worker path, plus `StartSpace` / `StopSpace` detached-container named by Space / revision; container can inject ZeroGPU Device API URL; orphan reaper only cleans `job-id` task containers | `crates/node-agent/src/service.rs`, `container_runtime.rs`, `reaper.rs`, `crates/proto-definitions/proto/scheduler.proto` | long-lived container no port publish / Ingress / app-listen probe / official `spaces` fork worker integration / PID-cgroup GPU authorization | P0 (architecture) |
| no implicit Echo default; if `ZEROTGPU_MODEL_ADAPTER` unset Worker fails explicitly, but execution path still only calls adapter | `worker-runtime/python_worker.py::_load_model_adapter`, `_execute_inference` | avoids fake-success; still doesn't execute Space user function | P0 |
| self-built `class spaces`, default `duration=30`, validate size at decoration, async `to_thread` | `python-sdk/zerotgpu/decorator.py:18`, `:30-38`, `:90-93` | doesn't match official semantics; must not enter L2 production | P0 |
| no CUDA simulation, `torch.pack/move/init`, bad-fork check | — | root-level `.to("cuda")` fails directly | P0 |
| no `/proc/driver/nvidia/gpus` detection | — | `get_config()` falls back H200, `duration_factor` → 1.0 | P1 |
| no O_DIRECT offload volume | — | `torch.pack()` `EINVAL` on tmpfs / partial overlay | P1 |
| checkpoint is JSON placeholder, not tensor serialization | `crates/node-agent/src/checkpoint.rs:273`, `:303` | can't claim "resume from checkpoint" | P2 (doc fix) |
| AoT is local cache / placeholder | `crates/node-agent/*` | differs from AOTInductor; not a compat selling point | P2 (doc fix) |

### 14.4 Scheduling and Quota Gaps

| Current | Evidence | Gap | Priority |
|---|---|---|---|
| `UserTier` only `Free/Pro/Enterprise`; weights 1.0 / 1.5 / 3.0 | `crates/gittins-engine/src/lib.rs:41-45` | missing Anonymous, Team; levels don't map HF Low / Medium / Highest | P0 |
| Scheduler device grant requires Space placement ready, CAS-reserves GPU by UUID, compensates quota-reservation failure; token stored only as SHA-256 digest; grant / allow / release / revoke exposed via gRPC + HTTP | `crates/global-scheduler/src/lib.rs`, `service.rs`, `state.rs`, `crates/api-gateway/src/routes/mod.rs` | cross-key compensation still has crash window; Strict Mode priority, HF five-tier entitlements / anonymous pool, resident-worker reuse billing not implemented | P0 |
| `GpuSize::quota_multiplier()` is 1 / 2 | `gittins-engine` | not device isolation or global atomic reservation; no scheduler-persisted UUID lease | P0 |
| ADAPT primary ordering, VFT soft constraint | `crates/global-scheduler/src/lib.rs`, `gittins-engine/src/vft.rs` | Strict Mode needs tier → quota → duration first, ADAPT tie-breaker | P0 |
| soft queue dispatches one per round | `global-scheduler` | insufficient throughput; queue buildup | P1 |
| `dispatch_hard` deletes expired tasks directly | `global-scheduler` | no `failed` status / audit; can't reconcile quota | P1 |
| no resident worker concept | — | reuse path can't bill; capacity occupied by idle workers | P0 |

ZeroGPU Space startup report requires `ZEROTGPU_DEVICE_API_BASE_URL` and ≥32-byte `ZEROTGPU_DEVICE_API_SIGNING_SECRET`; all Gateway replicas must use same signing key. Production Device API URL must be HTTPS (dev/test only loopback HTTP). This only enables signed readiness report, not service-to-service mTLS, official Device API scheduling, or app Ingress completion.

### 14.5 Hardware and Node Gaps

| Current | Evidence | Gap | Priority |
|---|---|---|---|
| historical H200 MIG 3g.71gb / 7g.141gb mentioned | `docs/ARCHITECTURE_v4_FINAL.md`; SDK config see `python-sdk/README.md` | H200 only historical; go by driver inventory + this spec's RTX Strict profile | P2 (doc) |
| NodeHeartbeat carries Unix `heartbeat_at_secs`; old / zero timestamp stale fail-closed; Space grant only picks GPU UUID from ready placement's node | `crates/node-agent/src/heartbeat.rs`, `scheduler.proto`, `crates/global-scheduler/src/state.rs`, `crates/global-scheduler/src/lib.rs` | device lease + grant / quota cross-key compensation writes; no crash reconciliation + hardware acceptance | P0 |
| `large_free` / `xlarge_free` capacity | `crates/node-agent/src/heartbeat.rs`, `scheduler.proto` | derived from node's free real MIG slots; task scheduling still uses heartbeat snapshot, Space grant path rejects stale by timestamp but needs concurrency + fault-injection acceptance | P0 |
| Node Agent inventory | `crates/runtime-bridge/src/nvml.rs`, `crates/node-agent/src/worker_pool.rs` | added multi-GPU UUID / profile / model read-only discovery, RTX PRO exact-profile allowlist, CDI single-instance binding; not verified on target GPU / CDI node | P0 (hardware acceptance) |
| MIG profile config | GPU Operator / node deployment config | Node Agent no longer creates / resets instances; deployment relies on admin preset Operator MIG config + refresh CDI spec after layout change | P0 (deployment prerequisite) |
| GPU cleanup / lease revoke | `crates/node-agent/src/{container_runtime.rs,device_access.rs,service.rs}` | CDI single-instance injection, grant / release / revoke, PID-cgroup-UID fencing implemented; cross-tenant cleanup + crash recovery still need hardware fault-injection acceptance | P0 |
| no `/proc/driver/nvidia/gpus` read-only mount | — | config detection fails | P1 |
| no `xlarge_threshold` handling | — | default request still large; record client quirk, don't reserve 2× independently | P1 |

### 14.6 Security and Multi-Tenancy Gaps

| Current | Gap | Priority |
|---|---|---|
| grant stores only SHA-256 token digest; allow verifies PID / cgroup / UID + Space ownership | cross-tenant handle reclaim, post-crash residual context still need fault injection | P0 |
| `release` / `revoke` revoke grant + reclaim device access | resident-worker reuse lease + TTL not implemented | P0 |
| Podman network `none` + env secrets + CDI single-instance injection | no systematic verification capabilities / seccomp / read-only root FS | P1 |
| `allowToken` persisted as digest, plaintext only via local response | verify no plaintext token in access logs | P0 |
| Space audit + grant lifecycle events queryable | billing reconciliation + cross-store-transaction audit incomplete | P0 |
| no cross-Space GPU cleanup verification | VRAM / shared-memory / offload residue | P1 |

### 14.7 Observability and Test Gaps

| Current | Gap | Priority |
|---|---|---|
| Prometheus metrics, task event history / SSE | missing lease, quota, queue-reason, orphan, resident, pack, config-fallback metrics | P1 |
| no Conformance Harness | can't prove official client works | P0 |
| no pydantic v1 / v2, Gradio 4–7, PyTorch 2.8–2.13 matrix | upgrade may break | P1 |
| no real GPU / MIG E2E | only proves "interface shape" | P0 (L2 exit) |
| no billing reconciliation | double-charge / miss undetectable | P0 |

### 14.8 Architecture Conflict List (must resolve explicitly)

| # | Conflict | Current assumption | HF requirement | Conclusion |
|---|---|---|---|---|
| A1 | execution unit | one Podman container per task | one Space container with `fork` worker | must add Space Runtime; keep old model for `/predict` |
| A2 | user code | worker calls fixed adapter | worker executes arbitrary user function | change to function dispatch + pickle protocol |
| A3 | Space | metadata record | long-running process + revision + readiness | add lifecycle management |
| A4 | capacity | `large_free` / `xlarge_free` independent | half-slice atomic accounting | change to single capacity pool |
| A5 | ordering | ADAPT primary | tier / quota / duration first | Strict Mode demotes ADAPT |
| A6 | identity | local JWT / static token | `X-IP-Token` + anonymous shared pool | add principal parsing + fallback |
| A7 | release | task end destroys | worker reuse + reuse grant | add resident lifecycle |

### 14.9 Gap Priority and Blocking Relationships

```text
P0 (can't claim L1/L2 without)
  ├─ Space Runtime (A1/A3)
  ├─ Device API + Lease (A6)
  ├─ Quota Ledger (A4 ledger part)
  ├─ Official-client Conformance Harness
  └─ Real GPU user-function execution (A2)

P1 (can run but not trustworthy / operable)
  ├─ half-slice atomic capacity + resident accounting
  ├─ SSE chunk discipline + duplicate succeeded
  ├─ config detection + duration_factor per profile
  ├─ O_DIRECT offload
  ├─ audit / metrics / reconciliation
  └─ Gradio 4–7 / pydantic 1–2 matrix

P2 (L3 or enhancement)
  ├─ Hub runtime / hardware / quota / logs
  ├─ aging / fairness
  ├─ multi-GPU concurrency
  └─ checkpoint / AoT (currently placeholder, fix docs first)
```

**Cannot-claim list (current)**:

- must not claim "HF ZeroGPU compatible", "ZeroGPU runtime compatible", "can run HF ZeroGPU Space directly".
- must not claim "supports root-level `.to("cuda")`", "supports worker reuse", "supports anonymous quota".
- must not describe `crates/node-agent` checkpoint / AoT placeholder as official AoT / checkpoint resume.
- can say: "self-hosted GPU scheduling platform prototype inspired by HF ZeroGPU (L0)".

---

## 15. Migration Roadmap

> Principle: **prove protocol first, then runtime, then platform**.  
> No phase may modify official `spaces` to "pass tests"; if patch truly needed, upstream issue / PR + vendor diff, disclosed in release notes (`ZG-COMP-002`).

### Phase 0: Spec Freeze and Test Foundation (1–2 weeks)

**Deliverables**

- Review and freeze this spec v1.2; L2 is runtime-compat gate, full platform config must reach L3 Space-runtime API subset.
- New config `scheduling.profile = hf-zerogpu | adapt-research`, default `adapt-research`, no impact on existing behavior.
- New `compat.hf_zerogpu.enabled=false` feature flag; `/predict` unchanged.
- Set up `tests/compat/`:
  - official `spaces==0.52.0.dev5` source dependency (read-only, no vendored modification);
  - fake Device API (injectable 200 / 429 / SSE / disconnect);
  - `ChunkWriter` (exact SSE chunk boundary control);
  - official `sse_parse()` direct import test;
  - pydantic 1.x / 2.x dual env.
- Fix docs: hardware (RTX Pro 6000), TiKV / InMemory, ADAPT naming, stale `docs/AGENTS.md`; clearly mark current L0.

**Exit criteria**

- CI can run protocol replay without GPU (C3/C4/C5/C8/C9/C10/C12).
- docs no longer claim "already compatible / supports ZeroGPU" unimplemented.
- `conformance-report.json` generatable, `level` = `"L0"`.

**Risks**

- If this phase changes runtime first, protocol vs runtime defects mixed, can't isolate.

### Phase 1: Device API + Lease + Quota Ledger (3–4 weeks)

**Deliverables**

- `/startup-report`, `/schedule`, `/allow`, `/release`, `/queue-size`.
- Lease Store: `allowToken`, `grant_id`, state machine, TTL, orphan reclaim.
- Quota Ledger: 24h window, reservation / settlement, anonymous Space shared pool, overquota cap.
- `X-IP-Token` parse / verify / fallback; `X-Authenticated` / `X-Queuing-Reason` / `X-Approve-Result` enums.
- SSE: one event per chunk, ping, 60s queue timeout, disconnect cancel, duplicate `succeeded` mitigation.
- scheduler minimal half-slice atomic reservation (single node first).
- audit events + core metrics.

**Exit criteria**

- C3/C4/C5/C8/C9/C10/C12 all pass; official client unmodified.
- no double charge, no orphan lease (24h soak).
- `release` 200 / 204 / 404 / 409 match 6.5 exactly.
- `durationSeconds` not re-multiplied `duration_factor`.

**Risks**

- `taskId` misused as idempotency key; must use `grant_id`.
- SSE merge: proxy / compression breaks chunk; CI must negative-test with `ChunkWriter`.

### Phase 2: Space Runtime + Real Function Execution (4–6 weeks)

**Deliverables**

- Space container / Pod lifecycle: create, start, readiness, revision, stop, cleanup.
- official `spaces` package + Gradio 4–6 patch; Gradio 7 native integration or explicit `spaces.startup()`.
- startup order: `import spaces` → CUDA sim → model root `.to("cuda")` → `torch.pack()` → `/startup-report`.
- `torch.pack/move/init`, O_DIRECT offload volume, bad-fork check, config detection.
- fork worker: `/allow(pid)`, `torch.unpatch/init/move`, execute user function, pickle result, `/release`.
- worker reuse: `idle=true`, no repeated `/allow`, reuse-grant billing, resident eviction.
- generators, exceptions, unpicklable args, `decorated_cache`, async rejection.
- at least 5 sample Spaces: diffusers text-to-image, transformers text-gen, embedding, audio, generator streaming.

**Exit criteria**

- C1/C2/C11/C14/C15/C16/C17/C18 all pass.
- official `spaces` unmodified; `import spaces` resolves official package.
- real GPU output matches CPU reference (within tolerance).
- worker reuse doesn't print "GPU device not used", ledger charges once.
- `torch.pack()` succeeds on ext4 / xfs, explicitly fails on tmpfs.

**Risks**

- Gradio version differences large; pin matrix, separate 7+.
- O_DIRECT on overlayfs depends kernel / underlying FS; node self-check before deploy.
- big-model pack time / disk may exceed Space startup budget; need warmup + capacity planning.

### Phase 3: Hardware / Capacity / Strict Scheduling (3–5 weeks)

**Deliverables**

- RTX PRO 6000 Blackwell nodes; enumerate + verify 48GB / 96GB MIG profile from target driver; `large` / `xlarge` mapping from real profile, not hardcoded H200 names.
- GPU Operator declarative MIG config, node fencing / drain + rediscover; ZeroTGPU runtime read-only instance list, no unfenced `nvidia-smi` MIG reconfig.
- MIG UUID atomic lease; resident worker counts capacity; eviction order (stop process, then release capacity).
- Strict Mode lexicographic: tier → quota bucket → duration bucket → xlarge penalty → ADAPT → FIFO.
- aging (same tier only), queue timeout, hard-timeout abort, node drain, GPU cleanup / reset.
- node self-check: `/proc/driver/nvidia/gpus`, O_DIRECT, NVML, MIG profile list, driver / CUDA version + UUID uniqueness.

**Exit criteria**

- C6 passes; 24h soak no oversell, no orphan, no cross-tenant residue.
- node failure / restart invalidates old leases, UUID mapping rebuilt.
- Strict Mode PRO not overridden by anonymous / Free; short-first reproducible.
- resident idle not billed but occupies capacity; capacity correctly reclaimed after eviction.

**Risks**

- without hardware-isolated 48GB / 96GB MIG profile, node not in HF Strict pool; no "soft limit".
- `xlarge` long hold lowers `large` throughput; need capacity ratio + queue policy.

### Phase 4: Hub Space-runtime Compatible API (2–4 weeks, full platform required)

**Deliverables**

- `GET /api/spaces/{repo_id}/runtime`
- `POST /api/spaces/{repo_id}/hardware`
- `POST /api/spaces/{repo_id}/sleeptime`
- `POST /api/spaces/{repo_id}/pause`
- `POST /api/spaces/{repo_id}/restart`
- `POST /api/spaces/{repo_id}/dev-mode`
- `GET /api/spaces/zero-gpu/quota`
- `GET /api/spaces/hardware`
- `GET /api/spaces/{repo_id}/logs/{run|build}` (SSE)

**Exit criteria**

- C7/C13 pass; `huggingface_hub==2.5.0.dev0` unmodified call success.
- `SpaceRuntime`, `ZeroGpuQuota`, `JobHardwareInfo` fields complete; extra fields don't fail.
- logs `data: {"data": "...", "timestamp": "..."}` parseable by `fetch_space_logs()`.

**Risks**

- L3 easily mistaken as "full Hub"; README must limit to "Space runtime / hardware / quota / logs subset".

### Phase 5: Production Hardening (ongoing)

- security audit / pen test: PID 1, cgroup forgery, token replay, cross-Space lease, device escape.
- chaos: node crash, worker crash, SSE disconnect, TiKV failure, disk full, O_DIRECT failure.
- performance: 100+ Spaces, 1000+ concurrent queued, 7-day soak, worker reuse rate, pack throughput.
- quota reconciliation: daily `reserved + used + overquota` vs ledger; alert diff.
- version drift: weekly run Harness on latest `spaces` / `huggingface_hub`; failure opens issue.

### Dependencies and Forbidden Order

```text
Phase 0 ──▶ Phase 1 ──▶ Phase 2 ──▶ Phase 3 ──▶ Phase 4
                │            │
                └─ parallel: quota ledger, audit, metrics
                             └─ parallel: O_DIRECT / node self-check
```

Forbidden:

- L3 before Phase 1 (masks Device API defects).
- claim "can run ZeroGPU Space" before Phase 2.
- replace official `spaces` with self-built package to "run first".
- modify official client / parser to pass E2E.

---

## 16. Open Questions and Product Decisions

> Below still need confirmation with real deployment params; D10/D11 already recommended by platform architecture baseline.  
> "Suggested" is this spec's recommended default, not official HF promise.

| ID | Question | Options | Suggested | Affected chapters | Blocking |
|---|---|---|---|---|---|
| D1 | max single-request duration | 60 / 120 / 300 / by tier | 120s, configurable; over → `illegal-duration` | 6.3.7, 8.4 | yes |
| D2 | implement runs limit | no / per-window count | default off; if on `wait=0` + `runs-exceeded` | 6.3.5, 8.3 | no |
| D3 | resident worker idle TTL | 30 / 120 / 300s | 120s; adaptive by node VRAM / queue pressure | 5.4, 9.3 | yes |
| D4 | Gradio 7+ integration | wait native / explicit `spaces.startup()` / fork patch | native first; else app explicit startup, note in image docs | 7.3, 13.2 C16 | yes |
| D5 | anonymous outer rate limit | none / per-IP rate / per-Space concurrency | per-IP rate + per-Space concurrency; don't change shared-pool quota | 5.5, 8.3, 11.4 | yes |
| D6 | support H200 legacy | no / separate profile | separate `h200-legacy`, not Strict; note docs | 9.1 | no |
| D7 | L3 includes logs | no / yes | yes (L3 value is troubleshooting); else clearly "L3-lite" | 10.6 | no |
| D8 | billing rounding | floor / round / ceil | `ceil(actual_gpu_secs)`; matches docs | 8.4 | yes |
| D9 | failure refund | no / full / by stage | default no; `fail=true` still billed; refund explicit policy | 8.4.5 | yes |
| D10 | Device API deployment | Gateway direct / per-Space sidecar | per-Space sidecar (loopback / UDS); sidecar→Scheduler workload identity / mTLS, see [ADR-0001](../../../docs/decisions/0001-zero-space-runtime-ownership.md) | 2.1, 4.3 D2 | no (architecture baseline) |
| D11 | Space isolation | Podman / K8s | production Kubernetes + GPU Operator / MIG; Podman local dev only, hardware must pass acceptance, see [ADR-0001](../../../docs/decisions/0001-zero-space-runtime-ownership.md) | 14.8 A1 | no (architecture baseline) |
| D12 | per-Space default concurrency | 1 / 2 / by tier | 1; open only if configured | 7.7, 8.1 | yes |
| D13 | keep `xlarge_threshold` semantics | keep / disable | keep official quirk: only affects client duration factor; default `gpuSize` still `large`, no auto full card | 6.1.2, 7.4, 9.1 | yes |
| D14 | Team / Enterprise quota mapping | 40/60 min / uniform | Team=2400s, Enterprise=3600s; `X-Authenticated` `pro` | 8.3 | no |
| D15 | overquota credits pricing | none / $1/10min / custom | default off; if on match official docs + disclose separately | 8.3, 8.4 | no |
| D16 | checkpoint / AoT wording | keep / fix | fix to "experimental / placeholder", not HF-compat feature | 14.3 | yes (doc) |
| D17 | audit / log retention | 7 / 30 / 90 days | 30 days; quota + lease audit 90 days; no PII | 12.2 | no |
| D18 | Docker / Static Space | support / no | not in HF compat; separate spec if extension | 1.2 | no |
| D19 | Hub response accept `zero-gpu` | yes / no | request may accept alias; response only `zero-a10g` | 10.1 | no |
| D20 | SSE duplicate `succeeded` | no / repeat 2s | repeat 2s (same token), mitigate chunk merge | 6.3.4 | no |

**Decision record requirements**

- Each D decision MUST go into `docs/decisions/` (ADR): background, options, decision, affected clauses, rollback.
- On spec vs ADR conflict, ADR wins, but MUST revise spec accordingly; no verbal decisions.

---

## Appendix A: Request / Response Examples

> All example UUIDs / tokens are placeholders.  
> Device API examples assume `Content-Type` set; actual implementation MUST satisfy 6.1.4.  
> SSE examples mark HTTP chunk boundaries with `── chunk ──`; real responses MUST NOT contain that marker.

### A.1 `/startup-report`

```http
POST /startup-report HTTP/1.1
Host: 127.0.0.1:18080

HTTP/1.1 200 OK
Content-Length: 0
```

404 retry path:

```text
1st: 404 → sleep(1)
2nd: 404 → sleep(1)
3rd: 404 → sleep(1) → RuntimeError("Error while initializing ZeroGPU: NotFound")
```

500 path:

```text
1st: 500 → immediate RuntimeError("Error while initializing ZeroGPU: Unknown"), no retry
```

### A.2 `/schedule` Immediate Approval (large / free)

```http
POST /schedule?cgroupPath=%2Fkubepods%2Fpod123&taskId=140234&enableQueue=true&tokenVersion=2&durationSeconds=90&gpuSize=large&token=eyJhbGciOi... HTTP/1.1
Host: 127.0.0.1:18080

HTTP/1.1 200 OK
Content-Type: application/json
X-Authenticated: regular
X-Approve-Result: approved

{"idle":true,"nvidiaIndex":0,"nvidiaUUID":"MIG-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee","allowToken":"zt_lease_7f3c9a2e"}
```

Notes:

- `durationSeconds=90` is client `duration=60` × `duration_factor=1.5`.
- `X-Authenticated: regular` free; pro / team / enterprise `pro`; anonymous omitted.
- `idle=true` GPU currently free; client may reuse resident worker.

### A.3 `/schedule` Queued (SSE)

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

**Hard requirement**: each `── chunk ──` boundary is an independent HTTP chunk; can't merge `ping` + `succeeded`, can't split `succeeded`.

### A.4 `/schedule` Quota Insufficient

```http
HTTP/1.1 429 Too Many Requests
Content-Type: application/json
X-Authenticated: regular
X-Approve-Result: quota-exceeded

{"left":5,"wait":18.5}
```

Client:

```text
ZeroGPUQuotaExceeded: You have requested 90s of GPU time but only 5s left.
Please try again in 18.5 seconds.
```

(exact wording composed by official client; server only ensures `left` / `wait` types correct.)

### A.5 `/schedule` Illegal Duration

```http
HTTP/1.1 429 Too Many Requests
Content-Type: application/json
X-Approve-Result: illegal-duration

{"left":0,"wait":-1.0}
```

Client throws `ZeroGPUIllegalDuration`. Server must use this header when `wait < 0`; else treated as quota insufficient.

### A.6 `/schedule` Runs Limit

```http
HTTP/1.1 429 Too Many Requests
Content-Type: application/json
X-Approve-Result: runs-exceeded

{"left":0,"wait":0}
```

Client throws `ZeroGPUQuotaExceeded`, message contains "runs limit".

### A.7 `/schedule` Pending Overquota Exceeded

```http
HTTP/1.1 429 Too Many Requests
Content-Type: application/json
X-Approve-Result: pending-overquota-exceeded

{"left":0,"wait":0}
```

Client matches header first, throws `ZeroGPUPendingCreditsExceeded`; `wait` doesn't affect branch.

### A.8 `/schedule` Invalid Params

```http
HTTP/1.1 400 Bad Request
Content-Type: application/json

{"error":"invalid_argument","message":"gpuSize must be large or xlarge","trace_id":"..."}
```

Client throws generic `RuntimeError`. Note: `gpuSize=foo` not validated at decoration, must server reject.

### A.9 `/schedule` Proxy Token Expired

```http
HTTP/1.1 401 Unauthorized
Content-Type: application/json

{"error":"proxy_token_expired","message":"Expired ZeroGPU proxy token","trace_id":"..."}
```

Client throws `ZeroGPUClientError("Expired ZeroGPU proxy token")`. If edge allows anonymous fallback, prefer fallback over 401.

### A.10 `/schedule` No GPU Available (non-queue)

```http
HTTP/1.1 503 Service Unavailable
Content-Type: application/json

{"error":"no_gpu_available","message":"No GPU was available","trace_id":"..."}
```

Only for `enableQueue=false` / explicit no-queue; official client always `enableQueue=true`, normally SSE `failed`.

### A.11 `/allow`

```http
POST /allow?allowToken=zt_lease_7f3c9a2e&pid=12345 HTTP/1.1

HTTP/1.1 200 OK
Content-Length: 0
```

Rejected:

```http
HTTP/1.1 403 Forbidden
Content-Type: application/json

{"error":"pid_not_allowed","message":"PID 1 is not allowed","trace_id":"..."}
```

Conflict:

```http
HTTP/1.1 409 Conflict
Content-Type: application/json

{"error":"lease_conflict","message":"allowToken already bound to pid 12346","trace_id":"..."}
```

### A.12 `/release`

Success:

```http
POST /release?allowToken=zt_lease_7f3c9a2e&fail=false HTTP/1.1

HTTP/1.1 200 OK
Content-Length: 0
```

Never used (no allow, no resident):

```http
HTTP/1.1 204 No Content
```

Unknown token:

```http
HTTP/1.1 404 Not Found
```

Conflict (shouldn't happen; client throws):

```http
HTTP/1.1 409 Conflict
Content-Type: application/json

{"error":"lease_conflict","message":"lease already released","trace_id":"..."}
```

**Reuse authorization must return 200**; 204 makes official client print "GPU device not used", may miss quota.

### A.13 `/queue-size`

```http
GET /queue-size HTTP/1.1

HTTP/1.1 200 OK
Content-Type: application/json

3
```

Must not return `{"queue_size":3}`.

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

`current` remaining; `base - current = 590` used.

### A.17 L3 Logs SSE

```http
GET /api/spaces/owner/space/logs/run HTTP/1.1
Accept: text/event-stream

HTTP/1.1 200 OK
Content-Type: text/event-stream

data: {"data":"Starting app...\n","timestamp":"2026-11-11T10:00:00.000Z"}

data: {"data":"GPU task started\n","timestamp":"2026-11-11T10:00:01.000Z"}

data:

```

Notes:

- lines start `data: {` (client filters prefix).
- empty `data:` keep-alive.
- don't use `event:` format; differs from `/schedule` SSE.

### A.18 Official-style Gradio Space

```python
import spaces
import gradio as gr
from diffusers import DiffusionPipeline

pipe = DiffusionPipeline.from_pretrained("black-forest-labs/FLUX.1-schnell")
pipe.to("cuda")  # no real GPU at startup, official CUDA simulation handles it

@spaces.GPU(duration=60, size="large")
def generate(prompt: str):
    return pipe(prompt).images[0]

gr.Interface(fn=generate, inputs="text", outputs="image").launch()
```

This example MUST run unmodified at L2; must not require `@zerotgpu.GPU` or moving model loading into function.

---

## Appendix B: Environment Variables

> Official variables read at `spaces/config.py` import; changing after import invalid (E1).  
> "Strict" indicates requirement under `scheduling.profile=hf-zerogpu`.

| Variable | Source | Default | Purpose | Strict requirement |
|---|---|---|---|---|
| `SPACES_ZERO_GPU` | official | unset | `1/t/true` enable ZeroGPU mode | MUST `true` |
| `SPACES_ZERO_DEVICE_API_URL` | official | unset | Device API base URL; non-empty assert in ZeroGPU mode | MUST point to sidecar |
| `ZEROGPU_V2` | official | `true` | `true` `torch/patching.py`; `false` legacy | SHOULD `true` |
| `ZEROGPU_OFFLOAD_DIR` | official | `~/.zerogpu/tensors` | `torch.pack()` O_DIRECT directory | MUST writable + O_DIRECT-capable |
| `ZEROGPU_MMAP_AUTOPRUNE_PATTERN` | official | Hugging Face cache glob | cleanup mmap after pack | adjust per model cache |
| `ZEROGPU_PROC_SELF_CGROUP_PATH` | official | `/proc/self/cgroup` | cgroup path read | default OK, container readable |
| `ZEROGPU_CUDA_DEVICE_NAME` | official | `NVIDIA H200 MIG 3g.71gb` | only read into `Config`, `spaces.zero` not use | ❌ invalid; don't rely |
| `ZEROGPU_CUDA_TOTAL_MEMORY` | official | `74625056768` | only read into `Config`, not use | ❌ invalid |
| `ZEROGPU_CUDA_RESERVED_MEMORY` | official | `0` | only read into `Config`, not use | ❌ invalid |
| `ZEROGPU_CUDA_CAPABILITY_MAJOR` | official | `9` | only read into `Config`, not use | ❌ invalid |
| `ZEROGPU_CUDA_CAPABILITY_MINOR` | official | `0` | only read into `Config`, not use | ❌ invalid |
| `ZEROGPU_CUDA_MULTI_PROCESSOR_COUNT` | official | `60` | only read into `Config`, not use | ❌ invalid |
| `ZERO_GPU_PATCH_TORCH_DEVICE` | official legacy | unset | only legacy patching uses | don't rely |
| `CUDA_VISIBLE_DEVICES` | official worker | — | `torch.init(nvidia_uuid)` sets to lease UUID | worker sets, not user-overridable |
| `ZEROTGPU_SPACE_ID` | platform | unset | sidecar binds Space identity | MUST inject, not user-writable |
| `ZEROTGPU_SPACE_REVISION` | platform | unset | revision binding | MUST inject |
| `ZEROTGPU_NODE_ID` | platform | unset | node identity | MUST inject |
| `ZEROTGPU_DEVICE_API_TOKEN` | platform | unset | sidecar workload identity | sidecar only |
| `ZEROTGPU_OFFLOAD_QUOTA_BYTES` | platform | from node capacity | offload disk quota | SHOULD set |
| `ZEROTGPU_RESIDENT_TTL_SECONDS` | platform | `120` | resident worker idle TTL | SHOULD configurable |
| `ZEROTGPU_MAX_CONCURRENCY` | platform | `1` | per-Space concurrent GPU tasks | SHOULD configurable |
| `ZEROTGPU_MAX_DURATION_SECONDS` | platform | `120` | single-request hard cap | SHOULD configurable (D1) |

**Security requirements**:

- `ZEROTGPU_*` must not appear in user-visible logs / exceptions.
- `SPACES_ZERO_DEVICE_API_URL` must not point to untrusted public address; Strict Mode must be loopback / UDS or trusted network.
- `allowToken` not passed via env; given to parent via `/schedule` response, parent passes to worker.
- no token / secret written into image layer or Space repo.

---

## Appendix C: Requirement Traceability Matrix

> Rule: every `ZG-*` requirement MUST map to ≥1 test in `conformance/manifest.yaml`; unmapped MUST is release-blocking.  
> See Appendix F Harness design.

### C.1 By Chapter

| ID range | Topic | Level | Main verification |
|---|---|---|---|
| `ZG-COMP-001..006` | compatibility level & claims | L1–L3 | doc audit + `conformance-report.json` |
| `ZG-SPACE-001..005` | Space state machine | L2/L3 | C7/C8 |
| `ZG-LEASE-001..007` | lease | L1 | C5/C10/C11 |
| `ZG-RES-001..005` | resident worker | L2 | C11/C6 |
| `ZG-QTA-001..004` | quota window (model) | L1 | C4 |
| `ZG-API-001..005` | response body / status | L1 | C3/C4/C9 |
| `ZG-API-010..015` | startup-report | L1 | C8 |
| `ZG-API-020..026` | duration / params | L1 | C2/C4/C14 |
| `ZG-API-027..035` | token / disconnect / retry | L1 | C10/C17 |
| `ZG-API-040..055` | schedule summary | L1 | C3/C4/C9 |
| `ZG-API-060..067` | allow | L1 | C5 |
| `ZG-API-070..079` | release | L1 | C5/C11 |
| `ZG-API-080..084` | queue-size | L1 | C3 |
| `ZG-RT-001..008` | runtime env | L2 | C1/C14/C15/C16 |
| `ZG-RT-010..015` | env vars | L2 | C14/C16 |
| `ZG-RT-020..026` | startup order | L2 | C8/C15 |
| `ZG-RT-030..039` | CUDA sim / pack | L2 | C1/C15 |
| `ZG-RT-040..058` | decorator semantics | L2 | C2 |
| `ZG-RT-060..072` | fork / worker | L2 | C1/C11 |
| `ZG-RT-080..085` | multi-GPU / concurrency | L2 | C6 |
| `ZG-RT-090..093` | error / degradation | L2 | C8/C14/C16 |
| `ZG-SCH-001..006` | queue model | L2 | C3/C6 |
| `ZG-SCH-010..018` | strict priority | L2 | C6 |
| `ZG-SCH-020..024` | fairness | L2 | C6 |
| `ZG-QTA-010..024` | quota tiers | L1/L2 | C4/C18 |
| `ZG-QTA-030..040` | billing / timeout | L1/L2 | C4/C11 |
| `ZG-HW-001..012` | GPU profile | L2 | C6/C14 |
| `ZG-HW-020..025` | node capacity | L2 | C6 |
| `ZG-HW-030..035` | GPU isolation | L2 | C5/C6/security |
| `ZG-HUB-001..009` | L3 runtime | L3 | C7 |
| `ZG-HUB-010..014` | L3 hardware | L3 | C7 |
| `ZG-HUB-020..024` | L3 lifecycle | L3 | C7 |
| `ZG-HUB-030..036` | L3 quota | L3 | C7/C13 |
| `ZG-HUB-040..044` | L3 hardware list | L3 | C13 |
| `ZG-HUB-050..056` | L3 logs | L3 | C13 |
| `ZG-HUB-060..064` | hub acceptance | L3 | C7/C13 |
| `ZG-SEC-001..008` | lease / isolation | L1/L2 | C5/security |
| `ZG-SEC-010..017` | identity / token | L1 | C17/security |
| `ZG-SEC-020..028` | container / supply chain | L2 | security |
| `ZG-SEC-030..035` | abuse / quota | L1/L2 | C18/security |
| `ZG-TEST-001..004` | certification report | L1–L3 | release process |

### C.2 P0 Release Gates (MUST)

| Requirement | Why P0 |
|---|---|
| `ZG-COMP-001/002` | prevent L0 posing as L2; no self-built `spaces` |
| `ZG-API-040..054` | all official client call paths |
| `ZG-API-060..079` | lease security + billing |
| `ZG-RT-001/002/020/024` | official package, startup order, pack failure |
| `ZG-RT-060..072` | fork worker + real execution |
| `ZG-QTA-010..018/030..037` | quota / billing correct |
| `ZG-HW-003/020..025/030..034` | no oversell, no residue |
| `ZG-SEC-001..008/010..017` | no lease no GPU, token security |
| `ZG-TEST-001..004` | verifiable release claims |

### C.3 Test Evidence Requirements

- `C1`: real-GPU logs, worker PID, function output, `nvidia-smi` snapshot.
- `C4`: raw 429 body, client exception type, ledger before / after diff.
- `C5`: allow / release status, PID / cgroup record, lease state.
- `C9`: raw HTTP chunk hex / length, `sse_parse()` return.
- `C11`: `granted_at` / `released_at`, ledger deduction, no client warning.
- `C14`: `get_config()` return, `/proc` file content, `duration_factor`.
- `C15`: filesystem type, O_DIRECT return, pack byte count.
- Evidence must be CI-generated and archived; hand-written report invalid.

---

## Appendix D: Official Source Cross-Reference Index

> Snapshot: `spaces==0.52.0.dev5`, `huggingface_hub==2.5.0.dev0`.  
> Line numbers are actual snapshot line numbers; re-verify after upgrade.

| Behavior | Source location | This spec chapter |
|---|---|---|
| `TOKEN_HEADER = 'X-IP-Token'` | `spaces/zero/client.py:30` | 6.1 |
| `DEFAULT_SCHEDULE_DURATION = 60` | `client.py:32` | 7.5 |
| `api_client()`: `timeout=60, verify=False` | `client.py:48` | 6.1.1 |
| `startup_report()` 404 retry / non-200 fail | `client.py:54` | 6.2 |
| `get_duration_seconds()`: `.seconds`, factor, default 60 | `client.py:93-102` | 6.3.2 |
| `schedule()` params + error branches | `client.py:105` | 6.3 |
| `pending-overquota-exceeded` branch | `client.py:140` | 6.3.5 |
| anonymous "Space app has reached its GPU limit" | `client.py:160` | 6.3.5 / 8.3 |
| `RemoteProtocolError` recursive retry (loses `gpu_size`) | `client.py:196-201` | 6.3.9 / C10 |
| `allow()`: PID 1 assert, require 200 | `client.py:268` | 6.4 |
| `release()`: 204 / 404 / 409 branches | `client.py:274` | 6.5 |
| `_get_token_and_payload()` JWT decode fail warning only | `client.py:308-316` | 6.3.8 |
| `ScheduleResponse` / `ScheduleMetadata` / `QuotaInfos` | `spaces/zero/api.py:38/45/51` | 6.3.3 / 6.3.5 |
| `sse_parse()` per-chunk parse + assert | `api.py:61` | 6.3.4 / 6.7 |
| `APIClient.startup_report/schedule/allow/release/get_queue_size` | `api.py:90/94/144/155/166` | 6.2–6.6 |
| `worker_init()`: FD close, allow, unpatch/init/move | `spaces/zero/wrappers.py:105` | 7.6 |
| `task_id = id(task)` | `wrappers.py:167`, `:289` | 6.1.6 |
| `worker_loop()` / `Worker` reuse | `wrappers.py:232` | 7.6 |
| `generator_function_wrapper()` | `wrappers.py:282` | 7.5.5 |
| `GENERATOR_GLOBAL_TIMEOUT = 20*60` | `wrappers.py:47` | 7.5.5 |
| `decorated_cache` | `spaces/zero/decorator.py:23`, `:104-118` | 7.5.3 |
| `torch.patch/unpatch` | `spaces/zero/torch/patching.py:303/328` | 7.4 |
| `torch.pack/init/move/is_in_bad_fork` | `patching.py:392/411/444/450` | 7.4 |
| O_DIRECT write / read | `spaces/zero/torch/packing.py:108/204` | 7.4 |
| `VM_MAX_SIZE` | `packing.py:23` | 7.4 |
| `CUDA_TOTAL_MEMORY` / `CUDA_MEM_GET_INFO` | `spaces/zero/torch/static.py:19-20` | 7.4 / 9.1 |
| `pytorch_base_memory = 309002240` | `static.py:12` | 7.4 |
| `get_config()` reads `/proc/driver/nvidia/gpus/*/information` | `spaces/zero/config.py:26` | 7.2 / 9.1 |
| `configs.json` two profiles | `spaces/zero/configs.json:1-20` | 9.1 |
| `zerogpu_mode_enabled/startup` | `spaces/zero/lifecycle.py:32/36` | 7.3 |
| Gradio `<7` patch condition | `spaces/zero/__init__.py:29-38` | 7.3 |
| ZeroGPU enable condition | `spaces/zero/__init__.py:41-43` | 7.2 |
| lifespan startup → `zerogpu_startup()` | `spaces/zero/middleware.py:49-53` | 7.3 |
| `SpaceStage` / `SpaceHardware` | `huggingface_hub/_space_api.py:22/68` | 5.2 / 10.1 |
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

**Re-verification commands** (at repo root):

```bash
# Confirm version
grep -n '^version' spaces-0.52.0.dev5/pyproject.toml
grep -n '__version__' huggingface_hub/src/huggingface_hub/__init__.py

# Confirm key behaviors
sed -n '90,205p' spaces-0.52.0.dev5/spaces/zero/client.py
sed -n '55,90p' spaces-0.52.0.dev5/spaces/zero/api.py
sed -n '160,260p' spaces-0.52.0.dev5/spaces/zero/wrappers.py
cat spaces-0.52.0.dev5/spaces/zero/configs.json
```

---

## Appendix E: Official Behavior Quirks

> These are not "fix-in-passing" bugs; they are compatible behaviors that MUST be preserved and testable (C-Quirk).  
> Each MUST have a corresponding assertion in the Harness.

### E.1 Network and Protocol

| # | Quirk | Source | Server / platform obligation | Test |
|---|---|---|---|---|
| Q01 | client `verify=False` | `client.py:48` | can't rely on TLS verify; loopback / UDS / mTLS sidecar | security test |
| Q02 | per-request 60s timeout | `client.py:48` | SSE ping < 60s | C9 |
| Q03 | 200/429 missing `Content-Type` → `KeyError` | `api.py:94` | all 200/429 must have header | C3/C4 |
| Q04 | `X-Authenticated` only `regular` / `pro` | `api.py:45` | anonymous omitted; team/enterprise `pro` | C4/C12 |
| Q05 | `X-Approve-Result` only 5 values | `api.py:45` | no `ok` / `free` etc. | C4/C12 |
| Q06 | `QuotaInfos.left` integer | `api.py:51` | no float / string | C4/C12 |
| Q07 | `wait` negative / 0 / positive / ISO 8601 | `api.py:51` | branch via sign, not HTTP status extension | C4 |
| Q08 | 429 branch order fixed | `client.py:140-190` | pending first, then wait<0, then token, then wait | C4 |
| Q09 | no token always "Space app has reached its GPU limit" | `client.py:160` | anonymous shared pool; don't `wait=0` posing runs | C18 |
| Q10 | 401 wording fixed "Expired ZeroGPU proxy token" | `client.py:261` | only use 401 when explicitly rejecting | C17 |
| Q11 | 503 wording fixed "No GPU was available" | `client.py` | only non-queue path | C3 |
| Q12 | client doesn't retry allow / release / queue-size | `api.py` | server idempotent / fast success | C5 |
| Q13 | `RemoteProtocolError` retry loses `gpuSize` | `client.py:196-201` | first grant orphan; second new request | C10 |
| Q14 | `taskId = id(task)` function-level | `wrappers.py:167` | not for idempotency / call ID | C1/C10 |
| Q15 | `sse_parse()` per-chunk parse | `api.py:61` | one event per chunk | C9 |
| Q16 | merged events silently lost | `api.py:61` | duplicate `succeeded` mitigation; no merge | C9 |
| Q17 | split event → `AssertionError` | `api.py:61` | no split; `data:` single line | C9 |
| Q18 | `ping` / `failed` no data | `api.py:61` | don't add data line | C9 |
| Q19 | `queue-size` bare JSON number | `api.py:166` | no object / array | C3 |
| Q20 | `release` 204 → "GPU device not used" | `client.py:274` | reuse authorization must 200 | C11 |
| Q21 | `release` 409 throws `RuntimeError` | `client.py:274` | idempotent release 200; no 409 | C5 |
| Q22 | `allow` exactly 200 | `client.py:268` | 201 / 202 / 204 assert fails | C5 |
| Q23 | client itself rejects PID 1 | `client.py:268` | server must also reject | C5 |

### E.2 Runtime and PyTorch

| # | Quirk | Source | Platform obligation | Test |
|---|---|---|---|---|
| Q24 | `ZEROGPU_CUDA_*` dead config | `spaces/config.py`, `zero/torch/static.py` | `configs.json` + `/proc` detection, not env | C14 |
| Q25 | emulation `total_memory` full card for large / xlarge | `static.py:19` | don't rewrite by size; real isolation after unpatch | C14 |
| Q26 | config detection fails → falls back H200 | `zero/config.py:26` | Strict config error; no silent | C14 |
| Q27 | `duration.seconds` not `total_seconds()` | `client.py:99` | negative / cross-day wrap not corrected | C2 |
| Q28 | `round()` banker's rounding | `client.py` call site | `.5` boundary test | C2 |
| Q29 | `xlarge_threshold` only changes duration factor, not `gpuSize` | `lifecycle.py`, `client.py:121-129` | default still `large`; record quirk; test big model | C14 |
| Q30 | `torch.pack()` O_DIRECT | `packing.py:108/204` | FS must support; tmpfs fails | C15 |
| Q31 | `torch.unpatch()` before `init()` | `wrappers.py:105` | wrong order init fails | C1 |
| Q32 | `torch.move()` before user function | `wrappers.py:105` | no lazy-load | C1 |
| Q33 | `decorated_cache` ignores later params | `decorator.py:104` | repeated-decoration test | C2 |
| Q34 | `enable_queue` ignored + warning | `decorator.py` | queue always enabled | C2 |
| Q35 | `@spaces.GPU(45)` = duration | `decorator.py` | legacy param compat | C2 |
| Q36 | `@spaces.GPU("xlarge")` = size | `decorator.py` | legacy param compat | C2 |
| Q37 | async in ZeroGPU mode `NotImplementedError` | `decorator.py` | non-ZeroGPU as-is | C2 |
| Q38 | non-ZeroGPU mode effect-free | `decorator.py` | no network / GPU request | C2 |
| Q39 | generator global timeout 20 min | `wrappers.py:47` | timeout exception observable | C2 |
| Q40 | args / result picklable | `wrappers.py` | fail release(fail=true) | C2 |
| Q41 | reuse worker no repeated `/allow` | `wrappers.py:105` | reuse grant billed from grant | C11 |
| Q42 | `idle=false` drops old worker | `wrappers.py:232` | Node Agent reclaim, no leak | C11 |
| Q43 | Gradio `<7` auto patch only | `zero/__init__.py:29-38` | 7+ native or explicit startup | C16 |
| Q44 | `startup-report` 404 max 3 calls | `client.py:54` | 404 = "not yet registered", not permanent fail | C8 |
| Q45 | `startup-report` non-200/404 immediate fail | `client.py:54` | 5xx not retryable | C8 |

### E.3 L3 Hub

| # | Quirk | Source | Platform obligation | Test |
|---|---|---|---|---|
| Q46 | `SpaceRuntime.sleep_time` reads `gcTimeout` | `_space_api.py:201` | field name can't change | C7 |
| Q47 | `ZeroGpuQuota.remaining` reads `current` | `_space_api.py:406` | can't return `remaining` | C7 |
| Q48 | `resetsAt` nullable | `_space_api.py:406` | null when unused | C7 |
| Q49 | `hardware.current/requested` nested object | `_space_api.py:201` | can't return string | C7 |
| Q50 | logs only `data: {` | `hf_api.py:8593` | line starts match; empty `data:` keep-alive | C13 |
| Q51 | `follow=False` 5s timeout | `hf_api.py:8743` | not block till task end | C13 |
| Q52 | `follow=True` max 5 retries / 1–10s backoff | `hf_api.py:8593` | timestamp monotonic, dedup-able | C13 |
| Q53 | `zero-a10g` wire name, not real A10G | `_space_api.py:68` | docs explain; response not `zero-gpu` | C7 |

---

## Appendix F: Conformance Harness Design

### F.1 Goals

1. Prove **unmodified official client** completes all call paths.
2. Prove server behavior stable across pydantic, Gradio, PyTorch version matrix.
3. Map each `ZG-*` requirement to executable test + evidence.
4. Detect drift on official version upgrade.

### F.2 Directory Layout (suggested)

```text
conformance/
├── manifest.yaml                 # requirement → test → evidence
├── harness/
│   ├── fake_device_api.py        # programmable Device API (200 / 429 / SSE / disconnect)
│   ├── chunk_writer.py           # exact SSE chunk boundary control
│   ├── record_proxy.py           # record raw request / response / chunk
│   ├── ledger_assert.py          # quota ledger invariants
│   ├── gpu_fixture.py            # real / MIG / fake GPU self-check
│   └── report.py                 # generate conformance-report.json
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

### F.3 Test Techniques

#### F.3.1 Directly Import Official Parser

```python
from spaces.zero.api import sse_parse

def test_ping_chunk():
    ev = sse_parse("event: ping\n\n")
    assert ev.event == "ping"
```

This proves server output verbatim-compatible with official parser, not self-built mock.

#### F.3.2 Drive Official Client over Real HTTP

- start `fake_device_api.py` (uvicorn), set `SPACES_ZERO_DEVICE_API_URL`.
- import official `spaces.zero.client.schedule()`, pass constructed `task_id/duration/gpu_size`.
- only mock request context (`spaces.zero.context`) for `x-ip-token` + disconnect; **do not modify client/api code**.
- assert returned `ScheduleResponse`, exception type, HTTP status.

#### F.3.3 ChunkWriter

```python
class ChunkWriter:
    def __init__(self, transport):
        self.transport = transport
    def event(self, payload: bytes):
        self.transport.write(payload)   # one event per chunk
        self.transport.flush()
    def coalesce(self, *payloads):      # negative test: intentional merge
        self.transport.write(b"".join(payloads))
        self.transport.flush()
    def split(self, payload: bytes, at: int):  # negative test: intentional split
        self.transport.write(payload[:at]); self.transport.flush()
        self.transport.write(payload[at:]); self.transport.flush()
```

Assertions:

- `event()` → official parse success.
- `coalesce(ping, succeeded)` → only `ping` (recorded known defect).
- `split(succeeded)` → `AssertionError`.

#### F.3.4 Ledger Invariants

After each billing scenario check:

```text
reserved_total - charged_total - refunded_total == 0
sum(ledger.charged) == sum(audit.charged)
same grant_id appears once in charged event
reuse grant billing_started_at == granted_at
```

#### F.3.5 Real GPU / MIG

- nightly pipeline on real RTX Pro 6000 node runs C1/C6/C11/C14/C15.
- node self-check:
  - `Model:` in `/proc/driver/nvidia/gpus/*/information`;
  - MIG UUID `nvidia-smi -L`;
  - O_DIRECT read / write test;
  - `torch.cuda.get_device_name()` (real, after unpatch).
- on failure upload `nvidia-smi -q`, dmesg excerpt, pack logs, lease-ledger snapshot.

#### F.3.6 Version Matrix

| Dimension | Value | Frequency |
|---|---|---|
| pydantic | 1.10.x, 2.13.x | every PR |
| Gradio | 4.x, 5.x, 6.x, 7.x | every PR (7 nightly) |
| Python | 3.10.13, 3.12.12 | every PR |
| PyTorch | 2.8.0, 2.13.0 | nightly |
| spaces | `0.52.0.dev5` (pin) + latest | PR + weekly |
| huggingface_hub | `2.5.0.dev0` (pin) + latest | PR + weekly |

#### F.3.7 Anti-Cheating

- assert `spaces.__file__` points to official package, not `python-sdk/zerotgpu`.
- assert official package file hash matches pin (explicitly record diff if upstream patch allowed).
- assert test doesn't monkeypatch `spaces.zero.client` / `api` parse functions.
- assert `/schedule` request emitted by official `httpx` (capture / proxy record).
- assert `conformance-report.json` version from runtime, not env / hand-written.

### F.4 CI Pipeline

```text
stage 1: lint + unit tests (2–5 min)
stage 2: protocol replay + pydantic matrix (5–10 min)
stage 3: fake GPU E2E + SSE chunk negative tests (10–15 min)
stage 4: real GPU / MIG E2E (nightly, 20–40 min)
stage 5: version drift (weekly, latest spaces / hub)
```

Failure handling:

- protocol replay fail → block merge.
- real GPU fail → block release, not block merge (unless runtime change).
- version drift fail → open issue, mark affected `ZG-*`.

### F.5 Report Format

`conformance-report.json` must contain:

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

### F.6 Requirement Coverage Rules

- `manifest.yaml` must list for each MUST: `id`, `scenario`, `test_path`, `evidence`.
- CI generates coverage: unmapped MUST → fail.
- new requirement must add test; no "spec first, test later".
- deleting / downgrading requirement requires ADR, recorded in report.

---

## Appendix G: Unverifiable Boundaries and Claim Wording

> This appendix is an "honesty" constraint: can't treat HF unpublished server implementation as verifiable promise.

### G.1 Unverifiable List

| # | Claim | Why unverifiable | This spec stance |
|---|---|---|---|
| G1 | bit-for-bit match with HF production scheduler | server source / weights / DB unpublished | not promised (C-Service) |
| G2 | HF quota rounding exact match | official only "2× / minute" example, rounding unpublished | not promised; `ceil`, documented |
| G3 | HF queue priority exact match | official only tier / remaining quota / duration / xlarge direction | not promised; lexicographic is design (E3) |
| G4 | HF anonymous shared pool exact match | pool granularity unpublished | Space shared pool; design decision |
| G5 | HF `X-IP-Token` issuance exact match | signing key / claims / edge logic unpublished | only "verifiable / fallback-able" |
| G6 | HF billing / credits exact match | billing system unpublished | only parseable field / semantic (L3) |
| G7 | HF production proxy SSE chunk behavior match | proxy / compression / kernel unpublished | only client parser works |
| G8 | all HF Hub features compatible | only Space subset implemented | L3 limited scope |
| G9 | all Gradio versions compatible | Gradio 7 integration undetermined | pin matrix; 7+ separate |
| G10 | all driver / MIG versions compatible | driver behavior changes per version | node self-check + version matrix |
| G11 | HF production hardware identical | node model / generation / firmware unpublished | only logical profile |
| G12 | perf / latency same as HF | network / cluster / scheduling differ | only self-hosted SLO |
| G13 | `zero-a10g` is real A10G | legacy wire name | docs explain actual hardware |
| G14 | failure refund same as HF | official refund policy unpublished | default no refund; configurable + disclosed |
| G15 | runs limit threshold same as HF | official threshold unpublished | default off; if on custom + disclosed |

### G.2 Allowed Claim Wording

| Level | Allowed wording | Must also state |
|---|---|---|
| L0 | "provides `@spaces.GPU`-similar decorator syntax" | not HF ZeroGPU compatible |
| L1 | "ZeroGPU Device API compatible (based on `spaces==0.52.0.dev5`)" | not runtime / real Space |
| L2 | "HF ZeroGPU-compatible runtime (self-hosted)" | no C-Service; not official HF implementation |
| L3 | "HF ZeroGPU-compatible platform (self-hosted), covering Space runtime / hardware / quota / logs subset" | no model / dataset / social / full billing |

### G.3 Release Statement Template

```text
ZeroTGPU <version> reaches <L1|L2|L3> (based on spaces==0.52.0.dev5, huggingface_hub==2.5.0.dev0).
This implementation is not official HF ZeroGPU, nor bit-for-bit match with HF production scheduler (C-Service).
Compatible scope: <Device API | Space runtime | Hub Space API subset>.
Known limitations: <Gradio 7 integration / SSE chunk merge mitigation / anonymous shared-pool granularity / ...>.
Conformance report: conformance-report.json (sha256: ...).
```

### G.4 Review Gates

- Any public doc / README / marketing containing "100% compatible" / "fully compatible" / "official implementation" MUST:
  1. link to Appendix G.1;
  2. give C-Wire / C-Behavior / C-Quirk evidence;
  3. explicitly exclude C-Service.
- builds without `conformance-report.json` must not use L1/L2/L3 label.
- compatibility level change requires ADR + CHANGELOG entry.

---

## Review Suggestions and Next Steps

1. **Decide D1/D3/D5/D8/D10/D11 first**: they set protocol boundary, billing formula, deployment form, test foundation.
2. **Freeze Phase 0**: convert this spec into `conformance/manifest.yaml` + issue list; unmapped requirements can't enter implementation.
3. **Prioritize Phase 1**: Device API + lease + quota ledger, protocol replay with official client; can claim L1 then.
4. **Only discuss L2 at Phase 2**: Space Runtime, CUDA simulation, fork worker, real execution; don't claim "can run HF Space" early.
5. **L3 last**: Hub API is platform-compat bonus, not L2 prerequisite.
6. **Update this spec each phase**: source snapshot upgrade, newly found quirks, product decision changes, write back + re-run Harness.

---

**End of document**
