# ZeroTGPU Python SDK

Experimental Python SDK for the ZeroTGPU scheduling prototype.

> Prototype only: this SDK is not a drop-in replacement for the official `spaces`
> package. Production Space workloads must use the official package and its
> documented client contract. `large`/`xlarge` are logical request sizes; the
> actual hardware profile must be discovered and validated on the target GPU.

## Features

- 🚀 **@spaces.GPU Decorator**: Prototype interface inspired by the Hugging Face Spaces GPU decorator
- 🎨 **Gradio Integration**: Seamless integration with Gradio applications
- 🔧 **PyTorch Auto-Migration**: Automatic model migration to GPU workers
- 📊 **Real-time Monitoring**: Task status, events, and cluster metrics
- ⚖️ **Fair Scheduling**: ADAPT algorithm ensures fair resource allocation
- 💰 **Quota Management**: Built-in quota tracking and enforcement

## Installation

```bash
pip install zerotgpu
```

With Gradio support:

```bash
pip install zerotgpu[gradio]
```

With PyTorch support:

```bash
pip install zerotgpu[torch]
```

## Quick Start

### Basic Usage

```python
from zerotgpu import spaces

@spaces.GPU(duration=30, size="large")
def generate_text(prompt: str) -> str:
    import torch
    model = load_model().to('cuda')
    return model.generate(prompt)

result = generate_text("Hello, world!")
```

### Gradio Integration

```python
import gradio as gr
from zerotgpu import spaces

@spaces.GPU(duration=30, size="large")
def process(text):
    # Your GPU code here
    return result

gr.Interface(fn=process, inputs="text", outputs="text").launch()
```

### Advanced Usage

```python
from zerotgpu import ZeroTGPUClient

# Create client
client = ZeroTGPUClient(
    gateway_url="http://127.0.0.1:8080",
    token="your-jwt-token"
)

# Submit task
job_id = client.submit_task(
    user_id="user-1",
    space_id="my-space",
    tier="pro",
    gpu_size="large",
    duration_hint=30.0
)

# Check status
status = client.get_task_status(job_id)
print(f"Status: {status['status']}")

# Stream events
for event in client.stream_task_events(job_id):
    print(f"Event: {event['kind']} - {event['message']}")
```

## Configuration

### Environment Variables

- `ZEROTGPU_GATEWAY_URL`: API Gateway URL (default: `http://127.0.0.1:8080`)
- `ZEROTGPU_TOKEN`: JWT authentication token
- `ZEROTGPU_SPACE_ID`: Space identifier (default: `default-space`)
- `ZEROTGPU_USER_ID`: user identity used when the decorator submits a task
- `ZEROTGPU_TIER`: effective tier (`free`, `pro`, `enterprise`)
- `ZEROTGPU_JWT_SECRET`: secret used to sign a token when none is supplied
- `ZEROTGPU_LOCAL_MODE`: Set to `1` for local development (no scheduling)

### GPU Sizes

- `large`: logical GPU request size; strict hardware validation accepts only `NVIDIA RTX PRO 6000 Blackwell Server Edition` with a driver-reported 2g.48gb MIG profile
- `xlarge`: a driver-reported 4g.96gb MIG profile, or an exclusive full GPU when MIG is disabled; other GPU models are rejected

### User Tiers

- `free`: Basic tier with limited quota
- `pro`: Enhanced tier with higher quota and priority
- `enterprise`: Premium tier with highest quota and priority

## Examples

A Gradio integration example is available at
[`examples/gradio_demo.py`](../examples/gradio_demo.py).

## API Reference

### @spaces.GPU Decorator

```python
@spaces.GPU(duration: float = 30.0, size: str = "large")
```

**Parameters:**
- `duration`: Estimated execution time in seconds (used for scheduling optimization)
- `size`: GPU size (`"large"` or `"xlarge"`)

### ZeroTGPUClient

```python
client = ZeroTGPUClient(gateway_url: str, token: Optional[str] = None)
```

**Methods:**
- `submit_task(...)`: Submit a task to the scheduler
- `get_task_status(job_id)` / `query_status(job_id)`: Get task status
- `get_task_events(job_id)`: Get task event history
- `get_task_result(job_id)`: Get the stored task result
- `wait_for_completion(job_id, ...)`: Poll until the task reaches a terminal state
- `stream_task_events(job_id)` / `stream_events(job_id)`: Stream task events (SSE)
- `cancel_task(job_id)`: Reserved; currently raises `NotImplementedError`
- `get_admission_state()`: Get current admission control state
- `upsert_space(...)`, `deploy_space(space_id)`, `get_space_status(space_id)`,
  `get_space_audit(...)`: Space lifecycle helpers
- `get_cluster_status()`: Currently returns the gateway `/status` liveness payload;
  detailed cluster status is available through the scheduler's gRPC
  `GetClusterStatus` RPC

## Development

### Local Development Mode

Set `ZEROTGPU_LOCAL_MODE=1` to run functions locally without scheduling:

```python
import os
os.environ["ZEROTGPU_LOCAL_MODE"] = "1"

@spaces.GPU(duration=30)
def my_function():
    # Runs locally, not scheduled
    pass
```

### Running Tests

```bash
pip install zerotgpu[dev]
pytest tests/
```

## Architecture

ZeroTGPU uses the ADAPT (Adaptive Dual-Axis Priority Tensor) scheduling algorithm, which combines:

- **2D-Gittins Index**: Optimal scheduling for GPU resource × time
- **VFT Fairness**: Virtual Finish Time constraints for bounded waiting
- **Tensor Score**: Multiplicative priority function (Efficiency × Fairness × Urgency)
- **Dynamic α**: Load-aware weight adjustment
- **Soft Preemption**: Three-level checkpoint mechanism (design goal; not wired into the execution path)

## Compatibility

This SDK is **not** a drop-in replacement for the official Hugging Face `spaces`
package. It only mirrors the `@spaces.GPU(duration=..., size=...)` syntax shape
(compatibility level L0); it does not implement the official Device API client,
CUDA emulation, fork-worker execution or tensor offload. Production Space
workloads must import the pinned official `spaces` package and follow
[HF_ZEROGPU_COMPAT_SPEC.md](../docs/HF_ZEROGPU_COMPAT_SPEC.md).

## License

MIT License. See [LICENSE](../LICENSE).

## Contributing

Contributions are welcome! Please see CONTRIBUTING.md for guidelines.

## Support

Open an issue in this repository; no hosted documentation or chat service is
configured.
