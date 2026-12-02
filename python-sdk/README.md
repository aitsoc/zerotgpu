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
- `ZEROTGPU_SPACE_ID`: Space identifier
- `ZEROTGPU_LOCAL_MODE`: Set to `1` for local development (no scheduling)

### GPU Sizes

- `large`: logical GPU request size; strict RTX PRO 6000 support requires a driver-reported 48GB MIG profile
- `xlarge`: logical GPU request size; strict RTX PRO 6000 support requires a driver-reported 96GB MIG profile

### User Tiers

- `free`: Basic tier with limited quota
- `pro`: Enhanced tier with higher quota and priority
- `enterprise`: Premium tier with highest quota and priority

## Examples

See the `examples/` directory for complete examples:

- `gradio_demo.py`: Gradio integration demo
- `pytorch_inference.py`: PyTorch model inference
- `batch_processing.py`: Batch processing example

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
- `get_task_status(job_id)`: Get task status
- `get_task_events(job_id)`: Get task event history
- `stream_task_events(job_id)`: Stream task events (SSE)
- `get_admission_state()`: Get current admission control state
- `get_cluster_status()`: Get cluster status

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
- **Soft Preemption**: Three-level checkpoint mechanism

## Compatibility

ZeroTGPU is designed to be compatible with HuggingFace Spaces:

```python
# HuggingFace Spaces code
from spaces import GPU

@GPU(duration=30)
def my_function():
    pass
```

```python
# ZeroTGPU code (drop-in replacement)
from zerotgpu import spaces

@spaces.GPU(duration=30)
def my_function():
    pass
```

## License

Apache License 2.0

## Contributing

Contributions are welcome! Please see CONTRIBUTING.md for guidelines.

## Support

- Documentation: https://docs.zerotgpu.dev
- Issues: https://github.com/zerotgpu/zerotgpu/issues
- Discord: https://discord.gg/zerotgpu
