"""
PyTorch model adapter for the ZeroTGPU Python worker.
"""

from __future__ import annotations

import importlib
import os
from typing import Any, Dict, List

from model_adapter import BaseModelAdapter

try:
    import torch
except ImportError:  # pragma: no cover - optional dependency
    torch = None


class TorchModelAdapter(BaseModelAdapter):
    """Model adapter that can restore a PyTorch model and execute a forward pass."""

    def __init__(self) -> None:
        self.model = None
        self.model_class_path = os.environ.get("ZEROTGPU_TORCH_MODEL_CLASS", "").strip()
        self.state_dict_path = os.environ.get("ZEROTGPU_TORCH_STATE_DICT_PATH", "").strip()
        self.device = os.environ.get("ZEROTGPU_TORCH_DEVICE", "cpu")

    def restore(self, restore_plan: Dict[str, Any]) -> Dict[str, Any]:
        if torch is None:
            return {
                "restored": False,
                "backend": "torch",
                "reason": "torch_unavailable",
            }
        if not self.model_class_path:
            return {
                "restored": False,
                "backend": "torch",
                "reason": "model_class_not_configured",
            }

        model_class = self._resolve_model_class(self.model_class_path)
        self.model = model_class()
        if self.state_dict_path:
            checkpoint = torch.load(self.state_dict_path, map_location=self.device)
            if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                checkpoint = checkpoint["state_dict"]
            self.model.load_state_dict(checkpoint)
        self.model.to(self.device)
        self.model.eval()

        return {
            "restored": True,
            "backend": "torch",
            "device": self.device,
            "strategy": restore_plan.get("strategy", "fresh_start"),
            "checkpoint_layer_index": restore_plan.get("checkpoint_layer_index"),
            "checkpoint_complete": restore_plan.get("checkpoint_complete"),
        }

    def infer(
        self,
        function_name: str,
        args: List[Any],
        kwargs: Dict[str, Any],
        execution_context: Dict[str, Any],
    ) -> Any:
        if torch is None:
            return {
                "backend": "torch",
                "status": "unavailable",
                "reason": "torch_unavailable",
                "execution_context": execution_context,
            }
        if self.model is None:
            return {
                "backend": "torch",
                "status": "not_restored",
                "execution_context": execution_context,
            }

        input_values = kwargs.get("input_values")
        if input_values is None and args:
            input_values = args[0]
        if input_values is None:
            input_values = [0.0]

        tensor = torch.tensor(input_values, dtype=torch.float32, device=self.device)
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)

        with torch.no_grad():
            output = self.model(tensor)

        return {
            "backend": "torch",
            "function_name": function_name,
            "output": output.detach().cpu().tolist(),
            "execution_context": execution_context,
        }

    def _resolve_model_class(self, class_path: str):
        module_name, _, class_name = class_path.partition(":")
        if not module_name or not class_name:
            raise ValueError(
                "ZEROTGPU_TORCH_MODEL_CLASS must use the format 'module_path:ClassName'"
            )
        module = importlib.import_module(module_name)
        return getattr(module, class_name)


def create_torch_adapter() -> TorchModelAdapter:
    return TorchModelAdapter()
