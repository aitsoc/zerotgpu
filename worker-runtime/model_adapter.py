"""
Model adapter contracts for the ZeroTGPU Python worker.
"""

from __future__ import annotations

from typing import Any, Dict, List


class BaseModelAdapter:
    """Base adapter interface for user-provided inference runtimes."""

    def restore(self, restore_plan: Dict[str, Any]) -> Dict[str, Any]:
        """Restore model state from the execution plan."""
        return {
            "restored": bool(restore_plan),
            "strategy": restore_plan.get("strategy", "fresh_start"),
        }

    def infer(
        self,
        function_name: str,
        args: List[Any],
        kwargs: Dict[str, Any],
        execution_context: Dict[str, Any],
    ) -> Any:
        """Execute inference and return a serializable result."""
        return {
            "function_name": function_name,
            "args": args,
            "kwargs": kwargs,
            "execution_context": execution_context,
        }


class EchoModelAdapter(BaseModelAdapter):
    """Synthetic adapter for explicitly configured tests and local development."""

    def restore(self, restore_plan: Dict[str, Any]) -> Dict[str, Any]:
        context = super().restore(restore_plan)
        context["checkpoint_layer_index"] = restore_plan.get("checkpoint_layer_index")
        context["checkpoint_complete"] = restore_plan.get("checkpoint_complete")
        return context

    def infer(
        self,
        function_name: str,
        args: List[Any],
        kwargs: Dict[str, Any],
        execution_context: Dict[str, Any],
    ) -> Any:
        prompt = kwargs.get("prompt")
        if prompt is None and args:
            prompt = args[0]
        return {
            "function_name": function_name,
            "prompt": prompt,
            "execution_context": execution_context,
            "message": f"adapter completed {function_name}",
        }
